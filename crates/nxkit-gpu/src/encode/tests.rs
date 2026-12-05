//! The tests of the render pass encoding.

use super::*;
use crate::detail::DrawArgs;
use nxkit_metal::{
    ArchiveConfig, Format, FrameRing, PipelineCache, Primitive, RenderPipelineDesc, ShaderLibrary,
    Texture, TextureDesc,
};

#[test]
fn inactive_aliases_leave_the_original_output_locations_empty() {
    let colors = [
        (0, TexId(1), false),
        (1, TexId(2), false),
        (2, TexId(2), false),
        (3, TexId(3), false),
        (4, TexId(3), false),
    ];
    assert_eq!(distinct_color_slots(&colors, 0b01011).unwrap(), 0b01011);
    assert_eq!(distinct_color_slots(&colors, 0b10101).unwrap(), 0b10101);
    assert_eq!(
        distinct_color_slots(&[(1, TexId(2), false), (2, TexId(2), true)], 0).unwrap(),
        4
    );
    assert!(distinct_color_slots(&colors, 0b00110).is_err());
}

#[test]
fn an_inactive_alias_cannot_overwrite_a_rendered_color() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let selected = distinct_color_slots(&[(0, TexId(1), false), (1, TexId(1), false)], 1).unwrap();
    let lib = ShaderLibrary::from_source(
        &ctx,
        "alias-output",
        r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; };
vertex V vs(uint id [[vertex_id]]) {
float2 p = float2((id << 1) & 2, id & 2);
return {float4(p * 2 - 1, 0, 1)};
}
struct Outputs { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment Outputs fs() { return {float4(1,0,0,1), float4(0)}; }
"#,
    )
    .unwrap();
    let mut texture_desc = TextureDesc::render_target_2d(16, 16, Format::Rgba8Unorm);
    texture_desc.storage = Storage::Shared;
    let texture = Texture::new(&ctx, texture_desc).unwrap();
    let mut pipeline_desc =
        RenderPipelineDesc::new((&lib, "vs"), Some((&lib, "fs")), &[Format::Rgba8Unorm; 2]);
    pipeline_desc.colors[1].as_mut().unwrap().write_mask = 0;
    let mut colors = vec![
        Some(ColorAttachment {
            depth_plane: 0,
            texture: texture.clone(),
            load: MLoad::Clear,
            store: MStore::Store,
            clear: [0.0; 4],
            memoryless: false
        });
        2
    ];
    for (slot, color) in colors.iter_mut().enumerate() {
        if selected & (1 << slot) == 0 {
            *color = None;
            pipeline_desc.colors[slot] = None;
        }
    }
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let pipeline = cache.render(1, &pipeline_desc).unwrap();
    let table = ArgumentTable::new(&ctx, 1, 1).unwrap();
    let mut ring = FrameRing::new(&ctx).unwrap();
    let mut frame = ring.begin().unwrap();
    let mut pass = frame
        .commands()
        .begin_render_pass(
            &RenderPassDesc {
                colors,
                depth: None,
                stencil: None,
            },
            &table,
        )
        .unwrap();
    pass.encode(&RenderCommand::SetPipeline(pipeline)).unwrap();
    pass.encode(&RenderCommand::Draw {
        primitive: Primitive::Triangle,
        first_vertex: 0,
        vertex_count: 3,
        instance_count: 1,
        base_instance: 0,
    })
    .unwrap();
    pass.end();
    frame.submit().unwrap().wait().unwrap();
    let mut pixels = vec![0; 16 * 16 * 4];
    texture.read(16 * 4, &mut pixels).unwrap();
    assert!(
        pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| *p == [255, 0, 0, 255])
    );
}

#[test]
fn block_copies_put_each_shadow_at_an_aligned_offset() {
    assert_eq!(
        blocks::offsets(&[2048, 100, 256]),
        (vec![0, 2048, 2304], 2560)
    );
    assert_eq!(blocks::offsets(&[]), (vec![], 0));
}

#[test]
fn a_flipped_full_screen_viewport_still_holds_the_target() {
    let size = [1280, 720];
    assert!(setup::holds_target([0.0, 0.0, 1280.0, 720.0], size));
    // A lower-left origin flips the viewport: y at the bottom row and a negative height.
    assert!(setup::holds_target([0.0, 720.0, 1280.0, -720.0], size));
    assert!(!setup::holds_target([0.0, 720.0, 1280.0, -360.0], size));
    assert!(!setup::holds_target([0.0, 360.0, 1280.0, 360.0], size));
}

#[test]
fn coalesces_render_barriers_without_widening_orthogonal_stages() {
    let dep = |after, before, visibility| Dependency {
        scope: Scope::FromEarlierPasses,
        after,
        before,
        visibility,
    };
    let mut list = [None; 5];
    let mut len = 0usize;
    super::tracker::push_render_barrier(
        &mut list,
        &mut len,
        dep(Stages::DISPATCH, Stages::FRAGMENT, Visibility::Device),
    );
    super::tracker::push_render_barrier(
        &mut list,
        &mut len,
        dep(Stages::DISPATCH, Stages::VERTEX, Visibility::Device),
    );
    assert_eq!(len, 1);
    assert_eq!(
        list[0],
        Some(dep(
            Stages::DISPATCH,
            Stages::FRAGMENT | Stages::VERTEX,
            Visibility::Device
        ))
    );

    let mut list2 = [None; 5];
    let mut len2 = 0usize;
    let a = dep(Stages::FRAGMENT, Stages::FRAGMENT, Visibility::Device);
    let b = dep(Stages::DISPATCH, Stages::VERTEX, Visibility::Device);
    super::tracker::push_render_barrier(&mut list2, &mut len2, a);
    super::tracker::push_render_barrier(&mut list2, &mut len2, b);
    assert_eq!(len2, 2);
    assert_eq!(list2[0], Some(a));
    assert_eq!(list2[1], Some(b));

    // Subsumed narrower barrier is ignored.
    super::tracker::push_render_barrier(
        &mut list2,
        &mut len2,
        dep(Stages::FRAGMENT, Stages::FRAGMENT, Visibility::None),
    );
    assert_eq!(len2, 2);
    assert!(super::tracker::vis_covers(
        Visibility::Device,
        Visibility::None
    ));
}

#[test]
fn draw_covers_target_checks_discard_and_cull_all() {
    let mut d = crate::walk::empty_draw();
    d.topology = 4;
    d.args = DrawArgs::Arrays {
        first: 0,
        count: 3,
        instances: 1,
        base_instance: 0,
    };
    d.dynamic.viewport = [0.0, 0.0, 1280.0, 720.0];
    d.write_masks[0] = 0xf;
    d.raster.polygon_mode = 2;
    assert!(setup::draw_covers_target(&d, 0, [1280, 720], 1.0));

    let mut culled = d.clone();
    culled.raster.cull = 3;
    assert!(!setup::draw_covers_target(&culled, 0, [1280, 720], 1.0));

    let mut discarded = d.clone();
    discarded.raster.discard = true;
    assert!(!setup::draw_covers_target(&discarded, 0, [1280, 720], 1.0));

    let mut mesh = d.clone();
    mesh.program.mesh = Some("m".into());
    assert!(!setup::draw_covers_target(&mesh, 0, [1280, 720], 1.0));

    // ALWAYS depth test still covers the target, while a selective depth test does not.
    let mut always_depth = d.clone();
    always_depth.depth_stencil.depth_test = true;
    always_depth.depth_stencil.depth_func = 7;
    assert!(setup::draw_covers_target(
        &always_depth,
        0,
        [1280, 720],
        1.0
    ));

    always_depth.depth_stencil.depth_func = 2;
    assert!(!setup::draw_covers_target(
        &always_depth,
        0,
        [1280, 720],
        1.0
    ));
}

#[test]
fn target_write_mask_requires_alpha_only_when_format_stores_alpha() {
    assert_eq!(
        setup::target_write_mask(nxkit_metal::Format::Rg11B10Float),
        0x7
    );
    assert_eq!(
        setup::target_write_mask(nxkit_metal::Format::Rgba8Unorm),
        0xf
    );
    assert_eq!(setup::target_write_mask(nxkit_metal::Format::Rg8Unorm), 0x3);
    assert_eq!(setup::target_write_mask(nxkit_metal::Format::R16Float), 0x1);
}
