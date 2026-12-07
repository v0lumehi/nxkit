//! Render pipelines specialized from an unspecialized pipeline of their pair of functions, on a real Metal 4 GPU.
//! Without a device the tests print a message and pass.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use nxkit_metal::{
    ArchiveConfig, ArgumentTable, Context, Format, FrameRing, PipelineCache, RenderPipelineDesc,
    ShaderLibrary, Source,
};

const DRAW_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; };
vertex V vs(uint id [[vertex_id]]) {
    float2 p = float2((id << 1) & 2, id & 2);
    V v; v.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); return v;
}
fragment float4 fs(V in [[stage_in]]) { return float4(1.0, 0.0, 0.0, 1.0); }
"#;

fn ctx() -> Option<Context> {
    match Context::system_default() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("skipped: no usable Metal 4 device ({e})");
            None
        }
    }
}

#[test]
fn without_archived_base_a_pair_compiles_from_functions() {
    let Some(ctx) = ctx() else { return };
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let lib = ShaderLibrary::from_source(&ctx, "draw_b", DRAW_MSL).unwrap();
    let d = RenderPipelineDesc::new((&lib, "vs"), Some((&lib, "fs")), &[Format::Rgba8Unorm]);
    let (_, s) = cache.render_traced(1, &d).unwrap();
    assert!(matches!(s, Source::Compiled(_)), "{s:?}");
    assert_eq!(cache.base_stats().missing, 1);
}

#[test]
fn a_pipeline_made_to_be_kept_compiles_instead_of_specializing() {
    let Some(ctx) = ctx() else { return };
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let lib = ShaderLibrary::from_source(&ctx, "draw_b", DRAW_MSL).unwrap();
    let mut d = RenderPipelineDesc::new((&lib, "vs"), Some((&lib, "fs")), &[Format::Rgba8Unorm]);
    // the serializer of the runtime cache captures compiles and not specializations
    d.persist = true;
    let (_, s) = cache.render_traced(1, &d).unwrap();
    assert!(matches!(s, Source::Compiled(_)), "{s:?}");
    let b = cache.base_stats();
    assert_eq!((b.found, b.compiled, b.specialized), (0, 0, 0));
}

#[test]
fn compute_specialized_sets_gmem_flat_function_constant() {
    let Some(ctx) = ctx() else { return };
    let msl = r#"
#include <metal_stdlib>
using namespace metal;
constant bool dm_gmem_flat [[function_constant(240)]];
constant bool dm_pool_nomark [[function_constant(241)]];
constant bool dm_no_border [[function_constant(242)]];
kernel void k(device uint* out [[buffer(0)]]) {
    out[0] = (dm_gmem_flat ? 42u : 7u) + (dm_pool_nomark ? 100u : 0u) + (dm_no_border ? 1000u : 0u);
}
"#;
    let lib = ShaderLibrary::from_source(&ctx, "fc_gmem", msl).unwrap();
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let p_flat = cache
        .compute_specialized(
            1,
            &lib,
            "k",
            nxkit_metal::StageConsts {
                gmem_flat: Some(true),
                pool_nomark: Some(true),
                no_border: Some(true),
                no_bz: None,
            },
        )
        .unwrap();
    let p_pool = cache
        .compute_specialized(
            2,
            &lib,
            "k",
            nxkit_metal::StageConsts {
                gmem_flat: Some(false),
                pool_nomark: Some(false),
                no_border: Some(false),
                no_bz: None,
            },
        )
        .unwrap();
    let run = |pipe| -> u32 {
        let out = nxkit_metal::DataBuffer::new(&ctx, 4).unwrap();
        ctx.commit_residency();
        let table = ArgumentTable::new(&ctx, 1, 0).unwrap();
        let _ = table.set_buffer(0, out.gpu_address());
        let mut ring = FrameRing::new(&ctx).unwrap();
        let mut frame = ring.begin().unwrap();
        {
            let mut c = frame.commands().begin_compute_pass(&table).unwrap();
            c.encode(&nxkit_metal::ComputeCommand::SetPipeline(pipe))
                .unwrap();
            c.encode(&nxkit_metal::ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: out.gpu_address(),
            })
            .unwrap();
            c.encode(&nxkit_metal::ComputeCommand::DispatchThreadgroups {
                groups: [1, 1, 1],
                threads: [1, 1, 1],
            })
            .unwrap();
            c.end();
        }
        frame.submit().unwrap().wait().unwrap();
        let mut bytes = [0u8; 4];
        out.read(0, &mut bytes).unwrap();
        u32::from_le_bytes(bytes)
    };
    assert_eq!(run(p_flat), 1142);
    assert_eq!(run(p_pool), 7);
}
