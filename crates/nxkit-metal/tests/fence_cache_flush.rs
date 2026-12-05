//! Hardware L1 write-flush and texture-cache invalidation tests for `Fence` at 2048x1152 on Apple Silicon Metal 4.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use nxkit_metal::{
    ArchiveConfig, ArgumentTable, ColorAttachment, ComputeCommand, Context, DataBuffer, Dependency,
    Format, FrameRing, LoadAction, PipelineCache, Primitive, RenderCommand, RenderPassDesc,
    RenderPipelineDesc, Scope, ShaderLibrary, Stages, Storage, StoreAction, Texture, TextureDesc,
    Visibility,
};

const LW: u32 = 2048;
const LH: u32 = 1152;

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void cs_write_2k(texture2d<float, access::write> dst [[texture(0)]],
                        constant uint& seed [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2048u || gid.y >= 1152u) return;
    uint r = (gid.x * 13u + gid.y * 29u + seed * 7u) & 255u;
    uint g = ((gid.x * 5u) ^ (gid.y * 11u) ^ seed) & 255u;
    uint b = (gid.x + gid.y + seed * 3u) & 255u;
    dst.write(float4(float(r) / 255.0, float(g) / 255.0, float(b) / 255.0, 1.0), gid);
}

kernel void cs_verify_2k(texture2d<float, access::read> src [[texture(0)]],
                         constant uint& seed [[buffer(0)]],
                         device atomic_uint* errs [[buffer(1)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= 2048u || gid.y >= 1152u) return;
    uchar4 got = uchar4(rint(src.read(gid) * 255.0));
    uint r = (gid.x * 13u + gid.y * 29u + seed * 7u) & 255u;
    uint g = ((gid.x * 5u) ^ (gid.y * 11u) ^ seed) & 255u;
    uint b = (gid.x + gid.y + seed * 3u) & 255u;
    if (got.x != r || got.y != g || got.z != b || got.w != 255u) {
        uint prev = atomic_fetch_add_explicit(&errs[0], 1u, memory_order_relaxed);
        if (prev == 0u) {
            atomic_store_explicit(&errs[1], gid.x, memory_order_relaxed);
            atomic_store_explicit(&errs[2], gid.y, memory_order_relaxed);
            atomic_store_explicit(&errs[3], uint(got.x) | (uint(got.y) << 8) | (uint(got.z) << 16), memory_order_relaxed);
        }
    }
}

struct V { float4 pos [[position]]; };
vertex V vs_degen(uint id [[vertex_id]]) {
    return { float4(-2.0, -2.0, 0.0, 1.0) };
}
vertex V vs_tri(uint id [[vertex_id]]) {
    float2 p = float2((id << 1) & 2, id & 2);
    return { float4(p * 2.0 - 1.0, 0.0, 1.0) };
}
fragment float4 fs_copy(V in [[stage_in]], texture2d<float> src [[texture(0)]]) {
    constexpr sampler s(coord::pixel, filter::nearest);
    return src.sample(s, in.pos.xy);
}
"#;

fn priv_2k(ctx: &Context, shader_write: bool) -> Texture {
    let mut d = TextureDesc::render_target_2d(LW, LH, Format::Rgba8Unorm);
    d.storage = Storage::Private;
    d.shader_read = true;
    d.shader_write = shader_write;
    d.render_target = true;
    Texture::new(ctx, d).unwrap()
}

fn color_pass(tex: Texture, load: LoadAction) -> RenderPassDesc {
    RenderPassDesc {
        colors: vec![Some(ColorAttachment {
            depth_plane: 0,
            texture: tex,
            load,
            store: StoreAction::Store,
            clear: [0.0; 4],
            memoryless: false,
        })],
        depth: None,
        stencil: None,
    }
}

fn read_errs(buf: &DataBuffer) -> [u32; 4] {
    let mut b = [0u8; 16];
    buf.read(0, &mut b).unwrap();
    [
        u32::from_le_bytes(b[0..4].try_into().unwrap()),
        u32::from_le_bytes(b[4..8].try_into().unwrap()),
        u32::from_le_bytes(b[8..12].try_into().unwrap()),
        u32::from_le_bytes(b[12..16].try_into().unwrap()),
    ]
}

#[test]
fn compute_large_write_to_render_load_with_encoder_flush() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let lib = ShaderLibrary::from_source(&ctx, "flush_2k", MSL).unwrap();
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let p_write = cache.compute(1, &lib, "cs_write_2k").unwrap();
    let p_verify = cache.compute(2, &lib, "cs_verify_2k").unwrap();
    let p_degen = cache
        .render(
            3,
            &RenderPipelineDesc::new(
                (&lib, "vs_degen"),
                Some((&lib, "fs_copy")),
                &[Format::Rgba8Unorm],
            ),
        )
        .unwrap();
    let rt = priv_2k(&ctx, true);
    let seed_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    let errs_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    let f_cs_to_rs = ctx.new_fence().unwrap();
    let f_rs_to_chk = ctx.new_fence().unwrap();
    let (tw, tv, trt, tft) = (
        ArgumentTable::new(&ctx, 2, 1).unwrap(),
        ArgumentTable::new(&ctx, 2, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
    );
    let mut ring = FrameRing::new(&ctx).unwrap();

    for seed in 1u32..=16 {
        seed_buf.write(0, &seed.to_le_bytes()).unwrap();
        errs_buf.write(0, &[0u8; 16]).unwrap();
        let mut frame = ring.begin().unwrap();
        let cb = frame.commands();
        {
            let mut cp = cb.begin_compute_pass(&tw).unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_write.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetTexture {
                index: 0,
                texture: rt.clone(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [LW, LH, 1],
                threads: [16, 16, 1],
            })
            .unwrap();
            cp.encode(&ComputeCommand::Depend(Dependency {
                scope: Scope::WithinPass,
                after: Stages::DISPATCH,
                before: Stages::DISPATCH,
                visibility: Visibility::Device,
            }))
            .unwrap();
            cp.encode(&ComputeCommand::UpdateFence {
                fence: f_cs_to_rs.clone(),
                after: Stages::DISPATCH,
            })
            .unwrap();
            cp.end();
        }
        {
            let mut rp = cb
                .begin_render_pass_split(&color_pass(rt.clone(), LoadAction::Load), &trt, &tft)
                .unwrap();
            rp.encode(&RenderCommand::WaitFence {
                fence: f_cs_to_rs.clone(),
                before: Stages::FRAGMENT,
            })
            .unwrap();
            rp.encode(&RenderCommand::SetPipeline(p_degen.clone()))
                .unwrap();
            rp.encode(&RenderCommand::SetFragmentTexture {
                index: 0,
                texture: rt.clone(),
            })
            .unwrap();
            rp.encode(&RenderCommand::Draw {
                primitive: Primitive::Triangle,
                first_vertex: 0,
                vertex_count: 3,
                instance_count: 1,
                base_instance: 0,
            })
            .unwrap();
            rp.encode(&RenderCommand::UpdateFence {
                fence: f_rs_to_chk.clone(),
                after: Stages::FRAGMENT,
            })
            .unwrap();
            rp.end();
        }
        {
            let mut cp = cb.begin_compute_pass(&tv).unwrap();
            cp.encode(&ComputeCommand::WaitFence {
                fence: f_rs_to_chk.clone(),
                before: Stages::DISPATCH,
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_verify.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetTexture {
                index: 0,
                texture: rt.clone(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 1,
                gpu_addr: errs_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [LW, LH, 1],
                threads: [16, 16, 1],
            })
            .unwrap();
            cp.end();
        }
        ctx.commit_residency();
        frame.submit().unwrap().wait().unwrap();
        let e = read_errs(&errs_buf);
        assert_eq!(e[0], 0, "seed={seed} stale pixel at {:?}", e);
    }
}

#[test]
fn stale_l1_texture_cache_invalidation_across_fence() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let lib = ShaderLibrary::from_source(&ctx, "l1_inv_2k", MSL).unwrap();
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let p_write = cache.compute(1, &lib, "cs_write_2k").unwrap();
    let p_verify = cache.compute(2, &lib, "cs_verify_2k").unwrap();
    let p_copy = cache
        .render(
            3,
            &RenderPipelineDesc::new(
                (&lib, "vs_tri"),
                Some((&lib, "fs_copy")),
                &[Format::Rgba8Unorm],
            ),
        )
        .unwrap();
    let rt = priv_2k(&ctx, true);
    let scratch = priv_2k(&ctx, false);
    let out = priv_2k(&ctx, false);
    let seed_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    let errs_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    let (f0, f1, f2) = (
        ctx.new_fence().unwrap(),
        ctx.new_fence().unwrap(),
        ctx.new_fence().unwrap(),
    );
    let (tw, tv, trt, tft1, tft2) = (
        ArgumentTable::new(&ctx, 2, 1).unwrap(),
        ArgumentTable::new(&ctx, 2, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
    );
    let mut ring = FrameRing::new(&ctx).unwrap();

    // Seed 0
    seed_buf.write(0, &0u32.to_le_bytes()).unwrap();
    {
        let mut frame = ring.begin().unwrap();
        let mut cp = frame.commands().begin_compute_pass(&tw).unwrap();
        cp.encode(&ComputeCommand::SetPipeline(p_write.clone()))
            .unwrap();
        cp.encode(&ComputeCommand::SetTexture {
            index: 0,
            texture: rt.clone(),
        })
        .unwrap();
        cp.encode(&ComputeCommand::SetBuffer {
            index: 0,
            gpu_addr: seed_buf.gpu_address(),
        })
        .unwrap();
        cp.encode(&ComputeCommand::DispatchThreads {
            grid: [LW, LH, 1],
            threads: [16, 16, 1],
        })
        .unwrap();
        cp.end();
        ctx.commit_residency();
        frame.submit().unwrap().wait().unwrap();
    }

    for seed in 1u32..=16 {
        seed_buf.write(0, &seed.to_le_bytes()).unwrap();
        errs_buf.write(0, &[0u8; 16]).unwrap();
        let mut frame = ring.begin().unwrap();
        let cb = frame.commands();
        // Pass 0: warm L1 texture cache on rt (holding seed - 1)
        {
            let mut rp = cb
                .begin_render_pass_split(
                    &color_pass(scratch.clone(), LoadAction::Clear),
                    &trt,
                    &tft1,
                )
                .unwrap();
            rp.encode(&RenderCommand::SetPipeline(p_copy.clone()))
                .unwrap();
            rp.encode(&RenderCommand::SetFragmentTexture {
                index: 0,
                texture: rt.clone(),
            })
            .unwrap();
            rp.encode(&RenderCommand::Draw {
                primitive: Primitive::Triangle,
                first_vertex: 0,
                vertex_count: 3,
                instance_count: 1,
                base_instance: 0,
            })
            .unwrap();
            rp.encode(&RenderCommand::UpdateFence {
                fence: f0.clone(),
                after: Stages::FRAGMENT,
            })
            .unwrap();
            rp.end();
        }
        // Pass 1: compute overwrite + WithinPass(Device) + UpdateFence
        {
            let mut cp = cb.begin_compute_pass(&tw).unwrap();
            cp.encode(&ComputeCommand::WaitFence {
                fence: f0.clone(),
                before: Stages::DISPATCH,
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_write.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetTexture {
                index: 0,
                texture: rt.clone(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [LW, LH, 1],
                threads: [16, 16, 1],
            })
            .unwrap();
            cp.encode(&ComputeCommand::Depend(Dependency {
                scope: Scope::WithinPass,
                after: Stages::DISPATCH,
                before: Stages::DISPATCH,
                visibility: Visibility::Device,
            }))
            .unwrap();
            cp.encode(&ComputeCommand::UpdateFence {
                fence: f1.clone(),
                after: Stages::DISPATCH,
            })
            .unwrap();
            cp.end();
        }
        // Pass 2: render sample rt -> out with WaitFence ONLY
        {
            let mut rp = cb
                .begin_render_pass_split(&color_pass(out.clone(), LoadAction::Clear), &trt, &tft2)
                .unwrap();
            rp.encode(&RenderCommand::WaitFence {
                fence: f1.clone(),
                before: Stages::FRAGMENT,
            })
            .unwrap();
            rp.encode(&RenderCommand::SetPipeline(p_copy.clone()))
                .unwrap();
            rp.encode(&RenderCommand::SetFragmentTexture {
                index: 0,
                texture: rt.clone(),
            })
            .unwrap();
            rp.encode(&RenderCommand::Draw {
                primitive: Primitive::Triangle,
                first_vertex: 0,
                vertex_count: 3,
                instance_count: 1,
                base_instance: 0,
            })
            .unwrap();
            rp.encode(&RenderCommand::UpdateFence {
                fence: f2.clone(),
                after: Stages::FRAGMENT,
            })
            .unwrap();
            rp.end();
        }
        // Pass 3: verify out == seed
        {
            let mut cp = cb.begin_compute_pass(&tv).unwrap();
            cp.encode(&ComputeCommand::WaitFence {
                fence: f2.clone(),
                before: Stages::DISPATCH,
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_verify.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetTexture {
                index: 0,
                texture: out.clone(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 1,
                gpu_addr: errs_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [LW, LH, 1],
                threads: [16, 16, 1],
            })
            .unwrap();
            cp.end();
        }
        ctx.commit_residency();
        frame.submit().unwrap().wait().unwrap();
        let e = read_errs(&errs_buf);
        assert_eq!(
            e[0], 0,
            "seed={seed} stale L1 texture cache pixel at {:?}",
            e
        );
    }
}
