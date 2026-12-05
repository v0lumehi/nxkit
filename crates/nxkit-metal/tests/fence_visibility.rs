//! Hardware visibility verification for `Fence` (`MTLFence`) without queue barriers on Apple Silicon Metal 4.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use nxkit_metal::{
    ArchiveConfig, ArgumentTable, BatchRing, ColorAttachment, ComputeCommand, Context, DataBuffer,
    Format, FrameRing, LoadAction, PipelineCache, Primitive, RenderCommand, RenderPassDesc,
    RenderPipelineDesc, ShaderLibrary, Stages, Storage, StoreAction, Texture, TextureDesc,
};

const W: u32 = 256;

const COMPUTE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void cs_write(texture2d<float, access::write> dst [[texture(0)]],
                     constant uint& seed [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
    uint v = ((gid.x * 13u + gid.y * 29u + seed * 7u) & 255u);
    uint g = ((gid.x * 5u ^ gid.y * 11u ^ seed) & 255u);
    dst.write(float4(float(v) / 255.0, float(g) / 255.0, 0.5, 1.0), gid);
}
kernel void cs_noise(device uint* scratch [[buffer(0)]],
                     constant uint& iters [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    uint x = gid ^ 0x9e3779b9u;
    for (uint i = 0; i < iters; ++i) {
        x = x * 1664525u + 1013904223u;
    }
    scratch[gid] = x;
}
kernel void cs_read(texture2d<float, access::read> src [[texture(0)]],
                    device uchar4* out [[buffer(0)]],
                    uint2 gid [[thread_position_in_grid]]) {
    float4 c = src.read(gid);
    out[gid.y * 256u + gid.x] = uchar4(rint(c * 255.0));
}
"#;

const RENDER_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
vertex V vs_tri(uint id [[vertex_id]]) {
    float2 p = float2((id << 1) & 2, id & 2);
    return { float4(p * 2.0 - 1.0, 0.0, 1.0), p };
}
fragment float4 fs_pattern(V in [[stage_in]], constant uint& seed [[buffer(0)]]) {
    uint2 px = uint2(in.pos.xy);
    uint r = ((px.x * 17u + px.y * 31u + seed * 13u) & 255u);
    uint g = ((px.x * 3u ^ px.y * 19u ^ seed) & 255u);
    return float4(float(r) / 255.0, float(g) / 255.0, 0.25, 1.0);
}
fragment float4 fs_noise(V in [[stage_in]], constant uint& seed [[buffer(0)]]) {
    uint x = uint(in.pos.x) + uint(in.pos.y) * 257u + seed;
    for (uint i = 0; i < 64u; ++i) x = x * 1664525u + 1013904223u;
    return float4(float(x & 255u) / 255.0, 0.0, 0.0, 1.0);
}
fragment float4 fs_copy(V in [[stage_in]], texture2d<float> src [[texture(0)]]) {
    constexpr sampler s(coord::pixel, filter::nearest);
    return src.sample(s, in.pos.xy);
}
"#;

fn ctx() -> Option<Context> {
    Context::system_default().ok()
}

fn priv_tex(ctx: &Context, shader_write: bool, render_target: bool) -> Texture {
    let mut d = TextureDesc::render_target_2d(W, W, Format::Rgba8Unorm);
    d.storage = Storage::Private;
    d.shader_read = true;
    d.shader_write = shader_write;
    d.render_target = render_target;
    Texture::new(ctx, d).unwrap()
}

fn shared_rt(ctx: &Context) -> Texture {
    let mut d = TextureDesc::render_target_2d(W, W, Format::Rgba8Unorm);
    d.storage = Storage::Shared;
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

#[test]
fn compute_to_compute_fence_only_visibility() {
    let Some(ctx) = ctx() else { return };
    let lib = ShaderLibrary::from_source(&ctx, "fence_cs", COMPUTE_MSL).unwrap();
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let p_write = cache.compute(1, &lib, "cs_write").unwrap();
    let p_noise = cache.compute(2, &lib, "cs_noise").unwrap();
    let p_read = cache.compute(3, &lib, "cs_read").unwrap();
    let tex = priv_tex(&ctx, true, false);
    let noise_buf = Arc::new(DataBuffer::new(&ctx, (W * W * 4) as u64).unwrap());
    let out_buf = Arc::new(DataBuffer::new(&ctx, (W * W * 4) as u64).unwrap());
    let seed_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    let iters_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    iters_buf.write(0, &256u32.to_le_bytes()).unwrap();
    let fence = ctx.new_fence().unwrap();
    let t_w = ArgumentTable::new(&ctx, 2, 1).unwrap();
    let t_n = ArgumentTable::new(&ctx, 2, 1).unwrap();
    let t_r = ArgumentTable::new(&ctx, 2, 1).unwrap();
    let mut ring = FrameRing::new(&ctx).unwrap();
    let mut pixels = vec![0u8; (W * W * 4) as usize];

    for seed in 1u32..=16 {
        seed_buf.write(0, &seed.to_le_bytes()).unwrap();
        let mut frame = ring.begin().unwrap();
        let cb = frame.commands();
        {
            let mut cp = cb.begin_compute_pass(&t_w).unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_write.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetTexture {
                index: 0,
                texture: tex.clone(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [W, W, 1],
                threads: [16, 16, 1],
            })
            .unwrap();
            cp.encode(&ComputeCommand::UpdateFence {
                fence: fence.clone(),
                after: Stages::DISPATCH,
            })
            .unwrap();
            cp.retain(seed_buf.clone());
            cp.end();
        }
        {
            let mut cp = cb.begin_compute_pass(&t_n).unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_noise.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: noise_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 1,
                gpu_addr: iters_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [W * W, 1, 1],
                threads: [256, 1, 1],
            })
            .unwrap();
            cp.retain(noise_buf.clone());
            cp.retain(iters_buf.clone());
            cp.end();
        }
        {
            let mut cp = cb.begin_compute_pass(&t_r).unwrap();
            cp.encode(&ComputeCommand::WaitFence {
                fence: fence.clone(),
                before: Stages::DISPATCH,
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetPipeline(p_read.clone()))
                .unwrap();
            cp.encode(&ComputeCommand::SetTexture {
                index: 0,
                texture: tex.clone(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::SetBuffer {
                index: 0,
                gpu_addr: out_buf.gpu_address(),
            })
            .unwrap();
            cp.encode(&ComputeCommand::DispatchThreads {
                grid: [W, W, 1],
                threads: [16, 16, 1],
            })
            .unwrap();
            cp.retain(out_buf.clone());
            cp.end();
        }
        ctx.commit_residency();
        frame.submit().unwrap().wait().unwrap();
        out_buf.read(0, &mut pixels).unwrap();
        for y in 0..W {
            for x in 0..W {
                let off = ((y * W + x) * 4) as usize;
                let er = ((x * 13 + y * 29 + seed * 7) & 255) as u8;
                let eg = (((x * 5) ^ (y * 11) ^ seed) & 255) as u8;
                assert_eq!(pixels[off], er, "r mismatch at ({x},{y}) seed={seed}");
                assert_eq!(pixels[off + 1], eg, "g mismatch at ({x},{y}) seed={seed}");
            }
        }
    }
}

#[test]
fn render_to_render_fence_only_visibility_and_cross_cb() {
    let Some(ctx) = ctx() else { return };
    let lib = ShaderLibrary::from_source(&ctx, "fence_rs", RENDER_MSL).unwrap();
    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let p_pat = cache
        .render(
            1,
            &RenderPipelineDesc::new(
                (&lib, "vs_tri"),
                Some((&lib, "fs_pattern")),
                &[Format::Rgba8Unorm],
            ),
        )
        .unwrap();
    let p_noise = cache
        .render(
            2,
            &RenderPipelineDesc::new(
                (&lib, "vs_tri"),
                Some((&lib, "fs_noise")),
                &[Format::Rgba8Unorm],
            ),
        )
        .unwrap();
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
    let rt_priv = priv_tex(&ctx, false, true);
    let rt_noise = priv_tex(&ctx, false, true);
    let rt_out = shared_rt(&ctx);
    let seed_buf = Arc::new(DataBuffer::new(&ctx, 16).unwrap());
    let fence = ctx.new_fence().unwrap();
    let (vt, ft1, ft2, ft3) = (
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
        ArgumentTable::new(&ctx, 1, 1).unwrap(),
    );
    let mut ring = FrameRing::new(&ctx).unwrap();
    let mut pixels = vec![0u8; (W * W * 4) as usize];

    for seed in 1u32..=16 {
        seed_buf.write(0, &seed.to_le_bytes()).unwrap();
        let mut frame = ring.begin().unwrap();
        let cb = frame.commands();
        {
            let mut rp = cb
                .begin_render_pass_split(&color_pass(rt_priv.clone(), LoadAction::Clear), &vt, &ft1)
                .unwrap();
            rp.encode(&RenderCommand::SetPipeline(p_pat.clone()))
                .unwrap();
            rp.encode(&RenderCommand::SetFragmentBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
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
                fence: fence.clone(),
                after: Stages::FRAGMENT,
            })
            .unwrap();
            rp.end();
        }
        {
            let mut rp = cb
                .begin_render_pass_split(
                    &color_pass(rt_noise.clone(), LoadAction::Clear),
                    &vt,
                    &ft2,
                )
                .unwrap();
            rp.encode(&RenderCommand::SetPipeline(p_noise.clone()))
                .unwrap();
            rp.encode(&RenderCommand::SetFragmentBuffer {
                index: 0,
                gpu_addr: seed_buf.gpu_address(),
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
            rp.end();
        }
        {
            let mut rp = cb
                .begin_render_pass_split(&color_pass(rt_out.clone(), LoadAction::Clear), &vt, &ft3)
                .unwrap();
            rp.encode(&RenderCommand::WaitFence {
                fence: fence.clone(),
                before: Stages::FRAGMENT,
            })
            .unwrap();
            rp.encode(&RenderCommand::SetPipeline(p_copy.clone()))
                .unwrap();
            rp.encode(&RenderCommand::SetFragmentTexture {
                index: 0,
                texture: rt_priv.clone(),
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
            rp.end();
        }
        ctx.commit_residency();
        frame.submit().unwrap().wait().unwrap();
        rt_out.read((W * 4) as usize, &mut pixels).unwrap();
        for y in 0..W {
            for x in 0..W {
                let off = ((y * W + x) * 4) as usize;
                let er = ((x * 17 + y * 31 + seed * 13) & 255) as u8;
                let eg = (((x * 3) ^ (y * 19) ^ seed) & 255) as u8;
                assert_eq!(pixels[off], er, "same-cb r mismatch ({x},{y}) seed={seed}");
                assert_eq!(
                    pixels[off + 1],
                    eg,
                    "same-cb g mismatch ({x},{y}) seed={seed}"
                );
            }
        }
    }

    // Cross-command-buffer via BatchRing + Fence ONLY
    let mut batch_ring = BatchRing::new(&ctx, 2).unwrap();
    for seed in 17u32..=24 {
        seed_buf.write(0, &seed.to_le_bytes()).unwrap();
        let mut batch = batch_ring.begin(2).unwrap();
        {
            let bufs = batch.buffers();
            {
                let mut rp = bufs[0]
                    .begin_render_pass_split(
                        &color_pass(rt_priv.clone(), LoadAction::Clear),
                        &vt,
                        &ft1,
                    )
                    .unwrap();
                rp.encode(&RenderCommand::SetPipeline(p_pat.clone()))
                    .unwrap();
                rp.encode(&RenderCommand::SetFragmentBuffer {
                    index: 0,
                    gpu_addr: seed_buf.gpu_address(),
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
                    fence: fence.clone(),
                    after: Stages::FRAGMENT,
                })
                .unwrap();
                rp.end();
            }
            {
                let mut rp = bufs[1]
                    .begin_render_pass_split(
                        &color_pass(rt_out.clone(), LoadAction::Clear),
                        &vt,
                        &ft3,
                    )
                    .unwrap();
                rp.encode(&RenderCommand::WaitFence {
                    fence: fence.clone(),
                    before: Stages::FRAGMENT,
                })
                .unwrap();
                rp.encode(&RenderCommand::SetPipeline(p_copy.clone()))
                    .unwrap();
                rp.encode(&RenderCommand::SetFragmentTexture {
                    index: 0,
                    texture: rt_priv.clone(),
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
                rp.end();
            }
        }
        ctx.commit_residency();
        batch.submit().unwrap().wait().unwrap();
        rt_out.read((W * 4) as usize, &mut pixels).unwrap();
        for y in 0..W {
            for x in 0..W {
                let off = ((y * W + x) * 4) as usize;
                let er = ((x * 17 + y * 31 + seed * 13) & 255) as u8;
                let eg = (((x * 3) ^ (y * 19) ^ seed) & 255) as u8;
                assert_eq!(pixels[off], er, "cross-cb r mismatch ({x},{y}) seed={seed}");
                assert_eq!(
                    pixels[off + 1],
                    eg,
                    "cross-cb g mismatch ({x},{y}) seed={seed}"
                );
            }
        }
    }
}

#[test]
fn fence_stage_validation_rejects_cross_encoder_stages() {
    let Some(ctx) = ctx() else { return };
    let fence = ctx.new_fence().unwrap();
    let rt = shared_rt(&ctx);
    let t = ArgumentTable::new(&ctx, 1, 1).unwrap();
    let mut ring = FrameRing::new(&ctx).unwrap();
    let mut frame = ring.begin().unwrap();
    let cb = frame.commands();
    {
        let mut rp = cb
            .begin_render_pass(&color_pass(rt, LoadAction::Clear), &t)
            .unwrap();
        assert!(
            rp.encode(&RenderCommand::WaitFence {
                fence: fence.clone(),
                before: Stages::DISPATCH,
            })
            .is_err()
        );
        assert!(
            rp.encode(&RenderCommand::UpdateFence {
                fence: fence.clone(),
                after: Stages::BLIT,
            })
            .is_err()
        );
        rp.end();
    }
    {
        let mut cp = cb.begin_compute_pass(&t).unwrap();
        assert!(
            cp.encode(&ComputeCommand::WaitFence {
                fence: fence.clone(),
                before: Stages::FRAGMENT,
            })
            .is_err()
        );
        assert!(
            cp.encode(&ComputeCommand::UpdateFence {
                fence,
                after: Stages::VERTEX,
            })
            .is_err()
        );
        cp.end();
    }
    frame.submit().unwrap().wait().unwrap();
}
