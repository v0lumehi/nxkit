//! Batched `MTL4ComputeCommandEncoder` execution for consecutive `kpass` render passes.

use nxkit_metal::{
    CommandBuffer, ComputeCommand, ComputePass, ComputePipeline, Dependency, Format, MetalError,
    Scope, Scratch, Stages, Texture, Visibility,
};
use nxkit_nvn::frame::Cmd;
use nxkit_nvn::passes::{LoadAction, Pass, PassKind, Slot};

use crate::bindless::{ScratchSink, StageInputs};
use crate::detail::{DrawArgs, Stage};
use crate::encode::{ChunkScratch, EncodeCtx, Tables};
use crate::skip::Skip;
use crate::stats::EncodeStats;

use super::hazard::{self, PassAccess, WaveHazards};
use super::{clip_scissor, single_draw, topology_tris};

/// Metal buffer slot for `dm_kp_vs_t` / `dm_kp_fs_t`.
const KP_SLOT: u32 = 15;

/// Stride in `float4`s per shaded vertex (`slot 0` = `gl_Position`, `slots 1..=32` = `loc0..31`).
const VERT_STRIDE_VEC4: usize = 33;

/// Prepared state of one `kpass` render pass inside an [`encode_run`] compute batch.
struct PreparedKpass {
    index: usize,
    vs_pipe: ComputePipeline,
    fs_pipe: ComputePipeline,
    vs_args: Option<u64>,
    fs_args: Option<u64>,
    vlayout: Option<u64>,
    vs_cfg: u64,
    fs_cfg: u64,
    vert_count: u32,
    groups: [u32; 3],
    targets: [Option<Texture>; 4],
    target_count: usize,
    access: PassAccess,
}

/// Resolves the colour clear value for `slot` from the pass commands.
fn clear_color_of(sh: &EncodeCtx<'_>, pass: &Pass, slot: u8) -> [f32; 4] {
    for cmd_i in pass.cmds.clone() {
        if let Some(Cmd::ClearColor {
            slot: s,
            full: true,
        }) = sh.frame.cmds.get(cmd_i as usize)
            && *s == slot
        {
            let at = sh
                .ordinals
                .get(cmd_i as usize)
                .map_or(0, |o| o.clear as usize);
            return sh.detail.clears.get(at).map_or([0.0; 4], |c| c.color);
        }
    }
    [0.0; 4]
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn fmt_clamp(fmt: Option<Format>) -> u32 {
    match fmt {
        Some(
            Format::R8Unorm
            | Format::R16Unorm
            | Format::Rg8Unorm
            | Format::Rg16Unorm
            | Format::Rgba8Unorm
            | Format::Bgra8Unorm
            | Format::Rgba16Unorm
            | Format::Rgb10A2Unorm
            | Format::B5G6R5Unorm
            | Format::Bgr5A1Unorm
            | Format::A1Bgr5Unorm
            | Format::Abgr4Unorm,
        ) => 1,
        Some(
            Format::R8Snorm
            | Format::R16Snorm
            | Format::Rg8Snorm
            | Format::Rg16Snorm
            | Format::Rgba8Snorm
            | Format::Rgba16Snorm,
        ) => 2,
        Some(Format::Rg11B10Float | Format::Rgb9E5Float) => 3,
        _ => 0,
    }
}

fn prepare_one(
    sh: &EncodeCtx<'_>,
    scratch: &Scratch,
    index: usize,
    pass: &Pass,
) -> Result<PreparedKpass, Skip> {
    let (_, d) = single_draw(sh.frame, sh.detail, sh.ordinals, pass).ok_or(Skip::Encode)?;
    let fs_key = d.program.fragment.as_deref().ok_or(Skip::Program)?;
    let vs = sh.programs.stage(&d.program.vertex, true)?;
    let fs = sh.programs.stage(fs_key, false)?;
    let vs_kp = vs.kpass.as_ref().ok_or(Skip::Program)?;
    let fs_kp = fs.kpass.as_ref().ok_or(Skip::Program)?;
    let vs_pipe = sh.pipelines.kpass_compute(&d.program.vertex, &vs, vs_kp)?;
    let fs_pipe = sh.pipelines.kpass_compute(fs_key, &fs, fs_kp)?;

    let (vert_count, first_or_base, base_instance, index_type, idx_gpu) = match d.args {
        DrawArgs::Arrays {
            first,
            count,
            base_instance,
            ..
        } => (count, first, base_instance, 3u32, 0u64),
        DrawArgs::Indexed {
            index_type,
            address,
            count,
            base_vertex,
            base_instance,
            ..
        } => {
            let bytes = (count as usize) * (1usize << index_type.min(2));
            let mut idx_bytes = [0u8; 24];
            if bytes <= idx_bytes.len() && sh.read_guest(address, &mut idx_bytes[..bytes]) {
                let real = scratch
                    .push(&idx_bytes[..bytes])
                    .map_err(|_| Skip::Encode)?;
                (count, base_vertex as u32, base_instance, index_type, real)
            } else {
                let real = sh
                    .pools
                    .resolve(address, bytes as u64)
                    .map_err(|_| Skip::Buffer)?
                    .real;
                (count, base_vertex as u32, base_instance, index_type, real)
            }
        }
        _ => return Err(Skip::Encode),
    };
    let (tri0, tri1, ntris) = topology_tris(d.topology, vert_count).ok_or(Skip::Encode)?;

    let atts = sh.plan.attachments_of(pass);
    let has_touched = atts.iter().any(|a| !a.is_untouched());
    let mut targets: [Option<Texture>; 4] = [const { None }; 4];
    let mut target_formats: [Option<Format>; 4] = [None; 4];
    let mut att_writes = [(nxkit_nvn::resource::TexId(0), 0u32, 0u32); 4];
    let mut att_write_count = 0usize;
    let mut clear_colors = [[0.0f32; 4]; 4];
    let mut clear_mask = 0u32;
    let mut size = [1u32; 2];
    let mut scale = 1.0f32;
    let mut target_count = 0usize;
    for a in atts {
        if has_touched && a.is_untouched() {
            continue;
        }
        let Slot::Color(slot) = a.slot else {
            return Err(Skip::Encode);
        };
        let si = usize::from(slot);
        let res = sh.textures.get(&a.tex).ok_or(Skip::Texture)?;
        if att_write_count < 4 {
            att_writes[att_write_count] = (res.barrier_id, a.view.level(), a.view.layer());
            att_write_count += 1;
        }
        let view = sh.texture_store.target_view(res, a.view)?;
        let vd = view.desc();
        size = [vd.width, vd.height];
        scale = res.scale;
        target_formats[si] = Some(vd.format);
        targets[si] = Some(view);
        if a.load == LoadAction::Clear {
            clear_mask |= 1u32 << slot;
            clear_colors[si] = clear_color_of(sh, pass, slot);
        }
        target_count = target_count.max(si + 1);
    }

    let mut sink = ScratchSink::new(scratch, sh.uploaded, None).with_preloaded(sh.preloaded);
    let vs_args = if vs.arg_bytes > 0 {
        let inp = StageInputs {
            stage: Stage::Vertex,
            ubos: &d.ubos,
            sbufs: &d.sbufs,
            textures: &d.textures,
            samplers: &d.samplers,
            images: &d.images,
            base_instance,
            groups: None,
            push: d.push.as_deref(),
            blendz: crate::translate::blend_zero_bits(
                &d.blend,
                &target_formats,
                fs.colors.as_deref(),
                crate::diag::knob_on(crate::diag::KnobBits::NO_BZ),
            ),
            geometry: None,
        };
        Some(crate::bindless::fill_args(&vs, &inp, &sh.env, &mut sink)?)
    } else {
        None
    };
    let fs_args = if fs.arg_bytes > 0 {
        let inp = StageInputs {
            stage: Stage::Fragment,
            ubos: &d.ubos,
            sbufs: &d.sbufs,
            textures: &d.textures,
            samplers: &d.samplers,
            images: &d.images,
            base_instance,
            groups: None,
            push: d.push.as_deref(),
            blendz: crate::translate::blend_zero_bits(
                &d.blend,
                &target_formats,
                fs.colors.as_deref(),
                crate::diag::knob_on(crate::diag::KnobBits::NO_BZ),
            ),
            geometry: None,
        };
        Some(crate::bindless::fill_args_scaled(
            &fs, &inp, &sh.env, scale, &mut sink,
        )?)
    } else {
        None
    };
    let vlayout = if vs_kp.pull {
        let block = crate::pull::layout(d, |a| sh.pools.resolve_start(a).ok().map(|l| l.real));
        Some(scratch.push(&block).map_err(|_| Skip::Encode)?)
    } else {
        None
    };

    // Allocate vertex output scratch buffer: `vert_count * 33 * 16` bytes (`scratch.push` is 16-byte aligned).
    let vs_out_bytes = (vert_count as usize) * VERT_STRIDE_VEC4 * 16;
    let zeros = [0u8; 6 * VERT_STRIDE_VEC4 * 16];
    let vs_out_gpu = scratch
        .push(&zeros[..vs_out_bytes])
        .map_err(|_| Skip::Encode)?;

    // Pack `dm_kp_vs_t` (40 bytes).
    let mut vs_buf = Vec::with_capacity(40);
    push_u64(&mut vs_buf, vs_out_gpu);
    push_u64(&mut vs_buf, idx_gpu);
    push_u32(&mut vs_buf, vert_count);
    push_u32(&mut vs_buf, first_or_base);
    push_u32(&mut vs_buf, base_instance);
    push_u32(&mut vs_buf, index_type);
    push_u32(&mut vs_buf, u32::from(!sh.pipelines.depth_zero_to_one()));
    push_u32(&mut vs_buf, 0);
    let vs_cfg = scratch.push(&vs_buf).map_err(|_| Skip::Encode)?;

    // Pack `dm_kp_fs_t` (256 bytes — 8-byte pad after `verts` pointer for 16-byte aligned `float4 vp`).
    let sc = clip_scissor(size, d.dynamic.scissor, scale);
    let vp = d.dynamic.viewport.map(|v| v * scale);
    let flags = (d.raster.cull & 3)
        | (u32::from(d.raster.front_face == 0) << 2)
        | ((clear_mask & 0xF) << 4);
    let mut fs_buf = Vec::with_capacity(256);
    push_u64(&mut fs_buf, vs_out_gpu);
    push_u64(&mut fs_buf, 0);
    for v in vp {
        push_f32(&mut fs_buf, v);
    }
    push_f32(&mut fs_buf, d.dynamic.depth_range[0]);
    push_f32(&mut fs_buf, d.dynamic.depth_range[1]);
    push_f32(&mut fs_buf, 0.0);
    push_f32(&mut fs_buf, 0.0);
    for v in sc {
        push_u32(&mut fs_buf, v);
    }
    push_u32(&mut fs_buf, tri0[0]);
    push_u32(&mut fs_buf, tri0[1]);
    push_u32(&mut fs_buf, tri0[2]);
    push_u32(&mut fs_buf, ntris);
    push_u32(&mut fs_buf, tri1[0]);
    push_u32(&mut fs_buf, tri1[1]);
    push_u32(&mut fs_buf, tri1[2]);
    push_u32(&mut fs_buf, flags);
    push_u32(&mut fs_buf, vs_kp.info);
    push_u32(&mut fs_buf, target_count as u32);
    push_u32(&mut fs_buf, 0);
    push_u32(&mut fs_buf, 0);
    for c in clear_colors {
        for v in c {
            push_f32(&mut fs_buf, v);
        }
    }
    for (b, (&raw_wm, &fmt)) in d
        .blend
        .iter()
        .zip(d.write_masks.iter().zip(target_formats.iter()))
        .take(4)
    {
        let wm = u32::from(raw_wm & 0xF);
        let cfg_x = u32::from(b.enable)
            | (wm << 1)
            | ((b.op_rgb & 0xF) << 8)
            | ((b.op_alpha & 0xF) << 12)
            | (fmt_clamp(fmt) << 16);
        let cfg_y = (b.src_rgb & 0xFF)
            | ((b.dst_rgb & 0xFF) << 8)
            | ((b.src_alpha & 0xFF) << 16)
            | ((b.dst_alpha & 0xFF) << 24);
        push_u32(&mut fs_buf, cfg_x);
        push_u32(&mut fs_buf, cfg_y);
        push_u32(&mut fs_buf, 0);
        push_u32(&mut fs_buf, 0);
    }
    for v in d.dynamic.blend_color {
        push_f32(&mut fs_buf, v);
    }
    let fs_cfg = scratch.push(&fs_buf).map_err(|_| Skip::Encode)?;

    let access = hazard::collect_access(
        d,
        &vs,
        &fs,
        sh.env.handles,
        sh.textures,
        (att_writes, att_write_count),
    );
    Ok(PreparedKpass {
        index,
        vs_pipe,
        fs_pipe,
        vs_args,
        fs_args,
        vlayout,
        vs_cfg,
        fs_cfg,
        vert_count,
        groups: [sc[2].div_ceil(8).max(1), sc[3].div_ceil(8).max(1), 1],
        targets,
        target_count,
        access,
    })
}

/// Encodes a consecutive run of `kpass` render passes inside ONE shared `MTL4ComputeCommandEncoder`.
/// Any pass whose preparation fails falls back to [`crate::encode::render_pass`] cleanly.
pub(crate) fn encode_run(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    scratch: &Scratch,
    cs: &mut ChunkScratch,
    indices: &[usize],
    stats: &mut EncodeStats,
) {
    let mut prepared = Vec::with_capacity(indices.len());
    let mut had_fallback = false;
    for &idx in indices {
        let Some(pass) = sh.plan.passes.get(idx) else {
            continue;
        };
        if pass.kind == PassKind::Sync {
            continue;
        }
        match prepare_one(sh, scratch, idx, pass) {
            Ok(p) => prepared.push(p),
            Err(why) => {
                had_fallback = true;
                let flushed_prior = !prepared.is_empty();
                if flushed_prior {
                    if dispatch_batch(sh, cb, tables, &prepared, &[], stats).is_err() {
                        stats.skip(Skip::Encode);
                    }
                    prepared.clear();
                }
                if why == Skip::Pipeline {
                    stats.skip(why);
                } else {
                    let extra_dep = flushed_prior.then_some(Dependency {
                        scope: Scope::FromEarlierPasses,
                        after: Stages::DISPATCH,
                        before: Stages::VERTEX | Stages::FRAGMENT,
                        visibility: Visibility::DeviceAlias,
                    });
                    crate::encode::render_pass_with_dep(
                        sh, cb, tables, scratch, cs, idx, pass, extra_dep, stats,
                    );
                    // Bridge FRAGMENT -> DISPATCH so later kpasses/signaling wait on this fallback render pass.
                    if let Ok(mut bridge) = cb.begin_compute_pass(&tables.copy) {
                        let _ = bridge.encode(&ComputeCommand::Depend(Dependency {
                            scope: Scope::FromEarlierPasses,
                            after: Stages::FRAGMENT,
                            before: Stages::DISPATCH,
                            visibility: Visibility::DeviceAlias,
                        }));
                        bridge.end();
                    } else {
                        stats.skip(Skip::Encode);
                    }
                }
            }
        }
    }
    if !prepared.is_empty() {
        if dispatch_batch(sh, cb, tables, &prepared, indices, stats).is_err() {
            stats.skip(Skip::Encode);
        }
    } else if had_fallback {
        for &idx in indices {
            crate::fence::signal_skipped(sh, cb, &tables.copy, idx, stats);
        }
    }
}

fn dispatch_batch(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    batch: &[PreparedKpass],
    signal_indices: &[usize],
    stats: &mut EncodeStats,
) -> Result<(), MetalError> {
    let mut enc = cb.begin_compute_pass(&tables.copy)?;
    stats.compute_passes += 1;
    stats.kpass_encoders += 1;
    if crate::diag::gpu_labels()
        && let (Some(first), Some(last)) = (batch.first(), batch.last())
    {
        enc.set_label(&format!("kp{}..={}", first.index, last.index));
    }
    let mut waited_device = Stages::default();
    let mut waited_order = Stages::default();
    for item in batch {
        if let Some(dep) = sh.barriers.before.get(item.index).copied().flatten() {
            let vis = match dep.visibility {
                Visibility::Device => Visibility::DeviceAlias,
                other => other,
            };
            let need = if vis != Visibility::None {
                !waited_device.contains(dep.after)
            } else {
                !waited_order.contains(dep.after)
            };
            if need {
                enc.encode(&ComputeCommand::Depend(Dependency {
                    scope: dep.scope,
                    after: dep.after,
                    before: Stages::DISPATCH,
                    visibility: vis,
                }))?;
                waited_order = waited_order | dep.after;
                if vis != Visibility::None {
                    waited_device = waited_device | dep.after;
                }
                stats.barriers_emitted += 1;
            }
        } else {
            stats.barriers_avoided += 1;
        }
    }
    let batch_first_exec = batch
        .first()
        .and_then(|it| sh.barriers.exec_pos.get(it.index).copied().flatten());
    let mut waited_fences: Vec<u32> = Vec::new();
    for item in batch {
        for w in sh
            .barriers
            .wait_fences
            .get(item.index)
            .into_iter()
            .flatten()
        {
            if batch_first_exec.is_none_or(|rs| w.prod_exec < rs)
                && !waited_fences.contains(&w.fence)
                && let Some(fence) = sh.fences.get(w.fence as usize)
            {
                enc.encode(&ComputeCommand::WaitFence {
                    fence: fence.clone(),
                    before: Stages::DISPATCH,
                })?;
                waited_fences.push(w.fence);
            }
        }
    }

    let intradep = ComputeCommand::Depend(Dependency {
        scope: Scope::WithinPass,
        after: Stages::DISPATCH,
        before: Stages::DISPATCH,
        visibility: Visibility::DeviceAlias,
    });

    for item in batch {
        encode_vs(&mut enc, item)?;
    }
    enc.encode(&intradep)?;
    let mut wave = WaveHazards::default();
    for (i, item) in batch.iter().enumerate() {
        if i > 0 && wave.needs_barrier(&item.access) {
            enc.encode(&intradep)?;
            wave.reset();
        }
        wave.record(&item.access);
        encode_fs(&mut enc, item)?;
        if let Some(p) = sh.prof {
            p.end_pass_compute(&mut enc, item.index);
        }
        stats.draws += 1;
        stats.kpass_passes += 1;
    }
    let _ = crate::fence::compute_signal_many(
        sh,
        &mut enc,
        signal_indices.iter().copied(),
        stats,
    );
    enc.end();
    Ok(())
}

fn encode_vs(enc: &mut ComputePass<'_>, item: &PreparedKpass) -> Result<(), MetalError> {
    enc.encode(&ComputeCommand::SetPipeline(item.vs_pipe.clone()))?;
    if let Some(a) = item.vs_args {
        enc.encode(&ComputeCommand::SetBuffer {
            index: 0,
            gpu_addr: a,
        })?;
    }
    if let Some(v) = item.vlayout {
        enc.encode(&ComputeCommand::SetBuffer {
            index: crate::pull::SLOT,
            gpu_addr: v,
        })?;
    }
    enc.encode(&ComputeCommand::SetBuffer {
        index: KP_SLOT,
        gpu_addr: item.vs_cfg,
    })?;
    enc.encode(&ComputeCommand::DispatchThreadgroups {
        groups: [1, 1, 1],
        threads: [item.vert_count, 1, 1],
    })
}

fn encode_fs(enc: &mut ComputePass<'_>, item: &PreparedKpass) -> Result<(), MetalError> {
    enc.encode(&ComputeCommand::SetPipeline(item.fs_pipe.clone()))?;
    if let Some(a) = item.fs_args {
        enc.encode(&ComputeCommand::SetBuffer {
            index: 0,
            gpu_addr: a,
        })?;
    }
    enc.encode(&ComputeCommand::SetBuffer {
        index: KP_SLOT,
        gpu_addr: item.fs_cfg,
    })?;
    for (slot, tex) in item.targets[..item.target_count].iter().enumerate() {
        if let Some(t) = tex {
            enc.encode(&ComputeCommand::SetTexture {
                index: slot as u32,
                texture: t.clone(),
            })?;
        }
    }
    enc.encode(&ComputeCommand::DispatchThreadgroups {
        groups: item.groups,
        threads: [64, 1, 1],
    })
}
