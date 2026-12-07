//! Decoupled 2-stage compute kernel passes (`kpass`).
//!
//! Replaces eligible 1-draw `<= 512x512` render passes (with no depth/stencil testing, queries, or compression)
//! by dispatching pre-compiled `_bk.metallib` vertex and fragment compute kernels inside one shared
//! `MTL4ComputeCommandEncoder`, eliminating per-pass TBDR tile overhead on Apple Silicon while preserving exact
//! rasterization, perspective-correct interpolation, 2x2 quad derivatives, load clears, and NVN blending.

mod encode;
mod hazard;

pub(crate) use encode::encode_run;

use nxkit_metal::{Format, TextureKind};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{LoadAction, Pass, PassKind, PassPlan, Slot};
use nxkit_nvn::resource::TexId;

use crate::clearfold::ClearFold;
use crate::detail::{DrawArgs, DrawDetail, FrameDetail};
use crate::fastmap::{FastMap, FastSet};
use crate::format_map::{Mapped, is_integer, texture_format};
use crate::ordinal::Ordinal;
use crate::programs::{KpassProgram, Programs};
use crate::snapshot::EncodeView;
use crate::textures::{Res, Use};

/// Maximum texel area (`256 * 256`) of a render target eligible for `kpass`.
/// Above this size Apple Silicon's hardware TBDR rasterizer and tile cache beat compute rasterization, and large
/// main colour targets keep lossless hardware framebuffer compression (`!shader_write`).
const MAX_AREA: u64 = 256 * 256;

/// Per-frame `kpass` eligibility flags aligned with `plan.passes`.
#[derive(Default)]
pub(crate) struct KpassPlan {
    /// True for each `plan.passes[i]` that executes through [`encode_run`] instead of a Metal render pass.
    pub(crate) is_kpass: Vec<bool>,
}

/// True when `NXKIT_KPASS` is enabled and no per-render-pass diagnostic needs a real Metal render encoder.
pub(crate) fn enabled() -> bool {
    crate::settings::env().kpass
        && !crate::nanscan::active()
        && !crate::diag("watch")
        && !crate::diag("draw")
        && !crate::diag("pixel")
        && !crate::diag("icb")
}

/// True when `format` supports `texture2d<float, access::read_write>` on Apple Silicon without sRGB conversion.
fn format_supported(format: Format) -> bool {
    !format.is_compressed()
        && !format.is_depth()
        && !is_integer(format)
        && !matches!(format, Format::Rgba8UnormSrgb | Format::Bgra8UnormSrgb)
}

/// Accepts standard colour-target blending in `kpass`; dual-source factors (`0x10..=0x13`) and blended
/// `Rgb9E5Float` targets stay on hardware ROP to avoid float-packing RMW artifacts.
fn blend_supported(b: &crate::detail::BlendDetail, fmt: Format) -> bool {
    !b.enable
        || (fmt != Format::Rgb9E5Float
            && ![b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha]
                .into_iter()
                .any(|f| matches!(f, 0x10..=0x13)))
}

/// Maps NVN draw topology + vertex count (`3..=6`) to 1 or 2 triangle vertex-index triples `(tri0, tri1, ntris)`.
pub(super) fn topology_tris(topology: u32, count: u32) -> Option<([u32; 3], [u32; 3], u32)> {
    match (topology, count) {
        (4, 3) => Some(([0, 1, 2], [0, 0, 0], 1)),
        (4, 6) => Some(([0, 1, 2], [3, 4, 5], 2)),
        (5, 3) => Some(([0, 1, 2], [0, 0, 0], 1)),
        // Odd strip triangle swaps indices to match hardware winding.
        (5, 4) => Some(([0, 1, 2], [2, 1, 3], 2)),
        (6, 3) => Some(([0, 1, 2], [0, 0, 0], 1)),
        (6 | 7, 4) => Some(([0, 1, 2], [0, 2, 3], 2)),
        _ => None,
    }
}

/// Returns the single draw ordinal and detail if `pass` contains exactly one unskipped draw and no partial clears.
pub(super) fn single_draw<'a>(
    frame: &Frame,
    detail: &'a FrameDetail,
    ords: &[Ordinal],
    pass: &Pass,
) -> Option<(u32, &'a DrawDetail)> {
    let mut draw_idx = None;
    for cmd_i in pass.cmds.clone() {
        if frame.skips(cmd_i) {
            return None;
        }
        match frame.cmds.get(cmd_i as usize)? {
            Cmd::Draw { .. } => {
                if draw_idx.is_some() {
                    return None;
                }
                let ord = ords.get(cmd_i as usize)?.draw;
                draw_idx = Some(ord);
            }
            Cmd::ClearColor { full: true, .. } => {}
            _ => return None,
        }
    }
    let idx = draw_idx?;
    let d = detail.draws.get(idx as usize)?;
    if crate::diag::skipped_program(&d.program.vertex)
        || d.program
            .fragment
            .as_deref()
            .is_some_and(crate::diag::skipped_program)
    {
        return None;
    }
    Some((idx, d))
}

/// Checks draw-level invariants independent of Metal textures.
fn draw_eligible(d: &DrawDetail, programs: &Programs) -> Option<(KpassProgram, KpassProgram)> {
    if d.capture.is_some()
        || d.feedback_input
        || d.program.mesh.is_some()
        || d.program.task.is_some()
        || d.program.geometry.is_some()
        || d.raster.discard
        || d.raster.alpha_to_coverage
        || d.raster.polygon_mode != 2
        || d.raster.cull == 3
        || d.depth_stencil.depth_test
        || d.depth_stencil.depth_write
        || d.depth_stencil.stencil_test
    {
        return None;
    }
    let count = match d.args {
        DrawArgs::Arrays {
            count,
            instances: 1,
            ..
        }
        | DrawArgs::Indexed {
            count,
            instances: 1,
            ..
        } => count,
        _ => return None,
    };
    topology_tris(d.topology, count)?;
    let fs_key = d.program.fragment.as_deref()?;
    let vs = programs.stage(&d.program.vertex, true).ok()?;
    if vs.samples_textures || vs.writes_memory {
        return None;
    }
    let fs = programs.stage(fs_key, false).ok()?;
    let vs_kp = vs.kpass.clone()?;
    let fs_kp = fs.kpass.clone()?;
    if fs_kp.info == 0 || fs_kp.info > 4 {
        return None;
    }
    Some((vs_kp, fs_kp))
}

/// Fixed-point exclusion: drops any `kpass` candidate writing a target written by a non-`kpass` render pass
/// so compute `image_write` never mixes with hardware ROP on the same texture within a frame.
fn exclude_mixed_targets<K: Copy + Eq + std::hash::Hash>(
    candidates: &mut [(usize, [K; 4], usize, bool)],
    non_kpass: &mut FastSet<K>,
) {
    loop {
        let mut changed = false;
        for (_, ids, count, active) in candidates.iter_mut() {
            let slice = &ids[..*count];
            if *active && slice.iter().any(|id| non_kpass.contains(id)) {
                *active = false;
                non_kpass.extend(slice.iter().copied());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Drops isolated singleton `kpass` runs (`run_len < 2`, ignoring `Sync` and skipped clear passes).
fn drop_singleton_runs<K: Copy + Eq + std::hash::Hash>(
    n_passes: usize,
    kind_of: impl Fn(usize) -> PassKind,
    clear_fold: Option<&ClearFold>,
    candidates: &mut [(usize, [K; 4], usize, bool)],
    non_kpass: &mut FastSet<K>,
) -> bool {
    let mut slot_of = vec![None; n_passes];
    for (ci, &(pass_idx, _, _, active)) in candidates.iter().enumerate() {
        if active && pass_idx < slot_of.len() {
            slot_of[pass_idx] = Some(ci);
        }
    }
    let mut dropped = false;
    let mut run = (None::<usize>, 0usize);
    let mut flush = |run: &mut (Option<usize>, usize),
                     cands: &mut [(usize, [K; 4], usize, bool)],
                     non_kpass: &mut FastSet<K>| {
        if run.1 == 1
            && let Some(ci) = run.0
        {
            let (_, ref ids, count, ref mut active) = cands[ci];
            if *active {
                *active = false;
                non_kpass.extend(ids[..count].iter().copied());
                dropped = true;
            }
        }
        *run = (None, 0);
    };
    for (pi, &slot) in slot_of.iter().enumerate() {
        if let Some(ci) = slot {
            if run.0.is_none() {
                run.0 = Some(ci);
            }
            run.1 += 1;
        } else if kind_of(pi) != PassKind::Sync && !clear_fold.is_some_and(|cf| cf.skips(pi)) {
            flush(&mut run, candidates, non_kpass);
        }
    }
    flush(&mut run, candidates, non_kpass);
    dropped
}

/// Filters `candidates` to fixed point: excludes mixed ROP/`kpass` targets and singleton `kpass` runs.
fn filter_candidates<K: Copy + Eq + std::hash::Hash>(
    n_passes: usize,
    kind_of: impl Fn(usize) -> PassKind,
    clear_fold: Option<&ClearFold>,
    candidates: &mut [(usize, [K; 4], usize, bool)],
    non_kpass: &mut FastSet<K>,
) {
    loop {
        exclude_mixed_targets(candidates, non_kpass);
        if !drop_singleton_runs(n_passes, &kind_of, clear_fold, candidates, non_kpass) {
            break;
        }
    }
}

/// True when a color attachment's effective scaled size at `lvl` fits `MAX_AREA` for `kpass`.
pub(super) fn scaled_target_fits_kpass(
    desc: &nxkit_nvn::layout::TextureDesc,
    lvl: u32,
    base_fmt: Option<Format>,
    u: Option<&Use>,
    scale: f32,
) -> bool {
    if desc.target == nxkit_nvn::layout::Target::D3 {
        return false;
    }
    let scaled = scale != 1.0
        && desc.width >= crate::textures::MIN_SCALED_SIDE
        && desc.height >= crate::textures::MIN_SCALED_SIDE
        && !u.is_some_and(|x| x.shader_img_write || x.cpu_read || x.pin_native)
        && !base_fmt.is_some_and(|f| f.is_compressed());
    let eff = if scaled {
        base_fmt.map_or(scale, |f| {
            crate::textures::clamp_target_scale_with_crop(
                desc,
                f,
                scale,
                u.and_then(|x| x.crop_dims),
            )
        })
    } else {
        1.0
    };
    let bw = if scaled {
        crate::textures::scaled_size(desc.width, eff)
    } else {
        desc.width
    };
    let bh = if scaled {
        crate::textures::scaled_size(desc.height, eff)
    } else {
        desc.height
    };
    let w = (bw >> lvl).max(1);
    let h = (bh >> lvl).max(1);
    u64::from(w) * u64::from(h) <= MAX_AREA
}

/// Marks colour targets of eligible `kpass` passes with `u.image_write = true` before `TextureStore::ensure` so
/// ONLY actual `<= 256x256` (scaled) `kpass` targets receive `MTLTextureUsageShaderWrite`, and never when mixed with
/// non-`kpass` render-pass writes in the same frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mark_target_uses(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    programs: &Programs,
    store: &crate::textures::TextureStore,
    view: &dyn EncodeView,
    scale: f32,
    uses: &mut FastMap<TexId, Use>,
) {
    if !enabled() {
        return;
    }
    let mut non_kpass_targets: FastSet<TexId> = FastSet::default();
    let mut candidates: Vec<(usize, [TexId; 4], usize, bool)> = Vec::new();
    for (idx, pass) in plan.passes.iter().enumerate() {
        if pass.kind != PassKind::Render {
            continue;
        }
        let atts = plan.attachments_of(pass);
        let has_touched = atts.iter().any(|a| !a.is_untouched());
        let record_non_kpass = |set: &mut FastSet<TexId>| {
            for a in atts {
                if has_touched && a.is_untouched() {
                    continue;
                }
                if matches!(a.slot, Slot::Color(_)) {
                    set.insert(a.tex);
                }
            }
        };
        let Some((_, d)) = single_draw(frame, detail, ords, pass) else {
            record_non_kpass(&mut non_kpass_targets);
            continue;
        };
        let Some((_, fs_kp)) = draw_eligible(d, programs) else {
            record_non_kpass(&mut non_kpass_targets);
            continue;
        };
        let mut ok = true;
        let mut color_ids = [TexId(0); 4];
        let mut color_n = 0usize;
        for a in atts {
            if has_touched && a.is_untouched() {
                continue;
            }
            match a.slot {
                Slot::Color(slot) if u32::from(slot) < fs_kp.info => {
                    // Never recreate an existing non-writable texture when this pass loads its prior contents.
                    if a.load == LoadAction::Load && store.has_non_writable(a.tex) {
                        ok = false;
                        break;
                    }
                    let Ok(rec) = view.record(a.tex) else {
                        ok = false;
                        break;
                    };
                    let lvl = a.view.level();
                    let base_fmt = texture_format(rec.desc.format).map(|m| m.format());
                    if !scaled_target_fits_kpass(&rec.desc, lvl, base_fmt, uses.get(&a.tex), scale)
                    {
                        ok = false;
                        break;
                    }
                    let view_fmt = a
                        .view
                        .format()
                        .map(|vf| texture_format(vf).map(|m| m.format()));
                    let b = &d.blend[usize::from(slot)];
                    let base_ok =
                        base_fmt.is_some_and(|f| format_supported(f) && blend_supported(b, f));
                    let view_ok = match view_fmt {
                        None => true,
                        Some(Some(f)) => format_supported(f) && blend_supported(b, f),
                        Some(None) => false,
                    };
                    if !base_ok || !view_ok {
                        ok = false;
                        break;
                    }
                    if color_n < color_ids.len() {
                        color_ids[color_n] = a.tex;
                        color_n += 1;
                    }
                }
                Slot::Color(_) | Slot::Depth => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && color_n > 0 {
            candidates.push((idx, color_ids, color_n, true));
        } else {
            record_non_kpass(&mut non_kpass_targets);
        }
    }
    filter_candidates(
        plan.passes.len(),
        |i| plan.passes[i].kind,
        None,
        &mut candidates,
        &mut non_kpass_targets,
    );
    for (_, color_ids, color_n, active) in candidates {
        if !active {
            continue;
        }
        for &id in &color_ids[..color_n] {
            let u = uses.entry(id).or_default();
            u.image_write = true;
            u.memoryless = false;
        }
    }
}

/// Computes clipped scissor `[x, y, w, h]` identically to `encode::tracker::Tracker::scissor`.
pub(super) fn clip_scissor(size: [u32; 2], scissor: Option<[u32; 4]>, scale: f32) -> [u32; 4] {
    let [w, h] = size;
    let Some([x, y, sw, sh]) = scissor else {
        return [0, 0, w, h];
    };
    let up = |v: u32| (v as f32 * scale).round() as u32;
    let x = up(x).min(w.saturating_sub(1));
    let y = up(y).min(h.saturating_sub(1));
    [
        x,
        y,
        up(sw).max(1).min((w - x).max(1)),
        up(sh).max(1).min((h - y).max(1)),
    ]
}

/// Returns the half-open draw-ordinal range covered by `pass`.
fn draw_range(ords: &[Ordinal], pass: &Pass) -> std::ops::Range<u32> {
    let first = ords.get(pass.cmds.start as usize).map_or(0, |o| o.draw);
    let end = ords
        .get(pass.cmds.end as usize)
        .map_or(first, |o| o.draw)
        .max(first);
    first..end
}

/// Selects all render passes in `plan` that can safely execute through `kpass`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    textures: &FastMap<TexId, Res>,
    programs: &Programs,
    clear_fold: &ClearFold,
    has_query: &dyn Fn(usize, std::ops::Range<u32>) -> bool,
    tupscale_pinned: &[bool],
) -> KpassPlan {
    let n = plan.passes.len();
    let mut is_kpass = vec![false; n];
    if !enabled() {
        return KpassPlan { is_kpass };
    }
    let mut candidates: Vec<(usize, [TexId; 4], usize, bool)> = Vec::new();
    for (idx, pass) in plan.passes.iter().enumerate() {
        if pass.kind != PassKind::Render
            || clear_fold.skips(idx)
            || tupscale_pinned.get(idx).copied().unwrap_or(false)
        {
            continue;
        }
        if frame
            .gates
            .iter()
            .any(|g| g.range.start < pass.cmds.end && g.range.end > pass.cmds.start)
            || frame
                .gpu_conds
                .iter()
                .any(|g| g.cmds.start < pass.cmds.end && g.cmds.end > pass.cmds.start)
            || has_query(idx, draw_range(ords, pass))
        {
            continue;
        }
        let Some((_, d)) = single_draw(frame, detail, ords, pass) else {
            continue;
        };
        let Some((_, fs_kp)) = draw_eligible(d, programs) else {
            continue;
        };
        let atts = plan.attachments_of(pass);
        let has_touched = atts.iter().any(|a| !a.is_untouched());
        let mut size: Option<[u32; 2]> = None;
        let mut scale = 1.0f32;
        let mut seen = [(TexId(0), 0u32, 0u32); 4];
        let mut seen_n = 0usize;
        let mut any_clear = false;
        let mut slots_mask = 0u8;
        let mut ok = true;
        for a in atts {
            if has_touched && a.is_untouched() {
                continue;
            }
            let Slot::Color(slot) = a.slot else {
                ok = false;
                break;
            };
            if u32::from(slot) >= fs_kp.info
                || slots_mask & (1 << slot) != 0
                || clear_fold.folded_clear(idx, a.slot).is_some()
            {
                ok = false;
                break;
            }
            let Some(res) = textures.get(&a.tex) else {
                ok = false;
                break;
            };
            let view_fmt = match a.view.format().and_then(texture_format) {
                Some(Mapped::Exact(f)) if !res.widened => f,
                _ => res.desc.format,
            };
            let b = &d.blend[usize::from(slot)];
            if !res.desc.shader_write
                || res.desc.kind == TextureKind::D3
                || res.desc.storage == nxkit_metal::Storage::Memoryless
                || !format_supported(res.desc.format)
                || !format_supported(view_fmt)
                || !blend_supported(b, res.desc.format)
                || !blend_supported(b, view_fmt)
            {
                ok = false;
                break;
            }
            let lvl = a.view.level();
            let w = (res.desc.width >> lvl).max(1);
            let h = (res.desc.height >> lvl).max(1);
            if u64::from(w) * u64::from(h) > MAX_AREA {
                ok = false;
                break;
            }
            if let Some(prev) = size {
                if prev != [w, h] {
                    ok = false;
                    break;
                }
            } else {
                size = Some([w, h]);
                scale = res.scale;
            }
            let key = (res.barrier_id, lvl, a.view.layer());
            if seen[..seen_n].contains(&key) {
                ok = false;
                break;
            }
            seen[seen_n] = key;
            seen_n += 1;
            slots_mask |= 1 << slot;
            any_clear |= a.load == LoadAction::Clear;
        }
        let Some(sz) = size else {
            continue;
        };
        if !ok || seen_n == 0 || seen_n as u32 != fs_kp.info {
            continue;
        }
        if slots_mask != ((1u8 << seen_n) - 1) {
            continue;
        }
        if any_clear && clip_scissor(sz, d.dynamic.scissor, scale) != [0, 0, sz[0], sz[1]] {
            continue;
        }
        is_kpass[idx] = true;
        let bids = [seen[0].0, seen[1].0, seen[2].0, seen[3].0];
        candidates.push((idx, bids, seen_n, true));
    }
    let mut non_kpass_bids: FastSet<TexId> = FastSet::default();
    for (idx, pass) in plan.passes.iter().enumerate() {
        if pass.kind != PassKind::Render || clear_fold.skips(idx) || is_kpass[idx] {
            continue;
        }
        let atts = plan.attachments_of(pass);
        let has_touched = atts.iter().any(|a| !a.is_untouched());
        for a in atts {
            if has_touched && a.is_untouched() {
                continue;
            }
            if matches!(a.slot, Slot::Color(_)) {
                let bid = textures.get(&a.tex).map_or(a.tex, |r| r.barrier_id);
                non_kpass_bids.insert(bid);
            }
        }
    }
    filter_candidates(
        plan.passes.len(),
        |i| plan.passes[i].kind,
        Some(clear_fold),
        &mut candidates,
        &mut non_kpass_bids,
    );
    let mut count = 0usize;
    for (idx, _, _, active) in candidates {
        if active {
            count += 1;
        } else {
            is_kpass[idx] = false;
        }
    }
    if crate::diag("kpass") && count > 0 {
        eprintln!("DIAG kpass selected {count}/{n} passes");
    }
    KpassPlan { is_kpass }
}

#[cfg(test)]
mod tests;
