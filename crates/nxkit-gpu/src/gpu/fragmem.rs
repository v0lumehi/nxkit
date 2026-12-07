//! Per-pass fragment memory-write hazard planning (`frag_mem_barrier`).
//!
//! Tracks exact `(address, end)` storage-buffer ranges written by fragment shaders (`writes_memory`) so later
//! passes that do not read or copy overlapping guest ranges omit unnecessary `Stages::FRAGMENT` device barriers.
//! Falls back conservatively when any stage binds `GmemLog`/`Geometry`/writable buffer images,
//! or when a writable `sbuf` slot's address/size is unavailable.

use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{PassKind, PassPlan};

use crate::detail::{CopyKind, DrawArgs, FrameDetail, Stage};
use crate::fastmap::FastMap;
use crate::ordinal::Ordinal;
use crate::programs::{BindKind, Programs, StageProgram};

#[derive(Clone, Copy)]
struct FragWrite {
    exec_pos: usize,
    start: u64,
    end: u64,
}

fn overlaps(
    writes: &[FragWrite],
    bounds: (u64, u64),
    reader_pos: usize,
    start: u64,
    end: u64,
) -> bool {
    start < end
        && start < bounds.1
        && bounds.0 < end
        && writes
            .iter()
            .any(|w| w.exec_pos < reader_pos && w.start < end && start < w.end)
}

fn span_overlaps(
    writes: &[FragWrite],
    bounds: (u64, u64),
    reader_pos: usize,
    addr: u64,
    bytes: u64,
) -> bool {
    overlaps(writes, bounds, reader_pos, addr, addr.saturating_add(bytes))
}

fn bufs_overlap(
    writes: &[FragWrite],
    bounds: (u64, u64),
    reader_pos: usize,
    bufs: &[crate::detail::UboDetail],
) -> bool {
    bufs.iter()
        .any(|b| span_overlaps(writes, bounds, reader_pos, b.address, u64::from(b.size)))
}

#[derive(Clone, Copy, Default)]
struct StageMeta {
    writes_memory: bool,
    non_sbuf_write: bool,
    has_gmem_or_geom: bool,
    rw_sbuf_mask: u32,
}

/// Persistent cross-frame cache of shader [`StageMeta`] declarations for [`pass_frag_mem_barriers`].
#[derive(Default)]
pub(crate) struct FragMemCache {
    by_key: [FastMap<String, StageMeta>; 2],
    by_ptr: FastMap<(usize, bool), StageMeta>,
}

impl FragMemCache {
    /// Clears all cached shader metadata (called on shader hot-swap).
    pub(crate) fn clear(&mut self) {
        self.by_key[0].clear();
        self.by_key[1].clear();
        self.by_ptr.clear();
    }
}

fn stage_meta_of(p: &StageProgram) -> StageMeta {
    let mut meta = StageMeta {
        writes_memory: p.writes_memory,
        non_sbuf_write: false,
        has_gmem_or_geom: false,
        rw_sbuf_mask: 0,
    };
    for b in &p.binds {
        match b.kind {
            BindKind::GmemLog | BindKind::Geometry => {
                meta.has_gmem_or_geom = true;
                if p.writes_memory {
                    meta.non_sbuf_write = true;
                }
            }
            BindKind::Img => {
                if p.writes_memory && b.img.is_some_and(|i| i.buffer && i.writes()) {
                    meta.non_sbuf_write = true;
                }
            }
            BindKind::Sbuf if p.writes_memory && b.rw => {
                if b.reg < 32 {
                    meta.rw_sbuf_mask |= 1u32 << b.reg;
                } else {
                    meta.non_sbuf_write = true;
                }
            }
            _ => {}
        }
    }
    meta
}

fn stage_meta(
    cache: &mut FragMemCache,
    programs: &Programs,
    key: &str,
    kptr: usize,
    vertex: bool,
) -> StageMeta {
    if let Some(&m) = cache.by_ptr.get(&(kptr, vertex)) {
        return m;
    }
    let key_map = &mut cache.by_key[usize::from(vertex)];
    let m = if let Some(&m) = key_map.get(key) {
        m
    } else {
        let m = programs
            .stage(key, vertex)
            .map_or_else(|_| StageMeta::default(), |p| stage_meta_of(&p));
        key_map.insert(key.to_owned(), m);
        m
    };
    cache.by_ptr.insert((kptr, vertex), m);
    m
}

fn copy_touches_write(
    detail: &FrameDetail,
    ci: u32,
    ords: &[Ordinal],
    writes: &[FragWrite],
    bounds: (u64, u64),
    reader_pos: usize,
) -> bool {
    let Some(c_idx) = ords.get(ci as usize).map(|o| o.copy as usize) else {
        return false;
    };
    let Some(c) = detail.copies.get(c_idx) else {
        return true;
    };
    match c.kind {
        CopyKind::BufferToBuffer => {
            span_overlaps(writes, bounds, reader_pos, c.src_addr, c.bytes)
                || span_overlaps(writes, bounds, reader_pos, c.dst_addr, c.bytes)
        }
        CopyKind::BufferFill => span_overlaps(writes, bounds, reader_pos, c.dst_addr, c.bytes),
        CopyKind::BufferToTexture | CopyKind::TextureToBuffer => {
            let span = c
                .image_stride
                .max(c.row_stride.saturating_mul(u64::from(c.size[1].max(1))))
                .saturating_mul(u64::from(c.size[2].max(1)))
                .max(4096);
            (c.buffer != 0 && span_overlaps(writes, bounds, reader_pos, c.buffer, span))
                || (c.src_addr != 0 && span_overlaps(writes, bounds, reader_pos, c.src_addr, span))
                || (c.dst_addr != 0 && span_overlaps(writes, bounds, reader_pos, c.dst_addr, span))
        }
        _ => false,
    }
}

fn draw_touches_write(
    d: &crate::detail::DrawDetail,
    writes: &[FragWrite],
    bounds: (u64, u64),
    reader_pos: usize,
) -> bool {
    if bufs_overlap(writes, bounds, reader_pos, &d.ubos)
        || bufs_overlap(writes, bounds, reader_pos, &d.sbufs)
    {
        return true;
    }
    if d.streams
        .iter()
        .any(|s| span_overlaps(writes, bounds, reader_pos, s.address, s.size))
    {
        return true;
    }
    match d.args {
        DrawArgs::Indexed {
            index_type,
            address,
            count,
            ..
        } => {
            let elem = match index_type {
                1 => 1u64,
                2 => 2,
                _ => 4,
            };
            span_overlaps(
                writes,
                bounds,
                reader_pos,
                address,
                u64::from(count).saturating_mul(elem).max(4),
            )
        }
        DrawArgs::ArraysIndirect { indirect } => {
            span_overlaps(writes, bounds, reader_pos, indirect, 16)
        }
        DrawArgs::IndexedIndirect { indirect, .. } => {
            span_overlaps(writes, bounds, reader_pos, indirect, 20)
        }
        DrawArgs::MultiIndirectCount {
            indirect,
            count,
            max,
            stride,
            ..
        } => {
            let bytes =
                u64::from(max.min(crate::geometry::MAX_MULTI)).saturating_mul(stride.max(20));
            span_overlaps(writes, bounds, reader_pos, indirect, bytes)
                || span_overlaps(writes, bounds, reader_pos, count, 4)
        }
        DrawArgs::MeshTasksIndirect { indirect } => {
            span_overlaps(writes, bounds, reader_pos, indirect, 8)
        }
        DrawArgs::Arrays { .. } | DrawArgs::MeshTasks { .. } => false,
    }
}

/// Computes `out[pass_index]` = true when `pass_index` must include `Stages::FRAGMENT` in `after`
/// because an earlier render pass wrote fragment memory (`sbuf`, `gmem_log`, or `geometry`) that may overlap,
/// without requiring `PassMerge` (safe because every `writes_memory` pass is a scheduling anchor).
pub(super) fn pass_frag_mem_raw(
    cache: &mut FragMemCache,
    programs: &Programs,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
) -> Vec<bool> {
    pass_frag_mem_inner(cache, programs, frame, plan, detail, ords, None)
}

/// Propagates `frag_mem_barrier` flags from merged tail passes onto their head pass.
pub(super) fn fold_merged_tails(out: &mut [bool], tails: &FastMap<usize, Vec<usize>>) {
    for (&pi, t) in tails {
        if !out[pi] && t.iter().any(|&ti| out.get(ti).copied().unwrap_or(false)) {
            out[pi] = true;
        }
    }
}

/// Computes `out[pass_index]` = true when `pass_index` must include `Stages::FRAGMENT` in `after`
/// because an earlier render pass wrote fragment memory (`sbuf`, `gmem_log`, or `geometry`) that may overlap.
#[cfg(test)]
pub(super) fn pass_frag_mem_barriers(
    cache: &mut FragMemCache,
    programs: &Programs,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    pass_merge: &crate::passmerge::PassMerge,
) -> Vec<bool> {
    let order =
        (pass_merge.order.len() == plan.passes.len()).then_some(pass_merge.order.as_slice());
    let mut out = pass_frag_mem_inner(cache, programs, frame, plan, detail, ords, order);
    fold_merged_tails(&mut out, &pass_merge.tails);
    out
}

fn pass_frag_mem_inner(
    cache: &mut FragMemCache,
    programs: &Programs,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    order: Option<&[usize]>,
) -> Vec<bool> {
    let n = plan.passes.len();
    let out = vec![false; n];
    if n == 0 || detail.draws.is_empty() {
        return out;
    }
    cache.by_ptr.clear();
    let mut writer_ptrs: crate::fastmap::FastSet<usize> = crate::fastmap::FastSet::default();
    let has_frag_keys = !detail.frag_keys.is_empty();
    if has_frag_keys {
        let mut prev = 0usize;
        for k in &detail.frag_keys {
            let kptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
            if kptr == prev {
                continue;
            }
            prev = kptr;
            if stage_meta(cache, programs, k, kptr, false).writes_memory {
                writer_ptrs.insert(kptr);
            }
        }
        if writer_ptrs.is_empty() {
            return out;
        }
    }
    let mut exec_of = vec![0usize; n];
    if let Some(ord) = order {
        for (pos, &pi) in ord.iter().enumerate() {
            exec_of[pi] = pos;
        }
    } else {
        for (pi, slot) in exec_of.iter_mut().enumerate() {
            *slot = pi;
        }
    }

    let mut prev_fs: (usize, StageMeta) = (0, StageMeta::default());
    let mut prev_non_writer = 0usize;
    let mut writes: Vec<FragWrite> = Vec::new();
    let mut conservative_from: Option<usize> = None;
    let mut seen_draws = [(0usize, usize::MAX); 256];

    // Scan passes in execution order (`ep = 0..n`): once `conservative_from = Some(ep)` is set,
    // later passes (`ep' > ep`) unconditionally need a barrier and earlier passes (`ep' <= ep`)
    // never depend on writes at `ep' >= ep`, so scanning further draws is dead work.
    for ep in 0..n {
        let pi = order.map_or(ep, |ord| ord[ep]);
        let p = &plan.passes[pi];
        if p.kind != PassKind::Render {
            continue;
        }
        let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
        let end = ords
            .get(p.cmds.end as usize)
            .map_or(first, |o| o.draw as usize)
            .max(first);
        let Some(draws) = detail.draws.get(first..end) else {
            continue;
        };
        let mut prev_ptr = 0usize;
        for d in draws {
            let dptr = std::sync::Arc::as_ptr(d) as usize;
            if dptr == prev_ptr {
                continue;
            }
            prev_ptr = dptr;
            let Some(k) = d.program.fragment.as_ref().filter(|k| !k.is_empty()) else {
                continue;
            };
            let kptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
            if has_frag_keys {
                if kptr == prev_non_writer {
                    continue;
                }
                if !writer_ptrs.contains(&kptr) {
                    prev_non_writer = kptr;
                    continue;
                }
            }
            let dslot = dptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56;
            if seen_draws[dslot] == (dptr, pi) {
                continue;
            }
            seen_draws[dslot] = (dptr, pi);
            let meta = if kptr == prev_fs.0 {
                prev_fs.1
            } else {
                let m = stage_meta(cache, programs, k, kptr, false);
                prev_fs = (kptr, m);
                m
            };
            if !meta.writes_memory {
                continue;
            }
            if meta.non_sbuf_write {
                conservative_from = Some(ep);
                break;
            }
            let mut mask = meta.rw_sbuf_mask;
            while mask != 0 {
                let reg = mask.trailing_zeros();
                mask &= mask - 1;
                if let Some(sb) = d
                    .sbufs
                    .iter()
                    .find(|s| s.stage == Stage::Fragment && s.slot == reg && s.size > 0)
                {
                    let end_addr = sb.address.saturating_add(u64::from(sb.size));
                    if !writes
                        .iter()
                        .any(|w| w.exec_pos == ep && w.start == sb.address && w.end == end_addr)
                    {
                        writes.push(FragWrite {
                            exec_pos: ep,
                            start: sb.address,
                            end: end_addr,
                        });
                    }
                } else {
                    conservative_from = Some(ep);
                    break;
                }
            }
            if conservative_from.is_some() {
                break;
            }
        }
        if conservative_from.is_some() {
            break;
        }
    }

    evaluate_passes(
        programs,
        frame,
        plan,
        detail,
        ords,
        &exec_of,
        &writes,
        conservative_from,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_passes(
    programs: &Programs,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    exec_of: &[usize],
    writes: &[FragWrite],
    conservative_from: Option<usize>,
    stage_cache: &mut FragMemCache,
) -> Vec<bool> {
    let n = plan.passes.len();
    let mut out = vec![false; n];
    if writes.is_empty() && conservative_from.is_none() {
        return out;
    }
    let min_write_ep = writes.iter().map(|w| w.exec_pos).min();
    let bounds = writes.iter().fold((u64::MAX, 0u64), |(lo, hi), w| {
        (lo.min(w.start), hi.max(w.end))
    });
    for (pi, p) in plan.passes.iter().enumerate() {
        let ep = exec_of[pi];
        if conservative_from.is_some_and(|c| ep > c) {
            out[pi] = true;
            continue;
        }
        if !min_write_ep.is_some_and(|m| m < ep) {
            continue;
        }
        let mut hit = false;
        match p.kind {
            PassKind::Render => {
                let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
                let end = ords
                    .get(p.cmds.end as usize)
                    .map_or(first, |o| o.draw as usize)
                    .max(first);
                let draws = detail.draws.get(first..end).unwrap_or(&[]);
                if !draws
                    .iter()
                    .any(|d| d.args.is_mesh() || d.args.is_indirect())
                {
                    continue;
                }
                let mut prev = [(0usize, false); 4];
                let mut prev_dptr = 0usize;
                let mut last_combo = ((usize::MAX, 0usize, 0usize, 0usize), false);
                for d in draws {
                    let dptr = std::sync::Arc::as_ptr(d) as usize;
                    if dptr == prev_dptr {
                        continue;
                    }
                    prev_dptr = dptr;
                    if draw_touches_write(d, writes, bounds, ep) {
                        hit = true;
                        break;
                    }
                    let key_ptr = |k: Option<&std::sync::Arc<str>>| {
                        k.filter(|k| !k.is_empty())
                            .map_or(0, |k| std::sync::Arc::as_ptr(k).cast::<u8>() as usize)
                    };
                    let combo = (
                        key_ptr(Some(&d.program.vertex).filter(|k| !k.is_empty())),
                        key_ptr(d.program.fragment.as_ref()),
                        key_ptr(d.program.task.as_ref()),
                        key_ptr(d.program.mesh.as_ref()),
                    );
                    let gmem = if combo == last_combo.0 {
                        last_combo.1
                    } else {
                        let stages = [
                            (Some(&d.program.vertex).filter(|k| !k.is_empty()), true),
                            (d.program.fragment.as_ref().filter(|k| !k.is_empty()), false),
                            (d.program.task.as_ref().filter(|k| !k.is_empty()), false),
                            (d.program.mesh.as_ref().filter(|k| !k.is_empty()), false),
                        ];
                        let any = stages.into_iter().enumerate().any(|(si, (key, vertex))| {
                            let Some(k) = key else { return false };
                            let ptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
                            if prev[si].0 == ptr {
                                return prev[si].1;
                            }
                            let g =
                                stage_meta(stage_cache, programs, k, ptr, vertex).has_gmem_or_geom;
                            prev[si] = (ptr, g);
                            g
                        });
                        last_combo = (combo, any);
                        any
                    };
                    if gmem {
                        hit = true;
                        break;
                    }
                }
            }
            PassKind::Compute => {
                let has_indirect = p.cmds.clone().any(|ci| {
                    matches!(frame.cmds.get(ci as usize), Some(Cmd::Dispatch { .. }))
                        && ords
                            .get(ci as usize)
                            .and_then(|o| detail.dispatches.get(o.dispatch as usize))
                            .is_some_and(|dd| dd.indirect.is_some())
                });
                if !has_indirect {
                    continue;
                }
                for ci in p.cmds.clone() {
                    if let Some(Cmd::Dispatch { .. }) = frame.cmds.get(ci as usize)
                        && let Some(di) = ords.get(ci as usize).map(|o| o.dispatch as usize)
                        && let Some(dd) = detail.dispatches.get(di)
                    {
                        if bufs_overlap(writes, bounds, ep, &dd.ubos)
                            || bufs_overlap(writes, bounds, ep, &dd.sbufs)
                            || dd
                                .indirect
                                .is_some_and(|ind| span_overlaps(writes, bounds, ep, ind, 12))
                        {
                            hit = true;
                            break;
                        }
                        let key = dd.program.as_str();
                        let gmem =
                            stage_meta(stage_cache, programs, key, key.as_ptr() as usize, false)
                                .has_gmem_or_geom;
                        if gmem {
                            hit = true;
                            break;
                        }
                    }
                }
            }
            PassKind::Copy => {
                for ci in p.cmds.clone() {
                    if matches!(frame.cmds.get(ci as usize), Some(Cmd::BufferCopy))
                        && copy_touches_write(detail, ci, ords, writes, bounds, ep)
                    {
                        hit = true;
                        break;
                    }
                }
            }
            _ => {}
        }
        out[pi] = hit;
    }

    out
}

#[cfg(test)]
#[path = "fragmem_tests.rs"]
mod tests;
