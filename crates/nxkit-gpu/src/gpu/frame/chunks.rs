//! The cut of a frame into chunks (`weights_of`, `lead_chunk`) and the encode of one chunk (`run_chunk`).

use super::*;
use crate::encode::EncodeCtx;

/// Per-pass Metal encoder setup weight relative to one command, reflecting ~24x higher setup cost than a single draw.
const PASS_BASE_WEIGHT: u32 = 24;

/// Computes pass weights and cuts a frame into `1..=max_parts` chunks scaled by draw count.
pub(super) fn split_frame(
    plan: &PassPlan,
    draw_count: usize,
    max_parts: usize,
) -> (Vec<u32>, Vec<usize>, bool) {
    if plan.passes.is_empty() {
        return (Vec::new(), Vec::new(), false);
    }
    let weights = weights_of(plan);
    let kinds: Vec<PassKind> = plan.passes.iter().map(|p| p.kind).collect();
    let parts = draw_count.div_ceil(250).clamp(2.min(max_parts), max_parts);
    let (ends, stream) =
        split_chunks_with_kinds(&weights, &kinds, parts, max_parts + 3, stream_enabled());
    (weights, ends, stream)
}

/// The weight of each pass of the plan for the cut into chunks: pass overhead plus its commands.
pub(super) fn weights_of(plan: &PassPlan) -> Vec<u32> {
    plan.passes
        .iter()
        .map(|p| match p.kind {
            PassKind::Sync | PassKind::Present => 1,
            _ => p.cmds.len() as u32 + PASS_BASE_WEIGHT,
        })
        .collect()
}

/// Whether the encode streams its command buffers (`NXKIT_STREAM_COMMIT`, on unless `0`): the first command buffers of
/// a frame are committed as soon as they are encoded, while the others are encoded.
pub(super) fn stream_enabled() -> bool {
    crate::settings::env().stream_commit
}

/// The share of the weight of a frame that its lead chunk takes at least: one in this many.
pub(super) const LEAD_SHARE: u64 = 6;

/// Minimum passes guaranteed in the lead chunk before mega-pass capping triggers.
const LEAD_MIN_PASSES: usize = 1;

/// Maximum passes allowed in the streamed lead chunk so GPU work keeps busy across chunk commit.
const LEAD_MAX_PASSES: usize = 36;

/// The frames with fewer passes than this are not streamed: their encode is short.
pub(super) const STREAM_MIN_PASSES: usize = 8;

fn snaps_between_compute(kinds: &[PassKind], boundary: usize) -> bool {
    boundary > 0
        && kinds.get(boundary - 1) == Some(&PassKind::Compute)
        && kinds.get(boundary) == Some(&PassKind::Compute)
}

fn snap_compute_boundaries(weights: &[u32], kinds: &[PassKind], ends: &mut Vec<usize>) {
    if kinds.len() != weights.len() || ends.len() < 2 {
        return;
    }
    let last_idx = ends.len() - 1;
    let mut prev = 0usize;
    for i in 0..last_idx {
        let e = ends[i];
        let next = ends[i + 1];
        if snaps_between_compute(kinds, e) {
            let lo = prev + 1;
            let hi = next.saturating_sub(1);
            let max_d = e.saturating_sub(lo).max(hi.saturating_sub(e));
            let mut chosen = e;
            for d in 1..=max_d {
                if e + d <= hi && !snaps_between_compute(kinds, e + d) {
                    chosen = e + d;
                    break;
                }
                if e >= lo + d && !snaps_between_compute(kinds, e - d) {
                    chosen = e - d;
                    break;
                }
            }
            ends[i] = chosen;
        }
        prev = ends[i];
    }
    ends.dedup();
}

/// Cuts `weights` into chunks and decides whether to stream the lead prefix (`ends[0]`). When streaming, chooses a
/// small lead prefix (`<= LEAD_MAX_PASSES`) and splits the remaining passes across worker threads while snapping tail
/// cuts away from the middle of consecutive compute runs.
pub(super) fn split_chunks_with_kinds(
    weights: &[u32],
    kinds: &[PassKind],
    parts: usize,
    max_buffers: usize,
    stream: bool,
) -> (Vec<usize>, bool) {
    if weights.is_empty() {
        return (Vec::new(), false);
    }
    if stream && weights.len() >= STREAM_MIN_PASSES && parts >= 2 {
        let total: u64 = weights.iter().map(|w| u64::from(*w)).sum();
        let want = total.div_ceil(LEAD_SHARE).max(1);
        let (mut acc, mut lead) = (0u64, 0usize);
        for (i, &w) in weights.iter().enumerate().take(LEAD_MAX_PASSES) {
            let wu = u64::from(w);
            if i >= LEAD_MIN_PASSES && acc + wu > want.saturating_mul(2) {
                break;
            }
            acc += wu;
            lead = i + 1;
            if acc >= want {
                break;
            }
        }
        if lead > 0 && lead < weights.len() {
            let tail_parts = parts
                .saturating_sub(1)
                .min(max_buffers.saturating_sub(2))
                .max(1);
            let mut ends = Vec::with_capacity(1 + tail_parts);
            ends.push(lead);
            for e in jobs::split(&weights[lead..], tail_parts) {
                ends.push(lead + e);
            }
            snap_compute_boundaries(weights, kinds, &mut ends);
            if ends.len() < max_buffers {
                return (ends, true);
            }
        }
    }
    let mut ends = jobs::split(weights, parts);
    snap_compute_boundaries(weights, kinds, &mut ends);
    (ends, false)
}

#[cfg(test)]
pub(super) fn split_chunks(
    weights: &[u32],
    parts: usize,
    max_buffers: usize,
    stream: bool,
) -> (Vec<usize>, bool) {
    split_chunks_with_kinds(weights, &[], parts, max_buffers, stream)
}

/// Ensures a small lead chunk stands at the front of `ends` (the end of each chunk): the first passes up to about one
/// in [`LEAD_SHARE`] of the weight, or the existing first chunk when it is already small enough (`<= total / 4`) to
/// stream directly. Returns true when streaming is worthwhile and fits `max_buffers`.
#[cfg(test)]
pub(super) fn lead_chunk(weights: &[u32], ends: &mut Vec<usize>, max_buffers: usize) -> bool {
    if weights.len() < STREAM_MIN_PASSES || ends.len() < 2 {
        return false;
    }
    let total: u64 = weights.iter().map(|w| u64::from(*w)).sum();
    let want = total.div_ceil(LEAD_SHARE).max(1);
    let (mut acc, mut lead) = (0u64, 0usize);
    for (i, &w) in weights.iter().enumerate().take(LEAD_MAX_PASSES) {
        let w = u64::from(w);
        if i >= LEAD_MIN_PASSES && acc + w > want.saturating_mul(2) {
            break;
        }
        acc += w;
        lead = i + 1;
        if acc >= want {
            break;
        }
    }
    if lead < ends[0] {
        if 2 + ends.len() > max_buffers {
            return false;
        }
        ends.insert(0, lead);
        return true;
    }
    let first_weight: u64 = weights[..ends[0]].iter().map(|w| u64::from(*w)).sum();
    first_weight <= total / 4 && ends.len() < max_buffers
}

/// Recomputes chunk weights and ends over `pass_merge.order` when passes were hoisted, merged, or moved to `kpass`.
pub(super) fn rechunk(
    plan: &PassPlan,
    pass_merge: &crate::passmerge::PassMerge,
    is_kpass: &[bool],
    weights: &[u32],
    ends: &[usize],
    stream: bool,
) -> (Vec<u32>, Vec<usize>) {
    let has_kpass = is_kpass.iter().any(|&k| k);
    if (!pass_merge.has_changes() && !has_kpass) || ends.is_empty() {
        return (weights.to_vec(), ends.to_vec());
    }
    let cw: Vec<u32> = pass_merge
        .order
        .iter()
        .map(|&idx| {
            let base = weights.get(idx).copied().unwrap_or(1);
            let extra: u32 = pass_merge
                .tails(idx)
                .iter()
                .map(|&t| weights.get(t).copied().unwrap_or(0))
                .sum();
            base.saturating_add(extra)
        })
        .collect();
    let ck: Vec<PassKind> = pass_merge
        .order
        .iter()
        .map(|&idx| {
            if is_kpass.get(idx).copied().unwrap_or(false) {
                PassKind::Compute
            } else {
                plan.passes[idx].kind
            }
        })
        .collect();
    let (mut ce, _) = split_chunks_with_kinds(&cw, &ck, ends.len(), ends.len() + 1, stream);
    while ce.len() < ends.len() {
        ce.push(pass_merge.order.len());
    }
    (cw, ce)
}

/// Splits `pass_merge.order[lead_end..]` across `tail_parts` chunks using `weights` once the lead prefix has
/// already been encoded and committed ahead of tail draw preparation. Returns relative weights and end indices.
#[cfg(test)]
pub(super) fn rechunk_tail(
    plan: &PassPlan,
    pass_merge: &crate::passmerge::PassMerge,
    is_kpass: &[bool],
    weights: &[u32],
    lead_end: usize,
    tail_parts: usize,
) -> (Vec<u32>, Vec<usize>) {
    let tail_order = pass_merge.order.get(lead_end..).unwrap_or(&[]);
    if tail_order.is_empty() || tail_parts == 0 {
        return (Vec::new(), Vec::new());
    }
    let cw: Vec<u32> = tail_order
        .iter()
        .map(|&idx| {
            let base = weights.get(idx).copied().unwrap_or(1);
            let extra: u32 = pass_merge
                .tails(idx)
                .iter()
                .map(|&t| weights.get(t).copied().unwrap_or(0))
                .sum();
            base.saturating_add(extra)
        })
        .collect();
    let ck: Vec<PassKind> = tail_order
        .iter()
        .map(|&idx| {
            if is_kpass.get(idx).copied().unwrap_or(false) {
                PassKind::Compute
            } else {
                plan.passes[idx].kind
            }
        })
        .collect();
    let (mut ce, _) = split_chunks_with_kinds(&cw, &ck, tail_parts, tail_parts + 1, false);
    while ce.len() < tail_parts {
        ce.push(tail_order.len());
    }
    (cw, ce)
}

pub(super) fn prepare_chunks(
    ctx: &Context,
    n: usize,
    tables: &mut Vec<Tables>,
    scratches: &mut Vec<crate::encode::ChunkScratch>,
) -> Result<()> {
    while tables.len() < n {
        tables.push(Tables::new(ctx)?);
    }
    if scratches.len() < n {
        scratches.resize_with(n, Default::default);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_chunk(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    cs: &mut crate::encode::ChunkScratch,
    scratch: &Scratch,
    keep: &Arc<Keep>,
    indices: &[usize],
) -> (EncodeStats, Vec<TexId>) {
    nxkit_metal::autorelease_pool(|| run_chunk_inner(sh, cb, tables, cs, scratch, keep, indices))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_chunk_inner(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    cs: &mut crate::encode::ChunkScratch,
    scratch: &Scratch,
    keep: &Arc<Keep>,
    indices: &[usize],
) -> (EncodeStats, Vec<TexId>) {
    let mut stats = EncodeStats::default();
    let mut copied = Vec::new();
    cb.retain(keep.clone());
    if let (Some(p), Some(&first_idx)) = (sh.prof, indices.first()) {
        p.chunk_start(first_idx);
    }
    cs.reset_frame();
    let mut pos = 0usize;
    while pos < indices.len() {
        let index = indices[pos];
        let Some(pass) = sh.plan.passes.get(index) else {
            pos += 1;
            continue;
        };
        match pass.kind {
            PassKind::Render => {
                if sh.is_kpass.get(index).copied().unwrap_or(false) {
                    let mut end = pos + 1;
                    while end < indices.len() {
                        let next_idx = indices[end];
                        let is_kp = sh.is_kpass.get(next_idx).copied().unwrap_or(false);
                        let is_sync = sh
                            .plan
                            .passes
                            .get(next_idx)
                            .is_some_and(|p| p.kind == PassKind::Sync);
                        if !is_kp && !is_sync {
                            break;
                        }
                        end += 1;
                    }
                    crate::kpass::encode_run(
                        sh,
                        cb,
                        tables,
                        scratch,
                        cs,
                        &indices[pos..end],
                        &mut stats,
                    );
                    pos = end;
                } else if let Some(batch) = crate::encode::try_batch(
                    sh,
                    cb,
                    &tables.vertex,
                    scratch,
                    &indices[pos..],
                    &mut stats,
                ) {
                    let count = batch.len();
                    for (bidx, pre) in batch {
                        if let Some(bpass) = sh.plan.passes.get(bidx) {
                            crate::encode::render_pass_with_pre(
                                sh,
                                cb,
                                tables,
                                scratch,
                                cs,
                                bidx,
                                bpass,
                                Some(pre),
                                &mut stats,
                            );
                        }
                    }
                    pos += count;
                } else {
                    render_pass(sh, cb, tables, scratch, cs, index, pass, &mut stats);
                    pos += 1;
                }
            }
            PassKind::Compute => {
                let mut end = pos + 1;
                if !crate::nanscan::active() {
                    while end < indices.len() {
                        let prev_idx = indices[end - 1];
                        let next_idx = indices[end];
                        if let Some(prev) = sh.plan.passes.get(prev_idx)
                            && prev.kind == PassKind::Compute
                            && crate::passes::has_native_anchor(sh, prev)
                        {
                            break;
                        }
                        let Some(next) = sh.plan.passes.get(next_idx) else {
                            break;
                        };
                        if !matches!(next.kind, PassKind::Compute | PassKind::Sync) {
                            break;
                        }
                        end += 1;
                    }
                }
                let compute_count = indices[pos..end]
                    .iter()
                    .filter(|&&i| {
                        sh.plan
                            .passes
                            .get(i)
                            .is_some_and(|p| p.kind == PassKind::Compute)
                    })
                    .count();
                if compute_count >= 2 {
                    crate::passes::compute_run(
                        sh,
                        cb,
                        tables,
                        scratch,
                        &indices[pos..end],
                        &mut stats,
                    );
                } else {
                    compute_pass(sh, cb, tables, scratch, index, pass, &mut stats);
                }
                pos = end;
            }
            PassKind::Copy => {
                compute_pass(sh, cb, tables, scratch, index, pass, &mut stats);
                pos += 1;
            }
            PassKind::CpuRead => {
                copied.extend(cpu_read(sh, cb, scratch, index, pass, &mut stats));
                pos += 1;
            }
            PassKind::Sync | PassKind::Present => pos += 1,
        }
    }
    (stats, copied)
}

pub(super) type ChunkItem<'a> = (
    usize,
    &'a mut CommandBuffer,
    &'a [usize],
    &'a Tables,
    &'a mut crate::encode::ChunkScratch,
);

pub(super) type Mirrored = (Vec<TexId>, Vec<(u64, u64)>);

/// Executes all chunk encode jobs, running end-of-frame copy-back in parallel on `tail_cb` when safe.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_chunks_with_copyback<'a>(
    threads: usize,
    t_chunks: Instant,
    stream_ahead: bool,
    items: Vec<(u64, ChunkItem<'a>)>,
    run_chunk_job: impl Fn(ChunkItem<'a>) -> ((EncodeStats, Vec<TexId>), ChunkTiming) + Sync,
    tail_cb: Option<(
        &mut CommandBuffer,
        crate::gpu::handles::copyback::CopyBackCx<'_>,
    )>,
    scratch: &Scratch,
    keep: &Arc<Keep>,
    view: &dyn EncodeView,
    textures: &FastMap<TexId, Res>,
    dirty: &FastMap<TexId, (crate::upload::Dirty, usize)>,
    pools: &Arc<GuestPools>,
    stats: &mut EncodeStats,
) -> (Option<Mirrored>, Vec<TexId>) {
    let run_items = || {
        if stream_ahead {
            jobs::run_all_lead_prioritized(threads, items, &run_chunk_job)
        } else {
            jobs::run_all_prioritized(threads, items, &run_chunk_job)
        }
    };
    let (results, cb_parallel_out) = if let Some((tail, cb_cx)) = tail_cb {
        tail.retain(keep.clone());
        // The copy-back runs on a thread of the side pool beside the chunks: no thread is made for a frame.
        let (results, cb_res) = nxkit_metal::thread::Pool::side().join(run_items, || {
            nxkit_metal::autorelease_pool(|| {
                let t_cb = Instant::now();
                let mut cb_stats = EncodeStats::default();
                let r = crate::gpu::handles::copyback::copy_back_written_with(
                    cb_cx,
                    tail,
                    scratch,
                    view,
                    textures,
                    dirty,
                    &[],
                    (pools.as_ref(), &mut cb_stats),
                    None,
                );
                (r, cb_stats, nanos(t_cb, Instant::now()))
            })
        });
        (results, Some(cb_res))
    } else {
        (run_items(), None)
    };
    stats.chunks_ns = nanos(t_chunks, Instant::now());
    let mut copied_back = Vec::new();
    let mut timings = Vec::with_capacity(results.len());
    for ((s, copied), timing) in results {
        stats.add(&s);
        copied_back.extend(copied);
        timings.push(timing);
    }
    CHUNKS.with(|c| *c.borrow_mut() = timings);
    let parallel_res = cb_parallel_out.map(|(r, cb_stats, cb_ns)| {
        stats.add(&cb_stats);
        PHASES.with(|p| p.borrow_mut()[1] = cb_ns);
        r
    });
    (parallel_res, copied_back)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_copyback(
    gpu: &mut Gpu,
    parallel_res: Option<Mirrored>,
    last_cb: Option<&mut CommandBuffer>,
    scratch: &Scratch,
    view: &dyn EncodeView,
    textures: &FastMap<TexId, Res>,
    dirty: &FastMap<TexId, (crate::upload::Dirty, usize)>,
    copied_back: &[TexId],
    pools: &GuestPools,
    stats: &mut EncodeStats,
    prof: Option<&crate::passprof::FrameProf>,
) -> Mirrored {
    if let Some(r) = parallel_res {
        return r;
    }
    let Some(cb) = last_cb.filter(|_| !dirty.is_empty()) else {
        return Default::default();
    };
    let t_cb = Instant::now();
    let r = crate::gpu::handles::copyback::copy_back_written_with(
        crate::gpu::handles::copyback::CopyBackCx::from_gpu(gpu),
        cb,
        scratch,
        view,
        textures,
        dirty,
        copied_back,
        (pools, stats),
        prof,
    );
    PHASES.with(|p| p.borrow_mut()[1] = nanos(t_cb, Instant::now()));
    r
}
