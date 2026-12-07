//! Parallel draw preparation (`draws::prepare`) for large render passes.

use std::ops::Range;
use std::sync::Arc;

use nxkit_metal::{ArgumentTable, RenderPass, Scratch};
use nxkit_nvn::passes::PassKind;

use crate::bindless::ScratchSink;
use crate::drawctx::{PassCtx, Prep, Shared};
use crate::draws::prepare;
use crate::fastmap::FastMap;
use crate::indirect::Prepass;
use crate::skip::Skip;
use crate::stats::{DrawClass, EncodeStats};

use super::emit::{Driven, emit, set_counting};
use super::{EncodeCtx, Tracker, disabled_in_pass, range_draws, setup, split};

/// Minimum draw count in a render pass before parallel `draws::prepare` slicing triggers.
const MIN_PREPREP_DRAWS: usize = 48;

/// Minimum draws prepared per parallel worker task.
const MIN_SLICE_DRAWS: u32 = 64;

/// Pre-prepared draw results stored by slice so chunk emission needs zero reallocation or copying.
pub(crate) struct PreppedPass {
    base_draw: u32,
    slice_len: u32,
    total_draws: usize,
    slices: Vec<Vec<Option<Result<Prep, Skip>>>>,
}

impl PreppedPass {
    /// Looks up pre-prepared draw `draw_idx`, returning `None` when skipped by disabled/ICB logic.
    pub(crate) fn get(&self, draw_idx: u32) -> Option<&Result<Prep, Skip>> {
        let off = draw_idx.checked_sub(self.base_draw)?;
        let si = (off / self.slice_len) as usize;
        let di = (off % self.slice_len) as usize;
        self.slices.get(si)?.get(di)?.as_ref()
    }

    /// Total draw count covered by this mega pass.
    pub(crate) fn total_draws(&self) -> usize {
        self.total_draws
    }
}

/// Pre-prepared draw results per pass index for mega render passes (`None` falls back to normal draw path).
pub(crate) type PreppedPasses = FastMap<usize, PreppedPass>;

struct SliceJob<'a> {
    pass_idx: usize,
    base_draw: u32,
    slice_len: u32,
    num_slices: usize,
    slice_idx: usize,
    total_draws: usize,
    pc: PassCtx,
    range: Range<u32>,
    skip: Option<Arc<Vec<bool>>>,
    sh: &'a Shared<'a>,
    scratch: &'a Scratch,
}

type EligiblePass = (PassCtx, Range<u32>, Option<Arc<Vec<bool>>>);

fn pass_eligible(sh: &Shared<'_>, idx: usize, tupscale_pinned: &[bool]) -> Option<EligiblePass> {
    if tupscale_pinned.get(idx).copied().unwrap_or(false) {
        return None;
    }
    let pass = sh.plan.passes.get(idx)?;
    if pass.kind != PassKind::Render || sh.clear_fold.skips(idx) {
        return None;
    }
    let range = range_draws(sh.ordinals, pass);
    if range.len() < MIN_PREPREP_DRAWS || split::needed(sh.detail, range.clone()) {
        return None;
    }
    let mut skip = disabled_in_pass(sh.frame, pass, &range);
    let mut n = range.start;
    while n < range.end {
        if let Some(run) = sh.run_at.get(&n)
            && n + run.draws <= range.end
        {
            let v = skip.get_or_insert_with(|| vec![false; range.len()]);
            for k in n..n + run.draws {
                v[(k - range.start) as usize] = true;
            }
            n += run.draws;
        } else {
            n += 1;
        }
    }
    let pc = setup::pass_ctx(sh, pass).ok()?;
    Some((pc, range, skip.map(Arc::new)))
}

/// Pre-prepares draws of eligible mega render passes across worker threads with reusable per-slice scratch.
pub(crate) fn prepare_mega_passes(
    sh: &Shared<'_>,
    scratch: &Scratch,
    threads: usize,
    tupscale_pinned: &[bool],
    scratches: &mut Vec<super::ChunkScratch>,
) -> PreppedPasses {
    if threads <= 1
        || sh.has_captures
        || sh.draw_diag_any
        || sh.has_trace_fs
        || crate::patch::pass_on()
        || crate::patch::draw_on()
    {
        return PreppedPasses::default();
    }
    let mut jobs: Vec<(u64, SliceJob<'_>)> = Vec::new();
    for idx in 0..sh.plan.passes.len() {
        let Some((pc, range, skip)) = pass_eligible(sh, idx, tupscale_pinned) else {
            continue;
        };
        let total_draws = range.len();
        let slice_len = (total_draws.div_ceil(threads.max(1)) as u32).max(MIN_SLICE_DRAWS);
        let num_slices = total_draws.div_ceil(slice_len as usize);
        let base_draw = range.start;
        let mut s = range.start;
        let mut slice_idx = 0usize;
        while s < range.end {
            let e = s.saturating_add(slice_len).min(range.end);
            jobs.push((
                u64::from(e - s),
                SliceJob {
                    pass_idx: idx,
                    base_draw,
                    slice_len,
                    num_slices,
                    slice_idx,
                    total_draws,
                    pc: pc.clone(),
                    range: s..e,
                    skip: skip.clone(),
                    sh,
                    scratch,
                },
            ));
            s = e;
            slice_idx += 1;
        }
    }
    if jobs.is_empty() {
        return PreppedPasses::default();
    }
    if scratches.len() < jobs.len() {
        scratches.resize_with(jobs.len(), Default::default);
    }
    let job_items: Vec<_> = jobs
        .into_iter()
        .zip(&mut scratches[..])
        .map(|((w, job), cs)| (w, (job, cs)))
        .collect();
    let slices = crate::jobs::run_all_prioritized(threads, job_items, |(job, cs)| {
        cs.reset_frame();
        let mut out = Vec::with_capacity(job.range.len());
        for n in job.range {
            if job
                .skip
                .as_ref()
                .is_some_and(|s| s[(n - job.base_draw) as usize])
            {
                out.push(None);
                continue;
            }
            let res = match job.sh.detail.draws.get(n as usize) {
                Some(d) => prepare(
                    job.sh,
                    &job.pc,
                    d,
                    &mut ScratchSink::new(job.scratch, job.sh.uploaded, Some(&mut cs.memo))
                        .with_preloaded(job.sh.preloaded),
                    &mut cs.stages,
                    false,
                    None,
                    false,
                ),
                None => Err(Skip::Detail),
            };
            out.push(Some(res));
        }
        (
            job.pass_idx,
            job.base_draw,
            job.slice_len,
            job.num_slices,
            job.slice_idx,
            job.total_draws,
            out,
        )
    });
    let mut out = PreppedPasses::default();
    for (idx, base_draw, slice_len, num_slices, slice_idx, total_draws, slice) in slices {
        let entry = out.entry(idx).or_insert_with(|| PreppedPass {
            base_draw,
            slice_len,
            total_draws,
            slices: (0..num_slices).map(|_| Vec::new()).collect(),
        });
        entry.slices[slice_idx] = slice;
    }
    out
}

/// Adjusts chunk-splitting pass weights for pre-prepared passes so worker chunks balance around remaining emit work.
pub(crate) fn adjust_weights(weights: &[u32], prepped: &PreppedPasses) -> Option<Vec<u32>> {
    if prepped.is_empty() {
        return None;
    }
    let mut adjusted = weights.to_vec();
    for (&idx, pass) in prepped {
        if let Some(w) = adjusted.get_mut(idx) {
            *w = (*w).min(24).saturating_add((pass.total_draws() as u32) / 4);
        }
    }
    Some(adjusted)
}

/// Emits one pre-prepared draw with visibility sample counting when active on the pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_counted(
    sh: &EncodeCtx<'_>,
    pc: &PassCtx,
    rp: &mut RenderPass<'_>,
    tr: &mut Tracker,
    pre: &Prepass,
    object: &ArgumentTable,
    vis: Option<&(&crate::queries::FrameQueries, crate::queries::PassVis<'_>)>,
    counts: &dyn Fn(u32) -> Option<u64>,
    counting: &mut Option<u64>,
    prepped: &Result<Prep, Skip>,
    n: u32,
    stats: &mut EncodeStats,
) {
    let want = counts(n);
    let counted = vis.is_some() && set_counting(rp, counting, want, stats);
    let before = stats.draws;
    let Some(d) = sh.detail.draws.get(n as usize) else {
        stats.skip(Skip::Detail);
        return;
    };
    let copies = match pre.copies.get(&n).copied() {
        Some(Err(why)) => {
            stats.skip_draw(Some(&d.args), why);
            return;
        }
        c => c.map(|c| c.unwrap_or_default()),
    };
    let p = match prepped {
        Ok(p) => p,
        Err(why) => {
            stats.skip_draw(Some(&d.args), *why);
            return;
        }
    };
    if let Some(q) = sh.queries.filter(|_| d.args.is_mesh()) {
        q.mesh_note(n, p);
    }
    let x = Driven { object, copies };
    match emit(rp, tr, pc, &d.dynamic, p, &x, stats) {
        Ok(()) => {
            stats.draws += 1;
            if let Some(c) = DrawClass::of(&d.args) {
                stats.kinds.encoded[c as usize] += 1;
            }
        }
        Err(_) => stats.skip_draw(Some(&d.args), Skip::Encode),
    }
    if counted
        && want.is_some()
        && stats.draws > before
        && let Some((q, _)) = vis
    {
        if let Some(slot) = q.draw_slot(n) {
            q.encoded(slot);
        }
        q.mesh_encoded(n);
    }
}
