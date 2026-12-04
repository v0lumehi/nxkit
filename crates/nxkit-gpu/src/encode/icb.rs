//! Replayed command buffer recording execution via Metal ICBs.

use std::sync::PoisonError;

use nxkit_metal::{RenderCommand, RenderPass};

use super::{EncodeCtx, Tracker};
use crate::detail::RecordingRun;
use crate::drawctx::PassCtx;
use crate::skip::Skip;
use crate::stats::EncodeStats;
use crate::translate;

/// Runs a replayed recording as one ICB. Returns false when the run gets no ICB and the caller encodes it draw by draw.
pub(super) fn run_icb(
    sh: &EncodeCtx<'_>,
    pc: &PassCtx,
    rp: &mut RenderPass<'_>,
    tr: &mut Tracker,
    run: &RecordingRun,
    stats: &mut EncodeStats,
) -> bool {
    let first = run.first_draw as usize;
    let Some(draws) = sh.detail.draws.get(first..first + run.draws as usize) else {
        return false;
    };
    let built = sh
        .icbs
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(sh, pc, run, draws);
    let (Some(d0), Some(b)) = (draws.first(), built) else {
        return false;
    };
    let Some(cull) = translate::cull(d0.raster.cull) else {
        return false;
    };
    let go = tr.dynamic(rp, pc, &d0.dynamic, cull).and_then(|()| {
        rp.encode(&RenderCommand::ExecuteIcb {
            icb: b.icb,
            first: 0,
            count: b.slots,
        })
    });
    if go.is_err() {
        stats.skipped[Skip::Encode as usize] += run.draws;
        return true;
    }
    tr.after_icb();
    stats.icb_executions += 1;
    stats.icb_draws += b.slots;
    stats.draws += b.slots;
    stats.pipeline_switches += 1;
    stats.icb_builds += u32::from(b.rebuilt);
    for why in b.skipped {
        stats.skip(why);
    }
    true
}
