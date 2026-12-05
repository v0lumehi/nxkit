//! Pass-exact `MTLFence` wait/signal emission helpers for pass encoders.

use nxkit_metal::{
    ArgumentTable, CommandBuffer, ComputeCommand, ComputePass, Dependency, RenderCommand,
    RenderPass, Scope, Stages, Visibility,
};

use crate::drawctx::Shared;
use crate::skip::Skip;
use crate::stats::EncodeStats;

/// Emits pass-exact fence waits before any draw runs in a render pass.
pub(crate) fn render_wait(
    sh: &Shared<'_>,
    rp: &mut RenderPass<'_>,
    index: usize,
    stats: &mut EncodeStats,
) {
    let Some(waits) = sh.barriers.wait_fences.get(index) else {
        return;
    };
    for w in waits {
        let Some(fence) = sh.fences.get(w.fence as usize) else {
            continue;
        };
        if rp
            .encode(&RenderCommand::WaitFence {
                fence: fence.clone(),
                before: w.before,
            })
            .is_err()
        {
            stats.skip(Skip::Encode);
        }
    }
}

/// Emits pass-exact fence signals before closing a render pass (`kpass` passes signal from their compute encoder).
pub(crate) fn render_signal(
    sh: &Shared<'_>,
    rp: &mut RenderPass<'_>,
    index: usize,
    stats: &mut EncodeStats,
) {
    if sh.is_kpass.get(index).copied().unwrap_or(false) {
        return;
    }
    let Some(sigs) = sh.barriers.signal_fences.get(index) else {
        return;
    };
    for s in sigs {
        let Some(fence) = sh.fences.get(s.fence as usize) else {
            continue;
        };
        if rp
            .encode(&RenderCommand::UpdateFence {
                fence: fence.clone(),
                after: s.after,
            })
            .is_err()
        {
            stats.skip(Skip::Encode);
        }
    }
}

/// Signals outgoing fences of a skipped or failed pass using a zero-dispatch compute encoder so downstream waiters
/// never deadlock on an unsignaled `MTLFence`.
pub(crate) fn signal_skipped(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    copy_table: &ArgumentTable,
    index: usize,
    stats: &mut EncodeStats,
) {
    let Some(sigs) = sh.barriers.signal_fences.get(index) else {
        return;
    };
    if sigs.is_empty() || sh.fences.is_empty() {
        return;
    }
    let Ok(mut cp) = cb.begin_compute_pass(copy_table) else {
        stats.skip(Skip::Encode);
        return;
    };
    for s in sigs {
        let Some(fence) = sh.fences.get(s.fence as usize) else {
            continue;
        };
        if cp
            .encode(&ComputeCommand::UpdateFence {
                fence: fence.clone(),
                after: Stages::DISPATCH,
            })
            .is_err()
        {
            stats.skip(Skip::Encode);
        }
    }
    cp.end();
}

/// Emits pass-exact waits in a compute/copy pass, converting same-encoder producers into a within-pass barrier.
/// Returns `Some(dep)` if a within-pass `DISPATCH -> DISPATCH` barrier was emitted.
pub(crate) fn compute_wait(
    sh: &Shared<'_>,
    cp: &mut ComputePass<'_>,
    index: usize,
    run_start_exec: Option<usize>,
    mut need_within: bool,
    waited_fences: &mut Vec<(u32, Stages)>,
    stats: &mut EncodeStats,
) -> Option<Dependency> {
    let waits = sh.barriers.wait_fences.get(index)?;
    let mut emitted_within = None;
    for w in waits {
        if run_start_exec.is_some_and(|rs| w.prod_exec >= rs) {
            if need_within {
                let within = Dependency {
                    scope: Scope::WithinPass,
                    after: Stages::DISPATCH | Stages::BLIT,
                    before: Stages::DISPATCH | Stages::BLIT,
                    visibility: Visibility::Device,
                };
                if cp.encode(&ComputeCommand::Depend(within)).is_err() {
                    stats.skip(Skip::Encode);
                } else {
                    emitted_within = Some(within);
                    need_within = false;
                }
            }
        } else if !waited_fences.contains(&(w.fence, w.before))
            && let Some(fence) = sh.fences.get(w.fence as usize)
        {
            if cp
                .encode(&ComputeCommand::WaitFence {
                    fence: fence.clone(),
                    before: w.before,
                })
                .is_err()
            {
                stats.skip(Skip::Encode);
            } else {
                waited_fences.push((w.fence, w.before));
            }
        }
    }
    emitted_within
}

/// Flushes compute/blit write caches and emits pass-exact outgoing fence signals for one or more pass indices.
/// Returns `Some(dep)` when a within-pass `Device` flush barrier was encoded.
pub(crate) fn compute_signal_many(
    sh: &Shared<'_>,
    cp: &mut ComputePass<'_>,
    indices: impl Iterator<Item = usize> + Clone,
    stats: &mut EncodeStats,
) -> Option<Dependency> {
    if sh.fences.is_empty() {
        return None;
    }
    let has_any = indices.clone().any(|i| {
        sh.barriers
            .signal_fences
            .get(i)
            .is_some_and(|s| !s.is_empty())
    });
    if !has_any {
        return None;
    }
    let flush = Dependency {
        scope: Scope::WithinPass,
        after: Stages::DISPATCH | Stages::BLIT,
        before: Stages::DISPATCH | Stages::BLIT,
        visibility: Visibility::Device,
    };
    let emitted = if cp.encode(&ComputeCommand::Depend(flush)).is_err() {
        stats.skip(Skip::Encode);
        None
    } else {
        Some(flush)
    };
    for idx in indices {
        for s in sh.barriers.signal_fences.get(idx).into_iter().flatten() {
            let Some(fence) = sh.fences.get(s.fence as usize) else {
                continue;
            };
            if cp
                .encode(&ComputeCommand::UpdateFence {
                    fence: fence.clone(),
                    after: s.after,
                })
                .is_err()
            {
                stats.skip(Skip::Encode);
            }
        }
    }
    emitted
}

/// Flushes compute/blit write caches and emits pass-exact outgoing fence signals from a compute or copy pass.
/// Returns `Some(dep)` when a within-pass `Device` flush barrier was encoded.
pub(crate) fn compute_signal(
    sh: &Shared<'_>,
    cp: &mut ComputePass<'_>,
    index: usize,
    stats: &mut EncodeStats,
) -> Option<Dependency> {
    compute_signal_many(sh, cp, std::iter::once(index), stats)
}
