//! Batches `nxkit_indirect` pre-passes across consecutive independent render passes (such as shadow cascades).

use nxkit_metal::{ArgumentTable, CommandBuffer, Scratch, Stages};
use nxkit_nvn::passes::PassKind;

use super::{EncodeCtx, range_draws};
use crate::drawctx::Shared;
use crate::indirect::{Job, MAX_MULTI, Prepass, RECORD, add_cond_stage, jobs_of, run};
use crate::stats::EncodeStats;

fn pass_writes_memory(sh: &Shared<'_>, range: std::ops::Range<u32>) -> bool {
    let mut prev = [0usize; 5];
    for n in range {
        let Some(d) = sh.detail.draws.get(n as usize) else {
            continue;
        };
        let keys = [
            Some(&d.program.vertex),
            d.program.fragment.as_ref(),
            d.program.task.as_ref(),
            d.program.mesh.as_ref(),
            d.program.geometry.as_ref(),
        ];
        for (slot, key) in keys.into_iter().enumerate() {
            let Some(k) = key.filter(|k| !k.is_empty()) else {
                continue;
            };
            let ptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
            if ptr != prev[slot] {
                prev[slot] = ptr;
                if sh.programs.stage(k, false).is_ok_and(|s| s.writes_memory) {
                    return true;
                }
            }
        }
    }
    false
}

struct PassBatchItem {
    index: usize,
    pre: Prepass,
    firsts: Vec<(u32, usize)>,
}

/// Attempts to coalesce `nxkit_indirect` pre-passes across 2+ consecutive independent render passes at the front
/// of `indices`. Returns `None` when batching does not apply so the caller encodes render passes normally.
pub(crate) fn try_batch(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    indices: &[usize],
    stats: &mut EncodeStats,
) -> Option<Vec<(usize, Prepass)>> {
    if !sh.detail.has_indirect_or_mesh()
        || sh.has_captures
        || crate::patch::pass_on()
        || crate::nanscan::active()
        || crate::diag("watch")
    {
        return None;
    }

    let mut items: Vec<PassBatchItem> = Vec::new();
    let mut jobs: Vec<Job> = Vec::new();
    let mut passes_with_jobs = 0usize;
    let mut last_mesh: Option<(usize, bool)> = None;

    let mut mesh_grid_2d = |d: &crate::detail::DrawDetail| -> bool {
        if d.program.task.is_some() {
            return false;
        }
        let Some(k) = d.program.mesh.as_ref() else {
            return false;
        };
        let ptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
        if let Some((prev, cached)) = last_mesh
            && prev == ptr
        {
            return cached;
        }
        let g = sh
            .programs
            .stage(k, false)
            .is_ok_and(|s| s.mesh.is_some_and(|m| m.grid_2d));
        last_mesh = Some((ptr, g));
        g
    };

    for &idx in indices {
        let Some(pass) = sh.plan.passes.get(idx) else {
            break;
        };
        if pass.kind != PassKind::Render
            || sh.is_kpass.get(idx).copied().unwrap_or(false)
            || sh.clear_fold.skips(idx)
            || sh.queries.is_some_and(|q| q.pass(idx).is_some())
        {
            break;
        }
        let tails = sh.pass_merge.tails(idx);
        let mut ranges = Vec::with_capacity(1 + tails.len());
        ranges.push(range_draws(sh.ordinals, pass));
        for &ti in tails {
            if let Some(tp) = sh.plan.passes.get(ti) {
                ranges.push(range_draws(sh.ordinals, tp));
            }
        }
        if sh.tupscale.is_some_and(|t| {
            ranges
                .iter()
                .any(|r| !r.is_empty() && t.touches_draw(r.start))
        }) {
            break;
        }
        if ranges.iter().any(|r| {
            pass_writes_memory(sh, r.clone())
                || sh
                    .queries
                    .is_some_and(|q| r.clone().any(|n| q.gpu_cond(n).is_some()))
        }) {
            break;
        }

        let mut pre = Prepass::default();
        let mut firsts = Vec::new();
        for range in ranges {
            for n in range {
                let Some(d) = sh.detail.draws.get(n as usize) else {
                    continue;
                };
                if d.args.is_mesh() {
                    pre.gpu_driven = true;
                    add_cond_stage(&mut pre.gpu_driven_stages, Stages::OBJECT | Stages::MESH);
                } else if d.args.is_indirect() {
                    pre.gpu_driven = true;
                    add_cond_stage(&mut pre.gpu_driven_stages, Stages::VERTEX);
                }
                let at = jobs.len();
                let grid_2d = matches!(d.args, crate::detail::DrawArgs::MeshTasksIndirect { .. })
                    && mesh_grid_2d(d);
                match jobs_of(
                    &|a, b| sh.indirect_real(a, b),
                    &d.args,
                    d.program.task.is_some(),
                    grid_2d,
                    &mut jobs,
                ) {
                    Some(Ok(())) => firsts.push((n, at)),
                    Some(Err(why)) => {
                        pre.copies.insert(n, Err(why));
                    }
                    None => {}
                }
                if let crate::detail::DrawArgs::MultiIndirectCount { max, .. } = d.args {
                    stats.kinds.clamped += max.saturating_sub(MAX_MULTI);
                }
            }
        }
        if !firsts.is_empty() {
            passes_with_jobs += 1;
        }
        items.push(PassBatchItem {
            index: idx,
            pre,
            firsts,
        });
    }

    if passes_with_jobs < 2 || jobs.is_empty() {
        return None;
    }

    let first_idx = items[0].index;
    let wait_passes: Vec<usize> = items
        .iter()
        .filter(|i| !i.firsts.is_empty())
        .map(|i| i.index)
        .collect();
    let r = run(
        sh,
        cb,
        table,
        scratch,
        &jobs,
        &wait_passes,
        sh.fragment_wrote_before(first_idx),
    );
    let base = r.as_ref().map(|x| x.0).map_err(|&s| s);
    let fence = r.as_ref().ok().and_then(|x| x.1.clone());
    if r.is_ok() {
        stats.compute_passes += 1;
        stats.kinds.prepasses += 1;
        stats.kinds.prepass_records += jobs.len() as u32;
    }
    let out = items
        .into_iter()
        .map(|mut item| {
            if !item.firsts.is_empty() {
                item.pre.prepass_fence = fence.clone();
            }
            for (n, at) in item.firsts {
                item.pre
                    .copies
                    .insert(n, base.map(|b| b + RECORD * at as u64));
            }
            (item.index, item.pre)
        })
        .collect();
    Some(out)
}
