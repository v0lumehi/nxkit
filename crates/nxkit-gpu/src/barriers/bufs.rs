//! Buffer-write hazard tracking for GPU-driven (`mesh` / `indirect`) render passes and indirect pre-passes.
//!
//! Replaces unconditional per-pass `FromEarlierPasses(DISPATCH | BLIT -> OBJECT | MESH | VERTEX)` queue barriers
//! with pass-exact `MTLFence` dependencies against uncovered compute / buffer-copy / `kpass` producers (and
//! conservative `FromEarlierPasses` waits only for uncompleted earlier frames or overlapping fragment memory writes).

use nxkit_metal::{Dependency, Scope, Stages, Visibility};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{PassKind, PassPlan};

use super::fences::{FencePlanner, FenceWait};
use super::subres::join;
use crate::detail::FrameDetail;
use crate::fastmap::FastMap;
use crate::ordinal::Ordinal;

/// Persistent cross-frame compute/blit buffer write state for `gpu_driven` render passes.
#[derive(Default)]
pub(crate) struct BufHazardState {
    /// Uncompleted earlier-frame buffer write stages + max epoch (expired in `advance_frame`).
    prev_frame: Option<Stages>,
    prev_frame_epoch: u64,
    /// True once a same-frame buffer writer has anchored `prev_frame` via a queue barrier.
    prev_frame_anchored: bool,
    /// Buffer write stages + max epoch recorded in the frame currently being planned.
    cur_frame: Option<Stages>,
    cur_frame_epoch: u64,
    /// Active uncovered buffer-writer `(exec_pos, stages)` recorded during the current frame.
    active_writers: Vec<(usize, Stages)>,
}

impl BufHazardState {
    #[cfg(test)]
    pub(crate) fn clear_completed(&mut self) {
        self.prev_frame = None;
        self.prev_frame_epoch = 0;
        self.prev_frame_anchored = false;
        self.cur_frame = None;
        self.cur_frame_epoch = 0;
        self.active_writers.clear();
    }

    pub(crate) fn advance_frame(&mut self, completed_epoch: u64) {
        if self.prev_frame_epoch <= completed_epoch {
            self.prev_frame = None;
            self.prev_frame_epoch = 0;
        }
        if let Some(cur) = self.cur_frame.take()
            && self.cur_frame_epoch > completed_epoch
        {
            self.prev_frame = join(self.prev_frame, cur);
            self.prev_frame_epoch = self.prev_frame_epoch.max(self.cur_frame_epoch);
        }
        self.prev_frame_anchored = false;
        self.cur_frame_epoch = 0;
        self.active_writers.clear();
    }

    pub(crate) fn begin_frame(&mut self) {
        self.prev_frame_anchored = false;
        self.cur_frame = None;
        self.cur_frame_epoch = 0;
        self.active_writers.clear();
    }

    /// Anchors pending `prev_frame` buffer writes once at the first same-frame buffer writer.
    pub(crate) fn anchor_prev_frame(
        &mut self,
        use_edges: bool,
        before: Stages,
        dep: &mut Option<Dependency>,
    ) {
        if use_edges
            && !self.prev_frame_anchored
            && let Some(after) = self.prev_frame
        {
            merge_pre_dep(
                dep,
                Dependency {
                    scope: Scope::FromEarlierPasses,
                    after,
                    before,
                    visibility: Visibility::Device,
                },
            );
            self.prev_frame_anchored = true;
        }
    }

    /// Emits pass-exact fence edges / indirect prepass waits for a GPU-driven render pass before `finish_pass`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_consumer(
        &self,
        planner: &mut FencePlanner,
        index: usize,
        gd: (Option<Stages>, bool),
        frag_mem: bool,
        use_edges: bool,
        pre_dep: &mut Option<Dependency>,
        fence_edges: &mut Vec<(usize, Stages, Stages)>,
        indirect_pre_dep: &mut [Option<Dependency>],
        indirect_waits: &mut [Vec<FenceWait>],
        indirect_signal_fence: &mut [Option<u32>],
    ) {
        let (Some(before), needs_prepass) = gd else {
            return;
        };
        if !use_edges {
            return;
        }
        if needs_prepass && let Some(slot) = indirect_signal_fence.get_mut(index) {
            *slot = Some(planner.alloc_anon_fence());
        }
        if frag_mem {
            let dep = Dependency {
                scope: Scope::FromEarlierPasses,
                after: Stages::DISPATCH | Stages::BLIT | Stages::FRAGMENT,
                before,
                visibility: Visibility::Device,
            };
            merge_pre_dep(pre_dep, dep);
            if needs_prepass && let Some(slot) = indirect_pre_dep.get_mut(index) {
                *slot = Some(Dependency {
                    scope: Scope::FromEarlierPasses,
                    after: Stages::ALL,
                    before: Stages::DISPATCH,
                    visibility: Visibility::Device,
                });
            }
            return;
        }
        if !self.prev_frame_anchored
            && let Some(after) = self.prev_frame
        {
            merge_pre_dep(
                pre_dep,
                Dependency {
                    scope: Scope::FromEarlierPasses,
                    after,
                    before,
                    visibility: Visibility::Device,
                },
            );
            if needs_prepass && let Some(slot) = indirect_pre_dep.get_mut(index) {
                *slot = Some(Dependency {
                    scope: Scope::FromEarlierPasses,
                    after,
                    before: Stages::DISPATCH,
                    visibility: Visibility::Device,
                });
            }
        }
        for &(prod_exec, prod_stages) in &self.active_writers {
            fence_edges.push((prod_exec, prod_stages, before));
            if needs_prepass && let Some(slot) = indirect_waits.get_mut(index) {
                slot.push(planner.alloc_wait(prod_exec, prod_stages, Stages::DISPATCH));
            }
        }
    }

    /// Records a pass that may write guest/device buffers (`Compute`, `BufferCopy`, `kpass`).
    pub(crate) fn note_writer(
        &mut self,
        planner: &FencePlanner,
        exec_pos: usize,
        stages: Stages,
        epoch: u64,
    ) {
        self.active_writers
            .retain(|&(old_exec, _)| !planner.sync_covers(exec_pos, old_exec));
        self.active_writers.push((exec_pos, stages));
        self.cur_frame = join(self.cur_frame, stages);
        self.cur_frame_epoch = self.cur_frame_epoch.max(epoch);
    }
}

fn join_vis(a: Visibility, b: Visibility) -> Visibility {
    use Visibility::{Device, DeviceAlias, None, ResourceAlias};
    match (a, b) {
        (DeviceAlias, _) | (_, DeviceAlias) | (ResourceAlias, Device) | (Device, ResourceAlias) => {
            DeviceAlias
        }
        (ResourceAlias, _) | (_, ResourceAlias) => ResourceAlias,
        (Device, _) | (_, Device) => Device,
        (None, None) => None,
    }
}

fn merge_pre_dep(slot: &mut Option<Dependency>, d: Dependency) {
    *slot = Some(match *slot {
        Some(cur) => Dependency {
            scope: Scope::FromEarlierPasses,
            after: cur.after | d.after,
            before: cur.before | d.before,
            visibility: join_vis(cur.visibility, d.visibility),
        },
        None => d,
    });
}

fn add_stage(slot: &mut Option<Stages>, s: Stages) {
    *slot = Some(match *slot {
        Some(cur) => cur | s,
        None => s,
    });
}

/// Computes per-pass GPU-driven pre-fragment stages (`OBJECT | MESH` and/or `VERTEX`) and whether an indirect
/// compute prepass (`MultiIndirectCount` / `MeshTasksIndirect`) is required, propagating merged tails onto heads.
pub(crate) fn collect_gpu_driven(
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    merged_tails: &FastMap<usize, Vec<usize>>,
) -> Vec<(Option<Stages>, bool)> {
    let mut out = vec![(None, false); plan.passes.len()];
    for (pi, p) in plan.passes.iter().enumerate() {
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
        let mut st = None;
        let mut needs_prepass = false;
        for d in draws {
            if d.args.is_mesh() {
                add_stage(&mut st, Stages::OBJECT | Stages::MESH);
            } else if d.args.is_indirect() {
                add_stage(&mut st, Stages::VERTEX);
            }
            if matches!(
                d.args,
                crate::detail::DrawArgs::MultiIndirectCount { .. }
                    | crate::detail::DrawArgs::MeshTasksIndirect { .. }
            ) {
                needs_prepass = true;
            }
            if needs_prepass && st == Some(Stages::OBJECT | Stages::MESH | Stages::VERTEX) {
                break;
            }
        }
        out[pi] = (st, needs_prepass);
    }
    for (&head, tails) in merged_tails {
        for &ti in tails {
            if let Some(&(ts, tp)) = out.get(ti)
                && let Some(hs) = out.get_mut(head)
            {
                if let Some(s) = ts {
                    add_stage(&mut hs.0, s);
                }
                hs.1 |= tp;
            }
        }
    }
    out
}

/// Returns true when `Copy` pass `p` contains a `BufferCopy`.
pub(crate) fn has_buffer_copy(frame: &Frame, cmds: std::ops::Range<u32>) -> bool {
    cmds.into_iter()
        .any(|i| matches!(frame.cmds.get(i as usize), Some(Cmd::BufferCopy)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_pre_dep_preserves_stages_and_strongest_visibility() {
        let mut slot = Some(Dependency {
            scope: Scope::FromEarlierPasses,
            after: Stages::FRAGMENT,
            before: Stages::VERTEX,
            visibility: Visibility::Device,
        });
        merge_pre_dep(
            &mut slot,
            Dependency {
                scope: Scope::FromEarlierPasses,
                after: Stages::DISPATCH,
                before: Stages::OBJECT,
                visibility: Visibility::ResourceAlias,
            },
        );
        let merged = slot.unwrap();
        assert_eq!(merged.after, Stages::FRAGMENT | Stages::DISPATCH);
        assert_eq!(merged.before, Stages::VERTEX | Stages::OBJECT);
        assert_eq!(merged.visibility, Visibility::DeviceAlias);

        let mut alias_first = Some(Dependency {
            scope: Scope::FromEarlierPasses,
            after: Stages::BLIT,
            before: Stages::MESH,
            visibility: Visibility::DeviceAlias,
        });
        merge_pre_dep(
            &mut alias_first,
            Dependency {
                scope: Scope::FromEarlierPasses,
                after: Stages::DISPATCH,
                before: Stages::MESH,
                visibility: Visibility::Device,
            },
        );
        let merged2 = alias_first.unwrap();
        assert_eq!(merged2.after, Stages::BLIT | Stages::DISPATCH);
        assert_eq!(merged2.visibility, Visibility::DeviceAlias);
    }

    #[test]
    fn prev_frame_anchor_prevents_repeated_cross_frame_queue_barriers() {
        let mut state = BufHazardState::default();
        let mut p1 = FencePlanner::new(2, 2);
        let c1 = p1.register_pass(0, PassKind::Compute, false, false);
        p1.finish_pass(c1, None, None, &[]);
        state.note_writer(&p1, c1, Stages::DISPATCH, 1);

        // Frame 2 starts while frame 1 (epoch 1) is still in flight.
        state.advance_frame(0);
        let mut p2 = FencePlanner::new(3, 3);
        let early_gd = p2.register_pass(0, PassKind::Render, false, false);
        let mut early_pre = None;
        let mut edges = Vec::new();
        let mut ind_pre = vec![None; 3];
        let mut ind_waits = vec![Vec::new(); 3];
        let mut ind_sig = vec![None; 3];
        state.apply_consumer(
            &mut p2,
            0,
            (Some(Stages::OBJECT | Stages::MESH), true),
            false,
            true,
            &mut early_pre,
            &mut edges,
            &mut ind_pre,
            &mut ind_waits,
            &mut ind_sig,
        );
        assert_eq!(early_pre.unwrap().after, Stages::DISPATCH);
        assert_eq!(ind_pre[0].unwrap().after, Stages::DISPATCH);
        p2.finish_pass(early_gd, early_pre, None, &edges);

        // First buffer writer in frame 2 anchors `prev_frame` and enters `active_writers`.
        let c2 = p2.register_pass(1, PassKind::Compute, false, false);
        let mut c2_dep = None;
        state.anchor_prev_frame(true, Stages::DISPATCH, &mut c2_dep);
        assert_eq!(c2_dep.unwrap().after, Stages::DISPATCH);
        p2.finish_pass(c2, None, c2_dep, &[]);
        state.note_writer(&p2, c2, Stages::DISPATCH, 2);

        // Later GPU-driven pass uses pass-exact fence on `c2` with no repeated queue barrier.
        let _late_gd = p2.register_pass(2, PassKind::Render, false, false);
        let mut late_pre = None;
        edges.clear();
        state.apply_consumer(
            &mut p2,
            2,
            (Some(Stages::OBJECT | Stages::MESH), true),
            false,
            true,
            &mut late_pre,
            &mut edges,
            &mut ind_pre,
            &mut ind_waits,
            &mut ind_sig,
        );
        assert!(late_pre.is_none());
        assert!(ind_pre[2].is_none());
        assert_eq!(
            edges,
            vec![(c2, Stages::DISPATCH, Stages::OBJECT | Stages::MESH)]
        );
    }

    #[test]
    fn needs_prepass_gates_indirect_waits_and_signal_fence() {
        let mut state = BufHazardState::default();
        let mut planner = FencePlanner::new(3, 3);
        let w = planner.register_pass(0, PassKind::Compute, false, false);
        planner.finish_pass(w, None, None, &[]);
        state.note_writer(&planner, w, Stages::DISPATCH, 1);

        let _r1 = planner.register_pass(1, PassKind::Render, false, false);
        let mut pre_dep = None;
        let mut edges = Vec::new();
        let mut ind_pre = vec![None; 3];
        let mut ind_waits = vec![Vec::new(); 3];
        let mut ind_sig = vec![None; 3];
        state.apply_consumer(
            &mut planner,
            1,
            (Some(Stages::OBJECT | Stages::MESH), false),
            false,
            true,
            &mut pre_dep,
            &mut edges,
            &mut ind_pre,
            &mut ind_waits,
            &mut ind_sig,
        );
        assert_eq!(
            edges,
            vec![(w, Stages::DISPATCH, Stages::OBJECT | Stages::MESH)]
        );
        assert!(ind_waits[1].is_empty());
        assert!(ind_sig[1].is_none());

        let _r2 = planner.register_pass(2, PassKind::Render, false, false);
        edges.clear();
        state.apply_consumer(
            &mut planner,
            2,
            (Some(Stages::VERTEX), true),
            false,
            true,
            &mut pre_dep,
            &mut edges,
            &mut ind_pre,
            &mut ind_waits,
            &mut ind_sig,
        );
        assert_eq!(edges, vec![(w, Stages::DISPATCH, Stages::VERTEX)]);
        assert_eq!(ind_waits[2].len(), 1);
        assert_eq!(ind_waits[2][0].before, Stages::DISPATCH);
        assert!(ind_sig[2].is_some());
    }
}
