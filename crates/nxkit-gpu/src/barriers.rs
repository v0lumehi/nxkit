//! Barriers only where data flows (R19).
//!
//! Metal 4 runs the passes of a queue without order unless a barrier says otherwise. The planner walks the passes in
//! order and remembers for each texture the stages of its last writer and the stages that read it since. A pass gets
//! one barrier before its first command when it reads a texture that an earlier pass wrote, or writes a texture that
//! an earlier pass wrote or read. The barrier names the stages that did the earlier work and the stages of the pass.
//! All other pass boundaries get no barrier and count as avoided.
//!
//! A barrier holds back only the pass it stands in (`barrierAfterQueueStages` is a consumer barrier). A pass after it
//! without a barrier of its own may run beside the earlier work, so a barrier covers no hazard for later passes: each
//! pass that touches a texture waits for its writer itself. A writer waited for every earlier access of the texture,
//! so after it only its own write counts. The planner once dropped every hazard that any barrier waited for, and
//! Pokémon Pokopia then showed tiles of earlier frames where a later pass read a texture without a barrier.
//!
//! A barrier after queue stages also covers the passes of earlier command buffers on the same queue. This is assumed
//! from the Metal 4 documentation and is not verified on hardware.

use crate::fastmap::{FastMap, FastSet};

pub(crate) mod depth;
mod fences;
pub(crate) mod reads;
mod subres;
mod touch;
mod trace;

pub(crate) use fences::{FencePlanner, FenceSignal, FenceWait};
use subres::WaitSink;

use nxkit_metal::{Dependency, Scope, Stages, Visibility};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{PassKind, PassPlan, Slot};
use nxkit_nvn::resource::TexId;
#[cfg(test)]
use subres::Hazard;
use subres::{TexHazard, join};
pub(crate) use touch::touch;
use touch::{SeenIds, Touch, extend_unique, touch_into_seen};

#[cfg(test)]
#[path = "barriers_tests.rs"]
mod tests;

/// The stages that a pass of a kind runs.
pub(crate) fn pass_stages(kind: PassKind) -> Stages {
    match kind {
        PassKind::Render => Stages::VERTEX | Stages::FRAGMENT,
        PassKind::Compute => Stages::DISPATCH,
        _ => Stages::BLIT,
    }
}

/// The barriers of a frame, and the state that carries to the next one.
#[derive(Default)]
pub(crate) struct BarrierState {
    pending: FastMap<TexId, TexHazard>,
    /// The stages of the buffer copies and fills that no barrier has covered yet. They write guest memory, and the
    /// planner does not know which buffers later passes read, so every later pass waits for them once.
    buffer_write: Option<Stages>,
    buffer_write_epoch: u64,
    current_epoch: u64,
    scratch: Touch,
    seen_pre: SeenIds,
    seen_mesh: SeenIds,
    seen_reads: SeenIds,
}

/// The barrier before each pass and the counts.
#[derive(Debug, Default)]
pub(crate) struct BarrierPlan {
    /// Optional pre-fragment stage barrier (`VERTEX` / `OBJECT` / `MESH`) before render pass `i` when split from `before[i]`.
    pub(crate) before_pre: Vec<Option<Dependency>>,
    /// The primary barrier before pass `i`, or `None`.
    pub(crate) before: Vec<Option<Dependency>>,
    /// Execution-order position of pass `i` (`None` if skipped/non-GPU).
    pub(crate) exec_pos: Vec<Option<usize>>,
    /// Execution-order position of the nearest producer waited on by `before[i]`.
    pub(crate) nearest_exec: Vec<Option<usize>>,
    /// Barriers emitted.
    pub(crate) emitted: u32,
    /// Boundaries between encoded passes without a barrier.
    pub(crate) avoided: u32,
    /// With `NXKIT_DIAG=barr`: the barriers by the distance in passes to the nearest pass whose work they wait for
    /// (unknown or an earlier frame, 1, 2, 3 to 5, more). Only a barrier with independent passes in between could let
    /// them overlap with finer dependencies.
    pub(crate) distance: [u32; 5],
    /// Pass-exact fence waits before pass `i`.
    pub(crate) wait_fences: Vec<Vec<FenceWait>>,
    /// Pass-exact fence signals after pass `i`.
    pub(crate) signal_fences: Vec<Vec<FenceSignal>>,
    /// Distinct [`nxkit_metal::Fence`] instances required by this frame (`0..fence_count`).
    pub(crate) fence_count: u32,
    /// Total pass-exact fence waits emitted across the frame.
    pub(crate) fences_waited: u32,
}

impl BarrierState {
    /// Clears cross-frame hazards after the prior GPU batch has completed.
    #[cfg(test)]
    pub(crate) fn clear_completed(&mut self) {
        self.pending.clear();
        self.buffer_write = None;
        self.buffer_write_epoch = 0;
    }

    /// Advances to `cur_epoch` and expires hazards recorded in batches at or below `completed_epoch`.
    pub(crate) fn advance_frame(&mut self, cur_epoch: u64, completed_epoch: u64) {
        self.current_epoch = cur_epoch;
        if self.buffer_write_epoch <= completed_epoch {
            self.buffer_write = None;
            self.buffer_write_epoch = 0;
        }
        self.pending
            .retain(|_, th| th.advance_frame(completed_epoch));
    }

    /// Notes a texture that work before the frame wrote (an upload in the first command buffer).
    pub(crate) fn seed(&mut self, tex: TexId, stages: Stages) {
        let ep = self.current_epoch.max(1);
        let h = &mut self.pending.entry(tex).or_default().whole;
        h.write = join(h.write, stages);
        h.write_epoch = h.write_epoch.max(ep);
    }

    /// Notes a texture that work after the passes of the frame read (a copy-back at the end of the last command
    /// buffer), so the next pass that writes it waits for that read.
    pub(crate) fn note_read(&mut self, tex: TexId, stages: Stages) {
        let ep = self.current_epoch.max(1);
        let h = &mut self.pending.entry(tex).or_default().whole;
        h.read = join(h.read, stages);
        h.read_overflow = true;
        h.read_epoch = h.read_epoch.max(ep);
    }

    /// Forgets a texture (the game finalized it).
    pub(crate) fn forget(&mut self, tex: TexId) {
        self.pending.remove(&tex);
    }

    /// Plans the barriers of `plan` and updates the state.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        aliases: &FastMap<TexId, TexId>,
        pass_reads: Option<&reads::ReadsScratch>,
        images: &[crate::images::PassImages],
        blit_written: &FastSet<TexId>,
        clear_fold: &crate::clearfold::ClearFold,
    ) -> BarrierPlan {
        let order: Vec<usize> = (0..plan.passes.len()).collect();
        self.plan_ordered(
            frame,
            plan,
            aliases,
            pass_reads,
            images,
            blit_written,
            clear_fold,
            &order,
            &FastMap::default(),
            &[],
            &[],
            &FastSet::default(),
        )
    }

    /// Plans the barriers of `plan` in execution order `order` with merged render-pass tails `merged_tails`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_ordered(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        aliases: &FastMap<TexId, TexId>,
        pass_reads: Option<&reads::ReadsScratch>,
        images: &[crate::images::PassImages],
        blit_written: &FastSet<TexId>,
        clear_fold: &crate::clearfold::ClearFold,
        order: &[usize],
        merged_tails: &FastMap<usize, Vec<usize>>,
        is_kpass: &[bool],
        depth_ro: &[bool],
        single_subres: &FastSet<TexId>,
    ) -> BarrierPlan {
        let mut out = BarrierPlan {
            before_pre: vec![None; plan.passes.len()],
            before: vec![None; plan.passes.len()],
            exec_pos: vec![None; plan.passes.len()],
            nearest_exec: vec![None; plan.passes.len()],
            ..BarrierPlan::default()
        };
        let mut planner = FencePlanner::new(plan.passes.len(), order.len());
        let mut fence_edges: Vec<(usize, Stages, Stages)> = Vec::new();
        let ep = self.current_epoch.max(1);
        let mut t = std::mem::take(&mut self.scratch);
        let mut first = true;
        for &index in order {
            let Some(p) = plan.passes.get(index) else {
                continue;
            };
            if clear_fold.skips(index)
                || !matches!(
                    p.kind,
                    PassKind::Render | PassKind::Compute | PassKind::Copy
                )
            {
                continue;
            }
            touch_into_seen(
                &mut t,
                Some(&mut self.seen_pre),
                Some(&mut self.seen_mesh),
                Some(&mut self.seen_reads),
                frame,
                plan,
                p,
                clear_fold,
                index,
                pass_reads,
                images,
                depth_ro,
            );
            // Images that fragment shaders of the pass's draws bind are not in its commands' lists.
            if let Some(x) = images.get(index) {
                extend_unique(Some(&mut self.seen_reads), &mut t.reads, &x.reads);
                t.writes.extend(x.writes.iter().map(|&id| (id, None)));
                extend_unique(Some(&mut self.seen_reads), &mut t.reads, &x.writes);
            }
            if let Some(tails) = merged_tails.get(&index) {
                if depth_ro.get(index).copied().unwrap_or(false)
                    && tails
                        .iter()
                        .any(|&ti| !depth_ro.get(ti).copied().unwrap_or(false))
                    && let Some(da) = plan
                        .attachments_of(p)
                        .iter()
                        .find(|a| !a.is_untouched() && a.slot == Slot::Depth)
                {
                    t.writes.push((
                        da.tex,
                        Some((da.view.level() as u16, da.view.layer() as u16)),
                    ));
                }
                for &ti in tails {
                    if let Some(pr) = pass_reads
                        && let Some(meta) = pr.pass(ti)
                    {
                        extend_unique(
                            Some(&mut self.seen_pre),
                            &mut t.pre_reads,
                            pr.pre_frag_reads(meta),
                        );
                        extend_unique(
                            Some(&mut self.seen_mesh),
                            &mut t.mesh_reads,
                            pr.mesh_reads(meta),
                        );
                        extend_unique(
                            Some(&mut self.seen_reads),
                            &mut t.reads,
                            pr.frag_reads(meta),
                        );
                    }
                    if let Some(x) = images.get(ti) {
                        extend_unique(Some(&mut self.seen_reads), &mut t.reads, &x.reads);
                        t.writes.extend(x.writes.iter().map(|&id| (id, None)));
                        extend_unique(Some(&mut self.seen_reads), &mut t.reads, &x.writes);
                    }
                }
            }
            let kp = is_kpass.get(index).copied().unwrap_or(false);
            let is_render = p.kind == PassKind::Render && !kp;
            let mine = if kp {
                Stages::DISPATCH
            } else {
                pass_stages(p.kind)
            };
            let mut pre_after: Option<Stages> = None;
            let mut pre_before: Option<Stages> = None;
            let mut pre_writes = false;
            let mut pre_alias = false;
            let mut after: Option<Stages> = None;
            let mut before = if is_render { Stages::FRAGMENT } else { mine };
            let mut writes_involved = false;
            let mut alias_involved = false;
            let mut nearest: Option<usize> = None;
            let has_blit_store = is_render
                && t.writes
                    .iter()
                    .any(|(id, _)| blit_written.contains(aliases.get(id).unwrap_or(id)));
            let exec_pos = planner.register_pass(index, p.kind, kp, has_blit_store);
            fence_edges.clear();

            for &id in &t.pre_reads {
                let id = aliases.get(&id).unwrap_or(&id);
                if let Some(th) = self.pending.get(id) {
                    let cb = if is_render { Stages::VERTEX } else { mine };
                    let mut sink = if is_render {
                        WaitSink {
                            queue_after: &mut pre_after,
                            queue_writes: &mut pre_writes,
                            queue_alias: &mut pre_alias,
                            queue_hit: false,
                            nearest: &mut nearest,
                            fence_edges: &mut fence_edges,
                            cons_before: cb,
                        }
                    } else {
                        WaitSink {
                            queue_after: &mut after,
                            queue_writes: &mut writes_involved,
                            queue_alias: &mut alias_involved,
                            queue_hit: false,
                            nearest: &mut nearest,
                            fence_edges: &mut fence_edges,
                            cons_before: cb,
                        }
                    };
                    if th.wait_read(None, &mut sink) {
                        if is_render && sink.queue_hit {
                            pre_before = join(pre_before, Stages::VERTEX);
                        } else if !is_render && sink.queue_hit {
                            before = before | mine;
                        }
                    }
                }
            }
            for &id in &t.mesh_reads {
                let id = aliases.get(&id).unwrap_or(&id);
                if let Some(th) = self.pending.get(id) {
                    let cb = if is_render {
                        Stages::OBJECT | Stages::MESH
                    } else {
                        mine
                    };
                    let mut sink = if is_render {
                        WaitSink {
                            queue_after: &mut pre_after,
                            queue_writes: &mut pre_writes,
                            queue_alias: &mut pre_alias,
                            queue_hit: false,
                            nearest: &mut nearest,
                            fence_edges: &mut fence_edges,
                            cons_before: cb,
                        }
                    } else {
                        WaitSink {
                            queue_after: &mut after,
                            queue_writes: &mut writes_involved,
                            queue_alias: &mut alias_involved,
                            queue_hit: false,
                            nearest: &mut nearest,
                            fence_edges: &mut fence_edges,
                            cons_before: cb,
                        }
                    };
                    if th.wait_read(None, &mut sink) {
                        if is_render && sink.queue_hit {
                            pre_before = join(pre_before, Stages::OBJECT | Stages::MESH);
                        } else if !is_render && sink.queue_hit {
                            before = before | mine;
                        }
                    }
                }
            }
            for &id in &t.reads {
                let id = aliases.get(&id).unwrap_or(&id);
                if let Some(th) = self.pending.get(id) {
                    let cb = if is_render { Stages::FRAGMENT } else { mine };
                    let mut sink = WaitSink {
                        queue_after: &mut after,
                        queue_writes: &mut writes_involved,
                        queue_alias: &mut alias_involved,
                        queue_hit: false,
                        nearest: &mut nearest,
                        fence_edges: &mut fence_edges,
                        cons_before: cb,
                    };
                    if th.wait_read(None, &mut sink) && !is_render && sink.queue_hit {
                        before = before | mine;
                    }
                }
            }
            for &(id, sub) in &t.att_loads {
                let id = aliases.get(&id).unwrap_or(&id);
                let sub = (!single_subres.contains(id)).then_some(sub);
                if let Some(th) = self.pending.get(id) {
                    let cb = if is_render { Stages::FRAGMENT } else { mine };
                    let mut sink = WaitSink {
                        queue_after: &mut after,
                        queue_writes: &mut writes_involved,
                        queue_alias: &mut alias_involved,
                        queue_hit: false,
                        nearest: &mut nearest,
                        fence_edges: &mut fence_edges,
                        cons_before: cb,
                    };
                    if th.wait_read(sub, &mut sink) && !is_render && sink.queue_hit {
                        before = before | mine;
                    }
                }
            }
            for &(id, sub) in &t.writes {
                let id = aliases.get(&id).unwrap_or(&id);
                let sub = sub.filter(|_| !single_subres.contains(id));
                if let Some(th) = self.pending.get(id) {
                    let mut sink = WaitSink {
                        queue_after: &mut after,
                        queue_writes: &mut writes_involved,
                        queue_alias: &mut alias_involved,
                        queue_hit: false,
                        nearest: &mut nearest,
                        fence_edges: &mut fence_edges,
                        cons_before: if is_render { Stages::FRAGMENT } else { mine },
                    };
                    th.wait_write(sub, &mut sink);
                }
            }
            // A buffer copy or fill of an earlier pass: this pass waits in every stage it can read a buffer in.
            if let Some(w) = self.buffer_write {
                if is_render {
                    pre_after = join(pre_after, w);
                    pre_writes = true;
                    pre_before = join(pre_before, Stages::VERTEX | Stages::OBJECT | Stages::MESH);
                    after = join(after, w);
                    writes_involved = true;
                } else {
                    after = join(after, w);
                    writes_involved = true;
                    before = before | Stages::DISPATCH | Stages::BLIT;
                }
            }
            let make_vis = |w: bool, al: bool| {
                if w {
                    if al || kp {
                        Visibility::DeviceAlias
                    } else {
                        Visibility::Device
                    }
                } else {
                    Visibility::None
                }
            };
            let pre_dep = pre_after.zip(pre_before).map(|(pa, pb)| Dependency {
                scope: Scope::FromEarlierPasses,
                after: pa,
                before: pb,
                visibility: make_vis(pre_writes, pre_alias),
            });
            let main_dep = after.map(|after| Dependency {
                scope: Scope::FromEarlierPasses,
                after,
                before,
                visibility: make_vis(writes_involved, alias_involved),
            });
            let (mut pre_dep, mut dep) = match (pre_dep, main_dep) {
                (Some(p), Some(m)) if p.after == m.after && p.visibility == m.visibility => (
                    None,
                    Some(Dependency {
                        before: p.before | m.before,
                        ..m
                    }),
                ),
                (Some(p), None) => (None, Some(p)),
                pair => pair,
            };
            // The `allbar` knob and the `nobar` file give the pass a full barrier: it waits for every stage of the
            // earlier work. The stages before the barrier must be ones that this kind of pass runs, Metal refuses
            // the others.
            let k = crate::diag::knob_bits();
            if k & crate::diag::KnobBits::ALL_BAR != 0 || crate::nobar(index) {
                pre_dep = None;
                dep = Some(Dependency {
                    scope: Scope::FromEarlierPasses,
                    after: Stages::ALL,
                    before: mine,
                    visibility: Visibility::Device,
                });
            } else if k & crate::diag::KnobBits::NO_BARRIER != 0 {
                pre_dep = None;
                dep = None;
            }
            let use_edges =
                (k & (crate::diag::KnobBits::ALL_BAR | crate::diag::KnobBits::NO_BARRIER) == 0)
                    && !crate::nobar(index);
            planner.finish_pass(
                exec_pos,
                pre_dep,
                dep,
                if use_edges { &fence_edges } else { &[] },
            );
            if Self::traced(index) {
                self.trace_pass(frame, plan, aliases, images, index, p, &t, dep.as_ref());
            }
            if (dep.is_some() || !planner.wait_fences[index].is_empty()) && crate::diag("barr") {
                let d = nearest.map_or(0, |n| exec_pos.saturating_sub(n));
                let bucket = match d {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3..=5 => 3,
                    _ => 4,
                };
                out.distance[bucket] += 1;
            }
            match dep {
                Some(_) => out.emitted += 1,
                None if !first => out.avoided += 1,
                None => {}
            }
            first = false;
            if let Some(d) = &dep
                && self.buffer_write.is_some_and(|w| (d.after | w) == d.after)
            {
                self.buffer_write = None;
            }
            if p.cmds
                .clone()
                .any(|i| matches!(frame.cmds.get(i as usize), Some(Cmd::BufferCopy)))
            {
                self.buffer_write = join(self.buffer_write, Stages::DISPATCH | Stages::BLIT);
                self.buffer_write_epoch = self.buffer_write_epoch.max(ep);
            }
            for &(id, sub) in &t.writes {
                let id = aliases.get(&id).unwrap_or(&id);
                let sub = sub.filter(|_| !single_subres.contains(id));
                let th = self.pending.entry(*id).or_default();
                // A render pass writes a compressed attachment through a block shadow and a blit after the pass.
                let stages = if is_render {
                    if blit_written.contains(id) {
                        Stages::FRAGMENT | Stages::BLIT
                    } else {
                        Stages::FRAGMENT
                    }
                } else {
                    mine
                };
                let fence_write = !kp && !(is_render && blit_written.contains(id));
                th.record_write(sub, stages, kp, fence_write, exec_pos, ep);
            }
            let vs_stages = if is_render { Stages::VERTEX } else { mine };
            for &id in &t.pre_reads {
                let id = aliases.get(&id).unwrap_or(&id);
                self.pending
                    .entry(*id)
                    .or_default()
                    .record_read(None, vs_stages, exec_pos, ep);
            }
            let mesh_stages = if is_render {
                Stages::OBJECT | Stages::MESH
            } else {
                mine
            };
            for &id in &t.mesh_reads {
                let id = aliases.get(&id).unwrap_or(&id);
                self.pending
                    .entry(*id)
                    .or_default()
                    .record_read(None, mesh_stages, exec_pos, ep);
            }
            let frag_stages = if is_render { Stages::FRAGMENT } else { mine };
            for &id in &t.reads {
                let id = aliases.get(&id).unwrap_or(&id);
                self.pending
                    .entry(*id)
                    .or_default()
                    .record_read(None, frag_stages, exec_pos, ep);
            }
            for &(id, sub) in &t.att_loads {
                let id = aliases.get(&id).unwrap_or(&id);
                let sub = (!single_subres.contains(id)).then_some(sub);
                self.pending
                    .entry(*id)
                    .or_default()
                    .record_read(sub, frag_stages, exec_pos, ep);
            }
            out.before_pre[index] = pre_dep;
            out.before[index] = dep;
            out.exec_pos[index] = Some(exec_pos);
            out.nearest_exec[index] = nearest;
        }
        out.fence_count = planner.fence_count();
        out.fences_waited = planner.fences_waited;
        out.wait_fences = planner.wait_fences;
        out.signal_fences = planner.signal_fences;
        self.scratch = t;
        out
    }
    // A barrier holds back the pass it stands in, not the passes after it (a consumer barrier), so it covers
    // no hazard for them: every later pass that touches the texture waits for its writer itself.
}
