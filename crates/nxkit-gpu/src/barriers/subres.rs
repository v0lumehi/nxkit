//! Subresource-exact read/write hazard state per backing texture.

use nxkit_metal::Stages;

/// Specific attachment subresource `(level, layer)`.
pub(crate) type Subres = (u16, u16);

#[inline]
pub(super) fn join(a: Option<Stages>, b: Stages) -> Option<Stages> {
    Some(a.map_or(b, |a| a | b))
}

#[inline]
fn note_max(dst: &mut Option<usize>, src: Option<usize>) {
    if let Some(p) = src {
        *dst = Some(dst.map_or(p, |cur| cur.max(p)));
    }
}

/// Pending write/read hazards for either the whole texture or one attachment `(level, layer)` slice.
#[derive(Clone, Copy, Default)]
pub(super) struct Hazard {
    pub(super) write: Option<Stages>,
    pub(super) read: Option<Stages>,
    /// True when the pending write went through a texture view alias (e.g. `kpass` `target_view`).
    pub(super) alias_write: bool,
    /// True when a same-frame pending write completes inside its producer's primary encoder (fence-eligible).
    pub(super) fence_write: bool,
    /// Execution-order position of the last write in this frame (`None` for pre-frame seeds).
    pub(super) last_write: Option<usize>,
    /// Execution-order position of the last read in this frame (`None` for pre-frame reads).
    pub(super) last_read: Option<usize>,
    /// Same-frame read producers since `last_write` for pass-exact WAR fences.
    pub(super) read_passes: [Option<(usize, Stages)>; 16],
    /// Set on pre-frame `note_read` seeds or when more than 16 passes read since `last_write`.
    pub(super) read_overflow: bool,
    /// Barrier epoch when `write` was most recently recorded (`0` if never written).
    pub(super) write_epoch: u64,
    /// Barrier epoch when `read` was most recently recorded (`0` if never read).
    pub(super) read_epoch: u64,
}

impl Hazard {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.write.is_none() && self.read.is_none()
    }

    /// Expires completed-frame write/read hazards and drops frame-local `exec_pos` metadata on still-in-flight ones.
    pub(super) fn advance_frame(&mut self, completed_epoch: u64) {
        if self.write.is_some() {
            if self.write_epoch <= completed_epoch {
                self.write = None;
                self.alias_write = false;
                self.fence_write = false;
                self.last_write = None;
                self.write_epoch = 0;
            } else {
                // Previous frame's write is still in flight; drop frame-local producer index and fence flag.
                self.last_write = None;
                self.fence_write = false;
            }
        }
        if self.read.is_some() {
            if self.read_epoch <= completed_epoch {
                self.read = None;
                self.last_read = None;
                self.read_passes = [None; 16];
                self.read_overflow = false;
                self.read_epoch = 0;
            } else {
                self.last_read = None;
                self.read_passes = [None; 16];
                self.read_overflow = true;
            }
        }
    }
}

/// Collects queue-barrier fallback stages and pass-exact fence edges for a texture hazard query.
pub(super) struct WaitSink<'a> {
    pub(super) queue_after: &'a mut Option<Stages>,
    pub(super) queue_writes: &'a mut bool,
    pub(super) queue_alias: &'a mut bool,
    pub(super) queue_hit: bool,
    pub(super) nearest: &'a mut Option<usize>,
    pub(super) fence_edges: &'a mut Vec<(usize, Stages, Stages)>,
    pub(super) cons_before: Stages,
    pub(super) kpass_group: Option<usize>,
}

/// Per-`TexId` hazard state separating whole-texture accesses from single `(level, layer)` attachment accesses.
#[derive(Default)]
pub(super) struct TexHazard {
    pub(super) whole: Hazard,
    one: Option<(Subres, Hazard)>,
    rest: Vec<(Subres, Hazard)>,
}

impl TexHazard {
    fn find_slice(&self, k: Subres) -> Option<&Hazard> {
        if let Some((sk, h)) = &self.one
            && *sk == k
        {
            return Some(h);
        }
        self.rest.iter().find(|(sk, _)| *sk == k).map(|(_, h)| h)
    }

    fn slice_mut(&mut self, k: Subres) -> &mut Hazard {
        if self.one.is_none() || matches!(self.one, Some((sk, _)) if sk == k) {
            return &mut self.one.get_or_insert((k, Hazard::default())).1;
        }
        if let Some(pos) = self.rest.iter().position(|(sk, _)| *sk == k) {
            return &mut self.rest[pos].1;
        }
        let idx = self.rest.len();
        self.rest.push((k, Hazard::default()));
        &mut self.rest[idx].1
    }

    fn apply_read_wait(h: &Hazard, sink: &mut WaitSink<'_>) -> bool {
        let Some(w) = h.write else {
            return false;
        };
        if sink
            .kpass_group
            .is_some_and(|g| h.last_write.is_some_and(|prod| prod >= g))
        {
            return false;
        }
        note_max(sink.nearest, h.last_write);
        if let Some(prod) = h.last_write
            && h.fence_write
            && !h.alias_write
        {
            sink.fence_edges.push((prod, w, sink.cons_before));
        } else {
            *sink.queue_after = join(*sink.queue_after, w);
            *sink.queue_writes = true;
            *sink.queue_alias |= h.alias_write;
            sink.queue_hit = true;
        }
        true
    }

    fn apply_write_wait(h: &Hazard, sink: &mut WaitSink<'_>) {
        if let Some(w) = h.write
            && !sink
                .kpass_group
                .is_some_and(|g| h.last_write.is_some_and(|prod| prod >= g))
        {
            note_max(sink.nearest, h.last_write);
            if let Some(prod) = h.last_write
                && h.fence_write
                && !h.alias_write
            {
                sink.fence_edges.push((prod, w, sink.cons_before));
            } else {
                *sink.queue_after = join(*sink.queue_after, w);
                *sink.queue_writes = true;
                *sink.queue_alias |= h.alias_write;
                sink.queue_hit = true;
            }
        }
        if let Some(r) = h.read {
            note_max(sink.nearest, h.last_read);
            if h.last_read.is_some() && !h.read_overflow {
                for entry in h.read_passes.into_iter().flatten() {
                    sink.fence_edges.push((entry.0, entry.1, sink.cons_before));
                }
            } else {
                *sink.queue_after = join(*sink.queue_after, r);
                sink.queue_hit = true;
            }
        }
    }

    /// Accumulates RAW barriers required before reading `sub` (`None` = whole texture). Returns true if any write hazard matched.
    pub(super) fn wait_read(&self, sub: Option<Subres>, sink: &mut WaitSink<'_>) -> bool {
        let mut hit = Self::apply_read_wait(&self.whole, sink);
        match sub {
            None => {
                if let Some((_, h)) = &self.one {
                    hit |= Self::apply_read_wait(h, sink);
                }
                for (_, h) in &self.rest {
                    hit |= Self::apply_read_wait(h, sink);
                }
            }
            Some(k) => {
                if let Some(h) = self.find_slice(k) {
                    hit |= Self::apply_read_wait(h, sink);
                }
            }
        }
        hit
    }

    /// Accumulates WAW and WAR barriers required before writing `sub` (`None` = whole texture).
    pub(super) fn wait_write(&self, sub: Option<Subres>, sink: &mut WaitSink<'_>) {
        Self::apply_write_wait(&self.whole, sink);
        match sub {
            None => {
                if let Some((_, h)) = &self.one {
                    Self::apply_write_wait(h, sink);
                }
                for (_, h) in &self.rest {
                    Self::apply_write_wait(h, sink);
                }
            }
            Some(k) => {
                if let Some(h) = self.find_slice(k) {
                    Self::apply_write_wait(h, sink);
                }
            }
        }
    }

    /// Expires completed-frame hazards for whole and slice entries; returns true if any hazard remains pending.
    pub(super) fn advance_frame(&mut self, completed_epoch: u64) -> bool {
        self.whole.advance_frame(completed_epoch);
        if let Some((_, h)) = &mut self.one {
            h.advance_frame(completed_epoch);
            if h.is_empty() {
                self.one = None;
            }
        }
        self.rest.retain_mut(|(_, h)| {
            h.advance_frame(completed_epoch);
            !h.is_empty()
        });
        !self.whole.is_empty() || self.one.is_some() || !self.rest.is_empty()
    }

    /// Records a completed write dependency at `exec_pos` in `epoch`. Whole writes subsume all slice hazards.
    pub(super) fn record_write(
        &mut self,
        sub: Option<Subres>,
        stages: Stages,
        alias_write: bool,
        fence_write: bool,
        exec_pos: usize,
        epoch: u64,
    ) {
        let h = Hazard {
            write: Some(stages),
            read: None,
            alias_write,
            fence_write,
            last_write: Some(exec_pos),
            last_read: None,
            read_passes: [None; 16],
            read_overflow: false,
            write_epoch: epoch,
            read_epoch: 0,
        };
        match sub {
            None => {
                self.whole = h;
                self.one = None;
                self.rest.clear();
            }
            Some(k) => {
                *self.slice_mut(k) = h;
            }
        }
    }

    /// Records a completed read dependency at `exec_pos` in `epoch`.
    pub(super) fn record_read(
        &mut self,
        sub: Option<Subres>,
        stages: Stages,
        exec_pos: usize,
        epoch: u64,
    ) {
        let h = match sub {
            None => &mut self.whole,
            Some(k) => self.slice_mut(k),
        };
        h.read = join(h.read, stages);
        h.last_read = Some(exec_pos);
        h.read_epoch = h.read_epoch.max(epoch);
        if h.read_overflow {
            return;
        }
        for slot in &mut h.read_passes {
            match slot {
                Some((p, s)) if *p == exec_pos => {
                    *s = *s | stages;
                    return;
                }
                None => {
                    *slot = Some((exec_pos, stages));
                    return;
                }
                _ => {}
            }
        }
        h.read_overflow = true;
    }
}

/// Accumulates queue-barrier fallback stages before merging into `pre_after`/`after`.
#[derive(Default)]
pub(super) struct QueueAcc {
    pub(super) after: Option<Stages>,
    pub(super) writes: bool,
    pub(super) alias: bool,
}

impl TexHazard {
    /// Applies a read or write wait on `self` into `acc` / `fence_edges`, returning `true` on a queue-barrier hit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn wait_into(
        &self,
        sub: Option<Subres>,
        cons_before: Stages,
        is_write: bool,
        kpass_group: Option<usize>,
        acc: &mut QueueAcc,
        nearest: &mut Option<usize>,
        fence_edges: &mut Vec<(usize, Stages, Stages)>,
    ) -> bool {
        let mut sink = WaitSink {
            queue_after: &mut acc.after,
            queue_writes: &mut acc.writes,
            queue_alias: &mut acc.alias,
            queue_hit: false,
            nearest,
            fence_edges,
            cons_before,
            kpass_group,
        };
        if is_write {
            self.wait_write(sub, &mut sink);
            false
        } else {
            self.wait_read(sub, &mut sink) && sink.queue_hit
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::BarrierState;
    use crate::fastmap::{FastMap, FastSet};
    use nxkit_metal::Stages;
    use nxkit_nvn::frame::{ClearKeeps, Cmd, Frame, Span, TargetView};
    use nxkit_nvn::passes::{
        AttachmentPlan, Boundary, LoadAction, Pass, PassKind, PassPlan, Slot, StoreAction,
    };
    use nxkit_nvn::resource::TexId;

    #[test]
    fn single_subres_write_clears_stale_whole_read_stages() {
        let att = AttachmentPlan::from_parts(
            TexId(0),
            Slot::Color(0),
            TargetView::from_words([0x0003u32, 0, 0, 0]),
            0,
            LoadAction::Load,
            StoreAction::Store,
            false,
            false,
            ClearKeeps::Nothing,
            32,
        );
        let span0 = Span { start: 0, len: 1 };
        let frame = Frame {
            cmds: vec![Cmd::Dispatch {
                reads: span0,
                writes: Span::default(),
            }],
            lists: vec![TexId(0)],
            ..Frame::default()
        };
        let plan = PassPlan::from_parts(
            vec![
                Pass::from_parts(PassKind::Compute, Boundary::Foreign, 0..1, 0..0, 0..1, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
            ],
            vec![att, att],
            vec![TexId(0)],
            Vec::new(),
            Default::default(),
        );
        let single: FastSet<TexId> = [TexId(0)].into_iter().collect();
        let mut state = BarrierState::default();
        let barriers = state.plan_ordered(
            &frame,
            &plan,
            &FastMap::default(),
            None,
            &[],
            &FastSet::default(),
            &crate::clearfold::ClearFold::empty(),
            &[0, 1, 2],
            &FastMap::default(),
            &[false; 3],
            &[false; 3],
            &single,
        );
        assert!(barriers.before[1].is_none());
        assert_eq!(barriers.wait_fences[1].len(), 1);
        assert_eq!(barriers.wait_fences[1][0].prod_exec, 0);
        assert_eq!(barriers.signal_fences[0][0].after, Stages::DISPATCH);
        assert!(
            barriers.before[2].is_none(),
            "second writer of single-subres RT must not re-wait on cleared DISPATCH read"
        );
        assert_eq!(barriers.wait_fences[2].len(), 1);
        assert_eq!(barriers.wait_fences[2][0].prod_exec, 1);
        assert_eq!(barriers.signal_fences[1][0].after, Stages::FRAGMENT);
    }

    #[test]
    fn advance_frame_expires_completed_seeds_and_clears_inflight_exec_pos() {
        let mut state = BarrierState::default();
        state.advance_frame(1, 0);
        state.seed(TexId(10), Stages::BLIT);
        state.pending.entry(TexId(11)).or_default().record_write(
            None,
            Stages::FRAGMENT,
            false,
            true,
            3,
            1,
        );

        // Epoch 2 starts while epoch 1 is still in flight: static seed and write stay, but frame-local exec_pos clears.
        state.advance_frame(2, 0);
        let h10 = &state.pending.get(&TexId(10)).unwrap().whole;
        assert_eq!(h10.write, Some(Stages::BLIT));
        let h11 = &state.pending.get(&TexId(11)).unwrap().whole;
        assert_eq!(h11.write, Some(Stages::FRAGMENT));
        assert_eq!(h11.last_write, None);
        assert!(!h11.fence_write);

        // Epoch 2 writes TexId(12); then epoch 3 retires epoch 1, purging TexId(10) and TexId(11) only.
        state.pending.entry(TexId(12)).or_default().record_write(
            None,
            Stages::FRAGMENT,
            false,
            true,
            0,
            2,
        );
        state.advance_frame(3, 1);
        assert!(!state.pending.contains_key(&TexId(10)));
        assert!(!state.pending.contains_key(&TexId(11)));
        let h12 = &state.pending.get(&TexId(12)).unwrap().whole;
        assert_eq!(h12.write, Some(Stages::FRAGMENT));
        assert_eq!(h12.last_write, None);
    }

    #[test]
    fn up_to_sixteen_readers_keep_pass_exact_war_fences_without_overflow() {
        let att = AttachmentPlan::from_parts(
            TexId(0),
            Slot::Color(0),
            TargetView::default(),
            0,
            LoadAction::Clear,
            StoreAction::Store,
            false,
            false,
            ClearKeeps::Nothing,
            32,
        );
        let span0 = Span { start: 0, len: 1 };
        let mut cmds = Vec::new();
        let mut passes = Vec::new();
        for i in 0..8u32 {
            cmds.push(Cmd::Dispatch {
                reads: span0,
                writes: Span::default(),
            });
            passes.push(Pass::from_parts(
                PassKind::Compute,
                Boundary::Foreign,
                i..i + 1,
                0..0,
                0..1,
                0..0,
            ));
        }
        passes.push(Pass::from_parts(
            PassKind::Render,
            Boundary::Targets,
            8..8,
            0..1,
            0..0,
            0..0,
        ));
        let frame = Frame {
            cmds,
            lists: vec![TexId(0)],
            ..Frame::default()
        };
        let plan = PassPlan::from_parts(
            passes,
            vec![att],
            vec![TexId(0)],
            Vec::new(),
            Default::default(),
        );
        let order: Vec<usize> = (0..9).collect();
        let mut state = BarrierState::default();
        let barriers = state.plan_ordered(
            &frame,
            &plan,
            &FastMap::default(),
            None,
            &[],
            &FastSet::default(),
            &crate::clearfold::ClearFold::empty(),
            &order,
            &FastMap::default(),
            &[false; 9],
            &[false; 9],
            &FastSet::default(),
        );
        assert!(
            barriers.before[8].is_none(),
            "8 readers should not overflow to queue barrier"
        );
        assert_eq!(barriers.wait_fences[8].len(), 8);
    }
}
