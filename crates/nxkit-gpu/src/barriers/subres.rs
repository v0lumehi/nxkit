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
    pub(super) read_passes: [Option<(usize, Stages)>; 4],
    /// Set on pre-frame `note_read` seeds or when more than 4 passes read since `last_write`.
    pub(super) read_overflow: bool,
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
        if let Some(w) = h.write {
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

    /// Records a completed write dependency at `exec_pos`. Whole writes subsume all slice hazards.
    pub(super) fn record_write(
        &mut self,
        sub: Option<Subres>,
        stages: Stages,
        alias_write: bool,
        fence_write: bool,
        exec_pos: usize,
    ) {
        let h = Hazard {
            write: Some(stages),
            read: None,
            alias_write,
            fence_write,
            last_write: Some(exec_pos),
            last_read: None,
            read_passes: [None; 4],
            read_overflow: false,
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

    /// Records a completed read dependency at `exec_pos`.
    pub(super) fn record_read(&mut self, sub: Option<Subres>, stages: Stages, exec_pos: usize) {
        let h = match sub {
            None => &mut self.whole,
            Some(k) => self.slice_mut(k),
        };
        h.read = join(h.read, stages);
        h.last_read = Some(exec_pos);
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
}
