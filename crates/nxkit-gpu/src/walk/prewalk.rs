//! Speculative walking of held submits while another thread waits for the GPU.

use std::sync::Arc;
use std::time::Instant;

use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::mem::GuestMem;
use nxkit_nvn::record::ext::Ext;

use super::{QueueState, SnapKey, State, Walker};
use crate::detail::{DispatchDetail, DrawDetail, FrameDetail, UboDetail};
use crate::fastmap::{FastMap, FastSet};

/// Sorts and merges overlapping or touching `[start, end)` intervals in place, dropping empty ones.
pub(in crate::walk) fn sort_and_merge(ranges: &mut Vec<(u64, u64)>) {
    if ranges.len() <= 1 {
        ranges.retain(|&(s, e)| s < e);
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for i in 0..ranges.len() {
        let (s, e) = ranges[i];
        if s >= e {
            continue;
        }
        if write > 0 && s <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(e);
        } else {
            ranges[write] = (s, e);
            write += 1;
        }
    }
    ranges.truncate(write);
}

/// A deferred `UpdateUniform` captured during [`Walker::prewalk`] without mutating guest memory.
pub(super) struct PreUpdate {
    pub(super) draw_idx: usize,
    pub(super) dispatch_idx: usize,
    pub(super) ext: Ext,
}

/// Consumed [`PreWalked`] buffers held until the next background prewalk frees them off `rt-release`.
pub(super) struct RetiredPrewalk {
    _in_state: Box<State>,
    _spans: Vec<(u64, u64)>,
    _unique_ubos: Vec<SnapKey>,
    _updates: Vec<PreUpdate>,
    _handles: Vec<CommandHandle>,
    _ubo_draws: FastMap<SnapKey, Vec<u32>>,
}

/// Result of a speculative [`Walker::prewalk`] for one held queue.
pub(super) struct PreWalked {
    handles: Vec<CommandHandle>,
    origin_lower_left: bool,
    in_state: Box<State>,
    out_state: Box<State>,
    in_gen: u64,
    out_gen: u64,
    prog_epoch: u64,
    updated_epoch: u64,
    needs_snaps: bool,
    spans: Vec<(u64, u64)>,
    updates: Vec<PreUpdate>,
    unique_ubos: Vec<SnapKey>,
    ubo_draws: FastMap<SnapKey, Vec<u32>>,
    detail: FrameDetail,
    records: u32,
}

/// One speculative piece of a split recording walked in advance (`Walker::prewalk_pieces`).
pub(super) struct PrePiece {
    pub(super) handle: u64,
    pub(super) start: Vec<u64>,
    pub(super) stop: Option<Vec<u64>>,
    pub(super) pw: PreWalked,
}

#[derive(PartialEq, Eq)]
pub(super) enum PreOpKey {
    Submit(Vec<CommandHandle>),
    Piece {
        handle: u64,
        start: Vec<u64>,
        stop: Option<Vec<u64>>,
    },
}

/// One speculative op in a queue's multi-op prewalk cache (`Walker::prewalk_ops`).
pub(super) struct PreOpEntry {
    pub(super) key: PreOpKey,
    pub(super) queue_origin: bool,
    pub(super) pw: PreWalked,
}

impl PreWalked {
    /// True if any sorted disjoint span overlaps any interval in `sorted_ranges`.
    pub(super) fn overlaps_any(&self, sorted_ranges: &[(u64, u64)]) -> bool {
        let (Some(&(s0, _)), Some(&(_, s_end))) = (self.spans.first(), self.spans.last()) else {
            return false;
        };
        let (Some(&(r0, _)), Some(&(_, r_end))) = (sorted_ranges.first(), sorted_ranges.last())
        else {
            return false;
        };
        if r_end <= s0 || s_end <= r0 {
            return false;
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.spans.len() && j < sorted_ranges.len() {
            let (ps, pe) = self.spans[i];
            let (rs, re) = sorted_ranges[j];
            if rs < pe && ps < re {
                return true;
            }
            if pe <= rs {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }
}

impl Walker {
    pub(super) fn note_prewalk_span(&mut self, start: u64, end: u64) {
        if !self.prewalking {
            return;
        }
        match self.prewalk_spans.last_mut() {
            Some((s, e)) if start <= *e && *s <= end => {
                *s = (*s).min(start);
                *e = (*e).max(end);
            }
            _ => self.prewalk_spans.push((start, end)),
        }
    }
    /// Packs the results of a completed speculative walk into a [`PreWalked`].
    #[allow(clippy::too_many_arguments)]
    fn finish_prewalk(
        &mut self,
        handles: Vec<CommandHandle>,
        origin_lower_left: bool,
        in_state: Box<State>,
        out_state: Box<State>,
        in_gen: u64,
        saved_out: FrameDetail,
        records_before: u64,
    ) -> PreWalked {
        let mut spans = std::mem::take(&mut self.prewalk_spans);
        sort_and_merge(&mut spans);
        let updates = std::mem::take(&mut self.prewalk_updates);
        let unique_ubos = std::mem::take(&mut *self.prewalk_ubos.borrow_mut());
        let detail = std::mem::replace(&mut self.out, saved_out);
        let records = (self.counters.records - records_before) as u32;
        self.counters.records = records_before;
        let ubo_draws = Self::build_ubo_draws(&detail, unique_ubos.len());
        let out_gen = self.alloc_state_gen();
        PreWalked {
            handles,
            origin_lower_left,
            in_state,
            out_state,
            in_gen,
            out_gen,
            prog_epoch: self.prog_epoch,
            updated_epoch: self.updated_epoch,
            needs_snaps: self.prewalk_needs_snaps.get(),
            spans,
            updates,
            unique_ubos,
            ubo_draws,
            detail,
            records,
        }
    }

    /// Runs one speculative `submit` or `submit_range` body without mutating guest memory or `self.queues`.
    #[allow(clippy::too_many_arguments)]
    fn run_prewalk_body<M: GuestMem>(
        &mut self,
        mem: &mut M,
        st: &mut Box<State>,
        handles: Vec<CommandHandle>,
        device_origin: bool,
        queue_origin: bool,
        stop: Option<Vec<u64>>,
        in_state: Box<State>,
        in_gen: u64,
        body: impl FnOnce(&mut Self, &mut M, &mut State),
    ) -> (PreWalked, bool) {
        self.snaps.get_mut().clear();
        let saved_out = std::mem::take(&mut self.out);
        let saved_origin = std::mem::replace(&mut self.origin_lower_left, device_origin);
        let records_before = self.counters.records;
        let saved_bypass = std::mem::replace(&mut self.bypass, true);
        self.stop = stop;
        self.at.clear();
        self.stopped = false;
        self.prewalking = true;
        self.prewalk_aborted = false;
        self.prewalk_needs_snaps.set(false);
        self.prewalk_spans.clear();
        self.prewalk_updates.clear();
        self.prewalk_ubos.borrow_mut().clear();
        body(self, mem, st);
        let aborted = self.prewalk_aborted;
        self.stop = None;
        self.stopped = false;
        self.prewalking = false;
        self.prewalk_aborted = false;
        self.bypass = saved_bypass;
        self.origin_lower_left = saved_origin;
        self.snaps.get_mut().clear();
        let pw = self.finish_prewalk(
            handles,
            queue_origin,
            in_state,
            st.clone(),
            in_gen,
            saved_out,
            records_before,
        );
        (pw, aborted)
    }

    /// Speculatively walks `handles` for a held submit on `queue` without mutating guest memory or queue state.
    /// Aborts immediately if a recording mutates memory (`UpdateUniform`) or uses transform feedback.
    pub(crate) fn prewalk<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        handles: &[CommandHandle],
        origin_lower_left: bool,
    ) {
        self.retired_prewalks.clear();
        self.drain_invalidations();
        self.prewalked.remove(&queue);
        if self.feedback.active() {
            return;
        }
        let (in_state, in_gen) = self.queues.get(&queue).map_or_else(
            || (Box::new(State::default()), 0),
            |qs| (qs.state.clone(), qs.state_gen),
        );
        let mut st = in_state.clone();
        st.origins[0] = origin_lower_left;
        let (pw, aborted) = self.run_prewalk_body(
            mem,
            &mut st,
            handles.to_vec(),
            origin_lower_left,
            origin_lower_left,
            None,
            in_state,
            in_gen,
            |w, mem, st| {
                for h in handles {
                    st.copy_strides = [0; 2];
                    w.walk_top(mem, st, h.0);
                    if w.prewalk_aborted {
                        break;
                    }
                }
            },
        );
        if !aborted {
            self.prewalked.insert(queue, pw);
        }
    }

    /// Speculatively walks split recording pieces on `queue` in order without mutating guest memory or queue state.
    pub(crate) fn prewalk_pieces<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        pieces: &[(CommandHandle, Vec<u64>, Option<Vec<u64>>)],
        origin_lower_left: bool,
    ) {
        self.retired_prewalks.clear();
        self.drain_invalidations();
        self.prewalked_pieces.remove(&queue);
        if self.feedback.active() || pieces.is_empty() {
            return;
        }
        let (mut st, mut in_gen) = self.queues.get(&queue).map_or_else(
            || (Box::new(State::default()), 0),
            |qs| (qs.state.clone(), qs.state_gen),
        );
        let mut out_pieces = std::collections::VecDeque::with_capacity(pieces.len());
        for (handle, start, stop) in pieces {
            let in_state = st.clone();
            st.origins[0] = origin_lower_left;
            if *start == [handle.0] {
                st.copy_strides = [0; 2];
            }
            let (pw, aborted) = self.run_prewalk_body(
                mem,
                &mut st,
                vec![*handle],
                origin_lower_left,
                origin_lower_left,
                stop.clone(),
                in_state,
                in_gen,
                |w, mem, st| {
                    w.resume(mem, st, start, 0);
                },
            );
            if aborted {
                self.pw_stats.aborts += 1;
                break;
            }
            in_gen = pw.out_gen;
            out_pieces.push_back(PrePiece {
                handle: handle.0,
                start: start.clone(),
                stop: stop.clone(),
                pw,
            });
        }
        if !out_pieces.is_empty() {
            self.prewalked_pieces.insert(queue, out_pieces);
        }
    }

    /// Incrementally prewalks all held `ops` on `queue`, reusing any still-valid prefix from earlier runs.
    pub(crate) fn prewalk_ops<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        ops: &[nxkit_nvn::backend::PrewalkOp],
    ) {
        use nxkit_nvn::backend::PrewalkOp;

        self.retired_prewalks.clear();
        self.drain_invalidations();
        if self.feedback.active() || ops.is_empty() {
            self.prewalked_ops.remove(&queue);
            return;
        }
        let mut out = self.prewalked_ops.remove(&queue).unwrap_or_default();
        let (base_state, base_gen) = self.queues.get(&queue).map_or_else(
            || (Box::new(State::default()), 0),
            |qs| (qs.state.clone(), qs.state_gen),
        );
        let mut matched = 0usize;
        for (idx, (entry, op)) in out.iter().zip(ops.iter()).enumerate() {
            let (key_ok, op_origin) = match (&entry.key, op) {
                (PreOpKey::Submit(eh), PrewalkOp::Submit { handles, origin }) => {
                    (eh == handles, *origin)
                }
                (
                    PreOpKey::Piece {
                        handle: eh,
                        start: es,
                        stop: est,
                    },
                    PrewalkOp::Piece {
                        handle,
                        start,
                        stop,
                        origin,
                    },
                ) => (*eh == handle.0 && es == start && est == stop, *origin),
                _ => (false, false),
            };
            if !key_ok
                || entry.queue_origin != op_origin
                || entry.pw.origin_lower_left != self.origin_lower_left
                || entry.pw.prog_epoch != self.prog_epoch
                || entry.pw.updated_epoch != self.updated_epoch
            {
                break;
            }
            let (prev_state, prev_gen) = if idx == 0 {
                (&*base_state, base_gen)
            } else {
                let prev = &out[idx - 1].pw;
                (&*prev.out_state, prev.out_gen)
            };
            let state_ok = if prev_state.origins[1] == op_origin {
                if entry.pw.in_gen != u64::MAX && prev_gen == entry.pw.in_gen {
                    debug_assert!(&*entry.pw.in_state == prev_state);
                    true
                } else {
                    &*entry.pw.in_state == prev_state
                }
            } else {
                let mut expected_in = prev_state.clone();
                expected_in.origins[1] = op_origin;
                *entry.pw.in_state == expected_in
            };
            if !state_ok {
                break;
            }
            matched += 1;
        }
        out.truncate(matched);

        if matched < ops.len() {
            let (mut st, mut prev_gen) = match out.back() {
                Some(e) => (e.pw.out_state.clone(), e.pw.out_gen),
                None => (base_state, base_gen),
            };
            let device_origin = self.origin_lower_left;
            for op in &ops[matched..] {
                match op {
                    PrewalkOp::Submit { handles, origin } => {
                        let in_gen = if st.origins[1] == *origin {
                            prev_gen
                        } else {
                            st.origins[1] = *origin;
                            u64::MAX
                        };
                        let in_state = st.clone();
                        st.origins[0] = device_origin;
                        let (pw, aborted) = self.run_prewalk_body(
                            mem,
                            &mut st,
                            handles.clone(),
                            device_origin,
                            device_origin,
                            None,
                            in_state,
                            in_gen,
                            |w, mem, st| {
                                for h in handles {
                                    st.copy_strides = [0; 2];
                                    w.walk_top(mem, st, h.0);
                                    if w.prewalk_aborted {
                                        break;
                                    }
                                }
                            },
                        );
                        if aborted {
                            self.pw_stats.aborts += 1;
                            break;
                        }
                        prev_gen = pw.out_gen;
                        out.push_back(PreOpEntry {
                            key: PreOpKey::Submit(handles.clone()),
                            queue_origin: *origin,
                            pw,
                        });
                    }
                    PrewalkOp::Piece {
                        handle,
                        start,
                        stop,
                        origin,
                    } => {
                        let in_gen = if st.origins[1] == *origin {
                            prev_gen
                        } else {
                            st.origins[1] = *origin;
                            u64::MAX
                        };
                        let in_state = st.clone();
                        st.origins[0] = device_origin;
                        if *start == [handle.0] {
                            st.copy_strides = [0; 2];
                        }
                        let (pw, aborted) = self.run_prewalk_body(
                            mem,
                            &mut st,
                            vec![*handle],
                            device_origin,
                            device_origin,
                            stop.clone(),
                            in_state,
                            in_gen,
                            |w, mem, st| {
                                w.resume(mem, st, start, 0);
                            },
                        );
                        if aborted {
                            self.pw_stats.aborts += 1;
                            break;
                        }
                        prev_gen = pw.out_gen;
                        out.push_back(PreOpEntry {
                            key: PreOpKey::Piece {
                                handle: handle.0,
                                start: start.clone(),
                                stop: stop.clone(),
                            },
                            queue_origin: *origin,
                            pw,
                        });
                    }
                }
            }
        }
        if !out.is_empty() {
            self.prewalked_ops.insert(queue, out);
        }
    }

    fn build_ubo_draws(detail: &FrameDetail, unique_count: usize) -> FastMap<SnapKey, Vec<u32>> {
        let mut ubo_draws: FastMap<SnapKey, Vec<u32>> =
            FastMap::with_capacity_and_hasher(unique_count, Default::default());
        for (idx, d) in detail.draws.iter().enumerate() {
            let idx = idx as u32;
            for u in &d.ubos {
                let list = ubo_draws.entry((u.address, u.size)).or_default();
                if list.last().copied() != Some(idx) {
                    list.push(idx);
                }
            }
        }
        ubo_draws
    }

    /// Consumes a matching speculative walk for `(queue, handles)` if all preconditions still hold.
    pub(super) fn apply_prewalked<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        handles: &[CommandHandle],
        started: Instant,
    ) -> bool {
        if let Some(front) = self.prewalked_ops.get(&queue).and_then(|q| q.front()) {
            let matches = matches!(&front.key, PreOpKey::Submit(h) if h.as_slice() == handles);
            if !matches {
                self.pw_stats.misses += 1;
                self.pw_stats.miss_key += 1;
                self.prewalked_ops.remove(&queue);
                return false;
            }
            let Some(entry) = self
                .prewalked_ops
                .get_mut(&queue)
                .and_then(|q| q.pop_front())
            else {
                return false;
            };
            if self
                .prewalked_ops
                .get(&queue)
                .is_some_and(std::collections::VecDeque::is_empty)
            {
                self.prewalked_ops.remove(&queue);
            }
            let applied =
                self.apply_prewalked_entry(mem, queue, entry.pw, handles.len() as u32, started);
            if !applied {
                self.prewalked_ops.remove(&queue);
            }
            return applied;
        }
        let Some(pw) = self.prewalked.remove(&queue) else {
            self.pw_stats.misses += 1;
            self.pw_stats.miss_empty += 1;
            return false;
        };
        if pw.handles != handles {
            self.pw_stats.misses += 1;
            self.pw_stats.miss_key += 1;
            return false;
        }
        self.apply_prewalked_entry(mem, queue, pw, handles.len() as u32, started)
    }

    /// Consumes the next speculative piece walk on `queue` when `(handle, start, stop)` and preconditions match.
    pub(super) fn apply_prewalked_piece<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        handle: u64,
        start: &[u64],
        stop: Option<&[u64]>,
        started: Instant,
    ) -> bool {
        if let Some(front) = self.prewalked_ops.get(&queue).and_then(|q| q.front()) {
            let matches = matches!(
                &front.key,
                PreOpKey::Piece { handle: eh, start: es, stop: est }
                    if *eh == handle && es.as_slice() == start && est.as_deref() == stop
            );
            if !matches {
                self.pw_stats.misses += 1;
                self.pw_stats.miss_key += 1;
                self.prewalked_ops.remove(&queue);
                return false;
            }
            let Some(entry) = self
                .prewalked_ops
                .get_mut(&queue)
                .and_then(|q| q.pop_front())
            else {
                return false;
            };
            if self
                .prewalked_ops
                .get(&queue)
                .is_some_and(std::collections::VecDeque::is_empty)
            {
                self.prewalked_ops.remove(&queue);
            }
            let applied = self.apply_prewalked_entry(
                mem,
                queue,
                entry.pw,
                u32::from(start == [handle]),
                started,
            );
            if !applied {
                self.prewalked_ops.remove(&queue);
            }
            return applied;
        }
        let Some(front) = self.prewalked_pieces.get(&queue).and_then(|q| q.front()) else {
            self.pw_stats.misses += 1;
            self.pw_stats.miss_empty += 1;
            return false;
        };
        let matches = front.handle == handle && front.start == start && front.stop.as_deref() == stop;
        if !matches {
            self.pw_stats.misses += 1;
            self.pw_stats.miss_key += 1;
            self.prewalked_pieces.remove(&queue);
            return false;
        }
        let Some(piece) = self
            .prewalked_pieces
            .get_mut(&queue)
            .and_then(|q| q.pop_front())
        else {
            return false;
        };
        if self
            .prewalked_pieces
            .get(&queue)
            .is_some_and(std::collections::VecDeque::is_empty)
        {
            self.prewalked_pieces.remove(&queue);
        }
        let applied = self.apply_prewalked_entry(
            mem,
            queue,
            piece.pw,
            u32::from(start == [handle]),
            started,
        );
        if !applied {
            self.prewalked_pieces.remove(&queue);
        }
        applied
    }

    fn apply_prewalked_entry<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        mut pw: PreWalked,
        recordings: u32,
        started: Instant,
    ) -> bool {
        let cur = self.queues.get(&queue);
        let cur_gen = cur.map_or(0, |qs| qs.state_gen);
        let state_matches = if pw.in_gen != u64::MAX && cur_gen == pw.in_gen {
            debug_assert!(cur.map_or_else(
                || *pw.in_state == State::default(),
                |qs| *qs.state == *pw.in_state
            ));
            true
        } else {
            cur.map_or_else(
                || *pw.in_state == State::default(),
                |qs| *qs.state == *pw.in_state,
            )
        };
        if pw.origin_lower_left != self.origin_lower_left
            || pw.prog_epoch != self.prog_epoch
            || self.feedback.active()
            || !state_matches
        {
            self.pw_stats.misses += 1;
            self.pw_stats.miss_state += 1;
            return false;
        }
        let check_existing = pw.needs_snaps || pw.updated_epoch != self.updated_epoch;
        if check_existing || !pw.updates.is_empty() {
            let mut overlapping = FastSet::default();
            let (mut min_addr, mut max_addr) = (u64::MAX, 0u64);
            let mut update_ranges = std::mem::take(&mut self.scratch_ranges);
            update_ranges.clear();
            for upd in &pw.updates {
                let at = upd.ext.word64(0).saturating_add(upd.ext.word64(4));
                let len = usize::from(upd.ext.arg)
                    .min(upd.ext.words().get(6..).map_or(0, |w| w.len() * 4));
                Self::insert_merged(&mut update_ranges, at, at.saturating_add(len as u64), 0);
            }
            if check_existing || !update_ranges.is_empty() {
                for &(addr, size) in &pw.unique_ubos {
                    if (check_existing && self.is_updated_range(addr, size))
                        || (!update_ranges.is_empty()
                            && Self::ranges_overlap(&update_ranges, addr, size))
                    {
                        overlapping.insert((addr, size));
                        min_addr = min_addr.min(addr);
                        max_addr = max_addr.max(addr);
                    }
                }
            }
            self.scratch_ranges = update_ranges;
            self.snaps.get_mut().clear();
            if overlapping.is_empty() {
                if !pw.updates.is_empty() {
                    let mut bytes = std::mem::take(&mut self.update_bytes);
                    for upd in &pw.updates {
                        self.write_update(mem, &upd.ext, &mut bytes);
                    }
                    self.update_bytes = bytes;
                }
            } else {
                let mut affected = Vec::new();
                for key in &overlapping {
                    if let Some(draws) = pw.ubo_draws.get(key) {
                        affected.extend_from_slice(draws);
                    }
                }
                affected.sort_unstable();
                affected.dedup();
                self.apply_updates_targeted(
                    mem,
                    &mut pw,
                    &affected,
                    &overlapping,
                    min_addr,
                    max_addr,
                );
            }
        }
        let draws_added = pw.detail.draws.len() as u32;
        let dispatches_added = pw.detail.dispatches.len() as u32;
        self.out.append(pw.detail);
        self.queues.insert(
            queue,
            QueueState {
                state: pw.out_state,
                state_gen: pw.out_gen,
            },
        );
        self.retired_prewalks.push(RetiredPrewalk {
            _in_state: pw.in_state,
            _spans: pw.spans,
            _unique_ubos: pw.unique_ubos,
            _updates: pw.updates,
            _handles: pw.handles,
            _ubo_draws: pw.ubo_draws,
        });
        let c = &mut self.counters;
        c.submits += 1;
        c.recordings += recordings;
        c.records += u64::from(pw.records);
        c.draws += draws_added;
        c.dispatches += dispatches_added;
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.pw_stats.hits += 1;
        self.pw_stats.apply_ns = self.pw_stats.apply_ns.saturating_add(ns);
        c.ns += ns;
        if self.prof.on() {
            self.prof.report(
                u64::from(pw.records),
                draws_added as usize,
                dispatches_added as usize,
                ns,
            );
        }
        true
    }

    fn apply_updates_targeted<M: GuestMem>(
        &mut self,
        mem: &mut M,
        pw: &mut PreWalked,
        affected: &[u32],
        overlapping: &FastSet<SnapKey>,
        min_addr: u64,
        max_addr: u64,
    ) {
        let mut pos = 0usize;
        let mut disp_idx = 0usize;
        let mut bytes = std::mem::take(&mut self.update_bytes);
        for upd in &pw.updates {
            while pos < affected.len() && (affected[pos] as usize) < upd.draw_idx {
                self.refresh_draw_ubos(
                    mem,
                    &mut pw.detail.draws[affected[pos] as usize],
                    overlapping,
                    min_addr,
                    max_addr,
                );
                pos += 1;
            }
            while disp_idx < upd.dispatch_idx {
                self.refresh_dispatch_ubos(
                    mem,
                    &mut pw.detail.dispatches[disp_idx],
                    overlapping,
                    min_addr,
                    max_addr,
                );
                disp_idx += 1;
            }
            self.write_update(mem, &upd.ext, &mut bytes);
        }
        self.update_bytes = bytes;
        while pos < affected.len() {
            self.refresh_draw_ubos(
                mem,
                &mut pw.detail.draws[affected[pos] as usize],
                overlapping,
                min_addr,
                max_addr,
            );
            pos += 1;
        }
        while disp_idx < pw.detail.dispatches.len() {
            self.refresh_dispatch_ubos(
                mem,
                &mut pw.detail.dispatches[disp_idx],
                overlapping,
                min_addr,
                max_addr,
            );
            disp_idx += 1;
        }
    }

    fn refresh_draw_ubos<M: GuestMem>(
        &self,
        mem: &mut M,
        slot: &mut Arc<DrawDetail>,
        overlapping: &FastSet<SnapKey>,
        min_addr: u64,
        max_addr: u64,
    ) {
        let hit_ubo = |u: &UboDetail| {
            u.address >= min_addr
                && u.address <= max_addr
                && overlapping.contains(&(u.address, u.size))
        };
        if slot.ubos.iter().any(hit_ubo) {
            let draw = Arc::make_mut(slot);
            for u in draw.ubos.iter_mut().filter(|u| hit_ubo(u)) {
                u.snapshot = self.snapshot(mem, u.address, u.size);
            }
            draw.has_snapshot = draw.ubos.iter().any(|u| u.snapshot.is_some());
        }
    }

    fn refresh_dispatch_ubos<M: GuestMem>(
        &self,
        mem: &mut M,
        dispatch: &mut DispatchDetail,
        overlapping: &FastSet<SnapKey>,
        min_addr: u64,
        max_addr: u64,
    ) {
        let hits = |u: &UboDetail| {
            u.address >= min_addr
                && u.address <= max_addr
                && overlapping.contains(&(u.address, u.size))
        };
        if dispatch.ubos.iter().any(hits) {
            for u in &mut dispatch.ubos {
                if hits(u) {
                    u.snapshot = self.snapshot(mem, u.address, u.size);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "prewalk_tests.rs"]
mod tests;
