//! Speculative walking of held submits while another thread waits for the GPU.

use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::mem::GuestMem;
use nxkit_nvn::record::ext::Ext;

use super::{QueueState, SnapKey, State, Walker};
use crate::detail::FrameDetail;
use crate::fastmap::FastMap;

#[path = "prewalk_apply.rs"]
mod apply;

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

/// Split recording piece coordinates `(handle, start_path, optional_stop_path)`.
pub(crate) type PrewalkPiece = (CommandHandle, Vec<u64>, Option<Vec<u64>>);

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
                    w.run(mem, st, h.0, 0);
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
        pieces: &[PrewalkPiece],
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
                                    w.run(mem, st, h.0, 0);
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
}

#[cfg(test)]
#[path = "prewalk_tests.rs"]
mod tests;
