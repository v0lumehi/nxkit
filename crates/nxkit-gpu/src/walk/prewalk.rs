//! Speculative walking of held submits while another thread waits for the GPU.

use std::sync::Arc;
use std::time::Instant;

use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::mem::GuestMem;
use nxkit_nvn::record::ext::Ext;

use super::{SnapKey, State, Walker};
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

/// Result of a speculative [`Walker::prewalk`] for one held queue.
pub(super) struct PreWalked {
    handles: Vec<CommandHandle>,
    origin_lower_left: bool,
    in_state: State,
    out_state: State,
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
    fn finish_prewalk(
        &mut self,
        handles: Vec<CommandHandle>,
        origin_lower_left: bool,
        in_state: State,
        out_state: State,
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
        PreWalked {
            handles,
            origin_lower_left,
            in_state,
            out_state,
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

    /// Speculatively walks `handles` for a held submit on `queue` without mutating guest memory or queue state.
    /// Aborts immediately if a recording mutates memory (`UpdateUniform`) or uses transform feedback.
    pub(crate) fn prewalk<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        handles: &[CommandHandle],
        origin_lower_left: bool,
    ) {
        self.drain_invalidations();
        self.prewalked.remove(&queue);
        if self.feedback.active() {
            return;
        }
        self.snaps.get_mut().clear();
        let in_state = self.queues.get(&queue).cloned().unwrap_or_default();
        let mut st = in_state.clone();
        st.origins[0] = origin_lower_left;
        let saved_out = std::mem::take(&mut self.out);
        let saved_origin = std::mem::replace(&mut self.origin_lower_left, origin_lower_left);
        let records_before = self.counters.records;
        let saved_bypass = std::mem::replace(&mut self.bypass, true);
        self.prewalking = true;
        self.prewalk_aborted = false;
        self.prewalk_needs_snaps.set(false);
        self.prewalk_spans.clear();
        self.prewalk_updates.clear();
        self.prewalk_ubos.borrow_mut().clear();
        for h in handles {
            st.copy_strides = [0; 2];
            self.walk_top(mem, &mut st, h.0);
            if self.prewalk_aborted {
                break;
            }
        }
        let aborted = self.prewalk_aborted;
        self.prewalking = false;
        self.prewalk_aborted = false;
        self.bypass = saved_bypass;
        self.origin_lower_left = saved_origin;
        self.snaps.get_mut().clear();
        let pw = self.finish_prewalk(
            handles.to_vec(),
            origin_lower_left,
            in_state,
            st,
            saved_out,
            records_before,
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
        self.drain_invalidations();
        self.prewalked_pieces.remove(&queue);
        if self.feedback.active() || pieces.is_empty() {
            return;
        }
        let mut st = self.queues.get(&queue).cloned().unwrap_or_default();
        let mut out_pieces = std::collections::VecDeque::with_capacity(pieces.len());
        for (handle, start, stop) in pieces {
            self.snaps.get_mut().clear();
            let in_state = st.clone();
            st.origins[0] = origin_lower_left;
            if *start == [handle.0] {
                st.copy_strides = [0; 2];
            }
            let saved_out = std::mem::take(&mut self.out);
            let saved_origin = std::mem::replace(&mut self.origin_lower_left, origin_lower_left);
            let records_before = self.counters.records;
            let saved_bypass = std::mem::replace(&mut self.bypass, true);
            self.stop = stop.clone();
            self.at.clear();
            self.stopped = false;
            self.prewalking = true;
            self.prewalk_aborted = false;
            self.prewalk_needs_snaps.set(false);
            self.prewalk_spans.clear();
            self.prewalk_updates.clear();
            self.prewalk_ubos.borrow_mut().clear();
            self.resume(mem, &mut st, start, 0);
            let aborted = self.prewalk_aborted;
            self.stop = None;
            self.stopped = false;
            self.prewalking = false;
            self.prewalk_aborted = false;
            self.bypass = saved_bypass;
            self.origin_lower_left = saved_origin;
            self.snaps.get_mut().clear();
            let pw = self.finish_prewalk(
                vec![*handle],
                origin_lower_left,
                in_state,
                st.clone(),
                saved_out,
                records_before,
            );
            if aborted {
                break;
            }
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
        let Some(pw) = self.prewalked.remove(&queue) else {
            return false;
        };
        if pw.handles != handles {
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
        let matches = self
            .prewalked_pieces
            .get(&queue)
            .and_then(|q| q.front())
            .is_some_and(|p| p.handle == handle && p.start == start && p.stop.as_deref() == stop);
        if !matches {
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
        let state_matches = self.queues.get(&queue).map_or_else(
            || pw.in_state == State::default(),
            |cur| *cur == pw.in_state,
        );
        if pw.origin_lower_left != self.origin_lower_left
            || pw.prog_epoch != self.prog_epoch
            || self.feedback.active()
            || !state_matches
        {
            return false;
        }
        let mut overlapping = FastSet::default();
        let (mut min_addr, mut max_addr) = (u64::MAX, 0u64);
        if !self.copy_all {
            let mut update_ranges = std::mem::take(&mut self.scratch_ranges);
            update_ranges.clear();
            for upd in &pw.updates {
                let at = upd.ext.word64(0).saturating_add(upd.ext.word64(4));
                let len = usize::from(upd.ext.arg)
                    .min(upd.ext.words().get(6..).map_or(0, |w| w.len() * 4));
                Self::insert_merged(&mut update_ranges, at, at.saturating_add(len as u64), 0);
            }
            let check_existing = pw.needs_snaps || pw.updated_epoch != self.updated_epoch;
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
        }
        self.snaps.get_mut().clear();
        if !self.copy_all && !self.snap_sbufs {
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
        } else {
            let mut d_idx = 0usize;
            let mut disp_idx = 0usize;
            let mut bytes = std::mem::take(&mut self.update_bytes);
            for upd in &pw.updates {
                while d_idx < upd.draw_idx {
                    self.refresh_draw_ubos(
                        mem,
                        &mut pw.detail.draws[d_idx],
                        &overlapping,
                        min_addr,
                        max_addr,
                    );
                    d_idx += 1;
                }
                while disp_idx < upd.dispatch_idx {
                    self.refresh_dispatch_ubos(
                        mem,
                        &mut pw.detail.dispatches[disp_idx],
                        &overlapping,
                        min_addr,
                        max_addr,
                    );
                    disp_idx += 1;
                }
                self.write_update(mem, &upd.ext, &mut bytes);
            }
            self.update_bytes = bytes;
            while d_idx < pw.detail.draws.len() {
                self.refresh_draw_ubos(
                    mem,
                    &mut pw.detail.draws[d_idx],
                    &overlapping,
                    min_addr,
                    max_addr,
                );
                d_idx += 1;
            }
            while disp_idx < pw.detail.dispatches.len() {
                self.refresh_dispatch_ubos(
                    mem,
                    &mut pw.detail.dispatches[disp_idx],
                    &overlapping,
                    min_addr,
                    max_addr,
                );
                disp_idx += 1;
            }
        }
        let draws_added = pw.detail.draws.len() as u32;
        let dispatches_added = pw.detail.dispatches.len() as u32;
        self.out.append(pw.detail);
        self.queues.insert(queue, pw.out_state);
        let c = &mut self.counters;
        c.submits += 1;
        c.recordings += recordings;
        c.records += u64::from(pw.records);
        c.draws += draws_added;
        c.dispatches += dispatches_added;
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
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
            self.copy_all
                || (u.address >= min_addr
                    && u.address <= max_addr
                    && overlapping.contains(&(u.address, u.size)))
        };
        let need_u = slot.ubos.iter().any(hit_ubo);
        let need_s = self.snap_sbufs && !slot.sbufs.is_empty();
        if need_u || need_s {
            let draw = Arc::make_mut(slot);
            for u in draw.ubos.iter_mut().filter(|u| need_u && hit_ubo(u)) {
                u.snapshot = self.snapshot(mem, u.address, u.size);
            }
            for b in draw
                .sbufs
                .iter_mut()
                .filter(|b| need_s && b.size <= crate::rename::SNAPSHOT_MAX_BYTES)
            {
                b.snapshot = self.snapshot(mem, b.address, b.size);
            }
            draw.has_snapshot = draw
                .ubos
                .iter()
                .chain(&draw.sbufs)
                .any(|u| u.snapshot.is_some());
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
            self.copy_all
                || (u.address >= min_addr
                    && u.address <= max_addr
                    && overlapping.contains(&(u.address, u.size)))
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
