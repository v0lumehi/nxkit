use std::sync::Arc;
use std::time::Instant;

use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::mem::GuestMem;

use super::{PreOpKey, PreWalked, QueueState, RetiredPrewalk, SnapKey, State, Walker};
use crate::detail::{DispatchDetail, DrawDetail, UboDetail};
use crate::fastmap::FastSet;

impl Walker {
    /// Consumes a matching speculative walk for `(queue, handles)` if all preconditions still hold.
    pub(in crate::walk) fn apply_prewalked<M: GuestMem>(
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
    pub(in crate::walk) fn apply_prewalked_piece<M: GuestMem>(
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
        let matches =
            front.handle == handle && front.start == start && front.stop.as_deref() == stop;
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
        let applied =
            self.apply_prewalked_entry(mem, queue, piece.pw, u32::from(start == [handle]), started);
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
