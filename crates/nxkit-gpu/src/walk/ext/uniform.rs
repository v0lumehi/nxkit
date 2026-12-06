//! The inline uniform updates and the snapshots of uniform buffers.

use super::*;

impl Walker {
    /// The command writes its bytes into the buffer when the GPU runs it. The walker writes them now and remembers the
    /// range, so that the draws that bind it get the bytes they saw.
    pub(super) fn update_uniform<M: GuestMem>(&mut self, mem: &mut M, x: &Ext) {
        if self.prewalking {
            self.prewalk_updates.push(crate::walk::prewalk::PreUpdate {
                draw_idx: self.out.draws.len(),
                dispatch_idx: self.out.dispatches.len(),
                ext: *x,
            });
            return;
        }
        self.track
            .update(x, self.out.draws.len(), self.out.dispatches.len());
        let mut bytes = std::mem::take(&mut self.update_bytes);
        self.write_update(mem, x, &mut bytes);
        self.update_bytes = bytes;
    }

    /// Inserts `(at, end)` into a sorted, disjoint, coalesced interval list capped at `cap` entries.
    pub(in crate::walk) fn insert_merged(
        ranges: &mut Vec<(u64, u64)>,
        at: u64,
        end: u64,
        cap: usize,
    ) {
        if at >= end {
            return;
        }
        let mut lo = ranges.partition_point(|&(_, e)| e < at);
        let hi = lo + ranges[lo..].partition_point(|&(s, _)| s <= end);
        if lo < hi {
            ranges[lo] = (at.min(ranges[lo].0), end.max(ranges[hi - 1].1));
            if hi > lo + 1 {
                ranges.drain(lo + 1..hi);
            }
        } else {
            if cap > 0 && ranges.len() >= cap {
                ranges.remove(0);
                lo = lo.saturating_sub(1);
            }
            ranges.insert(lo, (at, end));
        }
    }

    /// True if `(addr, addr + size)` overlaps any interval in sorted, disjoint `ranges`.
    pub(in crate::walk) fn ranges_overlap(ranges: &[(u64, u64)], addr: u64, size: u32) -> bool {
        if size == 0 {
            return false;
        }
        let end = addr.saturating_add(u64::from(size));
        let idx = ranges.partition_point(|&(s, _)| s < end);
        idx > 0 && ranges[idx - 1].1 > addr
    }

    /// True if `(addr, addr + size)` overlaps any range in `self.updated`.
    pub(in crate::walk) fn is_updated_range(&self, addr: u64, size: u32) -> bool {
        Self::ranges_overlap(&self.updated, addr, size)
    }

    /// Writes the bytes of an update record through `bytes` and records the range.
    pub(in crate::walk) fn write_update<M: GuestMem>(
        &mut self,
        mem: &mut M,
        x: &Ext,
        bytes: &mut Vec<u8>,
    ) {
        let (buffer, offset, len) = (x.word64(0), x.word64(4), usize::from(x.arg));
        let at = buffer.saturating_add(offset);
        bytes.clear();
        bytes.extend(
            x.words()
                .get(6..)
                .unwrap_or(&[])
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take(len),
        );
        let Ok(host) = self.map.host_address(at, bytes.len() as u64) else {
            return;
        };
        if let Some(log) = &mut self.undo {
            let mut old = vec![0u8; bytes.len()];
            if mem.read(host, &mut old).is_ok() {
                log.push((host, old));
            }
        }
        if mem.write(host, bytes).is_err() {
            return;
        }
        self.updated_epoch = self.updated_epoch.wrapping_add(1);
        let end = at + bytes.len() as u64;
        self.snaps
            .get_mut()
            .retain(|(a, s), _| !(*a < end && at < *a + u64::from(*s)));
        Self::insert_merged(&mut self.updated, at, end, 512);
    }

    /// The uniform buffers of the bank (0 vertex, 1 fragment, 2 compute) that are bound, added to `out`.
    pub(in crate::walk) fn ubos_into<M: GuestMem>(
        &self,
        mem: &M,
        st: &State,
        slot: usize,
        stage: Stage,
        out: &mut Vec<UboDetail>,
    ) {
        let mut m = st.occ.ubo[slot];
        if m == 0 {
            return;
        }
        let no_snaps = !self.prewalking && self.updated.is_empty();
        if no_snaps {
            let prof_on = self.prof.on();
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let (a, s) = st.ubo[slot][i];
                if prof_on {
                    self.prof.count(&self.prof.snaps, 1);
                    self.prof.count(&self.prof.snap_none, 1);
                }
                out.push(UboDetail {
                    stage,
                    slot: i as u32,
                    address: a,
                    size: s,
                    snapshot: None,
                });
            }
            return;
        }
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let (a, s) = st.ubo[slot][i];
            out.push(UboDetail {
                stage,
                slot: i as u32,
                address: a,
                size: s,
                snapshot: self.snapshot(mem, a, s),
            });
        }
    }

    pub(in crate::walk) fn ubos<M: GuestMem>(
        &self,
        mem: &M,
        st: &State,
        slot: usize,
        stage: Stage,
    ) -> Vec<UboDetail> {
        let mut out = Vec::with_capacity(st.occ.ubo[slot].count_ones() as usize);
        self.ubos_into(mem, st, slot, stage, &mut out);
        out
    }

    /// The bytes of a buffer that an update touched, as the guest memory holds them now.
    pub(in crate::walk) fn snapshot<M: GuestMem>(
        &self,
        mem: &M,
        addr: u64,
        size: u32,
    ) -> Option<Arc<[u8]>> {
        let t = self.prof.start();
        let r = self.snapshot_of(mem, addr, size);
        self.prof.lap(&self.prof.snap_ns, t);
        if r.is_some() {
            self.has_snapshots.set(true);
        }
        r
    }

    fn snapshot_of<M: GuestMem>(&self, mem: &M, addr: u64, size: u32) -> Option<Arc<[u8]>> {
        let p = &self.prof;
        p.count(&p.snaps, 1);
        let key = (addr, size);
        if let Some(snapshot) = self.snaps.borrow().get(&key) {
            p.count(&p.snap_hits, 1);
            return snapshot.clone();
        }
        if self.prewalking {
            self.prewalk_ubos.borrow_mut().push(key);
            self.snaps.borrow_mut().insert(key, None);
            if self.is_updated_range(addr, size) {
                self.prewalk_needs_snaps.set(true);
            }
            return None;
        }
        // Only ranges with inline UpdateUniformBuffer commands get snapshotted.
        if !self.is_updated_range(addr, size) {
            // Most bound blocks have no inline updates. Remember that result as well: scanning the update
            // history for every UBO of every draw otherwise dominates the command walker on large frames.
            self.snaps.borrow_mut().insert(key, None);
            p.count(&p.snap_none, 1);
            return None;
        }
        let host = self.map.host_address(addr, u64::from(size)).ok()?;
        let earlier = self.frame_snaps.borrow().get(&key).cloned();
        let snap = match earlier {
            Some(earlier) => {
                // The range was copied before in this frame (another submit). Read the bytes aside: when they are the
                // same, the draws share the buffer and the upload of the frame sees one block.
                let mut tmp = self.snap_tmp.borrow_mut();
                tmp.resize(size as usize, 0);
                mem.read(host, &mut tmp[..]).ok()?;
                if tmp[..] == earlier[..] {
                    p.count(&p.snap_shared, 1);
                    self.snaps.borrow_mut().insert(key, Some(earlier.clone()));
                    return Some(earlier);
                }
                let mut buffer = self.snap_buffer(size);
                Arc::get_mut(&mut buffer)?.copy_from_slice(&tmp);
                buffer
            }
            None => {
                let mut buffer = self.snap_buffer(size);
                mem.read(host, Arc::get_mut(&mut buffer)?).ok()?;
                buffer
            }
        };
        p.count(&p.snap_copied, 1);
        p.count(&p.snap_bytes, u64::from(size));
        self.keep_snap_buffer(&snap);
        self.frame_snaps.borrow_mut().insert(key, snap.clone());
        self.snaps.borrow_mut().insert(key, Some(snap.clone()));
        Some(snap)
    }

    /// A buffer of `size` bytes for a snapshot that nothing else holds. The buffers of snapshots whose frames were
    /// encoded and dropped come back, so a large uniform buffer costs a copy, not a fresh allocation and its page faults.
    /// The pool of a size is a queue in the order of issue. Frames are dropped in that order, so the oldest buffer is
    /// the one that is free first, and one look at the front decides.
    fn snap_buffer(&self, size: u32) -> Arc<[u8]> {
        {
            let mut pool = self.snap_pool.borrow_mut();
            let ring = pool.entry(size).or_default();
            if ring
                .front()
                .is_some_and(|b| Arc::strong_count(b) == 1 && Arc::weak_count(b) == 0)
                && let Some(b) = ring.pop_front()
            {
                return b;
            }
        }
        let p = &self.prof;
        let t = p.start();
        let b: Arc<[u8]> = vec![0u8; size as usize].into();
        p.lap(&p.alloc_snap_ns, t);
        p.count(&p.snap_fresh, 1);
        b
    }

    /// Keeps a reference to a snapshot buffer, so it comes back once the frame that holds it is dropped.
    fn keep_snap_buffer(&self, b: &Arc<[u8]>) {
        const KEEP: usize = 2048;
        let mut pool = self.snap_pool.borrow_mut();
        let ring = pool.entry(b.len() as u32).or_default();
        if ring.len() < KEEP {
            ring.push_back(b.clone());
        }
    }
}
