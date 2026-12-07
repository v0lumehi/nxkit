//! `PoolSet`: the current snapshot of the pools and the registration that changes it (copy on write).

use super::*;
pub(super) use crate::fastmap::FastSet;

/// 2 MiB chunk size matching `gmem::HINT_SHIFT` (21) so slab boundaries align to raw-memory hints.
pub(super) const MIN_SLAB: u64 = 1u64 << 21;
/// Extra span allowed beyond a pool's own slab-aligned range when merging straddling slabs.
const MAX_MERGE_EXTRA: u64 = 14u64 << 20;

#[derive(Clone, Copy)]
pub(super) struct SlabCfg {
    pub(super) va_start: u64,
    pub(super) va_end: u64,
    pub(super) size: u64,
}

pub(super) struct State<B: Backing> {
    pub(super) current: Arc<PoolSnapshot<B>>,
    pub(super) generation: u64,
    pub(super) next_id: u64,
    pub(super) vm_splits: FastSet<u64>,
    pub(super) unpromotable: FastSet<u64>,
}

/// The current snapshot and the way to change it.
///
/// `register` and `unregister` run on the game thread. They hold the lock of the set for the whole change (a few
/// microseconds, most of it making the buffer), and `current` takes it only to clone an `Arc`.
pub struct PoolSet<B: Backing = GuestMemory> {
    pub(super) state: Mutex<State<B>>,
    /// `None` in the whole mode: `register` and `unregister` change nothing.
    pub(super) maker: Option<Box<dyn MakeBacking<B>>>,
    pinner: Arc<Pinner>,
    yard: Arc<Yard<B>>,
    /// A guest address `va` is the host address `va - va_base + host_base`.
    pub(super) va_base: u64,
    host_base: u64,
    /// Optional aligned slab backing (e.g. 2 MiB) shared by small pools in the same chunk.
    pub(super) slab: Option<SlabCfg>,
}

pub(super) fn is_slab_buf<B: Backing>(b: &PoolBuffer<B>) -> bool {
    b.mem().is_some()
        && b.va_start().is_multiple_of(MIN_SLAB)
        && b.len() >= MIN_SLAB
        && b.len().is_multiple_of(MIN_SLAB)
}

fn find_covering_slab<B: Backing>(
    old: &[PoolEntry<B>],
    lo: usize,
    hi: usize,
    start: u64,
    end: u64,
) -> Option<Arc<PoolBuffer<B>>> {
    let candidates = [
        lo.checked_sub(1),
        (lo < hi).then_some(lo),
        (hi < old.len()).then_some(hi),
    ];
    for idx in candidates.into_iter().flatten() {
        let b = &old[idx].buf;
        let bstart = b.va_start();
        let blen = b.len();
        if is_slab_buf(b) && bstart <= start && bstart.saturating_add(blen) >= end {
            return Some(Arc::clone(b));
        }
    }
    None
}

fn expand_step<B: Backing>(
    old: &[PoolEntry<B>],
    lo: usize,
    hi: usize,
    u_start: u64,
    u_end: u64,
) -> (u64, u64) {
    let mut next_lo = u_start;
    let mut next_hi = u_end;
    let scan_lo = old.partition_point(|e| e.end <= u_start);
    let scan_hi = old.partition_point(|e| e.start < u_end);
    let mut absorb = |e: &PoolEntry<B>| {
        let bstart = e.buf.va_start();
        let bend = bstart.saturating_add(e.buf.len());
        if bstart < next_hi && bend > next_lo {
            next_lo = next_lo.min(bstart);
            next_hi = next_hi.max(bend);
        }
    };
    for (idx, e) in old.iter().enumerate().take(scan_hi).skip(scan_lo) {
        if !(lo..hi).contains(&idx) {
            absorb(e);
        }
    }
    let mut prev = scan_lo;
    while prev > 0 {
        prev -= 1;
        if !(lo..hi).contains(&prev) {
            absorb(&old[prev]);
            break;
        }
    }
    let mut next = scan_hi;
    while next < old.len() {
        if !(lo..hi).contains(&next) {
            absorb(&old[next]);
            break;
        }
        next += 1;
    }
    (next_lo, next_hi)
}

fn expand_overlapping_union<B: Backing>(
    old: &[PoolEntry<B>],
    lo: usize,
    hi: usize,
    init: (u64, u64),
    bounds: (u64, u64),
    max_span: u64,
) -> Option<(u64, u64)> {
    let (mut u_start, mut u_end) = init;
    let (va_base, va_end) = bounds;
    loop {
        let (raw_lo, raw_hi) = expand_step(old, lo, hi, u_start, u_end);
        let aligned_lo = raw_lo & !(MIN_SLAB - 1);
        let aligned_hi = raw_hi.checked_add(MIN_SLAB - 1)? & !(MIN_SLAB - 1);
        if aligned_lo < va_base
            || aligned_hi > va_end
            || aligned_hi.saturating_sub(aligned_lo) > max_span
        {
            return None;
        }
        if aligned_lo == u_start && aligned_hi == u_end {
            return Some((u_start, u_end));
        }
        u_start = aligned_lo;
        u_end = aligned_hi;
    }
}

fn round_down(v: u64) -> u64 {
    v & !(PAGE - 1)
}

impl<B: Backing> PoolSet<B> {
    /// A set that makes one backing per pool with `maker`. A guest address `va` is the host address
    /// `va - va_base + host_base`. Both bases must be multiples of [`PAGE`].
    pub fn new(
        va_base: u64,
        host_base: u64,
        maker: impl MakeBacking<B> + 'static,
        pins: Arc<dyn PagePins>,
    ) -> Self {
        debug_assert!(va_base.is_multiple_of(PAGE) && host_base.is_multiple_of(PAGE));
        let mut set = Self::with_snapshot(PoolSnapshot::empty(), pins, va_base, host_base);
        set.maker = Some(Box::new(maker));
        set
    }

    /// The whole mode: one entry over `[base, base + len)` and the given backing. There are no pins and no makes.
    /// `register` makes no backing and no pin and changes nothing: it returns the id of the single entry (0), because
    /// every address of the range resolves there already. `unregister` returns false. The generation stays 0.
    pub fn whole(base: u64, len: u64, mem: B, pins: Arc<dyn PagePins>) -> Self {
        let snap = PoolSnapshot::whole(base, len, mem);
        Self::with_snapshot(snap, pins, base, base)
    }

    /// Enables aligned slab backing (e.g. 2 MiB) so pools inside `[va_base, va_base + guest_len)` share whole-slab
    /// buffers, giving contiguous `delta` mappings and full 2 MiB `gmem_map` hint coverage.
    #[must_use]
    pub fn with_slabs(self, guest_len: u64, slab_size: u64) -> Self {
        let va_base = self.va_base;
        let va_end = va_base.saturating_add(guest_len);
        self.with_slabs_range(va_base, va_end, slab_size)
    }

    /// Enables aligned slab backing only inside `[va_start, va_end)`. Pools outside that range fall back to
    /// page-rounded buffers so 2 MiB slabs never span across protected boundaries such as module segments.
    #[must_use]
    pub fn with_slabs_range(mut self, va_start: u64, va_end: u64, slab_size: u64) -> Self {
        let va_start = va_start.max(self.va_base);
        if slab_size >= PAGE
            && slab_size.is_power_of_two()
            && slab_size.is_multiple_of(PAGE)
            && va_end >= va_start.saturating_add(slab_size)
        {
            self.slab = Some(SlabCfg {
                va_start,
                va_end,
                size: slab_size,
            });
        }
        self
    }

    fn with_snapshot(
        snap: PoolSnapshot<B>,
        pins: Arc<dyn PagePins>,
        va_base: u64,
        host_base: u64,
    ) -> Self {
        let pinner = Arc::new(Pinner {
            pins,
            count: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            alive: AtomicU64::new(0),
            alive_bytes: AtomicU64::new(0),
        });
        let yard = Arc::new(Yard {
            items: Mutex::new(Vec::new()),
            pinner: Arc::clone(&pinner),
        });
        Self {
            state: Mutex::new(State {
                current: Arc::new(snap),
                generation: 0,
                next_id: 1,
                vm_splits: FastSet::default(),
                unpromotable: FastSet::default(),
            }),
            maker: None,
            pinner,
            yard,
            va_base,
            host_base,
            slab: None,
        }
    }

    pub(super) fn try_make_backing(
        &self,
        va_start: u64,
        len: u64,
        flags: u32,
        log_error: bool,
    ) -> Result<Arc<PoolBuffer<B>>, BadRange> {
        let end = va_start
            .checked_add(len)
            .filter(|_| len > 0)
            .ok_or(BadRange {
                start: va_start,
                len,
            })?;
        let host_start = va_start
            .checked_sub(self.va_base)
            .and_then(|o| o.checked_add(self.host_base))
            .ok_or(BadRange {
                start: va_start,
                len,
            })?;
        self.pinner.pin(host_start, len);
        let mem = match self
            .maker
            .as_ref()
            .map_or(Err("no maker".to_string()), |m| m.make(host_start, len))
        {
            Ok(mem) => Some(mem),
            Err(why) => {
                self.pinner.unpin(host_start, len);
                if log_error {
                    eprintln!(
                        "nxkit-gpu pools: no buffer for the pool (rounded {va_start:#x}..{end:#x}): {why}"
                    );
                }
                None
            }
        };
        let life = mem.is_some().then(|| {
            self.pinner.alive.fetch_add(1, Ordering::Relaxed);
            self.pinner.alive_bytes.fetch_add(len, Ordering::Relaxed);
            Life {
                yard: Arc::downgrade(&self.yard),
                pinner: Arc::clone(&self.pinner),
            }
        });
        Ok(Arc::new(PoolBuffer {
            mem,
            va_start,
            len,
            host_start,
            flags,
            life,
        }))
    }

    pub(super) fn lock(&self) -> MutexGuard<'_, State<B>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The snapshot now. It is cheap to clone. Hold it for as long as a frame needs it.
    pub fn current(&self) -> Arc<PoolSnapshot<B>> {
        Arc::clone(&self.lock().current)
    }

    /// Registers the pool `[start, start + len)` (guest addresses) and returns its id. The pools it overlaps leave the
    /// snapshot: the game finalized them, or it reuses the address. The buffer covers the range rounded out to
    /// [`PAGE`] (or a shared aligned slab when [`PoolSet::with_slabs`] is set). If the buffer cannot be made, the pool
    /// is registered without one, a line says why and `resolve` gives [`Miss::NoBuffer`]. In the whole mode nothing
    /// changes (see [`PoolSet::whole`]).
    pub fn register(&self, start: u64, len: u64, flags: u32) -> Result<u64, BadRange> {
        let bad = BadRange { start, len };
        let end = start.checked_add(len).filter(|_| len > 0).ok_or(bad)?;
        let mut st = self.lock();
        if self.maker.is_none() {
            return Ok(st.current.entries.first().map_or(0, |e| e.id));
        }
        let (lo, hi) = {
            let old = &st.current.entries;
            let lo = old.partition_point(|e| e.end <= start);
            let hi = old.partition_point(|e| e.start < end).max(lo);
            (lo, hi)
        };
        let mut buf: Option<Arc<PoolBuffer<B>>> = None;
        let mut rebind: Option<(u64, u64)> = None;
        if let Some(cfg) = self.slab {
            if let Some(existing) = find_covering_slab(&st.current.entries, lo, hi, start, end) {
                buf = Some(existing);
            } else {
                let grans = if cfg.size > MIN_SLAB {
                    [Some(cfg.size), Some(MIN_SLAB)]
                } else {
                    [Some(cfg.size), None]
                };
                for gran in grans.into_iter().flatten() {
                    let mask = gran - 1;
                    let c_start = start & !mask;
                    let Some(c_end) = end.checked_add(mask).map(|v| v & !mask) else {
                        continue;
                    };
                    if c_start < cfg.va_start || c_end > cfg.va_end {
                        continue;
                    }
                    let max_span = c_end
                        .saturating_sub(c_start)
                        .saturating_add(MAX_MERGE_EXTRA);
                    let Some((u_start, u_end)) = expand_overlapping_union(
                        &st.current.entries,
                        lo,
                        hi,
                        (c_start, c_end),
                        (cfg.va_start, cfg.va_end),
                        max_span,
                    ) else {
                        continue;
                    };
                    if let Ok(made) = self.try_make_backing(u_start, u_end - u_start, flags, false)
                        && made.mem().is_some()
                    {
                        buf = Some(made);
                        rebind = Some((u_start, u_end));
                        break;
                    }
                }
            }
        }
        let buf = match buf {
            Some(b) => b,
            None => {
                let r_start = round_down(start);
                let r_end = end.checked_add(PAGE - 1).ok_or(bad)? & !(PAGE - 1);
                self.try_make_backing(r_start, r_end - r_start, flags, true)?
            }
        };
        let entry_buf = Arc::clone(&buf);
        let id = st.next_id;
        st.next_id += 1;
        let entry = PoolEntry {
            start,
            end,
            id,
            flags,
            buf,
        };
        let mut entries = {
            let old = &st.current.entries;
            let mut entries = Vec::with_capacity(old.len() - (hi - lo) + 1);
            entries.extend_from_slice(&old[..lo]);
            entries.push(entry);
            entries.extend_from_slice(&old[hi..]);
            entries
        };
        if let Some((u_start, u_end)) = rebind {
            for e in &mut entries {
                if e.start >= u_start && e.end <= u_end && !Arc::ptr_eq(&e.buf, &entry_buf) {
                    e.buf = Arc::clone(&entry_buf);
                    e.id = st.next_id;
                    st.next_id += 1;
                }
            }
        }
        self.publish(&mut st, entries);
        Ok(id)
    }

    /// The pool that starts at `start` is gone. Returns false when no pool starts there.
    pub fn unregister(&self, start: u64) -> bool {
        self.remove(|e| e.start == start)
    }

    /// The pool with this id is gone. Returns false when it is not in the current snapshot.
    pub fn unregister_id(&self, id: u64) -> bool {
        self.remove(|e| e.id == id)
    }

    fn remove(&self, hit: impl Fn(&PoolEntry<B>) -> bool) -> bool {
        let mut st = self.lock();
        if self.maker.is_none() {
            return false;
        }
        let Some(i) = st.current.entries.iter().position(hit) else {
            return false;
        };
        let mut entries = st.current.entries.clone();
        entries.remove(i);
        self.publish(&mut st, entries);
        true
    }

    /// Replaces the snapshot. The old one may drop here, under the lock of the state. That is safe: its backings can
    /// only reach the graveyard, whose lock is a leaf, or (if the graveyard is gone) drop and unpin in place.
    pub(super) fn publish(&self, st: &mut State<B>, entries: Vec<PoolEntry<B>>) {
        st.generation += 1;
        st.current = Arc::new(PoolSnapshot {
            generation: st.generation,
            entries,
            chunk_index: OnceLock::new(),
            vpools: None,
        });
    }

    /// Drops the backings in the graveyard and unpins their ranges. The encoder calls it at the start of a frame.
    pub fn drain_graveyard(&self) -> Drained {
        self.yard.drain()
    }

    /// The counters for the memory report.
    pub fn stats(&self) -> PoolStats {
        let snap = self.current();
        let (mut live, mut live_bytes, mut owned, mut owned_bytes) = (0, 0, 0, 0);
        let mut seen = FastSet::default();
        for e in snap.entries.iter().filter(|e| e.buf.mem.is_some()) {
            let ptr = Arc::as_ptr(&e.buf) as usize;
            if !seen.insert(ptr) {
                continue;
            }
            live += 1;
            live_bytes += e.buf.len;
            if e.buf.life.is_some() {
                owned += 1;
                owned_bytes += e.buf.len;
            }
        }
        let alive = self.pinner.alive.load(Ordering::Relaxed);
        let alive_bytes = self.pinner.alive_bytes.load(Ordering::Relaxed);
        let (graveyard, graveyard_bytes) = {
            let items = self.yard.lock();
            (items.len() as u64, items.iter().map(|d| d.len).sum())
        };
        PoolStats {
            live,
            live_bytes,
            retired: alive.saturating_sub(owned),
            retired_bytes: alive_bytes.saturating_sub(owned_bytes),
            graveyard,
            graveyard_bytes,
            pins: self.pinner.count.load(Ordering::Relaxed),
            pin_bytes: self.pinner.bytes.load(Ordering::Relaxed),
        }
    }
}

/// The set with Metal buffers.
pub type MetalPoolSet = PoolSet<GuestMemory>;
