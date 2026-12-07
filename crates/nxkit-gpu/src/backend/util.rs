//! Free helpers of the backend: the fence-ordered take, the frame check, the drop thread and the diagnostic switches.

use super::*;
use crate::fastmap::FastMap;

/// Epoch tracking for speculative prewalks: per-queue submit counters paired with a global flush counter so a
/// submit on queue B does not cancel a queued prewalk on queue A, while any flush invalidates all queues.
#[derive(Default)]
pub(super) struct PrewalkEpoch {
    flush: AtomicU64,
    queues: Mutex<FastMap<u64, u64>>,
}

impl PrewalkEpoch {
    /// Increments the global flush counter, invalidating every queued prewalk on every queue.
    pub(super) fn bump_flush(&self) {
        self.flush.fetch_add(1, Ordering::Release);
    }

    /// Increments the epoch of `queue`, invalidating stale queued prewalks only on `queue`.
    pub(super) fn bump_queue(&self, queue: u64) {
        let mut q = locked(&self.queues);
        let slot = q.entry(queue).or_insert(0);
        *slot = slot.wrapping_add(1);
    }

    /// Captures `(flush, queue_epoch)` when enqueueing a prewalk for `queue`.
    pub(super) fn snapshot(&self, queue: u64) -> (u64, u64) {
        let f = self.flush.load(Ordering::Acquire);
        let qe = locked(&self.queues).get(&queue).copied().unwrap_or(0);
        (f, qe)
    }

    /// True if neither `flush` nor `queue`'s submit epoch has changed since `snap`.
    pub(super) fn matches(&self, queue: u64, snap: (u64, u64)) -> bool {
        self.flush.load(Ordering::Acquire) == snap.0
            && locked(&self.queues).get(&queue).copied().unwrap_or(0) == snap.1
    }
}

/// Lock-free readiness flags indicating which NVN queues currently hold buffered speculative prewalks.
#[derive(Default)]
pub(super) struct PrewalkReady {
    slots: [AtomicU64; 4],
}

impl PrewalkReady {
    /// Marks `queue` as having ready prewalk state, ignoring `0` or overflow beyond 4 active queues.
    pub(super) fn mark(&self, queue: u64) {
        if queue == 0 {
            return;
        }
        for slot in &self.slots {
            if slot.load(Ordering::Acquire) == queue {
                return;
            }
        }
        for slot in &self.slots {
            if slot.load(Ordering::Relaxed) == 0
                && slot
                    .compare_exchange(0, queue, Ordering::Release, Ordering::Relaxed)
                    .is_ok()
            {
                return;
            }
        }
    }

    /// Clears readiness for `queue`.
    pub(super) fn clear(&self, queue: u64) {
        if queue == 0 {
            return;
        }
        for slot in &self.slots {
            if slot.load(Ordering::Acquire) == queue {
                let _ = slot.compare_exchange(queue, 0, Ordering::Release, Ordering::Relaxed);
            }
        }
    }

    /// Clears readiness for all queues (e.g. on flush or program table invalidation).
    pub(super) fn clear_all(&self) {
        for slot in &self.slots {
            slot.store(0, Ordering::Release);
        }
    }

    /// True if `queue` currently holds speculative prewalk results ready for inline application.
    pub(super) fn contains(&self, queue: u64) -> bool {
        queue != 0
            && self
                .slots
                .iter()
                .any(|slot| slot.load(Ordering::Acquire) == queue)
    }
}

/// Takes the entries of the frames up to fence `upto` out of `held`.
pub(super) fn take_due<T>(held: &Mutex<Vec<(u64, T)>>, upto: u64) -> Vec<(u64, T)> {
    let mut c = locked(held);
    let (due, keep): (Vec<_>, Vec<_>) = c.drain(..).partition(|(f, _)| *f <= upto);
    *c = keep;
    due
}

/// A report whose 16 bytes are not in guest memory is not written. Said once.
pub(super) fn report_refused(addr: u64) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "nxkit-gpu: a counter report at {addr:#x} is not in guest memory, it is not written"
        );
    });
}

type Sender = std::sync::mpsc::Sender<Box<dyn Send>>;

/// Drops values on a thread of its own, which starts with the first value. The detail of a frame holds thousands of
/// draws. Freeing them took about a millisecond of the game's render thread at the end of every frame.
#[derive(Default)]
pub(super) struct Dropper {
    tx: OnceLock<Option<Mutex<Sender>>>,
}

impl Dropper {
    /// Drops `v` on the thread, or here when the thread cannot start.
    pub(super) fn drop_later<T: Send + 'static>(&self, v: T) {
        let tx = self.tx.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<Box<dyn Send>>();
            let spawned = std::thread::Builder::new()
                .name("nxkit-drop".into())
                .spawn(move || rx.into_iter().for_each(drop));
            spawned.ok().map(|_| Mutex::new(tx))
        });
        let v: Box<dyn Send> = Box::new(v);
        match tx {
            Some(tx) => {
                if let Err(e) = locked(tx).send(v) {
                    drop(e.0);
                }
            }
            None => drop(v),
        }
    }
}

/// True when the detail has one entry for each command that needs one.
pub(super) fn matches(frame: &Frame, d: &FrameDetail) -> bool {
    let (mut draws, mut clears, mut dispatches) = (0, 0, 0);
    for c in &frame.cmds {
        match c {
            Cmd::Draw { .. } => draws += 1,
            Cmd::ClearColor { .. } | Cmd::ClearDepthStencil { .. } => clears += 1,
            Cmd::Dispatch { .. } => dispatches += 1,
            _ => {}
        }
    }
    d.draws.len() == draws && d.clears.len() == clears && d.dispatches.len() == dispatches
}

pub(super) fn fail(e: impl std::fmt::Display) -> BackendError {
    BackendError(e.to_string())
}

impl GpuBackend {
    /// The walk of a submit, for the caller to run (`Backend::submit`). The walk may run later (the helper thread, or a
    /// held submit from the gate pump): the draws take the device origin of the moment the game submitted, not that of
    /// a later `device_modes`.
    pub(super) fn walk_later<'a>(
        &'a self,
        queue: u64,
        origin_lower_left: bool,
        walk: impl FnOnce(&mut Walker, &mut GuestView) + Send + 'a,
    ) -> Option<Deferred<'a>> {
        let device = self.device_lower_left.load(Ordering::Acquire);
        Some(Box::new(move || {
            let mut walker = locked(&*self.walker);
            walker.device_origin(device);
            walker.queue_origin(queue, origin_lower_left);
            walk(&mut walker, &mut GuestView(self.guest.clone()));
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prewalk_ready_tracks_marks_clears_and_overflow_safely() {
        let ready = PrewalkReady::default();
        assert!(!ready.contains(0));
        assert!(!ready.contains(0x10));

        ready.mark(0);
        assert!(!ready.contains(0));

        for q in [0x10, 0x20, 0x30, 0x40] {
            ready.mark(q);
            assert!(ready.contains(q));
        }
        // Idempotent repeat mark keeps all 4 slots intact.
        ready.mark(0x20);
        assert!(ready.contains(0x20));

        // 5th distinct queue overflows cleanly into false (safe fallback to worker).
        ready.mark(0x50);
        assert!(!ready.contains(0x50));

        ready.clear(0x20);
        assert!(!ready.contains(0x20));
        assert!(ready.contains(0x10));

        // Freed slot can now hold 0x50.
        ready.mark(0x50);
        assert!(ready.contains(0x50));

        ready.clear_all();
        for q in [0x10, 0x20, 0x30, 0x40, 0x50] {
            assert!(!ready.contains(q));
        }
    }
}
