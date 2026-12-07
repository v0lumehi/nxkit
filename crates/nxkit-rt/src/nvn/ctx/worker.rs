//! Persistent worker threads owned by the NVN context for running background prewalk and submit walks.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

/// Applies `qos` to the current thread only when it differs from the last QoS applied on this worker thread.
pub(super) fn apply_qos(qos: Option<nxkit_hos::Qos>) {
    let Some(q) = qos else {
        return;
    };
    thread_local! {
        // W26: per-thread QoS cache avoids redundant Darwin pthread QoS syscalls on repeated calls.
        static LAST_QOS: Cell<Option<nxkit_hos::Qos>> = const { Cell::new(None) };
    }
    LAST_QOS.with(|cell| {
        if cell.get() != Some(q) && nxkit_hos::sys::set_current_qos(q) {
            cell.set(Some(q));
        }
    });
}

type Job = Box<dyn FnOnce() + Send + 'static>;
type PanicPayload = Box<dyn Any + Send + 'static>;

struct Shared {
    jobs: VecDeque<(u64, Job)>,
    closed: bool,
}

struct Inner {
    state: Mutex<Shared>,
    work: Condvar,
}

/// Runs held submits' speculative work asynchronously on one persistent thread owned by `Gpu`, preserving per-queue FIFO.
pub(super) struct PrewalkWorker {
    name: &'static str,
    inner: Arc<Inner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl PrewalkWorker {
    /// Creates an idle worker whose OS thread spawns lazily on the first held submit.
    pub(super) fn new(name: &'static str) -> Self {
        Self {
            name,
            inner: Arc::new(Inner {
                state: Mutex::new(Shared {
                    jobs: VecDeque::new(),
                    closed: false,
                }),
                work: Condvar::new(),
            }),
            thread: Mutex::new(None),
        }
    }

    fn ensure_started(&self) -> bool {
        let mut handle = self.thread.lock().unwrap_or_else(PoisonError::into_inner);
        if handle.is_some() {
            return true;
        }
        let inner = Arc::clone(&self.inner);
        let Ok(h) = std::thread::Builder::new()
            .name(self.name.into())
            .spawn(move || loop_fn(&inner))
        else {
            return false;
        };
        *handle = Some(h);
        true
    }

    /// Queues `job` for asynchronous background execution on queue 0.
    #[cfg(test)]
    pub(super) fn spawn_bg(&self, job: Job) {
        self.spawn_bg_for(0, job);
    }

    /// Queues `job` for `queue`, replacing any unstarted stale job queued for that same queue without dropping
    /// pending jobs of other queues.
    pub(super) fn spawn_bg_for(&self, queue: u64, job: Job) {
        if !self.ensure_started() {
            job();
            return;
        }
        let mut g = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((_, slot)) = g.jobs.iter_mut().find(|(q, _)| *q == queue) {
            *slot = job;
        } else {
            g.jobs.push_back((queue, job));
        }
        self.inner.work.notify_one();
    }
}

impl Drop for PrewalkWorker {
    fn drop(&mut self) {
        let mut g = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.closed = true;
        self.inner.work.notify_all();
        drop(g);
        if let Some(h) = self
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = h.join();
        }
    }
}

fn loop_fn(inner: &Inner) {
    let mut g = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        while g.jobs.is_empty() && !g.closed {
            g = inner.work.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        if g.closed && g.jobs.is_empty() {
            return;
        }
        let Some((_, job)) = g.jobs.pop_front() else {
            continue;
        };
        drop(g);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        g = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
    }
}

struct SubmitShared {
    job: Option<Job>,
    result: Option<Result<(), PanicPayload>>,
    busy: bool,
    closed: bool,
}

struct SubmitInner {
    state: Mutex<SubmitShared>,
    work: Condvar,
    done: Condvar,
}

/// Persistent worker thread running `Backend::submit_owned` in parallel with front-end decode.
pub(super) struct SubmitWorker {
    inner: Arc<SubmitInner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// In-flight job on [`SubmitWorker`]; joining waits until the job completes and propagates any panic.
pub(super) struct PendingSubmit {
    inner: Arc<SubmitInner>,
}

impl PendingSubmit {
    pub(super) fn join(self) -> Result<(), PanicPayload> {
        let mut g = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while g.result.is_none() {
            g = self
                .inner
                .done
                .wait(g)
                .unwrap_or_else(PoisonError::into_inner);
        }
        g.result.take().unwrap_or(Ok(()))
    }
}

impl SubmitWorker {
    /// Creates an idle worker whose OS thread spawns lazily on the first submit.
    pub(super) fn new() -> Self {
        Self {
            inner: Arc::new(SubmitInner {
                state: Mutex::new(SubmitShared {
                    job: None,
                    result: None,
                    busy: false,
                    closed: false,
                }),
                work: Condvar::new(),
                done: Condvar::new(),
            }),
            thread: Mutex::new(None),
        }
    }

    fn ensure_started(&self) -> bool {
        let mut handle = self.thread.lock().unwrap_or_else(PoisonError::into_inner);
        if handle.is_some() {
            return true;
        }
        let inner = Arc::clone(&self.inner);
        let Ok(h) = std::thread::Builder::new()
            .name("nxkit-submit".into())
            .spawn(move || submit_loop(&inner))
        else {
            return false;
        };
        *handle = Some(h);
        true
    }

    /// Dispatches `job` to the persistent thread if available; returns `Err(job)` to fall back inline/scoped if spawn fails.
    pub(super) fn start(&self, job: Job) -> Result<PendingSubmit, Job> {
        if !self.ensure_started() {
            return Err(job);
        }
        let mut g = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while g.busy {
            g = self
                .inner
                .done
                .wait(g)
                .unwrap_or_else(PoisonError::into_inner);
        }
        g.busy = true;
        g.result = None;
        g.job = Some(job);
        self.inner.work.notify_one();
        Ok(PendingSubmit {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Runs `owned()` on the persistent worker thread (or `scoped()` via a scoped thread) alongside `decode()`.
    pub(super) fn run<'a, E>(
        &self,
        owned: impl FnOnce() -> Option<Job>,
        scoped: impl FnOnce() -> Option<Box<dyn FnOnce() + Send + 'a>>,
        walk_ns: Option<&std::sync::atomic::AtomicU64>,
        decode: impl FnOnce() -> Option<E>,
    ) -> Option<E> {
        let qos = nxkit_hos::sys::current_qos();
        let t_walk = walk_ns.map(|_| std::time::Instant::now());
        if let Some(run) = owned()
            && let Ok(pending) = self.start(Box::new(move || {
                apply_qos(qos);
                run();
            }))
        {
            let failed = decode();
            if let Err(p) = crate::nvn::frametime::sub(3, || pending.join()) {
                std::panic::resume_unwind(p);
            }
            if let (Some(slot), Some(t)) = (walk_ns, t_walk) {
                slot.fetch_add(
                    t.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            return failed;
        }
        let deferred = scoped();
        let out = std::thread::scope(|s| {
            let walk = deferred.map(|run| {
                s.spawn(move || {
                    apply_qos(qos);
                    run();
                })
            });
            let failed = decode();
            if let Some(w) = walk
                && let Err(p) = crate::nvn::frametime::sub(3, || w.join())
            {
                std::panic::resume_unwind(p);
            }
            failed
        });
        if let (Some(slot), Some(t)) = (walk_ns, t_walk) {
            slot.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        out
    }
}

impl Drop for SubmitWorker {
    fn drop(&mut self) {
        let mut g = self
            .inner
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.closed = true;
        self.inner.work.notify_all();
        drop(g);
        if let Some(h) = self
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = h.join();
        }
    }
}

fn submit_loop(inner: &SubmitInner) {
    let mut g = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        while g.job.is_none() && !g.closed {
            g = inner.work.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        if g.closed && g.job.is_none() {
            return;
        }
        let Some(job) = g.job.take() else {
            continue;
        };
        drop(g);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        g = inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        g.result = Some(r);
        g.busy = false;
        inner.done.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn spawn_bg_runs_without_blocking_and_joins_on_drop() {
        let ran = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        {
            let w = PrewalkWorker::new("nxkit-prewalk-test");
            let ran2 = Arc::clone(&ran);
            w.spawn_bg(Box::new(move || {
                rx.recv_timeout(Duration::from_secs(2)).unwrap();
                ran2.store(true, Ordering::Release);
            }));
            // `spawn_bg` returned immediately while `ran` is still false waiting on `rx`.
            assert!(!ran.load(Ordering::Acquire));
            tx.send(()).unwrap();
        }
        // Dropping `PrewalkWorker` drains and joins the background job cleanly.
        assert!(ran.load(Ordering::Acquire));
    }

    #[test]
    fn spawn_bg_for_preserves_other_queues_and_replaces_same_queue() {
        use std::sync::atomic::AtomicU32;
        let q1_old = Arc::new(AtomicU32::new(0));
        let q1_new = Arc::new(AtomicU32::new(0));
        let q2_done = Arc::new(AtomicU32::new(0));
        let (tx, rx) = mpsc::channel();
        {
            let w = PrewalkWorker::new("nxkit-prewalk-fifo-test");
            w.spawn_bg_for(
                0,
                Box::new(move || {
                    rx.recv_timeout(Duration::from_secs(2)).unwrap();
                }),
            );
            let q1_old_c = Arc::clone(&q1_old);
            w.spawn_bg_for(
                1,
                Box::new(move || {
                    q1_old_c.fetch_add(1, Ordering::Relaxed);
                }),
            );
            let q2_c = Arc::clone(&q2_done);
            w.spawn_bg_for(
                2,
                Box::new(move || {
                    q2_c.fetch_add(1, Ordering::Relaxed);
                }),
            );
            let q1_new_c = Arc::clone(&q1_new);
            w.spawn_bg_for(
                1,
                Box::new(move || {
                    q1_new_c.fetch_add(1, Ordering::Relaxed);
                }),
            );
            tx.send(()).unwrap();
        }
        assert_eq!(q1_old.load(Ordering::Acquire), 0);
        assert_eq!(q1_new.load(Ordering::Acquire), 1);
        assert_eq!(q2_done.load(Ordering::Acquire), 1);
    }

    #[test]
    fn submit_worker_executes_and_joins() {
        let ran = Arc::new(AtomicBool::new(false));
        let w = SubmitWorker::new();
        let ran2 = Arc::clone(&ran);
        let pending = w
            .start(Box::new(move || {
                ran2.store(true, Ordering::Release);
            }))
            .unwrap_or_else(|_| panic!("submit worker spawn failed"));
        pending.join().unwrap();
        assert!(ran.load(Ordering::Acquire));
    }
}
