//! The preload thread: the uniform snapshots of a frame go to the scratch memory once, before the chunks start.
//!
//! The thread lives as long as the encoder. A thread made for each frame cost the encoder its start and its join in
//! every frame.

use std::sync::OnceLock;
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};

use super::*;

/// The scratch address of each uniform snapshot, by the address of its bytes.
pub(super) type Preloaded = FastMap<usize, u64>;

/// Synchronous threshold for uniform snapshot preload: a copy this small is done before the thread could take it.
const INLINE_PRELOAD_BYTES: usize = 512 * 1024;

/// Result of [`start`]: either preloaded inline, or requested from the preload thread.
pub(super) enum Preload {
    Done(Preloaded),
    Pending(Receiver<Preloaded>),
}

/// A thread that runs the jobs it is sent, one at a time, in the order of the requests. It ends when the worker is
/// dropped.
struct Worker<J, R> {
    jobs: Sender<(J, SyncSender<R>)>,
}

impl<J: Send + 'static, R: Send + 'static> Worker<J, R> {
    /// Starts the thread at the user-interactive QoS class. None when the system gives no thread.
    fn start(name: &str, run: fn(J) -> R) -> Option<Self> {
        let (jobs, rx) = channel::<(J, SyncSender<R>)>();
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                nxkit_metal::thread::set_user_interactive();
                for (job, done) in rx {
                    // The requester may be gone: then nobody wants the result.
                    let _ = done.send(run(job));
                }
            })
            .ok()
            .map(|_| Self { jobs })
    }

    /// Sends a job and returns where its result comes. Gives the job back when the thread is gone.
    fn request(&self, job: J) -> std::result::Result<Receiver<R>, J> {
        let (done, result) = sync_channel(1);
        match self.jobs.send((job, done)) {
            Ok(()) => Ok(result),
            Err(e) => Err(e.0.0),
        }
    }
}

/// The snapshots of one frame and the scratch memory they go to.
type Upload = (Arc<Scratch>, Vec<Arc<[u8]>>);

/// Pushes the snapshots to the scratch memory and returns where each one is.
fn upload_all((scratch, snaps): &Upload) -> Preloaded {
    let mut preloaded: Preloaded =
        FastMap::with_capacity_and_hasher(snaps.len(), Default::default());
    for bytes in snaps {
        if let Ok(a) = scratch.push(bytes) {
            preloaded.insert(bytes.as_ptr() as usize, a);
        }
    }
    preloaded
}

/// The preload thread of an encoder. It starts at the first use and ends with the encoder.
#[derive(Default)]
pub(crate) struct PreloadThread(OnceLock<Option<Worker<Upload, Preloaded>>>);

impl PreloadThread {
    fn worker(&self) -> Option<&Worker<Upload, Preloaded>> {
        self.0
            .get_or_init(|| Worker::start("nxkit-preload", |job| upload_all(&job)))
            .as_ref()
    }
}

/// Pushes every uniform snapshot of `detail` to `scratch`, inline when `<= 512 KiB` or on the preload thread.
pub(super) fn start(
    detail: &FrameDetail,
    scratch: &Arc<Scratch>,
    thread: &PreloadThread,
) -> Option<Preload> {
    if !detail.has_snapshots {
        return None;
    }
    let mut quick = [0usize; 256];
    let mut seen: FastSet<usize> = FastSet::with_capacity_and_hasher(256, Default::default());
    let mut snaps: Vec<Arc<[u8]>> = Vec::with_capacity(256);
    let mut total_bytes = 0usize;
    let mut note_snap = |b: &Arc<[u8]>| {
        let p = b.as_ptr() as usize;
        let slot = ((p >> 4) ^ (p >> 12)) & 255;
        if quick[slot] == p {
            return;
        }
        quick[slot] = p;
        if seen.insert(p) {
            total_bytes += b.len();
            snaps.push(Arc::clone(b));
        }
    };
    let mut prev_draw = 0usize;
    for d in &detail.draws {
        if !d.has_snapshot {
            continue;
        }
        let ptr = Arc::as_ptr(d) as usize;
        if ptr == prev_draw {
            continue;
        }
        prev_draw = ptr;
        for u in d.ubos.iter().chain(d.sbufs.iter()) {
            if let Some(b) = &u.snapshot {
                note_snap(b);
            }
        }
    }
    for d in &detail.dispatches {
        for u in &d.ubos {
            if let Some(b) = &u.snapshot {
                note_snap(b);
            }
        }
    }
    if snaps.is_empty() {
        return None;
    }
    let upload: Upload = (scratch.clone(), snaps);
    if total_bytes <= INLINE_PRELOAD_BYTES {
        return Some(Preload::Done(upload_all(&upload)));
    }
    // Without the thread the copy is done here.
    let Some(w) = thread.worker() else {
        return Some(Preload::Done(upload_all(&upload)));
    };
    Some(match w.request(upload) {
        Ok(result) => Preload::Pending(result),
        Err(upload) => Preload::Done(upload_all(&upload)),
    })
}

/// The addresses collected, or none when nothing ran or the preload thread ended before it was done.
pub(super) fn finish(preload: Option<Preload>) -> Preloaded {
    match preload {
        Some(Preload::Done(p)) => p,
        Some(Preload::Pending(result)) => result.recv().unwrap_or_default(),
        None => FastMap::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::Worker;

    #[test]
    fn one_thread_runs_the_jobs_in_the_order_of_the_requests() {
        let w = Worker::<u32, (u32, std::thread::ThreadId)>::start("nxkit-test-worker", |x| {
            (x * 2, std::thread::current().id())
        })
        .expect("a thread");
        // The requests are sent before a result is read: the results still belong to their requests.
        let pending: Vec<_> = (0..50u32)
            .map(|x| w.request(x).expect("the thread lives"))
            .collect();
        let results: Vec<_> = pending.into_iter().map(|r| r.recv().unwrap()).collect();
        for (x, (double, id)) in results.iter().enumerate() {
            assert_eq!(*double, x as u32 * 2);
            assert_eq!(*id, results[0].1, "the same thread for every job");
            assert_ne!(*id, std::thread::current().id());
        }
    }

    #[test]
    fn a_result_that_nobody_reads_does_not_stop_the_thread() {
        let w = Worker::<u32, u32>::start("nxkit-test-worker", |x| x + 1).expect("a thread");
        drop(w.request(1).expect("the thread lives"));
        assert_eq!(w.request(2).expect("the thread lives").recv(), Ok(3));
    }

    #[test]
    fn a_thread_that_ended_gives_the_job_back() {
        let w = Worker::<u32, u32>::start("nxkit-test-worker", |x| {
            assert_ne!(x, 13, "the job that ends the thread");
            x
        })
        .expect("a thread");
        // The result of the job that panics never comes.
        assert!(w.request(13).expect("the thread lives").recv().is_err());
        // The thread is gone when the receiver of its jobs is dropped: wait for that.
        let mut back = None;
        for _ in 0..1000 {
            match w.request(7) {
                Err(job) => {
                    back = Some(job);
                    break;
                }
                Ok(r) => assert!(r.recv().is_err(), "no result after the thread ended"),
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(back, Some(7));
    }
}
