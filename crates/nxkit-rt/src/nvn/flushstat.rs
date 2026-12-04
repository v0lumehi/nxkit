//! The flushes of a frame by reason, and how long each took to reach the GPU (`NXKIT_DIAG=frame` and `gateseq`).
//!
//! Per reason (release, present, CPU wait, queue flush) it counts the flushes and, of the flushes whose batch completed, adds
//! - the time from the start of the flush to the first commit of its batch (for a release flush from the CPU event
//!   signal that released the submits, so the decode of the released submits is in it),
//! - the time from that commit to the start of the batch on the GPU, and
//! - the time from the start of the flush to the last commit of its batch. The GPU has the whole batch only then.
//!
//! The first comes from the commit hook of the metal crate, the second from the GPU start time of the done hook. Both use
//! the clock of `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`. [`take`] gives the sums since its last call. The `frame`
//! line prints them, and the `BATCH` line of `gateseq` carries the two times of its batch.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use nxkit_nvn::front::FlushReason;

/// The reasons, in the order of the counters.
pub(crate) const NAMES: [&str; REASONS] = ["release", "present", "cpuwait", "queue"];

/// The number of reasons.
const REASONS: usize = 4;

fn index(reason: FlushReason) -> usize {
    match reason {
        FlushReason::Release => 0,
        FlushReason::Present => 1,
        FlushReason::CpuWait => 2,
        FlushReason::Queue => 3,
    }
}

unsafe extern "C" {
    fn clock_gettime_nsec_np(clock_id: u32) -> u64;
}

/// The host clock in ns: `CLOCK_UPTIME_RAW`, the clock of the GPU times of Metal.
pub(crate) fn now_ns() -> u64 {
    // SAFETY: `clock_gettime_nsec_np` has no preconditions.
    unsafe { clock_gettime_nsec_np(8) }
}

/// Whether a category that uses the counters is on. It is start only, like the categories `frame` and `gateseq`: the host
/// builds the hooks once at the start.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::frametime::on() || super::gateseq::on())
}

/// The hooks for the batches of the GPU when a category that uses the counters is on. The host passes them to the
/// encoder's backend (W26).
pub fn batch_hooks() -> Option<nxkit_nvn::diag::BatchHooks> {
    on().then_some(nxkit_nvn::diag::BatchHooks {
        kept,
        done,
        committed,
    })
}

/// The counters of one reason since the last [`take`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sums {
    /// Flushes.
    pub(crate) flushes: u64,
    /// Flushes whose batch reached the GPU, with the time from the start of the flush to the first commit and from there
    /// to the GPU start, in ns.
    pub(crate) timed: u64,
    pub(crate) to_commit_ns: u64,
    pub(crate) to_start_ns: u64,
    /// The time from the start of the flush to the last commit of the batch, in ns.
    pub(crate) to_last_ns: u64,
}

impl Sums {
    /// `flushes N, to first commit X ms, to GPU start Y ms, to last commit Z ms` (the times are means).
    pub(crate) fn describe(&self) -> String {
        if self.timed == 0 {
            return format!("{}", self.flushes);
        }
        let mean = |ns: u64| ns as f64 / self.timed as f64 / 1e6;
        format!(
            "{} (first commit +{:.2} ms, GPU start +{:.2} ms after it, last commit +{:.2} ms)",
            self.flushes,
            mean(self.to_commit_ns),
            mean(self.to_start_ns),
            mean(self.to_last_ns)
        )
    }
}

static FLUSHES: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];
static TIMED: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];
/// The summed times by reason, in ns: [`TO_COMMIT`], [`TO_START`] and [`TO_LAST`].
static TIMES: [[AtomicU64; 3]; REASONS] = [const { [const { AtomicU64::new(0) }; 3] }; REASONS];
/// From the start of the flush to the first commit.
const TO_COMMIT: usize = 0;
/// From the first commit to the GPU start.
const TO_START: usize = 1;
/// From the start of the flush to the last commit.
const TO_LAST: usize = 2;
/// The start of the release that the next release flush belongs to.
static RELEASE_AT: AtomicU64 = AtomicU64::new(0);

/// The counters since the last call, by reason (see [`NAMES`]).
pub(crate) fn take() -> [Sums; REASONS] {
    std::array::from_fn(|i| Sums {
        flushes: FLUSHES[i].swap(0, Ordering::Relaxed),
        timed: TIMED[i].swap(0, Ordering::Relaxed),
        to_commit_ns: TIMES[i][TO_COMMIT].swap(0, Ordering::Relaxed),
        to_start_ns: TIMES[i][TO_START].swap(0, Ordering::Relaxed),
        to_last_ns: TIMES[i][TO_LAST].swap(0, Ordering::Relaxed),
    })
}

/// A CPU event signal begins to release held submits.
pub(crate) fn release_begins() {
    if on() {
        RELEASE_AT.store(now_ns(), Ordering::Relaxed);
    }
}

/// A flush of `fence` begins for `reason`.
pub(crate) fn flush(fence: u64, reason: FlushReason) {
    if !on() {
        return;
    }
    let i = index(reason);
    FLUSHES[i].fetch_add(1, Ordering::Relaxed);
    let begin = match reason {
        FlushReason::Release => RELEASE_AT.load(Ordering::Relaxed),
        _ => now_ns(),
    };
    track(|t| {
        if t.fences.len() > 64 {
            t.fences.clear();
        }
        t.fences.insert(fence, (i, begin));
    });
}

#[derive(Default)]
struct Track {
    /// Flushes whose batch was not kept yet: fence to (reason, begin).
    fences: HashMap<u64, (usize, u64)>,
    /// Commits whose batch was not kept yet: batch number to the times of its first and its last commit.
    commits: HashMap<u64, (u64, u64)>,
    /// Batches kept: batch number to (reason, begin, first commit), until they complete.
    batches: HashMap<u64, (usize, u64, u64)>,
}

static TRACK: Mutex<Option<Track>> = Mutex::new(None);

fn track<R>(f: impl FnOnce(&mut Track) -> R) -> R {
    let mut g = TRACK.lock().unwrap_or_else(PoisonError::into_inner);
    f(g.get_or_insert_with(Track::default))
}

fn committed(number: u64, ns: u64) {
    track(|t| {
        if t.commits.len() > 64 {
            t.commits.clear();
        }
        note_commit(&mut t.commits, number, ns);
    });
}

/// A group of batch `number` was committed at `ns`: the first call gives the first commit, each call the last.
fn note_commit(commits: &mut HashMap<u64, (u64, u64)>, number: u64, ns: u64) {
    commits.entry(number).or_insert((ns, ns)).1 = ns;
}

fn kept(fence: u64, number: u64) {
    track(|t| {
        if let (Some((i, begin)), Some((commit, last))) =
            (t.fences.remove(&fence), t.commits.remove(&number))
        {
            if t.batches.len() > 64 {
                t.batches.clear();
            }
            t.batches.insert(number, (i, begin, commit));
            TIMES[i][TO_COMMIT].fetch_add(commit.saturating_sub(begin), Ordering::Relaxed);
            TIMES[i][TO_LAST].fetch_add(last.saturating_sub(begin), Ordering::Relaxed);
        }
    });
    super::gateseq::batch_kept(fence, number);
}

fn done(number: u64, cbs: usize, start_s: f64, end_s: f64) {
    let info = track(|t| t.batches.remove(&number)).map(|(i, begin, commit)| {
        let start = (start_s * 1e9) as u64;
        let to_start = start.saturating_sub(commit);
        TIMED[i].fetch_add(1, Ordering::Relaxed);
        TIMES[i][TO_START].fetch_add(to_start, Ordering::Relaxed);
        format!(
            "{} flush: first commit +{:.2} ms after its start, GPU start +{:.2} ms after the commit",
            NAMES[i],
            commit.saturating_sub(begin) as f64 / 1e6,
            to_start as f64 / 1e6
        )
    });
    super::gateseq::batch_done(number, cbs, start_s, end_s, info);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sums_describe_counts_and_mean_times() {
        let s = Sums {
            flushes: 3,
            timed: 2,
            to_commit_ns: 4_000_000,
            to_start_ns: 1_000_000,
            to_last_ns: 6_000_000,
        };
        assert_eq!(
            s.describe(),
            "3 (first commit +2.00 ms, GPU start +0.50 ms after it, last commit +3.00 ms)"
        );
        assert_eq!(
            Sums {
                flushes: 1,
                ..Sums::default()
            }
            .describe(),
            "1"
        );
    }

    #[test]
    fn the_first_commit_of_a_batch_stays_and_the_last_one_follows_each_commit() {
        let mut commits = HashMap::new();
        note_commit(&mut commits, 7, 100);
        assert_eq!(
            commits[&7],
            (100, 100),
            "one group: first and last are equal"
        );
        note_commit(&mut commits, 7, 250);
        note_commit(&mut commits, 7, 400);
        note_commit(&mut commits, 8, 500);
        assert_eq!(commits[&7], (100, 400));
        assert_eq!(commits[&8], (500, 500));
    }

    #[test]
    fn reasons_have_their_own_counter() {
        assert_eq!(NAMES[index(FlushReason::Release)], "release");
        assert_eq!(NAMES[index(FlushReason::Present)], "present");
        assert_eq!(NAMES[index(FlushReason::CpuWait)], "cpuwait");
        assert_eq!(NAMES[index(FlushReason::Queue)], "queue");
    }
}
