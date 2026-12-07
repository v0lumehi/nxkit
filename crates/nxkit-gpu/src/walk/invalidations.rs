//! Guest memory invalidation queue for speculative recording prewalks.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use super::Walker;

/// The ranges of guest memory that the game wrote, from threads that do not hold the walker.
///
/// The backend pushes a range when the front end learns about the write. The walker applies the ranges at the start of
/// its next [`Walker::submit`] or prewalk, before it reads any recording.
#[derive(Default)]
pub(crate) struct Invalidations {
    ranges: Mutex<Vec<(u64, u64)>>,
    dirty: AtomicBool,
}

impl Invalidations {
    /// Queues `[start, end)`.
    pub(crate) fn push(&self, start: u64, end: u64) {
        self.ranges
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((start, end));
        self.dirty.store(true, Ordering::Release);
    }

    /// Moves the queued ranges to `out`.
    pub(super) fn drain(&self, out: &mut Vec<(u64, u64)>) {
        if self.dirty.swap(false, Ordering::Acquire) {
            out.append(&mut self.ranges.lock().unwrap_or_else(PoisonError::into_inner));
        }
    }
}

impl Walker {
    /// Applies the memory writes that were queued since the last call.
    pub(in crate::walk) fn drain_invalidations(&mut self) {
        let mut ranges = std::mem::take(&mut self.scratch_ranges);
        self.invalidations.drain(&mut ranges);
        crate::walk::prewalk::sort_and_merge(&mut ranges);
        if !ranges.is_empty() && !self.prewalked.is_empty() {
            let before = self.prewalked.len();
            self.prewalked.retain(|_, pw| !pw.overlaps_any(&ranges));
            self.pw_stats.invalidations += (before - self.prewalked.len()) as u32;
        }
        if !ranges.is_empty() && !self.prewalked_pieces.is_empty() {
            let before = self.prewalked_pieces.len();
            self.prewalked_pieces
                .retain(|_, pieces| !pieces.iter().any(|p| p.pw.overlaps_any(&ranges)));
            self.pw_stats.invalidations += (before - self.prewalked_pieces.len()) as u32;
        }
        if !ranges.is_empty() && !self.prewalked_ops.is_empty() {
            for entries in self.prewalked_ops.values_mut() {
                if let Some(first_bad) = entries.iter().position(|e| e.pw.overlaps_any(&ranges)) {
                    self.pw_stats.invalidations += (entries.len() - first_bad) as u32;
                    entries.truncate(first_bad);
                }
            }
            self.prewalked_ops.retain(|_, entries| !entries.is_empty());
        }
        ranges.clear();
        self.scratch_ranges = ranges;
    }

    /// The queue of memory writes that the backend fills.
    pub(crate) fn invalidations(&self) -> Arc<Invalidations> {
        self.invalidations.clone()
    }
}
