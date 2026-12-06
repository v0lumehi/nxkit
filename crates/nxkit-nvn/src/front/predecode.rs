//! Speculative summary-cache warming for held submits.

use std::sync::atomic::{AtomicU32, Ordering};

use super::{FrontEnd, GpuSpace, GuestMem};
use crate::cmdbuf::CommandHandle;
use crate::decode::{Ctx, summary_in_place_cancel};
use crate::error::Result;

impl<S: GpuSpace, M: GuestMem> FrontEnd<S, M> {
    /// Speculatively decodes `handles` on `queue` into the summary cache without mutating the open frame,
    /// the queue state, or render conditions.
    pub fn predecode_on(&mut self, queue: usize, handles: &[CommandHandle]) -> Result<()> {
        let cancel = AtomicU32::new(0);
        self.predecode_on_cancellable(queue, handles, &cancel)
            .map(|_| ())
    }

    /// Cancellable variant of [`Self::predecode_on`] that aborts cleanly if `cancel` becomes non-zero.
    /// Returns `Ok(true)` if every handle decoded to completion, or `Ok(false)` if cancelled mid-way.
    pub fn predecode_on_cancellable(
        &mut self,
        queue: usize,
        handles: &[CommandHandle],
        cancel: &AtomicU32,
    ) -> Result<bool> {
        self.cache.scratch.invalidate_readers();
        let cx = Ctx {
            mem: &self.mem,
            table: &self.table,
            desc: &self.descriptors,
        };
        let mut sim = self.queues.entry(queue).or_default().clone();
        for handle in handles {
            if cancel.load(Ordering::Relaxed) != 0 {
                return Ok(false);
            }
            let Some(i) =
                summary_in_place_cancel(&mut self.cache, &cx, handle.0, &mut sim, 0, Some(cancel))?
            else {
                return Ok(false);
            };
            if let Some(s) = self.cache.entry(handle.0, i) {
                sim.apply(&s.delta);
            }
        }
        Ok(true)
    }

    /// Takes the ended frame and pass plan out by value for owned backend handoff, reusing capacity from `recycled`.
    pub fn take_flush_parts(
        &mut self,
        recycled: Option<(crate::frame::Frame, crate::passes::PassPlan)>,
    ) -> (
        crate::frame::Frame,
        crate::passes::PassPlan,
        &mut crate::resource::ResourceTable,
        &crate::descriptors::Descriptors,
    ) {
        let (mut next_frame, mut next_plan) = recycled.unwrap_or_else(|| {
            (
                crate::frame::Frame::new(),
                crate::passes::PassPlan::default(),
            )
        });
        next_frame.clear();
        next_plan.clear();
        (
            std::mem::replace(&mut self.frame, next_frame),
            std::mem::replace(&mut self.plan, next_plan),
            &mut self.table,
            &self.descriptors,
        )
    }
}
