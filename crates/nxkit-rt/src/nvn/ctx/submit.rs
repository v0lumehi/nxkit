use std::sync::atomic::Ordering;

use nxkit_nvn::backend::{Fence, Present, WaitResult};
use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::front::FlushReason;

use super::super::abi::{AbiResult, log_once};
use super::{Front, Gpu, hitch_on};

impl Gpu {
    /// Waits for `fence` for at most `timeout_ns` nanoseconds (`u64::MAX` for no limit). The open frame is flushed
    /// first when `fence` belongs to it. The lock is not held during the wait.
    pub(crate) fn wait(&self, fence: Fence, timeout_ns: u64) -> AbiResult<WaitResult> {
        super::super::gateseq::note(format_args!(
            "CPU WAIT fence {} (flushed {}), timeout {timeout_ns}",
            fence.0,
            self.flushed()
        ));
        super::super::gateseq::timed("CPU WAIT", || self.wait_in(fence, timeout_ns))
    }

    fn wait_in(&self, fence: Fence, timeout_ns: u64) -> AbiResult<WaitResult> {
        if fence.0 > self.flushed() {
            let mut front = self.lock();
            if fence.0 > self.flushed() {
                self.flush_locked(&mut front, FlushReason::CpuWait)?;
            }
        }
        Ok(self.backend.wait_fence(fence, timeout_ns))
    }

    /// `nvnQueueFinish`: flushes the open frame and waits until the GPU is idle.
    pub(crate) fn finish(&self) -> AbiResult<()> {
        self.flush(FlushReason::CpuWait)?;
        self.backend.wait_idle();
        Ok(())
    }

    /// Puts `handles` into the frame on `queue` (`nvnQueueSubmitCommands` once the gate lets them run).
    pub(super) fn run_submit(
        &self,
        front: &mut Front,
        queue: u64,
        handles: &[CommandHandle],
        origin_lower_left: bool,
    ) -> AbiResult<()> {
        self.queue_flush.submitted();
        let hitch = hitch_on();
        if hitch {
            self.pump_prof.submits.fetch_add(1, Ordering::Relaxed);
        }
        let walk_prof = hitch.then_some(&self.pump_prof.walk_ns);
        let mut decode = || {
            super::super::frametime::sub(2, || {
                let t = hitch.then(std::time::Instant::now);
                let r = handles
                    .iter()
                    .find_map(|h| front.submit_on(queue as usize, *h).err());
                if let Some(t) = t {
                    self.pump_prof
                        .decode_ns
                        .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                r
            })
        };
        let failed = if self.backend.has_prewalk(queue) {
            let t_walk = walk_prof.map(|_| std::time::Instant::now());
            if let Some(walk) = self.backend.submit(queue, handles, origin_lower_left) {
                super::super::frametime::sub(3, walk);
            }
            if let (Some(slot), Some(t)) = (walk_prof, t_walk) {
                slot.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            decode()
        } else {
            self.submit_worker.run(
                || {
                    self.backend
                        .submit_owned(queue, handles.to_vec(), origin_lower_left)
                },
                || self.backend.submit(queue, handles, origin_lower_left),
                walk_prof,
                decode,
            )
        };
        failed.map_or(Ok(()), |e| Err(e.into()))
    }

    /// `nvnQueuePresentTexture`: puts the present into the frame, flushes the frame and tells the backend.
    pub(crate) fn present(&self, mut present: Present) -> AbiResult<()> {
        super::super::gateseq::note(format_args!("PRESENT"));
        {
            let mut front = self.lock();
            let extent = front
                .resources()
                .get(present.texture)
                .ok()
                .map(|r| (r.desc.width, r.desc.height));
            present.crop = crate::layer::present_crop(present.crop, extent);
            crate::layer::frame_queued((self.settings.clock_ns)());
            let held = self.release_all(&mut front, &mut self.gate());
            if let Err(e) = held {
                log_once(
                    "present-held",
                    format_args!("a held submit failed at the present: {e}"),
                );
            }
            let skip_empty = self.released_since_present.swap(false, Ordering::AcqRel)
                && front.frame_is_empty()
                && !self.backend.wants_present_flush();
            if !skip_empty {
                front.present(present.texture);
                super::super::frametime::sub(0, || {
                    self.flush_locked(&mut front, FlushReason::Present)
                })?;
            }
        }
        let r = super::super::frametime::sub(1, || self.backend.present(present));
        super::super::gateseq::end_frame();
        Ok(r?)
    }
}
