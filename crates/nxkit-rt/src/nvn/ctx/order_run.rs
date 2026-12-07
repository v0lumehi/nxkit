use std::sync::atomic::{AtomicU32, Ordering};

use nxkit_nvn::backend::Fence;
use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::marks::MarkOp;

use super::super::gate::{Gate, Held, Op};
use super::{Front, Gpu, Guest, PreTarget, describe_marks, diag, note, op_name};
use crate::nvn::abi::{AbiResult, Obj};
use crate::nvn::{gateseq, sync};

impl Gpu {
    /// Runs a held op: a submit goes to the frame, and its fences and signals count from now.
    pub(super) fn run_held(
        &self,
        front: &mut Front,
        gate: &mut Gate,
        mut h: Held,
    ) -> AbiResult<()> {
        let marks = self.marks_of(front, &mut h);
        if matches!(h.op, Op::Submit { .. } | Op::Piece { .. }) {
            gate.stats.checked += 1;
        }
        if gateseq::active() {
            note(format_args!(
                "RUN q {:#x} {} into the frame ({} cmds so far) | {}",
                h.queue,
                op_name(&h.op),
                front.frame().cmds.len(),
                describe_marks(gate, &marks)
            ));
        }
        for m in &marks {
            match *m {
                MarkOp::SignalEvent { event, .. } => {
                    if let Some((word, _)) = gate.counter(event, &Guest) {
                        gateseq::gpu_signal(word, h.queue);
                    }
                }
                MarkOp::FenceSync { sync } => gateseq::fenced(sync, h.queue),
                _ => {}
            }
        }
        let r = match &h.op {
            Op::Submit { handles, origin } => self.run_submit(front, h.queue, handles, *origin),
            // The fence of a held queue was taken as the next flush when the game made it. The flush of a release may
            // have come since, so it names the flush that carries the work before it.
            Op::Fence { sync: s } => {
                let _ = sync::set_queue_fence(Obj(*s), Fence(self.flushed() + 1));
                Ok(())
            }
            Op::Wait { .. } => Ok(()),
            Op::Piece {
                handle,
                start,
                stop,
                origin,
                cuts,
            } => self.run_piece(
                front,
                gate,
                h.queue,
                super::super::pieces::Part {
                    handle: *handle,
                    start,
                    stop: stop.as_deref(),
                    origin: *origin,
                    cuts,
                },
            ),
        };
        // A fence in a recording marks its sync when the recording is in the frame, so `nvnSyncWait` waits for it.
        let fence = Fence(self.flushed() + 1);
        for m in &marks {
            if let (MarkOp::FenceSync { sync: s }, Op::Submit { .. } | Op::Piece { .. }) =
                (m, &h.op)
            {
                let _ = sync::set_queue_fence(Obj(*s), fence);
            }
        }
        gate.ran(&marks, &Guest);
        r
    }

    /// `NXKIT_DIAG=queues`: one line for a flush with waits, holds or signals (the first 300, then every 60th).
    pub(in super::super) fn gate_report(&self, gate: &mut Gate, fence: u64) {
        if !diag() {
            return;
        }
        let s = std::mem::take(&mut gate.stats);
        if s.is_empty() {
            return;
        }
        static SHOWN: AtomicU32 = AtomicU32::new(0);
        let n = SHOWN.fetch_add(1, Ordering::Relaxed);
        if n < 300 || n.is_multiple_of(60) {
            eprintln!(
                "DIAG queues flush {fence}: submits read {} | waits {} held {} would hold {} released by a signal {} forced at a flush {} | GPU signals {} fences {} CPU signals {}",
                s.checked,
                s.waits,
                s.held,
                s.would_hold,
                s.released,
                s.forced,
                s.signals,
                s.fences,
                s.cpu_signals
            );
        }
    }
}

/// Collects all held submit and split-piece ops on `queue` in FIFO order, skipping sync ops.
pub(super) fn pick_pretarget(gate: &Gate, queue: u64) -> Option<PreTarget> {
    let mut ops = Vec::new();
    let mut pre_handles = Vec::new();
    let mut push_pre = |h: CommandHandle| {
        if !pre_handles.contains(&h) {
            pre_handles.push(h);
        }
    };
    for h in gate.held.iter().filter(|h| h.queue == queue) {
        match &h.op {
            Op::Submit { handles, origin } => {
                for &ch in handles {
                    push_pre(ch);
                }
                ops.push(nxkit_nvn::backend::PrewalkOp::Submit {
                    handles: handles.clone(),
                    origin: *origin,
                });
            }
            Op::Piece {
                handle,
                start,
                stop,
                origin,
                ..
            } => {
                if *start == [handle.0] {
                    push_pre(*handle);
                }
                ops.push(nxkit_nvn::backend::PrewalkOp::Piece {
                    handle: *handle,
                    start: start.clone(),
                    stop: stop.clone(),
                    origin: *origin,
                });
            }
            Op::Fence { .. } | Op::Wait { .. } => {}
        }
    }
    (!ops.is_empty()).then_some(PreTarget::Ops { ops, pre_handles })
}
