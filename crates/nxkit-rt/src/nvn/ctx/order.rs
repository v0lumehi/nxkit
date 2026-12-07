//! The submits of the queues through the gate ([`gate`](super::gate)): what runs now, what is held, and the
//! `NXKIT_DIAG=queues` report.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{MutexGuard, PoisonError};

use nxkit_nvn::backend::{Fence, ForcedWait};
use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::front::FlushReason;
use nxkit_nvn::marks::MarkOp;

use super::gate::{Gate, Held, Op, Words};
use super::{Front, Gpu};
use crate::nvn::abi::{AbiResult, Obj, log_once};
use crate::nvn::gateseq::{self, note};
use crate::nvn::sync;

/// Guest words for the gate.
struct Guest;

impl Words for Guest {
    fn u32(&self, addr: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        nxkit_abi::guest::read(addr, &mut b).ok()?;
        Some(u32::from_le_bytes(b))
    }

    fn u64(&self, addr: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        nxkit_abi::guest::read(addr, &mut b).ok()?;
        Some(u64::from_le_bytes(b))
    }
}

/// Whether `NXKIT_DIAG=queues` is on.
fn diag() -> bool {
    static ON: nxkit_abi::live::Memo = nxkit_abi::live::Memo::new();
    ON.flag(|| nxkit_nvn::diag::on("queues"))
}

/// The flush after a release (`RtSettings::release_flush`), and the least work (draws, dispatches and copies) that the
/// released submits bring (`RtSettings::release_flush_min`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReleaseFlush {
    pub(super) on: bool,
    pub(super) min_work: usize,
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Submit { .. } => "submit",
        Op::Fence { .. } => "fence",
        Op::Wait { .. } => "wait",
        Op::Piece { .. } => "part",
    }
}

/// A mark that orders queues, for the trace of `NXKIT_DIAG=gateseq`.
fn describe(gate: &Gate, m: &MarkOp) -> Option<String> {
    let word = |event| {
        gate.counter(event, &Guest)
            .map_or("no counter".to_string(), |(w, v)| {
                format!("word {w:#x} counter {v}")
            })
    };
    Some(match *m {
        MarkOp::SignalEvent { event, mode, value } => {
            format!(
                "signal ev {event:#x} ({}) mode {mode} val {value}",
                word(event)
            )
        }
        MarkOp::WaitEvent { event, mode, value } => {
            format!(
                "wait ev {event:#x} ({}) mode {mode} val {value}",
                word(event)
            )
        }
        MarkOp::FenceSync { sync } => format!("fence sync {sync:#x}"),
        MarkOp::WaitSync { sync } => format!("waitsync {sync:#x}"),
        _ => return None,
    })
}

fn describe_marks(gate: &Gate, marks: &[MarkOp]) -> String {
    let v: Vec<String> = marks.iter().filter_map(|m| describe(gate, m)).collect();
    if v.is_empty() {
        "no waits or signals".to_string()
    } else {
        v.join("; ")
    }
}

/// What a blocked op of `queue` waits for and who would satisfy it.
fn why_blocked(gate: &Gate, queue: u64, b: &MarkOp) -> String {
    match *b {
        MarkOp::WaitEvent { event, mode, value } => {
            let Some((word, cur)) = gate.counter(event, &Guest) else {
                return format!("wait ev {event:#x} without counter");
            };
            format!(
                "wait ev {event:#x} word {word:#x} mode {mode} val {value}, counter {cur}; \
                 held signallers {:x?}; {}",
                gate.held_signallers(word, queue, &Guest),
                gateseq::last_event_signals(word)
            )
        }
        MarkOp::WaitSync { sync } => format!(
            "waitsync {sync:#x}; held fencers {:x?}; {}",
            gate.held_fencers(sync, queue),
            gateseq::last_fence(sync)
        ),
        _ => format!("{b:x?}"),
    }
}

impl Gpu {
    pub(super) fn gate(&self) -> MutexGuard<'_, Gate> {
        self.gate.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `nvnQueueSubmitCommands`. A game that never recorded a wait or an event signal goes straight to the frame.
    pub(crate) fn submit(
        &self,
        queue: u64,
        handles: &[CommandHandle],
        origin_lower_left: bool,
    ) -> AbiResult<()> {
        let mut front = crate::nvn::frametime::sub(5, || self.lock());
        let mut gate = self.gate();
        let check = crate::nvn::cmdbuf::waits_recorded() || !gate.is_empty();
        if gateseq::active() {
            let mut m = Vec::new();
            let _ = front.queue_marks(queue as usize, handles, &mut m);
            note(format_args!(
                "SUBMIT q {queue:#x} recs {:x?} gated {check}, held ops {} | {}",
                handles.iter().map(|h| h.0).collect::<Vec<_>>(),
                gate.held.len(),
                describe_marks(&gate, &m)
            ));
        }
        if !check {
            drop(gate);
            let r = self.run_submit(&mut front, queue, handles, origin_lower_left);
            return r;
        }
        if !(self.splits()
            && super::pieces::push_split(&front, &mut gate, queue, handles, origin_lower_left))
        {
            gate.push(
                queue,
                Op::Submit {
                    handles: handles.to_vec(),
                    origin: origin_lower_left,
                },
            );
        }
        let r = crate::nvn::frametime::sub(6, || self.pump(&mut front, &mut gate));
        let pre = (r.is_ok() && gate.on)
            .then(|| pick_pretarget(&gate, queue))
            .flatten();
        drop(gate);
        if let Some(target) = pre {
            let qos = nxkit_hos::sys::current_qos();
            let spawn_predecode = |pre_handles: Vec<CommandHandle>| {
                if pre_handles.is_empty() {
                    return;
                }
                let front_arc = std::sync::Arc::clone(&self.front);
                let waiters = std::sync::Arc::clone(&self.front_waiters);
                let pending_recorded = std::sync::Arc::clone(&self.pending_recorded);
                let gen_arc = std::sync::Arc::clone(&self.predecode_gen);
                let my_gen = gen_arc.load(Ordering::Acquire);
                let q = queue as usize;
                crate::nvn::frametime::sub(7, || {
                    self.predecode_worker.spawn_bg_for(
                        queue,
                        Box::new(move || {
                            const MAX_RETRIES: u32 = 16;
                            if let Some(q_qos) = qos {
                                nxkit_hos::sys::set_current_qos(q_qos);
                            }
                            for _ in 0..MAX_RETRIES {
                                if gen_arc.load(Ordering::Acquire) != my_gen {
                                    break;
                                }
                                if waiters.load(Ordering::Acquire) != 0 {
                                    std::thread::yield_now();
                                    continue;
                                }
                                let mut guard =
                                    front_arc.lock().unwrap_or_else(PoisonError::into_inner);
                                if gen_arc.load(Ordering::Acquire) != my_gen
                                    || waiters.load(Ordering::Acquire) != 0
                                {
                                    drop(guard);
                                    std::thread::yield_now();
                                    continue;
                                }
                                let spans = std::mem::take(
                                    &mut *pending_recorded
                                        .lock()
                                        .unwrap_or_else(PoisonError::into_inner),
                                );
                                if !spans.is_empty() {
                                    guard.recorded(&spans);
                                }
                                match guard.predecode_on_cancellable(q, &pre_handles, &waiters) {
                                    Ok(false) => {
                                        drop(guard);
                                        std::thread::yield_now();
                                    }
                                    Ok(true) | Err(_) => break,
                                }
                            }
                        }),
                    );
                });
            };
            match target {
                PreTarget::Ops { ops, pre_handles } => {
                    if let Some(bg) = self.backend.prewalk_ops_owned(queue, ops.clone()) {
                        self.prewalk_worker.spawn_bg_for(
                            queue,
                            Box::new(move || {
                                if let Some(q) = qos {
                                    nxkit_hos::sys::set_current_qos(q);
                                }
                                bg();
                            }),
                        );
                        drop(front);
                        spawn_predecode(pre_handles);
                    } else if let Some(first) = ops.into_iter().next() {
                        match first {
                            nxkit_nvn::backend::PrewalkOp::Submit {
                                handles: first_handles,
                                origin: first_origin,
                            } => {
                                if let Some(bg) = self.backend.prewalk_owned(
                                    queue,
                                    first_handles.clone(),
                                    first_origin,
                                ) {
                                    self.prewalk_worker.spawn_bg_for(
                                        queue,
                                        Box::new(move || {
                                            if let Some(q) = qos {
                                                nxkit_hos::sys::set_current_qos(q);
                                            }
                                            bg();
                                        }),
                                    );
                                    drop(front);
                                    spawn_predecode(first_handles);
                                } else {
                                    let _ = crate::nvn::frametime::sub(7, || {
                                        front.predecode_on(queue as usize, &first_handles)
                                    });
                                    drop(front);
                                    if let Some(deferred) = self.backend.prewalk(
                                        queue,
                                        &first_handles,
                                        first_origin,
                                    ) {
                                        deferred();
                                    }
                                }
                            }
                            nxkit_nvn::backend::PrewalkOp::Piece {
                                handle,
                                start,
                                stop,
                                origin: first_origin,
                            } => {
                                let legacy_handles = if start == [handle.0] {
                                    vec![handle]
                                } else {
                                    Vec::new()
                                };
                                if let Some(bg) = self.backend.prewalk_pieces_owned(
                                    queue,
                                    vec![(handle, start, stop)],
                                    first_origin,
                                ) {
                                    self.prewalk_worker.spawn_bg_for(
                                        queue,
                                        Box::new(move || {
                                            if let Some(q) = qos {
                                                nxkit_hos::sys::set_current_qos(q);
                                            }
                                            bg();
                                        }),
                                    );
                                }
                                drop(front);
                                spawn_predecode(legacy_handles);
                            }
                        }
                    }
                }
            }
        }
        r
    }

    /// `nvnQueueFenceSync`. The fence is the open frame when work is in it or held. A held queue keeps the fence
    /// behind its held work, so a wait of another queue on it waits for that work.
    pub(crate) fn queue_fence(&self, queue: u64, s: u64) -> AbiResult<()> {
        sync::set_queue_fence(Obj(s), self.fence_now())?;
        let _front = self.lock();
        let mut gate = self.gate();
        note(format_args!(
            "QUEUE FENCE q {queue:#x} sync {s:#x}, queue holds work {}",
            gate.holds(queue)
        ));
        if gate.holds(queue) {
            gate.push(queue, Op::Fence { sync: s });
        }
        Ok(())
    }

    /// `nvnQueueWaitSync`: the queue waits when held work of another queue fences the sync.
    pub(crate) fn queue_wait(&self, queue: u64, s: u64) -> AbiResult<()> {
        let mut front = self.lock();
        let mut gate = self.gate();
        note(format_args!(
            "QUEUE WAIT q {queue:#x} sync {s:#x}, queue holds work {}, fenced by held {} | {}",
            gate.holds(queue),
            gate.fenced_by_held(s, queue),
            gateseq::last_fence(s)
        ));
        if gate.holds(queue) || gate.fenced_by_held(s, queue) {
            gate.push(queue, Op::Wait { sync: s });
            let r = self.pump(&mut front, &mut gate);
            drop(gate);
            return r;
        }
        Ok(())
    }

    /// `nvnEventSignal` wrote the counter at `word`: a held wait for it may run now.
    pub(crate) fn event_signalled(&self, word: u64) -> AbiResult<()> {
        if gateseq::active() {
            note(format_args!(
                "CPU EVENT SIGNAL word {word:#x} counter now {:?}, held ops {}",
                Guest.u32(word),
                self.gate().held.len()
            ));
        }
        gateseq::cpu_signal(word);
        self.backend.cpu_event_signalled(word);
        let held = {
            let mut gate = self.gate();
            gate.cpu_signalled(word);
            !gate.is_empty()
        };
        if held {
            crate::nvn::flushstat::release_begins();
            let hitch = super::hitch_on();
            let t0 = hitch.then(std::time::Instant::now);
            let mut front = self.lock();
            let lock_ns = t0.map(|t| t.elapsed().as_nanos() as u64);
            if hitch {
                self.pump_prof.reset();
            }
            let t_pump = hitch.then(std::time::Instant::now);
            let from = front.frame().cmds.len();
            let mut gate = self.gate();
            // The signal may release held submits into the frame: they are work now.
            let r = self.pump(&mut front, &mut gate);
            drop(gate);
            let pump_ns = t_pump.map(|t| t.elapsed().as_nanos() as u64);
            return r.and(self.flush_released_timed(&mut front, from, lock_ns.zip(pump_ns)));
        }
        Ok(())
    }

    /// After a CPU event signal released held submits: when the submits that went into the frame since it had `from`
    /// commands bring at least [`ReleaseFlush::min_work`] draws, dispatches and copies, the frame goes to the backend now
    /// ([`FlushReason::Release`]) and does not wait for the present. Nothing that is still held runs. The fence of the
    /// released submits is the number of this flush. The present then flushes what comes after.
    #[cfg(test)]
    pub(super) fn flush_released(&self, front: &mut Front, from: usize) -> AbiResult<()> {
        self.flush_released_timed(front, from, None)
    }

    fn flush_released_timed(
        &self,
        front: &mut Front,
        from: usize,
        timings_ns: Option<(u64, u64)>,
    ) -> AbiResult<()> {
        let cfg = self.release_flush;
        if !cfg.on {
            return Ok(());
        }
        let work = front.frame_work_since(from);
        if work == 0 || work < cfg.min_work {
            return Ok(());
        }
        note(format_args!(
            "RELEASE FLUSH: the released submits brought {work} draws, dispatches and copies"
        ));
        self.flush_locked_timed(front, FlushReason::Release, timings_ns)?;
        self.released_since_present.store(true, Ordering::Release);
        Ok(())
    }

    /// Runs every held op now (`nvnQueueFinalize`).
    pub(crate) fn release_held(&self) -> AbiResult<()> {
        note(format_args!("QUEUE FINALIZE releases the held ops"));
        let mut front = self.lock();
        let mut gate = self.gate();
        self.release_all(&mut front, &mut gate)
    }

    /// Runs every held op (a flush, a present, a finalised queue): the one whose wait no held work satisfies first
    /// ([`Gate::force_pick`]), then what it releases, until nothing is held.
    pub(super) fn release_all(&self, front: &mut Front, gate: &mut Gate) -> AbiResult<()> {
        let mut first = Ok(());
        while !gate.held.is_empty() {
            for j in 0..gate.held.len() {
                self.marks_of(front, &mut gate.held[j]);
            }
            let blockers: Vec<(usize, Option<MarkOp>)> = gate
                .heads()
                .into_iter()
                .map(|i| {
                    let h = &gate.held[i];
                    let b = h
                        .marks
                        .as_ref()
                        .and_then(|m| gate.blocker(h.queue, m, &Guest));
                    (i, b)
                })
                .collect();
            let i = gate.force_pick(&blockers, &Guest);
            let blocker = blockers.iter().find(|(j, _)| *j == i).and_then(|(_, b)| *b);
            let Some(h) = gate.held.remove(i) else {
                break;
            };
            gate.stats.forced += 1;
            // An op that waits for a signal of the CPU runs before the signal: what it reads is written until the signal.
            if let Some(MarkOp::WaitEvent { event, mode, value }) = blocker
                && let Some((word, _)) = gate.counter(event, &Guest)
                && !gate.signalled_by_held(word, h.queue, &Guest)
            {
                gate.forced_waits.push(ForcedWait { word, mode, value });
            }
            if gateseq::active() {
                note(format_args!(
                    "FORCE q {:#x} {} at the flush, {} ops of other queues ran meanwhile | {}",
                    h.queue,
                    op_name(&h.op),
                    h.passed,
                    blocker.map_or("not blocked".to_string(), |b| why_blocked(
                        gate, h.queue, &b
                    ))
                ));
            }
            if diag() {
                static SHOWN: AtomicU32 = AtomicU32::new(0);
                if nxkit_nvn::diag::first(&SHOWN, 100) {
                    let cur = match blocker {
                        Some(MarkOp::WaitEvent { event, .. }) => gate.event_value(event, &Guest),
                        _ => None,
                    };
                    eprintln!(
                        "DIAG queues forced q {:#x} {} at the flush on {blocker:x?} (counter now {cur:x?}), {} ops of other queues after it",
                        h.queue,
                        op_name(&h.op),
                        h.passed
                    );
                }
            }
            first = first.and(self.run_held(front, gate, h));
            if gate.on {
                first = first.and(self.pump(front, gate));
            }
        }
        first
    }

    /// Runs the oldest op of each queue whose waits are satisfied, again and again, oldest first.
    fn pump(&self, front: &mut Front, gate: &mut Gate) -> AbiResult<()> {
        let mut first = Ok(());
        let mut seen_queues = Vec::new();
        let mut heads = Vec::new();
        'scan: loop {
            gate.heads_into(&mut seen_queues, &mut heads);
            for &i in &heads {
                let queue = gate.held[i].queue;
                Self::ensure_marks(front, &mut gate.held[i]);
                let blocker =
                    gate.blocker(queue, gate.held[i].marks.as_deref().unwrap_or(&[]), &Guest);
                if let Some(b) = blocker {
                    if !gate.held[i].counted {
                        gate.held[i].counted = true;
                        if gateseq::active() {
                            note(format_args!(
                                "HOLD q {queue:#x} {} | {}",
                                op_name(&gate.held[i].op),
                                why_blocked(gate, queue, &b)
                            ));
                        }
                        let cur = match b {
                            MarkOp::WaitEvent { event, .. } => gate.event_value(event, &Guest),
                            _ => None,
                        };
                        if gate.on {
                            gate.stats.held += 1;
                        } else {
                            gate.stats.would_hold += 1;
                        }
                        if diag() {
                            static SHOWN: AtomicU32 = AtomicU32::new(0);
                            if nxkit_nvn::diag::first(&SHOWN, 100) {
                                eprintln!(
                                    "DIAG queues {} q {queue:#x} {} on {b:x?} (counter now {cur:x?})",
                                    if gate.on { "hold" } else { "would hold" },
                                    op_name(&gate.held[i].op)
                                );
                            }
                        }
                    }
                    if gate.on {
                        continue;
                    }
                }
                let Some(h) = gate.held.remove(i) else {
                    break 'scan;
                };
                if h.counted && gate.on {
                    gate.stats.released += 1;
                    note(format_args!(
                        "RELEASE q {:#x} {} after {} ops of other queues",
                        h.queue,
                        op_name(&h.op),
                        h.passed
                    ));
                    if diag() {
                        static SHOWN: AtomicU32 = AtomicU32::new(0);
                        if nxkit_nvn::diag::first(&SHOWN, 100) {
                            eprintln!(
                                "DIAG queues release q {:#x} {} after {} ops of other queues",
                                h.queue,
                                op_name(&h.op),
                                h.passed
                            );
                        }
                    }
                }
                let r = self.run_held(front, gate, h);
                first = first.and(r);
                continue 'scan;
            }
            break;
        }
        first
    }

    /// Ensures `h.marks` is populated without cloning.
    fn ensure_marks(front: &mut Front, h: &mut Held) {
        if h.marks.is_none() {
            let mut m = Vec::new();
            if let Op::Submit { handles, .. } = &h.op
                && let Err(e) = front.queue_marks(h.queue as usize, handles, &mut m)
            {
                log_once(
                    "nvnQueueSubmitCommands-marks",
                    format_args!("nvnQueueSubmitCommands: the waits of a submit cannot be read: {e}"),
                );
            }
            h.marks = Some(m);
        }
    }

    /// The waits and signals of a held op, read once.
    fn marks_of(&self, front: &mut Front, h: &mut Held) -> Vec<MarkOp> {
        Self::ensure_marks(front, h);
        h.marks.as_deref().unwrap_or(&[]).to_vec()
    }

    /// Runs a held op: a submit goes to the frame, and its fences and signals count from now.
    fn run_held(&self, front: &mut Front, gate: &mut Gate, mut h: Held) -> AbiResult<()> {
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
                super::pieces::Part {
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
    pub(super) fn gate_report(&self, gate: &mut Gate, fence: u64) {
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

enum PreTarget {
    Ops {
        ops: Vec<nxkit_nvn::backend::PrewalkOp>,
        pre_handles: Vec<CommandHandle>,
    },
}

/// Collects all held submit and split-piece ops on `queue` in FIFO order, skipping sync ops.
fn pick_pretarget(gate: &Gate, queue: u64) -> Option<PreTarget> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn piece_op(handle: u64, start: Vec<u64>, stop: Option<Vec<u64>>) -> Op {
        Op::Piece {
            handle: CommandHandle(handle),
            start,
            stop,
            origin: true,
            cuts: Vec::new(),
        }
    }

    #[test]
    fn pick_pretarget_skips_syncs_and_collects_all_queue_ops_in_order() {
        use nxkit_nvn::backend::PrewalkOp;

        let mut gate = Gate::new(true);
        gate.push(1, Op::Wait { sync: 1 });
        gate.push(
            1,
            Op::Submit {
                handles: vec![CommandHandle(0x100)],
                origin: false,
            },
        );
        gate.push(1, Op::Fence { sync: 2 });
        gate.push(1, piece_op(0x300, vec![0x300], Some(vec![0x340])));
        gate.push(1, piece_op(0x300, vec![0x340], None));
        gate.push(
            1,
            Op::Submit {
                handles: vec![CommandHandle(0x200), CommandHandle(0x100)],
                origin: true,
            },
        );
        // Ops on another queue are excluded.
        gate.push(
            2,
            Op::Submit {
                handles: vec![CommandHandle(0x900)],
                origin: false,
            },
        );

        let Some(PreTarget::Ops { ops, pre_handles }) = pick_pretarget(&gate, 1) else {
            panic!("expected Ops target");
        };
        assert_eq!(
            ops,
            vec![
                PrewalkOp::Submit {
                    handles: vec![CommandHandle(0x100)],
                    origin: false,
                },
                PrewalkOp::Piece {
                    handle: CommandHandle(0x300),
                    start: vec![0x300],
                    stop: Some(vec![0x340]),
                    origin: true,
                },
                PrewalkOp::Piece {
                    handle: CommandHandle(0x300),
                    start: vec![0x340],
                    stop: None,
                    origin: true,
                },
                PrewalkOp::Submit {
                    handles: vec![CommandHandle(0x200), CommandHandle(0x100)],
                    origin: true,
                },
            ]
        );
        assert_eq!(
            pre_handles,
            vec![
                CommandHandle(0x100),
                CommandHandle(0x300),
                CommandHandle(0x200),
            ]
        );
    }
}
