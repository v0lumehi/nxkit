//! The render pass inference, first half: cut the frame into passes and merge them.
//!
//! The scan goes forward over the recorded commands and does six things.
//! - It cuts the stream when the attachments change, when a barrier comes, when other work (compute, copy, present)
//!   comes, and when a full clear hits an attachment that the pass already used.
//! - It notes for each attachment how the pass starts (a full clear, a discard, a read of the old contents).
//! - It does not cut for a copy without a texture on either side (a uniform update, a buffer copy or a buffer clear).
//!   The encoder does not run such a copy on the GPU, so it needs no pass of its own. The same rule lets compute
//!   dispatches on both sides of it share one pass.
//! - It merges a pass into the pass before it when both have the same attachments, only a barrier or a change of the
//!   target set (that left the attachments equal) separates them, and the second pass does not sample an attachment
//!   of the first.
//! - It drops a render pass that has no draw and no clear (a discard alone). Such a pass does nothing, and the state
//!   before it comes back, so the passes around it can merge or group.
//! - It hands the result to a second step that picks the load and store actions.
//!
//! A clear under a scissor is a partial clear. It does not cut the pass. The old contents stay in use.

use crate::actions::Actions;
use crate::error::{NvnError, Result};
use crate::frame::{ClearKeeps, Cmd, DrawState, Frame, MAX_COLOR, RtSet, Span};
use crate::passes::{
    AttachmentPlan, Boundary, LoadAction, Pass, PassKind, PassPlan, Slot, StoreAction,
};
use crate::resource::{ResourceTable, TexId};

/// The analyser. It owns scratch memory that it reuses for every frame.
#[derive(Debug, Default)]
pub struct Analyser {
    actions: Actions,
    frames: u64,
    /// Per texture id: the render pass (by `stamp`) whose read list already holds it.
    seen: Vec<u32>,
    /// The number of the render pass that is open now. It counts up over all frames.
    stamp: u32,
}

struct Scan<'a> {
    /// See [`Analyser::seen`] and [`Analyser::stamp`].
    seen: &'a mut Vec<u32>,
    stamp: &'a mut u32,
    frame: &'a Frame,
    table: &'a ResourceTable,
    plan: &'a mut PassPlan,
    rt: RtSet,
    open: bool,
    pending: Boundary,
    foreign: Option<PassKind>,
    /// The bits of the barriers that came since the last pass started.
    barrier: Option<u32>,
    /// The state and the reads of the draw just before, while no other command came between. A draw that repeats
    /// them changes nothing in the plan.
    last_draw: Option<(DrawState, Span)>,
    /// The last read list processed inside the currently open render pass.
    last_reads: Option<Span>,
    /// `pending`, `barrier` and `foreign` as they were when the open render pass began, to put them back when the pass
    /// turns out empty.
    before_open: (Boundary, Option<u32>, Option<PassKind>),
}

/// True under `NXKIT_DIAG=passmerge` (or `all`).
fn merge_diag() -> bool {
    static ON: nxkit_abi::live::Memo = nxkit_abi::live::Memo::new();
    ON.flag(|| crate::diag::on("passmerge"))
}

/// True under `NXKIT_DIAG=stats` (or `all`).
fn stats_diag() -> bool {
    static ON: nxkit_abi::live::Memo = nxkit_abi::live::Memo::new();
    ON.flag(|| crate::diag::on("stats"))
}

impl Analyser {
    /// A new analyser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Analyses a frame and fills `plan`. The previous content of `plan` is dropped.
    pub fn analyse(
        &mut self,
        frame: &Frame,
        table: &ResourceTable,
        plan: &mut PassPlan,
    ) -> Result<()> {
        plan.clear();
        let mut s = Scan {
            seen: &mut self.seen,
            stamp: &mut self.stamp,
            frame,
            table,
            plan,
            rt: RtSet::default(),
            open: false,
            pending: Boundary::Start,
            foreign: None,
            barrier: None,
            last_draw: None,
            last_reads: None,
            before_open: (Boundary::Start, None, None),
        };
        for (i, cmd) in frame.cmds.iter().enumerate() {
            // A command under a false render condition does nothing: a clear does not clear, a draw touches nothing.
            if frame.skips(i as u32) {
                continue;
            }
            s.step(i as u32, *cmd)?;
        }
        s.close_render(frame.cmds.len() as u32);
        self.actions.assign(table, plan)?;
        self.frames += 1;
        if stats_diag() && self.frames % 30 == 1 {
            eprintln!(
                "nxkit-nvn: pass frame {}: {}",
                self.frames,
                plan.stats.describe()
            );
        }
        if merge_diag() && self.frames % 30 == 1 {
            let r = crate::passmerge::MergeReport::of(frame, plan);
            eprintln!("DIAG passmerge frame {}: {}", self.frames, r.describe());
        }
        Ok(())
    }
}

fn slots(rt: &RtSet) -> impl Iterator<Item = (Slot, TexId)> + '_ {
    rt.color
        .iter()
        .enumerate()
        .filter_map(|(i, t)| t.map(|t| (Slot::Color(i as u8), t)))
        .chain(rt.depth.map(|t| (Slot::Depth, t)))
}

impl Scan<'_> {
    fn step(&mut self, i: u32, cmd: Cmd) -> Result<()> {
        if !matches!(cmd, Cmd::Draw { .. }) {
            self.last_draw = None;
        }
        match cmd {
            Cmd::SetRenderTargets(idx) => {
                let set = self.frame.rt_set(idx);
                if set != self.rt {
                    self.close_render(i);
                    self.rt = set;
                    self.pending = Boundary::Targets;
                }
            }
            Cmd::ClearColor { slot, full } => {
                self.clear(i, Slot::Color(slot), full, ClearKeeps::Nothing)?
            }
            Cmd::ClearDepthStencil { full, keeps } if keeps != ClearKeeps::Both => {
                self.clear(i, Slot::Depth, full, keeps)?
            }
            Cmd::ClearDepthStencil { .. } => {}
            Cmd::Discard { color, depth } => self.discard(i, color, depth)?,
            Cmd::Draw { state, reads } => self.draw(i, state, reads)?,
            Cmd::Barrier(bits) => {
                self.close_render(i);
                self.foreign = None;
                self.barrier = Some(self.barrier.unwrap_or(0) | bits);
                if let Boundary::Barrier(old) = self.pending {
                    self.pending = Boundary::Barrier(old | bits);
                }
            }
            Cmd::Dispatch { reads, writes } => {
                let (r, w) = (self.frame.list(reads), self.frame.list(writes));
                self.foreign_pass(i, PassKind::Compute, r, w);
            }
            Cmd::Copy {
                src: None,
                dst: None,
            } => self.plan.stats.buffer_copies_absorbed += 1,
            Cmd::BufferCopy => self.foreign_pass(i, PassKind::Copy, &[], &[]),
            Cmd::Copy { src, dst } => {
                let (r, w) = (src.as_slice(), dst.as_slice());
                self.foreign_pass(i, PassKind::Copy, r, w);
            }
            Cmd::Downsample { src, dst } => self.foreign_pass(i, PassKind::Copy, &[src], &[dst]),
            Cmd::Sync => self.foreign_pass(i, PassKind::Sync, &[], &[]),
            Cmd::Present(t) => self.foreign_pass(i, PassKind::Present, &[t], &[]),
            Cmd::CpuRead(t) => self.foreign_pass(i, PassKind::CpuRead, &[t], &[]),
        }
        Ok(())
    }

    fn foreign_pass(&mut self, i: u32, kind: PassKind, reads: &[TexId], writes: &[TexId]) {
        self.close_render(i);
        let p = &mut *self.plan;
        let grouped = self.foreign == Some(kind) && p.passes.last().is_some_and(|l| l.kind == kind);
        if !grouped {
            let (r, w) = (p.reads.len(), p.writes.len());
            let begin = match self.barrier.take() {
                Some(bits) => Boundary::Barrier(bits),
                None if p.passes.is_empty() => Boundary::Start,
                None => Boundary::Foreign,
            };
            let counts = match kind {
                PassKind::Compute => &mut p.stats.compute_begins,
                _ => &mut p.stats.other_begins,
            };
            counts.add(begin);
            p.passes.push(Pass {
                kind,
                begin,
                cmds: i..i,
                attachments: p.attachments.len()..p.attachments.len(),
                reads: r..r,
                writes: w..w,
            });
        }
        p.reads.extend_from_slice(reads);
        p.writes.extend_from_slice(writes);
        let n = p.passes.len() - 1;
        let last = &mut p.passes[n];
        last.cmds.end = i + 1;
        last.reads.end = p.reads.len();
        last.writes.end = p.writes.len();
        self.foreign = Some(kind);
        self.pending = Boundary::Foreign;
    }

    fn open_render(&mut self, i: u32) -> Result<()> {
        if self.open {
            return Ok(());
        }
        if self.rt.is_empty() {
            return Err(NvnError::NoTarget(0));
        }
        self.before_open = (self.pending, self.barrier, self.foreign);
        let p = &mut *self.plan;
        let start = p.attachments.len();
        for (slot, tex) in slots(&self.rt) {
            let r = self.table.get(tex)?;
            let view = self.rt.views[match slot {
                Slot::Color(n) => usize::from(n),
                Slot::Depth => MAX_COLOR,
            }];
            let bytes = r.desc.level_bytes(view.level())?;
            p.attachments.push(AttachmentPlan {
                tex,
                slot,
                view,
                bytes,
                load: LoadAction::Load,
                store: StoreAction::Store,
                memoryless: false,
                store_assumed: false,
                clear_keeps: ClearKeeps::Nothing,
                clear_start: false,
                discard_start: false,
                old_read: false,
                sampled: false,
                discard_end: false,
                touched: false,
            });
        }
        p.passes.push(Pass {
            kind: PassKind::Render,
            begin: self.pending,
            cmds: i..i,
            attachments: start..p.attachments.len(),
            reads: p.reads.len()..p.reads.len(),
            writes: p.writes.len()..p.writes.len(),
        });
        p.stats.render_begins.add(self.pending);
        *self.stamp = self.stamp.wrapping_add(1);
        if *self.stamp == 0 {
            self.seen.fill(0);
            *self.stamp = 1;
        }
        self.barrier = None;
        self.open = true;
        self.foreign = None;
        self.last_reads = None;
        // a barrier with no bits is the neutral state while a pass runs
        self.pending = Boundary::Barrier(0);
        Ok(())
    }

    fn att(&mut self, slot: Slot) -> Option<&mut AttachmentPlan> {
        let range = self.plan.passes.last()?.attachments.clone();
        self.plan.attachments[range]
            .iter_mut()
            .find(|a| a.slot == slot)
    }

    /// A clear of `slot`. `keeps` is the part of a depth and stencil target that the clear leaves: the pass then
    /// starts with a clear of the rest and a load of that part.
    fn clear(&mut self, i: u32, slot: Slot, full: bool, keeps: ClearKeeps) -> Result<()> {
        if self.rt.is_empty() {
            // Nothing to clear: the hardware does nothing either. Ocarina of Time clears once without targets after
            // its opening movie, and the frame used to fail (and the present with it).
            self.plan.stats.no_target += 1;
            return Ok(());
        }
        self.open_render(i)?;
        let missing = |s: Slot| {
            NvnError::NoTarget(if let Slot::Color(n) = s {
                n
            } else {
                MAX_COLOR as u8
            })
        };
        if full && self.att(slot).ok_or(missing(slot))?.touched {
            self.close_render(i);
            self.pending = Boundary::FullClear;
            self.open_render(i)?;
        }
        let a = self.att(slot).ok_or(missing(slot))?;
        if full {
            if !a.touched {
                a.clear_start = true;
                a.clear_keeps = keeps;
            }
        } else {
            a.old_read |= !a.clear_start;
        }
        a.touched = true;
        a.discard_end = false;
        Ok(())
    }

    fn discard(&mut self, i: u32, color: u8, depth: bool) -> Result<()> {
        if self.rt.is_empty() {
            return Ok(());
        }
        self.open_render(i)?;
        let wanted = (0..MAX_COLOR as u8)
            .filter(|n| color & (1 << n) != 0)
            .map(Slot::Color);
        for slot in wanted.chain(depth.then_some(Slot::Depth)) {
            if let Some(a) = self.att(slot) {
                if a.touched {
                    a.discard_end = true;
                } else {
                    a.discard_start = true;
                }
            }
        }
        Ok(())
    }

    fn draw(&mut self, i: u32, st: DrawState, reads: Span) -> Result<()> {
        if self.last_draw == Some((st, reads)) {
            return Ok(());
        }
        if self.rt.is_empty() {
            // A draw with no render target writes nothing. It is left out, as a clear without targets is.
            self.plan.stats.no_target += 1;
            return Ok(());
        }
        self.open_render(i)?;
        self.last_draw = Some((st, reads));
        let cur = self.plan.passes.len() - 1;
        let range = self.plan.passes[cur].attachments.clone();
        for a in &mut self.plan.attachments[range.clone()] {
            let (used, reads_old) = match a.slot {
                Slot::Color(n) => {
                    let w = st.color_write & (1 << n) != 0;
                    (w, w && st.blend)
                }
                Slot::Depth => (
                    st.depth_write || st.depth_test || st.stencil_test,
                    st.depth_test || st.stencil_test,
                ),
            };
            if used {
                a.old_read |= reads_old && !a.clear_start;
                a.touched = true;
                a.discard_end = false;
            }
        }
        if self.last_reads != Some(reads) {
            self.last_reads = Some(reads);
            // A texture goes into the reads of the pass once. The stamp of the open pass replaces a search of its reads,
            // and attachment self-sampling only needs to be marked on the first sight of `t` in this open pass.
            let stamp = *self.stamp;
            for &t in self.frame.list(reads) {
                let i = t.0 as usize;
                if self.seen.len() <= i {
                    self.seen.resize(i + 1, 0);
                }
                if self.seen[i] != stamp {
                    self.seen[i] = stamp;
                    self.plan.reads.push(t);
                    for a in &mut self.plan.attachments[range.clone()] {
                        if a.tex == t {
                            a.sampled = true;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn close_render(&mut self, end: u32) {
        if !self.open {
            return;
        }
        self.open = false;
        self.last_reads = None;
        if crate::passes::merge_on() && self.is_empty(end) {
            self.drop_empty();
            return;
        }
        let p = &mut *self.plan;
        let n = p.passes.len() - 1;
        p.passes[n].cmds.end = end;
        p.passes[n].reads.end = p.reads.len();
        p.stats.render_passes_before_merge += 1;
        let atts = p.passes[n].attachments.clone();
        p.stats.bytes_naive += p.attachments[atts].iter().map(|a| 2 * a.bytes).sum::<u64>();
        if n > 0 && can_merge(p, n - 1, n) {
            merge(p, n - 1, n);
        }
    }

    /// True when the open render pass, which ends before command `end`, has no draw and no clear.
    fn is_empty(&self, end: u32) -> bool {
        let start = self.plan.passes.last().map_or(0, |p| p.cmds.start);
        self.frame
            .cmds
            .get(start as usize..end as usize)
            .is_some_and(|cmds| {
                !cmds.iter().any(|c| {
                    matches!(
                        c,
                        Cmd::Draw { .. } | Cmd::ClearColor { .. } | Cmd::ClearDepthStencil { .. }
                    )
                })
            })
    }

    /// Takes the open render pass out of the plan and puts the scan back in the state before it.
    fn drop_empty(&mut self) {
        let p = &mut *self.plan;
        let Some(pass) = p.passes.pop() else { return };
        p.attachments.truncate(pass.attachments.start);
        p.reads.truncate(pass.reads.start);
        p.writes.truncate(pass.writes.start);
        p.stats.render_begins.remove(pass.begin);
        p.stats.empty_dropped += 1;
        (self.pending, self.barrier, self.foreign) = self.before_open;
    }
}

fn can_merge(p: &PassPlan, a: usize, b: usize) -> bool {
    let (pa, pb) = (&p.passes[a], &p.passes[b]);
    let begins_apart = match pb.begin {
        Boundary::Barrier(_) => true,
        // The target set changed and left the attachments equal, or a pass between them was dropped.
        Boundary::Targets => crate::passes::merge_on(),
        _ => false,
    };
    if pa.kind != PassKind::Render || !begins_apart {
        return false;
    }
    let (xa, xb) = (
        &p.attachments[pa.attachments.clone()],
        &p.attachments[pb.attachments.clone()],
    );
    if xa.len() != xb.len()
        || xa
            .iter()
            .zip(xb)
            .any(|(l, r)| l.tex != r.tex || l.slot != r.slot || l.view != r.view)
    {
        return false;
    }
    if xb.iter().any(|a| a.clear_start || a.discard_start) {
        return false;
    }
    !p.reads[pb.reads.clone()]
        .iter()
        .any(|t| xa.iter().any(|a| a.tex == *t))
}

fn merge(p: &mut PassPlan, a: usize, b: usize) {
    let (ra, rb) = (
        p.passes[a].attachments.clone(),
        p.passes[b].attachments.clone(),
    );
    for k in 0..ra.len() {
        let q = p.attachments[rb.start + k];
        let x = &mut p.attachments[ra.start + k];
        x.old_read |= q.old_read && !x.touched && !x.clear_start;
        x.sampled |= q.sampled;
        if q.touched {
            x.discard_end = q.discard_end;
        }
        x.touched |= q.touched;
    }
    p.attachments.truncate(rb.start);
    let q = p.passes.swap_remove(b);
    p.stats.render_begins.remove(q.begin);
    p.stats.merged_after_targets += u32::from(q.begin == Boundary::Targets);
    p.passes[a].cmds.end = q.cmds.end;
    p.passes[a].reads.end = q.reads.end;
}
