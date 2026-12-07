//! The compact frame format.
//!
//! The front end records every command between two presents into a [`Frame`]. A command is a small `Copy` value.
//! Lists of textures live in one shared `Vec`, and a command points into it with a [`Span`].
//! A [`CmdStream`] is the record of one NVN command buffer. A queue submit appends it to the frame.
//! All vectors keep their capacity from frame to frame, so recording does not allocate once the game is warm.

pub mod counters;
pub mod rendercond;
mod view;

pub use view::TargetView;

use std::ops::Range;

use crate::counters::FrameCounters;
use crate::marks::Mark;
use crate::resource::TexId;

/// The number of colour attachments that NVN has.
pub const MAX_COLOR: usize = 8;

/// The part of a depth and stencil target that a clear leaves as it was. `nvnCommandBufferClearDepthStencil` clears
/// depth only with its depth mask and stencil only with its stencil mask: Unreal Engine 4 clears the stencil alone
/// between its lights and its translucency, and the depth there is still the scene's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClearKeeps {
    /// Depth and stencil are cleared.
    #[default]
    Nothing,
    /// Only stencil is cleared.
    Depth,
    /// Only depth is cleared.
    Stencil,
    /// The clear writes nothing.
    Both,
}

impl ClearKeeps {
    /// The part that a clear with these masks leaves: `depth_mask` is the boolean of the call, `stencil_mask` its
    /// stencil write mask. A partial stencil mask clears the stencil (Metal clears all bits).
    pub fn of_masks(depth_mask: bool, stencil_mask: u32) -> Self {
        match (depth_mask, stencil_mask & 0xff != 0) {
            (true, true) => Self::Nothing,
            (false, true) => Self::Depth,
            (true, false) => Self::Stencil,
            (false, false) => Self::Both,
        }
    }

    /// True when the clear leaves the depth as it was.
    pub fn depth(self) -> bool {
        matches!(self, Self::Depth | Self::Both)
    }

    /// True when the clear leaves the stencil as it was.
    pub fn stencil(self) -> bool {
        matches!(self, Self::Stencil | Self::Both)
    }

    /// The code of the command record.
    pub(crate) fn code(self) -> u16 {
        match self {
            Self::Nothing => 0,
            Self::Depth => 1,
            Self::Stencil => 2,
            Self::Both => 3,
        }
    }

    /// The part of a record code. `None` for an unknown code.
    pub(crate) fn from_code(code: u16) -> Option<Self> {
        [Self::Nothing, Self::Depth, Self::Stencil, Self::Both]
            .get(usize::from(code))
            .copied()
    }
}

/// The attachments that are set at one time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RtSet {
    /// The colour targets by slot.
    pub color: [Option<TexId>; MAX_COLOR],
    /// The depth and stencil target.
    pub depth: Option<TexId>,
    /// The colour views followed by the depth/stencil view at index 8.
    pub views: [TargetView; MAX_COLOR + 1],
}

impl RtSet {
    /// True when no attachment is set.
    pub fn is_empty(&self) -> bool {
        self.depth.is_none() && self.color.iter().all(Option::is_none)
    }
}

/// A run of entries in a texture list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    /// The index of the first entry.
    pub start: u32,
    /// The number of entries.
    pub len: u32,
}

/// The state of a draw that decides what it reads of its own attachments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DrawState {
    /// Bit n is set when colour slot n is written.
    pub color_write: u8,
    /// Blending reads the old colour.
    pub blend: bool,
    /// The depth test reads the old depth.
    pub depth_test: bool,
    /// The draw writes depth.
    pub depth_write: bool,
    /// The stencil test reads the old stencil.
    pub stencil_test: bool,
}

/// One recorded command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmd {
    /// `nvnCommandBufferSetRenderTargets`. Value is an index into [`CmdStream::rt_sets`] / [`Frame::rt_sets`].
    SetRenderTargets(u32),
    /// A clear of one colour slot. `full` is true when no scissor cuts the target.
    ClearColor {
        /// The colour slot.
        slot: u8,
        /// The clear covers the whole target.
        full: bool,
    },
    /// A clear of depth and stencil.
    ClearDepthStencil {
        /// The clear covers the whole target.
        full: bool,
        /// What the clear leaves as it was.
        keeps: ClearKeeps,
    },
    /// The game tells that the contents are not needed (`nvnCommandBufferDiscardColor` and the depth variant).
    Discard {
        /// Bit n is set for colour slot n.
        color: u8,
        /// Depth and stencil.
        depth: bool,
    },
    /// A draw with the textures it samples.
    Draw {
        /// What the draw reads of its attachments.
        state: DrawState,
        /// The textures that are bound for sampling.
        reads: Span,
    },
    /// A compute dispatch with the textures it samples and the images it writes.
    Dispatch {
        /// Textures that are read.
        reads: Span,
        /// Images that are written.
        writes: Span,
    },
    /// A copy or blit from `src` to `dst`. A buffer has no texture, so its side is None.
    Copy {
        /// The source texture.
        src: Option<TexId>,
        /// The destination texture.
        dst: Option<TexId>,
    },
    /// A copy between buffers or a fill of a buffer (`nvnCommandBufferCopyBufferToBuffer` and `ClearBuffer`). It names no
    /// texture. The GPU runs it in order with the dispatches and copies around it, and it cuts a render pass. What it
    /// copies is in the copy entry of the walker, which counts it like a [`Cmd::Copy`].
    BufferCopy,
    /// A resolve of a multisample texture (`nvnCommandBufferDownsample`).
    Downsample {
        /// The multisample texture.
        src: TexId,
        /// The single sample texture.
        dst: TexId,
    },
    /// `nvnCommandBufferBarrier` with its bits.
    Barrier(u32),
    /// A fence or a wait on the queue.
    Sync,
    /// The game presents a texture.
    Present(TexId),
    /// The CPU reads a texture back.
    CpuRead(TexId),
}

/// The record of one command buffer. The texture lists of its commands are in `lists`, and the render target sets in `rt_sets`.
#[derive(Debug, Default)]
pub struct CmdStream {
    /// The commands in order.
    pub cmds: Vec<Cmd>,
    /// The shared texture lists.
    pub lists: Vec<TexId>,
    /// The render target sets referenced by [`Cmd::SetRenderTargets`].
    pub rt_sets: Vec<RtSet>,
    /// The render conditions, reports, waits and signals between the commands, in order (see [`crate::marks`]).
    pub marks: Vec<Mark>,
    /// The indices of the commands that hold a [`Span`] or [`Cmd::SetRenderTargets`], valid when `sealed` equals `cmds.len()` ([`CmdStream::seal`]).
    span_at: Vec<u32>,
    /// The number of commands that `span_at` covers.
    sealed: usize,
}

impl CmdStream {
    /// An empty stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets the commands and keeps the memory.
    pub fn clear(&mut self) {
        self.cmds.clear();
        self.lists.clear();
        self.rt_sets.clear();
        self.marks.clear();
        self.span_at.clear();
        self.sealed = 0;
    }

    /// Notes which commands hold a span or render-target index, so that appending this stream to another copies the
    /// commands in one block and patches only those. A stream that is changed afterwards is appended command by command
    /// until it is sealed again.
    pub fn seal(&mut self) {
        self.span_at.clear();
        let at = self
            .cmds
            .iter()
            .enumerate()
            .filter(|(_, c)| has_span(c))
            .map(|(i, _)| i as u32);
        self.span_at.extend(at);
        self.sealed = self.cmds.len();
    }

    /// Appends another stream. Its spans and render-target sets move behind those of this stream.
    pub fn splice(&mut self, other: &CmdStream) {
        let base = self.cmds.len() as u32;
        self.marks.extend(other.marks.iter().map(|m| Mark {
            at: m.at + base,
            op: m.op,
        }));
        append(&mut self.cmds, &mut self.lists, &mut self.rt_sets, other);
    }

    /// The commands `cmds` and the marks `marks` of this stream as a sealed stream of their own, with its `lists` and
    /// `rt_sets` compacted to only the entries referenced by `cmds` and the marks counted from the first of those commands.
    /// A submit that the queue gate splits at its waits goes to the frame in such pieces.
    pub fn piece(&self, cmds: Range<usize>, marks: Range<usize>) -> CmdStream {
        let base = cmds.start as u32;
        let slice = &self.cmds[cmds];
        let mut out_cmds = Vec::with_capacity(slice.len());
        let mut out_lists = Vec::new();
        let mut out_rt_sets = Vec::new();
        let mut span_at = Vec::with_capacity(slice.len() / 2);
        let mut last_span: Option<(Span, Span)> = None;
        let mut copy_span = |s: Span| -> Span {
            if s.len == 0 {
                return Span::default();
            }
            if let Some((src, dst)) = last_span
                && src == s
            {
                return dst;
            }
            let start = out_lists.len() as u32;
            out_lists.extend_from_slice(&self.lists[s.start as usize..(s.start + s.len) as usize]);
            let dst = Span { start, len: s.len };
            last_span = Some((s, dst));
            dst
        };
        for (idx, c) in slice.iter().enumerate() {
            let mapped = match *c {
                Cmd::SetRenderTargets(rt_idx) => {
                    span_at.push(idx as u32);
                    let new_idx = out_rt_sets.len() as u32;
                    out_rt_sets.push(self.rt_sets[rt_idx as usize]);
                    Cmd::SetRenderTargets(new_idx)
                }
                Cmd::Draw { state, reads } => {
                    span_at.push(idx as u32);
                    Cmd::Draw {
                        state,
                        reads: copy_span(reads),
                    }
                }
                Cmd::Dispatch { reads, writes } => {
                    span_at.push(idx as u32);
                    Cmd::Dispatch {
                        reads: copy_span(reads),
                        writes: copy_span(writes),
                    }
                }
                other => other,
            };
            out_cmds.push(mapped);
        }
        let sealed = out_cmds.len();
        CmdStream {
            cmds: out_cmds,
            lists: out_lists,
            rt_sets: out_rt_sets,
            marks: self.marks[marks]
                .iter()
                .map(|m| Mark {
                    at: m.at.saturating_sub(base),
                    op: m.op,
                })
                .collect(),
            span_at,
            sealed,
        }
    }

    /// Adds a list and returns its span.
    pub fn push_list(&mut self, items: &[TexId]) -> Span {
        let start = self.lists.len() as u32;
        self.lists.extend_from_slice(items);
        Span {
            start,
            len: items.len() as u32,
        }
    }

    /// Stores a render-target set and returns its index for [`Cmd::SetRenderTargets`].
    pub fn push_rt_set(&mut self, rt: RtSet) -> u32 {
        let idx = self.rt_sets.len() as u32;
        self.rt_sets.push(rt);
        idx
    }

    /// Reads the render-target set at `idx`.
    #[inline]
    pub fn rt_set(&self, idx: u32) -> RtSet {
        self.rt_sets[idx as usize]
    }
}

/// One operand of a same-frame GPU render condition (`GpuCond`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CondOperand {
    /// A value already known on the CPU at encode time.
    Const(u64),
    /// A `SamplesPassed` counter report written in this same frame, identified by its index in `FrameCounters::writes`.
    SameFrameWrite(u32),
}

/// A render condition that compares at least one same-frame GPU occlusion query report against a constant or second report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCond {
    /// `RENDER_IF_EQUAL` (`0`) or `RENDER_IF_NOT_EQUAL` (`1`).
    pub mode: u32,
    /// First 64-bit operand (`addr`).
    pub a: CondOperand,
    /// Second 64-bit operand (`addr + 16`).
    pub b: CondOperand,
}

/// Command range covered by a same-frame [`GpuCond`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuCondRange {
    /// Command indices in `Frame::cmds`.
    pub cmds: Range<u32>,
    /// Condition to evaluate on the GPU before the render pass.
    pub cond: GpuCond,
}

/// All commands between two presents.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    /// The commands in submit order.
    pub cmds: Vec<Cmd>,
    /// The shared texture lists.
    pub lists: Vec<TexId>,
    /// The render target sets referenced by [`Cmd::SetRenderTargets`].
    pub rt_sets: Vec<RtSet>,
    /// The ranges of commands that run while a render condition is false, in order and apart. Only the commands that
    /// [`conditional`] names are left out. The others in a range run.
    pub disabled: Vec<Range<u32>>,
    /// The slots of the GPU counters and the reports that the backend writes (see [`crate::counters`]).
    pub counters: FrameCounters,
    /// What each render condition covered. Filled only with `NXKIT_DIAG=rendercond`.
    pub gates: Vec<crate::rendercond::gate::Seg>,
    /// Same-frame GPU conditional rendering ranges resolved against the frame's visibility buffer.
    pub gpu_conds: Vec<GpuCondRange>,
}

/// True for a command that a false render condition leaves out: draws, clears, and unless `NXKIT_RENDERCOND=3d`,
/// dispatches, copies and downsamples.
pub fn conditional(c: &Cmd) -> bool {
    match c {
        Cmd::Draw { .. } | Cmd::ClearColor { .. } | Cmd::ClearDepthStencil { .. } => true,
        Cmd::Dispatch { .. } | Cmd::Copy { .. } | Cmd::BufferCopy | Cmd::Downsample { .. } => {
            !only_3d()
        }
        _ => false,
    }
}

/// `NXKIT_RENDERCOND=3d` or the switch `ONLY_3D` of `rendercond::force`: a render condition leaves out draws and
/// clears only.
fn only_3d() -> bool {
    crate::rendercond::force::force() & crate::rendercond::force::ONLY_3D != 0
        || crate::settings::settings().rendercond_3d
}

impl Frame {
    /// An empty frame.
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets the commands and keeps the memory.
    pub fn clear(&mut self) {
        self.cmds.clear();
        self.lists.clear();
        self.rt_sets.clear();
        self.disabled.clear();
        self.counters.clear();
        self.gates.clear();
        self.gpu_conds.clear();
    }

    /// Appends a same-frame [`GpuCond`] covering `cmds`, coalescing adjacent identical conditions.
    pub fn push_gpu_cond(&mut self, cmds: Range<u32>, cond: GpuCond) {
        if cmds.is_empty() {
            return;
        }
        match self.gpu_conds.last_mut() {
            Some(last) if last.cond == cond && last.cmds.end >= cmds.start => {
                last.cmds.end = last.cmds.end.max(cmds.end);
            }
            _ => self.gpu_conds.push(GpuCondRange { cmds, cond }),
        }
    }

    /// Returns the same-frame [`GpuCond`] active at command index `i`, if any.
    pub fn gpu_cond(&self, i: u32) -> Option<GpuCond> {
        if self.gpu_conds.is_empty() {
            return None;
        }
        let at = self.gpu_conds.partition_point(|r| r.cmds.end <= i);
        self.gpu_conds
            .get(at)
            .filter(|r| r.cmds.start <= i)
            .map(|r| r.cond)
    }

    /// Marks the commands of `r` as run under a false render condition. The ranges come in command order. One that
    /// touches the last range joins it.
    pub fn disable(&mut self, r: Range<u32>) {
        if r.is_empty() {
            return;
        }
        match self.disabled.last_mut() {
            Some(last) if last.end >= r.start => last.end = last.end.max(r.end),
            _ => self.disabled.push(r),
        }
    }

    /// True when command `i` is left out: it is in a disabled range and [`conditional`].
    pub fn skips(&self, i: u32) -> bool {
        if self.disabled.is_empty() {
            return false;
        }
        let at = self.disabled.partition_point(|r| r.end <= i);
        self.disabled.get(at).is_some_and(|r| r.start <= i)
            && self.cmds.get(i as usize).is_some_and(conditional)
    }

    /// Appends a command buffer. Its spans and render-target sets move behind those already there. The stream stays valid, so the game can submit it again.
    pub fn append(&mut self, s: &CmdStream) {
        append(&mut self.cmds, &mut self.lists, &mut self.rt_sets, s);
    }

    /// The textures of a span.
    pub fn list(&self, s: Span) -> &[TexId] {
        &self.lists[s.start as usize..(s.start + s.len) as usize]
    }

    /// Stores a render-target set and returns its index for [`Cmd::SetRenderTargets`].
    pub fn push_rt_set(&mut self, rt: RtSet) -> u32 {
        let idx = self.rt_sets.len() as u32;
        self.rt_sets.push(rt);
        idx
    }

    /// Reads the render-target set at `idx`.
    #[inline]
    pub fn rt_set(&self, idx: u32) -> RtSet {
        self.rt_sets[idx as usize]
    }
}

fn has_span(c: &Cmd) -> bool {
    matches!(
        c,
        Cmd::Draw { .. } | Cmd::Dispatch { .. } | Cmd::SetRenderTargets(_)
    )
}

/// Appends the commands, lists and render-target sets of `s`, with the offsets moved behind those already there.
/// A sealed stream is copied in one block and only its offset-bearing commands are patched.
fn append(cmds: &mut Vec<Cmd>, lists: &mut Vec<TexId>, rt_sets: &mut Vec<RtSet>, s: &CmdStream) {
    let base = lists.len() as u32;
    let rt_base = rt_sets.len() as u32;
    lists.extend_from_slice(&s.lists);
    rt_sets.extend_from_slice(&s.rt_sets);
    if s.sealed != s.cmds.len() {
        cmds.extend(s.cmds.iter().map(|c| rebase(*c, base, rt_base)));
        return;
    }
    let at = cmds.len();
    cmds.extend_from_slice(&s.cmds);
    if base != 0 || rt_base != 0 {
        for &i in &s.span_at {
            let c = &mut cmds[at + i as usize];
            *c = rebase(*c, base, rt_base);
        }
    }
}

fn rebase(c: Cmd, base: u32, rt_base: u32) -> Cmd {
    let mv = |s: Span| Span {
        start: s.start + base,
        len: s.len,
    };
    match c {
        Cmd::SetRenderTargets(idx) => Cmd::SetRenderTargets(idx + rt_base),
        Cmd::Draw { state, reads } => Cmd::Draw {
            state,
            reads: mv(reads),
        },
        Cmd::Dispatch { reads, writes } => Cmd::Dispatch {
            reads: mv(reads),
            writes: mv(writes),
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(n: u32) -> TexId {
        TexId(n)
    }

    #[test]
    fn the_masks_of_a_depth_clear_tell_what_it_keeps() {
        assert_eq!(ClearKeeps::of_masks(true, 0xff), ClearKeeps::Nothing);
        assert_eq!(ClearKeeps::of_masks(false, 0xff), ClearKeeps::Depth);
        assert_eq!(ClearKeeps::of_masks(true, 0), ClearKeeps::Stencil);
        assert_eq!(ClearKeeps::of_masks(false, 0x100), ClearKeeps::Both);
        for k in [
            ClearKeeps::Nothing,
            ClearKeeps::Depth,
            ClearKeeps::Stencil,
            ClearKeeps::Both,
        ] {
            assert_eq!(ClearKeeps::from_code(k.code()), Some(k));
        }
    }

    #[test]
    fn append_moves_the_spans_and_keeps_the_stream() {
        let mut a = CmdStream::new();
        let s = a.push_list(&[t(1), t(2)]);
        a.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: s,
        });
        let mut f = Frame::new();
        f.append(&a);
        f.append(&a);
        let spans: Vec<Span> = f
            .cmds
            .iter()
            .map(|c| match c {
                Cmd::Draw { reads, .. } => *reads,
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[1].start, 2);
        assert_eq!(f.list(spans[1]), [t(1), t(2)]);
        assert_eq!(a.cmds.len(), 1);
    }

    #[test]
    fn a_sealed_stream_appends_like_an_unsealed_one() {
        let mut a = CmdStream::new();
        let r = a.push_list(&[t(1), t(2)]);
        let w = a.push_list(&[t(3)]);
        a.cmds.push(Cmd::Barrier(1));
        a.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: r,
        });
        a.cmds.push(Cmd::Dispatch {
            reads: r,
            writes: w,
        });
        a.cmds.push(Cmd::Present(t(9)));
        let mut sealed = CmdStream::new();
        sealed.lists = a.lists.clone();
        sealed.cmds = a.cmds.clone();
        sealed.seal();
        for pre in [0usize, 3] {
            let (mut x, mut y) = (Frame::new(), Frame::new());
            for _ in 0..pre {
                x.lists.push(t(7));
                y.lists.push(t(7));
            }
            x.append(&a);
            x.append(&a);
            y.append(&sealed);
            y.append(&sealed);
            assert_eq!(x.cmds, y.cmds);
            assert_eq!(x.lists, y.lists);
        }
    }

    #[test]
    fn clearing_keeps_the_capacity() {
        let mut f = Frame::new();
        let mut a = CmdStream::new();
        for i in 0..100 {
            a.cmds.push(Cmd::Present(t(i)));
        }
        f.append(&a);
        let cap = f.cmds.capacity();
        f.clear();
        f.append(&a);
        assert_eq!(f.cmds.capacity(), cap);
    }

    #[test]
    fn a_command_is_small() {
        assert_eq!(std::mem::size_of::<TargetView>(), 4);
        assert!(std::mem::size_of::<Cmd>() <= 24);
    }

    #[test]
    fn render_views_decode_mips_layers_and_optional_formats() {
        let view = TargetView::from_words([0x01020007, 0x00050025, 1, 0]);
        assert_eq!(
            (view.level(), view.layer(), view.format()),
            (2, 5, Some(0x25))
        );
        let identity = TargetView::from_words([0, u32::MAX, u32::MAX, u32::MAX]);
        assert_eq!(identity, TargetView::default());
    }

    #[test]
    fn piece_compacts_lists_and_reconstructs_full_frame_identically() {
        let mut s = CmdStream::new();
        let l0 = s.push_list(&[t(10), t(11)]);
        let l1 = s.push_list(&[t(20)]);
        let l2 = s.push_list(&[t(30), t(31), t(32)]);
        let l3 = s.push_list(&[t(40)]);
        let mut rt0 = RtSet::default();
        rt0.color[0] = Some(t(50));
        let mut rt1 = RtSet::default();
        rt1.color[0] = Some(t(51));
        let rti0 = s.push_rt_set(rt0);
        let rti1 = s.push_rt_set(rt1);
        s.cmds.push(Cmd::SetRenderTargets(rti0));
        s.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: l0,
        });
        s.cmds.push(Cmd::Dispatch {
            reads: l1,
            writes: l2,
        });
        s.cmds.push(Cmd::SetRenderTargets(rti1));
        s.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: Span::default(),
        });
        s.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: l3,
        });
        s.marks.push(Mark {
            at: 3,
            op: crate::marks::MarkOp::RenderEnable(false),
        });

        let p0 = s.piece(0..3, 0..0);
        let p1 = s.piece(3..6, 0..1);
        assert_eq!(p0.lists, vec![t(10), t(11), t(20), t(30), t(31), t(32)]);
        assert_eq!(p1.lists, vec![t(40)]);
        assert_eq!(p0.rt_sets, vec![rt0]);
        assert_eq!(p1.rt_sets, vec![rt1]);
        assert_eq!(p0.sealed, p0.cmds.len());
        assert_eq!(p1.sealed, p1.cmds.len());
        assert_eq!(p1.marks[0].at, 0);

        let (mut full, mut split) = (Frame::new(), Frame::new());
        full.append(&s);
        split.append(&p0);
        split.append(&p1);
        assert_eq!(full.cmds.len(), split.cmds.len());
        for (a, b) in full.cmds.iter().zip(split.cmds.iter()) {
            match (*a, *b) {
                (Cmd::SetRenderTargets(ia), Cmd::SetRenderTargets(ib)) => {
                    assert_eq!(full.rt_set(ia), split.rt_set(ib));
                }
                (Cmd::Draw { reads: ra, .. }, Cmd::Draw { reads: rb, .. }) => {
                    assert_eq!(full.list(ra), split.list(rb));
                }
                (
                    Cmd::Dispatch {
                        reads: ra,
                        writes: wa,
                    },
                    Cmd::Dispatch {
                        reads: rb,
                        writes: wb,
                    },
                ) => {
                    assert_eq!(full.list(ra), split.list(rb));
                    assert_eq!(full.list(wa), split.list(wb));
                }
                _ => assert_eq!(a, b),
            }
        }
    }

    #[test]
    fn piece_preserves_shared_consecutive_span() {
        let mut s = CmdStream::new();
        let l0 = s.push_list(&[t(10), t(11), t(12)]);
        let d0 = DrawState::default();
        let d1 = DrawState {
            blend: true,
            ..DrawState::default()
        };
        s.cmds.push(Cmd::Draw {
            state: d0,
            reads: l0,
        });
        s.cmds.push(Cmd::Draw {
            state: d1,
            reads: l0,
        });

        let p = s.piece(0..2, 0..0);
        assert_eq!(p.lists, vec![t(10), t(11), t(12)]);
        let (Cmd::Draw { reads: r0, .. }, Cmd::Draw { reads: r1, .. }) =
            (p.cmds[0], p.cmds[1])
        else {
            unreachable!();
        };
        assert_eq!(r0, r1);

        let mut f = Frame::new();
        f.append(&p);
        assert_eq!(f.list(r0), [t(10), t(11), t(12)]);
    }
}
