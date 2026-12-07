//! The effect of an extension record on a summary.
//!
//! Most extension records are state for the backend that replays the recording. They change nothing that the pass
//! analysis reads. A draw, a dispatch, a clear, a copy and a sync act like the records of the same name. A state bind
//! patches the draw state, and a scissor tells whether it covers the whole target.

use super::cache::HandleCache;
use super::{Builder, Ctx};
use crate::ext::{Ext, ExtCode, SEPARATE_SLOTS, Setting, StateKind};
use crate::frame::{ClearKeeps, Cmd, MAX_COLOR, TargetView};
use crate::marks::{Mark, MarkOp};
use crate::mem::GuestMem;
use crate::record::Record;

/// The scissor index that decides whether the scissor covers the target. The others are state for the replay.
const FIRST_SCISSOR: u16 = 0;

/// Payload word source: either a raw byte slice in `RecordChunk` (zero-copy) or an encoded [`Ext`].
#[derive(Clone, Copy)]
enum ExtPayload<'a> {
    Bytes(&'a [u8]),
    Ext(&'a Ext),
}

impl ExtPayload<'_> {
    #[inline(always)]
    fn word(self, i: usize) -> u32 {
        match self {
            Self::Bytes(body) => body
                .get(4 * i..4 * i + 4)
                .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Self::Ext(x) => x.word(i),
        }
    }

    #[inline(always)]
    fn word64(self, i: usize) -> u64 {
        match self {
            Self::Bytes(_) => u64::from(self.word(i)) | u64::from(self.word(i + 1)) << 32,
            Self::Ext(x) => x.word64(i),
        }
    }
}

/// Tells whether an extension opcode (`op >= FIRST_EXT_OP`) can affect a [`Summary`](super::Summary).
/// Returns `None` when `op` is not a known [`ExtCode`].
#[inline]
pub(super) fn ext_code_affects_summary(op: u16, arg: u16) -> Option<(ExtCode, bool)> {
    let code = ExtCode::from_u16(op)?;
    let used = match code {
        ExtCode::TargetView => usize::from(arg) <= MAX_COLOR,
        ExtCode::Draw
        | ExtCode::Dispatch
        | ExtCode::ClearColor
        | ExtCode::ClearDepthStencil
        | ExtCode::ClearBuffer
        | ExtCode::CopyBufferToBuffer
        | ExtCode::UpdateUniform
        | ExtCode::ClearTexture
        | ExtCode::CopyBufferToTexture
        | ExtCode::CopyTextureToBuffer
        | ExtCode::CopyTextureToTexture
        | ExtCode::DownsampleView
        | ExtCode::FenceSync
        | ExtCode::SignalEvent
        | ExtCode::WaitSync
        | ExtCode::WaitEvent
        | ExtCode::ReportValue
        | ExtCode::ReportCounter
        | ExtCode::ResetCounter => true,
        ExtCode::State => matches!(
            StateKind::from_u8(arg as u8),
            Some(StateKind::Color | StateKind::ChannelMask | StateKind::DepthStencil)
        ),
        ExtCode::Setting => {
            arg == Setting::RenderEnable as u16 || arg == Setting::RenderEnableConditional as u16
        }
        ExtCode::SeparateTexture => arg % SEPARATE_SLOTS < 32 && arg / SEPARATE_SLOTS < 4,
        ExtCode::Scissor => arg == FIRST_SCISSOR,
        ExtCode::Program
        | ExtCode::VertexBuffer
        | ExtCode::UniformBuffer
        | ExtCode::StorageBuffer
        | ExtCode::Viewport
        | ExtCode::DepthRange
        | ExtCode::VertexState
        | ExtCode::SeparateSampler
        | ExtCode::Push
        | ExtCode::TexturePool
        | ExtCode::SamplerPool
        | ExtCode::TransformFeedbackBuffer
        | ExtCode::TransformFeedback
        | ExtCode::ViewportSwizzle => false,
    };
    Some((code, used))
}

#[cfg(test)]
#[inline]
pub(super) fn ext_affects_summary(op: u16, arg: u16) -> Option<bool> {
    ext_code_affects_summary(op, arg).map(|(_, used)| used)
}

impl Builder<'_> {
    #[inline]
    pub(super) fn apply_ext<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        x: Ext,
    ) {
        self.apply_ext_with(cx, handle_cache, x.code, x.arg, ExtPayload::Ext(&x));
    }

    #[inline]
    pub(super) fn apply_ext_raw<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        code: ExtCode,
        arg: u16,
        body: &[u8],
    ) {
        self.apply_ext_with(cx, handle_cache, code, arg, ExtPayload::Bytes(body));
    }

    fn apply_ext_with<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        code: ExtCode,
        arg: u16,
        words: ExtPayload<'_>,
    ) {
        match code {
            ExtCode::TargetView if usize::from(arg) <= MAX_COLOR => {
                self.needs.targets |= !self.sets.targets;
                self.save_targets();
                self.st.targets.views[usize::from(arg)] = TargetView::from_words([
                    words.word(0),
                    words.word(1),
                    words.word(2),
                    words.word(3),
                ]);
                self.blockers |= super::BLOCK_TARGETS;
                let rt_idx = self.stream.push_rt_set(self.st.targets);
                self.stream.cmds.push(Cmd::SetRenderTargets(rt_idx));
            }
            ExtCode::Draw => self.apply_draw(),
            ExtCode::Dispatch => self.apply_dispatch(),
            ExtCode::ClearColor => {
                let slot = (arg & 0xff) as u8;
                if usize::from(slot) < MAX_COLOR {
                    let partial = words.word(0) & 0xf != 0xf;
                    self.clear(cx, handle_cache, partial, Record::ClearColor { slot });
                }
            }
            ExtCode::ClearDepthStencil => {
                let keeps = ClearKeeps::of_masks(words.word(1) != 0, words.word(3));
                self.apply(cx, handle_cache, Record::ClearDepthStencil { keeps });
            }
            ExtCode::ClearBuffer | ExtCode::CopyBufferToBuffer => {
                self.blockers |= super::BLOCK_COPY;
                self.stream.cmds.push(Cmd::BufferCopy);
            }
            ExtCode::UpdateUniform => {
                self.apply(cx, handle_cache, Record::Copy { src: 0, dst: 0 });
            }
            ExtCode::ClearTexture | ExtCode::CopyBufferToTexture => {
                let dst = words.word64(0);
                self.apply(cx, handle_cache, Record::Copy { src: 0, dst });
            }
            ExtCode::CopyTextureToBuffer => {
                let src = words.word64(0);
                self.apply(cx, handle_cache, Record::Copy { src, dst: 0 });
            }
            ExtCode::CopyTextureToTexture => {
                let (src, dst) = (words.word64(0), words.word64(2));
                self.apply(cx, handle_cache, Record::Copy { src, dst });
            }
            ExtCode::DownsampleView => {
                let (src, dst) = (words.word64(0), words.word64(2));
                self.apply(cx, handle_cache, Record::Downsample { src, dst });
            }
            ExtCode::FenceSync => {
                self.mark(MarkOp::FenceSync {
                    sync: words.word64(0),
                });
                self.apply(cx, handle_cache, Record::Sync);
            }
            ExtCode::SignalEvent => {
                self.mark(MarkOp::SignalEvent {
                    event: words.word64(0),
                    mode: words.word(2),
                    value: words.word(5),
                });
                self.apply(cx, handle_cache, Record::Sync);
            }
            // A wait adds no command: it orders queues (the host holds the submit), and a command would cut the pass.
            ExtCode::WaitSync => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::WaitSync {
                    sync: words.word64(0),
                });
            }
            ExtCode::WaitEvent => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::WaitEvent {
                    event: words.word64(0),
                    mode: words.word(2),
                    value: words.word(3),
                });
            }
            ExtCode::ReportValue => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::ReportValue {
                    addr: words.word64(1),
                    value: words.word(0),
                });
            }
            ExtCode::ReportCounter => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::ReportCounter {
                    addr: words.word64(1),
                    kind: words.word(0),
                });
            }
            ExtCode::ResetCounter => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::ResetCounter {
                    kind: words.word(0),
                });
            }
            // A recording under a render condition is never an indirect command buffer: some of its draws may not run.
            ExtCode::Setting if arg == Setting::RenderEnable as u16 => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::RenderEnable(words.word(0) != 0));
            }
            ExtCode::Setting if arg == Setting::RenderEnableConditional as u16 => {
                self.blockers |= super::BLOCK_SYNC;
                self.mark(MarkOp::RenderIf {
                    mode: words.word(0),
                    addr: words.word64(1),
                });
            }
            // The pass analysis needs the textures a draw samples, not the table they come from. A separate texture
            // below 32 takes the combined slot of the same bank and number here. The analysis has 32 slots per bank,
            // so a separate texture from 32 on is not in it.
            ExtCode::SeparateTexture if arg % SEPARATE_SLOTS < 32 && arg / SEPARATE_SLOTS < 4 => {
                let slot = (arg / SEPARATE_SLOTS * 32 + arg % SEPARATE_SLOTS) as u8;
                self.apply_bind_texture(cx, handle_cache, slot, words.word64(0));
            }
            ExtCode::State => self.patch_state_arg(arg),
            ExtCode::Scissor if arg == FIRST_SCISSOR => self.scissor_words(cx, words),
            _ => {}
        }
    }

    /// Puts a mark before the next command.
    fn mark(&mut self, op: MarkOp) {
        let at = self.stream.cmds.len() as u32;
        self.stream.marks.push(Mark { at, op });
    }

    /// A clear that does not cover the whole target is a partial clear, whatever the scissor says.
    fn clear<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        partial: bool,
        rec: Record,
    ) {
        let full = self.st.scissor_full;
        if partial {
            self.st.scissor_full = false;
        }
        self.apply(cx, handle_cache, rec);
        self.st.scissor_full = full;
    }

    fn patch_state_arg(&mut self, arg: u16) {
        let patch = (arg >> 8) as u8;
        let Some(kind) = StateKind::from_u8(arg as u8) else {
            return;
        };
        if matches!(
            kind,
            StateKind::Blend | StateKind::Multisample | StateKind::Polygon
        ) {
            return;
        }
        self.needs.draw |= !self.sets.draw;
        self.save_draw();
        let d = &mut self.st.draw;
        match kind {
            StateKind::Color => d.blend = patch & 1 != 0,
            StateKind::ChannelMask => d.color_write = patch,
            StateKind::DepthStencil => {
                d.depth_test = patch & 1 != 0;
                d.depth_write = patch & 2 != 0;
                d.stencil_test = patch & 4 != 0;
            }
            StateKind::Blend | StateKind::Multisample | StateKind::Polygon => {}
        }
    }

    /// The scissor covers the target when it starts at or before the origin and reaches the far edges. Without a
    /// target the answer is no.
    fn scissor_words<M: GuestMem>(&mut self, cx: &Ctx<M>, words: ExtPayload<'_>) {
        self.needs.targets |= !self.sets.targets;
        let t = &self.st.targets;
        let target = t
            .color
            .iter()
            .enumerate()
            .find_map(|(slot, id)| id.map(|id| (slot, id)))
            .or(t.depth.map(|id| (MAX_COLOR, id)));
        let dims = target.and_then(|(slot, id)| {
            cx.table.get(id).ok().map(|r| {
                let (w, h, _) = r.desc.level_extent(t.views[slot].level());
                (w, h)
            })
        });
        let (x0, y0) = (words.word(0) as i32, words.word(1) as i32);
        let (w, h) = (words.word(2) as i32, words.word(3) as i32);
        let full = dims.is_some_and(|(tw, th)| {
            x0 <= 0 && y0 <= 0 && i64::from(w) >= i64::from(tw) && i64::from(h) >= i64::from(th)
        });
        self.save_scissor();
        self.st.scissor_full = full;
    }
}

#[cfg(test)]
mod tests {
    use super::super::cache::DecodeScratch;
    use super::*;
    use crate::decode::{Ctx, State};
    use crate::descriptors::Descriptors;
    use crate::ext::FIRST_EXT_OP;
    use crate::mem::VecMem;
    use crate::record::RecordChunk;
    use crate::resource::ResourceTable;

    #[test]
    fn ext_affects_summary_rejects_unknown_and_agrees_with_apply_ext() {
        assert_eq!(ext_affects_summary(FIRST_EXT_OP - 1, 0), None);
        assert_eq!(ext_affects_summary(u16::MAX, 0), None);

        let (mem, table, desc) = (
            VecMem::new(0x1000, 256),
            ResourceTable::new(),
            Descriptors::default(),
        );
        let cx = Ctx {
            mem: &mem,
            table: &table,
            desc: &desc,
        };
        let mut scratch = DecodeScratch::default();
        let mut st = State::default();
        for &code in ExtCode::all() {
            for arg in [0u16, 1, 8, 9, 10, 31, 32, 128, 512] {
                let Some(affects) = ext_affects_summary(code as u16, arg) else {
                    panic!("missing ExtCode {code:?}");
                };
                if !affects {
                    let mut b = super::super::Builder {
                        st: &mut st,
                        undo: Default::default(),
                        needs: Default::default(),
                        sets: Default::default(),
                        stream: crate::frame::CmdStream::new(),
                        refs: Vec::new(),
                        children: Vec::new(),
                        blockers: 0,
                        draws: 0,
                        unresolved: 0,
                        tex_list: None,
                        img_list: None,
                        scratch: Vec::new(),
                        own_refs: false,
                        ns_apply: 0,
                        ns_splice: 0,
                        records: 0,
                        handle_gen: 1,
                        last_addr: (0, None),
                        has_deferred: false,
                    };
                    b.apply_ext(&cx, &mut scratch.handle_cache, Ext::new(code, arg));
                    b.apply_ext_raw(&cx, &mut scratch.handle_cache, code, arg, &[]);
                    assert!(
                        b.stream.cmds.is_empty()
                            && b.stream.marks.is_empty()
                            && b.blockers == 0
                            && b.draws == 0
                            && !b.own_refs
                            && !b.sets.targets
                            && !b.sets.scissor
                            && !b.sets.draw
                            && b.sets.tex == 0
                            && b.sets.img == 0,
                        "ext_affects_summary returned false for {code:?} arg={arg}, but apply_ext mutated state!"
                    );
                }
            }
        }
        // Keep RecordChunk referenced cleanly in decode tests.
        let _ = RecordChunk::new();
    }
}
