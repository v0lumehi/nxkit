//! The builder that turns the records of one recording into a summary.

use super::cache::HandleCache;
use super::{
    BLOCK_CLEAR, BLOCK_COMPUTE, BLOCK_COPY, BLOCK_SYNC, BLOCK_TARGETS, Ctx, MAX_BINDINGS, Needs,
    Ref, Sets, Slots, State, Summary, TAG_SHIFT, bound, texture_at, texture_of, watch_addr,
};
use crate::frame::{Cmd, CmdStream, DrawState, RtSet, Span};
use crate::mem::GuestMem;
use crate::record::{NO_HANDLE, Record, deferred_handle};
use crate::resource::TexId;

/// Original values of fields in [`State`] mutated by a single [`Builder`] decode, restored on completion or drop.
#[derive(Default)]
pub(super) struct StateUndo {
    pub(super) targets: Option<RtSet>,
    pub(super) scissor: Option<bool>,
    pub(super) draw: Option<DrawState>,
    pub(super) tex: Vec<(u8, Option<TexId>)>,
    pub(super) img: Vec<(u8, Option<TexId>)>,
}

impl StateUndo {
    pub(super) fn restore(&mut self, st: &mut State) {
        if let Some(t) = self.targets.take() {
            st.targets = t;
        }
        if let Some(f) = self.scissor.take() {
            st.scissor_full = f;
        }
        if let Some(d) = self.draw.take() {
            st.draw = d;
        }
        for (i, t) in self.tex.drain(..) {
            st.set_tex(i as usize, t);
        }
        for (i, t) in self.img.drain(..) {
            st.set_img(i as usize, t);
        }
    }
}

pub(super) struct Builder<'a> {
    pub(super) st: &'a mut State,
    pub(super) undo: StateUndo,
    pub(super) needs: Needs,
    pub(super) sets: Sets,
    pub(super) stream: CmdStream,
    pub(super) refs: Vec<Ref>,
    pub(super) children: Vec<u64>,
    pub(super) blockers: u8,
    pub(super) draws: u32,
    pub(super) unresolved: u32,
    pub(super) tex_list: Option<Span>,
    pub(super) img_list: Option<Span>,
    pub(super) scratch: Vec<TexId>,
    /// True when the recording itself resolved something, so that `refs` has entries of its own.
    pub(super) own_refs: bool,
    /// Time of the records and of the splices, for `NXKIT_DIAG=decodeprof`.
    pub(super) ns_apply: u64,
    pub(super) ns_splice: u64,
    pub(super) records: u64,
    /// Generation tag matching `DecodeScratch::handle_cache` entries created during this decode.
    pub(super) handle_gen: u32,
    /// Last non-zero address passed to [`Builder::addr`] and its resolved texture.
    pub(super) last_addr: (u64, Option<TexId>),
    /// True when any [`Ref::Deferred`] was pushed (directly or spliced from a child).
    pub(super) has_deferred: bool,
}

impl Drop for Builder<'_> {
    fn drop(&mut self) {
        self.undo.restore(self.st);
    }
}

/// The distinct textures of the slots that `live` marks, in slot order.
fn collect(live: u128, slots: &[Option<TexId>; MAX_BINDINGS], out: &mut Vec<TexId>) {
    out.clear();
    for (_, t) in bound(live, slots) {
        if !out.contains(&t) {
            out.push(t);
        }
    }
}

pub(super) fn delta_slots(mask: u128, slots: &[Option<TexId>; MAX_BINDINGS]) -> Slots {
    let mut out = Vec::with_capacity(mask.count_ones() as usize);
    let mut rest = mask;
    while rest != 0 {
        let i = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        out.push((i as u8, slots.get(i).copied().flatten()));
    }
    out
}

/// True for a handle of texture id 0. NVN reserves the first texture descriptors for itself, so a game never registers
/// a texture there, and binding such a handle binds no texture: it is an unbind, not a handle that failed to resolve.
pub(super) fn null_handle(h: u64) -> bool {
    h & u64::from(crate::descriptors::MAX_TEXTURE_ID) == 0
}

impl Builder<'_> {
    #[inline]
    pub(super) fn save_targets(&mut self) {
        if !self.sets.targets {
            self.undo.targets = Some(self.st.targets);
            self.sets.targets = true;
        }
    }

    #[inline]
    pub(super) fn save_scissor(&mut self) {
        if !self.sets.scissor {
            self.undo.scissor = Some(self.st.scissor_full);
            self.sets.scissor = true;
        }
    }

    #[inline]
    pub(super) fn save_draw(&mut self) {
        if !self.sets.draw {
            self.undo.draw = Some(self.st.draw);
            self.sets.draw = true;
        }
    }

    #[inline]
    pub(super) fn set_tex_slot(&mut self, slot: usize, val: Option<TexId>) {
        let bit = 1u128 << slot;
        if self.sets.tex & bit == 0 {
            self.undo.tex.push((slot as u8, self.st.tex[slot]));
            self.sets.tex |= bit;
        }
        if self.st.tex[slot] != val {
            self.st.set_tex(slot, val);
            self.tex_list = None;
        }
    }

    #[inline]
    pub(super) fn set_img_slot(&mut self, slot: usize, val: Option<TexId>) {
        let bit = 1u128 << slot;
        if self.sets.img & bit == 0 {
            self.undo.img.push((slot as u8, self.st.img[slot]));
            self.sets.img |= bit;
        }
        if self.st.img[slot] != val {
            self.st.set_img(slot, val);
            self.img_list = None;
        }
    }

    /// Counts a reference that names no texture, and keeps it as an example of `decode.unresolved`.
    fn unresolved(&mut self, what: std::fmt::Arguments<'_>) {
        self.unresolved += 1;
        crate::diag::example(crate::diag::Reason::DecodeUnresolved, what);
    }

    fn addr<M: GuestMem>(&mut self, cx: &Ctx<M>, a: u64) -> Option<TexId> {
        if a == 0 {
            return None;
        }
        if self.last_addr.0 == a {
            return self.last_addr.1;
        }
        let t = texture_at(cx.table, a);
        if watch_addr().is_some_and(|w| w == a & ((1 << TAG_SHIFT) - 1)) {
            static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if crate::diag::first(&SHOWN, 30) {
                eprintln!("DIAG watch addr word {a:#x} -> {t:?}");
            }
        }
        self.refs.push(Ref::Addr(a, t));
        self.own_refs = true;
        self.last_addr = (a, t);
        t
    }

    fn handle<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        h: u64,
    ) -> Option<TexId> {
        if h == NO_HANDLE {
            return None;
        }
        let slot = ((h.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 58) as usize;
        let entry = &handle_cache[slot];
        if entry.2 == self.handle_gen && entry.0 == h {
            let t = entry.1;
            if t.is_none() && !null_handle(h) {
                self.unresolved += 1;
            }
            return t;
        }
        let t = texture_of(cx.desc, h);
        if t.is_none() && !null_handle(h) {
            self.unresolved(format_args!("texture handle {h:#x}"));
        }
        self.refs.push(Ref::Handle(h, t));
        self.own_refs = true;
        handle_cache[slot] = (h, t, self.handle_gen);
        t
    }

    fn need_draw_state(&mut self) {
        self.needs.draw |= !self.sets.draw;
        self.needs.targets |= !self.sets.targets;
        self.needs.tex |= !self.sets.tex;
    }

    fn reads(&mut self) -> Span {
        if let Some(s) = self.tex_list {
            return s;
        }
        collect(self.st.tex_live, &self.st.tex, &mut self.scratch);
        let s = self.stream.push_list(&self.scratch);
        self.tex_list = Some(s);
        s
    }

    fn writes(&mut self) -> Span {
        if let Some(s) = self.img_list {
            return s;
        }
        collect(self.st.img_live, &self.st.img, &mut self.scratch);
        let s = self.stream.push_list(&self.scratch);
        self.img_list = Some(s);
        s
    }

    #[inline]
    pub(super) fn apply_bind_texture<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        slot: u8,
        handle: u64,
    ) {
        let t = self.handle(cx, handle_cache, handle);
        self.set_tex_slot(usize::from(slot), t);
    }

    #[inline]
    pub(super) fn apply_draw(&mut self) {
        self.need_draw_state();
        let reads = self.reads();
        self.draws += 1;
        self.stream.cmds.push(Cmd::Draw {
            state: self.st.draw,
            reads,
        });
    }

    #[inline]
    pub(super) fn apply_dispatch(&mut self) {
        self.needs.tex |= !self.sets.tex;
        self.needs.img |= !self.sets.img;
        self.blockers |= BLOCK_COMPUTE;
        let (reads, writes) = (self.reads(), self.writes());
        self.stream.cmds.push(Cmd::Dispatch { reads, writes });
    }

    pub(super) fn apply<M: GuestMem>(
        &mut self,
        cx: &Ctx<M>,
        handle_cache: &mut HandleCache,
        rec: Record,
    ) {
        match rec {
            Record::SetTargets { color, depth } => {
                let mut set = RtSet::default();
                for (slot, a) in set.color.iter_mut().zip(color) {
                    *slot = self.addr(cx, a);
                }
                set.depth = self.addr(cx, depth);
                self.save_targets();
                self.st.targets = set;
                self.blockers |= BLOCK_TARGETS;
                let rt_idx = self.stream.push_rt_set(set);
                self.stream.cmds.push(Cmd::SetRenderTargets(rt_idx));
            }
            Record::SetScissor { full } => {
                self.save_scissor();
                self.st.scissor_full = full;
            }
            Record::ClearColor { slot } => {
                self.needs.scissor |= !self.sets.scissor;
                self.needs.targets |= !self.sets.targets;
                self.blockers |= BLOCK_CLEAR;
                let full = self.st.scissor_full;
                self.stream.cmds.push(Cmd::ClearColor { slot, full });
            }
            Record::ClearDepthStencil { keeps } => {
                self.needs.scissor |= !self.sets.scissor;
                self.needs.targets |= !self.sets.targets;
                self.blockers |= BLOCK_CLEAR;
                let full = self.st.scissor_full;
                self.stream
                    .cmds
                    .push(Cmd::ClearDepthStencil { full, keeps });
            }
            Record::Discard { color, depth } => {
                self.needs.targets |= !self.sets.targets;
                self.blockers |= BLOCK_CLEAR;
                self.stream.cmds.push(Cmd::Discard { color, depth });
            }
            Record::BindState(s) => {
                self.save_draw();
                self.st.draw = s;
            }
            Record::BindTexture { slot, handle } => {
                self.apply_bind_texture(cx, handle_cache, slot, handle);
            }
            Record::BindTexturesDeferred {
                first,
                count,
                src,
                tex_base,
                samp_base,
            } => {
                for k in 0..count {
                    let slot = usize::from(first) + usize::from(k);
                    let Some(at) = self.st.tex.get(slot).map(|_| src + 8 * u64::from(k)) else {
                        break;
                    };
                    let (raw, handle) = match deferred_handle(cx.mem, src, k, tex_base, samp_base) {
                        Ok((_, raw, h)) => (raw, h),
                        Err(_) => {
                            self.unresolved(format_args!(
                                "deferred handle at {at:#x} is unreadable"
                            ));
                            (0, NO_HANDLE)
                        }
                    };
                    self.refs.push(Ref::Deferred(at, raw));
                    self.own_refs = true;
                    self.has_deferred = true;
                    let t = self.handle(cx, handle_cache, handle);
                    self.set_tex_slot(slot, t);
                }
            }
            Record::BindImage { slot, handle } => {
                let t = self.handle(cx, handle_cache, handle);
                self.set_img_slot(usize::from(slot), t);
            }
            Record::Draw => self.apply_draw(),
            Record::Dispatch => self.apply_dispatch(),
            Record::Copy { src, dst } => {
                let (src, dst) = (self.addr(cx, src), self.addr(cx, dst));
                self.blockers |= BLOCK_COPY;
                self.stream.cmds.push(Cmd::Copy { src, dst });
            }
            Record::Downsample { src, dst } => {
                self.blockers |= BLOCK_COPY;
                match (self.addr(cx, src), self.addr(cx, dst)) {
                    (Some(src), Some(dst)) => self.stream.cmds.push(Cmd::Downsample { src, dst }),
                    // The walker of the encoder gives one detail entry for every downsample record. A copy
                    // without textures keeps the count of copy commands equal to that of the entries.
                    _ => {
                        self.unresolved(format_args!("downsample {src:#x} -> {dst:#x}"));
                        self.stream.cmds.push(Cmd::Copy {
                            src: None,
                            dst: None,
                        });
                    }
                }
            }
            Record::Barrier(bits) => {
                self.blockers |= BLOCK_SYNC;
                self.stream.cmds.push(Cmd::Barrier(bits));
            }
            Record::Sync => {
                self.blockers |= BLOCK_SYNC;
                self.stream.cmds.push(Cmd::Sync);
            }
            Record::Present(a) | Record::CpuRead(a) => {
                self.blockers |= BLOCK_SYNC;
                match self.addr(cx, a) {
                    Some(t) if matches!(rec, Record::Present(_)) => {
                        self.stream.cmds.push(Cmd::Present(t))
                    }
                    Some(t) => self.stream.cmds.push(Cmd::CpuRead(t)),
                    None => self.unresolved(format_args!("present or CPU read of {a:#x}")),
                }
            }
            Record::Ext(x) => self.apply_ext(cx, handle_cache, x),
            Record::End | Record::Jump(_) | Record::Call(_) => {}
        }
    }

    pub(super) fn splice(&mut self, handle: u64, c: &Summary) {
        let clock = crate::prof::Clock::start();
        self.splice_in(handle, c);
        self.ns_splice += clock.ns();
    }

    fn splice_in(&mut self, handle: u64, c: &Summary) {
        let (n, s) = (&c.needs, &self.sets);
        self.needs.targets |= n.targets && !s.targets;
        self.needs.scissor |= n.scissor && !s.scissor;
        self.needs.draw |= n.draw && !s.draw;
        self.needs.tex |= n.tex & !s.tex;
        self.needs.img |= n.img & !s.img;
        self.stream.splice(&c.stream);
        self.refs.extend_from_slice(&c.refs);
        self.has_deferred |= !c.deferred.is_empty();
        self.children.push(handle);
        self.blockers |= c.blockers;
        self.draws += c.draws;
        self.unresolved += c.unresolved;
        let d = &c.delta;
        if let Some(t) = d.targets {
            self.save_targets();
            self.st.targets = t;
        }
        if let Some(f) = d.scissor {
            self.save_scissor();
            self.st.scissor_full = f;
        }
        if let Some(s) = d.draw {
            self.save_draw();
            self.st.draw = s;
        }
        for &(i, t) in &d.tex {
            self.set_tex_slot(i as usize, t);
        }
        for &(i, t) in &d.img {
            self.set_img_slot(i as usize, t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_handle_of_texture_id_zero_is_an_unbind() {
        assert!(null_handle(0));
        // The sampler id sits above the texture id. A sampler alone still binds no texture.
        assert!(null_handle(5 << 20));
        assert!(!null_handle(1));
        assert!(!null_handle(0x1930_0385));
    }

    #[test]
    fn key_hash_value_matches_hash_of() {
        let mut st = State::default();
        st.set_tex(3, Some(TexId(7)));
        st.set_tex(95, Some(TexId(42)));
        st.set_img(12, Some(TexId(9)));
        let needs = Needs {
            targets: true,
            scissor: true,
            draw: true,
            tex: (1u128 << 3) | (1u128 << 95) | (1u128 << 4),
            img: (1u128 << 12) | (1u128 << 1),
        };
        let key = super::super::Key::of(&needs, &st);
        assert_eq!(key.hash_value(), super::super::Key::hash_of(&needs, &st));
        assert!(key.matches(&needs, &st));
        // Mutating an unused slot does not break match, mutating a needed live slot breaks match.
        st.set_tex(0, Some(TexId(1)));
        assert!(key.matches(&needs, &st));
        st.set_tex(95, Some(TexId(43)));
        assert!(!key.matches(&needs, &st));
    }

    #[test]
    fn summary_in_place_matches_clone_and_restores_state_including_on_error() {
        use super::super::{summary, summary_in_place};
        use crate::cache::RecCache;
        use crate::descriptors::Descriptors;
        use crate::ext::{Ext, ExtCode, StateKind};
        use crate::layout::{Target, TextureDesc};
        use crate::mem::VecMem;
        use crate::record::Record;
        use crate::resource::ResourceTable;
        use crate::space::GpuAddr;

        let mut mem = VecMem::new(0x1000, 0x2000);
        let mut table = ResourceTable::new();
        let td = TextureDesc {
            target: Target::D2,
            format: 0x25,
            flags: 0,
            samples: 0,
            width: 64,
            height: 64,
            depth: 1,
            levels: 1,
            stride: 0,
            packaged_block: None,
        };
        let t0 = table.create(td, GpuAddr::new(0x10_0000).unwrap()).unwrap();
        let t1 = table.create(td, GpuAddr::new(0x20_0000).unwrap()).unwrap();
        let t2 = table.create(td, GpuAddr::new(0x30_0000).unwrap()).unwrap();
        let mut desc = Descriptors::new();
        desc.add_texture_pool(0, 16, GpuAddr::new(0x40_0000).unwrap())
            .unwrap();
        desc.register_texture(&table, 1, t1, Default::default())
            .unwrap();
        desc.register_texture(&table, 2, t2, Default::default())
            .unwrap();

        let write_recs = |mem: &mut VecMem, mut at: u64, recs: &[Record]| -> u64 {
            for r in recs {
                let enc = r.encode().unwrap();
                mem.write(at, enc.as_bytes()).unwrap();
                at += u64::from(enc.len());
            }
            at
        };
        let tex_rec = |slot, id| Record::BindTexture {
            slot,
            handle: Descriptors::handle(id, 0),
        };

        // Child subroutine at 0x1800: mutates target, tex, img, draw state.
        let child = 0x1800u64;
        let img_rec = Record::BindImage {
            slot: 1,
            handle: Descriptors::handle(1, 0),
        };
        let st_rec = Record::Ext(Ext::new(ExtCode::State, StateKind::Color as u16 | (1 << 8)));
        write_recs(
            &mut mem,
            child,
            &[tex_rec(3, 2), img_rec, st_rec, Record::Draw, Record::End],
        );

        // Parent at 0x1000: sets targets + view, calls child, draws, ends.
        let parent = 0x1000u64;
        let mut color = [0u64; crate::frame::MAX_COLOR];
        color[0] = super::super::tag_address(0x10_0000, t0);
        let view_rec = Record::Ext(Ext::new(ExtCode::TargetView, 0).u32(1).u32(1).u32(0).u32(1));
        write_recs(
            &mut mem,
            parent,
            &[
                Record::SetTargets { color, depth: 0 },
                view_rec,
                tex_rec(3, 1),
                Record::Call(child),
                Record::Draw,
                Record::End,
            ],
        );

        // Broken recording that mutates state before hitting invalid command at 0x1c00 must still restore state.
        let bad = 0x1c00u64;
        let ds = crate::frame::DrawState {
            blend: true,
            ..Default::default()
        };
        let p = write_recs(
            &mut mem,
            bad,
            &[
                Record::SetScissor { full: true },
                tex_rec(5, 2),
                Record::BindState(ds),
            ],
        );
        mem.write(p, &[0xff, 0xff, 0, 0, 8, 0, 0, 0]).unwrap();

        let mut base_state = State::default();
        base_state.set_tex(0, Some(t0));
        base_state.set_tex(3, Some(t0));
        base_state.scissor_full = false;
        let expected_before = base_state.clone();

        let cx = Ctx {
            mem: &mem,
            table: &table,
            desc: &desc,
        };
        let mut c1 = RecCache::new();
        let i1 = summary(&mut c1, &cx, parent, &base_state, 0).unwrap();
        let s1 = c1.entry(parent, i1).unwrap();

        let mut c2 = RecCache::new();
        let i2 = summary_in_place(&mut c2, &cx, parent, &mut base_state, 0).unwrap();
        assert_eq!(base_state, expected_before, "state restored after decode");
        let s2 = c2.entry(parent, i2).unwrap();
        assert_eq!(s1.stream.cmds, s2.stream.cmds);
        assert_eq!(s1.needs, s2.needs);
        assert_eq!(s1.delta, s2.delta);
        assert_eq!(s1.key, s2.key);
        assert_eq!(s1.refs, s2.refs);

        assert!(summary_in_place(&mut c2, &cx, bad, &mut base_state, 0).is_err());
        assert_eq!(base_state, expected_before, "state restored on error");
    }
}
