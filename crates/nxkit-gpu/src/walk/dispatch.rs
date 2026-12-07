use std::sync::Arc;

use nxkit_nvn::mem::GuestMem;
use nxkit_nvn::record::{Record, deferred_handle};

use super::{
    COMPUTE, ClearDetail, CopyDetail, DispatchDetail, MAX_CALL_DEPTH, MAX_COLOR, MAX_RECORDS,
    State, TEXTURE_SLOTS, Walker, empty_draw, images, programs, samplers, sbufs, textures,
};
use crate::detail::Stage;

impl Walker {
    /// Walks the recording at `handle`.
    pub(super) fn run<M: GuestMem>(
        &mut self,
        mem: &mut M,
        st: &mut State,
        handle: u64,
        depth: u32,
    ) {
        if depth <= MAX_CALL_DEPTH {
            self.walk_records(mem, st, handle, depth);
        }
    }

    /// Reads the records from `handle` to the end, and follows jumps and calls.
    pub(super) fn walk_records<M: GuestMem>(
        &mut self,
        mem: &mut M,
        st: &mut State,
        handle: u64,
        depth: u32,
    ) {
        let mut reader = nxkit_nvn::record::RecordChunk::new();
        let mut pos = handle;
        for _ in 0..MAX_RECORDS {
            if self.prewalking && self.prewalk_aborted {
                return;
            }
            if let Some(stop) = &self.stop {
                let d = depth as usize;
                self.at.truncate(d);
                self.at.push(pos);
                if *stop == self.at {
                    self.stopped = true;
                    return;
                }
            }
            let t = self.prof.start();
            let read = reader.read(&*mem, pos);
            self.prof.lap(&self.prof.read_ns, t);
            let Ok((rec, size)) = read else {
                self.note_prewalk_span(pos, pos + 8);
                return;
            };
            let end = pos + u64::from(size);
            self.note_prewalk_span(pos, end);
            self.counters.records += 1;
            match rec {
                Record::End => return,
                Record::Jump(to) => {
                    pos = to;
                    continue;
                }
                Record::Call(h) => {
                    self.run(mem, st, h, depth + 1);
                    reader.invalidate();
                    if self.stopped || (self.prewalking && self.prewalk_aborted) {
                        return;
                    }
                }
                Record::Ext(x) => {
                    let t = self.prof.start();
                    self.ext(mem, st, &x);
                    self.prof.lap(&self.prof.apply_ns, t);
                    if x.code == nxkit_nvn::ext::ExtCode::UpdateUniform {
                        reader.invalidate();
                    }
                    if self.prewalking && self.prewalk_aborted {
                        return;
                    }
                }
                other => {
                    let t = self.prof.start();
                    self.apply(mem, st, other);
                    self.prof.lap(&self.prof.apply_ns, t);
                }
            }
            pos += u64::from(size);
        }
    }

    pub(in crate::walk) fn apply<M: GuestMem>(&mut self, mem: &mut M, st: &mut State, rec: Record) {
        match rec {
            Record::ClearColor { slot } if slot < MAX_COLOR => {
                self.out.clears.push(ClearDetail::default())
            }
            Record::ClearDepthStencil { .. } => self.out.clears.push(ClearDetail {
                depth: 1.0,
                ..ClearDetail::default()
            }),
            Record::BindTexture { slot, handle } => {
                if usize::from(slot) < TEXTURE_SLOTS {
                    st.set_texture(usize::from(slot), handle);
                }
            }
            Record::BindImage { slot, handle } => {
                if usize::from(slot) < TEXTURE_SLOTS {
                    st.set_image(usize::from(slot), handle);
                }
            }
            Record::BindTexturesDeferred {
                first,
                count,
                src,
                tex_base,
                samp_base,
            } => {
                for k in 0..count {
                    let handle = deferred_handle(&*mem, src, k, tex_base, samp_base)
                        .map_or(0, |(_, _, h)| h);
                    let slot = usize::from(first) + usize::from(k);
                    if slot < TEXTURE_SLOTS {
                        st.set_texture(slot, handle);
                    }
                }
            }
            Record::Copy { .. } | Record::Downsample { .. } => {
                self.out.copies.push(CopyDetail::default())
            }
            Record::Draw => self.out.push_draw(Arc::new(empty_draw())),
            Record::Dispatch => {
                let d = self.dispatch(&*mem, st, ([0; 3], None));
                self.out.push_dispatch(d);
            }
            Record::Ext(x) => self.ext(mem, st, &x),
            _ => {}
        }
    }

    pub(super) fn dispatch<M: GuestMem>(
        &mut self,
        mem: &M,
        st: &State,
        (groups, indirect): ([u32; 3], Option<u64>),
    ) -> DispatchDetail {
        let program = self
            .programs
            .find(st.program[COMPUTE], programs::Kind::Compute)
            .map_or_else(String::new, |k| k.to_string());
        let images = images(st, 2, Stage::Compute);
        DispatchDetail {
            program,
            push: st.push[1].clone(),
            groups,
            indirect,
            ubos: self.ubos(mem, st, 2, Stage::Compute),
            sbufs: sbufs(st, 2, Stage::Compute),
            textures: textures(st, 2, Stage::Compute),
            samplers: samplers(st, 2, Stage::Compute),
            images,
        }
    }
}
