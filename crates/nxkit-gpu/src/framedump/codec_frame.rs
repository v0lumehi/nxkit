//! Binary encoder and decoder helpers for [`Frame`], [`PassPlan`], and [`Snapshot`].

use nxkit_nvn::counters::{CounterWrite, FrameCounters};
use nxkit_nvn::frame::{
    ClearKeeps, Cmd, CondOperand, DrawState, Frame, GpuCond, GpuCondRange, RtSet, Span, TargetView,
};
use nxkit_nvn::passes::{
    AttachmentPlan, Boundary, BoundaryCounts, LoadAction, Pass, PassKind, PassPlan, PassStats,
    Slot, StoreAction,
};
use nxkit_nvn::resource::TexId;

use super::codec::{Reader, Writer};

fn clear_keeps_to_u8(k: ClearKeeps) -> u8 {
    match k {
        ClearKeeps::Nothing => 0,
        ClearKeeps::Depth => 1,
        ClearKeeps::Stencil => 2,
        ClearKeeps::Both => 3,
    }
}

fn clear_keeps_from_u8(v: u8) -> Result<ClearKeeps, String> {
    Ok(match v {
        0 => ClearKeeps::Nothing,
        1 => ClearKeeps::Depth,
        2 => ClearKeeps::Stencil,
        3 => ClearKeeps::Both,
        _ => return Err(format!("invalid ClearKeeps {v}")),
    })
}

fn write_cmd(w: &mut Writer, c: &Cmd, rt_sets: &[RtSet]) {
    match *c {
        Cmd::SetRenderTargets(idx) => {
            let rt = &rt_sets[idx as usize];
            w.u8(0);
            for slot in &rt.color {
                w.opt(slot.as_ref(), |w, id| w.u32(id.0));
            }
            w.opt(rt.depth.as_ref(), |w, id| w.u32(id.0));
            for v in &rt.views {
                w.u32(v.raw());
            }
        }
        Cmd::ClearColor { slot, full } => {
            w.u8(1);
            w.u8(slot);
            w.bool(full);
        }
        Cmd::ClearDepthStencil { full, keeps } => {
            w.u8(2);
            w.bool(full);
            w.u8(clear_keeps_to_u8(keeps));
        }
        Cmd::Discard { color, depth } => {
            w.u8(3);
            w.u8(color);
            w.bool(depth);
        }
        Cmd::Draw { state, reads } => {
            w.u8(4);
            w.u8(state.color_write);
            w.bool(state.blend);
            w.bool(state.depth_test);
            w.bool(state.depth_write);
            w.bool(state.stencil_test);
            w.u32(reads.start);
            w.u32(reads.len);
        }
        Cmd::Dispatch { reads, writes } => {
            w.u8(5);
            w.u32(reads.start);
            w.u32(reads.len);
            w.u32(writes.start);
            w.u32(writes.len);
        }
        Cmd::Copy { src, dst } => {
            w.u8(6);
            w.opt(src.as_ref(), |w, id| w.u32(id.0));
            w.opt(dst.as_ref(), |w, id| w.u32(id.0));
        }
        Cmd::BufferCopy => w.u8(7),
        Cmd::Downsample { src, dst } => {
            w.u8(8);
            w.u32(src.0);
            w.u32(dst.0);
        }
        Cmd::Barrier(bits) => {
            w.u8(9);
            w.u32(bits);
        }
        Cmd::Sync => w.u8(10),
        Cmd::Present(id) => {
            w.u8(11);
            w.u32(id.0);
        }
        Cmd::CpuRead(id) => {
            w.u8(12);
            w.u32(id.0);
        }
    }
}

fn read_cmd(r: &mut Reader<'_>, rt_sets: &mut Vec<RtSet>) -> Result<Cmd, String> {
    match r.u8()? {
        0 => {
            let mut color = [None; 8];
            for slot in &mut color {
                *slot = r.opt(|r| Ok(TexId(r.u32()?)))?;
            }
            let depth = r.opt(|r| Ok(TexId(r.u32()?)))?;
            let mut views = [TargetView::default(); 9];
            for v in &mut views {
                *v = TargetView::from_raw(r.u32()?);
            }
            let idx = rt_sets.len() as u32;
            rt_sets.push(RtSet {
                color,
                depth,
                views,
            });
            Ok(Cmd::SetRenderTargets(idx))
        }
        1 => Ok(Cmd::ClearColor {
            slot: r.u8()?,
            full: r.bool()?,
        }),
        2 => Ok(Cmd::ClearDepthStencil {
            full: r.bool()?,
            keeps: clear_keeps_from_u8(r.u8()?)?,
        }),
        3 => Ok(Cmd::Discard {
            color: r.u8()?,
            depth: r.bool()?,
        }),
        4 => Ok(Cmd::Draw {
            state: DrawState {
                color_write: r.u8()?,
                blend: r.bool()?,
                depth_test: r.bool()?,
                depth_write: r.bool()?,
                stencil_test: r.bool()?,
            },
            reads: Span {
                start: r.u32()?,
                len: r.u32()?,
            },
        }),
        5 => Ok(Cmd::Dispatch {
            reads: Span {
                start: r.u32()?,
                len: r.u32()?,
            },
            writes: Span {
                start: r.u32()?,
                len: r.u32()?,
            },
        }),
        6 => Ok(Cmd::Copy {
            src: r.opt(|r| Ok(TexId(r.u32()?)))?,
            dst: r.opt(|r| Ok(TexId(r.u32()?)))?,
        }),
        7 => Ok(Cmd::BufferCopy),
        8 => Ok(Cmd::Downsample {
            src: TexId(r.u32()?),
            dst: TexId(r.u32()?),
        }),
        9 => Ok(Cmd::Barrier(r.u32()?)),
        10 => Ok(Cmd::Sync),
        11 => Ok(Cmd::Present(TexId(r.u32()?))),
        12 => Ok(Cmd::CpuRead(TexId(r.u32()?))),
        x => Err(format!("invalid Cmd code {x}")),
    }
}

pub(super) fn write_frame(w: &mut Writer, f: &Frame) {
    w.vec(&f.cmds, |w, c| write_cmd(w, c, &f.rt_sets));
    w.vec(&f.lists, |w, id| w.u32(id.0));
    w.vec(&f.disabled, |w, r| {
        w.u32(r.start);
        w.u32(r.end);
    });
    w.vec(&f.counters.ranges, |w, (r, slot)| {
        w.u32(r.start);
        w.u32(r.end);
        w.u32(*slot);
    });
    w.u32(f.counters.slots);
    w.vec(&f.counters.sums, |w, s| w.u32(*s));
    w.vec(&f.counters.writes, |w, cw| {
        w.u64(cw.addr);
        w.u32(cw.kind);
        w.u64(cw.seq);
        w.u64(cw.place.0 as u64);
        w.u32(cw.place.1);
        w.u32(cw.sums.start);
        w.u32(cw.sums.end);
    });
    w.vec(&f.counters.drawn, |w, b| w.bool(*b));
    w.vec(&f.gpu_conds, |w, gc| {
        w.u32(gc.cmds.start);
        w.u32(gc.cmds.end);
        w.u32(gc.cond.mode);
        for op in [gc.cond.a, gc.cond.b] {
            match op {
                CondOperand::Const(v) => {
                    w.u8(0);
                    w.u64(v);
                }
                CondOperand::SameFrameWrite(i) => {
                    w.u8(1);
                    w.u32(i);
                }
            }
        }
    });
}

pub(super) fn read_frame(r: &mut Reader<'_>) -> Result<Frame, String> {
    let mut rt_sets = Vec::new();
    let cmds = r.vec(|r| read_cmd(r, &mut rt_sets))?;
    let lists = r.vec(|r| Ok(TexId(r.u32()?)))?;
    let disabled = r.vec(|r| Ok(r.u32()?..r.u32()?))?;
    let ranges = r.vec(|r| Ok((r.u32()?..r.u32()?, r.u32()?)))?;
    let slots = r.u32()?;
    let sums = r.vec(|r| r.u32())?;
    let writes = r.vec(|r| {
        Ok(CounterWrite {
            addr: r.u64()?,
            kind: r.u32()?,
            seq: r.u64()?,
            place: (r.u64()? as usize, r.u32()?),
            sums: r.u32()?..r.u32()?,
        })
    })?;
    let drawn = r.vec(|r| r.bool())?;
    let read_op = |r: &mut Reader<'_>| match r.u8()? {
        0 => Ok(CondOperand::Const(r.u64()?)),
        1 => Ok(CondOperand::SameFrameWrite(r.u32()?)),
        x => Err(format!("invalid CondOperand {x}")),
    };
    let gpu_conds = r.vec(|r| {
        Ok(GpuCondRange {
            cmds: r.u32()?..r.u32()?,
            cond: GpuCond {
                mode: r.u32()?,
                a: read_op(r)?,
                b: read_op(r)?,
            },
        })
    })?;
    Ok(Frame {
        cmds,
        lists,
        rt_sets,
        disabled,
        counters: FrameCounters {
            ranges,
            slots,
            sums,
            writes,
            landed: None,
            drawn,
        },
        gates: Vec::new(),
        gpu_conds,
    })
}

pub(super) fn write_plan(w: &mut Writer, p: &PassPlan) {
    w.vec(&p.passes, |w, pass| {
        w.u8(match pass.kind {
            PassKind::Render => 0,
            PassKind::Compute => 1,
            PassKind::Copy => 2,
            PassKind::Sync => 3,
            PassKind::Present => 4,
            PassKind::CpuRead => 5,
        });
        match pass.begin {
            Boundary::Start => w.u8(0),
            Boundary::Targets => w.u8(1),
            Boundary::Barrier(b) => {
                w.u8(2);
                w.u32(b);
            }
            Boundary::Foreign => w.u8(3),
            Boundary::FullClear => w.u8(4),
        }
        w.u32(pass.cmds.start);
        w.u32(pass.cmds.end);
        w.u64(pass.attachments.start as u64);
        w.u64(pass.attachments.end as u64);
        let rr = pass.read_range();
        w.u64(rr.start as u64);
        w.u64(rr.end as u64);
        let wr = pass.write_range();
        w.u64(wr.start as u64);
        w.u64(wr.end as u64);
    });
    w.vec(&p.attachments, |w, a| {
        w.u32(a.tex.0);
        match a.slot {
            Slot::Color(c) => {
                w.u8(0);
                w.u8(c);
            }
            Slot::Depth => w.u8(1),
        }
        w.u32(a.view.raw());
        w.u64(a.bytes);
        w.u8(match a.load {
            LoadAction::Load => 0,
            LoadAction::Clear => 1,
            LoadAction::DontCare => 2,
        });
        w.u8(match a.store {
            StoreAction::Store => 0,
            StoreAction::DontCare => 1,
        });
        w.bool(a.memoryless);
        w.bool(a.store_assumed);
        w.u8(clear_keeps_to_u8(a.clear_keeps));
        w.u8(a.flags_byte());
    });
    w.vec(p.all_reads(), |w, id| w.u32(id.0));
    w.vec(p.all_writes(), |w, id| w.u32(id.0));
}

pub(super) fn read_plan(r: &mut Reader<'_>) -> Result<PassPlan, String> {
    let passes = r.vec(|r| {
        let kind = match r.u8()? {
            0 => PassKind::Render,
            1 => PassKind::Compute,
            2 => PassKind::Copy,
            3 => PassKind::Sync,
            4 => PassKind::Present,
            5 => PassKind::CpuRead,
            x => return Err(format!("invalid PassKind {x}")),
        };
        let begin = match r.u8()? {
            0 => Boundary::Start,
            1 => Boundary::Targets,
            2 => Boundary::Barrier(r.u32()?),
            3 => Boundary::Foreign,
            4 => Boundary::FullClear,
            x => return Err(format!("invalid Boundary {x}")),
        };
        Ok(Pass::from_parts(
            kind,
            begin,
            r.u32()?..r.u32()?,
            (r.u64()? as usize)..(r.u64()? as usize),
            (r.u64()? as usize)..(r.u64()? as usize),
            (r.u64()? as usize)..(r.u64()? as usize),
        ))
    })?;
    let attachments = r.vec(|r| {
        let tex = TexId(r.u32()?);
        let slot = match r.u8()? {
            0 => Slot::Color(r.u8()?),
            1 => Slot::Depth,
            x => return Err(format!("invalid Slot {x}")),
        };
        let view = TargetView::from_raw(r.u32()?);
        let bytes = r.u64()?;
        let load = match r.u8()? {
            0 => LoadAction::Load,
            1 => LoadAction::Clear,
            2 => LoadAction::DontCare,
            x => return Err(format!("invalid LoadAction {x}")),
        };
        let store = match r.u8()? {
            0 => StoreAction::Store,
            1 => StoreAction::DontCare,
            x => return Err(format!("invalid StoreAction {x}")),
        };
        let memoryless = r.bool()?;
        let store_assumed = r.bool()?;
        let clear_keeps = clear_keeps_from_u8(r.u8()?)?;
        let flags = r.u8()?;
        Ok(AttachmentPlan::from_parts(
            tex,
            slot,
            view,
            bytes,
            load,
            store,
            memoryless,
            store_assumed,
            clear_keeps,
            flags,
        ))
    })?;
    let reads = r.vec(|r| Ok(TexId(r.u32()?)))?;
    let writes = r.vec(|r| Ok(TexId(r.u32()?)))?;
    Ok(PassPlan::from_parts(
        passes,
        attachments,
        reads,
        writes,
        PassStats {
            render_begins: BoundaryCounts::default(),
            compute_begins: BoundaryCounts::default(),
            other_begins: BoundaryCounts::default(),
            ..PassStats::default()
        },
    ))
}
