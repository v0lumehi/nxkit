//! Per-pass fragment memory-write hazard planning (`frag_mem_barrier`).
//!
//! Tracks exact `(address, end)` storage-buffer ranges written by fragment shaders (`writes_memory`) so later
//! passes that do not read or copy overlapping guest ranges omit unnecessary `Stages::FRAGMENT` device barriers.
//! Falls back conservatively when `overlap` is on, when any stage binds `GmemLog`/`Geometry`/writable buffer images,
//! or when a writable `sbuf` slot's address/size is unavailable.

use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{PassKind, PassPlan};

use crate::detail::{CopyKind, DrawArgs, FrameDetail, Stage};
use crate::fastmap::FastMap;
use crate::ordinal::Ordinal;
use crate::passmerge::PassMerge;
use crate::programs::{BindKind, Programs, StageProgram};

#[derive(Clone, Copy)]
struct FragWrite {
    exec_pos: usize,
    start: u64,
    end: u64,
}

fn overlaps(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

fn any_overlaps(writes: &[FragWrite], reader_pos: usize, start: u64, end: u64) -> bool {
    start < end
        && writes
            .iter()
            .any(|w| w.exec_pos < reader_pos && overlaps(w.start, w.end, start, end))
}

fn has_gmem_or_geom(p: &StageProgram) -> bool {
    p.binds
        .iter()
        .any(|b| matches!(b.kind, BindKind::GmemLog | BindKind::Geometry))
}

fn stage_program(
    cache: &mut FastMap<(usize, bool), Option<std::sync::Arc<StageProgram>>>,
    programs: &Programs,
    key: &std::sync::Arc<str>,
    vertex: bool,
) -> Option<std::sync::Arc<StageProgram>> {
    let kptr = std::sync::Arc::as_ptr(key).cast::<u8>() as usize;
    cache
        .entry((kptr, vertex))
        .or_insert_with(|| programs.stage(key, vertex).ok())
        .clone()
}

fn copy_touches_write(
    detail: &FrameDetail,
    ci: u32,
    ords: &[Ordinal],
    writes: &[FragWrite],
    reader_pos: usize,
) -> bool {
    let Some(c_idx) = ords.get(ci as usize).map(|o| o.copy as usize) else {
        return false;
    };
    let Some(c) = detail.copies.get(c_idx) else {
        return true;
    };
    match c.kind {
        CopyKind::BufferToBuffer => {
            any_overlaps(
                writes,
                reader_pos,
                c.src_addr,
                c.src_addr.saturating_add(c.bytes),
            ) || any_overlaps(
                writes,
                reader_pos,
                c.dst_addr,
                c.dst_addr.saturating_add(c.bytes),
            )
        }
        CopyKind::BufferFill => any_overlaps(
            writes,
            reader_pos,
            c.dst_addr,
            c.dst_addr.saturating_add(c.bytes),
        ),
        CopyKind::BufferToTexture | CopyKind::TextureToBuffer => {
            let span = c
                .image_stride
                .max(c.row_stride.saturating_mul(u64::from(c.size[1].max(1))))
                .saturating_mul(u64::from(c.size[2].max(1)))
                .max(4096);
            (c.buffer != 0
                && any_overlaps(writes, reader_pos, c.buffer, c.buffer.saturating_add(span)))
                || (c.src_addr != 0
                    && any_overlaps(
                        writes,
                        reader_pos,
                        c.src_addr,
                        c.src_addr.saturating_add(span),
                    ))
                || (c.dst_addr != 0
                    && any_overlaps(
                        writes,
                        reader_pos,
                        c.dst_addr,
                        c.dst_addr.saturating_add(span),
                    ))
        }
        _ => false,
    }
}

fn draw_touches_write(
    d: &crate::detail::DrawDetail,
    writes: &[FragWrite],
    reader_pos: usize,
) -> bool {
    for b in d.ubos.iter().chain(&d.sbufs) {
        if any_overlaps(
            writes,
            reader_pos,
            b.address,
            b.address.saturating_add(u64::from(b.size)),
        ) {
            return true;
        }
    }
    for s in &d.streams {
        if any_overlaps(
            writes,
            reader_pos,
            s.address,
            s.address.saturating_add(s.size),
        ) {
            return true;
        }
    }
    match d.args {
        DrawArgs::Indexed {
            index_type,
            address,
            count,
            ..
        } => {
            let elem = match index_type {
                1 => 1u64,
                2 => 2,
                _ => 4,
            };
            let bytes = u64::from(count).saturating_mul(elem).max(4);
            any_overlaps(writes, reader_pos, address, address.saturating_add(bytes))
        }
        DrawArgs::ArraysIndirect { indirect } => {
            any_overlaps(writes, reader_pos, indirect, indirect.saturating_add(16))
        }
        DrawArgs::IndexedIndirect { indirect, .. } => {
            any_overlaps(writes, reader_pos, indirect, indirect.saturating_add(20))
        }
        DrawArgs::MultiIndirectCount {
            indirect,
            count,
            max,
            stride,
            ..
        } => {
            let bytes =
                u64::from(max.min(crate::geometry::MAX_MULTI)).saturating_mul(stride.max(20));
            any_overlaps(writes, reader_pos, indirect, indirect.saturating_add(bytes))
                || any_overlaps(writes, reader_pos, count, count.saturating_add(4))
        }
        DrawArgs::MeshTasksIndirect { indirect } => {
            any_overlaps(writes, reader_pos, indirect, indirect.saturating_add(8))
        }
        DrawArgs::Arrays { .. } | DrawArgs::MeshTasks { .. } => false,
    }
}

/// Computes `out[pass_index]` = true when `pass_index` must include `Stages::FRAGMENT` in `after`
/// because an earlier render pass wrote fragment memory (`sbuf`, `gmem_log`, or `geometry`) that may overlap.
pub(super) fn pass_frag_mem_barriers(
    programs: &Programs,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    pass_merge: &PassMerge,
    overlap: bool,
) -> Vec<bool> {
    let n = plan.passes.len();
    let out = vec![false; n];
    if n == 0 {
        return out;
    }
    let mut exec_of = vec![0usize; n];
    if pass_merge.order.len() == n {
        for (pos, &pi) in pass_merge.order.iter().enumerate() {
            exec_of[pi] = pos;
        }
    } else {
        for (pi, slot) in exec_of.iter_mut().enumerate() {
            *slot = pi;
        }
    }

    let mut stage_cache: FastMap<(usize, bool), Option<std::sync::Arc<StageProgram>>> =
        FastMap::default();
    let mut writes: Vec<FragWrite> = Vec::new();
    let mut conservative_from: Option<usize> = None;

    for (pi, p) in plan.passes.iter().enumerate() {
        if p.kind != PassKind::Render {
            continue;
        }
        let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
        let end = ords
            .get(p.cmds.end as usize)
            .map_or(first, |o| o.draw as usize)
            .max(first);
        let Some(draws) = detail.draws.get(first..end) else {
            continue;
        };
        let ep = exec_of[pi];
        for d in draws {
            let Some(k) = d.program.fragment.as_ref().filter(|k| !k.is_empty()) else {
                continue;
            };
            let Some(fs) = stage_program(&mut stage_cache, programs, k, false) else {
                continue;
            };
            if !fs.writes_memory {
                continue;
            }
            if overlap {
                return vec![true; n];
            }
            let non_sbuf = fs.binds.iter().any(|b| match b.kind {
                BindKind::GmemLog | BindKind::Geometry => true,
                BindKind::Img => b.img.is_some_and(|i| i.buffer && i.writes()),
                _ => false,
            });
            if non_sbuf {
                conservative_from = Some(conservative_from.map_or(ep, |c| c.min(ep)));
                continue;
            }
            for b in &fs.binds {
                if b.kind != BindKind::Sbuf || !b.rw {
                    continue;
                }
                if let Some(sb) = d
                    .sbufs
                    .iter()
                    .find(|s| s.stage == Stage::Fragment && s.slot == b.reg && s.size > 0)
                {
                    let end_addr = sb.address.saturating_add(u64::from(sb.size));
                    if !writes
                        .iter()
                        .any(|w| w.exec_pos == ep && w.start == sb.address && w.end == end_addr)
                    {
                        writes.push(FragWrite {
                            exec_pos: ep,
                            start: sb.address,
                            end: end_addr,
                        });
                    }
                } else {
                    conservative_from = Some(conservative_from.map_or(ep, |c| c.min(ep)));
                }
            }
        }
    }

    evaluate_passes(
        programs,
        frame,
        plan,
        detail,
        ords,
        pass_merge,
        &exec_of,
        &writes,
        conservative_from,
        &mut stage_cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_passes(
    programs: &Programs,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    pass_merge: &PassMerge,
    exec_of: &[usize],
    writes: &[FragWrite],
    conservative_from: Option<usize>,
    stage_cache: &mut FastMap<(usize, bool), Option<std::sync::Arc<StageProgram>>>,
) -> Vec<bool> {
    let n = plan.passes.len();
    let mut out = vec![false; n];
    if writes.is_empty() && conservative_from.is_none() {
        return out;
    }
    let mut cs_cache: FastMap<String, Option<std::sync::Arc<StageProgram>>> = FastMap::default();
    for (pi, p) in plan.passes.iter().enumerate() {
        let ep = exec_of[pi];
        if conservative_from.is_some_and(|c| ep > c) {
            out[pi] = true;
            continue;
        }
        if !writes.iter().any(|w| w.exec_pos < ep) {
            continue;
        }
        let mut hit = false;
        match p.kind {
            PassKind::Render => {
                let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
                let end = ords
                    .get(p.cmds.end as usize)
                    .map_or(first, |o| o.draw as usize)
                    .max(first);
                for d in detail.draws.get(first..end).unwrap_or(&[]) {
                    if draw_touches_write(d, writes, ep) {
                        hit = true;
                        break;
                    }
                    let stages = [
                        (Some(&d.program.vertex).filter(|k| !k.is_empty()), true),
                        (d.program.fragment.as_ref().filter(|k| !k.is_empty()), false),
                        (d.program.task.as_ref(), false),
                        (d.program.mesh.as_ref(), false),
                    ];
                    if stages
                        .into_iter()
                        .filter_map(|(k, v)| k.map(|k| (k, v)))
                        .any(|(k, v)| {
                            stage_program(stage_cache, programs, k, v)
                                .is_some_and(|s| has_gmem_or_geom(&s))
                        })
                    {
                        hit = true;
                        break;
                    }
                }
            }
            PassKind::Compute => {
                for ci in p.cmds.clone() {
                    if let Some(Cmd::Dispatch { .. }) = frame.cmds.get(ci as usize)
                        && let Some(di) = ords.get(ci as usize).map(|o| o.dispatch as usize)
                        && let Some(dd) = detail.dispatches.get(di)
                    {
                        if dd.ubos.iter().chain(&dd.sbufs).any(|b| {
                            any_overlaps(
                                writes,
                                ep,
                                b.address,
                                b.address.saturating_add(u64::from(b.size)),
                            )
                        }) || dd.indirect.is_some_and(|ind| {
                            any_overlaps(writes, ep, ind, ind.saturating_add(12))
                        }) {
                            hit = true;
                            break;
                        }
                        let cs = cs_cache
                            .entry(dd.program.clone())
                            .or_insert_with(|| programs.stage(&dd.program, false).ok())
                            .as_ref();
                        if cs.is_some_and(|s| has_gmem_or_geom(s)) {
                            hit = true;
                            break;
                        }
                    }
                }
            }
            PassKind::Copy => {
                for ci in p.cmds.clone() {
                    if matches!(
                        frame.cmds.get(ci as usize),
                        Some(Cmd::BufferCopy | Cmd::Copy { .. })
                    ) && copy_touches_write(detail, ci, ords, writes, ep)
                    {
                        hit = true;
                        break;
                    }
                }
            }
            _ => {}
        }
        out[pi] = hit;
    }

    for (&pi, t) in &pass_merge.tails {
        if !out[pi] && t.iter().any(|&ti| out.get(ti).copied().unwrap_or(false)) {
            out[pi] = true;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detail::{DrawDetail, ProgramRef, UboDetail};
    use crate::ordinal::ordinals;
    use nxkit_metal::Context;
    use nxkit_nvn::frame::{CmdStream, DrawState};
    use nxkit_nvn::passes::{Boundary, Pass, PassKind};
    use std::sync::Arc;

    fn empty_draw() -> DrawDetail {
        DrawDetail {
            program: ProgramRef {
                vertex: Arc::<str>::from(""),
                fragment: None,
                task: None,
                mesh: None,
                geometry: None,
            },
            push: None,
            blend: Default::default(),
            write_masks: [0xf; 8],
            depth_stencil: Default::default(),
            raster: Default::default(),
            topology: 4,
            attributes: Vec::new(),
            streams: Vec::new(),
            args: DrawArgs::Arrays {
                first: 0,
                count: 3,
                instances: 1,
                base_instance: 0,
            },
            ubos: Vec::new(),
            sbufs: Vec::new(),
            has_snapshot: false,
            textures: Vec::new(),
            samplers: Vec::new(),
            images: Vec::new(),
            dynamic: Default::default(),
            feedback_input: false,
            capture: None,
        }
    }

    #[test]
    fn draw_range_overlap_checks_exec_order_and_addresses() {
        let writes = [FragWrite {
            exec_pos: 2,
            start: 0x1000,
            end: 0x1400,
        }];
        let mut draw = empty_draw();
        draw.sbufs.push(UboDetail {
            stage: Stage::Compute,
            slot: 0,
            address: 0x2000,
            size: 0x100,
            snapshot: None,
        });
        assert!(!draw_touches_write(&draw, &writes, 3));
        draw.sbufs[0].address = 0x1200;
        assert!(!draw_touches_write(&draw, &writes, 2));
        assert!(draw_touches_write(&draw, &writes, 3));
        draw.sbufs.clear();
        draw.args = DrawArgs::MeshTasksIndirect { indirect: 0x13fc };
        assert!(draw_touches_write(&draw, &writes, 4));
    }

    #[test]
    fn conservative_fallback_and_copy_overlap_respect_exec_order() {
        let writes = [FragWrite {
            exec_pos: 1,
            start: 0x5000,
            end: 0x5100,
        }];
        let mut detail = FrameDetail::default();
        detail.copies.push(crate::detail::CopyDetail {
            kind: CopyKind::BufferToBuffer,
            src_addr: 0x5080,
            dst_addr: 0x8000,
            bytes: 16,
            ..Default::default()
        });
        let mut rec = CmdStream::new();
        let empty = rec.push_list(&[]);
        rec.cmds.push(Cmd::Dispatch {
            reads: empty,
            writes: empty,
        });
        rec.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: empty,
        });
        rec.cmds.push(Cmd::BufferCopy);
        let mut frame = Frame::default();
        frame.append(&rec);
        let plan = PassPlan::from_parts(
            vec![
                Pass::from_parts(PassKind::Compute, Boundary::Start, 0..1, 0..0, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Foreign, 1..2, 0..0, 0..0, 0..0),
                Pass::from_parts(PassKind::Copy, Boundary::Foreign, 2..3, 0..0, 0..0, 0..0),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Default::default(),
        );
        let ords = ordinals(&frame);
        let exec_of: Vec<usize> = (0..plan.passes.len()).collect();
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
        let mut cache = FastMap::default();
        let merge = PassMerge::default();
        let r = evaluate_passes(
            &progs, &frame, &plan, &detail, &ords, &merge, &exec_of, &writes, None, &mut cache,
        );
        assert_eq!(r, vec![false, false, true]);
        detail.copies[0].src_addr = 0x9000;
        let r2 = evaluate_passes(
            &progs,
            &frame,
            &plan,
            &detail,
            &ords,
            &merge,
            &exec_of,
            &writes,
            Some(0),
            &mut cache,
        );
        assert_eq!(r2, vec![false, true, true]);
    }
}
