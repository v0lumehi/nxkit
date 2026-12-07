//! Per-pass fact extraction (`PassFacts`) for hazard-safe DAG scheduling and render-pass merging.

use nxkit_metal::{Storage, TextureKind};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{Pass, PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use super::{PassFacts, bid_of};
use crate::barriers::reads::{PassReadMeta, ReadsScratch};
use crate::clearfold::ClearFold;
use crate::detail::FrameDetail;
use crate::fastmap::FastMap;
use crate::images::PassImages;
use crate::ordinal::Ordinal;
use crate::programs::Programs;
use crate::textures::Res;

fn draw_range(ords: &[Ordinal], p: &Pass) -> std::ops::Range<u32> {
    let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw);
    let end = ords
        .get(p.cmds.end as usize)
        .map_or(first, |o| o.draw)
        .max(first);
    first..end
}

fn dispatch_range(ords: &[Ordinal], p: &Pass) -> std::ops::Range<u32> {
    let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.dispatch);
    let end = ords
        .get(p.cmds.end as usize)
        .map_or(first, |o| o.dispatch)
        .max(first);
    first..end
}

fn has_partial_clear(frame: &Frame, p: &Pass) -> bool {
    p.cmds.clone().any(|c| {
        !frame.skips(c)
            && matches!(
                frame.cmds.get(c as usize),
                Some(
                    Cmd::ClearColor { full: false, .. }
                        | Cmd::ClearDepthStencil { full: false, .. }
                )
            )
    })
}

fn has_gate_or_cond(frame: &Frame, p: &Pass) -> bool {
    frame
        .gates
        .iter()
        .any(|g| g.range.start < p.cmds.end && g.range.end > p.cmds.start)
        || frame
            .gpu_conds
            .iter()
            .any(|g| g.cmds.start < p.cmds.end && g.cmds.end > p.cmds.start)
}

fn sort_dedup<T: Ord>(v: &mut Vec<T>) {
    if v.len() > 1 {
        v.sort_unstable();
        v.dedup();
    }
}

fn record_shader_and_image_reads(
    reads: &ReadsScratch,
    meta: &PassReadMeta,
    imgs: Option<&PassImages>,
    textures: &FastMap<TexId, Res>,
    f: &mut PassFacts,
) {
    for &id in reads
        .pre_frag_reads(meta)
        .iter()
        .chain(reads.mesh_reads(meta))
        .chain(reads.frag_reads(meta))
    {
        f.shader_reads.push(bid_of(textures, id));
    }
    if let Some(imgs) = imgs {
        for &id in &imgs.reads {
            f.shader_reads.push(bid_of(textures, id));
        }
        for &id in &imgs.writes {
            let b = bid_of(textures, id);
            f.shader_reads.push(b);
            f.whole_writes.push(b);
            f.all_writes.push(b);
        }
    }
    sort_dedup(&mut f.shader_reads);
    f.whole_reads = f.shader_reads.clone();
    f.all_reads.extend_from_slice(&f.shader_reads);
    sort_dedup(&mut f.all_reads);
    sort_dedup(&mut f.whole_writes);
    sort_dedup(&mut f.all_writes);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_facts(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    textures: &FastMap<TexId, Res>,
    programs: &Programs,
    stage_writes: &mut [FastMap<String, bool>; 2],
    reads: &ReadsScratch,
    pass_images: &[PassImages],
    clear_fold: &ClearFold,
    has_query: &dyn Fn(usize, std::ops::Range<u32>) -> bool,
    is_kpass: &[bool],
    tupscale_pinned: &[bool],
    depth_ro: &[bool],
    active_mask: &[bool],
) -> Vec<PassFacts> {
    let mut out = Vec::with_capacity(plan.passes.len());
    let mut writes_cache: FastMap<(usize, bool), bool> =
        FastMap::with_capacity_and_hasher(128, Default::default());
    let mut stage_wm = |k: &str, kptr: usize, vertex: bool| -> bool {
        *writes_cache.entry((kptr, vertex)).or_insert_with(|| {
            let map = &mut stage_writes[usize::from(vertex)];
            if let Some(&wm) = map.get(k) {
                return wm;
            }
            let wm = programs.stage(k, vertex).is_ok_and(|s| s.writes_memory);
            map.insert(k.to_owned(), wm);
            wm
        })
    };
    for (idx, p) in plan.passes.iter().enumerate() {
        let mut f = PassFacts {
            kind: p.kind,
            ..Default::default()
        };
        if p.kind == PassKind::Sync || clear_fold.skips(idx) {
            f.noop = true;
            out.push(f);
            continue;
        }
        if !active_mask.get(idx).copied().unwrap_or(true)
            || !matches!(p.kind, PassKind::Render | PassKind::Compute)
            || is_kpass.get(idx).copied().unwrap_or(false)
            || tupscale_pinned.get(idx).copied().unwrap_or(false)
        {
            f.anchor = true;
            out.push(f);
            continue;
        }
        let Some(meta) = reads.pass(idx) else {
            f.anchor = true;
            out.push(f);
            continue;
        };
        let has_buffer_copy = p
            .cmds
            .clone()
            .any(|i| matches!(frame.cmds.get(i as usize), Some(Cmd::BufferCopy)));
        let pool_fb = meta.use_plan_fallback || meta.pre_frag_fallback || meta.mesh_fallback;
        let has_gate = has_gate_or_cond(frame, p);

        if p.kind == PassKind::Compute {
            if has_gate || pool_fb || has_buffer_copy {
                f.anchor = true;
                out.push(f);
                continue;
            }
            let dispatches = dispatch_range(ords, p);
            let mut is_indirect = false;
            for n in dispatches {
                let Some(dd) = detail.dispatches.get(n as usize) else {
                    is_indirect = true;
                    break;
                };
                if dd.indirect.is_some() {
                    is_indirect = true;
                    break;
                }
                if !dd.program.is_empty() {
                    let kptr = dd.program.as_ptr() as usize;
                    if stage_wm(&dd.program, kptr, false) {
                        f.writes_memory = true;
                        break;
                    }
                }
            }
            if f.writes_memory || is_indirect {
                f.anchor = true;
                out.push(f);
                continue;
            }
            for i in p.cmds.clone() {
                if let Some(Cmd::Dispatch { writes, .. }) = frame.cmds.get(i as usize)
                    && pass_images.get(idx).is_none_or(|x| x.conservative_writes)
                {
                    for &id in frame.list(*writes) {
                        let b = bid_of(textures, id);
                        f.whole_writes.push(b);
                        f.all_writes.push(b);
                    }
                }
            }
            record_shader_and_image_reads(reads, meta, pass_images.get(idx), textures, &mut f);
            sort_dedup(&mut f.att_writes);
            sort_dedup(&mut f.att_loads);
            out.push(f);
            continue;
        }

        let atts = plan.attachments_of(p);
        let touched_count = atts.iter().filter(|a| !a.is_untouched()).count();
        let range = draw_range(ords, p);
        let bad_att = touched_count == 0
            || atts.iter().filter(|a| !a.is_untouched()).any(|a| {
                textures.get(&a.tex).is_none_or(|r| {
                    r.desc.format.is_compressed()
                        || r.desc.storage == Storage::Memoryless
                        || r.desc.kind == TextureKind::D3
                })
            });
        if has_gate
            || bad_att
            || pool_fb
            || has_buffer_copy
            || has_query(idx, range.clone())
        {
            f.anchor = true;
            out.push(f);
            continue;
        }
        let mut is_indirect = false;
        let mut has_cap = false;
        let mut has_store_split = false;
        let mut no_depth_ops = !range.is_empty();
        let mut prev_ptr = 0usize;
        let mut prev_stage: [(usize, bool); 4] = [(0, false); 4];
        let mut last_combo: ((usize, usize, usize, usize), bool) = ((usize::MAX, 0, 0, 0), false);
        let key_ptr = |k: Option<&std::sync::Arc<str>>| {
            k.filter(|k| !k.is_empty())
                .map_or(0, |k| std::sync::Arc::as_ptr(k).cast::<u8>() as usize)
        };
        for n in range {
            let Some(d) = detail.draws.get(n as usize) else {
                no_depth_ops = false;
                continue;
            };
            let ptr = std::sync::Arc::as_ptr(d) as usize;
            if ptr == prev_ptr {
                continue;
            }
            prev_ptr = ptr;
            is_indirect = d.args.is_indirect();
            has_cap = d.capture.is_some();
            has_store_split = d.raster.discard;
            if is_indirect || has_cap || has_store_split {
                break;
            }
            no_depth_ops &= !d.depth_stencil.depth_test
                && !d.depth_stencil.depth_write
                && !d.depth_stencil.stencil_test;
            let combo = (
                key_ptr(Some(&d.program.vertex)),
                key_ptr(d.program.fragment.as_ref()),
                key_ptr(d.program.task.as_ref()),
                key_ptr(d.program.mesh.as_ref()),
            );
            if combo == last_combo.0 {
                if last_combo.1 {
                    f.writes_memory = true;
                    break;
                }
                continue;
            }
            let stages = [
                (Some(&d.program.vertex), true),
                (d.program.fragment.as_ref(), false),
                (d.program.task.as_ref(), false),
                (d.program.mesh.as_ref(), false),
            ];
            let mut any = false;
            for (si, (key, vertex)) in stages.into_iter().enumerate() {
                let Some(k) = key.filter(|k| !k.is_empty()) else {
                    continue;
                };
                let kptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
                let wm = if prev_stage[si].0 == kptr {
                    prev_stage[si].1
                } else {
                    let wm = stage_wm(k, kptr, vertex);
                    prev_stage[si] = (kptr, wm);
                    wm
                };
                if wm {
                    any = true;
                    break;
                }
            }
            last_combo = (combo, any);
            if any {
                f.writes_memory = true;
                break;
            }
        }
        if f.writes_memory || is_indirect || has_cap || has_store_split {
            f.anchor = true;
            out.push(f);
            continue;
        }
        let mut has_touched_depth = false;
        for a in atts.iter().filter(|a| !a.is_untouched()) {
            let b = bid_of(textures, a.tex);
            let sub = (a.view.level() as u16, a.view.layer() as u16);
            if a.slot == nxkit_nvn::passes::Slot::Depth {
                has_touched_depth = true;
            }
            let ro_depth = a.slot == nxkit_nvn::passes::Slot::Depth
                && depth_ro.get(idx).copied().unwrap_or(false);
            if ro_depth {
                f.ro_depth_tex = Some(b);
            } else {
                f.att_writes.push((b, sub));
                f.all_writes.push(b);
            }
            if a.loads_old() && clear_fold.folded_clear(idx, a.slot).is_none() {
                f.att_loads.push((b, sub));
                f.all_reads.push(b);
            }
            if a.load != nxkit_nvn::passes::LoadAction::Load
                || (a.flags_byte() & 0b00_0011) != 0
                || clear_fold.folded_clear(idx, a.slot).is_some()
            {
                f.has_clear_or_discard = true;
            }
        }
        if has_partial_clear(frame, p) {
            f.has_clear_or_discard = true;
        }
        record_shader_and_image_reads(reads, meta, pass_images.get(idx), textures, &mut f);
        sort_dedup(&mut f.att_writes);
        sort_dedup(&mut f.att_loads);
        f.no_depth_ops = !has_touched_depth && no_depth_ops;
        f.eligible = true;
        out.push(f);
    }
    out
}
