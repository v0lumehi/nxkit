//! Shader-accurate render-pass merging and hazard-safe DAG pass scheduling.
//!
//! `nxkit-nvn::analyse` runs without shader reflections, so sticky unused NVN texture bindings prevent merging
//! adjacent passes on identical render targets, and interleaved shadow renders (`shadow_i -> project_i`) split the
//! projection target into separate TBDR load/store passes while creating distance-1 GPU pipeline drains.
//!
//! Using `barriers::reads::ReadsScratch`, `PassImages`, `ClearFold`, attachment `(level, layer)` subresources, and
//! shader `writes_memory` facts, this planner:
//! 1. Schedules non-anchor `Render` and `Compute` passes as a subresource-aware RAW/WAR/WAW DAG between serialization
//!    anchors to maximize producer-to-consumer barrier distance and group compatible render passes.
//! 2. Merges compatible render passes (ignoring `Sync` and folded clear passes) into one Metal render pass encoder
//!    with zero intermediate store/load traffic.

mod dag;
mod facts;

use nxkit_nvn::frame::Frame;
use nxkit_nvn::passes::{AttachmentPlan, PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use crate::barriers::reads::ReadsScratch;
use crate::clearfold::ClearFold;
use crate::detail::FrameDetail;
use crate::fastmap::FastMap;
use crate::images::PassImages;
use crate::ordinal::Ordinal;
use crate::programs::Programs;
use crate::textures::Res;
use facts::collect_facts;

/// Planned execution order and merged render-pass groups for one frame.
#[derive(Debug, Default)]
pub(crate) struct PassMerge {
    /// Execution order of head pass indices into `PassPlan::passes`. Merged tail passes are omitted here and listed
    /// under `tails[head]`.
    pub(crate) order: Vec<usize>,
    /// Merged tail pass indices for each head pass index.
    pub(crate) tails: FastMap<usize, Vec<usize>>,
    /// Number of passes reordered ahead of earlier active passes.
    pub(crate) hoisted: u32,
    /// Number of render passes merged into an earlier render pass.
    pub(crate) merged: u32,
}

impl PassMerge {
    /// Identity execution plan (`0..n`, no reordering or merging).
    pub(crate) fn identity(n: usize) -> Self {
        Self {
            order: (0..n).collect(),
            tails: FastMap::default(),
            hoisted: 0,
            merged: 0,
        }
    }

    /// True when at least one pass was reordered or merged.
    pub(crate) fn has_changes(&self) -> bool {
        self.hoisted > 0 || self.merged > 0
    }

    /// Tail pass indices merged into `head`, or an empty slice.
    pub(crate) fn tails(&self, head: usize) -> &[usize] {
        self.tails.get(&head).map_or(&[], Vec::as_slice)
    }
}

pub(super) struct PassFacts {
    pub(super) kind: PassKind,
    pub(super) noop: bool,
    pub(super) anchor: bool,
    pub(super) eligible: bool,
    pub(super) has_clear_or_discard: bool,
    pub(super) writes_memory: bool,
    /// Barrier ID of a read-only `Slot::Depth` attachment (when all draws leave depth/stencil unchanged).
    pub(super) ro_depth_tex: Option<TexId>,
    /// True when the pass has no touched `Slot::Depth` attachment and all draws disable depth/stencil test/write.
    pub(super) no_depth_ops: bool,
    /// Barrier IDs and `(level, layer)` of attachments written by this pass.
    pub(super) att_writes: Vec<(TexId, (u16, u16))>,
    /// Barrier IDs and `(level, layer)` of attachments loaded by this pass.
    pub(super) att_loads: Vec<(TexId, (u16, u16))>,
    /// Whole-texture barrier IDs written by storage images or compute dispatches.
    pub(super) whole_writes: Vec<TexId>,
    /// Whole-texture barrier IDs read by shaders, storage images, or dispatches.
    pub(super) whole_reads: Vec<TexId>,
    /// Barrier IDs of all writes (attachments + storage image/dispatch writes).
    pub(super) all_writes: Vec<TexId>,
    /// Barrier IDs of shader reads (sampled + storage image reads/writes, excluding attachments).
    pub(super) shader_reads: Vec<TexId>,
    /// Barrier IDs of all reads (shader reads + loaded attachments).
    pub(super) all_reads: Vec<TexId>,
}

impl Default for PassFacts {
    fn default() -> Self {
        Self {
            kind: PassKind::Sync,
            noop: false,
            anchor: false,
            eligible: false,
            has_clear_or_discard: false,
            writes_memory: false,
            ro_depth_tex: None,
            no_depth_ops: false,
            att_writes: Vec::new(),
            att_loads: Vec::new(),
            whole_writes: Vec::new(),
            whole_reads: Vec::new(),
            all_writes: Vec::new(),
            shader_reads: Vec::new(),
            all_reads: Vec::new(),
        }
    }
}

pub(super) fn bid_of(textures: &FastMap<TexId, Res>, id: TexId) -> TexId {
    textures.get(&id).map_or(id, |r| r.barrier_id)
}

pub(super) fn intersects(a: &[TexId], b: &[TexId]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

pub(super) fn same_touched_attachments(a: &[AttachmentPlan], b: &[AttachmentPlan]) -> bool {
    let mut ia = a.iter().filter(|x| !x.is_untouched());
    let mut ib = b.iter().filter(|x| !x.is_untouched());
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return true,
            (Some(l), Some(r)) => {
                if l.tex != r.tex || l.slot != r.slot || l.view != r.view {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

fn same_color_attachments(a: &[AttachmentPlan], b: &[AttachmentPlan]) -> bool {
    let mut ia = a
        .iter()
        .filter(|x| !x.is_untouched() && matches!(x.slot, nxkit_nvn::passes::Slot::Color(_)));
    let mut ib = b
        .iter()
        .filter(|x| !x.is_untouched() && matches!(x.slot, nxkit_nvn::passes::Slot::Color(_)));
    loop {
        match (ia.next(), ib.next()) {
            (None, None) => return true,
            (Some(l), Some(r)) => {
                if l.tex != r.tex || l.slot != r.slot || l.view != r.view {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

#[cfg(test)]
fn compute_merge_window(plan: &PassPlan, clear_fold: &ClearFold, is_kpass: &[bool]) -> Vec<bool> {
    let n = plan.passes.len();
    let active: Vec<usize> = (0..n)
        .filter(|&i| plan.passes[i].kind != PassKind::Sync && !clear_fold.skips(i))
        .collect();
    let mut needed = vec![false; n];
    let is_cand = |idx: usize| {
        let p = &plan.passes[idx];
        p.kind == PassKind::Render
            && !is_kpass.get(idx).copied().unwrap_or(false)
            && plan.attachments_of(p).iter().any(|a| !a.is_untouched())
    };
    for (ai, &a) in active.iter().enumerate() {
        if !is_cand(a) {
            continue;
        }
        let atts_a = plan.attachments_of(&plan.passes[a]);
        let hi = (ai + 3).min(active.len().saturating_sub(1));
        for aj in (ai + 1)..=hi {
            let b = active[aj];
            if plan.passes[b].kind != PassKind::Render {
                break;
            }
            if is_cand(b) && same_touched_attachments(atts_a, plan.attachments_of(&plan.passes[b]))
            {
                for &idx in &active[ai..=aj] {
                    needed[idx] = true;
                }
            }
        }
    }
    needed
}

pub(super) fn can_merge(
    plan: &PassPlan,
    fa: &PassFacts,
    a_idx: usize,
    fb: &PassFacts,
    b_idx: usize,
) -> bool {
    if !fa.eligible
        || !fb.eligible
        || fb.has_clear_or_discard
        || fa.writes_memory
        || intersects(&fb.shader_reads, &fa.all_writes)
    {
        return false;
    }
    let atts_a = plan.attachments_of(&plan.passes[a_idx]);
    let atts_b = plan.attachments_of(&plan.passes[b_idx]);
    if same_touched_attachments(atts_a, atts_b) {
        return true;
    }
    fa.ro_depth_tex
        .is_some_and(|d| fb.shader_reads.binary_search(&d).is_err())
        && fb.no_depth_ops
        && same_color_attachments(atts_a, atts_b)
}

#[cfg(test)]
fn independent(fa: &PassFacts, fm: &PassFacts) -> bool {
    !fa.anchor
        && !fm.anchor
        && !intersects(&fm.all_writes, &fa.all_reads)
        && !intersects(&fm.all_writes, &fa.all_writes)
        && !intersects(&fm.all_reads, &fa.all_writes)
}

fn flush_span(
    plan: &PassPlan,
    facts: &mut [PassFacts],
    tails: &mut FastMap<usize, Vec<usize>>,
    span_all: &mut Vec<usize>,
    span_active: &mut Vec<usize>,
    order: &mut Vec<usize>,
) -> (u32, u32) {
    if span_all.is_empty() {
        return (0, 0);
    }
    let (heads, h, m) = dag::schedule_span(plan, facts, tails, span_active);
    let mut head_it = heads.into_iter();
    for &idx in span_all.iter() {
        if facts[idx].noop {
            order.push(idx);
        } else if let Some(next_head) = head_it.next() {
            order.push(next_head);
        }
    }
    span_all.clear();
    span_active.clear();
    (h, m)
}

fn coarse_anchor(p: &nxkit_nvn::passes::Pass, is_kpass: bool, pinned: bool) -> bool {
    is_kpass
        || pinned
        || matches!(
            p.kind,
            PassKind::Copy | PassKind::Present | PassKind::CpuRead
        )
}

fn can_be_merge_tail_coarse(
    plan: &PassPlan,
    clear_fold: &ClearFold,
    idx: usize,
) -> bool {
    plan.attachments_of(&plan.passes[idx])
        .iter()
        .filter(|a| !a.is_untouched())
        .all(|a| {
            a.load == nxkit_nvn::passes::LoadAction::Load
                && (a.flags_byte() & 0b00_0011) == 0
                && clear_fold.folded_clear(idx, a.slot).is_none()
        })
}

/// Marks passes belonging to coarse non-anchor segments that contain at least one potential render-pass merge pair.
fn candidate_pass_mask(
    plan: &PassPlan,
    clear_fold: &ClearFold,
    is_kpass: &[bool],
    tupscale_pinned: &[bool],
) -> Vec<bool> {
    let n = plan.passes.len();
    let mut active = vec![false; n];
    let mut seg: Vec<usize> = Vec::new();
    let flush = |seg: &mut Vec<usize>, active: &mut [bool]| {
        let mut renders: Vec<(usize, usize)> = Vec::new();
        let mut min_pos = usize::MAX;
        let mut max_pos = 0usize;
        for (spos, &idx) in seg.iter().enumerate() {
            let p = &plan.passes[idx];
            if p.kind != PassKind::Render || clear_fold.skips(idx) {
                continue;
            }
            let atts_b = plan.attachments_of(p);
            if atts_b.iter().all(|a| a.is_untouched()) {
                continue;
            }
            if can_be_merge_tail_coarse(plan, clear_fold, idx) {
                let b_has_color = atts_b.iter().any(|x| {
                    !x.is_untouched() && matches!(x.slot, nxkit_nvn::passes::Slot::Color(_))
                });
                let mut matched_first = None;
                for &(apos, a) in &renders {
                    let atts_a = plan.attachments_of(&plan.passes[a]);
                    if same_touched_attachments(atts_a, atts_b)
                        || (b_has_color && same_color_attachments(atts_a, atts_b))
                    {
                        matched_first = Some(apos);
                        break;
                    }
                }
                if let Some(apos) = matched_first {
                    min_pos = min_pos.min(apos);
                    max_pos = max_pos.max(spos);
                }
            }
            renders.push((spos, idx));
        }
        if min_pos < max_pos {
            for &idx in &seg[min_pos..=max_pos] {
                active[idx] = true;
            }
        }
        seg.clear();
    };
    for (idx, p) in plan.passes.iter().enumerate() {
        let kp = is_kpass.get(idx).copied().unwrap_or(false);
        let pinned = tupscale_pinned.get(idx).copied().unwrap_or(false);
        if coarse_anchor(p, kp, pinned) {
            flush(&mut seg, &mut active);
        } else {
            seg.push(idx);
        }
    }
    flush(&mut seg, &mut active);
    active
}

/// Computes a hazard-safe DAG-scheduled and merged execution plan over `plan`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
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
    tupscale_pinned: &[bool],
    is_kpass: &[bool],
    depth_ro: &[bool],
    enabled: bool,
) -> PassMerge {
    let n = plan.passes.len();
    if !enabled || n < 2 {
        return PassMerge::identity(n);
    }
    let mask = candidate_pass_mask(plan, clear_fold, is_kpass, tupscale_pinned);
    if !mask.iter().any(|&v| v) {
        return PassMerge::identity(n);
    }
    let mut facts = collect_facts(
        frame,
        plan,
        detail,
        ords,
        textures,
        programs,
        stage_writes,
        reads,
        pass_images,
        clear_fold,
        has_query,
        is_kpass,
        tupscale_pinned,
        depth_ro,
        &mask,
    );
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut tails: FastMap<usize, Vec<usize>> = FastMap::default();
    let mut hoisted = 0u32;
    let mut merged = 0u32;
    let mut span_all: Vec<usize> = Vec::new();
    let mut span_active: Vec<usize> = Vec::new();

    for idx in 0..n {
        if facts[idx].anchor {
            let (h, m) = flush_span(
                plan,
                &mut facts,
                &mut tails,
                &mut span_all,
                &mut span_active,
                &mut order,
            );
            hoisted += h;
            merged += m;
            order.push(idx);
        } else {
            span_all.push(idx);
            if !facts[idx].noop {
                span_active.push(idx);
            }
        }
    }
    let (h, m) = flush_span(
        plan,
        &mut facts,
        &mut tails,
        &mut span_all,
        &mut span_active,
        &mut order,
    );
    hoisted += h;
    merged += m;

    // Final adjacent merge sweep in case a `Clear` or boundary leaves two compatible render heads adjacent.
    let mut pos = 0usize;
    while pos < order.len() {
        let a = order[pos];
        if !facts[a].eligible || facts[a].writes_memory || facts[a].anchor {
            pos += 1;
            continue;
        }
        let Some(j) = ((pos + 1)..order.len()).find(|&k| !facts[order[k]].noop) else {
            break;
        };
        let b = order[j];
        if !facts[b].anchor
            && facts[b].kind == PassKind::Render
            && can_merge(plan, &facts[a], a, &facts[b], b)
        {
            merge_into(&mut facts, &mut tails, a, b);
            order.remove(j);
            merged += 1;
            continue;
        }
        pos += 1;
    }

    if (hoisted > 0 || merged > 0) && crate::diag("passmerge") {
        eprintln!(
            "DIAG passmerge gpu: hoisted {hoisted} passes, merged {merged} render passes ({n} -> {} order entries)",
            order.len()
        );
    }
    PassMerge {
        order,
        tails,
        hoisted,
        merged,
    }
}

fn extend_sorted_dedup<T: Ord>(dst: &mut Vec<T>, src: Vec<T>) {
    if src.is_empty() {
        return;
    }
    dst.extend(src);
    if dst.len() > 1 {
        dst.sort_unstable();
        dst.dedup();
    }
}

fn merge_into(facts: &mut [PassFacts], tails: &mut FastMap<usize, Vec<usize>>, a: usize, b: usize) {
    let b_att_w = std::mem::take(&mut facts[b].att_writes);
    let b_att_l = std::mem::take(&mut facts[b].att_loads);
    let b_ww = std::mem::take(&mut facts[b].whole_writes);
    let b_wr = std::mem::take(&mut facts[b].whole_reads);
    let b_reads = std::mem::take(&mut facts[b].all_reads);
    let b_writes = std::mem::take(&mut facts[b].all_writes);
    let b_wm = facts[b].writes_memory;
    let fa = &mut facts[a];
    extend_sorted_dedup(&mut fa.att_writes, b_att_w);
    extend_sorted_dedup(&mut fa.att_loads, b_att_l);
    extend_sorted_dedup(&mut fa.whole_writes, b_ww);
    extend_sorted_dedup(&mut fa.whole_reads, b_wr);
    extend_sorted_dedup(&mut fa.all_reads, b_reads);
    extend_sorted_dedup(&mut fa.all_writes, b_writes);
    fa.writes_memory |= b_wm;
    tails.entry(a).or_default().push(b);
}

#[cfg(test)]
#[path = "passmerge_tests.rs"]
mod tests;
