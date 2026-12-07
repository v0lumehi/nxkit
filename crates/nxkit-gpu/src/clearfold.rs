//! Deferred full-clear folding: absorbs standalone zero-draw full-clear render passes into the next render pass
//! that attaches each target texture (or drops dead `DontCare`-store clear passes).

use nxkit_metal::Storage;
use nxkit_nvn::frame::{ClearKeeps, Cmd, Frame};
use nxkit_nvn::passes::{LoadAction, Pass, PassKind, PassPlan, Slot, StoreAction};
use nxkit_nvn::resource::TexId;

use crate::detail::FrameDetail;
use crate::fastmap::{FastMap, FastSet};
use crate::images::PassImages;
use crate::ordinal::Ordinal;
use crate::snapshot::EncodeView;
use crate::textures::Res;

/// Planned standalone clear-pass skips and folded per-attachment clear commands.
#[derive(Debug, Default)]
pub(crate) struct ClearFold {
    skip: Vec<bool>,
    folded: FastMap<(usize, u8), u32>,
}

impl ClearFold {
    /// Empty plan (no passes skipped, no clears folded).
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// True when standalone clear pass `pass` was fully absorbed and must not be encoded.
    pub(crate) fn skips(&self, pass: usize) -> bool {
        self.skip.get(pass).copied().unwrap_or(false)
    }

    /// Returns the `Frame::cmds` index of a full-clear command folded into `(pass, slot)`, if any.
    pub(crate) fn folded_clear(&self, pass: usize, slot: Slot) -> Option<u32> {
        self.folded.get(&(pass, slot_key(slot))).copied()
    }

    #[cfg(test)]
    pub(crate) fn skipped_passes(&self) -> usize {
        self.skip.iter().filter(|&&s| s).count()
    }

    #[cfg(test)]
    pub(crate) fn folded_count(&self) -> usize {
        self.folded.len()
    }
}

fn barrier_id(textures: &FastMap<TexId, Res>, id: TexId) -> TexId {
    textures.get(&id).map_or(id, |r| r.barrier_id)
}

fn draw_range(ords: &[Ordinal], pass: &Pass) -> std::ops::Range<u32> {
    let first = ords.get(pass.cmds.start as usize).map_or(0, |o| o.draw);
    let end = ords
        .get(pass.cmds.end as usize)
        .map_or(first, |o| o.draw)
        .max(first);
    first..end
}

fn dispatch_range(ords: &[Ordinal], pass: &Pass) -> std::ops::Range<u32> {
    let first = ords.get(pass.cmds.start as usize).map_or(0, |o| o.dispatch);
    let end = ords
        .get(pass.cmds.end as usize)
        .map_or(first, |o| o.dispatch)
        .max(first);
    first..end
}

fn resolve_handle_bid(
    handles: Option<&FastMap<u64, crate::bindless::Resolved>>,
    cache: &mut FastMap<u64, Option<TexId>>,
    view: &dyn EncodeView,
    textures: &FastMap<TexId, Res>,
    handle: u64,
) -> Option<TexId> {
    if handle == 0 {
        return None;
    }
    if let Some(m) = handles {
        return m
            .get(&handle)
            .and_then(|r| r.tex_id)
            .map(|id| barrier_id(textures, id));
    }
    if let Some(&cached) = cache.get(&handle) {
        return cached;
    }
    let bid = view
        .resolve(handle)
        .ok()
        .map(|(slot, _)| barrier_id(textures, slot.texture));
    cache.insert(handle, bid);
    bid
}

struct NonAttScratch<'a> {
    handles: Option<&'a FastMap<u64, crate::bindless::Resolved>>,
    handle_cache: &'a mut FastMap<u64, Option<TexId>>,
    seen_draws: &'a mut [(usize, u32)],
    seen_handles: &'a mut [(u64, u32)],
    seen_tex: &'a mut [(u64, u32)],
    epoch: u32,
}

#[allow(clippy::too_many_arguments)]
fn compute_non_att_access(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    textures: &FastMap<TexId, Res>,
    view: &dyn EncodeView,
    pass_images: &[PassImages],
    sc: &mut NonAttScratch<'_>,
    pass_idx: usize,
) -> FastSet<TexId> {
    let mut set = FastSet::default();
    let p = &plan.passes[pass_idx];
    for &t in plan.reads_of(p) {
        set.insert(barrier_id(textures, t));
    }
    for &t in &plan.all_writes()[p.write_range()] {
        set.insert(barrier_id(textures, t));
    }
    if let Some(imgs) = pass_images.get(pass_idx) {
        for &t in imgs.reads.iter().chain(&imgs.writes) {
            set.insert(barrier_id(textures, t));
        }
    }
    for i in p.cmds.clone() {
        match frame.cmds.get(i as usize) {
            Some(Cmd::Copy { src, dst }) => {
                if let Some(t) = src {
                    set.insert(barrier_id(textures, *t));
                }
                if let Some(t) = dst {
                    set.insert(barrier_id(textures, *t));
                }
            }
            Some(Cmd::Downsample { src, dst }) => {
                set.insert(barrier_id(textures, *src));
                set.insert(barrier_id(textures, *dst));
            }
            Some(Cmd::Present(t) | Cmd::CpuRead(t)) => {
                set.insert(barrier_id(textures, *t));
            }
            _ => {}
        }
    }
    let epoch = sc.epoch;
    let note_bind = |h: u64,
                     seen_handles: &mut [(u64, u32)],
                     handle_cache: &mut FastMap<u64, Option<TexId>>,
                     set: &mut FastSet<TexId>| {
        if h == 0 {
            return;
        }
        let hslot = ((h.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize;
        if seen_handles[hslot] == (h, epoch) {
            return;
        }
        seen_handles[hslot] = (h, epoch);
        if let Some(bid) = resolve_handle_bid(sc.handles, handle_cache, view, textures, h) {
            set.insert(bid);
        }
    };
    match p.kind {
        PassKind::Render => {
            let mut prev_ptr = 0usize;
            for d_idx in draw_range(ords, p) {
                if let Some(d) = detail.draws.get(d_idx as usize) {
                    let ptr = std::sync::Arc::as_ptr(d) as usize;
                    if ptr == prev_ptr {
                        continue;
                    }
                    prev_ptr = ptr;
                    let dslot = ((ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize;
                    if sc.seen_draws[dslot] == (ptr, epoch) {
                        continue;
                    }
                    sc.seen_draws[dslot] = (ptr, epoch);
                    for bind in &d.images {
                        note_bind(bind.handle, sc.seen_handles, sc.handle_cache, &mut set);
                    }
                    if d.tex_gen != 0 {
                        let tslot = (d.tex_gen.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize;
                        if sc.seen_tex[tslot] == (d.tex_gen, epoch) {
                            continue;
                        }
                        sc.seen_tex[tslot] = (d.tex_gen, epoch);
                    }
                    for bind in &d.textures {
                        note_bind(bind.handle, sc.seen_handles, sc.handle_cache, &mut set);
                    }
                }
            }
        }
        PassKind::Compute => {
            for d_idx in dispatch_range(ords, p) {
                if let Some(d) = detail.dispatches.get(d_idx as usize) {
                    for bind in d.textures.iter().chain(&d.images) {
                        if let Some(bid) = resolve_handle_bid(
                            sc.handles,
                            sc.handle_cache,
                            view,
                            textures,
                            bind.handle,
                        ) {
                            set.insert(bid);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    set
}

fn slot_key(slot: Slot) -> u8 {
    match slot {
        Slot::Color(c) => c,
        Slot::Depth => 0xff,
    }
}

fn slot_kind_matches(a: Slot, b: Slot) -> bool {
    matches!(
        (a, b),
        (Slot::Color(_), Slot::Color(_)) | (Slot::Depth, Slot::Depth)
    )
}

pub(crate) fn clear_covers_full(
    cmd: Cmd,
    cd: &crate::detail::ClearDetail,
    guest_size: [u32; 2],
    has_stencil: bool,
) -> bool {
    let scissor_ok = cd
        .scissor
        .is_none_or(|[x, y, w, h]| x == 0 && y == 0 && w >= guest_size[0] && h >= guest_size[1]);
    if !scissor_ok {
        return false;
    }
    match cmd {
        Cmd::ClearColor { .. } => (cd.color_mask & 0xf) == 0xf,
        Cmd::ClearDepthStencil {
            keeps: ClearKeeps::Nothing,
            ..
        } => cd.depth_write && (!has_stencil || (cd.stencil_mask & 0xff) == 0xff),
        Cmd::ClearDepthStencil {
            keeps: ClearKeeps::Stencil,
            ..
        } => cd.depth_write,
        Cmd::ClearDepthStencil {
            keeps: ClearKeeps::Depth,
            ..
        } => has_stencil && (cd.stencil_mask & 0xff) == 0xff,
        _ => false,
    }
}

/// The barrier IDs that the pool table publishes: a shader can read these textures through the pool.
pub(crate) trait Published {
    /// Whether `bid` is published.
    fn holds(&self, bid: TexId) -> bool;
}

impl Published for FastSet<TexId> {
    fn holds(&self, bid: TexId) -> bool {
        self.contains(&bid)
    }
}

/// Plans deferred full-clear folding over `plan`. Callers pass `enabled = true` only when pass merging is on and
/// `nanscan`/`watch` diagnostics are off. Any intervening pass where `pass_reads_pool(q_idx)` returns true blocks
/// folding for targets whose barrier ID is published in `published_bids`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    textures: &FastMap<TexId, Res>,
    handles: Option<&FastMap<u64, crate::bindless::Resolved>>,
    view: &dyn EncodeView,
    pass_images: &[PassImages],
    mut pass_reads_pool: impl FnMut(usize) -> bool,
    published_bids: &dyn Published,
    enabled: bool,
) -> ClearFold {
    if !enabled || plan.passes.is_empty() {
        return ClearFold::empty();
    }
    let has_candidate = plan
        .passes
        .iter()
        .any(|p| p.kind == PassKind::Render && draw_range(ords, p).is_empty());
    if !has_candidate {
        return ClearFold::empty();
    }
    let n = plan.passes.len();
    let mut skip = vec![false; n];
    let mut folded: FastMap<(usize, u8), u32> = FastMap::default();
    let mut handle_cache: FastMap<u64, Option<TexId>> = FastMap::default();
    let mut seen_draws = vec![(0usize, 0u32); 1024];
    let mut seen_handles = vec![(0u64, 0u32); 1024];
    let mut seen_tex = vec![(0u64, 0u32); 256];
    let mut non_att_epoch = 0u32;
    let mut non_att_cache: Vec<Option<FastSet<TexId>>> = vec![None; n];
    let mut pool_read_cache: Vec<Option<bool>> = Vec::new();

    for p_idx in 0..n {
        let p = &plan.passes[p_idx];
        if p.kind != PassKind::Render || !draw_range(ords, p).is_empty() {
            continue;
        }
        if frame
            .gates
            .iter()
            .any(|g| g.range.start < p.cmds.end && g.range.end > p.cmds.start)
            || frame
                .gpu_conds
                .iter()
                .any(|g| g.cmds.start < p.cmds.end && g.cmds.end > p.cmds.start)
        {
            continue;
        }
        let atts = plan.attachments_of(p);
        if atts.is_empty() {
            continue;
        }
        let p_reads = plan.reads_of(p);
        let p_writes = &plan.all_writes()[p.write_range()];
        if !p_reads.is_empty()
            || !p_writes.is_empty()
            || pass_images
                .get(p_idx)
                .is_some_and(|i| !i.reads.is_empty() || !i.writes.is_empty())
        {
            continue;
        }
        let mut slot_clear = [None::<(u32, bool)>; 9];
        let mut ok_cmds = true;
        for cmd_idx in p.cmds.clone() {
            if frame.skips(cmd_idx) {
                continue;
            }
            match frame.cmds.get(cmd_idx as usize) {
                Some(Cmd::ClearColor { slot, full }) if usize::from(*slot) < 8 => {
                    let s = &mut slot_clear[usize::from(*slot)];
                    if s.is_some() {
                        ok_cmds = false;
                        break;
                    }
                    *s = Some((cmd_idx, *full));
                }
                Some(Cmd::ClearDepthStencil {
                    full,
                    keeps: ClearKeeps::Nothing | ClearKeeps::Stencil,
                }) => {
                    let s = &mut slot_clear[8];
                    if s.is_some() {
                        ok_cmds = false;
                        break;
                    }
                    *s = Some((cmd_idx, *full));
                }
                Some(Cmd::ClearDepthStencil {
                    keeps: ClearKeeps::Both,
                    ..
                })
                | Some(Cmd::SetRenderTargets(_)) => {}
                Some(
                    Cmd::ClearColor { .. }
                    | Cmd::ClearDepthStencil { .. }
                    | Cmd::Discard { .. }
                    | Cmd::Draw { .. },
                ) => {
                    ok_cmds = false;
                    break;
                }
                _ => {}
            }
        }
        if !ok_cmds {
            continue;
        }
        // Reject if P attaches aliases of the same backing texture.
        let mut p_bids: [Option<TexId>; 9] = [None; 9];
        let mut p_bid_len = 0usize;
        let mut alias_in_p = false;
        let mut tentative: Vec<(usize, Slot, u32)> = Vec::new();
        let mut all_ok = true;
        for a in atts {
            if a.is_untouched() {
                continue;
            }
            let Some(res) = textures.get(&a.tex) else {
                all_ok = false;
                break;
            };
            if res.desc.format.is_compressed() || res.desc.storage == Storage::Memoryless {
                all_ok = false;
                break;
            }
            let target_bid = res.barrier_id;
            if p_bids[..p_bid_len].contains(&Some(target_bid)) {
                alias_in_p = true;
                break;
            }
            p_bids[p_bid_len] = Some(target_bid);
            p_bid_len += 1;

            if a.store == StoreAction::DontCare {
                continue;
            }
            let clear_idx = match a.slot {
                Slot::Color(c) => slot_clear.get(usize::from(c)).copied().flatten(),
                Slot::Depth => slot_clear[8],
            };
            let Some((clear_cmd, is_full)) = clear_idx else {
                all_ok = false;
                break;
            };
            let clear_keeps = match frame.cmds.get(clear_cmd as usize) {
                Some(Cmd::ClearDepthStencil { keeps, .. }) => *keeps,
                _ => ClearKeeps::Nothing,
            };
            if is_full {
                if a.load != LoadAction::Clear || a.clear_keeps != clear_keeps {
                    all_ok = false;
                    break;
                }
            } else {
                let Ok(rec) = view.record(a.tex) else {
                    all_ok = false;
                    break;
                };
                let level = a.view.level();
                let guest_size = [
                    (rec.desc.width >> level).max(1),
                    (rec.desc.height >> level).max(1),
                ];
                let ord = ords.get(clear_cmd as usize).map_or(0, |o| o.clear as usize);
                let Some(cd) = detail.clears.get(ord) else {
                    all_ok = false;
                    break;
                };
                let Some(&cmd) = frame.cmds.get(clear_cmd as usize) else {
                    all_ok = false;
                    break;
                };
                if a.load != LoadAction::Load
                    || a.clear_keeps != ClearKeeps::Nothing
                    || !clear_covers_full(cmd, cd, guest_size, res.desc.format.has_stencil())
                {
                    all_ok = false;
                    break;
                }
            }
            let mut found = None;
            // The answer is the same for every pass after `p`: ask once, and only when a pass is looked at.
            let mut target_published = None;
            for q_idx in (p_idx + 1)..n {
                if skip[q_idx] {
                    continue;
                }
                if *target_published.get_or_insert_with(|| published_bids.holds(target_bid)) {
                    if pool_read_cache.is_empty() {
                        pool_read_cache.resize(n, None);
                    }
                    let reads =
                        *pool_read_cache[q_idx].get_or_insert_with(|| pass_reads_pool(q_idx));
                    if reads {
                        break;
                    }
                }
                let q = &plan.passes[q_idx];
                let q_atts = plan.attachments_of(q);
                let att_hits = q_atts
                    .iter()
                    .filter(|b| barrier_id(textures, b.tex) == target_bid)
                    .count();
                let non_att = non_att_cache[q_idx].get_or_insert_with(|| {
                    non_att_epoch = non_att_epoch.wrapping_add(1);
                    if non_att_epoch == 0 {
                        seen_draws.fill((0, 0));
                        seen_handles.fill((0, 0));
                        seen_tex.fill((0, 0));
                        non_att_epoch = 1;
                    }
                    let mut sc = NonAttScratch {
                        handles,
                        handle_cache: &mut handle_cache,
                        seen_draws: &mut seen_draws,
                        seen_handles: &mut seen_handles,
                        seen_tex: &mut seen_tex,
                        epoch: non_att_epoch,
                    };
                    compute_non_att_access(
                        frame,
                        plan,
                        detail,
                        ords,
                        textures,
                        view,
                        pass_images,
                        &mut sc,
                        q_idx,
                    )
                });
                let read_or_written = non_att.contains(&target_bid);
                if att_hits == 0 && !read_or_written {
                    continue;
                }
                // Stop at the very first pass touching `target_bid`.
                if q.kind == PassKind::Render
                    && att_hits == 1
                    && !read_or_written
                    && let Some(b) = q_atts
                        .iter()
                        .find(|b| barrier_id(textures, b.tex) == target_bid)
                {
                    let target_res = textures.get(&b.tex);
                    let valid = !b.is_untouched()
                        && b.tex == a.tex
                        && slot_kind_matches(a.slot, b.slot)
                        && b.view == a.view
                        && b.load == LoadAction::Load
                        && (b.flags_byte() & 0b00_1011) == 0
                        && target_res.is_some_and(|r| {
                            !r.desc.format.is_compressed() && r.desc.storage != Storage::Memoryless
                        })
                        && !folded.contains_key(&(q_idx, slot_key(b.slot)))
                        && !tentative
                            .iter()
                            .any(|&(fq, fs, _)| fq == q_idx && slot_key(fs) == slot_key(b.slot));
                    if valid {
                        found = Some((q_idx, b.slot, clear_cmd));
                    }
                }
                break;
            }
            if let Some(f) = found {
                tentative.push(f);
            } else {
                all_ok = false;
                break;
            }
        }
        if alias_in_p || !all_ok {
            continue;
        }
        skip[p_idx] = true;
        for (q_idx, slot, clear_cmd) in tentative {
            folded.insert((q_idx, slot_key(slot)), clear_cmd);
        }
    }

    ClearFold { skip, folded }
}

#[cfg(test)]
mod tests;
