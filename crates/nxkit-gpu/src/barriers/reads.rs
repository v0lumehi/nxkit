//! Shader-accurate sampled texture reads and pre-fragment sampling flags per pass.
//!
//! `nxkit-nvn::passes::PassPlan::reads_of` gathers every texture bound in guest registers across a pass, including
//! sticky leftovers from earlier draws or dispatches that the active shader does not declare. This module filters each
//! draw's and dispatch's bound handles against its loaded shader declarations (`BindKind::Tex`) split by pre-fragment
//! (`Vertex`/`Task`/`Mesh`) vs `Fragment`/`Compute` stages, while falling back conservatively to `PassPlan::reads_of`
//! whenever a shader uses a bindless `tex_pool`, fails to load, or is owned by a `native` plan.

use std::sync::Arc;

use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{Pass, PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use crate::bindless::Resolved;
mod decls;
#[cfg(test)]
use crate::detail::TextureBind;
use crate::detail::{FrameDetail, Stage};
use crate::fastmap::FastMap;
use crate::ordinal::Ordinal;
#[cfg(test)]
use crate::programs::BindKind;
use crate::programs::Programs;
#[cfg(test)]
pub(crate) use decls::StageTexDecl;
use decls::{ComboTexInfo, StageSlot, build_combo};
pub(crate) use decls::{POOL_KIND_ALL, TexDecls, texture_kind_bit};

const SEEN_DRAWS_LEN: usize = 1024;
const SEEN_TEX_LEN: usize = 256;
const FRAG_SLOTS: usize = 512;
const PRE_SLOTS: usize = 128;

/// Per-pass metadata pointing into [`ReadsScratch::flat_reads`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PassReadMeta {
    /// Start offset into [`ReadsScratch::flat_reads`] for fragment (or compute) sampled reads.
    pub(crate) frag_start: u32,
    /// Number of fragment (or compute) sampled reads.
    pub(crate) frag_len: u32,
    /// Start offset into [`ReadsScratch::flat_reads`] for vertex-stage sampled reads.
    pub(crate) pre_frag_start: u32,
    /// Number of vertex-stage sampled reads.
    pub(crate) pre_frag_len: u32,
    /// Start offset into [`ReadsScratch::flat_reads`] for task/mesh-stage sampled reads.
    pub(crate) mesh_start: u32,
    /// Number of task/mesh-stage sampled reads.
    pub(crate) mesh_len: u32,
    /// True when `barriers.rs` must merge `PassPlan::reads_of(p)` for fragment/compute reads.
    pub(crate) use_plan_fallback: bool,
    /// True when `barriers.rs` must also treat `PassPlan::reads_of(p)` as vertex-stage reads.
    pub(crate) pre_frag_fallback: bool,
    /// True when `barriers.rs` must also treat `PassPlan::reads_of(p)` as task/mesh-stage reads.
    pub(crate) mesh_fallback: bool,
    /// Backing [`nxkit_metal::TextureKind`] bitmask for fragment/compute `tex_pool` fallback (`0` = none or `ALL`).
    pub(crate) frag_pool_kinds: u8,
    /// Backing [`nxkit_metal::TextureKind`] bitmask for vertex `tex_pool` fallback (`0` = none or `ALL`).
    pub(crate) pre_frag_pool_kinds: u8,
    /// Backing [`nxkit_metal::TextureKind`] bitmask for task/mesh `tex_pool` fallback (`0` = none or `ALL`).
    pub(crate) mesh_pool_kinds: u8,
    /// True when a `Task` or `Mesh` stage declares any texture/image/pool access or falls back.
    pub(crate) mesh_samples: bool,
}

type SeenTexKey = (usize, (usize, usize, usize, usize), u32);

/// Reusable per-frame scratch storage for [`collect`].
pub(crate) struct ReadsScratch {
    /// Metadata for each pass in the current frame's `PassPlan`.
    pub(crate) passes: Vec<PassReadMeta>,
    /// Flat backing storage for all per-pass fragment/compute, vertex, and task/mesh `TexId` slices.
    pub(crate) flat_reads: Vec<TexId>,
    /// Backing [`nxkit_metal::TextureKind`] bit per `TexId` for filtering `tex_pool` fallbacks in `touch.rs`.
    pub(crate) tex_kinds: FastMap<TexId, u8>,
    pre_buf: Vec<TexId>,
    mesh_buf: Vec<TexId>,
    idx_map: FastMap<(usize, bool), StageSlot>,
    combo_cache: FastMap<(usize, usize, usize, usize), ComboTexInfo>,
    seen_draws: Vec<(usize, u32)>,
    seen_tex: Vec<SeenTexKey>,
    seen_handles_frag: Vec<(u64, u32)>,
    seen_handles_pre: Vec<(u64, u32)>,
    seen_handles_mesh: Vec<(u64, u32)>,
    seen_tex_frag: Vec<(u32, u32)>,
    seen_tex_pre: Vec<(u32, u32)>,
    seen_tex_mesh: Vec<(u32, u32)>,
    epoch: u32,
}

impl Default for ReadsScratch {
    fn default() -> Self {
        Self {
            passes: Vec::new(),
            flat_reads: Vec::new(),
            tex_kinds: FastMap::default(),
            pre_buf: Vec::new(),
            mesh_buf: Vec::new(),
            idx_map: FastMap::default(),
            combo_cache: FastMap::default(),
            seen_draws: vec![(0, 0); SEEN_DRAWS_LEN],
            seen_tex: vec![(0, (0, 0, 0, 0), 0); SEEN_TEX_LEN],
            seen_handles_frag: vec![(0, 0); FRAG_SLOTS],
            seen_handles_pre: vec![(0, 0); PRE_SLOTS],
            seen_handles_mesh: vec![(0, 0); PRE_SLOTS],
            seen_tex_frag: vec![(0, 0); FRAG_SLOTS],
            seen_tex_pre: vec![(0, 0); PRE_SLOTS],
            seen_tex_mesh: vec![(0, 0); PRE_SLOTS],
            epoch: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum ReadBucket {
    Frag,
    Vertex,
    Mesh,
}

impl ReadsScratch {
    /// Populates `tex_kinds` from the realized frame texture map for `TextureKind`-filtered `tex_pool` fallbacks.
    pub(crate) fn set_tex_kinds(&mut self, textures: &FastMap<TexId, crate::textures::Res>) {
        self.tex_kinds.clear();
        self.tex_kinds.reserve(textures.len());
        for (&id, res) in textures {
            self.tex_kinds.insert(id, texture_kind_bit(res.desc.kind));
        }
    }

    /// Returns whether `id` matches `mask` (returns `true` conservatively when `mask == 0` or `id` is unrealized).
    #[inline]
    pub(crate) fn matches_pool_kind(&self, id: TexId, mask: u8) -> bool {
        mask == 0 || self.tex_kinds.get(&id).is_none_or(|&b| (b & mask) != 0)
    }

    /// Returns metadata for pass `idx` when populated.
    #[inline]
    pub(crate) fn pass(&self, idx: usize) -> Option<&PassReadMeta> {
        self.passes.get(idx)
    }

    /// Returns the resolved fragment/compute sampled texture ids for `m`.
    #[inline]
    pub(crate) fn frag_reads(&self, m: &PassReadMeta) -> &[TexId] {
        let s = m.frag_start as usize;
        &self.flat_reads[s..s + m.frag_len as usize]
    }

    /// Returns the resolved vertex-stage sampled texture ids for `m`.
    #[inline]
    pub(crate) fn pre_frag_reads(&self, m: &PassReadMeta) -> &[TexId] {
        let s = m.pre_frag_start as usize;
        &self.flat_reads[s..s + m.pre_frag_len as usize]
    }

    /// Returns the resolved task/mesh-stage sampled texture ids for `m`.
    #[inline]
    pub(crate) fn mesh_reads(&self, m: &PassReadMeta) -> &[TexId] {
        let s = m.mesh_start as usize;
        &self.flat_reads[s..s + m.mesh_len as usize]
    }

    fn next_epoch(&mut self) -> u32 {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen_draws.fill((0, 0));
            self.seen_tex.fill((0, (0, 0, 0, 0), 0));
            self.seen_handles_frag.fill((0, 0));
            self.seen_handles_pre.fill((0, 0));
            self.seen_handles_mesh.fill((0, 0));
            self.seen_tex_frag.fill((0, 0));
            self.seen_tex_pre.fill((0, 0));
            self.seen_tex_mesh.fill((0, 0));
            self.epoch = 1;
        }
        self.epoch
    }

    fn decl_slot(
        &mut self,
        cache: &mut TexDecls,
        programs: &Programs,
        key: Option<&str>,
        vertex: bool,
    ) -> StageSlot {
        let Some(k) = key.filter(|k| !k.is_empty()) else {
            return StageSlot::Absent;
        };
        let ptr = k.as_ptr() as usize;
        if let Some(&slot) = self.idx_map.get(&(ptr, vertex)) {
            return slot;
        }
        let slot = cache.lookup_or_load(programs, k, vertex);
        self.idx_map.insert((ptr, vertex), slot);
        slot
    }

    #[inline]
    fn resolve(
        &mut self,
        handle: u64,
        handles: &FastMap<u64, Resolved>,
        bucket: ReadBucket,
        epoch: u32,
    ) {
        if handle == 0 {
            return;
        }
        let (seen_h, seen_t, out) = match bucket {
            ReadBucket::Vertex => (
                &mut self.seen_handles_pre,
                &mut self.seen_tex_pre,
                &mut self.pre_buf,
            ),
            ReadBucket::Mesh => (
                &mut self.seen_handles_mesh,
                &mut self.seen_tex_mesh,
                &mut self.mesh_buf,
            ),
            ReadBucket::Frag => (
                &mut self.seen_handles_frag,
                &mut self.seen_tex_frag,
                &mut self.flat_reads,
            ),
        };
        if !handle_seen(seen_h, epoch, handle)
            && let Some(id) = handles.get(&handle).and_then(|r| r.tex_id)
        {
            push_unique_tex(out, seen_t, epoch, id);
        }
    }
}

#[inline]
fn handle_seen(seen: &mut [(u64, u32)], epoch: u32, handle: u64) -> bool {
    let slot = ((handle.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize) & (seen.len() - 1);
    if seen[slot] == (handle, epoch) {
        return true;
    }
    seen[slot] = (handle, epoch);
    false
}

#[inline]
fn push_unique_tex(out: &mut Vec<TexId>, seen: &mut [(u32, u32)], epoch: u32, id: TexId) {
    let slot =
        ((u64::from(id.0).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) as usize) & (seen.len() - 1);
    if seen[slot] == (id.0, epoch) {
        return;
    }
    seen[slot] = (id.0, epoch);
    out.push(id);
}

#[cfg(test)]
fn resolve_binds(
    binds: &[TextureBind],
    stage: Stage,
    decl: &StageTexDecl,
    handles: &FastMap<u64, Resolved>,
    out: &mut Vec<TexId>,
) {
    let mut seen_h = vec![(0u64, 0u32); FRAG_SLOTS];
    let mut seen_t = vec![(0u32, 0u32); FRAG_SLOTS];
    for t in binds {
        if t.stage == stage
            && t.handle != 0
            && decl.has_slot(t.slot)
            && !handle_seen(&mut seen_h, 1, t.handle)
            && let Some(id) = handles.get(&t.handle).and_then(|r| r.tex_id)
        {
            push_unique_tex(out, &mut seen_t, 1, id);
        }
    }
}

fn collect_render_pass(
    p: &Pass,
    detail: &FrameDetail,
    ords: &[Ordinal],
    handles: &FastMap<u64, Resolved>,
    cache: &mut TexDecls,
    programs: &Programs,
    scratch: &mut ReadsScratch,
) -> PassReadMeta {
    let frag_start = scratch.flat_reads.len() as u32;
    let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
    let end = ords
        .get(p.cmds.end as usize)
        .map_or(first, |o| o.draw as usize)
        .max(first);
    let Some(draws) = detail.draws.get(first..end) else {
        return PassReadMeta {
            frag_start,
            frag_len: 0,
            pre_frag_start: frag_start,
            pre_frag_len: 0,
            mesh_start: frag_start,
            mesh_len: 0,
            use_plan_fallback: true,
            pre_frag_fallback: true,
            mesh_fallback: true,
            frag_pool_kinds: POOL_KIND_ALL,
            pre_frag_pool_kinds: POOL_KIND_ALL,
            mesh_pool_kinds: POOL_KIND_ALL,
            mesh_samples: true,
        };
    };
    let epoch = scratch.next_epoch();
    scratch.pre_buf.clear();
    scratch.mesh_buf.clear();
    let key_ptr = |k: Option<&Arc<str>>| {
        k.filter(|k| !k.is_empty())
            .map_or(0, |k| Arc::as_ptr(k).cast::<u8>() as usize)
    };
    let mut prev_ptr = 0usize;
    let mut prev_tex: (usize, usize, (usize, usize, usize, usize)) = (0, 0, (0, 0, 0, 0));
    let mut last_combo: Option<((usize, usize, usize, usize), ComboTexInfo)> = None;
    let (mut use_plan_fallback, mut pre_frag_fallback, mut mesh_fallback, mut mesh_samples) =
        (false, false, false, false);
    let (mut frag_pool_kinds, mut pre_frag_pool_kinds, mut mesh_pool_kinds) = (0u8, 0u8, 0u8);

    for d in draws {
        let ptr = Arc::as_ptr(d) as usize;
        if ptr == prev_ptr {
            continue;
        }
        prev_ptr = ptr;
        let dslot = ((ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize
            & (SEEN_DRAWS_LEN - 1);
        if scratch.seen_draws[dslot] == (ptr, epoch) {
            continue;
        }
        scratch.seen_draws[dslot] = (ptr, epoch);

        let prg = &d.program;
        let combo = (
            key_ptr(Some(&prg.vertex)),
            key_ptr(prg.fragment.as_ref()),
            key_ptr(prg.task.as_ref()),
            key_ptr(prg.mesh.as_ref()),
        );
        let info = if let Some((_, i)) = last_combo.filter(|(c, _)| *c == combo) {
            i
        } else if let Some(&cached) = scratch.combo_cache.get(&combo) {
            last_combo = Some((combo, cached));
            cached
        } else {
            let computed = build_combo(cache, programs, &mut scratch.idx_map, prg);
            scratch.combo_cache.insert(combo, computed);
            last_combo = Some((combo, computed));
            computed
        };

        use_plan_fallback |= info.use_plan_fallback;
        pre_frag_fallback |= info.pre_frag_fallback;
        mesh_fallback |= info.mesh_fallback;
        frag_pool_kinds |= info.frag_pool_kinds;
        pre_frag_pool_kinds |= info.pre_frag_pool_kinds;
        mesh_pool_kinds |= info.mesh_pool_kinds;
        mesh_samples |= info.mesh_samples;
        if d.textures.is_empty() || (!info.any_frag_slots && !info.any_pre_slots) {
            continue;
        }
        let tex_id = if d.tex_gen != 0 {
            d.tex_gen as usize
        } else {
            d.textures.as_ptr() as usize
        };
        let tex_slice = (tex_id, d.textures.len(), combo);
        if tex_slice == prev_tex {
            continue;
        }
        prev_tex = tex_slice;
        let tslot = (tex_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) & (SEEN_TEX_LEN - 1);
        if scratch.seen_tex[tslot] == (tex_id, combo, epoch) {
            continue;
        }
        scratch.seen_tex[tslot] = (tex_id, combo, epoch);

        let filter_frag = info.frag_pool_kinds == 0;
        let filter_vs = !info.pre_frag_fallback;
        let filter_mesh = !info.mesh_fallback;
        let any_pre = info.any_pre_slots;
        let binds = if !any_pre
            && filter_vs
            && filter_mesh
            && usize::from(d.frag_tex_start) <= d.textures.len()
        {
            &d.textures[usize::from(d.frag_tex_start)..]
        } else {
            &d.textures[..]
        };
        for t in binds {
            if t.handle == 0 {
                continue;
            }
            let (bucket, si, filter) = match t.stage {
                Stage::Fragment => (ReadBucket::Frag, 1, filter_frag),
                Stage::Vertex if any_pre || !filter_vs => (ReadBucket::Vertex, 0, filter_vs),
                Stage::Task if any_pre || !filter_mesh => (ReadBucket::Mesh, 2, filter_mesh),
                Stage::Mesh if any_pre || !filter_mesh => (ReadBucket::Mesh, 3, filter_mesh),
                _ => continue,
            };
            let want = if filter {
                if t.slot < 64 {
                    (info.stage_mask[si] & (1u64 << t.slot)) != 0
                } else {
                    (info.has_high_mask & (1u8 << si)) != 0
                        && matches!(info.stages[si], StageSlot::Decl(i) if cache.arena[i].has_slot(t.slot))
                }
            } else {
                t.slot >= crate::ubotex::SLOT_BASE
            };
            if want {
                scratch.resolve(t.handle, handles, bucket, epoch);
            }
        }
    }

    let frag_len = (scratch.flat_reads.len() as u32) - frag_start;
    let pre_frag_start = scratch.flat_reads.len() as u32;
    let pre_frag_len = scratch.pre_buf.len() as u32;
    if !scratch.pre_buf.is_empty() {
        scratch.flat_reads.extend_from_slice(&scratch.pre_buf);
    }
    let mesh_start = scratch.flat_reads.len() as u32;
    let mesh_len = scratch.mesh_buf.len() as u32;
    if !scratch.mesh_buf.is_empty() {
        scratch.flat_reads.extend_from_slice(&scratch.mesh_buf);
    }
    PassReadMeta {
        frag_start,
        frag_len,
        pre_frag_start,
        pre_frag_len,
        mesh_start,
        mesh_len,
        use_plan_fallback,
        pre_frag_fallback,
        mesh_fallback,
        frag_pool_kinds,
        pre_frag_pool_kinds,
        mesh_pool_kinds,
        mesh_samples,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_compute_pass(
    frame: &Frame,
    p: &Pass,
    detail: &FrameDetail,
    ords: &[Ordinal],
    handles: &FastMap<u64, Resolved>,
    cache: &mut TexDecls,
    programs: &Programs,
    is_native: &dyn Fn(u32) -> bool,
    scratch: &mut ReadsScratch,
) -> PassReadMeta {
    let frag_start = scratch.flat_reads.len() as u32;
    let epoch = scratch.next_epoch();
    let mut use_plan_fallback = false;
    let mut frag_pool_kinds = 0u8;
    for cmd_idx in p.cmds.clone() {
        if !matches!(frame.cmds.get(cmd_idx as usize), Some(Cmd::Dispatch { .. })) {
            continue;
        }
        let Some(ord) = ords.get(cmd_idx as usize).map(|o| o.dispatch) else {
            use_plan_fallback = true;
            frag_pool_kinds |= POOL_KIND_ALL;
            continue;
        };
        if is_native(ord) {
            use_plan_fallback = true;
            frag_pool_kinds |= POOL_KIND_ALL;
            continue;
        }
        let Some(dd) = detail.dispatches.get(ord as usize) else {
            use_plan_fallback = true;
            frag_pool_kinds |= POOL_KIND_ALL;
            continue;
        };
        if dd.program.is_empty() {
            use_plan_fallback = true;
            frag_pool_kinds |= POOL_KIND_ALL;
            continue;
        }
        let slot = scratch.decl_slot(cache, programs, Some(dd.program.as_str()), false);
        match slot {
            StageSlot::Decl(i) if !cache.arena[i].binds_pool => {
                for t in &dd.textures {
                    if t.stage == Stage::Compute && cache.arena[i].has_slot(t.slot) {
                        scratch.resolve(t.handle, handles, ReadBucket::Frag, epoch);
                    }
                }
            }
            StageSlot::Decl(i) => {
                use_plan_fallback = true;
                let pk = cache.arena[i].pool_kinds;
                frag_pool_kinds |= if pk == 0 { POOL_KIND_ALL } else { pk };
                for t in &dd.textures {
                    if t.stage == Stage::Compute && t.slot >= crate::ubotex::SLOT_BASE {
                        scratch.resolve(t.handle, handles, ReadBucket::Frag, epoch);
                    }
                }
            }
            _ => {
                use_plan_fallback = true;
                frag_pool_kinds |= POOL_KIND_ALL;
                for t in &dd.textures {
                    if t.stage == Stage::Compute && t.slot >= crate::ubotex::SLOT_BASE {
                        scratch.resolve(t.handle, handles, ReadBucket::Frag, epoch);
                    }
                }
            }
        }
    }
    let end = scratch.flat_reads.len() as u32;
    PassReadMeta {
        frag_start,
        frag_len: end - frag_start,
        pre_frag_start: end,
        pre_frag_len: 0,
        mesh_start: end,
        mesh_len: 0,
        use_plan_fallback,
        pre_frag_fallback: false,
        mesh_fallback: false,
        frag_pool_kinds,
        pre_frag_pool_kinds: 0,
        mesh_pool_kinds: 0,
        mesh_samples: false,
    }
}

/// Computes per-pass shader-accurate sampled texture reads split into pre-fragment and fragment stages.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    handles: &FastMap<u64, Resolved>,
    programs: &Programs,
    cache: &mut TexDecls,
    scratch: &mut ReadsScratch,
    is_native: impl Fn(u32) -> bool,
) {
    scratch.passes.clear();
    scratch.passes.reserve(plan.passes.len());
    scratch.flat_reads.clear();
    scratch.idx_map.clear();
    scratch.combo_cache.clear();
    for p in &plan.passes {
        let meta = match p.kind {
            PassKind::Render => {
                collect_render_pass(p, detail, ords, handles, cache, programs, scratch)
            }
            PassKind::Compute => collect_compute_pass(
                frame, p, detail, ords, handles, cache, programs, &is_native, scratch,
            ),
            _ => PassReadMeta::default(),
        };
        scratch.passes.push(meta);
    }
}

#[cfg(test)]
#[path = "reads_tests.rs"]
mod tests;
