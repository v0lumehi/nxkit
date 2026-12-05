//! Per-pass read/write collection (`Touch`) and pass-local `TexId` deduplication.

use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{Pass, PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use super::reads;
use super::subres::Subres;

/// The textures (and optional attachment `(level, layer)` subresources) a pass reads and writes.
#[derive(Debug, Default)]
pub(crate) struct Touch {
    /// Vertex-stage sampled reads.
    pub(crate) pre_reads: Vec<TexId>,
    /// Task/Mesh-stage sampled reads.
    pub(crate) mesh_reads: Vec<TexId>,
    /// Fragment/compute/copy whole-texture reads and image accesses.
    pub(crate) reads: Vec<TexId>,
    /// Single-subresource attachment loads.
    pub(crate) att_loads: Vec<(TexId, Subres)>,
    /// Textures (and optional `(level, layer)` subresource for attachments) that the pass writes.
    pub(crate) writes: Vec<(TexId, Option<Subres>)>,
}

/// Epoch-stamped open-addressed dedup table for `TexId`s within a single pass.
pub(super) struct SeenIds {
    slots: Vec<(u32, u32)>,
    epoch: u32,
}

impl Default for SeenIds {
    fn default() -> Self {
        Self {
            slots: vec![(0, 0); 512],
            epoch: 1,
        }
    }
}

impl SeenIds {
    fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slots.fill((0, 0));
            self.epoch = 1;
        }
    }

    fn insert(&mut self, id: TexId, vec: &[TexId]) -> bool {
        let mask = self.slots.len() - 1;
        let mut idx = (id.0.wrapping_mul(0x9e37_79b9) as usize) & mask;
        for _ in 0..8 {
            let (stored, ep) = self.slots[idx];
            if ep != self.epoch {
                self.slots[idx] = (id.0, self.epoch);
                return true;
            }
            if stored == id.0 {
                return false;
            }
            idx = (idx + 1) & mask;
        }
        !vec.contains(&id)
    }
}

#[inline]
pub(super) fn extend_unique(seen: Option<&mut SeenIds>, dst: &mut Vec<TexId>, src: &[TexId]) {
    if let Some(s) = seen {
        for &id in src {
            if s.insert(id, dst) {
                dst.push(id);
            }
        }
    } else {
        for id in src {
            if !dst.contains(id) {
                dst.push(*id);
            }
        }
    }
}

#[inline]
fn extend_pool_unique(
    seen: Option<&mut SeenIds>,
    dst: &mut Vec<TexId>,
    src: &[TexId],
    pr: &reads::ReadsScratch,
    pool_kinds: u8,
) {
    if pool_kinds == 0 || pool_kinds == reads::POOL_KIND_ALL {
        extend_unique(seen, dst, src);
        return;
    }
    if let Some(s) = seen {
        for &id in src {
            if pr.matches_pool_kind(id, pool_kinds) && s.insert(id, dst) {
                dst.push(id);
            }
        }
    } else {
        for &id in src {
            if pr.matches_pool_kind(id, pool_kinds) && !dst.contains(&id) {
                dst.push(id);
            }
        }
    }
}

#[inline]
fn push_unique(seen: Option<&mut SeenIds>, dst: &mut Vec<TexId>, id: TexId) {
    let add = match seen {
        Some(s) => s.insert(id, dst),
        None => !dst.contains(&id),
    };
    if add {
        dst.push(id);
    }
}

/// Populates `out` with the textures a pass reads and writes, reusing its existing buffers.
#[allow(clippy::too_many_arguments)]
pub(super) fn touch_into_seen(
    out: &mut Touch,
    mut seen_pre: Option<&mut SeenIds>,
    mut seen_mesh: Option<&mut SeenIds>,
    mut seen_reads: Option<&mut SeenIds>,
    frame: &Frame,
    plan: &PassPlan,
    p: &Pass,
    clear_fold: &crate::clearfold::ClearFold,
    pass_idx: usize,
    pass_reads: Option<&reads::ReadsScratch>,
    images: &[crate::images::PassImages],
    depth_ro: &[bool],
) {
    out.pre_reads.clear();
    out.mesh_reads.clear();
    out.reads.clear();
    out.att_loads.clear();
    out.writes.clear();
    if let Some(s) = seen_pre.as_deref_mut() {
        s.clear();
    }
    if let Some(s) = seen_mesh.as_deref_mut() {
        s.clear();
    }
    if let Some(s) = seen_reads.as_deref_mut() {
        s.clear();
    }
    let vs_bar = p.kind == PassKind::Render && crate::diag::knob_on(crate::diag::KnobBits::VS_BAR);
    if let Some(pr) = pass_reads
        && let Some(meta) = pr.pass(pass_idx)
    {
        if meta.pre_frag_fallback {
            extend_pool_unique(
                seen_pre.as_deref_mut(),
                &mut out.pre_reads,
                plan.reads_of(p),
                pr,
                if vs_bar { 0 } else { meta.pre_frag_pool_kinds },
            );
            extend_unique(
                seen_pre.as_deref_mut(),
                &mut out.pre_reads,
                pr.pre_frag_reads(meta),
            );
        } else if vs_bar {
            extend_unique(
                seen_pre.as_deref_mut(),
                &mut out.pre_reads,
                plan.reads_of(p),
            );
            extend_unique(
                seen_pre.as_deref_mut(),
                &mut out.pre_reads,
                pr.pre_frag_reads(meta),
            );
        } else {
            extend_unique(
                seen_pre.as_deref_mut(),
                &mut out.pre_reads,
                pr.pre_frag_reads(meta),
            );
        }
        if vs_bar {
            extend_unique(
                seen_pre.as_deref_mut(),
                &mut out.pre_reads,
                pr.frag_reads(meta),
            );
            if meta.mesh_samples {
                extend_unique(
                    seen_mesh.as_deref_mut(),
                    &mut out.mesh_reads,
                    plan.reads_of(p),
                );
            }
        }
        if meta.mesh_fallback {
            extend_pool_unique(
                seen_mesh.as_deref_mut(),
                &mut out.mesh_reads,
                plan.reads_of(p),
                pr,
                meta.mesh_pool_kinds,
            );
        }
        extend_unique(seen_mesh, &mut out.mesh_reads, pr.mesh_reads(meta));
        if !vs_bar {
            let frag_fb = meta.use_plan_fallback
                && (meta.frag_pool_kinds != 0 || (!meta.pre_frag_fallback && !meta.mesh_fallback));
            if frag_fb {
                extend_pool_unique(
                    seen_reads.as_deref_mut(),
                    &mut out.reads,
                    plan.reads_of(p),
                    pr,
                    meta.frag_pool_kinds,
                );
            }
            extend_unique(
                seen_reads.as_deref_mut(),
                &mut out.reads,
                pr.frag_reads(meta),
            );
        }
    } else if p.kind == PassKind::Render {
        extend_unique(seen_pre, &mut out.pre_reads, plan.reads_of(p));
    } else {
        extend_unique(seen_reads.as_deref_mut(), &mut out.reads, plan.reads_of(p));
    }
    for a in plan.attachments_of(p) {
        if a.is_untouched() {
            continue;
        }
        let sub = (a.view.level() as u16, a.view.layer() as u16);
        let ro_depth = a.slot == nxkit_nvn::passes::Slot::Depth
            && depth_ro.get(pass_idx).copied().unwrap_or(false);
        if !ro_depth {
            out.writes.push((a.tex, Some(sub)));
        }
        if a.loads_old() && clear_fold.folded_clear(pass_idx, a.slot).is_none() {
            out.att_loads.push((a.tex, sub));
        }
    }
    for i in p.cmds.clone() {
        match frame.cmds.get(i as usize) {
            Some(Cmd::Dispatch { writes, .. }) => {
                if images.get(pass_idx).is_none_or(|x| x.conservative_writes) {
                    out.writes
                        .extend(frame.list(*writes).iter().map(|&id| (id, None)));
                }
            }
            Some(Cmd::Copy { src, dst }) => {
                if let Some(id) = src {
                    push_unique(seen_reads.as_deref_mut(), &mut out.reads, *id);
                }
                if let Some(id) = dst {
                    out.writes.push((*id, None));
                }
            }
            Some(Cmd::Downsample { dst, .. }) => out.writes.push((*dst, None)),
            _ => {}
        }
    }
}

/// What a pass reads and writes.
pub(crate) fn touch(frame: &Frame, plan: &PassPlan, p: &Pass) -> Touch {
    let mut t = Touch::default();
    let empty = crate::clearfold::ClearFold::empty();
    touch_into_seen(
        &mut t,
        None,
        None,
        None,
        frame,
        plan,
        p,
        &empty,
        0,
        None,
        &[],
        &[],
    );
    t
}
