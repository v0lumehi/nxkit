//! Pre-frame GPU texture seeding for deterministic offline frame replay.

use super::*;
use crate::detail::FrameDetail;
use crate::framedump::{FrameDump, GpuTexDump};
use crate::snapshot::Snapshot;
use nxkit_metal::{GuestSpace, Texture};
use nxkit_nvn::frame::Frame;
use nxkit_nvn::passes::PassPlan;

pub(crate) fn write_guest_chunks(
    space: &GuestSpace,
    chunks: &[(u64, Vec<u8>)],
) -> std::result::Result<(), String> {
    write_guest_chunk_indices(space, chunks, None)
}

pub(crate) fn write_guest_chunk_indices(
    space: &GuestSpace,
    chunks: &[(u64, Vec<u8>)],
    indices: Option<&[usize]>,
) -> std::result::Result<(), String> {
    let base = space.address_map().gpu_base();
    let write_one = |addr: u64, data: &[u8]| -> std::result::Result<(), String> {
        let Some(off) = addr.checked_sub(base) else {
            return Ok(());
        };
        if off
            .checked_add(data.len() as u64)
            .is_some_and(|e| e <= space.len())
        {
            space
                .write(off, data)
                .map_err(|e| format!("write chunk {addr:#x}: {e}"))?;
        }
        Ok(())
    };
    match indices {
        None => {
            for (addr, data) in chunks {
                write_one(*addr, data)?;
            }
        }
        Some(idxs) => {
            for &i in idxs {
                if let Some((addr, data)) = chunks.get(i) {
                    write_one(*addr, data)?;
                }
            }
        }
    }
    Ok(())
}

/// Returns indices of guest chunks whose contents in `space` differ from `chunks`.
pub(crate) fn diff_guest_chunks(space: &GuestSpace, chunks: &[(u64, Vec<u8>)]) -> Vec<usize> {
    let base = space.address_map().gpu_base();
    let mut dirty = Vec::new();
    let mut buf = Vec::new();
    for (i, (addr, data)) in chunks.iter().enumerate() {
        let Some(off) = addr.checked_sub(base) else {
            continue;
        };
        if !off
            .checked_add(data.len() as u64)
            .is_some_and(|e| e <= space.len())
        {
            continue;
        }
        buf.resize(data.len(), 0);
        if space.read(off, &mut buf).is_err() || buf.as_slice() != data.as_slice() {
            dirty.push(i);
        }
    }
    dirty
}

impl Gpu {
    /// Restores dumped guest memory chunks, resets mutable texture/copyback state, and seeds dumped GPU textures.
    ///
    /// When `dirty` is `None` (warmup), the whole [`TextureStore`] is reset. On subsequent iterations (`Some(ids)`),
    /// only GPU-written textures are invalidated so immutable guest-backed asset textures stay cached without
    /// re-deswizzling every iteration.
    pub(crate) fn replay_reset(
        &mut self,
        pools: &Arc<GuestPools>,
        dump: &FrameDump,
        scale: f32,
        dirty: Option<&[TexId]>,
        dirty_chunks: Option<&[usize]>,
    ) -> std::result::Result<(), String> {
        write_guest_chunk_indices(&self.guest, &dump.chunks, dirty_chunks)?;
        match dirty {
            None => self.store.reset_for_replay(),
            Some(ids) => {
                for &id in ids {
                    self.store.invalidate(id);
                }
            }
        }
        self.copyback = crate::copyback::CopyBack::default();
        self.pool_release();
        let reseed_only_missing = dirty.is_some();
        self.replay_seed_textures(
            pools,
            &dump.frame,
            &dump.plan,
            &dump.snapshot,
            &dump.detail,
            scale,
            &dump.gpu_textures,
            reseed_only_missing,
        );
        Ok(())
    }
    /// Ensures all dumped GPU textures exist with the exact `Use` flags expected by `encode_frame`, uploads all slices
    /// in a single batched blit command buffer, and clears `fresh` so `encode_frame` keeps the seeded pixels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay_seed_textures(
        &mut self,
        pools: &Arc<GuestPools>,
        frame: &Frame,
        plan: &PassPlan,
        snapshot: &Snapshot,
        detail: &FrameDetail,
        scale: f32,
        gpu_textures: &[GpuTexDump],
        only_missing: bool,
    ) {
        if gpu_textures.is_empty() {
            return;
        }
        if only_missing
            && gpu_textures
                .iter()
                .all(|gt| self.store.get(gt.id).is_some())
        {
            self.store.set_pools(pools);
            return;
        }
        let mut uses = collect_uses(frame, plan, &detail.copies);
        let image_uses = crate::images::uses(
            &mut self.img_decl,
            &mut self.img_scratch,
            &self.programs,
            snapshot,
            detail,
        );
        for id in &image_uses.all {
            let u = uses.entry(*id).or_default();
            u.memoryless = false;
            u.atomic |= image_uses.atomic.contains(id);
            u.image_write |= image_uses.written.contains(id);
            u.shader_img_write |= image_uses.written.contains(id);
            u.format_view |= image_uses.format_view.contains(id);
        }
        super::format_views::mark_format_views(plan, snapshot, detail, &self.store, &mut uses);
        self.pin_copyback_targets(plan, snapshot, &mut uses);
        let ords = crate::ordinal::ordinals(frame);
        crate::kpass::mark_target_uses(
            frame,
            plan,
            detail,
            &ords,
            &self.programs,
            &self.store,
            snapshot,
            &mut uses,
        );
        for (id, u) in &uses {
            self.store.note(*id, *u);
        }
        self.store.set_pools(pools);

        let mut stats = EncodeStats::default();
        let mut ensured: Vec<(TexId, Texture, usize)> = Vec::with_capacity(gpu_textures.len());
        for (idx, gt) in gpu_textures.iter().enumerate() {
            if only_missing && self.store.get(gt.id).is_some() {
                continue;
            }
            let Ok(rec) = snapshot.record(gt.id) else {
                continue;
            };
            let u = uses.get(&gt.id).copied().unwrap_or_default();
            let eff_scale = if gt.scaled { scale } else { 1.0 };
            let Ok(res) = self.store.ensure(rec, eff_scale, u, &mut stats) else {
                continue;
            };
            ensured.push((gt.id, res.tex, idx));
        }

        let mut uploads: Vec<(&Texture, u32, u32, &[u8])> = Vec::new();
        for &(_, ref tex, idx) in &ensured {
            for (level, slice, bytes) in &gpu_textures[idx].slices {
                uploads.push((tex, *level, *slice, bytes.as_slice()));
            }
        }
        let _ = Texture::debug_write_images(&self.ctx, &uploads);
        for (id, _, _) in ensured {
            self.store.mark_seeded(id);
        }
    }

    /// Marks eligible `kpass` targets with `u.image_write = true` before texture creation.
    pub(in crate::gpu) fn mark_kpass_targets(
        &self,
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        ords: &[crate::ordinal::Ordinal],
        view: &dyn crate::snapshot::EncodeView,
        uses: &mut crate::fastmap::FastMap<TexId, crate::textures::Use>,
    ) {
        crate::kpass::mark_target_uses(
            frame,
            plan,
            detail,
            ords,
            &self.programs,
            &self.store,
            view,
            uses,
        );
    }
}
