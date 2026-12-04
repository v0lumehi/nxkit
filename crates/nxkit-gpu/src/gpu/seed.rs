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
    let base = space.address_map().gpu_base();
    for (addr, data) in chunks {
        let Some(off) = addr.checked_sub(base) else {
            continue;
        };
        if off
            .checked_add(data.len() as u64)
            .is_some_and(|e| e <= space.len())
        {
            space
                .write(off, data)
                .map_err(|e| format!("write chunk {addr:#x}: {e}"))?;
        }
    }
    Ok(())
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
    ) -> std::result::Result<(), String> {
        write_guest_chunks(&self.guest, &dump.chunks)?;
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
        self.replay_seed_textures(
            pools,
            &dump.frame,
            &dump.plan,
            &dump.snapshot,
            &dump.detail,
            scale,
            &dump.gpu_textures,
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
    ) {
        if gpu_textures.is_empty() {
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
