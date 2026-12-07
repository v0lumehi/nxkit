//! Pre-frame GPU texture seeding for deterministic offline frame replay.

use super::*;
use crate::detail::FrameDetail;
use crate::framedump::{FrameDump, GpuTexDump};
use crate::snapshot::Snapshot;
use nxkit_metal::{DebugBlitter, Storage, Texture, TextureDesc};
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

fn desc_matches(a: &TextureDesc, b: &TextureDesc, a_samples: u32, b_samples: u32) -> bool {
    a.format == b.format
        && a.kind == b.kind
        && a.width == b.width
        && a.height == b.height
        && a.depth == b.depth
        && a.mip_levels == b.mip_levels
        && a.array_layers == b.array_layers
        && a_samples == b_samples
}

/// Pre-staged immutable GPU copies of dumped seed textures overwritten during replay.
pub(crate) struct ReplaySeedCache {
    blitter: Option<DebugBlitter>,
    backups: Vec<(TexId, Texture)>,
    skip_reseed: FastSet<TexId>,
}

impl Gpu {
    fn replay_uses(
        &mut self,
        pools: &Arc<GuestPools>,
        frame: &Frame,
        plan: &PassPlan,
        snapshot: &Snapshot,
        detail: &FrameDetail,
        scale: f32,
    ) -> FastMap<TexId, crate::textures::Use> {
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
        super::format_views::mark_format_views(
            plan,
            snapshot,
            detail,
            &self.store,
            &mut self.format_view_cache,
            &mut uses,
        );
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
            scale,
            &mut uses,
        );
        for (id, u) in &uses {
            self.store.note(*id, *u);
        }
        self.store.set_pools(pools);
        uses
    }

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
        self.replay_reset_inner(pools, dump, scale, dirty, dirty_chunks, None)
    }

    fn replay_reset_inner(
        &mut self,
        pools: &Arc<GuestPools>,
        dump: &FrameDump,
        scale: f32,
        dirty: Option<&[TexId]>,
        dirty_chunks: Option<&[usize]>,
        skip_reseed: Option<&FastSet<TexId>>,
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
        if dirty.is_some() {
            self.store.reclaim_recycled();
        }
        let reseed_only_missing = dirty.is_some();
        self.replay_seed_textures_with(
            pools,
            &dump.frame,
            &dump.plan,
            &dump.snapshot,
            &dump.detail,
            scale,
            &dump.gpu_textures,
            reseed_only_missing,
            skip_reseed,
        );
        Ok(())
    }

    /// Pre-staged immutable GPU backups of dumped seed textures touched by `dirty` writes for zero-CPU-upload resets.
    pub(crate) fn prepare_replay_seed_cache(
        &mut self,
        pools: &Arc<GuestPools>,
        dump: &FrameDump,
        scale: f32,
        dirty: &[TexId],
        dirty_chunks: &[usize],
    ) -> std::result::Result<ReplaySeedCache, String> {
        let rescaled_ids: FastSet<TexId> = dump
            .gpu_textures
            .iter()
            .filter(|gt| !gt.scaled && self.store.get(gt.id).is_some_and(|r| r.scaled))
            .map(|gt| gt.id)
            .collect();
        let mut dirty_set: FastSet<TexId> = dirty.iter().copied().collect();
        let mut dirty_bids = dirty_set.clone();
        for &id in dirty {
            if let Some(res) = self.store.get(id) {
                dirty_bids.insert(res.barrier_id);
            }
        }
        self.replay_reset_inner(
            pools,
            dump,
            scale,
            Some(dirty),
            Some(dirty_chunks),
            Some(&rescaled_ids),
        )?;
        if !rescaled_ids.is_empty() {
            let uses = self.replay_uses(
                pools,
                &dump.frame,
                &dump.plan,
                &dump.snapshot,
                &dump.detail,
                scale,
            );
            let mut to_clear = Vec::new();
            for gt in &dump.gpu_textures {
                if !rescaled_ids.contains(&gt.id) {
                    continue;
                }
                self.store.invalidate(gt.id);
                self.store.reclaim_recycled();
                let Ok(rec) = dump.snapshot.record(gt.id) else {
                    continue;
                };
                let u = uses.get(&gt.id).copied().unwrap_or_default();
                let mut stats = EncodeStats::default();
                if let Ok(res) = self.store.ensure(rec, scale, u, &mut stats) {
                    to_clear.push((gt.id, res));
                }
            }
            if !to_clear.is_empty() {
                let mut zeroer = freshzero::Zeroer::new(true);
                if let Ok(mut batch) = self.ring.begin(1) {
                    if let Some(cb) = batch.buffers().first_mut() {
                        for (_, res) in &to_clear {
                            let _ = zeroer.zero(&self.ctx, cb, res);
                        }
                    }
                    let _ = batch.submit().and_then(|s| s.wait());
                }
                for (id, _) in to_clear {
                    self.store.mark_seeded(id);
                }
            }
        }
        for &id in dirty {
            dirty_set.insert(id);
            if let Some(res) = self.store.get(id) {
                dirty_bids.insert(res.barrier_id);
            }
        }
        let blitter = DebugBlitter::new(&self.ctx);
        let mut backups = Vec::new();
        let mut pairs_tex: Vec<(TexId, Texture, Texture)> = Vec::new();
        let mut backup_bytes = 0u64;
        if blitter.is_some() {
            for (gt, bytes) in dump.gpu_textures.iter().map(|gt| {
                let b: u64 = gt.slices.iter().map(|(_, _, s)| s.len() as u64).sum();
                (gt, b)
            }) {
                let Some(live) = self.store.get(gt.id) else {
                    continue;
                };
                if !dirty_set.contains(&gt.id) && !dirty_bids.contains(&live.barrier_id) {
                    continue;
                }
                let sd = live.tex.desc();
                if sd.storage == Storage::Memoryless || sd.format.is_depth() {
                    continue;
                }
                let backup_desc = TextureDesc {
                    storage: Storage::Private,
                    shader_read: true,
                    shader_write: false,
                    render_target: false,
                    allow_views: false,
                    shader_atomic: false,
                    ..sd
                };
                let samples = live.tex.sample_count();
                let backup = if samples > 1 {
                    Texture::new_multisample(&self.ctx, backup_desc, samples)
                } else {
                    Texture::new(&self.ctx, backup_desc)
                };
                let Ok(backup) = backup else {
                    continue;
                };
                backup_bytes += bytes;
                pairs_tex.push((gt.id, live.tex.clone(), backup));
            }
        }
        if let Some(ref b) = blitter
            && !pairs_tex.is_empty()
        {
            let pairs: Vec<(&Texture, &Texture)> =
                pairs_tex.iter().map(|(_, src, dst)| (src, dst)).collect();
            let copied = b.copy_textures(&pairs);
            debug_assert_eq!(copied, pairs.len());
            backups = pairs_tex
                .into_iter()
                .map(|(id, _, dst)| (id, dst))
                .collect();
        }
        if crate::diag("hitch") {
            eprintln!(
                "DIAG hitch replay seed_cache backups={}/{} ({:.2}MiB)",
                backups.len(),
                dump.gpu_textures.len(),
                backup_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(ReplaySeedCache {
            blitter,
            backups,
            skip_reseed: rescaled_ids,
        })
    }

    /// Fast per-iteration replay reset that restores pre-staged GPU seed backups with a single GPU blit pass.
    pub(crate) fn replay_reset_fast(
        &mut self,
        pools: &Arc<GuestPools>,
        dump: &FrameDump,
        scale: f32,
        dirty: &[TexId],
        dirty_chunks: &[usize],
        cache: &ReplaySeedCache,
    ) -> std::result::Result<(), String> {
        write_guest_chunk_indices(&self.guest, &dump.chunks, Some(dirty_chunks))?;
        let mut live_match: FastMap<TexId, bool> =
            FastMap::with_capacity_and_hasher(cache.backups.len(), Default::default());
        for (id, backup) in &cache.backups {
            let matches = self.store.get(*id).is_some_and(|live| {
                desc_matches(
                    &backup.desc(),
                    &live.tex.desc(),
                    backup.sample_count(),
                    live.tex.sample_count(),
                )
            });
            live_match.insert(*id, matches);
            if !matches {
                self.store.invalidate(*id);
            }
        }
        for &id in dirty {
            let backed_match = live_match.get(&id).copied().unwrap_or(false)
                || self
                    .store
                    .get(id)
                    .is_some_and(|r| live_match.get(&r.barrier_id).copied().unwrap_or(false));
            if backed_match {
                continue;
            }
            self.store.invalidate(id);
        }
        if let Some(ref blitter) = cache.blitter
            && !cache.backups.is_empty()
        {
            let pairs: Vec<(&Texture, &Texture)> = cache
                .backups
                .iter()
                .filter(|(id, _)| live_match.get(id).copied().unwrap_or(false))
                .filter_map(|(id, backup)| self.store.get(*id).map(|live| (backup, &live.tex)))
                .collect();
            let _ = blitter.copy_textures(&pairs);
        }
        self.copyback = crate::copyback::CopyBack::default();
        self.pool_release();
        self.store.reclaim_recycled();
        self.replay_seed_textures_with(
            pools,
            &dump.frame,
            &dump.plan,
            &dump.snapshot,
            &dump.detail,
            scale,
            &dump.gpu_textures,
            true,
            Some(&cache.skip_reseed),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn replay_seed_textures_with(
        &mut self,
        pools: &Arc<GuestPools>,
        frame: &Frame,
        plan: &PassPlan,
        snapshot: &Snapshot,
        detail: &FrameDetail,
        scale: f32,
        gpu_textures: &[GpuTexDump],
        only_missing: bool,
        skip_reseed: Option<&FastSet<TexId>>,
    ) {
        if gpu_textures.is_empty() {
            return;
        }
        if only_missing
            && gpu_textures.iter().all(|gt| {
                skip_reseed.is_some_and(|s| s.contains(&gt.id)) || self.store.get(gt.id).is_some()
            })
        {
            self.store.set_pools(pools);
            return;
        }
        let uses = self.replay_uses(pools, frame, plan, snapshot, detail, scale);

        let mut stats = EncodeStats::default();
        let mut ensured: Vec<(TexId, Texture, usize)> = Vec::with_capacity(gpu_textures.len());
        for (idx, gt) in gpu_textures.iter().enumerate() {
            if skip_reseed.is_some_and(|s| s.contains(&gt.id)) {
                continue;
            }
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
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gpu) fn mark_kpass_targets(
        &self,
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        ords: &[crate::ordinal::Ordinal],
        view: &dyn crate::snapshot::EncodeView,
        scale: f32,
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
            scale,
            uses,
        );
    }
}
