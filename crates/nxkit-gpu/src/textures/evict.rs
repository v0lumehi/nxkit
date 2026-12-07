//! Dropping the Metal textures that nothing has used for a while.
//!
//! Every guest texture has a private Metal copy of about its size, and the guest copy stays in guest memory. A texture
//! that the game uploaded once and does not draw any more holds that Metal copy for nothing. The store notes in which
//! frame each Metal texture was last used, and every [`SCAN_EVERY`] frames it drops the ones that were not used for
//! `NXKIT_TEX_EVICT` frames (default 600, about 10 s, 0 turns it off), when the guest copy is the current one. The
//! texture is made again, and uploaded again, when the game uses it later.
//!
//! A texture whose Metal copy may be newer than the guest copy never goes: a render target (an attachment at any
//! time), a texture that image atomics ran on, one that the CPU reads back, one that any frame wrote (`gpu_written`),
//! one that is memoryless, widened (the upload does not handle it) or scaled. The frames of the last
//! [`MIN_FRAMES`] frames may still be on the GPU, and the command buffers keep their textures alive, so a texture
//! that is dropped here lives on until the last of them is done.

use super::*;

/// The frames between two eviction scans of the store.
pub(super) const SCAN_EVERY: u64 = 60;

/// The frames between two supersede scans of overlapping textures (`4` keeps transient RT turnover low while amortizing sweeps).
pub(super) const SUPERSEDE_EVERY: u64 = 4;

/// The least number of idle frames that the setting may have: the ring runs up to this many frames ahead.
pub(super) const MIN_FRAMES: u64 = 8;

/// The default of `NXKIT_TEX_EVICT`.
const DEFAULT_FRAMES: u64 = 600;

/// The idle frames after which a texture goes, from the text of `NXKIT_TEX_EVICT`. None for "0" (off). An unset
/// variable gives the default, a value that is not a number too. A small number is raised to [`MIN_FRAMES`].
pub(super) fn parse_frames(text: Option<&str>) -> Option<u64> {
    match text.map(str::trim).map(str::parse::<u64>) {
        Some(Ok(0)) => None,
        Some(Ok(n)) => Some(n.max(MIN_FRAMES)),
        _ => Some(DEFAULT_FRAMES),
    }
}

pub(super) fn frames_from_env() -> Option<u64> {
    parse_frames(crate::settings::env().tex_evict.as_deref())
}

/// What the store knows about the use of one Metal texture.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Usage {
    /// The frame that used it last.
    pub(super) last_frame: u64,
    /// A frame wrote it (the table said `GpuNewer` or a pass wrote it) since it was made.
    pub(super) gpu_written: bool,
    /// The last frame in which a pass of a frame wrote it (`mark_written`), `None` when none did. It is an event, not
    /// the state "the GPU copy is newer" that `used` sees: a texture that was rendered once and is sampled every
    /// frame has no new write. `supersede` compares it with the `last_frame` of the textures over the same memory.
    pub(super) written_frame: Option<u64>,
}

/// What [`evictable`] decides on, for one Metal texture.
#[derive(Clone, Copy, Debug)]
pub(super) struct Facts {
    pub(super) usage: Usage,
    /// Some id of the texture is, or was, an attachment, a CPU-read texture or an image atomic target.
    pub(super) render_target_like: bool,
    pub(super) memoryless: bool,
    pub(super) widened: bool,
    pub(super) scaled: bool,
}

/// Whether the texture can go at frame `now`, when textures idle for `after` frames go.
pub(super) fn evictable(now: u64, after: u64, f: &Facts) -> bool {
    now.saturating_sub(f.usage.last_frame) >= after
        && !f.usage.gpu_written
        && !f.render_target_like
        && !f.memoryless
        && !f.widened
        && !f.scaled
}

impl TextureStore {
    /// Notes that frame `self.frame` uses the Metal texture `generation`. `written` says that the table has the GPU
    /// copy as the newer one.
    pub(super) fn used(&mut self, generation: u64, written: bool) {
        let u = self.usage.entry(generation).or_default();
        u.last_frame = self.frame;
        u.gpu_written |= written;
    }

    /// Notes that a frame wrote the texture `id`. Called before `end_frame` increments `self.frame`, matching
    /// `last_frame` set by [`TextureStore::used`] for the same frame.
    pub(crate) fn mark_written(&mut self, id: TexId) {
        if let Some(r) = self.entries.get(&id) {
            let u = self.usage.entry(r.generation).or_default();
            u.gpu_written = true;
            u.written_frame = Some(self.frame);
        }
    }

    /// Ends a frame. Every [`SCAN_EVERY`] frames it drops the textures that were idle for long enough. Returns how
    /// many Metal textures it dropped. The textures are in `retired`. The caller drops them with `take_retired`.
    pub(crate) fn end_frame(&mut self) -> usize {
        self.frame += 1;
        let mut dropped = self.evict_scan();
        dropped += self.supersede_scan();
        if self.frame.is_multiple_of(SCAN_EVERY) {
            self.prune_usage();
            self.pool.prune_idle(self.frame);
        }
        // The memory report wants the inventory after the scan, also when eviction is off.
        if self.inventory && self.frame.is_multiple_of(SCAN_EVERY) {
            self.publish_inventory();
        }
        dropped
    }

    fn evict_scan(&mut self) -> usize {
        let Some(after) = self.evict_after else {
            return 0;
        };
        if !self.frame.is_multiple_of(SCAN_EVERY) {
            return 0;
        }
        let now = self.frame;
        let mut keep: FastSet<u64> = FastSet::default();
        let mut idle: FastMap<u64, Facts> = FastMap::default();
        for (id, r) in &self.entries {
            let blocked = self.is_attachment(*id) || self.is_pinned(*id) || self.is_atomic(*id);
            let f = idle.entry(r.generation).or_insert(Facts {
                usage: self.usage.get(&r.generation).copied().unwrap_or(Usage {
                    last_frame: now,
                    ..Usage::default()
                }),
                render_target_like: false,
                memoryless: r.desc.storage == Storage::Memoryless,
                widened: r.widened,
                scaled: r.scaled,
            });
            f.render_target_like |= blocked;
        }
        for (generation, f) in &idle {
            if !evictable(now, after, f) {
                keep.insert(*generation);
            }
        }
        let mut dropped: FastSet<u64> = FastSet::default();
        let gone: FastSet<u64> = self
            .entries
            .values()
            .map(|r| r.generation)
            .filter(|g| !keep.contains(g))
            .collect();
        for (id, generation, bytes) in self.drop_generations(&gone) {
            if dropped.insert(generation) {
                nxkit_metal::texture_evicted(bytes);
            }
            self.evicted_ids.insert(id);
        }
        dropped.len()
    }

    /// Removes every entry of the Metal textures `gens`, retires the textures, forgets their usage and lets
    /// `trim_views` drop their aliases, views and shadows. It keeps `attachments`, `atomic`, `native` and `heat`: an id
    /// that is used again gets a new texture in the same shape. Returns the id, the generation and the
    /// `allocatedSize` of each removed entry.
    pub(super) fn drop_generations(&mut self, gens: &FastSet<u64>) -> Vec<(TexId, u64, u64)> {
        self.drop_generations_with(gens, false)
    }

    /// Like [`Self::drop_generations`], optionally routing unique/poolable `Storage::Private` textures into
    /// [`TexturePool`] (`recycle = true`) instead of dropping them.
    pub(super) fn drop_generations_with(
        &mut self,
        gens: &FastSet<u64>,
        recycle: bool,
    ) -> Vec<(TexId, u64, u64)> {
        let ids: Vec<TexId> = self
            .entries
            .iter()
            .filter(|(_, r)| gens.contains(&r.generation))
            .map(|(id, _)| *id)
            .collect();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(r) = self.entries.remove(&id) {
                self.removed_epoch = self.removed_epoch.wrapping_add(1);
                let last_ref = self.pool.dec_ref(r.generation);
                out.push((id, r.generation, r.tex.allocated_bytes()));
                if recycle && last_ref {
                    if let Some(tex) = self.pool.retire(self.frame, r) {
                        self.retired.push(tex);
                    }
                } else {
                    self.retired.push(r.tex);
                }
            }
        }
        self.usage.retain(|g, _| !gens.contains(g));
        if !out.is_empty() {
            // The alias map and the views hold the texture too.
            self.trim_views();
        }
        out
    }

    /// Forgets the usage of every Metal texture that no entry holds any more (`ensure` replaced the entry of an id or
    /// `invalidate` removed it). Without this the map grows for the whole run.
    pub(super) fn prune_usage(&mut self) {
        let live: FastSet<u64> = self.entries.values().map(|r| r.generation).collect();
        self.usage.retain(|g, _| live.contains(g));
    }

    /// Counts the re-upload of a texture that went, when `id` gets a Metal texture again.
    pub(super) fn made_again(&mut self, id: TexId) {
        if self.evicted_ids.remove(&id) {
            nxkit_metal::texture_reuploaded();
        }
    }

    /// True when `upload_textures` has upload or in-place deswizzle work for this texture.
    pub(crate) fn is_float_color(f: nxkit_metal::Format) -> bool {
        matches!(
            f,
            nxkit_metal::Format::R16Float
                | nxkit_metal::Format::Rg16Float
                | nxkit_metal::Format::Rgba16Float
                | nxkit_metal::Format::R32Float
                | nxkit_metal::Format::Rg32Float
                | nxkit_metal::Format::Rgba32Float
                | nxkit_metal::Format::Rg11B10Float
        )
    }

    /// True when `res` is a fresh, un-uploaded floating-point colour render target that must start at zero so
    /// subsequent `LoadAction::Load` / cubemap mip filtering cannot propagate leftover `NaN` or `+Inf` texels.
    pub(crate) fn wants_zero(res: &Res, rec: &nxkit_nvn::resource::TextureRecord) -> bool {
        res.fresh
            && res.in_place.is_none()
            && res.desc.render_target
            && res.desc.storage != nxkit_metal::Storage::Memoryless
            && Self::is_float_color(res.desc.format)
            && !Self::needs_upload(res, rec)
            && !Self::needs_scaled_upload(res, rec)
    }

    pub(crate) fn might_upload(res: &Res, rec: &nxkit_nvn::resource::TextureRecord) -> bool {
        Self::needs_upload(res, rec)
            || Self::needs_scaled_upload(res, rec)
            || (res.in_place.is_some()
                && rec.residency == nxkit_nvn::resource::Residency::GuestNewer)
            || Self::wants_zero(res, rec)
    }

    /// Textures whose Metal backing was replaced since the last call (scaled->native transitions or same-size usage
    /// upgrades), each paired with its new texture so the caller can preserve GPU-rendered contents before the frame
    /// uses them. Pokopia renders its fog colour curves into a 256x3 texture once and reads them back: without
    /// carrying previous contents across scaling or view-flag upgrades, the new texture held zeros and the sky turned
    /// black.
    pub(crate) fn take_carries(&mut self) -> Vec<(nxkit_metal::Texture, super::Res)> {
        std::mem::take(&mut self.carries)
    }

    /// Clears `fresh` on `id` after pre-frame contents have been seeded during offline replay.
    pub(crate) fn mark_seeded(&mut self, id: nxkit_nvn::resource::TexId) {
        if let Some(r) = self.entries.get_mut(&id) {
            r.fresh = false;
            let key = super::alias_key(r.guest_address, &r.desc);
            if let Some(a) = self.aliases.get_mut(&key) {
                a.fresh = false;
            }
        }
    }

    /// Clears cached Metal textures and per-frame tracking state between deterministic replay iterations.
    pub(crate) fn reset_for_replay(&mut self) {
        let generation = self.next_generation;
        *self = Self::new(&self.ctx);
        self.next_generation = generation;
    }

    /// Forgets the Metal texture of `id` (the game created or finalized the texture again).
    pub(crate) fn invalidate(&mut self, id: nxkit_nvn::resource::TexId) {
        if let Some(r) = self.entries.get(&id)
            && super::life_diag(
                r.desc.format,
                r.desc.width,
                r.desc.height,
                r.desc.array_layers,
            )
        {
            eprintln!(
                "DIAG life invalidate {id:?} gen {} {:?} {}x{}",
                r.generation, r.desc.format, r.desc.width, r.desc.height
            );
        }
        if let Some(old) = self.entries.remove(&id) {
            self.removed_epoch = self.removed_epoch.wrapping_add(1);
            self.retire_entry(old);
        }
        self.flags.remove(&id);
        self.heat.remove(&id);
        self.evicted_ids.remove(&id);
        self.sup.forget(id);
    }

    /// The textures that were replaced. The caller drops them when the GPU is done with them.
    pub(crate) fn take_retired(&mut self) -> Vec<nxkit_metal::Texture> {
        std::mem::take(&mut self.retired)
    }

    /// True when the guest bytes of a scaled texture have to go into it through a staging texture of the native size
    /// and a GPU scale. Only a CPU write counts. A texture that became scaled this frame is new and empty either way.
    pub(crate) fn needs_scaled_upload(
        res: &super::Res,
        rec: &nxkit_nvn::resource::TextureRecord,
    ) -> bool {
        res.in_place.is_none()
            && res.scaled
            && !res.widened
            && res.desc.storage != nxkit_metal::Storage::Memoryless
            && rec.residency == nxkit_nvn::resource::Residency::GuestNewer
    }

    /// True when the guest bytes have to go into the Metal texture before the frame uses it. A texture over guest
    /// memory never needs it. A pitch-linear texture with a copy needs it in every frame, unless the GPU wrote it last
    /// (`Res::reupload`).
    pub(crate) fn needs_upload(res: &super::Res, rec: &nxkit_nvn::resource::TextureRecord) -> bool {
        res.in_place.is_none()
            && !res.scaled
            && !res.widened
            && res.desc.storage != nxkit_metal::Storage::Memoryless
            && (rec.residency == nxkit_nvn::resource::Residency::GuestNewer
                || (res.fresh && rec.residency == nxkit_nvn::resource::Residency::InSync)
                || (res.reupload && rec.residency == nxkit_nvn::resource::Residency::InSync))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle(last_frame: u64) -> Facts {
        Facts {
            usage: Usage {
                last_frame,
                ..Usage::default()
            },
            render_target_like: false,
            memoryless: false,
            widened: false,
            scaled: false,
        }
    }

    #[test]
    fn the_setting() {
        assert_eq!(parse_frames(None), Some(600));
        assert_eq!(parse_frames(Some("0")), None);
        assert_eq!(parse_frames(Some(" 0 ")), None);
        assert_eq!(parse_frames(Some("120")), Some(120));
        assert_eq!(parse_frames(Some("2")), Some(MIN_FRAMES));
        assert_eq!(parse_frames(Some("x")), Some(600));
    }

    #[test]
    fn an_idle_texture_goes() {
        assert!(evictable(1000, 600, &idle(300)));
        assert!(evictable(1000, 600, &idle(400)));
    }

    #[test]
    fn a_recent_texture_stays() {
        assert!(!evictable(1000, 600, &idle(401)));
        assert!(!evictable(1000, 600, &idle(1000)));
        assert!(!evictable(10, 600, &idle(0)));
    }

    #[test]
    fn a_texture_the_gpu_wrote_stays() {
        let mut f = idle(0);
        f.usage.gpu_written = true;
        assert!(!evictable(10_000, 600, &f));
    }

    #[test]
    fn render_targets_and_special_textures_stay() {
        for set in [
            |f: &mut Facts| f.render_target_like = true,
            |f: &mut Facts| f.memoryless = true,
            |f: &mut Facts| f.widened = true,
            |f: &mut Facts| f.scaled = true,
        ] {
            let mut f = idle(0);
            set(&mut f);
            assert!(!evictable(10_000, 600, &f));
        }
    }
}
