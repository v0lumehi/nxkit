//! The resolution of the texture handles of a frame and the copy-back of what the GPU wrote.

use super::uses::ensure_tex_gen;
use super::*;

pub(super) mod copyback;
pub(super) mod fit;
mod trace;

struct ResolvedHandle {
    resolved: Resolved,
    owner: (TexId, u64),
    header: nxkit_nvn::tic::Tic,
    tex_view: Texture,
    is_identity: bool,
}

impl Gpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_handles(
        &mut self,
        view: &dyn EncodeView,
        detail: &FrameDetail,
        pool_ids: &[u32],
        scale: f32,
        textures: &mut FastMap<TexId, Res>,
        any_upload: &mut bool,
        stats: &mut EncodeStats,
    ) -> Handles {
        let desc_epoch = view.desc_epoch();
        let stamp = (view.sampler_epoch(), scale.to_bits());
        let use_cache = desc_epoch != 0
            && !crate::diag::tracks_handles()
            && !crate::patch::handles_on()
            && !crate::diag("bc")
            && !crate::diag("hnd");
        if desc_epoch == 0 || stamp != self.handle_cache_stamp || self.handle_cache.len() > 8192 {
            self.handle_cache.clear();
            self.handle_cache_stamp = stamp;
        }
        if desc_epoch == 0 || stamp.1 != self.pool_cache_scale || self.pool_cache.len() > 8192 {
            self.pool_cache.clear();
            self.pool_cache_scale = stamp.1;
        }
        let mut out = Handles {
            map: FastMap::with_capacity_and_hasher(
                self.handle_cache.len().max(512),
                Default::default(),
            ),
            non_d2: FastSet::default(),
            non_d2_bits: [0; 16],
            keep: Vec::with_capacity((self.handle_cache.len() + pool_ids.len()).max(512)),
            fits: FastMap::default(),
            fits_bits: [0; 16],
            images: FastMap::default(),
        };
        let used_fast = view.for_each_tex_handle(&mut |handle, prefetched| {
            self.resolve_checked_handle(
                view, handle, prefetched, desc_epoch, scale, use_cache, textures, any_upload,
                &mut out, stats,
            );
        });
        if used_fast {
            if !self.ubo_tex_scratch.added_handles().is_empty() {
                let extra = self.ubo_tex_scratch.added_handles().to_vec();
                for handle in extra {
                    if handle != 0 && !out.map.contains_key(&handle) {
                        self.resolve_checked_handle(
                            view, handle, None, desc_epoch, scale, use_cache, textures, any_upload,
                            &mut out, stats,
                        );
                    }
                }
            }
        } else {
            // Each handle is resolved once a frame, also when it fails: a handle that does not resolve is bound by many
            // draws, and trying it again for each of them cost a millisecond in heavy frames. A direct-mapped stack filter
            // drops repeated handle lookups in L1 without touching the hash table.
            let mut quick = [0u64; 1024];
            let mut seen: FastSet<u64> = FastSet::default();
            seen.reserve(512);
            let mut seen_draws = [0usize; 256];
            let mut prev_ptr = 0usize;
            for d in &detail.draws {
                let ptr = Arc::as_ptr(d) as usize;
                if ptr == prev_ptr || d.textures.is_empty() {
                    continue;
                }
                prev_ptr = ptr;
                let dslot = ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56;
                if seen_draws[dslot] == ptr {
                    continue;
                }
                seen_draws[dslot] = ptr;
                for t in &d.textures {
                    self.resolve_unique_handle(
                        view, t.handle, desc_epoch, scale, use_cache, &mut quick, &mut seen,
                        textures, any_upload, &mut out, stats,
                    );
                }
            }
            for d in &detail.dispatches {
                for t in &d.textures {
                    self.resolve_unique_handle(
                        view, t.handle, desc_epoch, scale, use_cache, &mut quick, &mut seen,
                        textures, any_upload, &mut out, stats,
                    );
                }
            }
        }
        self.resolve_pool(
            view, pool_ids, desc_epoch, use_cache, scale, textures, any_upload, &mut out, stats,
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_unique_handle(
        &mut self,
        view: &dyn EncodeView,
        handle: u64,
        desc_epoch: u64,
        scale: f32,
        use_cache: bool,
        quick: &mut [u64; 1024],
        seen: &mut FastSet<u64>,
        textures: &mut FastMap<TexId, Res>,
        any_upload: &mut bool,
        out: &mut Handles,
        stats: &mut EncodeStats,
    ) {
        if handle == 0 {
            return;
        }
        let slot = ((handle.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize;
        if quick[slot] == handle {
            return;
        }
        quick[slot] = handle;
        if !seen.insert(handle) {
            return;
        }
        self.resolve_checked_handle(
            view, handle, None, desc_epoch, scale, use_cache, textures, any_upload, out, stats,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_checked_handle<'a>(
        &mut self,
        view: &'a dyn EncodeView,
        handle: u64,
        mut prefetched: Option<(
            &'a nxkit_nvn::descriptors::TextureSlot,
            Option<&'a nxkit_nvn::tic::Tsc>,
        )>,
        desc_epoch: u64,
        scale: f32,
        use_cache: bool,
        textures: &mut FastMap<TexId, Res>,
        any_upload: &mut bool,
        out: &mut Handles,
        stats: &mut EncodeStats,
    ) {
        if use_cache && let Some(c) = self.handle_cache.get_mut(&handle) {
            let header_valid = if c.desc_epoch == desc_epoch {
                true
            } else if let Some((slot, _)) = prefetched {
                slot.texture == c.id && slot.header == c.header
            } else if let Ok(pair) = view.resolve(handle) {
                let valid = pair.0.texture == c.id && pair.0.header == c.header;
                if !valid {
                    prefetched = Some(pair);
                }
                valid
            } else {
                false
            };
            if header_valid
                && match textures.get(&c.id).map(|r| r.generation) {
                    Some(g) => Some(g),
                    None => ensure_tex_gen(
                        &mut self.store,
                        view,
                        c.id,
                        scale,
                        textures,
                        any_upload,
                        stats,
                    ),
                } == Some(c.generation)
            {
                c.desc_epoch = desc_epoch;
                if c.resolved.kind != nxkit_metal::TextureKind::D2 {
                    out.note_non_d2(handle);
                }
                out.map.insert(handle, c.resolved);
                if let Some(v) = &c.tex_view {
                    out.keep.push(v.clone());
                }
                return;
            }
        }
        match self.resolve_one(view, handle, prefetched, scale, textures, any_upload, stats) {
            Ok(h) => {
                self.bindless.publish(handle, h.resolved, h.owner);
                if h.resolved.kind != nxkit_metal::TextureKind::D2 {
                    out.note_non_d2(handle);
                }
                out.map.insert(handle, h.resolved);
                let tex_view = (!h.is_identity).then_some(h.tex_view);
                if let Some(v) = &tex_view {
                    out.keep.push(v.clone());
                }
                if use_cache {
                    self.handle_cache.insert(
                        handle,
                        CachedHandle {
                            id: h.owner.0,
                            generation: h.owner.1,
                            desc_epoch,
                            header: h.header,
                            resolved: h.resolved,
                            tex_view,
                        },
                    );
                }
            }
            Err(why) => stats.skip(why),
        }
    }

    /// Reads the bitmap of the texture pool, writes the head of the tables and the samplers, and returns the texture
    /// ids to fill for the frame: the ids that shaders marked, when a draw or dispatch of the frame has a `tex_pool`
    /// binding, else none. A snapshot lists the ids that were wanted when the front end captured it.
    pub(super) fn pool_prepare(
        &mut self,
        view: &dyn EncodeView,
        detail: &FrameDetail,
        stats: &mut EncodeStats,
    ) -> (Vec<u32>, bool) {
        self.fill_samplers(view, stats);
        let reads_pool = self.frame_reads_pool(detail);
        if !reads_pool && !self.ever_read_pool {
            self.pipelines.set_pool_nomark(false);
            return (Vec::new(), false);
        }
        if reads_pool {
            self.ever_read_pool = true;
        }
        let limit = view.texture_limit();
        if let Some(limit) = limit {
            self.bindless.raise_texture_limit(limit);
        }
        let ids = if view.is_replay() {
            // Offline frame dumps carry the fixed `pool_ids` captured with the snapshot and do not
            // mark `seen` for future frames.
            self.pipelines.set_pool_nomark(true);
            view.pool_ids().unwrap_or(&[]).to_vec()
        } else {
            // Live frames (both synchronous `Live` and async-encoder `Snapshot`) must keep
            // `dm_pool_mark` enabled and publish the newly marked bitmap IDs to `pool_hint` so the
            // next frame's snapshot captures every newly referenced descriptor slot.
            self.pipelines.set_pool_nomark(false);
            let scanned =
                limit.map_or_else(Vec::new, |l| self.bindless.wanted_with_sweep(l, true));
            self.pool_hint.set_ids(&scanned);
            view.pool_ids().map_or(scanned, <[u32]>::to_vec)
        };
        // A texture of an element may be gone since the last frame (`nvnTextureFinalize`, eviction).
        self.pool_release();
        if !reads_pool || ids.is_empty() {
            return (Vec::new(), reads_pool);
        }
        nxkit_nvn::diag::note_n(nxkit_nvn::diag::Reason::PoolWanted, ids.len() as u64);
        (ids, reads_pool)
    }

    /// Sets to 0 the elements of the texture table whose Metal texture the store dropped or replaced.
    pub(super) fn pool_release(&mut self) {
        let epoch = self.store.removed_epoch();
        if self.pool_released_epoch == epoch {
            return;
        }
        let store = &self.store;
        let cleared = self
            .bindless
            .release_gone(|t, generation| store.get(t).map(|r| r.generation) != Some(generation));
        nxkit_nvn::diag::note_n(nxkit_nvn::diag::Reason::PoolCleared, u64::from(cleared));
        self.pool_released_epoch = epoch;
    }

    /// Writes the element of every registered sampler into the sampler table, when a sampler was registered since the
    /// last time. A sampler read is not marked, so the host fills them all.
    fn fill_samplers(&mut self, view: &dyn EncodeView, stats: &mut EncodeStats) {
        let epoch = view.sampler_epoch();
        if !self.pool_hint.needs_samplers(epoch) {
            return;
        }
        let samplers = view.samplers();
        if !samplers.is_empty() {
            self.samplers_cache.clone_from(&samplers);
        }
        let mut complete = true;
        for (id, tsc) in samplers {
            match self.bindless.sampler(Some(&tsc)) {
                Ok(resource) => self.bindless.publish_sampler(id, resource),
                Err(why) => {
                    complete = false;
                    stats.skip(why);
                }
            }
        }
        if complete {
            self.pool_hint.set_sampler_epoch(epoch);
        }
    }

    fn check_pool_decl(&mut self, key: &str, vertex: bool) -> bool {
        if key.is_empty() {
            return false;
        }
        let map = &mut self.pool_decl[usize::from(vertex)];
        match map.get(key) {
            Some(has) => *has,
            None => {
                let has = self.programs.stage(key, vertex).is_ok_and(|p| {
                    p.binds
                        .iter()
                        .any(|b| b.kind == crate::programs::BindKind::TexPool)
                });
                map.insert(key.to_owned(), has);
                has
            }
        }
    }

    /// True when a draw or dispatch of the frame runs a shader that has a `tex_pool` binding.
    fn frame_reads_pool(&mut self, detail: &FrameDetail) -> bool {
        let key_ptr = |k: Option<&Arc<str>>| {
            k.filter(|k| !k.is_empty())
                .map_or(0, |k| Arc::as_ptr(k).cast::<u8>() as usize)
        };
        let mut checked_combos: FastSet<(usize, usize, usize, usize)> = FastSet::default();
        let mut last_combo = (usize::MAX, 0, 0, 0);
        let mut checked_stage: FastSet<(usize, bool)> = FastSet::default();
        for d in &detail.draws {
            let p = &d.program;
            let combo = (
                key_ptr(Some(&p.vertex)),
                key_ptr(p.fragment.as_ref()),
                key_ptr(p.task.as_ref()),
                key_ptr(p.mesh.as_ref()),
            );
            if combo == last_combo || checked_combos.contains(&combo) {
                last_combo = combo;
                continue;
            }
            let stages = [
                Some((&p.vertex, true)),
                p.fragment.as_ref().map(|k| (k, false)),
                p.task.as_ref().map(|k| (k, false)),
                p.mesh.as_ref().map(|k| (k, false)),
            ];
            for (key, vertex) in stages.into_iter().flatten() {
                if !key.is_empty()
                    && checked_stage.insert((Arc::as_ptr(key).cast::<u8>() as usize, vertex))
                    && self.check_pool_decl(key, vertex)
                {
                    return true;
                }
            }
            checked_combos.insert(combo);
            last_combo = combo;
        }
        let mut checked_disp: FastSet<&str> = FastSet::default();
        for d in &detail.dispatches {
            let key = d.program.as_str();
            if !key.is_empty() && checked_disp.insert(key) && self.check_pool_decl(key, false) {
                return true;
            }
        }
        false
    }

    /// Fills the element of each wanted texture id, after the bound handles. An id that names no live texture gets 0.
    #[allow(clippy::too_many_arguments)]
    fn resolve_pool(
        &mut self,
        view: &dyn EncodeView,
        ids: &[u32],
        desc_epoch: u64,
        use_cache: bool,
        scale: f32,
        textures: &mut FastMap<TexId, Res>,
        any_upload: &mut bool,
        out: &mut Handles,
        stats: &mut EncodeStats,
    ) {
        use nxkit_nvn::diag::{Reason, note, note_n};
        let (mut filled, mut unresolved) = (0u64, 0u64);
        for &id in ids {
            // Descriptor 0 is the unbound slot: its element stays the null texture.
            if id == 0 {
                continue;
            }
            let mut prefetched = None;
            if use_cache && let Some(c) = self.pool_cache.get_mut(&id) {
                let header_valid = if c.desc_epoch == desc_epoch {
                    true
                } else if let Ok(slot) = view.texture_slot(id) {
                    let valid = slot.texture == c.id && slot.header == c.header;
                    if !valid {
                        prefetched = Some(slot);
                    }
                    valid
                } else {
                    self.pool_cache.remove(&id);
                    self.bindless.clear_texture(id);
                    if unresolved == 0 {
                        note(Reason::PoolUnresolved, format_args!("texture id {id}"));
                    }
                    unresolved += 1;
                    continue;
                };
                if header_valid
                    && match textures.get(&c.id).map(|r| r.generation) {
                        Some(g) => Some(g),
                        None => ensure_tex_gen(
                            &mut self.store,
                            view,
                            c.id,
                            scale,
                            textures,
                            any_upload,
                            stats,
                        ),
                    } == Some(c.generation)
                {
                    c.desc_epoch = desc_epoch;
                    filled += u64::from(self.bindless.publish_texture(
                        id,
                        c.resource_id,
                        (c.id, c.generation),
                    ));
                    if let Some(v) = &c.tex_view {
                        out.keep.push(v.clone());
                    }
                    continue;
                }
            }
            match self.resolve_pool_one(view, id, prefetched, scale, textures, any_upload, stats) {
                Ok(Some((tex, owner, header, is_identity))) => {
                    let resource_id = tex.gpu_resource_id();
                    filled += u64::from(self.bindless.publish_texture(id, resource_id, owner));
                    let tex_view = (!is_identity).then_some(tex);
                    if let Some(v) = &tex_view {
                        out.keep.push(v.clone());
                    }
                    if use_cache {
                        self.pool_cache.insert(
                            id,
                            CachedPoolTex {
                                id: owner.0,
                                generation: owner.1,
                                desc_epoch,
                                header,
                                resource_id,
                                tex_view,
                            },
                        );
                    }
                }
                Ok(None) => {
                    self.pool_cache.remove(&id);
                    self.bindless.clear_texture(id);
                    if unresolved == 0 {
                        note(Reason::PoolUnresolved, format_args!("texture id {id}"));
                    }
                    unresolved += 1;
                }
                Err(why) => {
                    self.pool_cache.remove(&id);
                    self.bindless.clear_texture(id);
                    stats.skip(why);
                }
            }
        }
        note_n(Reason::PoolFilled, filled);
        note_n(Reason::PoolUnresolved, unresolved.saturating_sub(1));
    }

    /// The view of descriptor `id`, its owner, and its TIC header, or `None` when the id has no live texture.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn resolve_pool_one(
        &mut self,
        view: &dyn EncodeView,
        id: u32,
        prefetched: Option<&nxkit_nvn::descriptors::TextureSlot>,
        scale: f32,
        textures: &mut FastMap<TexId, Res>,
        any_upload: &mut bool,
        stats: &mut EncodeStats,
    ) -> std::result::Result<Option<(Texture, (TexId, u64), nxkit_nvn::tic::Tic, bool)>, Skip> {
        let slot = match prefetched {
            Some(s) => s,
            None => match view.texture_slot(id) {
                Ok(s) => s,
                Err(_) => return Ok(None),
            },
        };
        let tex = slot.texture;
        if let std::collections::hash_map::Entry::Vacant(e) = textures.entry(tex) {
            let Ok(rec) = view.record(tex) else {
                return Ok(None);
            };
            let res = self.store.ensure(rec, scale, Use::default(), stats)?;
            *any_upload |= TextureStore::might_upload(&res, rec);
            e.insert(res);
        }
        let res = textures.get(&tex).ok_or(Skip::Texture)?;
        let tex_view = self.store.view(tex, res, &slot.header, stats)?;
        let is_identity = tex_view.gpu_resource_id() == res.tex.gpu_resource_id();
        Ok(Some((
            tex_view,
            (tex, res.generation),
            slot.header,
            is_identity,
        )))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_one<'a>(
        &mut self,
        view: &'a dyn EncodeView,
        handle: u64,
        prefetched: Option<(
            &'a nxkit_nvn::descriptors::TextureSlot,
            Option<&'a nxkit_nvn::tic::Tsc>,
        )>,
        scale: f32,
        textures: &mut FastMap<TexId, Res>,
        any_upload: &mut bool,
        stats: &mut EncodeStats,
    ) -> std::result::Result<ResolvedHandle, Skip> {
        let (slot, tsc) = match prefetched {
            Some(pair) => pair,
            None => view.resolve(handle).map_err(|e| {
                let what = format_args!("handle {handle:#x}: {e:?}");
                nxkit_nvn::diag::note(nxkit_nvn::diag::Reason::HandleUnresolved, what);
                crate::tex_skip(what)
            })?,
        };
        let id = slot.texture;
        if let std::collections::hash_map::Entry::Vacant(e) = textures.entry(id) {
            let rec = view.record(id).map_err(|e| {
                let what = format_args!("handle {handle:#x} tex {id:?}: {e:?}");
                nxkit_nvn::diag::note(nxkit_nvn::diag::Reason::HandleUnresolved, what);
                crate::tex_skip(what)
            })?;
            let res = self.store.ensure(rec, scale, Use::default(), stats)?;
            *any_upload |= TextureStore::might_upload(&res, rec);
            e.insert(res);
        }
        let res = textures.get(&id).ok_or(Skip::Texture)?;
        let tex_view = self.store.view(id, res, &slot.header, stats)?;
        if crate::diag::tracks_handles() || crate::patch::handles_on() {
            crate::diag::note_handle(handle, id);
        }
        trace::trace_handle(view, handle, id, res, &slot.header);
        trace::border_diag(handle, id, res, tsc);
        trace::bc_diag(view, &self.guest, id, res);
        trace::hnd_diag(handle, id, res, &tex_view, &slot.header);
        let sampler = self.bindless.sampler(tsc)?;
        let tex_id = tex_view.gpu_resource_id();
        let is_identity = tex_id == res.tex.gpu_resource_id();
        Ok(ResolvedHandle {
            resolved: Resolved {
                texture: tex_id,
                sampler,
                scaled: res.scaled,
                scale_bits: res.scale.to_bits(),
                kind: tex_view.desc().kind,
                tex_id: Some(id),
            },
            owner: (id, res.generation),
            header: slot.header,
            tex_view,
            is_identity,
        })
    }
}
