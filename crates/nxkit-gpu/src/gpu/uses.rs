//! What the encode derives from a frame before it cuts passes: texture uses, declared views and vertex sampling.

use super::*;

#[path = "uses_fold.rs"]
mod fold;

/// Ensures `id` is in `textures` and returns its Metal resource generation.
#[inline]
pub(super) fn ensure_tex_gen(
    store: &mut TextureStore,
    view: &dyn EncodeView,
    id: TexId,
    scale: f32,
    textures: &mut FastMap<TexId, Res>,
    any_upload: &mut bool,
    stats: &mut EncodeStats,
) -> Option<u64> {
    match textures.entry(id) {
        std::collections::hash_map::Entry::Occupied(e) => Some(e.get().generation),
        std::collections::hash_map::Entry::Vacant(e) => view.record(id).ok().and_then(|rec| {
            store
                .ensure(rec, scale, Use::default(), stats)
                .ok()
                .map(|res| {
                    *any_upload |= TextureStore::might_upload(&res, rec);
                    let g = res.generation;
                    e.insert(res);
                    g
                })
        }),
    }
}

/// Shared declared `(slot, texture_kind)` views for a shader program with O(1) slot lookup.
pub(super) struct DeclViewsData {
    pub(super) pairs: Box<[(u32, nxkit_metal::TextureKind)]>,
    pub(super) by_slot: [Option<nxkit_metal::TextureKind>; 32],
    pub(super) decl_mask: u64,
    pub(super) has_high_decl: bool,
    pub(super) has_non_d2: bool,
    pub(super) non_d2_mask: u32,
    pub(super) has_high_non_d2: bool,
}

impl DeclViewsData {
    pub(super) fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub(super) fn kind(&self, slot: u32) -> Option<nxkit_metal::TextureKind> {
        if let Some(&k) = self.by_slot.get(slot as usize) {
            k
        } else {
            self.pairs
                .iter()
                .find(|&&(r, _)| r == slot)
                .map(|&(_, k)| k)
        }
    }
}

/// Shared declared views for a shader program.
pub(super) type DeclViews = Arc<DeclViewsData>;

/// The texture types that the shader of `key` declares, as (slot, type). Shared by Arc to skip clones.
pub(super) fn declared_views(
    decl: &mut [FastMap<String, DeclViews>; 2],
    programs: &crate::programs::Programs,
    key: &str,
    vertex: bool,
) -> DeclViews {
    let map = &mut decl[usize::from(vertex)];
    if let Some(cached) = map.get(key) {
        return Arc::clone(cached);
    }
    let pairs: Box<[(u32, nxkit_metal::TextureKind)]> = programs
        .stage(key, vertex)
        .map(|p| {
            p.binds
                .iter()
                .filter(|b| b.kind == crate::programs::BindKind::Tex)
                .filter_map(|b| b.dim.map(|k| (b.reg, k)))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
        .unwrap_or_default();
    let mut by_slot = [None; 32];
    let mut decl_mask = 0u64;
    let mut has_high_decl = false;
    let mut has_non_d2 = false;
    let mut non_d2_mask = 0u32;
    let mut has_high_non_d2 = false;
    for &(reg, k) in &pairs {
        if reg < 64 {
            decl_mask |= 1u64 << reg;
        } else {
            has_high_decl = true;
        }
        if let Some(slot) = by_slot.get_mut(reg as usize) {
            *slot = Some(k);
        }
        if k != nxkit_metal::TextureKind::D2 {
            has_non_d2 = true;
            if reg < 32 {
                non_d2_mask |= 1u32 << reg;
            } else {
                has_high_non_d2 = true;
            }
        }
    }
    let v = Arc::new(DeclViewsData {
        pairs,
        by_slot,
        decl_mask,
        has_high_decl,
        has_non_d2,
        non_d2_mask,
        has_high_non_d2,
    });
    map.insert(key.to_owned(), Arc::clone(&v));
    v
}

fn stage_reads_pool(
    pool_decl: &mut [FastMap<String, bool>; 2],
    programs: &crate::programs::Programs,
    key: &str,
    vertex: bool,
) -> bool {
    if key.is_empty() {
        return false;
    }
    let map = &mut pool_decl[usize::from(vertex)];
    match map.get(key) {
        Some(has) => *has,
        None => {
            let has = programs.stage(key, vertex).is_ok_and(|p| {
                p.binds
                    .iter()
                    .any(|b| b.kind == crate::programs::BindKind::TexPool)
            });
            map.insert(key.to_owned(), has);
            has
        }
    }
}

pub(super) struct PreEncode {
    pub(super) pass_images: Vec<crate::images::PassImages>,
    pub(super) clear_fold: crate::clearfold::ClearFold,
    pub(super) first_write: FastMap<TexId, usize>,
    pub(super) gpu_wrote: Vec<TexId>,
    pub(super) dirty: FastMap<TexId, (Dirty, usize)>,
    pub(super) reads_ns: u64,
}

pub(super) struct TexPrep {
    pub(super) textures: FastMap<TexId, Res>,
    pub(super) any_upload: bool,
    pub(super) reads_pool: bool,
    pub(super) handles: Handles,
}

pub(super) fn build_run_at(runs: &[RecordingRun]) -> FastMap<u32, RecordingRun> {
    let mut run_at: FastMap<u32, RecordingRun> =
        FastMap::with_capacity_and_hasher(runs.len(), Default::default());
    for r in runs {
        run_at.insert(r.first_draw, *r);
    }
    run_at
}

impl Gpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_textures_and_handles(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        view: &dyn EncodeView,
        pools: &Arc<GuestPools>,
        detail: &FrameDetail,
        ords: &[crate::ordinal::Ordinal],
        scale: f32,
        t0: Instant,
        image_uses: &crate::images::ImageUses,
        uses: &mut FastMap<TexId, Use>,
        stats: &mut EncodeStats,
    ) -> TexPrep {
        let hitch = crate::diag("hitch");
        for id in &image_uses.all {
            let u = uses.entry(*id).or_default();
            u.memoryless = false;
            u.atomic |= image_uses.atomic.contains(id);
            u.image_write |= image_uses.written.contains(id);
            u.shader_img_write |= image_uses.written.contains(id);
            u.format_view |= image_uses.format_view.contains(id);
        }
        if let Some(out_id) =
            crate::native::ndsr::scaled_bypass_output(view, detail, image_uses, uses, scale)
            && let Some(u) = uses.get_mut(&out_id)
        {
            u.shader_img_write = false;
            u.image_write = true;
            u.attachment = true;
            self.store.clear_shader_img_write(out_id);
        }
        let t_fmtv = hitch.then(Instant::now);
        super::format_views::mark_format_views(
            plan,
            view,
            detail,
            &self.store,
            &mut self.format_view_cache,
            uses,
        );
        let fmtv_ns = t_fmtv.map_or(0, |t| nanos(t, Instant::now()));
        let t_cb = hitch.then(Instant::now);
        self.copyback.note_presented(frame);
        // A render target that is copied back stays at the native size: the copy-back needs the guest layout. The
        // other attachments of its passes stay at the native size too, since a pass renders at one scale.
        self.pin_copyback_targets(plan, view, uses);
        let cb_ns = t_cb.map_or(0, |t| nanos(t, Instant::now()));
        let t_kp = hitch.then(Instant::now);
        self.mark_kpass_targets(frame, plan, detail, ords, view, scale, uses);
        let kp_ns = t_kp.map_or(0, |t| nanos(t, Instant::now()));
        let t_scale = hitch.then(Instant::now);
        if scale > 1.0 {
            let mut presented = Vec::new();
            for c in &frame.cmds {
                if let nxkit_nvn::frame::Cmd::Present(id) = c
                    && !presented.contains(id)
                {
                    presented.push(*id);
                }
            }
            if !presented.is_empty() {
                for p in &plan.passes {
                    let atts = plan.attachments_of(p);
                    if !atts.iter().any(|a| presented.contains(&a.tex)) {
                        continue;
                    }
                    let (mut max_w, mut max_h) = (0u32, 0u32);
                    for ci in p.cmds.start as usize..p.cmds.end as usize {
                        if matches!(frame.cmds.get(ci), Some(nxkit_nvn::frame::Cmd::Draw { .. }))
                            && let Some(ord) = ords.get(ci)
                            && let Some(d) = detail.draws.get(ord.draw as usize)
                        {
                            let vw = d.dynamic.viewport[2].abs().round() as u32;
                            let vh = d.dynamic.viewport[3].abs().round() as u32;
                            max_w = max_w.max(vw);
                            max_h = max_h.max(vh);
                        }
                    }
                    if max_w > 0 && max_h > 0 {
                        for a in atts {
                            if presented.contains(&a.tex)
                                && let Some(u) = uses.get_mut(&a.tex)
                            {
                                u.crop_dims = Some(match u.crop_dims {
                                    Some((pw, ph)) => (pw.max(max_w), ph.max(max_h)),
                                    None => (max_w, max_h),
                                });
                            }
                        }
                    }
                }
            }
            // Keep all attachments of every render pass at the same scale factor so no pass mixes
            // 1.0x targets with upscaled co-attachments.
            for p in plan.passes.iter().filter(|p| p.kind == PassKind::Render) {
                let atts = plan.attachments_of(p);
                if atts.len() <= 1 {
                    continue;
                }
                let any_native = atts.iter().any(|a| {
                    let Some(&u) = uses.get(&a.tex) else {
                        return false;
                    };
                    view.record(a.tex)
                        .is_ok_and(|rec| self.store.stays_native_for_scale(rec, scale, u))
                });
                if any_native {
                    for a in atts {
                        if let Some(u) = uses.get_mut(&a.tex) {
                            u.pin_native = true;
                        }
                    }
                }
            }
        }
        let scale_ns = t_scale.map_or(0, |t| nanos(t, Instant::now()));
        let t_ensure = hitch.then(Instant::now);
        for (id, u) in uses.iter() {
            self.store.note(*id, *u);
        }
        self.store.set_pools(pools);
        let mut textures: FastMap<TexId, Res> =
            FastMap::with_capacity_and_hasher(uses.len().saturating_add(64), Default::default());
        let mut any_upload = false;
        for (id, u) in uses.iter() {
            match view.record(*id) {
                Ok(rec) => match self.store.ensure(rec, scale, *u, stats) {
                    Ok(r) => {
                        any_upload |= TextureStore::might_upload(&r, rec);
                        textures.insert(*id, r);
                    }
                    Err(why) => stats.skip(why),
                },
                Err(e) => stats.skip(crate::tex_skip(format_args!("use {id:?}: {e:?}"))),
            }
        }
        let ensure_ns = t_ensure.map_or(0, |t| nanos(t, Instant::now()));
        if hitch {
            eprintln!(
                "DIAG hitch uses: fmtv {:.2} ms, cb {:.2} ms, kp {:.2} ms, scale {:.2} ms, ensure {:.2} ms",
                fmtv_ns as f64 / 1e6,
                cb_ns as f64 / 1e6,
                kp_ns as f64 / 1e6,
                scale_ns as f64 / 1e6,
                ensure_ns as f64 / 1e6,
            );
        }
        mark(t0, "uses+ensure");
        let t_resolve = Instant::now();
        let (pool_ids, reads_pool) = self.pool_prepare(view, detail, stats);
        if hitch {
            mark(t0, "pool-prep");
        }
        let mut handles = self.resolve_handles(
            view,
            detail,
            &pool_ids,
            scale,
            &mut textures,
            &mut any_upload,
            stats,
        );
        if hitch {
            mark(t0, "resolve");
        }
        if !image_uses.to_resolve.is_empty() {
            crate::images::resolve(
                &mut self.store,
                &image_uses.to_resolve,
                view,
                scale,
                &mut textures,
                &mut any_upload,
                &mut handles,
                stats,
            );
        }
        stats.resolve_ns = nanos(t_resolve, Instant::now());
        TexPrep {
            textures,
            any_upload,
            reads_pool,
            handles,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn augment_ubotex(&mut self, detail: &FrameDetail) -> Option<FrameDetail> {
        let guest = &self.guest;
        let map = guest.address_map();
        let mut plain = |a: u64, part: &mut [u8]| {
            a.checked_sub(map.gpu_base())
                .filter(|off| {
                    off.checked_add(part.len() as u64)
                        .is_some_and(|e| e <= map.len())
                })
                .is_some_and(|off| guest.read(off, part).is_ok())
        };
        let programs = &self.programs;
        crate::ubotex::augment_cached(
            detail,
            &mut self.ubo_tex_decl,
            &mut self.ubo_tex_scratch,
            &mut |key, vertex, out| {
                if let Ok(p) = programs.stage(key, vertex) {
                    out.extend(p.binds.iter().filter_map(|b| Some((b.reg, b.ubo?))));
                }
            },
            &mut plain,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_pre_encode(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        view: &dyn EncodeView,
        detail: &FrameDetail,
        ords: &[crate::ordinal::Ordinal],
        image_uses: &crate::images::ImageUses,
        textures: &FastMap<TexId, Res>,
        handles: &mut Handles,
        reads_pool: bool,
        native: &Option<crate::native::Prepared>,
        stats: &mut EncodeStats,
    ) -> PreEncode {
        let native_range = native
            .as_ref()
            .map(crate::native::Prepared::skip_or_anchor_range);
        let programs = &self.programs;
        let bindless = &self.bindless;
        let pool_decl = &mut self.pool_decl;
        let fit_decl = &mut self.fit_decl;
        let fit_scratch = &mut self.fit_scratch;
        let reads_decl = &mut self.reads_decl;
        let reads_scratch = &mut self.reads_scratch;
        let (
            (pass_images, clear_fold, first_write, gpu_wrote, dirty, imgs_ns),
            fit_scan_ns,
            reads_ns,
        ) = jobs::join3(
            self.threads,
            || {
                let t = Instant::now();
                let mut pass_images =
                    crate::images::pass_images(frame, plan, ords, image_uses, |ord| {
                        native
                            .as_ref()
                            .is_some_and(|n| n.skips(ord) || n.is_anchor(ord))
                    });
                if let Some(p) = native {
                    crate::native::book_writes(p, frame, plan, ords, &mut pass_images);
                }
                let clear_fold = Self::plan_clear_fold_with(
                    pool_decl,
                    programs,
                    bindless,
                    frame,
                    plan,
                    detail,
                    ords,
                    textures,
                    &handles.map,
                    view,
                    &pass_images,
                    reads_pool,
                );
                let (first_write, gpu_wrote, dirty) =
                    Self::track_writes(frame, plan, textures, &pass_images, &clear_fold);
                (
                    pass_images,
                    clear_fold,
                    first_write,
                    gpu_wrote,
                    dirty,
                    nanos(t, Instant::now()),
                )
            },
            || {
                let t = Instant::now();
                Self::scan_fits(fit_decl, fit_scratch, programs, detail, handles);
                nanos(t, Instant::now())
            },
            || {
                let t = Instant::now();
                crate::barriers::reads::collect(
                    frame,
                    plan,
                    detail,
                    ords,
                    &handles.map,
                    programs,
                    reads_decl,
                    reads_scratch,
                    |ord| native_range.is_some_and(|(lo, hi)| (lo..=hi).contains(&ord)),
                );
                reads_scratch.set_tex_kinds(textures);
                nanos(t, Instant::now())
            },
        );
        if crate::diag("hitch") {
            eprintln!(
                "DIAG hitch pre-encode: imgs {:.2} ms, fits {:.2} ms, reads {:.2} ms",
                imgs_ns as f64 / 1e6,
                fit_scan_ns as f64 / 1e6,
                reads_ns as f64 / 1e6,
            );
        }
        let t_fit_apply = Instant::now();
        self.apply_fits(view, textures, handles, stats);
        stats.fit_ns = fit_scan_ns.saturating_add(nanos(t_fit_apply, Instant::now()));
        for id in &gpu_wrote {
            self.store.mark_written(*id);
        }
        // The store may have replaced Metal textures in `ensure`: release stale bindless slots before `sync`.
        self.pool_release();
        PreEncode {
            pass_images,
            clear_fold,
            first_write,
            gpu_wrote,
            dirty,
            reads_ns,
        }
    }
}
