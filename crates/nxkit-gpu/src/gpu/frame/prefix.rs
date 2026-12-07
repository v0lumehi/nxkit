//! Overlaps prefix setup (texture uploads, kpass/merge/barrier planning) with parallel mega-pass draw prep.

use super::*;

pub(super) struct PrefixInput<'a> {
    pub(super) ctx: &'a Context,
    pub(super) guest: &'a GuestSpace,
    pub(super) view: &'a dyn EncodeView,
    pub(super) frame: &'a Frame,
    pub(super) plan: &'a PassPlan,
    pub(super) detail: &'a FrameDetail,
    pub(super) ords: &'a [crate::ordinal::Ordinal],
    pub(super) pools: &'a Arc<GuestPools>,
    pub(super) textures: &'a FastMap<TexId, Res>,
    pub(super) pass_images: &'a [crate::images::PassImages],
    pub(super) clear_fold: &'a crate::clearfold::ClearFold,
    pub(super) queries: Option<&'a crate::queries::FrameQueries>,
    pub(super) reads_scratch: &'a crate::barriers::reads::ReadsScratch,
    pub(super) programs: &'a Programs,
    pub(super) copyback: &'a CopyBack,
    pub(super) scratch: &'a Scratch,
    pub(super) any_upload: bool,
    pub(super) cur_epoch: u64,
    pub(super) completed_epoch: u64,
    pub(super) tupscale_pinned: &'a [bool],
    pub(super) carries: Vec<(Texture, Res)>,
}

pub(super) struct PrefixOutput {
    pub(super) deswizzled: Vec<TexId>,
    pub(super) kpass_plan: crate::kpass::KpassPlan,
    pub(super) pass_merge: crate::passmerge::PassMerge,
    pub(super) barrier_plan: crate::barriers::BarrierPlan,
    pub(super) frag_mem_barrier: Vec<bool>,
    pub(super) depth_ro: Vec<bool>,
}

/// Executes the mutable GPU prefix chain in parallel with immutable pass planning so `prepare_mega_passes` and
/// prefix setup overlap maximally.
pub(super) fn run_prefix(
    inp: PrefixInput<'_>,
    barriers: &mut BarrierState,
    transfer: &mut Transfer,
    frag_mem_cache: &mut crate::gpu::fragmem::FragMemCache,
    passmerge_writes: &mut [FastMap<String, bool>; 2],
    first: &mut CommandBuffer,
    stats: &mut EncodeStats,
) -> PrefixOutput {
    let hitch = crate::diag("hitch");
    let PrefixInput {
        ctx,
        guest,
        view,
        frame,
        plan,
        detail,
        ords,
        pools,
        textures,
        pass_images,
        clear_fold,
        queries,
        reads_scratch,
        programs,
        copyback,
        scratch,
        any_upload,
        cur_epoch,
        completed_epoch,
        tupscale_pinned,
        carries,
    } = inp;
    let ((deswizzled, upload_ns), (plan_parts, plan_ns)) = nxkit_metal::thread::Pool::aux().join(
        || {
            nxkit_metal::autorelease_pool(|| {
                let t_up = Instant::now();
                barriers.advance_frame(cur_epoch, completed_epoch);
                let skip_cleared = super::freshzero::first_use_clears(
                    frame,
                    plan,
                    textures,
                    pass_images,
                    clear_fold,
                );
                let deswizzled = Gpu::upload_textures_with(
                    ctx,
                    guest,
                    transfer,
                    barriers,
                    copyback,
                    carries,
                    view,
                    first,
                    scratch,
                    pools,
                    textures,
                    any_upload,
                    skip_cleared,
                    stats,
                );
                (deswizzled, nanos(t_up, Instant::now()))
            })
        },
        || {
            let t_pl = Instant::now();
            let mut aliases: FastMap<TexId, TexId> = FastMap::default();
            for (id, res) in textures {
                if res.barrier_id != *id {
                    aliases.insert(*id, res.barrier_id);
                }
            }
            kpass_diag(frame, plan, detail, ords, textures);
            let has_query = |_idx: usize, r: std::ops::Range<u32>| {
                queries
                    .is_some_and(|q| q.has_gpu_conds() && r.into_iter().any(|n| q.gpu_cond(n).is_some()))
            };
            let t_kpass = Instant::now();
            let kpass_plan = crate::kpass::plan(
                frame,
                plan,
                detail,
                ords,
                textures,
                programs,
                clear_fold,
                &has_query,
                tupscale_pinned,
            );
            let kpass_ns = nanos(t_kpass, Instant::now());
            let t_depth = Instant::now();
            let depth_ro = crate::barriers::depth::readonly_depth_passes(
                frame,
                plan,
                detail,
                ords,
                textures,
                clear_fold,
            );
            let mut multi_subres: FastSet<TexId> = FastSet::default();
            let mut single_subres: FastSet<TexId> = FastSet::default();
            for res in textures.values() {
                let single =
                    res.desc.mip_levels <= 1 && res.desc.array_layers <= 1 && res.desc.depth <= 1;
                if single && !multi_subres.contains(&res.barrier_id) {
                    single_subres.insert(res.barrier_id);
                } else {
                    multi_subres.insert(res.barrier_id);
                    single_subres.remove(&res.barrier_id);
                }
            }
            let depth_ns = nanos(t_depth, Instant::now());
            let t_merge = Instant::now();
            let pass_merge = crate::passmerge::plan(
                frame,
                plan,
                detail,
                ords,
                textures,
                programs,
                passmerge_writes,
                reads_scratch,
                pass_images,
                clear_fold,
                &has_query,
                tupscale_pinned,
                &kpass_plan.is_kpass,
                &depth_ro,
                nxkit_nvn::passes::merge_on()
                    && !crate::nanscan::active()
                    && !crate::diag("watch"),
            );
            let merge_ns = nanos(t_merge, Instant::now());
            let t_fm = Instant::now();
            let frag_mem_barrier = crate::gpu::fragmem::pass_frag_mem_barriers(
                frag_mem_cache,
                programs,
                frame,
                plan,
                detail,
                ords,
                &pass_merge,
            );
            let fm_ns = nanos(t_fm, Instant::now());
            let t_gd = Instant::now();
            let gpu_driven = crate::barriers::bufs::collect_gpu_driven(
                plan,
                detail,
                ords,
                &pass_merge.tails,
            );
            let gd_ns = nanos(t_gd, Instant::now());
            let t_kp = Instant::now();
            let mut direct_kpass_tex: FastSet<TexId> = FastSet::default();
            {
                let mut seen_barrier: FastSet<TexId> = FastSet::default();
                let mut aliased_barrier: FastSet<TexId> = FastSet::default();
                for (&tex_id, res) in textures {
                    if tex_id != res.barrier_id || !seen_barrier.insert(res.barrier_id) {
                        aliased_barrier.insert(res.barrier_id);
                        direct_kpass_tex.remove(&res.barrier_id);
                    } else if res.desc.kind == nxkit_metal::TextureKind::D2
                        && res.desc.mip_levels == 1
                        && res.desc.array_layers == 1
                        && res.desc.depth == 1
                        && !aliased_barrier.contains(&res.barrier_id)
                    {
                        direct_kpass_tex.insert(res.barrier_id);
                    }
                }
                for (idx, pass) in plan.passes.iter().enumerate() {
                    if !kpass_plan.is_kpass.get(idx).copied().unwrap_or(false) {
                        continue;
                    }
                    for a in plan.attachments_of(pass) {
                        if a.is_untouched() {
                            continue;
                        }
                        let bid = aliases.get(&a.tex).copied().unwrap_or(a.tex);
                        if !direct_kpass_tex.contains(&bid) {
                            continue;
                        }
                        let direct_ok = a.view.level() == 0
                            && a.view.layer() == 0
                            && textures.get(&a.tex).is_some_and(|r| {
                                match a.view.format().and_then(crate::format_map::texture_format) {
                                    Some(crate::format_map::Mapped::Exact(f)) if !r.widened => {
                                        f == r.desc.format
                                    }
                                    _ => true,
                                }
                            });
                        if !direct_ok {
                            direct_kpass_tex.remove(&bid);
                        }
                    }
                }
            }
            let blit_written: FastSet<TexId> = textures
                .values()
                .filter(|r| r.desc.format.is_compressed())
                .map(|r| r.barrier_id)
                .collect();
            let kp_ns = nanos(t_kp, Instant::now());
            (
                (
                    aliases,
                    kpass_plan,
                    depth_ro,
                    single_subres,
                    pass_merge,
                    blit_written,
                    frag_mem_barrier,
                    gpu_driven,
                    direct_kpass_tex,
                    kpass_ns,
                    depth_ns,
                    merge_ns,
                    fm_ns,
                    gd_ns,
                    kp_ns,
                ),
                nanos(t_pl, Instant::now()),
            )
        },
    );
    let (
        aliases,
        kpass_plan,
        depth_ro,
        single_subres,
        pass_merge,
        blit_written,
        frag_mem_barrier,
        gpu_driven,
        direct_kpass_tex,
        kpass_ns,
        depth_ns,
        merge_ns,
        fm_ns,
        gd_ns,
        kp_ns,
    ) = plan_parts;
    let t_barrier = Instant::now();
    let barrier_plan = barriers.plan_ordered_with_buf(
        frame,
        plan,
        &aliases,
        Some(reads_scratch),
        pass_images,
        &blit_written,
        clear_fold,
        &pass_merge.order,
        &pass_merge.tails,
        &kpass_plan.is_kpass,
        &depth_ro,
        &single_subres,
        &gpu_driven,
        &frag_mem_barrier,
        &direct_kpass_tex,
    );
    let barrier_ns = nanos(t_barrier, Instant::now());
    stats.barrier_ns = stats.barrier_ns.saturating_add(barrier_ns);
    if hitch {
        eprintln!(
            "DIAG hitch prefix: upload {:.2} ms, plan {:.2} ms (kpass {:.2}, depth {:.2}, merge {:.2}, fragmem {:.2}, gd {:.2}, kptex {:.2}), barrier {:.2} ms",
            upload_ns as f64 / 1e6,
            plan_ns as f64 / 1e6,
            kpass_ns as f64 / 1e6,
            depth_ns as f64 / 1e6,
            merge_ns as f64 / 1e6,
            fm_ns as f64 / 1e6,
            gd_ns as f64 / 1e6,
            kp_ns as f64 / 1e6,
            barrier_ns as f64 / 1e6,
        );
    }
    passdiag::barr_diag(&barrier_plan);
    PrefixOutput {
        deswizzled,
        kpass_plan,
        pass_merge,
        barrier_plan,
        frag_mem_barrier,
        depth_ro,
    }
}
