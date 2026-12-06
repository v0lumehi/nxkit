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
    pub(super) has_tupscale: bool,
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

/// Executes the mutable GPU prefix chain using disjoint fields so `prepare_mega_passes` can run in parallel.
pub(super) fn run_prefix(
    inp: PrefixInput<'_>,
    barriers: &mut BarrierState,
    transfer: &mut Transfer,
    first: &mut CommandBuffer,
    stats: &mut EncodeStats,
) -> PrefixOutput {
    barriers.advance_frame(inp.cur_epoch, inp.completed_epoch);
    let skip_cleared = super::freshzero::first_use_clears(
        inp.frame,
        inp.plan,
        inp.textures,
        inp.pass_images,
        inp.clear_fold,
    );
    let deswizzled = Gpu::upload_textures_with(
        inp.ctx,
        inp.guest,
        transfer,
        barriers,
        inp.copyback,
        inp.carries,
        inp.view,
        first,
        inp.scratch,
        inp.pools,
        inp.textures,
        inp.any_upload,
        skip_cleared,
        stats,
    );
    let mut aliases: FastMap<TexId, TexId> = FastMap::default();
    for (id, res) in inp.textures {
        if res.barrier_id != *id {
            aliases.insert(*id, res.barrier_id);
        }
    }
    kpass_diag(inp.frame, inp.plan, inp.detail, inp.ords, inp.textures);
    let has_query = |_idx: usize, r: std::ops::Range<u32>| {
        inp.queries
            .is_some_and(|q| q.has_gpu_conds() && r.into_iter().any(|n| q.gpu_cond(n).is_some()))
    };
    let kpass_plan = crate::kpass::plan(
        inp.frame,
        inp.plan,
        inp.detail,
        inp.ords,
        inp.textures,
        inp.programs,
        inp.clear_fold,
        &has_query,
        inp.has_tupscale,
    );
    let depth_ro = crate::barriers::depth::readonly_depth_passes(
        inp.frame,
        inp.plan,
        inp.detail,
        inp.ords,
        inp.textures,
        inp.clear_fold,
    );
    let mut multi_subres: FastSet<TexId> = FastSet::default();
    let mut single_subres: FastSet<TexId> = FastSet::default();
    for res in inp.textures.values() {
        let single = res.desc.mip_levels <= 1 && res.desc.array_layers <= 1 && res.desc.depth <= 1;
        if single && !multi_subres.contains(&res.barrier_id) {
            single_subres.insert(res.barrier_id);
        } else {
            multi_subres.insert(res.barrier_id);
            single_subres.remove(&res.barrier_id);
        }
    }
    let pass_merge = crate::passmerge::plan(
        inp.frame,
        inp.plan,
        inp.detail,
        inp.ords,
        inp.textures,
        inp.programs,
        inp.reads_scratch,
        inp.pass_images,
        inp.clear_fold,
        &has_query,
        inp.has_tupscale,
        &kpass_plan.is_kpass,
        &depth_ro,
        nxkit_nvn::passes::merge_on() && !crate::nanscan::active() && !crate::diag("watch"),
    );
    let t_barrier = Instant::now();
    let blit_written: FastSet<TexId> = inp
        .textures
        .values()
        .filter(|r| r.desc.format.is_compressed())
        .map(|r| r.barrier_id)
        .collect();
    let frag_mem_barrier = crate::gpu::fragmem::pass_frag_mem_barriers(
        inp.programs,
        inp.frame,
        inp.plan,
        inp.detail,
        inp.ords,
        &pass_merge,
    );
    let gpu_driven = crate::barriers::bufs::collect_gpu_driven(
        inp.plan,
        inp.detail,
        inp.ords,
        &pass_merge.tails,
    );
    let mut direct_kpass_tex: FastSet<TexId> = FastSet::default();
    {
        let mut seen_barrier: FastSet<TexId> = FastSet::default();
        let mut aliased_barrier: FastSet<TexId> = FastSet::default();
        for (&tex_id, res) in inp.textures {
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
        for (idx, pass) in inp.plan.passes.iter().enumerate() {
            if !kpass_plan.is_kpass.get(idx).copied().unwrap_or(false) {
                continue;
            }
            for a in inp.plan.attachments_of(pass) {
                if a.is_untouched() {
                    continue;
                }
                let bid = aliases.get(&a.tex).copied().unwrap_or(a.tex);
                if !direct_kpass_tex.contains(&bid) {
                    continue;
                }
                let direct_ok = a.view.level() == 0
                    && a.view.layer() == 0
                    && inp.textures.get(&a.tex).is_some_and(|r| {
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
    let barrier_plan = barriers.plan_ordered_with_buf(
        inp.frame,
        inp.plan,
        &aliases,
        Some(inp.reads_scratch),
        inp.pass_images,
        &blit_written,
        inp.clear_fold,
        &pass_merge.order,
        &pass_merge.tails,
        &kpass_plan.is_kpass,
        &depth_ro,
        &single_subres,
        &gpu_driven,
        &frag_mem_barrier,
        &direct_kpass_tex,
    );
    stats.barrier_ns = stats
        .barrier_ns
        .saturating_add(nanos(t_barrier, Instant::now()));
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
