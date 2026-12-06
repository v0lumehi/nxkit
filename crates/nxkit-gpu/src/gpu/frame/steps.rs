//! Steps of the frame encode that stand apart: the write tracking, the uploads and the private mode passes.

use super::*;

/// The levels and layers that the frame wrote, and the last pass that wrote them, for the copy-back.
#[allow(clippy::too_many_arguments)]
fn record_write(
    id: TexId,
    pass_idx: usize,
    kind: PassKind,
    textures: &FastMap<TexId, Res>,
    copyback_on: bool,
    first_write: &mut FastMap<TexId, usize>,
    gpu_wrote: &mut Vec<TexId>,
    dirty: &mut FastMap<TexId, (Dirty, usize)>,
) {
    let memoryless = textures
        .get(&id)
        .is_none_or(|r| r.desc.storage == nxkit_metal::Storage::Memoryless);
    if !memoryless && first_write.insert(id, pass_idx).is_none() {
        gpu_wrote.push(id);
    }
    if !memoryless && copyback_on {
        let e = dirty.entry(id).or_default();
        e.1 = pass_idx;
        if kind != PassKind::Render {
            e.0 = Dirty::All;
        }
    }
}

/// What `Gpu::track_writes` finds: the first pass that writes each texture, the textures that the GPU wrote, and the
/// levels and layers that were written with the last pass to write them.
type Written = (
    FastMap<TexId, usize>,
    Vec<TexId>,
    FastMap<TexId, (Dirty, usize)>,
);

/// What `Gpu::rename_begin` prepares for a frame: rename map, slot buffer, merge runs and indirect snapshots.
type RenameSlot = (
    crate::rename::RenameMap,
    Option<Arc<DataBuffer>>,
    Vec<crate::rename::MergeRun>,
    FastMap<(u64, u32), u64>,
);

/// Disjoint `Gpu` borrows needed by [`prepare_batch_with`] to overlap with other frame-prep work.
pub(super) struct BatchCx<'a> {
    pub(super) threads: usize,
    pub(super) overlap: bool,
    pub(super) ctx: &'a Context,
    pub(super) ring: &'a mut BatchRing,
    pub(super) gmem: &'a mut crate::gmem::Gmem,
    pub(super) rename: &'a crate::rename::Renamer,
    pub(super) programs: &'a crate::programs::Programs,
    pub(super) merge_tables: &'a mut Vec<Option<nxkit_metal::ArgumentTable>>,
    pub(super) preload: &'a super::preload::PreloadThread,
}

pub(super) struct BatchPrep {
    pub(super) weights: Vec<u32>,
    pub(super) ends: Vec<usize>,
    pub(super) stream: bool,
    pub(super) batch: nxkit_metal::Batch,
    pub(super) has_tail_cb: bool,
    pub(super) region: usize,
    pub(super) rename: RenameSlot,
    pub(super) merge_table: Option<nxkit_metal::ArgumentTable>,
    pub(super) gmem_buf: Option<Arc<DataBuffer>>,
    pub(super) gmem_logs: Arc<crate::gmem::GmemLogs>,
    pub(super) scratch: Arc<Scratch>,
    pub(super) preload: Option<super::preload::Preload>,
}

/// Splits passes into chunks, acquires the next ring batch, drains prior write logs, and refreshes raw gmem state.
pub(super) fn prepare_batch_with(
    cx: BatchCx<'_>,
    plan: &PassPlan,
    detail: &FrameDetail,
    pools: &Arc<GuestPools>,
    t0: Instant,
) -> Result<BatchPrep> {
    let hitch = crate::diag("hitch");
    let (weights, ends, stream) = super::chunks::split_frame(
        plan,
        detail.draws.len(),
        cx.threads * crate::gpu::CHUNKS_PER_THREAD,
    );
    if hitch {
        mark(t0, "ring-split");
    }
    let t_ring = Instant::now();
    let has_tail_cb = !ends.is_empty()
        && crate::copyback::enabled()
        && !plan.passes.iter().any(|p| p.kind == PassKind::CpuRead);
    let batch = cx.ring.begin(1 + ends.len() + usize::from(has_tail_cb))?;
    PHASES.with(|p| p.borrow_mut()[0] = nanos(t_ring, Instant::now()));
    if hitch {
        mark(t0, "ring-wait");
    }
    let region = ((batch.number() - 1) % nxkit_metal::BATCHES_IN_FLIGHT as u64) as usize;
    cx.gmem.learn(region);
    if hitch {
        mark(t0, "ring-learn");
    }
    let rename = rename_begin_with(
        cx.overlap,
        cx.rename,
        cx.programs,
        cx.gmem.learned(),
        detail,
        pools,
        region,
    );
    let merge_table = if rename.2.is_empty() {
        None
    } else {
        let slot = &mut cx.merge_tables[region];
        if slot.is_none() {
            *slot = nxkit_metal::ArgumentTable::new(cx.ctx, 31, 0).ok();
        }
        slot.clone()
    };
    let gmem_buf = cx.gmem.refresh(region, pools);
    cx.gmem.logs().begin(region, cx.gmem.ranges());
    let gmem_logs = cx.gmem.logs().clone();
    if hitch {
        mark(t0, "ring-gmem");
    }
    let scratch = batch.scratch();
    let preload = super::preload::start(detail, &scratch, cx.preload);
    Ok(BatchPrep {
        weights,
        ends,
        stream,
        batch,
        has_tail_cb,
        region,
        rename,
        merge_table,
        gmem_buf,
        gmem_logs,
        scratch,
        preload,
    })
}

/// Starts the rename slot for the frame when overlap is on, returning the map of CPU buffer handles to renamed
/// bindings read, the buffer of the slot, the merge ranges and CPU-written indirect-arg snapshots.
fn rename_begin_with(
    overlap: bool,
    rename: &crate::rename::Renamer,
    programs: &crate::programs::Programs,
    gmem_learned: &[(u64, u64)],
    detail: &FrameDetail,
    pools: &Arc<GuestPools>,
    region: usize,
) -> RenameSlot {
    if overlap {
        let gpu_writes = rename.note_rw_writes(detail, programs);
        let b = rename.begin_slot(region, detail.rename.as_ref(), gmem_learned, &gpu_writes);
        let runs: Vec<crate::rename::MergeRun> = b
            .merges
            .into_iter()
            .filter_map(|(cap, idx, addr, size, slot, copy2)| {
                let guest = pools.resolve(addr, u64::from(size)).ok()?.real;
                Some(crate::rename::MergeRun {
                    cap,
                    idx,
                    guest,
                    slot,
                    copy2,
                })
            })
            .collect();
        (b.map, b.buf, runs, b.indirect_snaps)
    } else {
        (
            crate::rename::RenameMap::new(),
            None,
            Vec::new(),
            FastMap::default(),
        )
    }
}

impl Gpu {
    /// Captures and serializes a standalone frame dump when `NXKIT_DIAG` frame inspection asks for one.
    pub(super) fn capture_dump(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        view: &dyn EncodeView,
        pools: &Arc<GuestPools>,
        scale: f32,
    ) -> Vec<u8> {
        let _ = self.wait();
        let dump_pool_ids = match view.pool_ids() {
            Some(ids) => ids.to_vec(),
            None => view
                .texture_limit()
                .map_or_else(Vec::new, |l| self.bindless.wanted(l)),
        };
        crate::framedump::collect_and_encode(
            &self.guest,
            scale,
            self.pipelines.depth_zero_to_one(),
            frame,
            plan,
            detail,
            view,
            pools,
            &dump_pool_ids,
            &self.samplers_cache,
            &self.gmem,
            &self.store,
            &self.ctx,
        )
    }

    /// A render target that is copied back stays at the native size, and the other attachments of its passes with it.
    pub(in crate::gpu) fn pin_copyback_targets(
        &self,
        plan: &PassPlan,
        view: &dyn EncodeView,
        uses: &mut FastMap<TexId, Use>,
    ) {
        if crate::copyback::enabled() {
            let cand: FastSet<TexId> = uses
                .iter()
                .filter(|(id, u)| {
                    u.attachment
                        && !u.memoryless
                        && view
                            .record(**id)
                            .is_ok_and(|rec| self.copyback.candidate(**id, rec).is_some())
                })
                .map(|(id, _)| *id)
                .collect();
            if !cand.is_empty() {
                let mut co: FastSet<TexId> = FastSet::default();
                for p in plan.passes.iter().filter(|p| p.kind == PassKind::Render) {
                    let atts = plan.attachments_of(p);
                    if atts.iter().any(|a| cand.contains(&a.tex)) {
                        for a in atts {
                            if !cand.contains(&a.tex) && co.insert(a.tex) {
                                static SHOWN: std::sync::atomic::AtomicU32 =
                                    std::sync::atomic::AtomicU32::new(0);
                                if crate::diag("copyback")
                                    && SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50
                                {
                                    eprintln!(
                                        "DIAG copyback pins {:?} at the native size, it shares a pass with a copied-back texture",
                                        a.tex
                                    );
                                }
                            }
                        }
                    }
                }
                for id in cand {
                    if let Some(u) = uses.get_mut(&id) {
                        u.cpu_read = true;
                    }
                }
                // Co-attachments only share render-pass dimensions with a copyback target: pin them to native
                // resolution without forcing `cpu_read`, `format_view`, `shader_write`, or disabling `memoryless`.
                for id in co {
                    if let Some(u) = uses.get_mut(&id) {
                        u.pin_native = true;
                    }
                }
            }
        }
    }

    /// The first pass that writes each texture, the textures that the GPU wrote and the levels and layers that
    /// the frame wrote (for the copy-back).
    pub(in crate::gpu) fn track_writes(
        frame: &Frame,
        plan: &PassPlan,
        textures: &FastMap<TexId, Res>,
        pass_images: &[crate::images::PassImages],
        clear_fold: &crate::clearfold::ClearFold,
    ) -> Written {
        let mut first_write: FastMap<TexId, usize> =
            FastMap::with_capacity_and_hasher(textures.len(), Default::default());
        let mut gpu_wrote: Vec<TexId> = Vec::with_capacity(32);
        // The levels and layers that the frame wrote, and the last pass that wrote them, for the copy-back.
        let mut dirty: FastMap<TexId, (Dirty, usize)> = FastMap::default();
        let copyback_on = crate::copyback::enabled();
        for (i, p) in plan.passes.iter().enumerate() {
            if clear_fold.skips(i)
                || !matches!(
                    p.kind,
                    PassKind::Render | PassKind::Compute | PassKind::Copy
                )
            {
                continue;
            }
            for a in plan.attachments_of(p) {
                if !a.is_untouched() {
                    record_write(
                        a.tex,
                        i,
                        p.kind,
                        textures,
                        copyback_on,
                        &mut first_write,
                        &mut gpu_wrote,
                        &mut dirty,
                    );
                }
            }
            for cmd_idx in p.cmds.clone() {
                match frame.cmds.get(cmd_idx as usize) {
                    Some(Cmd::Dispatch { writes, .. }) => {
                        for &id in frame.list(*writes) {
                            record_write(
                                id,
                                i,
                                p.kind,
                                textures,
                                copyback_on,
                                &mut first_write,
                                &mut gpu_wrote,
                                &mut dirty,
                            );
                        }
                    }
                    Some(Cmd::Copy { dst: Some(id), .. }) => record_write(
                        *id,
                        i,
                        p.kind,
                        textures,
                        copyback_on,
                        &mut first_write,
                        &mut gpu_wrote,
                        &mut dirty,
                    ),
                    Some(Cmd::Downsample { dst, .. }) => record_write(
                        *dst,
                        i,
                        p.kind,
                        textures,
                        copyback_on,
                        &mut first_write,
                        &mut gpu_wrote,
                        &mut dirty,
                    ),
                    _ => {}
                }
            }
            if let Some(extra) = pass_images.get(i) {
                for &id in &extra.writes {
                    record_write(
                        id,
                        i,
                        p.kind,
                        textures,
                        copyback_on,
                        &mut first_write,
                        &mut gpu_wrote,
                        &mut dirty,
                    );
                }
            }
            if p.kind == PassKind::Render && copyback_on {
                for a in plan.attachments_of(p) {
                    if a.is_untouched() {
                        continue;
                    }
                    let Some((d, _)) = dirty.get_mut(&a.tex) else {
                        continue;
                    };
                    let three_d = textures
                        .get(&a.tex)
                        .is_some_and(|r| r.desc.kind == nxkit_metal::TextureKind::D3);
                    if three_d {
                        *d = Dirty::All;
                    } else if a.store == nxkit_nvn::passes::StoreAction::Store {
                        d.add(a.view.level(), a.view.layer());
                    }
                }
            }
        }
        (first_write, gpu_wrote, dirty)
    }

    /// Uploads the textures that the guest changed, scaled or plain, into the first command buffer. Returns the
    /// textures that were deswizzled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_textures_with(
        ctx: &Context,
        guest: &GuestSpace,
        transfer: &mut Transfer,
        barriers: &mut BarrierState,
        copyback: &CopyBack,
        carries: Vec<(Texture, Res)>,
        view: &dyn EncodeView,
        first: &mut CommandBuffer,
        scratch: &Scratch,
        pools: &Arc<GuestPools>,
        textures: &FastMap<TexId, Res>,
        any_upload: bool,
        skip_cleared: FastSet<TexId>,
        stats: &mut EncodeStats,
    ) -> Vec<TexId> {
        transfer.begin_frame();
        if !any_upload
            && carries.is_empty()
            && !crate::diag::knob_on(crate::diag::KnobBits::FRESH_ZERO)
            && !crate::diag("stale")
        {
            return Vec::new();
        }
        let mut deswizzled = Vec::new();
        let mut zeroer = freshzero::Zeroer::with_skip(
            crate::diag::knob_on(crate::diag::KnobBits::FRESH_ZERO),
            skip_cleared,
        );
        let mut scaled_items = Vec::new();
        let mut plain_items = Vec::new();
        for (id, res) in textures {
            let Ok(rec) = view.record(*id) else { continue };
            if TextureStore::needs_scaled_upload(res, rec) {
                // The guest layout has the native size: a staging texture takes it and a kernel scales it.
                let wait = copyback.upload_waits(rec);
                scaled_items.push((*id, rec, res, wait));
                continue;
            }
            if crate::diag("stale")
                && crate::diag::tex_match(
                    res.desc.format,
                    res.desc.width,
                    res.desc.height,
                    res.desc.array_layers,
                )
            {
                stale_diag_with(guest, *id, rec, res);
            }
            if res.in_place.is_some() {
                // The texture is the guest bytes: a CPU write needs no upload, and the record is in sync.
                if rec.residency == nxkit_nvn::resource::Residency::GuestNewer {
                    deswizzled.push(*id);
                }
                continue;
            }
            if !TextureStore::needs_upload(res, rec) {
                if zeroer.zero(ctx, first, res) {
                    barriers.seed(res.barrier_id, Stages::FRAGMENT);
                }
                continue;
            }
            let wait = copyback.upload_waits(rec);
            plain_items.push((*id, rec, res, wait));
        }

        let mut scaled_queued = Vec::new();
        if !scaled_items.is_empty() || !plain_items.is_empty() {
            match transfer.begin_batch(first) {
                Ok(mut batch) => {
                    stats.compute_passes += 1;
                    for (id, rec, res, wait) in scaled_items {
                        let t_up = Instant::now();
                        let r = batch.upload_scaled(scratch, pools, rec, res, wait);
                        stats.upload_ns += nanos(t_up, Instant::now());
                        match r {
                            Ok(()) => scaled_queued.push((id, res.barrier_id)),
                            Err(why) => {
                                stats.scaled_upload_lost += 1;
                                stats.skip(why);
                            }
                        }
                    }
                    static UPLOADS: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    for (id, rec, res, wait) in plain_items {
                        let t_up = Instant::now();
                        let r = batch.upload(scratch, pools, rec, res, wait);
                        stats.upload_ns += nanos(t_up, Instant::now());
                        if crate::diag("upload")
                            && crate::diag::tex_filtered()
                            && crate::diag::tex_match(
                                res.desc.format,
                                res.desc.width,
                                res.desc.height,
                                res.desc.array_layers,
                            )
                            && crate::diag::first(&UPLOADS, 200)
                        {
                            eprintln!(
                                "DIAG upload {id:?} {:?} {}x{} levels {} at {:#x} flags {:#x} packaged {:?} block 2^{} residency {:?} scaled {} linear {}: {:?}",
                                res.desc.format,
                                res.desc.width,
                                res.desc.height,
                                res.desc.mip_levels,
                                rec.address.get(),
                                rec.desc.flags,
                                rec.desc.packaged_block,
                                rec.layout.tile_h,
                                rec.residency,
                                res.scaled,
                                rec.layout.linear,
                                r.as_ref().err()
                            );
                        }
                        match r {
                            Ok(stages) => {
                                stats.uploads += 1;
                                deswizzled.push(id);
                                barriers.seed(res.barrier_id, stages);
                            }
                            Err(why) => stats.skip(why),
                        }
                    }
                    if let Err(why) = batch.finish() {
                        stats.skip(why);
                    }
                }
                Err(why) => {
                    for _ in 0..scaled_items.len() {
                        stats.scaled_upload_lost += 1;
                        stats.skip(why);
                    }
                    for _ in 0..plain_items.len() {
                        stats.skip(why);
                    }
                }
            }
        }

        zeroer.report();
        // The scaled textures that became native keep their contents: the same pass scales them down. Their records
        // stay as they are, since the GPU copy is still the newer one.
        let mut carried = Vec::new();
        for (from, to) in carries {
            if transfer.queue_carry(&from, &to) {
                carried.push(to.barrier_id);
            } else {
                stats.skip(Skip::Transfer);
            }
        }
        if !scaled_queued.is_empty() || !carried.is_empty() {
            let (scaled, lost) = transfer.flush_scaled(first);
            let scaled = scaled.min(scaled_queued.len() as u32);
            stats.scaled_uploads += scaled;
            stats.uploads += scaled;
            stats.scaled_upload_lost += lost;
            stats.compute_passes += 1;
            for barrier_id in carried {
                barriers.seed(barrier_id, Stages::DISPATCH);
            }
            // The scaling writes the texture with compute stages. A texture that lost part of
            // its write still changed, so every queued texture gets the seed.
            for (id, barrier_id) in scaled_queued {
                if lost == 0 {
                    deswizzled.push(id);
                }
                barriers.seed(barrier_id, Stages::DISPATCH);
            }
        }
        deswizzled
    }

    /// Attaches deferred `meshvis` and flicker metadata so mesh visibility finishes asynchronously at batch completion.
    pub(super) fn attach_mesh_queries(
        &self,
        queries: Option<&mut Arc<crate::queries::FrameQueries>>,
        flicker_slot: Option<usize>,
    ) {
        let print = crate::diag("meshvis");
        if (print || flicker_slot.is_some())
            && let Some(q) = queries.and_then(Arc::get_mut)
        {
            q.set_mesh_meta(crate::queries::MeshMeta {
                print,
                flicker_slot,
                gmem_ranges: if print {
                    self.gmem.ranges()
                } else {
                    Arc::default()
                },
                gmem_learned: if print {
                    self.gmem.learned().to_vec()
                } else {
                    Vec::new()
                },
            });
        }
    }

    /// Encodes a non-blocking 160x90 compute thumbnail copy of the presented texture when a flicker burst is active.
    pub(super) fn encode_flicker_thumb(
        &self,
        frame: &Frame,
        textures: &FastMap<TexId, Res>,
        cb: Option<&mut nxkit_metal::CommandBuffer>,
        scratch: &nxkit_metal::Scratch,
        flicker_slot: Option<usize>,
    ) {
        let (Some(slot), Some(cb)) = (flicker_slot, cb) else {
            return;
        };
        let Some(id) = frame.cmds.iter().rev().find_map(|c| match c {
            Cmd::Present(id) => Some(*id),
            _ => None,
        }) else {
            return;
        };
        let tex = textures
            .get(&id)
            .map(|r| r.tex.clone())
            .or_else(|| self.texture(id));
        if let Some(tex) = tex {
            crate::inspect::flicker_encode(&self.ctx, &self.pipelines, cb, scratch, &tex, slot);
        }
    }
}
