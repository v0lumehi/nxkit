//! The encode of a frame: the passes cut into chunks, run on the threads and committed in order.

use super::*;

mod chunks;
mod passdiag;
mod prefix;
mod steps;
#[cfg(test)]
mod tests;

use chunks::run_chunk;
use passdiag::describe_pass;

impl Gpu {
    /// Encodes a held frame and submits it.
    ///
    /// `frame` and `plan` come from `nxkit-nvn` (`Frame` and `analyse`). `detail` carries what the commands of the
    /// frame bound, `view` gives the texture records and resolves texture handles. `pools` is the pool snapshot of
    /// the flush. The batch keeps it until the GPU is done. `scale` is the factor for textures that are rendered into
    /// (2.0 for 1080p to 4K, 1.0 for none). The call returns when the command buffers are committed. The GPU runs on.
    /// Call [`Gpu::wait`] before the CPU reads a texture that the report lists in `copied_back`.
    pub fn encode_frame(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        view: &dyn EncodeView,
        pools: &Arc<GuestPools>,
        detail: &FrameDetail,
        scale: f32,
    ) -> Result<EncodeReport> {
        nxkit_metal::autorelease_pool(|| {
            self.encode_frame_inner(frame, plan, view, pools, detail, scale)
        })
    }

    fn encode_frame_inner(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        view: &dyn EncodeView,
        pools: &Arc<GuestPools>,
        detail: &FrameDetail,
        scale: f32,
    ) -> Result<EncodeReport> {
        crate::refresh_knobs();
        // A swapped shader (W37): the programs read again and the ICBs of the old pipelines go.
        if let Some(f) = &mut self.swaps
            && let Some(swaps) = f.tick(detail)
        {
            self.programs.set_swaps(swaps);
            self.reads_decl.clear();
            self.icbs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
        }
        // The handles that shaders read from uniform buffers become texture binds of their draws and dispatches
        // (`ubotex`), so that everything after this resolves them as bound textures.
        let augmented = self.augment_ubotex(detail);
        let detail = augmented.as_ref().unwrap_or(detail);
        self.native.begin_frame();
        let diag_frame = crate::diag::begin_frame();
        crate::patch::frame_begin(plan.passes.len(), detail.draws.len());
        let lum = crate::lum::begin();
        let capture = crate::inspect::begin(diag_frame);
        let dump_bytes = (capture && crate::inspect::wants_dump())
            .then(|| self.capture_dump(frame, plan, detail, view, pools, scale));
        let tracing = crate::inspect::trace_begin(&self.ctx);
        let scan = crate::nanscan::begin(&self.ctx);
        let has_present = frame.cmds.iter().any(|c| matches!(c, Cmd::Present(_)));
        let flicker_slot =
            crate::inspect::flicker_begin_slot(diag_frame, detail.draws.len() as u32, has_present);
        let t0 = Instant::now();
        MARKS.with(|m| m.borrow_mut().clear());
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let mut stats = EncodeStats::default();
        let builds_before = self.pipelines.counts().0;
        // Split disjoint `Gpu` borrows so batch prep, texture uses, and image uses overlap.
        let threads = self.threads;
        let cx = steps::BatchCx {
            threads,
            overlap: self.overlap,
            ctx: &self.ctx,
            ring: &mut self.ring,
            gmem: &mut self.gmem,
            rename: &self.rename,
            programs: &self.programs,
            merge_tables: &mut self.merge_tables,
            preload: &self.preload,
        };
        let (img_decl, img_scratch, programs) =
            (&mut self.img_decl, &mut self.img_scratch, &self.programs);
        let (batch_res, image_uses, (mut uses, ords, run_at)) = jobs::join3(
            threads,
            || steps::prepare_batch_with(cx, plan, detail, pools, t0),
            || crate::images::uses(img_decl, img_scratch, programs, view, detail),
            || {
                (
                    collect_uses(frame, plan, &detail.copies),
                    ordinals(frame),
                    build_run_at(&detail.runs),
                )
            },
        );
        let steps::BatchPrep {
            weights,
            ends,
            stream,
            mut batch,
            has_tail_cb,
            region,
            rename: (rename_map, rename_buf, merges, indirect_snaps),
            merge_table,
            gmem_buf,
            gmem_logs,
            scratch,
            preload,
        } = batch_res?;
        mark(t0, "ring");
        let hitch = crate::diag("hitch");
        let diag_meshvis = crate::diag("meshvis");
        let ctx_q = self.ctx.clone();
        let vis_q = Arc::clone(&self.vis_pool);
        let guest_q = self.guest.clone();
        let need_flicker = flicker_slot.is_some();
        let (
            TexPrep {
                textures,
                any_upload,
                reads_pool,
                mut handles,
            },
            queries_pre,
        ) = jobs::join2(
            self.threads,
            || {
                self.prepare_textures_and_handles(
                    frame,
                    plan,
                    view,
                    pools,
                    detail,
                    &ords,
                    scale,
                    t0,
                    &image_uses,
                    &mut uses,
                    &mut stats,
                )
            },
            || {
                if !diag_meshvis {
                    passdiag::prepare_mesh_queries(
                        &ctx_q,
                        &vis_q,
                        &guest_q,
                        diag_frame,
                        frame,
                        plan,
                        detail,
                        &ords,
                        &FastMap::default(),
                        need_flicker,
                    )
                } else {
                    None
                }
            },
        );
        self.imgdump_step(view, detail, &textures);
        let native = self.native.prepare(
            &crate::native::PrepareCx {
                ctx: &self.ctx,
                guest: &self.guest,
                pipelines: &self.pipelines,
                frame,
                detail,
                view,
                textures: &textures,
                store: &self.store,
                pools: (&self.copyback, self.gmem.learned()),
                scale,
            },
            &mut stats,
        );
        let PreEncode {
            pass_images,
            clear_fold,
            first_write,
            gpu_wrote,
            dirty,
            reads_ns,
        } = self.prepare_pre_encode(
            frame,
            plan,
            view,
            detail,
            &ords,
            &image_uses,
            &textures,
            &mut handles,
            reads_pool,
            &native,
            &mut stats,
        );
        pass_shape_diag(frame, plan, &textures);
        mark(t0, "pre-ring");
        let keep: Arc<Keep> = {
            // Every write of the frame to the pool tables is done (`pool_prepare`, `resolve_handles`, `pool_release`,
            // the images). The ring waited for the batch that used `region` before, so no frame reads its copy.
            self.bindless.sync(region);
            let mut tables = self.bindless.pool_buffers(region);
            tables.extend(rename_buf);
            let mut all: Vec<Texture> =
                Vec::with_capacity(textures.len().saturating_add(handles.keep.len()));
            all.extend(textures.values().map(|r| r.tex.clone()));
            all.extend(handles.keep);
            Arc::new((all, tables, gmem_buf.clone(), pools.clone()))
        };

        if hitch {
            mark(t0, "keep-sync");
        }
        let ahead = if stream { batch.stream_prefix(2) } else { None };

        let (first, rest) = batch
            .buffers()
            .split_first_mut()
            .ok_or(MetalError::Invalid("the batch has no buffers"))?;
        first.retain(keep.clone());
        let mut queries = if diag_meshvis {
            passdiag::prepare_mesh_queries(
                &self.ctx,
                &self.vis_pool,
                &self.guest,
                diag_frame,
                frame,
                plan,
                detail,
                &ords,
                &textures,
                need_flicker,
            )
        } else {
            queries_pre
        };
        self.attach_mesh_queries(queries.as_mut(), flicker_slot);
        if let Some(b) = queries.as_ref().and_then(|q| q.buffer()) {
            first.retain(b.clone());
        }
        if hitch {
            mark(t0, "queries");
        }
        let preloaded = preload::finish(preload);
        mark(t0, "preload");
        let uploaded = Mutex::new(FastMap::default());
        let (cur_epoch, completed_epoch) = self.begin_barrier_epoch();
        let carries = self.store.take_carries();
        let has_tupscale = self.tupscale.is_some();
        let draw_diag_any = crate::diag::skip_list_on()
            || crate::patch::draw_on()
            || crate::diag("draw")
            || crate::diag("ubodump")
            || crate::diag("ubo")
            || crate::diag("tex")
            || crate::diag("pixel");
        let empty_barriers = crate::barriers::BarrierPlan::default();
        let empty_merge = crate::passmerge::PassMerge::default();
        let prep_sh = Shared {
            ctx: &self.ctx,
            frame,
            plan,
            detail,
            table: view,
            textures: &textures,
            texture_store: &self.store,
            programs: &self.programs,
            pipelines: &self.pipelines,
            env: Env {
                handles: &handles.map,
                fits: &handles.fits,
                fits_bits: &handles.fits_bits,
                images: &handles.images,
                gmem: crate::gmem::GmemEnv {
                    map: gmem_buf.as_ref().map_or(0, |b| b.gpu_address()),
                    logs: Some((&*gmem_logs, region)),
                },
                pools: self.bindless.pools(region),
                rename: &rename_map,
                guest_pools: pools,
                default_sampler: self.bindless.default_sampler_id(),
                samplers: self.bindless.sampler_table(),
                statics: self.bindless.statics(),
                scale,
            },
            guest: &self.guest,
            pools,
            ordinals: &ords,
            run_at: &run_at,
            barriers: &empty_barriers,
            fences: &[],
            transfer: None,
            first_write: &first_write,
            uploaded: &uploaded,
            preloaded: &preloaded,
            indirect_snaps: &indirect_snaps,
            has_captures: detail.has_captures(),
            frag_mem_barrier: &[],
            clear_fold: &clear_fold,
            pass_merge: &empty_merge,
            is_kpass: &[],
            depth_ro: &[],
            draw_diag_any,
            has_trace_fs: crate::settings::live().trace_fs.is_some(),
        };
        stats.barrier_ns = reads_ns;
        let prefix_inp = prefix::PrefixInput {
            ctx: &self.ctx,
            guest: &self.guest,
            view,
            frame,
            plan,
            detail,
            ords: &ords,
            pools,
            textures: &textures,
            pass_images: &pass_images,
            clear_fold: &clear_fold,
            queries: queries.as_deref(),
            reads_scratch: &self.reads_scratch,
            programs: &self.programs,
            pipelines: &self.pipelines,
            copyback: &self.copyback,
            scratch: &scratch,
            merge_table: &merge_table,
            merges: &merges,
            ends: &ends,
            any_upload,
            cur_epoch,
            completed_epoch,
            has_tupscale,
            overlap: self.overlap,
            carries,
        };
        let prof = if crate::passprof::on() {
            crate::passprof::begin_frame(&self.ctx, plan, |i| {
                describe_pass(frame, plan, detail, &ords, &textures, i)
            })
        } else {
            None
        };
        chunks::prepare_chunks(
            &self.ctx,
            ends.len(),
            &mut self.chunk_tables,
            &mut self.chunk_scratches,
        )?;
        let can_early_lead = ahead.is_some()
            && !has_tupscale
            && self.threads > 1
            && ends.len() >= 2
            && rest.len() >= 2
            && self.tupscale.is_none();
        let num_cbs = 1 + rest.len() as u32;
        let (
            prefix_out,
            prepped,
            early_lead,
            tail_rest,
            tail_tables,
            tail_cs,
        ) = if can_early_lead {
            let ctx_ref = &self.ctx;
            let icbs_ref = &self.icbs;
            let barriers_ref = &mut self.barriers;
            let transfer_ref = &mut self.transfer;
            let rename_ref = &self.rename;
            let preprep_scratches = &mut self.preprep_scratches;
            let fence_pool = &mut self.fence_pools[region];
            let (lead_cb, tail_rest) = rest.split_first_mut().expect("rest.len() >= 2");
            let (lead_tables, tail_tables) =
                self.chunk_tables.split_first().expect("ends.len() >= 2");
            let (lead_cs, tail_cs) =
                self.chunk_scratches.split_first_mut().expect("ends.len() >= 2");
            let ahead_ref = ahead.as_ref().expect("ahead checked");
            let (prepped, lead_out) = nxkit_metal::thread::Pool::side().join(
                || {
                    crate::encode::prepare_mega_passes(
                        &prep_sh,
                        &scratch,
                        self.threads,
                        preprep_scratches,
                    )
                },
                || {
                    nxkit_metal::autorelease_pool(|| -> Result<_> {
                        let out = prefix::run_prefix(
                            prefix_inp,
                            barriers_ref,
                            transfer_ref,
                            first,
                            &mut stats,
                            rename_ref,
                        );
                        let need_fences = out.barrier_plan.fence_count as usize;
                        while fence_pool.len() < need_fences {
                            fence_pool.push(ctx_ref.new_fence()?);
                        }
                        let (_, lead_ce) = chunks::rechunk(
                            plan,
                            &out.pass_merge,
                            &out.kpass_plan.is_kpass,
                            &weights,
                            &ends,
                            true,
                        );
                        let lead_end = lead_ce
                            .first()
                            .copied()
                            .unwrap_or(0)
                            .min(out.pass_merge.order.len());
                        ahead_ref.finish(0, first);
                        let empty_prepped = crate::encode::PreppedPasses::default();
                        let shared_lead = Shared {
                            barriers: &out.barrier_plan,
                            fences: fence_pool,
                            transfer: Some(&*transfer_ref),
                            frag_mem_barrier: &out.frag_mem_barrier,
                            pass_merge: &out.pass_merge,
                            is_kpass: &out.kpass_plan.is_kpass,
                            depth_ro: &out.depth_ro,
                            ..prep_sh
                        };
                        let sh_lead = crate::encode::EncodeCtx {
                            sh: shared_lead,
                            icbs: icbs_ref,
                            native: native.as_ref(),
                            tupscale: None,
                            queries: queries.as_deref(),
                            prof: prof.as_ref().map(|p| p as &dyn crate::probe::PassClock),
                            probes: &super::PROBES,
                            prepped: &empty_prepped,
                        };
                        let (start, cpu0) =
                            (Instant::now(), nxkit_metal::thread::cpu_time_ns());
                        let lead_res = chunks::run_chunk(
                            &sh_lead,
                            lead_cb,
                            lead_tables,
                            lead_cs,
                            &scratch,
                            &keep,
                            &out.pass_merge.order[..lead_end],
                        );
                        ahead_ref.finish(1, lead_cb);
                        let lead_timing = ChunkTiming {
                            delay_ns: 0,
                            wall_ns: nanos(start, Instant::now()),
                            cpu_ns: nxkit_metal::thread::cpu_time_ns().saturating_sub(cpu0),
                            passes: lead_end,
                        };
                        Ok((out, lead_end, lead_res, lead_timing))
                    })
                },
            );
            let (out, lead_end, lead_res, lead_timing) = lead_out?;
            (
                out,
                prepped,
                Some((lead_end, lead_res, lead_timing)),
                tail_rest,
                tail_tables,
                tail_cs,
            )
        } else {
            let (out, prepped) = if has_tupscale || self.threads <= 1 {
                let out = prefix::run_prefix(
                    prefix_inp,
                    &mut self.barriers,
                    &mut self.transfer,
                    first,
                    &mut stats,
                    &self.rename,
                );
                (out, crate::encode::PreppedPasses::default())
            } else {
                let (prepped, out) = nxkit_metal::thread::Pool::side().join(
                    || {
                        crate::encode::prepare_mega_passes(
                            &prep_sh,
                            &scratch,
                            self.threads,
                            &mut self.preprep_scratches,
                        )
                    },
                    || {
                        nxkit_metal::autorelease_pool(|| {
                            prefix::run_prefix(
                                prefix_inp,
                                &mut self.barriers,
                                &mut self.transfer,
                                first,
                                &mut stats,
                                &self.rename,
                            )
                        })
                    },
                );
                (out, prepped)
            };
            let need_fences = out.barrier_plan.fence_count as usize;
            let pool = &mut self.fence_pools[region];
            while pool.len() < need_fences {
                pool.push(self.ctx.new_fence()?);
            }
            (
                out,
                prepped,
                None,
                rest,
                &self.chunk_tables[..],
                &mut self.chunk_scratches[..],
            )
        };
        let shared = Shared {
            barriers: &prefix_out.barrier_plan,
            fences: &self.fence_pools[region],
            transfer: Some(&self.transfer),
            frag_mem_barrier: &prefix_out.frag_mem_barrier,
            pass_merge: &prefix_out.pass_merge,
            is_kpass: &prefix_out.kpass_plan.is_kpass,
            depth_ro: &prefix_out.depth_ro,
            ..prep_sh
        };
        let tupscale = self.tupscale.as_ref().and_then(|t| t.prepare(&shared));
        let sh = crate::encode::EncodeCtx {
            sh: shared,
            icbs: &self.icbs,
            native: native.as_ref(),
            tupscale: tupscale.as_ref(),
            queries: queries.as_deref(),
            prof: prof.as_ref().map(|p| p as &dyn crate::probe::PassClock),
            probes: &super::PROBES,
            prepped: &prepped,
        };
        if !frame.gates.is_empty() && crate::diag("rendercond") && crate::diag::sampled() {
            crate::gatediag::frame(&sh);
        }
        let adj_weights = crate::encode::preprep_weights(&weights, &prepped);
        let eff_weights = adj_weights.as_deref().unwrap_or(&weights);
        let (base_idx, pass_offset, chunk_weights, chunk_ends) =
            if let Some((lead_end, _, _)) = &early_lead {
                let (cw, ce) = chunks::rechunk_tail(
                    plan,
                    &prefix_out.pass_merge,
                    &prefix_out.kpass_plan.is_kpass,
                    eff_weights,
                    *lead_end,
                    ends.len().saturating_sub(1),
                );
                (2usize, *lead_end, cw, ce)
            } else {
                let (cw, ce) = chunks::rechunk(
                    plan,
                    &prefix_out.pass_merge,
                    &prefix_out.kpass_plan.is_kpass,
                    eff_weights,
                    &ends,
                    ahead.is_some(),
                );
                (1usize, 0usize, cw, ce)
            };
        let mut start = 0;
        let (chunk_cbs, tail_cbs) = tail_rest.split_at_mut(chunk_ends.len().min(tail_rest.len()));
        let items: Vec<_> = chunk_cbs
            .iter_mut()
            .zip(chunk_ends.iter().map(|&e| {
                let r = start..e;
                start = e;
                r
            }))
            .zip(tail_tables)
            .zip(tail_cs)
            .enumerate()
            .map(|(i, (((cb, r), tables), cs))| {
                let w: u64 = chunk_weights[r.clone()].iter().map(|w| u64::from(*w)).sum();
                let abs_r = (pass_offset + r.start)..(pass_offset + r.end);
                (
                    w,
                    (base_idx + i, cb, &prefix_out.pass_merge.order[abs_r], tables, cs),
                )
            })
            .collect();
        mark(t0, "pre-chunks");
        let t_chunks = Instant::now();
        let stream_chunks = if early_lead.is_none() {
            // Nothing more is encoded into the first command buffer in this case: the part before the first cut is committed as soon
            // as the thread that ends its last command buffer is done.
            if let Some(a) = &ahead {
                a.finish(0, first);
            }
            ahead.is_some()
        } else {
            false
        };
        let run_chunk_job = |(index, cb, indices, tables, cs): (
            usize,
            &mut CommandBuffer,
            &[usize],
            &Tables,
            &mut crate::encode::ChunkScratch,
        )| {
            let (start, cpu0) = (Instant::now(), nxkit_metal::thread::cpu_time_ns());
            let passes = indices.len();
            let r = run_chunk(&sh, cb, tables, cs, &scratch, &keep, indices);
            if stream_chunks
                && let Some(a) = &ahead
                && index < a.count()
            {
                nxkit_metal::autorelease_pool(|| a.finish(index, cb));
            }
            let timing = ChunkTiming {
                delay_ns: nanos(t_chunks, start),
                wall_ns: nanos(start, Instant::now()),
                cpu_ns: nxkit_metal::thread::cpu_time_ns().saturating_sub(cpu0),
                passes,
            };
            (r, timing)
        };
        let parallel_cb = has_tail_cb
            && !tail_cbs.is_empty()
            && !dirty.is_empty()
            && prof.is_none()
            && self.threads > 1;
        let tail_job = parallel_cb.then(|| {
            (
                &mut tail_cbs[0],
                super::handles::copyback::CopyBackCx {
                    copyback: &mut self.copyback,
                    transfer: &self.transfer,
                    store: &self.store,
                    barriers: &mut self.barriers,
                },
            )
        });
        let (parallel_res, mut copied_back) = chunks::run_chunks_with_copyback(
            self.threads,
            t_chunks,
            stream_chunks,
            items,
            run_chunk_job,
            tail_job,
            &scratch,
            &keep,
            view,
            &textures,
            &dirty,
            pools,
            &mut stats,
        );
        if let Some((_, (lead_stats, lead_copied), lead_timing)) = early_lead {
            stats.add(&lead_stats);
            copied_back.extend(lead_copied);
            CHUNKS.with(|c| c.borrow_mut().insert(0, lead_timing));
        }
        let (mirrored, mirrored_ranges) = chunks::finish_copyback(
            self,
            parallel_res,
            tail_rest.last_mut(),
            &scratch,
            view,
            &textures,
            &dirty,
            &copied_back,
            pools.as_ref(),
            &mut stats,
            prof.as_ref(),
        );

        // And their words that the GPU wrote go back into guest memory after the last pass.
        let t_merge = crate::diag("rename").then(Instant::now);
        if let (Some(table), Some(cb)) = (&merge_table, tail_rest.last_mut())
            && crate::rename::merge_encode(
                &self.pipelines,
                cb,
                table,
                &scratch,
                &merges,
                crate::rename::Phase::Out,
            )
            .is_err()
        {
            stats.skip(Skip::Encode);
        }
        if let Some(t) = t_merge {
            self.rename.cost_add(7, nanos(t, Instant::now()));
        }

        self.encode_flicker_thumb(
            frame,
            &textures,
            tail_rest.last_mut(),
            &scratch,
            flicker_slot,
        );
        if let Some(p) = prof {
            crate::passprof::end_frame(p);
        }
        stats.barriers_emitted = prefix_out.barrier_plan.emitted;
        stats.barriers_avoided = prefix_out.barrier_plan.avoided;
        stats.command_buffers = num_cbs;
        stats.pipeline_builds = self.pipelines.counts().0.saturating_sub(builds_before) as u32;
        mark(t0, "chunk-end");
        stats.encode_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        hitch_diag(&stats, detail.draws.len());

        // ICBs and argument buffers made during the encode join the residency set before the commit.
        let t_commit = Instant::now();
        self.ctx.commit_residency_for_submit();
        let t_submit = Instant::now();
        let submitted = batch.submit()?;
        PHASES.with(|p| {
            let mut p = p.borrow_mut();
            p[2] = nanos(t_commit, t_submit);
            p[3] = nanos(t_submit, Instant::now());
        });
        let number = submitted.number();
        self.in_flight.push_back((cur_epoch, submitted.clone()));
        self.last = Some(submitted);
        self.copyback.submitted(number, &mirrored_ranges);
        // Eviction, supersede scans, view trimming, and pool reclamation run after submit so GPU overlap absorbs them.
        self.store.end_frame();
        drop(self.store.take_retired());
        self.store.trim_views_periodic();
        self.prune_handle_caches();
        self.store.reclaim_recycled();
        passdiag::finish_frame_diags(
            self,
            frame,
            plan,
            view,
            &textures,
            &mirrored,
            diag_frame,
            &stats,
            (lum, scan, capture, tracing),
            dump_bytes,
        );
        Ok(EncodeReport {
            batch: number,
            deswizzled: prefix_out.deswizzled,
            gpu_wrote,
            copied_back,
            mirrored,
            stats,
            queries,
        })
    }
}
