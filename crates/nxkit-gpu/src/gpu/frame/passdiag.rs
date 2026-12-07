//! The diagnostic text of a frame: the pass description of `passprof` and the tiny texture dump at the frame end.

use super::*;

impl Gpu {
    /// `NXKIT_DIAG=tiny` at the end of a sampled frame, after the GPU finished: the guest bytes of the tiny textures
    /// that were copied back, and the ranges of `NXKIT_DIAG_WATCH`.
    pub(super) fn tiny_frame_end(
        &self,
        view: &dyn EncodeView,
        textures: &FastMap<TexId, Res>,
        mirrored: &[TexId],
    ) {
        let base = self.guest.address_map().gpu_base();
        let read = |addr: u64, len: usize| {
            let mut buf = vec![0u8; len];
            self.guest
                .read(addr.wrapping_sub(base), &mut buf)
                .ok()
                .map(|()| buf)
        };
        for id in mirrored {
            let (Some(res), Ok(rec)) = (textures.get(id), view.record(*id)) else {
                continue;
            };
            if rec.layout.size == 0
                || rec.layout.size > crate::diag::TINY_MAX
                || !crate::diag::tiny_line()
            {
                continue;
            }
            if let Some(buf) = read(rec.address.get(), rec.layout.size as usize) {
                eprintln!(
                    "DIAG tiny copyback {id:?} {:?} {}x{} at 0x{:x} {}",
                    res.desc.format,
                    res.desc.width,
                    res.desc.height,
                    rec.address.get(),
                    crate::diag::tiny_words(&buf)
                );
            }
        }
        for &(addr, len) in crate::diag::watch_ranges() {
            if let Some(buf) = read(addr, len) {
                eprintln!(
                    "DIAG tiny watch 0x{addr:x} {}",
                    crate::diag::tiny_words(&buf)
                );
            }
        }
    }
}

/// `NXKIT_DIAG=passprof`: what a pass is, for the report.
pub(super) fn describe_pass(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[crate::ordinal::Ordinal],
    textures: &FastMap<TexId, Res>,
    i: usize,
) -> String {
    use crate::detail::CopyKind;
    let p = &plan.passes[i];
    let n = p.cmds.len();
    let cmds = || {
        p.cmds
            .clone()
            .filter_map(|c| Some((frame.cmds.get(c as usize)?, ords.get(c as usize).copied()?)))
    };
    match p.kind {
        PassKind::Render => {
            let what = plan
                .attachments_of(p)
                .first()
                .and_then(|a| textures.get(&a.tex))
                .map_or_else(String::new, |r| {
                    format!(" {}x{} {:?}", r.desc.width, r.desc.height, r.desc.format)
                });
            let draws = cmds().filter(|(c, _)| matches!(c, Cmd::Draw { .. }));
            let count = draws.clone().count();
            let fs = draws
                .clone()
                .next()
                .and_then(|(_, o)| detail.draws.get(o.draw as usize))
                .map_or_else(
                    || "none".to_string(),
                    |d| {
                        d.program
                            .fragment
                            .as_deref()
                            .map_or_else(|| "depth-only".to_string(), str::to_string)
                    },
                );
            format!("render cmds {n} draws {count} fs {fs}{what}")
        }
        PassKind::Compute => {
            let ds: Vec<String> = cmds()
                .filter(|(c, _)| matches!(c, Cmd::Dispatch { .. }))
                .map(|(_, o)| {
                    detail.dispatches.get(o.dispatch as usize).map_or_else(
                        || "?".to_string(),
                        |d| {
                            let [x, y, z] = d.groups;
                            match d.indirect {
                                Some(a) => format!("{} indirect@{a:#x}", d.program),
                                None => format!("{} {x}x{y}x{z}", d.program),
                            }
                        },
                    )
                })
                .collect();
            let more = ds.len().saturating_sub(3);
            let mut s = format!(
                "compute cmds {n} [{}]",
                ds.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
            );
            if more > 0 {
                s.push_str(&format!(" +{more}"));
            }
            s
        }
        PassKind::Copy => {
            let items: Vec<String> = cmds()
                .map(|(c, o)| {
                    let d = detail.copies.get(o.copy as usize);
                    let [w, h, dp] = d.map_or([0; 3], |d| d.size);
                    match (c, d.map(|d| d.kind)) {
                        (Cmd::Copy { src, dst }, k) => format!(
                            "{} {w}x{h}x{dp} {src:?}->{dst:?}",
                            match k {
                                Some(CopyKind::TextureToTexture) => "tex-copy",
                                Some(CopyKind::BufferToTexture) => "buf-to-tex",
                                Some(CopyKind::TextureToBuffer) => "tex-to-buf",
                                Some(CopyKind::Clear) => "clear",
                                _ => "copy",
                            }
                        ),
                        (Cmd::BufferCopy, _) => d.map_or_else(
                            || "buffer".to_string(),
                            |d| match d.kind {
                                CopyKind::BufferFill => {
                                    format!("fill {} bytes @{:#x}", d.bytes, d.dst_addr)
                                }
                                _ => format!(
                                    "buffer-copy {} bytes {:#x}->{:#x}",
                                    d.bytes, d.src_addr, d.dst_addr
                                ),
                            },
                        ),
                        (Cmd::Downsample { src, dst }, _) => {
                            format!("downsample {w}x{h} {src:?}->{dst:?}")
                        }
                        _ => "other".to_string(),
                    }
                })
                .collect();
            let more = items.len().saturating_sub(3);
            let mut s = format!(
                "copy cmds {n} [{}]",
                items.iter().take(3).cloned().collect::<Vec<_>>().join("; ")
            );
            if more > 0 {
                s.push_str(&format!(" +{more}"));
            }
            s
        }
        PassKind::CpuRead => {
            let items: Vec<String> = cmds()
                .filter_map(|(c, _)| match c {
                    Cmd::CpuRead(id) => Some(match textures.get(id) {
                        Some(r) => format!(
                            "{id:?} {}x{} {:?}",
                            r.desc.width, r.desc.height, r.desc.format
                        ),
                        None => format!("{id:?}"),
                    }),
                    _ => None,
                })
                .collect();
            format!("cpuread [{}]", items.join("; "))
        }
        _ => format!("other cmds {n}"),
    }
}

pub(super) fn barr_diag(barrier_plan: &crate::barriers::BarrierPlan) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if crate::diag("barr")
        && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(120)
    {
        let d = barrier_plan.distance;
        eprintln!(
            "DIAG barr distance to the work waited for: earlier frame {} | 1 {} | 2 {} | 3-5 {} | more {} (of {} barriers, {} fence waits on {} fences)",
            d[0],
            d[1],
            d[2],
            d[3],
            d[4],
            barrier_plan.emitted,
            barrier_plan.fences_waited,
            barrier_plan.fence_count
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_mesh_queries(
    ctx: &nxkit_metal::Context,
    vis_pool: &Arc<crate::queries::VisPool>,
    guest: &nxkit_metal::GuestSpace,
    diag_frame: u64,
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[crate::ordinal::Ordinal],
    textures: &FastMap<TexId, Res>,
    need_flicker: bool,
) -> Option<Arc<crate::queries::FrameQueries>> {
    let mesh = crate::meshvis::plan(
        diag_frame,
        frame,
        plan,
        detail,
        ords,
        textures,
        guest,
        need_flicker,
    )
    .map(|m| Box::new(m) as Box<dyn crate::probe::MeshCounts>);
    crate::queries::prepare(ctx, vis_pool, frame, plan, detail, ords, mesh)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_frame_diags(
    gpu: &mut Gpu,
    frame: &Frame,
    plan: &PassPlan,
    view: &dyn EncodeView,
    textures: &FastMap<TexId, Res>,
    mirrored: &[TexId],
    diag_frame: u64,
    stats: &EncodeStats,
    (lum, scan, capture, tracing): (bool, bool, bool, bool),
    dump_bytes: Option<Vec<u8>>,
) {
    let waited = if lum || scan || capture {
        gpu.wait().ok().flatten()
    } else {
        None
    };
    if lum {
        crate::lum::dump(&gpu.ctx);
    }
    if scan {
        crate::nanscan::dump();
    }
    if crate::diag("tiny") && crate::diag::sampled() {
        let _ = gpu.wait();
        gpu.tiny_frame_end(view, textures, mirrored);
    }
    crate::patch::frame_end(stats);
    crate::health::frame(diag_frame, stats);
    if tracing {
        crate::inspect::trace_end(|| {
            let _ = gpu.wait();
        });
    }
    crate::inspect::note_frame(
        diag_frame,
        stats,
        gpu.ring.metrics().snapshot().gpu_total_ns,
    );
    if capture {
        crate::inspect::finish(
            &gpu.ctx,
            crate::inspect::Finish {
                plan,
                frame,
                stats,
                gpu_ns: waited.map(|w| w.gpu_ns),
                texture: &|id| gpu.texture(id),
                dump: dump_bytes,
            },
        );
    }
}

/// Runs post-submit store maintenance and end-of-frame diagnostics.
#[allow(clippy::too_many_arguments)]
pub(super) fn post_submit_cleanup(
    gpu: &mut Gpu,
    frame: &Frame,
    plan: &PassPlan,
    view: &dyn EncodeView,
    textures: &FastMap<TexId, Res>,
    mirrored: &[TexId],
    diag_frame: u64,
    stats: &EncodeStats,
    flags: (bool, bool, bool, bool),
    dump_bytes: Option<Vec<u8>>,
) {
    // Eviction, supersede scans, view trimming, and pool reclamation run after submit so GPU overlap absorbs them.
    gpu.store.end_frame();
    drop(gpu.store.take_retired());
    gpu.store.trim_views_periodic();
    gpu.prune_handle_caches();
    gpu.store.reclaim_recycled();
    finish_frame_diags(
        gpu, frame, plan, view, textures, mirrored, diag_frame, stats, flags, dump_bytes,
    );
}
