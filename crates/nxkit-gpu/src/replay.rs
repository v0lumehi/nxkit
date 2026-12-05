//! Deterministic `<2s` offline single-frame GPU replayer over [`crate::framedump`].

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use nxkit_metal::{ArchiveConfig, Context, GobOrder, GuestMemory, GuestSpace};
use nxkit_nvn::frame::Cmd;
use nxkit_nvn::resource::TexId;

use crate::framedump::{FrameDump, decode};
use crate::gpu::{
    Gpu, GpuConfig,
    seed::{diff_guest_chunks, write_guest_chunks},
};
use crate::guestpools::{NoPins, per_pool, whole};
use crate::inspect::{convert_image, png};

/// Configuration for running an offline frame replay.
#[derive(Clone, Debug)]
pub struct ReplayConfig {
    /// Path to `frame.nxdump` (or the capture folder containing `frame.nxdump`).
    pub dump_path: PathBuf,
    /// Path to `<run>/shaders`.
    pub shader_dir: PathBuf,
    /// Optional single pipeline archive.
    pub archive: Option<PathBuf>,
    /// Optional sharded pipeline archive directory.
    pub archive_shards: Option<PathBuf>,
    /// Maximum open shard archives (`0` uses the default).
    pub open_shards: usize,
    /// Compile base pipelines before specializing.
    pub compile_bases: bool,
    /// Require exact specializations instead of fallback.
    pub exact_only: bool,
    /// Writable folder for the runtime pipeline cache (`pipecache/`).
    pub runtime_cache: Option<PathBuf>,
    /// Build identifier used to validate the runtime cache.
    pub build_id: u64,
    /// Encoder thread count (`0` uses default).
    pub threads: usize,
    /// Title temporal upscale config from `game.json`, if any.
    pub temporal_upscale: Option<crate::TemporalUpscale>,
    /// Guest texture GOB order (`GobOrder::Switch2` for Ounce titles).
    pub gob_order: GobOrder,
    /// Number of timed iterations after 1 warmup iteration.
    pub iters: usize,
    /// Optional render scale override (`None` uses the scale recorded in the dump).
    pub scale_override: Option<f32>,
    /// Optional target resolution `(width, height)` to upscale the presented picture via [`nxkit_metal::PresentUpscaler`].
    pub present_upscale_to: Option<(u32, u32)>,
    /// Optional output path for the final presented PNG.
    pub out_png: Option<PathBuf>,
}

/// Metrics and output hash returned by [`run`].
#[derive(Clone, Debug)]
pub struct ReplayResult {
    /// Dump file read + binary decode duration (ms).
    pub load_ms: f64,
    /// Metal context + guest space + pool + pipeline archive setup duration (ms).
    pub setup_ms: f64,
    /// Warmup iteration duration (ms).
    pub warmup_ms: f64,
    /// Median CPU encode duration across timed iterations (ms).
    pub encode_ms_median: f64,
    /// Median GPU command buffer duration across timed iterations (ms).
    pub gpu_ms_median: f64,
    /// Median MetalFX spatial present upscale GPU duration across timed iterations (`0.0` when disabled).
    pub upscale_ms_median: f64,
    /// Per-iteration CPU encode durations (ms).
    pub encode_ms: Vec<f64>,
    /// Per-iteration GPU durations (ms).
    pub gpu_ms: Vec<f64>,
    /// Total encoded draws on the final iteration.
    pub draws: u32,
    /// Total passes in the frame plan.
    pub passes: u32,
    /// Presented output width (pixels).
    pub width: u32,
    /// Presented output height (pixels).
    pub height: u32,
    /// CRC-32 of the converted RGBA8 output image.
    pub crc32: u32,
    /// Total dumped guest memory bytes in `chunks`.
    pub chunks_bytes: u64,
    /// Total dumped GPU texture payload bytes in `gpu_textures`.
    pub gpu_tex_bytes: u64,
    /// Number of read-only `rt-*.mtl4archive` runtime lookup files attached.
    pub runtime_archives: usize,
    /// Pipelines built across warmup and timed iterations.
    pub pipeline_builds: u32,
    /// Textures deswizzled on the final iteration.
    pub deswizzled: usize,
}

fn resolve_dump_file(p: &std::path::Path) -> PathBuf {
    if p.is_dir() {
        p.join("frame.nxdump")
    } else {
        p.to_path_buf()
    }
}

fn presented_tex(dump: &FrameDump) -> Option<TexId> {
    dump.frame.cmds.iter().rev().find_map(|c| match c {
        Cmd::Present(id) => Some(*id),
        _ => None,
    })
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// Replays a captured `NXFDUMP1` frame offline on Metal 4 without running the game CPU.
pub fn run(cfg: &ReplayConfig) -> Result<ReplayResult, String> {
    let t_load = Instant::now();
    let dump_file = resolve_dump_file(&cfg.dump_path);
    let raw =
        std::fs::read(&dump_file).map_err(|e| format!("read {}: {e}", dump_file.display()))?;
    let dump = decode(&raw)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let chunks_bytes: u64 = dump.chunks.iter().map(|(_, b)| b.len() as u64).sum();
    let gpu_tex_bytes: u64 = dump
        .gpu_textures
        .iter()
        .flat_map(|g| g.slices.iter())
        .map(|(_, _, b)| b.len() as u64)
        .sum();

    let t_setup = Instant::now();
    let ctx = Context::system_default().map_err(|e| format!("Metal context: {e}"))?;
    let use_whole = !crate::settings::env().gpu_buffer_pools;
    let (space, pool_set) = if use_whole {
        let mem = Arc::new(
            GuestMemory::map_below(&ctx, dump.guest_len, u64::MAX, &[0])
                .map_err(|e| format!("whole guest memory: {e}"))?,
        );
        let space = GuestSpace::over(&mem).map_err(|e| format!("whole guest space: {e}"))?;
        write_guest_chunks(&space, &dump.chunks)?;
        let pool_set = whole(&mem);
        (space, pool_set)
    } else {
        let space =
            GuestSpace::sparse(dump.guest_len).map_err(|e| format!("sparse guest space: {e}"))?;
        write_guest_chunks(&space, &dump.chunks)?;

        let pool_set = per_pool(&ctx, &space, Arc::new(NoPins));
        for (i, &(addr, len, flags)) in dump.pools.iter().enumerate() {
            if len > 0 {
                let _ = pool_set.register(addr, len, flags);
                if (i + 1) % 64 == 0 {
                    pool_set.drain_graveyard();
                }
            }
        }
        pool_set.drain_graveyard();
        while pool_set.compact(0, 1024u64 << 20, 1024u64 << 20) > 0 {
            pool_set.drain_graveyard();
        }
        (space, pool_set)
    };
    let pools = pool_set.current();
    ctx.commit_residency();

    let runtime = cfg
        .runtime_cache
        .as_deref()
        .map(|root| crate::pipelines::runtime_lookup_archives(&ctx, root, cfg.build_id))
        .unwrap_or_default();
    let runtime_archives = runtime.len();

    let archive = ArchiveConfig {
        load: cfg.archive.clone(),
        shards: cfg.archive_shards.clone(),
        open_shards: cfg.open_shards,
        collect: false,
        compile_bases: cfg.compile_bases,
        exact_only: cfg.exact_only,
        runtime,
        max_entries: 0,
    };
    let guest = space.clone();
    let mut gpu = Gpu::with_config(
        &ctx,
        space,
        GpuConfig {
            shader_dir: cfg.shader_dir.clone(),
            threads: if cfg.threads > 0 {
                cfg.threads
            } else {
                GpuConfig::default().threads
            },
            archive,
            gob_order: cfg.gob_order,
            runtime_cache: None,
            shipped_list: None,
            temporal_upscale: cfg.temporal_upscale.clone(),
            sync_pipelines: true,
            gmem_flat: use_whole,
            ..Default::default()
        },
    )
    .map_err(|e| format!("Gpu::with_config: {e}"))?;
    gpu.set_depth_zero_to_one(dump.depth_zero_to_one);
    for &(addr, len, flags) in &dump.pools {
        let _ = gpu.register_memory_pool(addr, len, flags);
    }
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;

    let Some(pres_id) = presented_tex(&dump) else {
        return Err("dumped frame has no Present command".to_owned());
    };

    let mut upscaler_state = if let Some((ow, oh)) = cfg.present_upscale_to {
        let up = nxkit_metal::PresentUpscaler::new(&ctx, nxkit_metal::PresentUpscale::MetalFx);
        let ring = nxkit_metal::FrameRing::new(&ctx).map_err(|e| format!("upscaler ring: {e}"))?;
        Some((up, ring, (ow, oh)))
    } else {
        None
    };

    let upscale_enabled = upscaler_state.is_some();
    let mut run_upscale =
        |src: &nxkit_metal::Texture| -> Result<(Option<nxkit_metal::Texture>, f64), String> {
            let Some((up, ring, target_size)) = upscaler_state.as_mut() else {
                return Ok((None, 0.0));
            };
            let d = src.desc();
            let mut frame = ring.begin().map_err(|e| format!("upscale begin: {e}"))?;
            let scaled = up.encode(
                &ctx,
                frame.commands(),
                src,
                [0, 0, d.width, d.height],
                *target_size,
            );
            let Some(scaled_tex) = scaled else {
                return Ok((None, 0.0));
            };
            frame.commands().retain(scaled_tex.clone());
            let st = frame
                .submit()
                .and_then(|s| s.wait())
                .map_err(|e| format!("upscale wait: {e}"))?;
            Ok((Some(scaled_tex), st.gpu_ns as f64 / 1e6))
        };

    let scale = cfg.scale_override.unwrap_or(dump.scale);
    let iters = cfg.iters.max(1);

    // 1 un-timed warmup iteration primes Metal pipelines/caches cleanly.
    let t_warm = Instant::now();
    gpu.replay_reset(&pools, &dump, scale, None, None)?;
    let warm_report = gpu
        .encode_frame(
            &dump.frame,
            &dump.plan,
            &dump.snapshot,
            &pools,
            &dump.detail,
            scale,
        )
        .map_err(|e| format!("warmup encode: {e}"))?;
    let _ = gpu.wait().map_err(|e| format!("warmup wait: {e}"))?;
    if upscale_enabled && let Some(tex) = gpu.texture(pres_id) {
        let _ = run_upscale(&tex)?;
    }
    let dirty_chunks = diff_guest_chunks(&guest, &dump.chunks);
    if crate::diag("hitch") {
        let dirty_bytes: usize = dirty_chunks.iter().map(|&i| dump.chunks[i].1.len()).sum();
        eprintln!(
            "DIAG hitch replay dirty_chunks={}/{} ({:.2}MiB)",
            dirty_chunks.len(),
            dump.chunks.len(),
            dirty_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    let warmup_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    let mut pipeline_builds = warm_report.stats.pipeline_builds;
    let mut dirty = warm_report.gpu_wrote;
    let seed_cache = gpu.prepare_replay_seed_cache(&pools, &dump, scale, &dirty, &dirty_chunks)?;
    let mut reset_ms = Vec::with_capacity(iters);
    let mut encode_ms = Vec::with_capacity(iters);
    let mut gpu_ms = Vec::with_capacity(iters);
    let mut upscale_ms = Vec::with_capacity(iters);
    let mut last_upscaled: Option<nxkit_metal::Texture> = None;
    let mut last_draws = 0u32;
    let mut last_deswizzled = 0usize;
    let mut last_kinds = crate::stats::KindStats::default();

    for iter in 0..iters {
        if iter > 0 {
            let t_reset = Instant::now();
            gpu.replay_reset_fast(&pools, &dump, scale, &dirty, &dirty_chunks, &seed_cache)?;
            reset_ms.push(t_reset.elapsed().as_secs_f64() * 1000.0);
        }
        let t0 = Instant::now();
        let report = gpu
            .encode_frame(
                &dump.frame,
                &dump.plan,
                &dump.snapshot,
                &pools,
                &dump.detail,
                scale,
            )
            .map_err(|e| format!("encode_frame: {e}"))?;
        let enc_elapsed = t0.elapsed().as_secs_f64() * 1000.0;
        let waited = gpu.wait().map_err(|e| format!("gpu wait: {e}"))?;
        let g_ms = waited.map_or(0.0, |w| w.gpu_ns as f64 / 1e6);
        let (up_tex, up_ms) = if upscale_enabled && let Some(tex) = gpu.texture(pres_id) {
            run_upscale(&tex)?
        } else {
            (None, 0.0)
        };
        last_upscaled = up_tex;
        encode_ms.push(enc_elapsed);
        gpu_ms.push(g_ms);
        upscale_ms.push(up_ms);
        last_draws = report.stats.draws;
        last_deswizzled = report.deswizzled.len();
        last_kinds = report.stats.kinds;
        pipeline_builds += report.stats.pipeline_builds;
        dirty = report.gpu_wrote;
    }
    if crate::diag("hitch") {
        eprintln!("DIAG hitch replay reset_ms_median={:.2}", median(&reset_ms));
    }
    crate::passprof::flush();
    if crate::diag("mesh") && !last_kinds.is_empty() {
        eprintln!("DIAG mesh (replay): {}", last_kinds.describe());
        let ords = crate::ordinal::ordinals(&dump.frame);
        for (pi, p) in dump.plan.passes.iter().enumerate() {
            let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
            let end = ords
                .get(p.cmds.end as usize)
                .map_or(first, |o| o.draw as usize)
                .max(first);
            let draws = dump.detail.draws.get(first..end).unwrap_or(&[]);
            let (mut md, mut mi, mut mi_notask, mut idr) = (0u32, 0u32, 0u32, 0u32);
            for d in draws {
                match d.args {
                    crate::detail::DrawArgs::MeshTasks { .. } => md += 1,
                    crate::detail::DrawArgs::MeshTasksIndirect { .. } => {
                        mi += 1;
                        if d.program.task.is_none() {
                            mi_notask += 1;
                        }
                    }
                    crate::detail::DrawArgs::ArraysIndirect { .. }
                    | crate::detail::DrawArgs::IndexedIndirect { .. }
                    | crate::detail::DrawArgs::MultiIndirectCount { .. } => idr += 1,
                    _ => {}
                }
            }
            if md + mi + idr > 0 {
                eprintln!(
                    "  DIAG mesh P{pi:3}: draws={} mesh_dir={md} mesh_ind={mi} (taskless={mi_notask}) vtx_ind={idr}",
                    draws.len()
                );
            }
        }
    }

    let tex = match last_upscaled {
        Some(t) => t,
        None => gpu
            .texture(pres_id)
            .ok_or_else(|| format!("presented texture {pres_id:?} was not realized"))?,
    };
    let td = tex.desc();
    let raw_px = tex
        .debug_read_image(&ctx, 0, 0)
        .ok_or_else(|| "debug_read_image failed on presented texture".to_owned())?;
    let conv = convert_image(td.format, td.width, td.height, &raw_px)?;
    let crc = png::crc32(&[&conv.rgba]);
    if let Some(out) = &cfg.out_png {
        if let Some(parent) = out.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let encoded = png::encode_rgba(td.width, td.height, &conv.rgba)
            .ok_or_else(|| "png encode returned None".to_owned())?;
        std::fs::write(out, &encoded).map_err(|e| format!("write {}: {e}", out.display()))?;
    }

    Ok(ReplayResult {
        load_ms,
        setup_ms,
        warmup_ms,
        encode_ms_median: median(&encode_ms),
        gpu_ms_median: median(&gpu_ms),
        upscale_ms_median: median(&upscale_ms),
        encode_ms,
        gpu_ms,
        draws: last_draws,
        passes: dump.plan.passes.len() as u32,
        width: td.width,
        height: td.height,
        crc32: crc,
        chunks_bytes,
        gpu_tex_bytes,
        runtime_archives,
        pipeline_builds,
        deswizzled: last_deswizzled,
    })
}
