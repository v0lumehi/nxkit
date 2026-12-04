//! Offline single-frame GPU replay CLI (`nxkit-host replay ...`).

use std::path::PathBuf;
use std::process::ExitCode;

use nxkit_abi::env::Env;
use nxkit_abi::shards::SHARD_DIR;
use nxkit_gpu::replay::{ReplayConfig, run as run_replay};
use nxkit_metal::GobOrder;

use crate::hostenv::RunSettings;
use crate::manifest::Game;

fn usage() -> &'static str {
    "usage: nxkit-host replay <dump_dir_or_file> --game <run_folder> [--iters N] [--out path.png] [--scale F] [--upscale WxH] [--gob tegra|switch2]"
}

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s
        .split_once(['x', 'X'])
        .ok_or_else(|| format!("bad --upscale {s}, expected WxH"))?;
    let w = w.parse::<u32>().map_err(|_| format!("bad --upscale {s}"))?;
    let h = h.parse::<u32>().map_err(|_| format!("bad --upscale {s}"))?;
    if w == 0 || h == 0 {
        return Err(format!("bad --upscale {s}: zero extent"));
    }
    Ok((w, h))
}

/// Runs `nxkit-host replay ...`.
pub fn run(args: &[String]) -> ExitCode {
    match run_inner(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nxkit-host replay: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let mut dump_path: Option<PathBuf> = None;
    let mut game_dir: Option<PathBuf> = None;
    let mut iters: usize = 5;
    let mut out_png: Option<PathBuf> = None;
    let mut scale_override: Option<f32> = None;
    let mut present_upscale_to: Option<(u32, u32)> = None;
    let mut gob_override: Option<GobOrder> = None;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--game" => {
                i += 1;
                let v = args.get(i).ok_or("--game requires a path")?;
                game_dir = Some(PathBuf::from(v));
            }
            "--iters" => {
                i += 1;
                let v = args.get(i).ok_or("--iters requires a count")?;
                iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("bad --iters {v}"))?
                    .max(1);
            }
            "--out" => {
                i += 1;
                let v = args.get(i).ok_or("--out requires a path")?;
                out_png = Some(PathBuf::from(v));
            }
            "--scale" => {
                i += 1;
                let v = args.get(i).ok_or("--scale requires a float")?;
                scale_override = Some(v.parse::<f32>().map_err(|_| format!("bad --scale {v}"))?);
            }
            "--upscale" => {
                i += 1;
                let v = args.get(i).ok_or("--upscale requires WxH")?;
                present_upscale_to = Some(parse_size(v)?);
            }
            "--gob" => {
                i += 1;
                let v = args.get(i).ok_or("--gob requires tegra|switch2")?;
                gob_override = Some(match v.as_str() {
                    "tegra" => GobOrder::Tegra,
                    "switch2" | "ounce" => GobOrder::Switch2,
                    _ => return Err(format!("unknown --gob {v}")),
                });
            }
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            other if !other.starts_with('-') && dump_path.is_none() => {
                dump_path = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument {other}\n{}", usage())),
        }
        i += 1;
    }

    let dump_path = dump_path.ok_or_else(|| usage().to_owned())?;
    let game_dir = game_dir.ok_or_else(|| format!("missing --game\n{}", usage()))?;

    let env = Env::capture();
    let run_settings = RunSettings::from_env(&env);
    let _ = run_settings.install();
    for s in crate::hostenv::live_sections() {
        (s.apply)(&env);
    }

    let game = Game::read(&game_dir, &run_settings.host).map_err(|e| format!("{e}"))?;
    let gob_order = gob_override.unwrap_or_else(|| {
        if game.title_id.starts_with("04") {
            GobOrder::Switch2
        } else {
            GobOrder::Tegra
        }
    });
    let archive_path = game.root.join("pipelines.mtl4archive");
    let archive = archive_path.is_file().then_some(archive_path);
    let shard_path = game.root.join(SHARD_DIR);
    let archive_shards = (!run_settings.host.archive_shards_off
        && shard_path.join(nxkit_abi::shards::INDEX_FILE).is_file())
    .then_some(shard_path);

    let temporal_upscale = game
        .settings
        .temporal_upscale
        .as_ref()
        .map(crate::frames::temporal_upscale);
    let t_wall = std::time::Instant::now();
    let res = run_replay(&ReplayConfig {
        dump_path,
        shader_dir: game.root.join("shaders"),
        archive,
        archive_shards,
        open_shards: run_settings.host.shard_lru,
        compile_bases: run_settings.gpu_bases,
        exact_only: !run_settings.gpu_specialize,
        runtime_cache: crate::pipecache::folder(&game.root, &run_settings.host),
        build_id: crate::pipecache::build_id(&game.root),
        threads: run_settings.host.encode_threads,
        temporal_upscale,
        gob_order,
        iters,
        scale_override,
        present_upscale_to,
        out_png,
    })?;
    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let chunks_mb = res.chunks_bytes as f64 / (1024.0 * 1024.0);
    let gpu_tex_mb = res.gpu_tex_bytes as f64 / (1024.0 * 1024.0);
    let upscale_str = if res.upscale_ms_median > 0.0 {
        format!(" upscale {:.2}ms", res.upscale_ms_median)
    } else {
        String::new()
    };
    println!(
        "replay {} ({}): passes {} draws {} {}x{} crc32 {:#010x} | load {:.1}ms setup {:.1}ms warmup {:.1}ms encode {:.2}ms gpu {:.2}ms{upscale_str} (wall {:.1}ms) | chunks {:.1}MiB gputex {:.1}MiB rt_archives {} pipe_builds {} deswizzled {}",
        game.name,
        game.title_id,
        res.passes,
        res.draws,
        res.width,
        res.height,
        res.crc32,
        res.load_ms,
        res.setup_ms,
        res.warmup_ms,
        res.encode_ms_median,
        res.gpu_ms_median,
        wall_ms,
        chunks_mb,
        gpu_tex_mb,
        res.runtime_archives,
        res.pipeline_builds,
        res.deswizzled
    );
    Ok(())
}
