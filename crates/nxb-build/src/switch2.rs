//! `--platform switch2`: extracts Switch 1 Maxwell shaders, translates them to SPIR-V via
//! `nxb_xlate::spirv::translate`, and writes `shaders.spvpack` + `switch2_pack.json`.

use crate::Args;
use crate::events::{Count, Progress};
use crate::graph::Build;
use crate::inputs::Source;
use crate::spvpack;
use crate::standalone::{
    self, Say, analysis, auto_shaders, bundle, extract, files, io, shaders, stage, version,
};
pub use crate::switch2_skipped::{Refused, SKIPPED_FILE, format_skipped_json};
use nxb_pyjson::{Value, dumps, dumps_indent};
use nxb_shader::job::{JobOptions, job_for};
use nxb_stages::inputs::ShaderInputs;
use nxb_xlate::job::{Job, parse_jobs};
use nxb_xlate::spirv::{self, Options as SpirvOptions, Translated};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Output file name for the packed SPIR-V shader archive.
pub const PACK_FILE: &str = "shaders.spvpack";
/// Output file name for the Switch 2 pack metadata JSON.
pub const META_FILE: &str = "switch2_pack.json";
/// Current schema version of `switch2_pack.json`.
pub const SCHEMA_VERSION: u32 = 1;

/// Metadata written to `switch2_pack.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct PackMeta {
    /// Hex title ID (`0100...`).
    pub title_id: String,
    /// Number of unique SPIR-V entries in `shaders.spvpack`.
    pub shader_count: u32,
    /// Render resolution multiplier (`> 0.0`, default `1.0`).
    pub resolution_scale: f32,
    /// Present interval override (`None` = keep game's NVN interval, `1` = 60fps, `2` = 30fps).
    pub present_interval: Option<i32>,
    /// Target frame rate (`0` when uncapped / game-controlled).
    pub target_fps: u32,
    /// Whether `flip_y` was baked into SPIR-V shaders.
    pub flip_y: bool,
    /// Whether `remap_ndc_z` was baked into SPIR-V shaders.
    pub remap_ndc_z: bool,
    /// Whether the pack was built with `--partial`.
    pub partial: bool,
}

fn target_fps_for(present_interval: Option<i32>, title_fps_target: u32) -> u32 {
    match present_interval {
        Some(0) => 0,
        Some(n) if n > 0 => 60 / (n as u32),
        _ => title_fps_target,
    }
}

/// Formats `switch2_pack.json` according to the `kanso-loader` schema.
pub fn format_pack_json(meta: &PackMeta) -> String {
    let s = |v: &str| Value::Str(v.to_string());
    let mut fields = vec![
        (
            "schema_version".into(),
            Value::Int(i64::from(SCHEMA_VERSION)),
        ),
        ("title_id".into(), s(&meta.title_id)),
        ("shader_pack".into(), s(PACK_FILE)),
        (
            "shader_count".into(),
            Value::Int(i64::from(meta.shader_count)),
        ),
        ("translator_id".into(), s(spirv::TRANSLATOR_ID)),
        (
            "resolution_scale".into(),
            Value::Float(f64::from(meta.resolution_scale)),
        ),
        (
            "present_interval".into(),
            meta.present_interval
                .map_or(Value::Null, |v| Value::Int(i64::from(v))),
        ),
        ("target_fps".into(), Value::Int(i64::from(meta.target_fps))),
        ("docked_width".into(), Value::Int(1920)),
        ("docked_height".into(), Value::Int(1080)),
        ("handheld_width".into(), Value::Int(1280)),
        ("handheld_height".into(), Value::Int(720)),
        ("flip_y".into(), Value::Bool(meta.flip_y)),
        ("remap_ndc_z".into(), Value::Bool(meta.remap_ndc_z)),
    ];
    if meta.partial {
        fields.push(("partial".into(), Value::Bool(true)));
    }
    let mut text = dumps_indent(&Value::Object(fields), 1);
    text.push('\n');
    text
}

fn replaceable_pack_dir(out: &Path) -> Result<(), String> {
    if !out.exists() {
        return Ok(());
    }
    if out.is_dir() {
        let is_pack = out.join(META_FILE).is_file() || out.join(PACK_FILE).is_file();
        let is_empty = std::fs::read_dir(out)
            .map_err(|e| io(out, e))?
            .next()
            .is_none();
        if is_pack || is_empty {
            return Ok(());
        }
    }
    Err(crate::exit::fail(
        2,
        format!(
            "{}: exists and is not a Switch 2 pack folder. -o names the folder to write: remove it or choose another path",
            out.display()
        ),
    ))
}

fn publish_pack(partial: &Path, out: &Path) -> Result<(), String> {
    replaceable_pack_dir(out)?;
    if out.exists() {
        std::fs::remove_dir_all(out).map_err(|e| io(out, e))?;
    }
    std::fs::rename(partial, out).map_err(|e| io(out, e))
}

fn filter_manifest(
    mut jobs: Vec<(Job, Vec<u8>)>,
    manifest_path: Option<&Path>,
    partial: bool,
) -> Result<Vec<(Job, Vec<u8>)>, String> {
    let Some(path) = manifest_path else {
        return Ok(jobs);
    };
    let manifest = nxb_sched::UseManifest::read(path)?;
    let order: BTreeMap<&str, usize> = manifest
        .keys()
        .iter()
        .enumerate()
        .map(|(idx, k)| (k.as_str(), idx))
        .collect();
    if partial {
        jobs.retain(|(job, _)| order.contains_key(job.key.as_str()));
    }
    jobs.sort_by_key(|(job, _)| order.get(job.key.as_str()).copied().unwrap_or(usize::MAX));
    Ok(jobs)
}

fn load_split_jobs(
    pkg_dir: &Path,
    profile_dir: &Path,
    manifest_path: Option<&Path>,
    partial: bool,
) -> Result<Vec<(Job, Vec<u8>)>, String> {
    let inputs = ShaderInputs::load(pkg_dir, profile_dir)
        .map_err(|e| format!("shader inputs ({}): {e}", pkg_dir.display()))?;
    let mut keys: Vec<String> = if let Some(path) = manifest_path {
        let m = nxb_sched::UseManifest::read(path)?;
        let mut list: Vec<String> = m
            .keys()
            .iter()
            .filter(|k| inputs.loc.contains_key(*k))
            .cloned()
            .collect();
        if !partial {
            let set: BTreeSet<&str> = list.iter().map(String::as_str).collect();
            let rest: Vec<String> = inputs
                .loc
                .keys()
                .filter(|k| !set.contains(k.as_str()))
                .cloned()
                .collect();
            list.extend(rest);
        }
        list
    } else {
        inputs.loc.keys().cloned().collect()
    };
    keys.dedup();
    let opts = JobOptions::from_env();
    let mut jobs = Vec::with_capacity(keys.len());
    for key in keys {
        let (pk, rec) = inputs.record(&key).map_err(|e| e.to_string())?;
        let built = job_for(
            &key,
            &pk,
            &rec,
            inputs.facts.get(&key),
            &format!("{key}.bin"),
            opts,
        )
        .map_err(|e| e.0)?;
        let xjob = parse_jobs(&dumps(&Value::List(vec![built.json])))?
            .into_iter()
            .next()
            .ok_or_else(|| format!("{key}: missing parsed shader job"))?;
        jobs.push((xjob, built.code));
    }
    Ok(jobs)
}

struct TranslateStats {
    translated: Vec<Translated>,
    refused: Vec<Refused>,
    failed: usize,
    skipped: usize,
}

fn translate_jobs(
    jobs: &[(Job, Vec<u8>)],
    threads: usize,
    opts: &SpirvOptions,
    p: &Arc<Progress>,
) -> TranslateStats {
    if jobs.is_empty() {
        return TranslateStats {
            translated: Vec::new(),
            refused: Vec::new(),
            failed: 0,
            skipped: 0,
        };
    }
    let slots: Vec<Mutex<Option<Result<Translated, spirv::Failure>>>> =
        jobs.iter().map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let count = Count::default();
    count.set_total(jobs.len() as u64);
    let workers = threads.clamp(1, jobs.len());
    p.counted(
        Some("translating Maxwell shaders to SPIR-V"),
        "shaders",
        &count,
        || {
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    sc.spawn(|| {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let (Some((job, code)), Some(slot)) = (jobs.get(i), slots.get(i))
                            else {
                                break;
                            };
                            let res = spirv::translate(job, code, opts);
                            if let Ok(mut g) = slot.lock() {
                                *g = Some(res);
                            }
                            count.add(1);
                        }
                    });
                }
            });
        },
    );

    let mut translated = Vec::new();
    let mut refused = Vec::new();
    let mut failed = 0;
    let mut skipped = 0;
    for (slot, (job, _)) in slots.into_iter().zip(jobs) {
        let (kind, reason, detail) = match slot.into_inner().ok().flatten() {
            Some(Ok(t)) => {
                translated.push(t);
                continue;
            }
            Some(Err(e)) => {
                let kind = if e.reason == "not ported" || e.detail.starts_with("unported:") {
                    skipped += 1;
                    "skipped"
                } else {
                    failed += 1;
                    "failed"
                };
                (kind, e.reason, e.detail)
            }
            None => {
                failed += 1;
                (
                    "failed",
                    "no result".to_string(),
                    "worker produced no result".to_string(),
                )
            }
        };
        p.say(&format!(
            "nxb: warning: shader {} ({}): {kind}: {reason}: {detail}",
            job.key, job.stage
        ));
        refused.push(Refused {
            key: job.key.clone(),
            stage: job.stage.clone(),
            kind,
            reason,
            detail,
        });
    }
    TranslateStats {
        translated,
        refused,
        failed,
        skipped,
    }
}

fn write_pack_dir(
    out: &Path,
    translated: &[Translated],
    refused: &[Refused],
    opts: &SpirvOptions,
    meta: &mut PackMeta,
) -> Result<usize, String> {
    let encoded = spvpack::encode(translated, opts)?;
    meta.shader_count = encoded.entry_count;
    let json = format_pack_json(meta);

    let mut partial = out.as_os_str().to_os_string();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let _ = std::fs::remove_dir_all(&partial);
    std::fs::create_dir_all(&partial).map_err(|e| io(&partial, e))?;
    std::fs::write(partial.join(PACK_FILE), &encoded.bytes)
        .map_err(|e| io(&partial.join(PACK_FILE), e))?;
    std::fs::write(partial.join(META_FILE), json.as_bytes())
        .map_err(|e| io(&partial.join(META_FILE), e))?;
    std::fs::write(
        partial.join(SKIPPED_FILE),
        format_skipped_json(refused).as_bytes(),
    )
    .map_err(|e| io(&partial.join(SKIPPED_FILE), e))?;
    publish_pack(&partial, out)?;
    Ok(encoded.bytes.len())
}

struct PreparedPack {
    title_id: u64,
    out: PathBuf,
    title_fps_target: u32,
    jobs: Vec<(Job, Vec<u8>)>,
}

fn prepare_title_pack(
    a: &Args,
    p: &Say,
    t: &standalone::Game,
    src: crate::inputs::Inputs,
) -> Result<Option<PreparedPack>, String> {
    if t.graphics != nxtitle::GraphicsApi::Nvn {
        return Err(crate::exit::fail(
            4,
            format!(
                "unsupported: --platform switch2 requires an NVN title (found {})",
                t.graphics.id()
            ),
        ));
    }
    let version = t.st.version;
    let updates = version::updates_for(t.name, version, src.has_base, &src.updates)?;
    if src.updates.len() > updates.len() {
        p.say(&format!(
            "the title module is made for v{version}: the other updates in the input are not used"
        ));
    }
    let app_name = a.app_name.as_deref().unwrap_or(t.name);
    let out = a.out.clone().unwrap_or_else(|| {
        standalone::home(a).join(format!("{}_switch2", bundle::file_name(app_name)))
    });
    let work = a
        .work_dir
        .clone()
        .unwrap_or_else(|| standalone::home(a).join(format!("{:016X}_build", t.id)));
    let mut b = Build {
        title: format!("{:016X}", t.id),
        base: src.base.clone(),
        updates,
        package: format!("v{version}"),
        work: work.clone(),
        profile: (PathBuf::new(), Default::default()),
        shaders: PathBuf::new(),
        gpus: Vec::new(),
        split: true,
        pipeline_lists: Vec::new(),
        seeds: t.seeds.clone(),
        src,
    };
    if a.dry_run {
        p.say(&format!(
            "nxb build --platform switch2: {} [{:016X}] v{} -> {} (stages: extract, shaders, pack)",
            t.name,
            t.id,
            version,
            out.display()
        ));
        return Ok(None);
    }
    replaceable_pack_dir(&out)?;
    p.plan(3);
    b.profile = shaders::profile(&work, &t.st, t.id, t.name)?;
    let what = if b.src.source == Source::Nup {
        "NUP and shader split"
    } else {
        "packages and shader split"
    };
    let deferred = stage(p, "extract", what, || {
        let done = files::extract(a, &b, p, version, t.st.romfs_marker)?;
        Ok((done.deferred, done.summary))
    })?;
    // Oodle/LZ5 shader sources: the split runs again with the game's own decoder, which needs the recompiled game in
    // the Mac host. Only the Mac runs that host.
    if let Some(ds) = deferred {
        #[cfg(not(target_os = "macos"))]
        {
            return Err(crate::exit::fail(
                4,
                format!(
                    "unsupported: the shader split needs the game's own decoder: {}",
                    ds.reason
                ),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            // the decoder stage, then shaders and pack
            p.plan_more(3);
            stage(p, "decoder", "the game's own Oodle decoder", || {
                let note = standalone::split_with_game_decoder(a, &b, p, t, version, ds)?;
                Ok(((), note))
            })?;
        }
    }
    let jobs = load_split_jobs(
        &work.join("shader/pkg"),
        &b.profile.0,
        a.manifest.as_deref(),
        a.partial,
    )?;
    Ok(Some(PreparedPack {
        title_id: t.id,
        out,
        title_fps_target: t.st.settings.value.fps_target,
        jobs,
    }))
}

fn prepare_generic_pack(a: &Args, p: &Say) -> Result<Option<PreparedPack>, String> {
    if a.dry_run {
        p.say("nxb build --platform switch2 (auto-analyze): extract packages or NUP, discover Maxwell shaders, translate to SPIR-V, write shaders.spvpack + switch2_pack.json.");
        return Ok(None);
    }
    if let Some(out) = &a.out {
        replaceable_pack_dir(out)?;
    }
    p.plan(3);
    let game = stage(p, "extract", "validate application metadata", || {
        let game = extract::extract(a, p)?;
        let note = format!("{} [{:016X}] v{}", game.name, game.title_id, game.version);
        Ok((game, note))
    })?;
    let analyzed = analysis::analyze(&game)?;
    if analyzed.graphics != nxtitle::GraphicsApi::Nvn {
        return Err(crate::exit::fail(
            4,
            format!(
                "unsupported: --platform switch2 requires an NVN title (found {})",
                analyzed.graphics.id()
            ),
        ));
    }
    let name = a.app_name.as_deref().unwrap_or(&game.name);
    let out = a.out.clone().unwrap_or_else(|| {
        standalone::home(a).join(format!("{}_switch2", bundle::file_name(name)))
    });
    replaceable_pack_dir(&out)?;
    let empty_romfs =
        crate::host::TempDir::new_in(a.work_dir.as_deref().unwrap_or(&std::env::temp_dir()))?;
    let romfs_dir = game.romfs_dir.as_deref().unwrap_or(empty_romfs.path());
    let jobs = auto_shaders::discover_jobs(
        &game.modules,
        romfs_dir,
        game.romfs_overlay.as_deref(),
        a.threads,
    )?;
    let jobs = filter_manifest(jobs, a.manifest.as_deref(), a.partial)?;
    Ok(Some(PreparedPack {
        title_id: game.title_id,
        out,
        title_fps_target: 0,
        jobs,
    }))
}

/// Runs `nxb build --platform switch2`.
pub(crate) fn run(a: &Args, p: &Say) -> Result<(), String> {
    let resolution_scale = a
        .effective_resolution_scale()
        .map_err(|e| crate::exit::fail(2, e))?;
    let present_interval = a.effective_present_interval();

    let prepared = if a.auto_analyze {
        prepare_generic_pack(a, p)?
    } else {
        let src = crate::inputs::discover(a)?;
        match standalone::module(&src)? {
            Some(t) => prepare_title_pack(a, p, &t, src)?,
            None => {
                p.say(&format!(
                    "the game {:016X} has no title module: discovering Maxwell shaders without title patches",
                    src.app
                ));
                prepare_generic_pack(a, p)?
            }
        }
    };
    let Some(pack) = prepared else {
        return Ok(());
    };

    let spirv_opts = SpirvOptions::default();
    let stats = stage(p, "shaders", "translate Maxwell shaders to SPIR-V", || {
        let stats = translate_jobs(&pack.jobs, a.threads, &spirv_opts, p);
        if !pack.jobs.is_empty() && stats.translated.is_empty() {
            return Err(format!(
                "none of the {} Maxwell shaders translated to SPIR-V ({} failed, {} skipped)",
                pack.jobs.len(),
                stats.failed,
                stats.skipped
            ));
        }
        let note = format!(
            "{} of {} shaders translated ({} failed, {} skipped)",
            stats.translated.len(),
            pack.jobs.len(),
            stats.failed,
            stats.skipped
        );
        Ok((stats, note))
    })?;

    stage(
        p,
        "pack",
        "write shaders.spvpack and switch2_pack.json",
        || {
            let mut meta = PackMeta {
                title_id: format!("{:016X}", pack.title_id),
                shader_count: 0,
                resolution_scale,
                present_interval,
                target_fps: target_fps_for(present_interval, pack.title_fps_target),
                flip_y: spirv_opts.flip_y,
                remap_ndc_z: spirv_opts.remap_ndc_z,
                partial: a.partial,
            };
            let pack_bytes = write_pack_dir(
                &pack.out,
                &stats.translated,
                &stats.refused,
                &spirv_opts,
                &mut meta,
            )?;
            let summary = format!(
                "{} ({} shaders, {:.1} KB), {} (scale {}, present_interval {:?}, target_fps {}), {} ({} not in the pack)",
                PACK_FILE,
                meta.shader_count,
                pack_bytes as f64 / 1024.0,
                META_FILE,
                meta.resolution_scale,
                meta.present_interval,
                meta.target_fps,
                SKIPPED_FILE,
                stats.refused.len()
            );
            Ok(((), summary))
        },
    )?;
    p.say(&format!("switch2 pack: {}", pack.out.display()));
    Ok(())
}

#[cfg(test)]
#[path = "switch2_tests.rs"]
mod tests;
