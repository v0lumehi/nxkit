//! The extract stage's reuse check and the RomFS folders: unpack an image once, link a tree into the app.

use super::{Say, io, nxnative, romfs, shaders};
use crate::Args;
use crate::events::Update;
use crate::graph::Build;
use crate::inputs::Source;
use std::path::{Path, PathBuf};

fn identity(p: &Path) -> String {
    std::fs::metadata(p)
        .map(|m| {
            let t = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
            format!(
                "{}:{}:{}",
                p.display(),
                m.len(),
                t.map_or(0, |d| d.as_secs())
            )
        })
        .unwrap_or_default()
}

/// The folder the work folder and the output default into: the input folder, or the one holding the input file.
pub(crate) fn home(a: &Args) -> PathBuf {
    if a.nsp_dir.is_file() {
        a.nsp_dir
            .parent()
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    } else {
        a.nsp_dir.clone()
    }
}

/// Refuses to replace something that is not an app a build made: an app of nxkit, or one of the old engine
/// (nxnative), which a launcher such as NX2Apple built at the same place before the game moved to nxkit. The old
/// engine keeps the save outside the app (`~/Library/Application Support/nxnative/<title id>/save` or the
/// library folder's `save/<title id>`), so replacing its app loses no save: the stage `bundle` copies it into the new
/// app (`nxnative.rs`).
pub(crate) fn replaceable(out: &Path) -> Result<(), String> {
    let nxkit = out.join("Contents/MacOS/nxkit-host").is_file();
    if !out.exists() || nxkit || nxnative::is_app(out) {
        return Ok(());
    }
    Err(crate::exit::fail(
        2,
        format!(
            "{}: exists and is not an app this build made. -o names the app to write: remove the folder or choose another name",
            out.display()
        ),
    ))
}

/// Deferred shader split state when the fused extract split hit Oodle/LZ5 and must re-run with `nxkit-host`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct DeferredSplit {
    pub(crate) reason: String,
    pub(super) key: String,
    pub(super) key_file: PathBuf,
}

/// Output of the extract stage: summary text and an optional deferred split.
pub(crate) struct ExtractDone {
    pub(crate) summary: String,
    pub(crate) deferred: Option<DeferredSplit>,
}

/// The extract and the split, reused while the packages are as they were. Packages give `RomFS.img`, a NUP gives the
/// RomFS as a folder (`romfs/`) and no image.
pub(crate) fn extract(
    a: &Args,
    b: &Build,
    p: &Say,
    version: u32,
    marker: &str,
) -> Result<ExtractDone, String> {
    let dir = b.work.join("extract").join(format!("v{version}"));
    let nup = b.src.source == Source::Nup;
    let key_file = b.work.join("extract.key");
    let key = std::iter::once(identity(&b.base))
        .chain(b.updates.iter().map(|u| identity(&u.1)))
        .collect::<Vec<_>>()
        .join(";");
    let romfs = if nup {
        dir.join("romfs")
            .join(marker.trim_start_matches('/'))
            .is_file()
    } else {
        dir.join("RomFS.img").is_file()
    };
    let have = romfs
        && dir.join("ExeFS/main.npdm").is_file()
        && (!b.split
            || std::fs::read_dir(b.work.join("shader/pkg")).is_ok_and(|mut d| d.next().is_some()));
    let reused = have && std::fs::read_to_string(&key_file).is_ok_and(|k| k == key);
    let (mut text, deferred) = if reused {
        ("reused".to_string(), None)
    } else {
        let _ = std::fs::remove_file(&key_file);
        let (text, unsupported) = if nup {
            crate::extract_stage::nup_loose(a, b, p, version)?
        } else {
            let (images, why) = crate::extract_stage::packages(a, b, p)?;
            (format!("{images} images"), why)
        };
        if let Some(why) = unsupported {
            (
                format!("{text}, shader split deferred for Mac host decoder"),
                Some(DeferredSplit {
                    reason: why,
                    key,
                    key_file,
                }),
            )
        } else {
            std::fs::write(&key_file, &key).map_err(|e| io(&key_file, e))?;
            (text, None)
        }
    };
    if let Some(d) = crate::extract_stage::dlc(a, b, p)? {
        text.push_str(&format!(", {d}"));
    }
    if deferred.is_none() {
        shaders::take_tables(&b.work, &b.profile.0)?;
    }
    Ok(ExtractDone {
        summary: text,
        deferred,
    })
}

/// Runs the deferred shader split after `nxgame.dylib` and `nxkit-host` are linked, installing `nxkit-host oodle-serve`
/// as the Oodle/LZ5 decoder. `captured_nros` are the NROs that the game decodes at run time (`nro_capture`): a CRA
/// archive can take its file table from one. Gives the number of files the decoder could not read.
///
/// A split with unread files is not stored as done: the next run tries the decoder again instead of building from an
/// incomplete split (Pokemon Scarlet: the decoder aborted in every worker and the pack had 40 shaders).
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_deferred_split(
    a: &Args,
    b: &Build,
    p: &Say,
    host_bin: &Path,
    run_dir: &Path,
    version: u32,
    deferred: Option<DeferredSplit>,
    captured_nros: Vec<std::sync::Arc<Vec<u8>>>,
) -> Result<usize, String> {
    let Some(ds) = deferred else {
        return Ok(0);
    };
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (a, b, p, host_bin, run_dir, version, captured_nros);
        Err(crate::exit::fail(
            4,
            format!(
                "unsupported: the shader split needs the game's own decoder: {}",
                ds.reason
            ),
        ))
    }
    #[cfg(target_os = "macos")]
    {
        p.say(&format!(
            "shader split: again after the link, with the game's own decoder in nxkit-host and {} captured NRO(s) ({})",
            captured_nros.len(),
            ds.reason
        ));
        let versions = if b.src.source == Source::Nup || b.updates.is_empty() {
            vec![b.work.join("extract").join(format!("v{version}"))]
        } else {
            std::iter::once(b.work.join("extract/v0"))
                .chain(
                    b.updates
                        .iter()
                        .map(|(v, _)| b.work.join("extract").join(format!("v{v}"))),
                )
                .collect()
        };
        let spec = nxb_extract::oodle_host::HostSpec::for_run(
            host_bin.to_path_buf(),
            run_dir.to_path_buf(),
            b.work.join("logs/oodle"),
        );
        let guard = nxb_extract::oodle_host::Installed::new(spec);
        let req = nxb_extract::split::SplitRequest {
            versions,
            game_tsv: b.profile.0.join("game.tsv"),
            outputs: crate::extract_stage::split_outputs(b),
            threads: a.threads,
            progress: None,
            captured_nros,
        };
        let res = nxb_extract::split::split(&req);
        drop(guard);
        let unread = match res {
            Ok((_, bad)) => {
                for line in &bad {
                    p.say(line);
                }
                bad.len()
            }
            Err(nxb_extract::ExtractError::Unsupported(why)) => {
                return Err(crate::exit::fail(
                    4,
                    format!("unsupported: the shader split needs the game's own decoder: {why}"),
                ));
            }
            Err(e) => return Err(e.to_string()),
        };
        if unread == 0 {
            std::fs::write(&ds.key_file, &ds.key).map_err(|e| io(&ds.key_file, e))?;
        } else {
            p.say(&format!(
                "the decoder could not read {unread} file(s): the split is not stored, the next run tries it again (decoder logs in {})",
                b.work.join("logs/oodle").display()
            ));
        }
        shaders::take_tables(&b.work, &b.profile.0)?;
        Ok(unread)
    }
}

/// Runs the shader split that the extract stage deferred, for a build that makes no app (`--platform switch2`).
/// The game's own decoder runs in `nxkit-host oodle-serve`, which loads the recompiled game from a run folder: the
/// rewritten modules, `game.json` and `nxgame.dylib`. That is all the decoder needs, so the folder (`oodle_host` in
/// the work folder) gets an empty RomFS and no DLC, shaders or bundle, and the program is the `nxkit-host` the app
/// build copies. An empty RomFS also leaves out the RomFS's NROs: the decoder is in the ExeFS modules. The folder goes
/// when the split is done; after a failure it stays with the logs in `logs/oodle`.
#[cfg(target_os = "macos")]
pub(crate) fn split_with_game_decoder(
    a: &Args,
    b: &Build,
    p: &Say,
    t: &super::Game,
    version: u32,
    deferred: DeferredSplit,
) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| format!("the path of nxb: {e}"))?;
    let host = super::bundle::host(std::env::var("NXB_NXKIT_HOST").ok().as_deref(), &exe)?;
    let ver_dir = b.work.join("extract").join(format!("v{version}"));
    let run_dir = b.work.join("oodle_host");
    let _ = std::fs::remove_dir_all(&run_dir);
    let romfs = run_dir.join("romfs");
    std::fs::create_dir_all(&romfs).map_err(|e| io(&romfs, e))?;
    let step = |s| {
        p.set(Update {
            step: Some(s),
            ..Default::default()
        })
    };
    step("rewriting modules");
    let mods = super::rewrite(p, t, &ver_dir.join("ExeFS"), &romfs, &[])?;
    step("writing game.json");
    super::run_files(p, t, &ver_dir, &run_dir, &mods, &[])?;
    step("linking nxgame.dylib");
    let linked = super::link_dylib(p, &run_dir, &mods)?;
    step("shader split");
    let unread = finish_deferred_split(
        a,
        b,
        p,
        &host,
        &run_dir,
        version,
        Some(deferred),
        Vec::new(),
    )?;
    // Kept when the decoder failed, so that `nxkit-host oodle-serve <run folder>` can be run again by hand.
    if unread == 0 {
        let _ = std::fs::remove_dir_all(&run_dir);
    }
    Ok(format!(
        "{} modules, nxgame.dylib {linked}, split with the game's decoder",
        mods.len()
    ))
}

/// Unpacks a RomFS image into `dest`, reporting the bytes.
fn unpack(p: &Say, img: &Path, dest: &Path, what: &str) -> Result<(usize, u64), String> {
    let _ = std::fs::remove_dir_all(dest);
    p.set(Update {
        step: Some(what),
        ..Default::default()
    });
    let count = crate::events::Count::default();
    p.counted(None, "B", &count, || {
        romfs::unpack(img, dest, |done, total| {
            count.done.store(done, std::sync::atomic::Ordering::Relaxed);
            count.set_total(total);
        })
    })
}

/// Unpacks the image `img` into the folder `dest` unless `dest` already holds this image: a key file beside the
/// folder records the image's size and change time. A new image is unpacked into a temporary folder that then takes
/// the place of the old one, so an interrupted unpack is never reused. The folder's files are linked into apps and
/// never written in place.
pub(super) fn unpack_once(p: &Say, img: &Path, dest: &Path, what: &str) -> Result<(), String> {
    let meta = std::fs::metadata(img).map_err(|e| format!("{}: {e}", img.display()))?;
    let changed = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    let key = format!("{} {changed}\n", meta.len());
    let key_file = {
        let mut n = dest.as_os_str().to_owned();
        n.push(".key");
        PathBuf::from(n)
    };
    if dest.is_dir() && std::fs::read_to_string(&key_file).is_ok_and(|k| k == key) {
        p.say(&format!("{what}: reused"));
        return Ok(());
    }
    let tmp = {
        let mut n = dest.as_os_str().to_owned();
        n.push(".tmp");
        PathBuf::from(n)
    };
    let _ = std::fs::remove_file(&key_file);
    unpack(p, img, &tmp, what)?;
    let _ = std::fs::remove_dir_all(dest);
    std::fs::rename(&tmp, dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    std::fs::write(&key_file, key).map_err(|e| format!("{}: {e}", key_file.display()))?;
    Ok(())
}

/// Links the files of the folder `from` into `dest`, reporting the bytes.
/// Files of `overlay` (patched ones) are taken from there.
pub(super) fn link(
    p: &Say,
    threads: usize,
    from: &Path,
    overlay: Option<&Path>,
    dest: &Path,
    what: &str,
) -> Result<(usize, u64), String> {
    p.set(Update {
        step: Some(what),
        ..Default::default()
    });
    let count = crate::events::Count::default();
    p.counted(None, "B", &count, || {
        romfs::link_tree(from, overlay, dest, threads, |done, total| {
            // the workers report out of order
            count
                .done
                .fetch_max(done, std::sync::atomic::Ordering::Relaxed);
            count.set_total(total);
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::{Mode, Progress};
    use crate::inputs::Inputs;
    use std::sync::Arc;

    #[test]
    fn finish_deferred_split_is_noop_when_none() {
        let a = Args::default();
        let b = Build {
            title: "0400245021D2C000".into(),
            base: PathBuf::new(),
            updates: vec![],
            package: "v131072".into(),
            work: PathBuf::new(),
            profile: (PathBuf::new(), Default::default()),
            shaders: PathBuf::new(),
            gpus: vec![],
            split: true,
            pipeline_lists: vec![],
            seeds: Default::default(),
            src: Inputs {
                source: Source::Packages,
                app: 0x0400_2450_21D2_C000,
                app_flag: None,
                base: PathBuf::new(),
                base_version: 0,
                has_base: true,
                updates: vec![],
                dlc: vec![],
                notes: vec![],
            },
        };
        let p: Say = Arc::new(Progress::new(Mode::Off, Box::new(std::io::sink())));
        assert!(
            finish_deferred_split(
                &a,
                &b,
                &p,
                Path::new("nxkit-host"),
                Path::new("run"),
                0,
                None,
                Vec::new()
            )
            .is_ok()
        );
    }
}
