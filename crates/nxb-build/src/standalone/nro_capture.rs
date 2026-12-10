//! The NROs that a game decodes at run time (#159).
//!
//! The NRR files of the RomFS register the SHA-256 of every NRO that the game may load. Mostly a file of the RomFS
//! holds each one, and the rewrite stage takes it (`nros`). Some games keep their code in no file: Mario Tennis Fever's
//! `main` is a boot stub whose threads decode the game's one NRO out of the data of `main` and give it to
//! `nn::ro::LoadModule`. For such a game the build boots the app it has made so far once in
//! `nxkit-host nro-capture`. At the first `LoadModule` of an image that the build did not ship, the host writes the
//! image to `nro_capture/<SHA-256>.nro` in the work folder and ends. The build checks that the bytes have that hash and
//! that an NRR registers it, rewrites the modules again with the NRO, and writes `game.json` and `nxgame.dylib` again.
//! It repeats this until every registered NRO is shipped, one boot for each NRO. A captured NRO stays in the work
//! folder, so the next build boots the game only for an NRO that is still missing. The shader split takes the captured
//! NROs too: Camelot's CRA archive has its file table in one.

use super::{Game, Say, io, link_dylib, manifest, modules, rewrite, run_files};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The folder of the captured NROs in the work folder.
const FOLDER: &str = "nro_capture";
/// How long one boot may take. Mario Tennis Fever decodes its 24.7 MB NRO in under a second after the boot.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const BOOT_SECS: u64 = 120;

fn hex(h: &[u8; 32]) -> String {
    nxb_model::to_hex(h)
}

/// The files under `dir` whose name ends in `.nrr`, sorted by path.
fn nrr_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).map_err(|e| io(&d, e))? {
            let path = e.map_err(|e| io(&d, e))?.path();
            // follows the links of a linked RomFS
            let meta = std::fs::metadata(&path).map_err(|e| io(&path, e))?;
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() && nxb_split::nrr::is_nrr_path(&path.to_string_lossy()) {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// The hashes that an NRR of the RomFS folder `romfs` registers and that neither an NRO file of the RomFS nor a file
/// of `captured` has, each with the NRR that registers it, in the order of the NRR files.
pub(super) fn unshipped(
    romfs: &Path,
    captured: &[PathBuf],
) -> Result<Vec<([u8; 32], PathBuf)>, String> {
    let mut have = Vec::new();
    for (_, path) in modules::nros::find(romfs)?
        .into_iter()
        .chain(captured.iter().map(|c| (String::new(), c.clone())))
    {
        let data = std::fs::read(&path).map_err(|e| io(&path, e))?;
        have.push(*nxb_model::sha256(&data).as_bytes());
    }
    let mut out: Vec<([u8; 32], PathBuf)> = Vec::new();
    for nrr in nrr_files(romfs)? {
        let data = std::fs::read(&nrr).map_err(|e| io(&nrr, e))?;
        let Some(hashes) =
            nxb_split::nrr::hashes(&data).map_err(|e| format!("{}: {e}", nrr.display()))?
        else {
            continue;
        };
        for h in hashes {
            if !have.contains(&h) && !out.iter().any(|(o, _)| *o == h) {
                out.push((h, nrr.clone()));
            }
        }
    }
    Ok(out)
}

/// The files of the capture folder `dir` whose bytes have the SHA-256 that their name gives and that `want` holds,
/// sorted by name. Other files are left alone.
pub(super) fn kept(dir: &Path, want: &[[u8; 32]]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Ok(out);
    };
    for e in rd {
        let path = e.map_err(|e| io(dir, e))?.path();
        let Some(stem) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".nro"))
        else {
            continue;
        };
        if !want.iter().any(|h| hex(h) == stem) {
            continue;
        }
        let data = std::fs::read(&path).map_err(|e| io(&path, e))?;
        if hex(nxb_model::sha256(&data).as_bytes()) == stem {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

/// What the capture gives to the rest of the build: the bytes of the captured NROs, for the split.
pub(super) struct Captured {
    pub(super) nros: Vec<Arc<Vec<u8>>>,
}

/// Ships every NRO that the NRRs of the app's RomFS register and that no file holds. `run_dir` holds the app as far as
/// the link stage made it, and its modules, `game.json` and `nxgame.dylib` are written again with the captured NROs.
/// `host` is the `nxkit-host` of the app. Gives no NROs when nothing is missing.
#[allow(clippy::too_many_arguments)]
pub(super) fn ship(
    p: &Say,
    t: &Game,
    host: &Path,
    work: &Path,
    ver_dir: &Path,
    run_dir: &Path,
    aoc: &[manifest::Aoc],
) -> Result<Captured, String> {
    let romfs = run_dir.join("romfs");
    let exefs = ver_dir.join("ExeFS");
    let dir = work.join(FOLDER);
    let missing = unshipped(&romfs, &[])?;
    if missing.is_empty() {
        return Ok(Captured { nros: Vec::new() });
    }
    let want: Vec<[u8; 32]> = missing.iter().map(|(h, _)| *h).collect();
    let mut captured = kept(&dir, &want)?;
    let mut built_with = 0;
    loop {
        if captured.len() > built_with {
            p.say(&format!(
                "NRO capture: rewriting the modules with {} NRO(s) that the game decodes at run time",
                captured.len()
            ));
            let mods = rewrite(p, t, &exefs, &romfs, &captured)?;
            run_files(p, t, ver_dir, run_dir, &mods, aoc)?;
            link_dylib(p, run_dir, &mods)?;
            built_with = captured.len();
        }
        let left = unshipped(&romfs, &captured)?;
        let Some((first, nrr)) = left.first() else {
            break;
        };
        p.say(&format!(
            "NRO capture: {} registers {} NRO(s) that no file holds, first {}: booting the game in nxkit-host to capture the code it decodes at run time",
            nrr.display(),
            left.len(),
            hex(first)
        ));
        let got = boot(host, run_dir, &dir, work)?;
        let data = std::fs::read(&got).map_err(|e| io(&got, e))?;
        let hash = *nxb_model::sha256(&data).as_bytes();
        let named = got
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == format!("{}.nro", hex(&hash)));
        if !named || !left.iter().any(|(h, _)| *h == hash) {
            let _ = std::fs::remove_file(&got);
            return Err(format!(
                "NRO capture: the game loaded an NRO with SHA-256 {} ({} bytes) that no NRR of the RomFS registers as missing, so it is not taken",
                hex(&hash),
                data.len()
            ));
        }
        p.say(&format!(
            "NRO capture: {} ({:.1} MB), registered by {}",
            got.display(),
            data.len() as f64 / f64::from(1 << 20),
            nrr.display()
        ));
        captured.push(got);
        captured.sort();
    }
    let mut nros = Vec::new();
    for c in &captured {
        nros.push(Arc::new(std::fs::read(c).map_err(|e| io(c, e))?));
    }
    Ok(Captured { nros })
}

/// One boot of the app in `nxkit-host nro-capture`. Gives the NRO file it wrote into `dir`. The boot gets its own save
/// folder, which goes after the boot, so it never changes the player's save.
#[cfg(target_os = "macos")]
fn boot(host: &Path, run_dir: &Path, dir: &Path, work: &Path) -> Result<PathBuf, String> {
    use nxb_tool::{EnvPolicy, Invocation, ProcessRegistry, run_process};
    std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    let before: Vec<PathBuf> = nro_files(dir)?;
    let save = work.join("nro_capture_save");
    let _ = std::fs::remove_dir_all(&save);
    std::fs::create_dir_all(&save).map_err(|e| io(&save, e))?;
    let mut env = EnvPolicy::empty();
    for k in ["PATH", "HOME", "TMPDIR"] {
        if let Some(v) = std::env::var_os(k) {
            env = env.set(k, v).map_err(|e| format!("{e:?}"))?;
        }
    }
    env = env
        .set("NXKIT_SAVE", save.as_os_str())
        .map_err(|e| format!("{e:?}"))?;
    let inv = Invocation::new(host)
        .args([
            std::ffi::OsString::from("nro-capture"),
            run_dir.as_os_str().to_owned(),
            dir.as_os_str().to_owned(),
        ])
        .env(env)
        .cwd(work)
        .timeout(std::time::Duration::from_secs(BOOT_SECS));
    let res = run_process("nxkit-host nro-capture", &inv, &ProcessRegistry::new());
    let _ = std::fs::remove_dir_all(&save);
    if let Err(e) = res {
        return Err(format!(
            "NRO capture: the boot of the game in nxkit-host ended without an NRO: {e}"
        ));
    }
    nro_files(dir)?
        .into_iter()
        .find(|f| !before.contains(f))
        .ok_or_else(|| "NRO capture: nxkit-host ended with status 0 but wrote no NRO".to_string())
}

#[cfg(not(target_os = "macos"))]
fn boot(_host: &Path, _run_dir: &Path, _dir: &Path, _work: &Path) -> Result<PathBuf, String> {
    Err(crate::exit::fail(
        4,
        "unsupported: the game decodes its code at run time, and only nxb on a Mac can boot it to capture that code",
    ))
}

/// The `*.nro` files of `dir`, sorted.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn nro_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| io(dir, e))? {
        let path = e.map_err(|e| io(dir, e))?.path();
        if path.extension().is_some_and(|x| x == "nro") {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nrr(hashes: &[[u8; 32]]) -> Vec<u8> {
        let mut d = vec![0u8; 0x4d0];
        d[..4].copy_from_slice(b"NRR0");
        d[5] = 1;
        d[0x4c0..0x4c4].copy_from_slice(&0x4d0u32.to_le_bytes());
        d[0x4c4..0x4c8].copy_from_slice(&(hashes.len() as u32).to_le_bytes());
        for h in hashes {
            d.extend_from_slice(h);
        }
        d
    }

    fn nro(tag: &[u8]) -> Vec<u8> {
        let mut d = vec![0u8; 0x10];
        d.extend_from_slice(b"NRO0");
        d.extend_from_slice(tag);
        d
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nxb-nro-capture-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_registered_nro_that_no_file_holds_is_unshipped_until_it_is_captured() {
        let romfs = tmp("romfs");
        let shipped = nro(b"in the romfs");
        let decoded = nro(b"decoded at run time");
        let (hs, hd) = (
            *nxb_model::sha256(&shipped).as_bytes(),
            *nxb_model::sha256(&decoded).as_bytes(),
        );
        std::fs::create_dir_all(romfs.join(".nrr")).unwrap();
        std::fs::write(romfs.join(".nrr/game.nrr"), nrr(&[hs, hd])).unwrap();
        std::fs::write(romfs.join("module.nro"), &shipped).unwrap();
        let left = unshipped(&romfs, &[]).unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].0, hd);
        assert_eq!(left[0].1, romfs.join(".nrr/game.nrr"));
        let cap = tmp("cap");
        let file = cap.join(format!("{}.nro", hex(&hd)));
        std::fs::write(&file, &decoded).unwrap();
        assert!(unshipped(&romfs, &[file]).unwrap().is_empty());
        std::fs::remove_dir_all(&romfs).unwrap();
        std::fs::remove_dir_all(&cap).unwrap();
    }

    #[test]
    fn a_kept_capture_counts_only_with_its_own_hash_and_when_it_is_wanted() {
        let cap = tmp("kept");
        let good = nro(b"good");
        let hg = *nxb_model::sha256(&good).as_bytes();
        std::fs::write(cap.join(format!("{}.nro", hex(&hg))), &good).unwrap();
        // the bytes do not have the hash of the name
        let hb = [9u8; 32];
        std::fs::write(cap.join(format!("{}.nro", hex(&hb))), b"other").unwrap();
        std::fs::write(cap.join("notes.txt"), b"x").unwrap();
        assert_eq!(
            kept(&cap, &[hg, hb]).unwrap(),
            vec![cap.join(format!("{}.nro", hex(&hg)))]
        );
        assert!(kept(&cap, &[hb]).unwrap().is_empty());
        assert!(kept(&cap.join("none"), &[hg]).unwrap().is_empty());
        std::fs::remove_dir_all(&cap).unwrap();
    }
}
