//! The NRO modules of the RomFS (R76): the code that the game loads at run time with `nn::ro::LoadModule`.
//!
//! Every file of the RomFS with the `NRO0` magic at 0x10 is an NRO, whatever its name. The files are taken in the
//! order of their paths, and two files with the same bytes are one module. Each NRO is rewritten as the ExeFS modules
//! are, as module `nro<n>`, and placed after them. `game.json` gives the hash of the file, by which the host finds the
//! module when the game loads the image. A compressed NRO, or one that the loader or the rewriter refuses, is left out
//! with a warning line: its load then fails in the game with the hash in the log.

use super::{Built, Nro, Rules, rewrite_one};
use nxb_rewrite::nso;
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The magic of an NRO header, at 0x10 of the file.
const MAGIC: &[u8; 4] = b"NRO0";

fn io(p: &Path, e: std::io::Error) -> String {
    format!("{}: {e}", p.display())
}

/// Whether the file at `path` starts as an NRO. Reads at most 0x14 bytes.
fn is_nro(path: &Path) -> Result<bool, String> {
    let mut head = [0u8; 0x14];
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut got = 0;
    while got < head.len() {
        match f.read(&mut head[got..]) {
            Ok(0) => return Ok(false),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(io(path, e)),
        }
    }
    Ok(&head[0x10..0x14] == MAGIC)
}

/// The NRO files under `romfs`, as (`/`-path in the RomFS, file), sorted by path.
pub(crate) fn find(romfs: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let mut out = Vec::new();
    if !romfs.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![(String::new(), romfs.to_path_buf())];
    while let Some((rel, dir)) = stack.pop() {
        for e in std::fs::read_dir(&dir).map_err(|e| io(&dir, e))? {
            let e = e.map_err(|e| io(&dir, e))?;
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            let here = format!("{rel}/{name}");
            // follows the links of a linked RomFS
            let meta = std::fs::metadata(&path).map_err(|e| io(&path, e))?;
            if meta.is_dir() {
                stack.push((here, path));
            } else if meta.is_file() && is_nro(&path)? {
                out.push((here, path));
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Rewrites the NROs of `romfs` as the modules `nro0`, `nro1`, ... `first` is the place of the first one in the load
/// order, after the ExeFS modules. The `captured` NRO files (decoded by the game at run time, see `nro_capture`) come
/// after the NROs of the RomFS, as `nro-capture/<file name>`.
pub(crate) fn rewrite(
    romfs: &Path,
    captured: &[PathBuf],
    first: usize,
    rules: &Rules,
    say: &mut impl FnMut(&str),
) -> Result<Vec<Built>, String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut files = find(romfs)?;
    for c in captured {
        let name = c
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        files.push((format!("nro-capture/{name}"), c.clone()));
    }
    for (rel, path) in files {
        let data = std::fs::read(&path).map_err(|e| io(&path, e))?;
        let sha256 = nxb_model::sha256(&data).to_hex();
        if !seen.insert(sha256.clone()) {
            say(&format!(
                "NRO {rel}: the same bytes as an NRO before it, one module"
            ));
            continue;
        }
        let name = format!("nro{}", out.len());
        let built = nso::load(&data, &name)
            .map_err(|e| e.to_string())
            .and_then(|m| rewrite_one(&name, first + out.len(), &data, &m, rules, say));
        match built {
            Ok(mut b) => {
                say(&format!("NRO {rel}: module {name}, SHA-256 {sha256}"));
                b.nro = Some(Nro { sha256, path: rel });
                out.push(b);
            }
            Err(e) => say(&format!(
                "warning: NRO {rel} is left out, so the game cannot load it: {e}"
            )),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_nro_is_found_by_its_magic_and_not_by_its_name() {
        let dir = std::env::temp_dir().join(format!("nxb-nros-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        let mut nro = vec![0u8; 0x80];
        nro[0x10..0x14].copy_from_slice(MAGIC);
        std::fs::write(dir.join("a/b/plugin.bin"), &nro).unwrap();
        std::fs::write(dir.join("a/fake.nro"), b"not an nro at all, long enough").unwrap();
        std::fs::write(dir.join("short"), b"NRO0").unwrap();
        let found: Vec<String> = find(&dir).unwrap().into_iter().map(|(r, _)| r).collect();
        assert_eq!(found, vec!["/a/b/plugin.bin".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
