//! `nxkit-host nro-capture <run folder> <folder>`: the capture of an NRO that the game decodes at run time.
//!
//! Some games keep their code in no file. Mario Tennis Fever's `main` is a boot stub: its threads decode the game's
//! one NRO out of the data of `main`, and then the stub gives it to `nn::ro::LoadModule`. The build cannot rewrite
//! such an NRO, because no file of the game holds it. So `nxb build` starts the game once in this mode. The host runs
//! as for a launch. At the first `LoadModule` of an image that the build did not ship, the host writes the image to
//! `<folder>/<SHA-256>.nro` and ends the process with status 0. The build checks the hash against the NRR of the
//! RomFS, rewrites the image like an NRO of the RomFS and builds again.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Process-wide: the command line sets it once before the boot, and `nn::ro::LoadModule` reads it on a guest thread
/// through the `nro_load` seam, which has no context of the host (W26).
static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Sets the capture folder. Only the first call counts.
pub fn set_folder(folder: PathBuf) {
    let _ = FOLDER.set(folder);
}

/// The capture folder, when the host runs in the capture mode.
pub fn folder() -> Option<&'static Path> {
    FOLDER.get().map(PathBuf::as_path)
}

fn hex(hash: &[u8; 32]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

/// Writes `image` to `<folder>/<SHA-256>.nro`. The file appears complete or not at all: the bytes go to a
/// `.partial` file first, which then takes the final name. Gives the path.
pub fn write(folder: &Path, hash: &[u8; 32], image: &[u8]) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(folder)?;
    let path = folder.join(format!("{}.nro", hex(hash)));
    let tmp = folder.join(format!("{}.nro.partial", hex(hash)));
    std::fs::write(&tmp, image)?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_image_is_written_by_its_hash_and_no_partial_file_stays() {
        let dir = std::env::temp_dir().join(format!("nxkit-nro-capture-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut hash = [0u8; 32];
        hash[0] = 0xab;
        hash[31] = 0x01;
        let path = write(&dir, &hash, b"image bytes").unwrap();
        assert_eq!(
            path.file_name().unwrap().to_str().unwrap(),
            format!("ab{}01.nro", "00".repeat(30))
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"image bytes");
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
