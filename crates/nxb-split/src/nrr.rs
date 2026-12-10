//! NRR files (`.nrr/*.nrr` of the RomFS): the SHA-256 of every NRO that the game may load with `nn::ro::LoadModule`.
//!
//! The header has the magic `NRR0` at 0. Version 0 (Switch 1) has the offset of the hash table at 0x340 and the number
//! of hashes at 0x344. Version 1 (Switch 2, the byte at 5 is 1) has a header that is 0x180 bytes longer, so the same
//! two fields are at 0x4c0 and 0x4c4. Each hash is 32 bytes.

use crate::SplitError;

/// The magic at 0 of an NRR file.
pub const MAGIC: &[u8; 4] = b"NRR0";

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(o..o + 4)?.try_into().ok()?))
}

/// The hashes that the NRR `d` registers, in file order. `None` when `d` has no NRR magic.
pub fn hashes(d: &[u8]) -> Result<Option<Vec<[u8; 32]>>, SplitError> {
    if d.get(..4) != Some(MAGIC) {
        return Ok(None);
    }
    let at = if d.get(5) == Some(&1) { 0x4c0 } else { 0x340 };
    let (Some(off), Some(n)) = (u32_at(d, at), u32_at(d, at + 4)) else {
        return Err(SplitError::Format(format!(
            "an NRR of {:#x} bytes is shorter than its header",
            d.len()
        )));
    };
    let (off, n) = (off as usize, n as usize);
    let table = n
        .checked_mul(32)
        .and_then(|len| d.get(off..off.checked_add(len)?))
        .ok_or_else(|| {
            SplitError::Format(format!(
                "an NRR registers {n} hashes at {off:#x}, outside its {:#x} bytes",
                d.len()
            ))
        })?;
    Ok(Some(table.as_chunks::<32>().0.to_vec()))
}

/// Whether `rel`, a path in the RomFS, can be an NRR file: its name ends in `.nrr`. Horizon reads them from `.nrr/`,
/// but a game registers the NRR that it reads itself, so the folder is not checked. The magic decides ([`hashes`]).
pub fn is_nrr_path(rel: &str) -> bool {
    rel.to_ascii_lowercase().ends_with(".nrr")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An NRR of `version` with `hashes`, the table right after the header.
    pub(crate) fn nrr(version: u8, hashes: &[[u8; 32]]) -> Vec<u8> {
        let at = if version == 1 { 0x4c0 } else { 0x340 };
        let off = at + 0x10;
        let mut d = vec![0u8; off];
        d[..4].copy_from_slice(MAGIC);
        d[5] = version;
        d[at..at + 4].copy_from_slice(&(off as u32).to_le_bytes());
        d[at + 4..at + 8].copy_from_slice(&(hashes.len() as u32).to_le_bytes());
        for h in hashes {
            d.extend_from_slice(h);
        }
        d
    }

    #[test]
    fn both_header_versions_give_their_hashes() {
        let h = [[1u8; 32], [2u8; 32]];
        assert_eq!(hashes(&nrr(0, &h)).unwrap(), Some(h.to_vec()));
        assert_eq!(hashes(&nrr(1, &h)).unwrap(), Some(h.to_vec()));
    }

    #[test]
    fn a_file_without_the_magic_is_no_nrr_and_a_short_table_is_an_error() {
        assert_eq!(hashes(b"NRO0 and more").unwrap(), None);
        let mut d = nrr(0, &[[3u8; 32]]);
        d.truncate(d.len() - 1);
        assert!(hashes(&d).is_err());
        assert!(hashes(b"NRR0").is_err());
    }

    #[test]
    fn nrr_paths() {
        assert!(is_nrr_path("/.nrr/game.nrr"));
        assert!(is_nrr_path("v327680/.nrr/game.nrr"));
        assert!(is_nrr_path("/data/GAME.NRR"));
        assert!(!is_nrr_path("/.nrr/readme.txt"));
    }
}
