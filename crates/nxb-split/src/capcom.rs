//! Capcom's formats: MT Framework archives and shader packages (`mtarc_members`, `mtspk_shaders`, `mtarc_shaders`) and
//! RE Engine SDF shader definitions (`sdf_shaders`).

use crate::SplitError;
use crate::glslc::nvn2_stage;
use crate::rd::{red, sl, u16le, u32le, u64le, zlib_all};
use crate::shaders::{CTL_MAGIC, Found, GFX_MAGIC, check, memfind, nvn2_ctl, sph_stage};

type R<T> = Result<T, SplitError>;

/// `mtarc_members`: (path, data) of each entry of an MT Framework archive.
pub fn mtarc_members(d: &[u8], label: &str) -> R<Vec<(String, Vec<u8>)>> {
    let (ver, n) = (u16le(d, 4)?, u16le(d, 6)?);
    if ver != 7 {
        return red(format!(
            "{label}: ARC version {ver}: only version 7 is known"
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    // the version does not name the width: every member must fit its candidate directory and the archive
    let rank = |width: usize| -> R<i32> {
        let step = width + 16;
        let table_end = 8 + n * step;
        if table_end > d.len() {
            return Ok(-1);
        }
        let mut has_data = false;
        for o in (8..table_end).step_by(step) {
            let (stored, size, offset) = (
                u32le(d, o + width + 4)?,
                u32le(d, o + width + 8)?,
                u32le(d, o + width + 12)?,
            );
            if stored == 0 && size & 0x1fff_ffff == 0 && offset == 0 {
                continue;
            }
            if offset < table_end || offset + stored > d.len() {
                return Ok(-1);
            }
            has_data |= stored != 0;
        }
        Ok(i32::from(has_data))
    };
    let wide = rank(128)?;
    let width = if wide == 1 {
        128
    } else {
        let short = rank(64)?;
        if wide < 0 && short < 0 {
            return red(format!(
                "{label}: ARC v7 has no complete directory with in-bounds members"
            ));
        }
        if wide >= short { 128 } else { 64 }
    };
    let mut out = Vec::new();
    for i in 0..n {
        let o = 8 + i * (width + 16);
        let name = sl(d, o, o + width);
        let name = name.split(|&b| b == 0).next().unwrap_or(&[]);
        let path: String = name.iter().map(|&b| b as char).collect();
        let (csz, usz, off) = (
            u32le(d, o + width + 4)?,
            u32le(d, o + width + 8)? & 0x1fff_ffff,
            u32le(d, o + width + 12)?,
        );
        let mut data = sl(d, off, off + csz).to_vec();
        if csz != usz {
            data = zlib_all(&data, &format!("{label}#{path}: invalid ARC zlib stream"))?;
        }
        if data.len() != usz {
            return red(format!(
                "{label}#{path}: {:#x} bytes, the entry says {usz:#x}",
                data.len()
            ));
        }
        out.push((path.replace('\\', "/"), data));
    }
    Ok(out)
}

/// `mtspk_shaders`: the shaders of MT Framework's package, back to back, code first or control first.
pub fn mtspk_shaders(d: &[u8], label: &str) -> R<Vec<Found>> {
    let mut out = Vec::new();
    let mut end: Option<usize> = None;
    let Some(mut c) = memfind(d, &CTL_MAGIC) else {
        return red(format!("{label} SPK: no shader control section"));
    };
    let ncode = u32le(d, c + 0x704)?;
    let control_first = c < ncode || sl(d, c - ncode, c - ncode + 4) != GFX_MAGIC;
    loop {
        if c + 0x708 > d.len() || sl(d, c, c + 4) != CTL_MAGIC {
            return red(format!("{label} SPK: no complete control header at {c:#x}"));
        }
        let (nctl, ncode) = (u32le(d, c + 0x20)?, u32le(d, c + 0x704)?);
        let g = if control_first {
            Some(c + nctl)
        } else {
            c.checked_sub(ncode)
        };
        let bad = nctl < 0x708
            || g.is_none_or(|g| {
                c + nctl > d.len() || g + ncode > d.len() || sl(d, g, g + 4) != GFX_MAGIC
            });
        if bad {
            return red(format!(
                "{label} SPK: no matching graphics code area for control at {c:#x}"
            ));
        }
        let g = g.unwrap_or(0);
        let start = if control_first { c } else { g };
        if let Some(e) = end
            && start != e
        {
            return red(format!(
                "{label} SPK: noncontiguous shader at {start:#x} after {e:#x}"
            ));
        }
        let (ctl, code) = (d[c..c + nctl].to_vec(), d[g..g + ncode].to_vec());
        let st = sph_stage(&code);
        let why = match st {
            Some(s) => check(s, &ctl, &code).map(str::to_string),
            None => Some("no stage in the SPH".into()),
        };
        if let Some(w) = why {
            return red(format!("{label} SPK @{start:#x}: {w}"));
        }
        out.push(Found {
            place: format!("{label}#MTSPK@{start:#x}"),
            stage: st.unwrap_or("vs"),
            ctl,
            code,
        });
        let e = if control_first { g + ncode } else { c + nctl };
        end = Some(e);
        if e == d.len() {
            return Ok(out);
        }
        match if control_first {
            Some(e)
        } else {
            memfind(&d[e.min(d.len())..], &CTL_MAGIC).map(|p| p + e)
        } {
            Some(n) => c = n,
            None => break,
        }
    }
    red(format!(
        "{label} SPK: last shader ends at {}, before the end of the package",
        end.unwrap_or(0)
    ))
}

/// `mtarc_shaders`: the SPK members of an MT Framework archive.
pub fn mtarc_shaders(d: &[u8], label: &str) -> R<Vec<Found>> {
    let mut out = Vec::new();
    for (path, m) in mtarc_members(d, label)? {
        if sl(&m, 0, 4) == b"SPK\0" {
            out.extend(mtspk_shaders(&m, &format!("{label}#{path}"))?);
        }
    }
    Ok(out)
}

/// `sdf_stage_payload`: the start of the control section in an SDF stage payload at `o`. Two payloads are known,
/// and both carry SDF version 1, so the version field does not tell them apart; the control section's magic does:
/// - NVN (Switch): u32 control length, u32 code length at `o`, the control section from `o + 8`;
/// - NVN2 (Switch 2): an 8-byte key at `o`, u32 control length and u32 code length at `o + 8`, and an NVN2 control
///   section (`CTL_MAGIC`, then 0xc9) from `o + 0x10`.
///
/// A payload whose `o + 8` holds `CTL_MAGIC` is the NVN payload, so is any payload without an NVN2 control section
/// at `o + 0x10` (its checks then give the reason it does not fit).
fn sdf_stage_payload(d: &[u8], o: usize) -> usize {
    let ctl = |at: usize| at.checked_add(0x48).and_then(|e| d.get(at..e));
    let nvn1 = ctl(o + 8).is_some_and(|c| c[..4] == CTL_MAGIC);
    if !nvn1 && ctl(o + 0x10).is_some_and(nvn2_ctl) {
        o + 0x10
    } else {
        o + 8
    }
}

/// `sdf_shaders`: RE Engine shader definitions (`SDF\0`, 0x108-byte entries from +0x10 with six stage offsets; the
/// stage payloads as [`sdf_stage_payload`]).
pub fn sdf_shaders(d: &[u8], label: &str) -> R<Vec<Found>> {
    let field = |at: usize, n: usize, what: &str| -> R<()> {
        if at + n > d.len() {
            return red(format!(
                "{what}: {n:#x} bytes at {at:#x} lie outside the {:#x} bytes there are",
                d.len()
            ));
        }
        Ok(())
    };
    field(4, 4, &format!("{label} SDF header"))?;
    let (ver, n) = (u16le(d, 4)?, u16le(d, 6)?);
    let mut out = Vec::new();
    if ver == 0 && n == 0 {
        return Ok(out);
    }
    if ver != 1 {
        return red(format!("{label}: SDF version {ver}"));
    }
    for i in 0..n {
        let at = 0x10 + 0x108 * i + 0x10;
        field(at, 48, &format!("{label} SDF entry {i}"))?;
        for (k, st) in ["vs", "hs", "ds", "gs", "ps", "cs"].into_iter().enumerate() {
            let o = u64le(d, at + 8 * k)? as usize;
            if o == 0 {
                continue;
            }
            let what = format!("{label} SDF entry {i} {st}");
            field(o, 8, &what)?;
            let body = sdf_stage_payload(d, o);
            let (nctl, ncode) = (u32le(d, body - 8)?, u32le(d, body - 4)?);
            let total = nctl.checked_add(ncode);
            let end = total
                .and_then(|t| body.checked_add(t))
                .filter(|&e| e <= d.len());
            let Some(end) = end else {
                let preview = &d[o..d.len().min(o + 16)];
                return red(format!(
                    "{what}: {:#x} bytes (ctl {nctl:#x} + code {ncode:#x}, sdf v{ver} entries {n}, head {preview:02x?}) at {body:#x} lie outside the {:#x} bytes there are",
                    nctl.saturating_add(ncode),
                    d.len()
                ));
            };
            let b = &d[body..end];
            let (ctl, code) = (b[..nctl].to_vec(), b[nctl..].to_vec());
            let mut why = check(st, &ctl, &code).map(str::to_string);
            if why.is_none() {
                if nvn2_ctl(&ctl) {
                    if nvn2_stage(&ctl, &code) != Some(st) {
                        why = Some("the NVN2 stage does not match the entry slot".into());
                    }
                } else if st != "cs" && sph_stage(&code) != Some(st) {
                    why = Some("the SPH stage does not match the entry slot".into());
                }
            }
            if let Some(w) = why {
                return red(format!("{label} SDF entry {i} {st}: {w}"));
            }
            out.push(Found {
                place: format!("{label}#SDF#var{i}"),
                stage: st,
                ctl,
                code,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(d: &mut [u8], at: usize, b: &[u8]) {
        d[at..at + b.len()].copy_from_slice(b);
    }

    /// An NVN2 stage payload: 8-byte key, u32 control length, u32 code length, a control section of `nctl` bytes
    /// (`CTL_MAGIC`, 0xc9, +0x44 the code length, +0x56 the stage byte), a code area whose first word is `sph`.
    fn nvn2_payload(key: [u8; 8], nctl: usize, ncode: usize, stage: u8, sph: u32) -> Vec<u8> {
        let mut p = vec![0u8; 0x10 + nctl + ncode];
        put(&mut p, 0, &key);
        put(&mut p, 8, &(nctl as u32).to_le_bytes());
        put(&mut p, 0xc, &(ncode as u32).to_le_bytes());
        put(&mut p, 0x10, &CTL_MAGIC);
        p[0x14] = 0xc9;
        put(&mut p, 0x10 + 0x44, &(ncode as u32).to_le_bytes());
        p[0x10 + 0x56] = stage;
        put(&mut p, 0x10 + nctl, &sph.to_le_bytes());
        p
    }

    /// The end of the entry table of three entries.
    fn table_end() -> usize {
        0x10 + 0x108 * 3
    }

    /// A version 1 SDF of three entries as Switch 2 RE Engine games store it (issue #144): entry 0 a compute
    /// shader whose payload starts with the key and lengths of the report, entry 1 a vertex and a pixel shader,
    /// entry 2 a compute shader, the payloads one after the other from the end of the entry table.
    fn sdf_v1_nvn2() -> (Vec<u8>, Vec<Vec<u8>>) {
        let key = [0xcc, 0x73, 0x0b, 0xc9, 0xd6, 0xed, 0x75, 0x53];
        let payloads = vec![
            nvn2_payload(key, 0xd8, 0x1100, 5, 0),
            nvn2_payload([1; 8], 0xe0, 0x200, 0, 0x0000_0401),
            nvn2_payload([2; 8], 0xe0, 0x300, 0, 0x0000_1401),
            nvn2_payload([3; 8], 0xd8, 0x180, 5, 0),
        ];
        // (entry, stage slot) of each payload
        let slots = [(0usize, 5usize), (1, 0), (1, 4), (2, 5)];
        let mut d = vec![0u8; table_end()];
        put(&mut d, 0, b"SDF\0");
        put(&mut d, 4, &1u16.to_le_bytes());
        put(&mut d, 6, &3u16.to_le_bytes());
        for (p, (e, k)) in payloads.iter().zip(slots) {
            let at = d.len() as u64;
            put(&mut d, 0x10 + 0x108 * e + 0x10 + 8 * k, &at.to_le_bytes());
            d.extend_from_slice(p);
        }
        (d, payloads)
    }

    #[test]
    fn sdf_v1_nvn2_payloads() {
        let (d, payloads) = sdf_v1_nvn2();
        assert_eq!(
            &d[table_end()..table_end() + 16],
            &[
                0xcc, 0x73, 0x0b, 0xc9, 0xd6, 0xed, 0x75, 0x53, 0xd8, 0, 0, 0, 0, 0x11, 0, 0
            ]
        );
        let got = sdf_shaders(&d, "/x").unwrap();
        let seen: Vec<(&str, &str)> = got.iter().map(|f| (f.place.as_str(), f.stage)).collect();
        assert_eq!(
            seen,
            [
                ("/x#SDF#var0", "cs"),
                ("/x#SDF#var1", "vs"),
                ("/x#SDF#var1", "ps"),
                ("/x#SDF#var2", "cs"),
            ]
        );
        for (f, p) in got.iter().zip(&payloads) {
            let nctl = u32le(p, 8).unwrap();
            assert_eq!(f.ctl, p[0x10..0x10 + nctl]);
            assert_eq!(f.code, p[0x10 + nctl..]);
        }
    }

    #[test]
    fn sdf_v1_nvn2_stage_mismatch_and_truncation() {
        let (mut d, _) = sdf_v1_nvn2();
        // entry 1's vertex payload with the pixel SPH word
        let vs = table_end() + 0x10 + 0xd8 + 0x1100;
        put(&mut d, vs + 0x10 + 0xe0, &0x0000_1401u32.to_le_bytes());
        let e = sdf_shaders(&d, "/x").unwrap_err().to_string();
        assert!(e.contains("SDF entry 1 vs: the NVN2 stage"), "{e}");

        let (d, _) = sdf_v1_nvn2();
        let e = sdf_shaders(&d[..d.len() - 1], "/x")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("SDF entry 2 cs") && e.contains("lie outside"),
            "{e}"
        );
    }
}
