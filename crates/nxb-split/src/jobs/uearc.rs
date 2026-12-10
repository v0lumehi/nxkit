//! Unreal shader code archives in paks (`ShaderArchive-<library>-<format>.ushaderbytecode`). A pak whose shaders are
//! not inline keeps them in these archives. Unreal Engine 4.26 and 4.27 games with IoStore containers do this (Pikmin
//! 4). Each shader of an archive can be compressed. The split decodes LZ4 shaders itself. An Oodle shader needs the
//! game's own decoder ([`crate::oodle`]): without one, the job is unsupported and the build runs the split again with
//! the decoder of the Mac host.
//!
//! Before nxkit 0.18.3 the build read these archives in its boot stage. That stage went away, and the split then found
//! no shaders in such a game.

use std::sync::Arc;

use super::uejob::{Shader, decoded_archive, lz4_shaders, main_key, stored, tables};
use super::uepak::{Pak, footer, inline_shaders, normpath};
use super::uerec::ue_shaders;
use super::uetoc::{dirname, inline_in_containers};
use super::{File, Job, JobOut, Plan, R};
use crate::SplitError;
use crate::bahs::BahsVar;

/// The archive with every shader decoded: LZ4 here, Oodle with the game's decoder. `what` names the archive in
/// messages.
pub(super) fn decode_archive(b: &[u8], what: &str) -> R<Vec<u8>> {
    let (sh, _, code): (Vec<Shader>, _, _) = tables(b, what)?;
    if sh.iter().all(|s| s.1 == s.2) {
        return Ok(b.to_vec());
    }
    if let Some(raws) = lz4_shaders(b, &sh, code)? {
        return decoded_archive(b, &raws);
    }
    let raws = sh
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let c = stored(b, code, s, what)?;
            if s.1 == s.2 {
                Ok(c.to_vec())
            } else {
                crate::oodle::decode(c, s.2 as usize, &format!("{what}: shader {i}"))
            }
        })
        .collect::<R<Vec<_>>>()?;
    decoded_archive(b, &raws)
}

/// The shaders of one archive of a pak.
fn archive_shaders(pk: &Pak, rel: &str, path: &str) -> R<JobOut> {
    let b = pk.read(path)?;
    let name = normpath(&format!("{}{path}", pk.mount));
    let label = format!("/{rel}#{}", name.trim_start_matches("../"));
    let decoded = decode_archive(&b, &label)?;
    Ok(JobOut {
        found: ue_shaders(&decoded, &label)?,
        var: BahsVar::new(),
    })
}

/// Opens a pak with its key, when it needs one. `Ok(None)` (with a note) when it cannot be read.
fn open(f: &File, main: Option<&[u8]>, notes: &mut Vec<String>) -> R<Option<Pak>> {
    let Ok((enc, ioff, _, _, _)) = footer(f.src.as_ref(), &f.rel) else {
        return Ok(None);
    };
    let key = if enc {
        let Some(main) = main else {
            notes.push(format!(
                "[RED] /{}: the index is encrypted and the split has no main to find the key in; its shaders are left out",
                f.rel
            ));
            return Ok(None);
        };
        match main_key(main, f.src.as_ref(), &f.rel, ioff) {
            Ok(k) => Some(k),
            Err(SplitError::Red(e)) => {
                notes.push(format!("[RED] /{}: {e}; its shaders are left out", f.rel));
                return Ok(None);
            }
            Err(e) => return Err(e),
        }
    } else {
        None
    };
    match Pak::open_keyed(f.src.clone(), &f.rel, key.as_ref()) {
        Ok(pk) => Ok(Some(pk)),
        Err(SplitError::Red(e)) => {
            notes.push(format!(
                "[RED] /{}: the pak cannot be read ({e}); its shaders are left out",
                f.rel
            ));
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// One job for each shader code archive of each pak whose shaders are not inline. `main` is the game's main NSO, for
/// the key of an encrypted pak.
pub(super) fn plan(files: &[File], main: Option<&[u8]>, p: &mut Plan) -> R<()> {
    for (i, f) in files.iter().enumerate() {
        if !f.rel.ends_with(".pak") || p.taken.contains(&i) {
            continue;
        }
        let beside = || {
            inline_in_containers(
                files
                    .iter()
                    .filter(|x| x.rel.ends_with(".utoc") && dirname(&x.rel) == dirname(&f.rel))
                    .map(|x| (x.rel.as_str(), x.src.as_ref())),
            )
        };
        if inline_shaders(f.src.as_ref(), &f.rel, &beside) {
            continue;
        }
        let Some(pk) = open(f, main, &mut p.notes)? else {
            continue;
        };
        let mut paths: Vec<String> = pk
            .names
            .iter()
            .filter(|x| x.ends_with(".ushaderbytecode"))
            .cloned()
            .collect();
        if paths.is_empty() {
            continue;
        }
        paths.sort();
        p.taken.insert(i);
        let pk = Arc::new(pk);
        for path in paths {
            let (pk, rel) = (pk.clone(), f.rel.clone());
            p.jobs.push(Job {
                rel: f.rel.clone(),
                run: Box::new(move |_, _| archive_shaders(&pk, &rel, &path)),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
