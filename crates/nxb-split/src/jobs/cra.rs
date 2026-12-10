//! Camelot's CRA archive (`cra_jobs` and `cra_shaders` of the reference): every file in ranges of about equal
//! length, each unscrambled, unpacked and scanned like a loose file. The index comes from an NRO of the game's RomFS.
//! A game whose NRO is decoded at run time (Mario Tennis Fever: `main` is a boot stub that unpacks it out of its
//! scrambled data segment) has no file with the table, and the ExeFS modules hold no copy of it: the plan fails and
//! names the NROs it searched.

use std::sync::Arc;

use super::{Ctx, File, Job, JobOut, NroSet, Plan, R, ranges};
use crate::SplitError;
use crate::bahs::BahsVar;
use crate::cra::{self, Entry, Index};
use crate::narc;
use crate::shaders::{Found, scan_blob};
use crate::src::Src;

/// The first four bytes of a CRA archive.
pub const MAGIC: &[u8; 4] = b"CRA.";

/// A sound (FSTM) or a movie (EBML): left out by its first block, as unscrambling is the slow part.
fn skipped(head: &[u8]) -> bool {
    head.get(..4) == Some(b"FSTM") || head.get(..4) == Some(&[0x1a, 0x45, 0xdf, 0xa3])
}

fn shaders(s: &dyn Src, rel: &str, ents: &[Entry]) -> R<JobOut> {
    let (mut out, mut var) = (Vec::<Found>::new(), BahsVar::new());
    for e in ents {
        if skipped(&cra::head(&s.read_up(e.off, 16)?, e)) {
            continue;
        }
        let plain = cra::read(&s.read_up(e.off, cra::span(e))?, e)?;
        let d = narc::undo(&plain)?;
        scan_blob(&d, &format!("/{rel}/{}", e.label()), &mut out, &mut var, 0)?;
    }
    Ok(JobOut { found: out, var })
}

/// The version directory a path is in: `v327680` for `v327680/42`, `""` for a file of the first version.
fn version(rel: &str) -> &str {
    match rel.split_once('/') {
        Some((v, _))
            if v.len() > 1 && v.starts_with('v') && v[1..].bytes().all(|b| b.is_ascii_digit()) =>
        {
            v
        }
        _ => "",
    }
}

/// How a version is named in a message: `v327680`, or the first version for `""`.
fn version_name(v: &str) -> &str {
    if v.is_empty() { "the first version" } else { v }
}

/// The files of the archive, by the first NRO of the same version that holds the file table (each version has its
/// own RomFS, and an update can change the table together with the archive). Without one, the error names every NRO
/// that was searched and every NRO of another version that was not taken.
fn entries(rel: &str, nros: &NroSet) -> R<Vec<Entry>> {
    let v = version(rel);
    let mut searched = Vec::new();
    for (r, n) in nros.files.iter().filter(|(r, _)| version(r) == v) {
        if let Some(ix) = Index::new(n)? {
            return ix.files();
        }
        searched.push(r.as_str());
    }
    let others: Vec<&str> = nros
        .files
        .iter()
        .map(|(r, _)| r.as_str())
        .filter(|r| version(r) != v)
        .collect();
    let dir = if nros.dir.is_empty() {
        "RomFS"
    } else {
        nros.dir.as_str()
    };
    let mut m = format!("/{rel}: a CRA archive, and no NRO holds its file table (");
    if searched.is_empty() {
        m += &format!("the {dir} of {} has no NRO", version_name(v));
    } else {
        m += &format!(
            "searched in the {dir} of {}: {}",
            version_name(v),
            searched.join(", ")
        );
    }
    if !others.is_empty() {
        m += &format!("; not taken, as of another version: {}", others.join(", "));
    }
    m += "). The table is found by the code that reads it, in an NRO of the game. A game that decodes that NRO at \
          run time out of main's data (Mario Tennis Fever) has no file that holds it, and nxb cannot take it from a \
          boot";
    Err(SplitError::Red(m))
}

/// `cra_jobs`.
pub fn plan(fs_: &[File], nros: &NroSet, p: &mut Plan) -> R<()> {
    for (i, f) in fs_.iter().enumerate() {
        if !f.live || f.head(4)? != MAGIC {
            continue;
        }
        let es = entries(&f.rel, nros)?;
        let step = es.iter().map(|e| u64::from(e.size)).sum::<u64>() as f64 / 64.0;
        for chunk in ranges(&es, |e| u64::from(e.size), step) {
            let (src, rel): (Arc<dyn Src>, String) = (f.src.clone(), f.rel.clone());
            let r2 = rel.clone();
            p.jobs.push(Job {
                rel,
                run: Box::new(move |_: &Ctx<'_>, _| shaders(src.as_ref(), &r2, &chunk)),
            });
        }
        p.taken.insert(i);
    }
    Ok(())
}
