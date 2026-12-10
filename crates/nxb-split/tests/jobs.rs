//! The archive jobs against the reference (`data/jb_<case>/` holds the files of a tree with `/` written `__`,
//! `data/jb_<case>.exp` the jobs in order with their rows and the archives taken).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use nxb_model::sha256;
use nxb_split::SplitError;
use nxb_split::jobs::{Ctx, File, NroSet, deferred, plan_with};
use nxb_split::scanfile::finish;
use nxb_split::shaders::Profile;
use nxb_split::src::{Mem, Src};
use nxb_split::zstd::Dicts;

struct Own(Vec<u8>);
impl Src for Own {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<(), SplitError> {
        Mem(&self.0).read_at(off, buf)
    }
}

fn run(dir: &str) -> String {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort_by_key(|n| n.replace("__", "/"));
    // `*.nro` files are the game's NROs, handed to the planners apart from the tree
    let nros = NroSet {
        dir: "RomFS".into(),
        main: None,
        files: names
            .iter()
            .filter(|n| n.ends_with(".nro"))
            .map(|n| {
                let d = std::fs::read(format!("{dir}/{n}")).unwrap();
                (n.replace("__", "/"), Arc::new(d))
            })
            .collect(),
    };
    names.retain(|n| !n.ends_with(".nro"));
    let files: Vec<File> = names
        .iter()
        .map(|n| {
            let d = std::fs::read(format!("{dir}/{n}")).unwrap();
            let rel = n.replace("__", "/");
            let live = deferred(&rel, &d[..d.len().min(16)]);
            File {
                rel,
                src: Arc::new(Own(d)),
                live,
            }
        })
        .collect();
    if dir.contains("/jb_nlg_") {
        let i = files.iter().position(|f| f.rel.ends_with(".dict")).unwrap();
        let r = nxb_split::jobs::nlg::shaders(&files, i, &format!("/{}", files[i].rel))
            .and_then(|(f, v)| finish(&Profile::default(), f, &v));
        let mut out = String::new();
        match r {
            Err(_) => out += "E\n",
            Ok(None) => {}
            Ok(Some(r)) => {
                for (_, f) in &r.keys {
                    out += &format!(
                        "K\t{}\t{}\t{}\t{}\n",
                        f.place,
                        f.stage,
                        &sha256(&f.ctl).to_hex()[..16],
                        &sha256(&f.code).to_hex()[..16]
                    );
                }
                for (v, q, prog) in &r.pairs {
                    out += &format!("P\t{v}\t{q}\t{prog}\n");
                }
            }
        }
        return out;
    }
    let p = match plan_with(&files, &nros) {
        Ok(p) => p,
        Err(SplitError::Unsupported(_)) => return "UNSUP\n".into(),
        Err(_) => return "PLAN\n".into(),
    };
    let dicts = Dicts::new();
    let ctx = Ctx {
        files: &files,
        dicts: &dicts,
    };
    let prof = Profile::default();
    let mut out = String::new();
    for j in &p.jobs {
        out += &format!("J\t{}\n", j.rel);
        let r = (j.run)(&ctx, &mut Vec::new()).and_then(|o| finish(&prof, o.found, &o.var));
        match r {
            Err(SplitError::Unsupported(_)) => return "UNSUP\n".into(),
            Err(_) => out += "E\n",
            Ok(None) => {}
            Ok(Some(r)) => {
                for (_, f) in &r.keys {
                    out += &format!(
                        "K\t{}\t{}\t{}\t{}\n",
                        f.place,
                        f.stage,
                        &sha256(&f.ctl).to_hex()[..16],
                        &sha256(&f.code).to_hex()[..16]
                    );
                }
                for (v, q, prog) in &r.pairs {
                    out += &format!("P\t{v}\t{q}\t{prog}\n");
                }
            }
        }
    }
    let mut taken: Vec<&str> = p.taken.iter().map(|&i| files[i].rel.as_str()).collect();
    taken.sort_unstable();
    out + &format!("T\t{}\n", taken.join(","))
}

#[test]
fn archive_jobs_match_the_reference() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/");
    let mut cases: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            e.unwrap().file_name().to_str().and_then(|n| {
                n.strip_prefix("jb_")?
                    .strip_suffix(".exp")
                    .map(str::to_string)
            })
        })
        .collect();
    cases.sort();
    assert!(!cases.is_empty());
    let mut bad = Vec::new();
    for c in cases {
        let want = std::fs::read_to_string(format!("{dir}jb_{c}.exp")).unwrap();
        let got = run(&format!("{dir}jb_{c}"));
        if got != want {
            bad.push(format!("{c}:\n want {want}\n got  {got}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The end of the message when no NRO holds a CRA archive's file table.
const TAIL: &str = "). The table is found by the code that reads it, in an NRO of the game";

#[test]
fn a_cra_archive_without_an_nro_table_fails_the_plan() {
    let arc = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/jb_cra_nonro/42"
    ))
    .unwrap();
    let files = [File {
        rel: "42".into(),
        src: Arc::new(Own(arc)),
        live: true,
    }];
    let Err(SplitError::Red(m)) = plan_with(&files, &NroSet::default()) else {
        panic!("the plan must fail");
    };
    assert_eq!(
        m,
        format!(
            "/42: a CRA archive, and no NRO holds its file table (the RomFS of the first version has no NRO{TAIL}"
        )
    );
    // a file that the hook did not keep back is not an archive
    let files = [File {
        live: false,
        ..files.into_iter().next().unwrap()
    }];
    assert!(
        plan_with(&files, &NroSet::default())
            .unwrap()
            .jobs
            .is_empty()
    );
}

#[test]
fn a_cra_archive_takes_its_table_from_an_nro_of_its_own_version() {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jb_cra/");
    let arc = std::fs::read(format!("{data}42")).unwrap();
    let nro = Arc::new(std::fs::read(format!("{data}b_game.nro")).unwrap());
    let files = [File {
        rel: "v327680/42".into(),
        src: Arc::new(Own(arc)),
        live: true,
    }];
    // the table in the NRO of the first version does not serve the archive of an update
    let base = NroSet {
        dir: "RomFS".into(),
        main: None,
        files: vec![("nro/b_game.nro".into(), nro.clone())],
    };
    let Err(SplitError::Red(m)) = plan_with(&files, &base) else {
        panic!("the plan must fail");
    };
    assert_eq!(
        m,
        format!(
            "/v327680/42: a CRA archive, and no NRO holds its file table (the RomFS of v327680 has no NRO; not \
             taken, as of another version: nro/b_game.nro{TAIL}"
        )
    );
    let own = NroSet {
        dir: "RomFS".into(),
        main: None,
        files: vec![
            ("nro/b_game.nro".into(), nro.clone()),
            ("v327680/nro/b_game.nro".into(), nro),
        ],
    };
    let plan = plan_with(&files, &own).unwrap();
    assert!(!plan.jobs.is_empty());
    assert!(plan.taken.contains(&0));
}

#[test]
fn a_failed_cra_plan_names_the_nros_it_searched() {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jb_cra/");
    let arc = std::fs::read(format!("{data}42")).unwrap();
    let stub = Arc::new(std::fs::read(format!("{data}a_stub.nro")).unwrap());
    let game = Arc::new(std::fs::read(format!("{data}b_game.nro")).unwrap());
    let files = [File {
        rel: "42".into(),
        src: Arc::new(Own(arc)),
        live: true,
    }];
    // NROs of the archive's version without the table, and the table only in an update
    let nros = NroSet {
        dir: "RomFS".into(),
        main: None,
        files: vec![
            ("a_stub.nro".into(), stub.clone()),
            ("nro/other.nro".into(), stub),
            ("v327680/nro/b_game.nro".into(), game),
        ],
    };
    let Err(SplitError::Red(m)) = plan_with(&files, &nros) else {
        panic!("the plan must fail");
    };
    assert_eq!(
        m,
        format!(
            "/42: a CRA archive, and no NRO holds its file table (searched in the RomFS of the first version: \
             a_stub.nro, nro/other.nro; not taken, as of another version: v327680/nro/b_game.nro{TAIL}"
        )
    );
}

/// An NRR of version 1 (Switch 2) that registers `hashes`.
fn nrr_v1(hashes: &[[u8; 32]]) -> Vec<u8> {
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

#[test]
fn a_cra_archive_whose_nrr_registers_an_unshipped_nro_waits_for_the_capture() {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jb_cra/");
    let arc = std::fs::read(format!("{data}42")).unwrap();
    let game = std::fs::read(format!("{data}b_game.nro")).unwrap();
    let stub = Arc::new(std::fs::read(format!("{data}a_stub.nro")).unwrap());
    let game_hash = *sha256(&game).as_bytes();
    let stub_hash = *sha256(&stub).as_bytes();
    let file = |rel: &str, d: Vec<u8>, live: bool| File {
        rel: rel.into(),
        src: Arc::new(Own(d)),
        live,
    };
    let nros = NroSet {
        dir: "RomFS".into(),
        files: vec![("a_stub.nro".into(), stub.clone())],
        ..Default::default()
    };
    // the NRR registers the stub, which is a file, and the game's code, which no file holds
    let files = [
        file("42", arc.clone(), true),
        file(".nrr/game.nrr", nrr_v1(&[stub_hash, game_hash]), false),
    ];
    let Err(SplitError::Unsupported(m)) = plan_with(&files, &nros) else {
        panic!("the plan must wait for the capture");
    };
    let hex: String = game_hash.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        m,
        format!(
            "/42: a CRA archive, and no NRO holds its file table (searched in the RomFS of the first version: \
             a_stub.nro). /.nrr/game.nrr registers 1 NRO(s) that no file holds, first {hex}: the game decodes its \
             code at run time (Mario Tennis Fever), and the table is in that code. The build captures it from a boot \
             of the game"
        )
    );
    // an NRR of another version does not count
    let files = [
        file("42", arc.clone(), true),
        file("v327680/.nrr/game.nrr", nrr_v1(&[game_hash]), false),
    ];
    assert!(matches!(plan_with(&files, &nros), Err(SplitError::Red(_))));
    // the captured NRO joins the set: the plan takes the table from it
    let captured = NroSet {
        dir: "RomFS".into(),
        files: vec![
            ("a_stub.nro".into(), stub),
            (format!("nro-capture/{hex}.nro"), Arc::new(game)),
        ],
        ..Default::default()
    };
    let files = [
        file("42", arc, true),
        file(".nrr/game.nrr", nrr_v1(&[stub_hash, game_hash]), false),
    ];
    let plan = plan_with(&files, &captured).unwrap();
    assert!(!plan.jobs.is_empty());
}
