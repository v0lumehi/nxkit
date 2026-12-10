use super::*;
use crate::jobs::ue::tests::build_v11_pak;
use crate::jobs::{Ctx, own};
use crate::oodle::set_local_decoder;
use crate::zstd::Dicts;

/// A shader code archive: (offset, stored size, raw size, frequency) per shader, then the code.
fn arc(shaders: &[(u64, u32, u32, u8)], code: &[u8]) -> Vec<u8> {
    let mut b = 2u32.to_le_bytes().to_vec();
    for (n, e) in [(1u32, 20usize), (0, 20), (0, 16)] {
        b.extend(n.to_le_bytes());
        b.extend(vec![0u8; n as usize * e]);
    }
    b.extend((shaders.len() as u32).to_le_bytes());
    for (o, s, r, f) in shaders {
        b.extend(o.to_le_bytes());
        b.extend(s.to_le_bytes());
        b.extend(r.to_le_bytes());
        b.push(*f);
    }
    b.extend(0u32.to_le_bytes());
    b.extend(1u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend_from_slice(code);
    b
}

fn pak_with(archive: &[u8]) -> Vec<File> {
    let pak = build_v11_pak(&[
        ("Carrot4/Content/", "M.uexp", false, b"no-shaders-here"),
        (
            "Carrot4/Content/",
            "ShaderArchive-Carrot4-GLSL_SWITCH.ushaderbytecode",
            false,
            archive,
        ),
    ]);
    vec![File {
        rel: "Carrot4/Content/Paks/Carrot4-Switch.pak".into(),
        src: own(pak),
        live: true,
    }]
}

fn run(files: &[File], p: &Plan) -> Vec<R<JobOut>> {
    let dicts = Dicts::new();
    let ctx = Ctx {
        files,
        dicts: &dicts,
    };
    p.jobs
        .iter()
        .map(|j| (j.run)(&ctx, &mut Vec::new()))
        .collect()
}

/// Pikmin 4 (Unreal Engine 4.27): the pak keeps its shaders in a shader code archive, not inline. Before the fix the
/// split planned no job for it and found 0 shaders.
#[test]
fn a_shader_code_archive_in_a_pak_gets_a_job() {
    set_local_decoder(Some(None));
    let files = pak_with(&arc(&[(0, 4, 4, 0)], b"abcd"));
    let p = super::super::plan(&files).expect("plan");
    assert_eq!(p.jobs.len(), 1);
    assert!(p.taken.contains(&0));
    let r = run(&files, &p);
    let e = r[0].as_ref().err().map(ToString::to_string);
    assert!(
        e.as_deref().is_some_and(|e| e
            .contains("ShaderArchive-Carrot4-GLSL_SWITCH.ushaderbytecode")
            && e.contains("not an LSLG record")),
        "{e:?}"
    );
    set_local_decoder(None);
}

#[test]
fn an_empty_archive_gives_no_shaders() {
    let files = pak_with(&arc(&[], b""));
    let p = super::super::plan(&files).expect("plan");
    let r = run(&files, &p);
    assert_eq!(r.len(), 1);
    assert!(r[0].as_ref().is_ok_and(|o| o.found.is_empty()));
}

#[test]
fn an_oodle_shader_needs_the_games_decoder() {
    set_local_decoder(Some(None));
    let files = pak_with(&arc(&[(0, 4, 9, 0)], b"\x8c\x0a\x00\x00"));
    let p = super::super::plan(&files).expect("plan");
    let r = run(&files, &p);
    assert!(
        matches!(r[0], Err(SplitError::Unsupported(_))),
        "{:?}",
        r[0].as_ref().err()
    );
    set_local_decoder(None);
}

#[test]
fn an_inline_pak_gets_no_archive_job() {
    let pak = build_v11_pak(&[("Game/Content/", "M.uexp", false, b"plain")]);
    let files = vec![File {
        rel: "Game/Content/Paks/Game.pak".into(),
        src: own(pak),
        live: true,
    }];
    let mut p = Plan::default();
    plan(&files, None, &mut p).expect("plan");
    assert!(p.jobs.is_empty());
}
