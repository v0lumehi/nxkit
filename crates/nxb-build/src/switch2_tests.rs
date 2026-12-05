//! Tests for Switch 2 shader pack builder (`switch2.rs`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::*;

#[allow(dead_code)]
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../nxb-stages/tests/domain_job/fixture.rs"
    ));
}

#[test]
fn pack_json_contains_expected_fields() {
    let meta = PackMeta {
        title_id: "01007EF00011E000".into(),
        shader_count: 42,
        resolution_scale: 1.5,
        present_interval: Some(1),
        target_fps: 60,
        flip_y: false,
        remap_ndc_z: false,
        partial: false,
    };
    let text = format_pack_json(&meta);
    let parsed = nxb_pyjson::parse(&text).unwrap();
    assert_eq!(
        parsed.get("schema_version").and_then(Value::as_i64),
        Some(1)
    );
    assert_eq!(
        parsed.get("title_id").and_then(Value::as_str),
        Some("01007EF00011E000")
    );
    assert_eq!(
        parsed.get("shader_pack").and_then(Value::as_str),
        Some("shaders.spvpack")
    );
    assert_eq!(parsed.get("shader_count").and_then(Value::as_i64), Some(42));
    assert_eq!(
        parsed.get("translator_id").and_then(Value::as_str),
        Some(spirv::TRANSLATOR_ID)
    );
    assert_eq!(parsed.get("resolution_scale"), Some(&Value::Float(1.5)));
    assert_eq!(
        parsed.get("present_interval").and_then(Value::as_i64),
        Some(1)
    );
    assert_eq!(parsed.get("target_fps").and_then(Value::as_i64), Some(60));
    assert_eq!(
        parsed.get("docked_width").and_then(Value::as_i64),
        Some(1920)
    );
    assert_eq!(
        parsed.get("docked_height").and_then(Value::as_i64),
        Some(1080)
    );
    assert_eq!(
        parsed.get("handheld_width").and_then(Value::as_i64),
        Some(1280)
    );
    assert_eq!(
        parsed.get("handheld_height").and_then(Value::as_i64),
        Some(720)
    );
    assert_eq!(parsed.get("flip_y"), Some(&Value::Bool(false)));
    assert_eq!(parsed.get("remap_ndc_z"), Some(&Value::Bool(false)));
    assert!(parsed.get("partial").is_none());
}

#[test]
fn write_pack_dir_writes_binary_and_json_atomically() {
    let dir = std::env::temp_dir().join(format!("nxb-switch2-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let out = dir.join("pack");
    let t = Translated {
        key: "0123456789abcdef".into(),
        hash: [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef],
        stage: spirv::Stage::Vertex,
        entry_point: "main".into(),
        words: vec![spvpack::SPIRV_MAGIC, 0x0001_0200, 0, 1, 0],
        reflection: spirv::Reflection::default(),
    };
    let mut meta = PackMeta {
        title_id: "010000000000ABCD".into(),
        shader_count: 0,
        resolution_scale: 0.75,
        present_interval: None,
        target_fps: 30,
        flip_y: false,
        remap_ndc_z: false,
        partial: true,
    };
    let n = write_pack_dir(&out, &[t], &SpirvOptions::default(), &mut meta).unwrap();
    assert!(n > 64);
    assert_eq!(meta.shader_count, 1);
    assert!(out.join(PACK_FILE).is_file());
    assert!(out.join(META_FILE).is_file());
    let json = nxb_pyjson::parse(&std::fs::read_to_string(out.join(META_FILE)).unwrap()).unwrap();
    assert_eq!(json.get("present_interval"), Some(&Value::Null));
    assert_eq!(json.get("partial"), Some(&Value::Bool(true)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn filter_manifest_respects_partial_and_order() {
    let mk = |k: &str| {
        let v = Value::obj([
            ("key", Value::str(k)),
            ("stage", Value::str("vs")),
            ("code", Value::str("a.bin")),
        ]);
        let job = parse_jobs(&dumps(&Value::List(vec![v])))
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        (job, vec![])
    };
    let dir = std::env::temp_dir().join(format!("nxb-switch2-man-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let man = dir.join("missing.manifest");
    std::fs::write(&man, "bbbbbbbbbbbbbbbb\naaaaaaaaaaaaaaaa\n").unwrap();

    let jobs = vec![
        mk("aaaaaaaaaaaaaaaa"),
        mk("cccccccccccccccc"),
        mk("bbbbbbbbbbbbbbbb"),
    ];
    let ordered = filter_manifest(jobs.clone(), Some(&man), false).unwrap();
    let keys: Vec<&str> = ordered.iter().map(|(j, _)| j.key.as_str()).collect();
    assert_eq!(
        keys,
        ["bbbbbbbbbbbbbbbb", "aaaaaaaaaaaaaaaa", "cccccccccccccccc"]
    );

    let partial = filter_manifest(jobs, Some(&man), true).unwrap();
    let pkeys: Vec<&str> = partial.iter().map(|(j, _)| j.key.as_str()).collect();
    assert_eq!(pkeys, ["bbbbbbbbbbbbbbbb", "aaaaaaaaaaaaaaaa"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn replaceable_pack_dir_protects_unrelated_nonempty_dirs() {
    let dir = std::env::temp_dir().join(format!("nxb-switch2-repl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    assert!(replaceable_pack_dir(&dir).is_ok());

    std::fs::create_dir_all(&dir).unwrap();
    assert!(replaceable_pack_dir(&dir).is_ok());

    std::fs::write(dir.join("unrelated.txt"), b"keep").unwrap();
    assert!(replaceable_pack_dir(&dir).is_err());

    std::fs::write(dir.join(META_FILE), b"{}").unwrap();
    assert!(replaceable_pack_dir(&dir).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_maxwell_records_translate_to_spvpack() {
    let dir = std::env::temp_dir().join(format!("nxb-switch2-e2e-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let pkg = dir.join("shader/pkg");
    let profile = dir.join("profile");
    let out = dir.join("out_switch2");
    std::fs::create_dir_all(&pkg).unwrap();
    std::fs::create_dir_all(&profile).unwrap();

    let mk_record = |code: Vec<u8>| {
        let mut rec = fixture::record(&code);
        rec[..8].copy_from_slice(b"BTCDBTCD");
        rec[0x28..0x2c].copy_from_slice(&(fixture::CONTROL_LEN as u32).to_le_bytes());
        rec[0x2c..0x30].copy_from_slice(&((0x30 + code.len()) as u32).to_le_bytes());
        rec
    };
    let vs_key = "1111111111111111";
    let ps_key = "2222222222222222";
    std::fs::write(pkg.join("vs_test.bin"), mk_record(fixture::vs_capture())).unwrap();
    std::fs::write(pkg.join("ps_test.bin"), mk_record(fixture::fs_xyzw(0))).unwrap();
    let map = format!(
        "package\tindex\tstage\tdm_ctl_sha16\tsource\n\
         vs_test.bin\t0\tvertex\t{vs_key}\tsynthetic#0\n\
         ps_test.bin\t0\tpixel\t{ps_key}\tsynthetic#1\n"
    );
    std::fs::write(dir.join("shader/shader_map.tsv"), &map).unwrap();
    std::fs::write(profile.join("shader_map.tsv"), &map).unwrap();

    let jobs = load_split_jobs(&pkg, &profile, None, false).unwrap();
    assert_eq!(jobs.len(), 2);

    let prog = Arc::new(Progress::new(
        crate::events::Mode::Off,
        Box::new(std::io::sink()),
    ));
    let opts = SpirvOptions::default();
    let stats = translate_jobs(&jobs, 2, &opts, &prog);
    assert_eq!(stats.failed, 0);
    assert_eq!(stats.skipped, 0);
    assert_eq!(stats.translated.len(), 2);

    let mut meta = PackMeta {
        title_id: "01007EF00011E000".into(),
        shader_count: 0,
        resolution_scale: 1.25,
        present_interval: Some(1),
        target_fps: 60,
        flip_y: opts.flip_y,
        remap_ndc_z: opts.remap_ndc_z,
        partial: false,
    };
    let bytes_written = write_pack_dir(&out, &stats.translated, &opts, &mut meta).unwrap();
    assert_eq!(meta.shader_count, 2);
    let pack = std::fs::read(out.join(PACK_FILE)).unwrap();
    assert_eq!(pack.len(), bytes_written);
    assert_eq!(&pack[0..8], spvpack::MAGIC);
    assert_eq!(u32::from_le_bytes(pack[0x10..0x14].try_into().unwrap()), 2);
    let spv_off = u64::from_le_bytes(pack[0x28..0x30].try_into().unwrap()) as usize;
    for idx in 0..2 {
        let entry = &pack[64 + idx * 32..64 + (idx + 1) * 32];
        let spv_words = u32::from_le_bytes(entry[0x0c..0x10].try_into().unwrap());
        assert!(spv_words >= 5);
        let spv_rel = u64::from_le_bytes(entry[0x10..0x18].try_into().unwrap()) as usize;
        let word_off = spv_off + spv_rel;
        assert_eq!(
            u32::from_le_bytes(pack[word_off..word_off + 4].try_into().unwrap()),
            spvpack::SPIRV_MAGIC
        );
        assert_eq!(
            u32::from_le_bytes(pack[word_off + 4..word_off + 8].try_into().unwrap()),
            0x0001_0500
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn switch2_run_dry_run_works_on_nup_without_nxkit_host() {
    use crate::{extract_fixture as common, nup_fixture as nup};
    const APP: u64 = 0x0100_0000_0000_9000;
    let dir = common::tmp("switch2-dry-run");
    let nup_path = dir.join("game.nup");
    let base = nup::Pkg {
        title: APP,
        kind: 0,
        version: 0,
        flags: 0,
        exefs: Some(vec![
            nup::Node::File("main", b"NSO0".to_vec(), true),
            nup::Node::File("main.npdm", common::npdm(APP), false),
        ]),
        romfs: Some(vec![nup::Node::File("hello.txt", b"hi".to_vec(), false)]),
        meta: vec![],
    };
    std::fs::write(&nup_path, nup::build(&[base], false)).unwrap();
    let args = crate::parse(&[
        nup_path.to_str().unwrap().to_string(),
        "--platform".to_string(),
        "switch2".to_string(),
        "--resolution-scale".to_string(),
        "1.5".to_string(),
        "--60fps".to_string(),
        "--dry-run".to_string(),
    ])
    .unwrap();
    let prog = Arc::new(Progress::new(
        crate::events::Mode::Off,
        Box::new(std::io::sink()),
    ));
    run(&args, &prog).unwrap();
    common::cleanup(&dir);
}
