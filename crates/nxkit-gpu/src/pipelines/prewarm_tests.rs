use super::*;

#[test]
#[ignore = "needs NXKIT_LOOKUP_APP, the run folder of a built app"]
fn lookup_of_a_real_app() {
    let Ok(app) = std::env::var("NXKIT_LOOKUP_APP") else {
        eprintln!("NXKIT_LOOKUP_APP is not set: nothing checked");
        return;
    };
    let app = PathBuf::from(app);
    let n: usize = std::env::var("NXKIT_LOOKUP_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let list = std::env::var("NXKIT_LOOKUP_LIST")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            std::fs::read_dir(app.join("pipecache"))
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .find(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with("seen-"))
                })
                .expect("a seen-*.list in pipecache")
        });
    let text = std::fs::read_to_string(list).unwrap();
    let mut keep = format!("{}\n", nxkit_pipestate::list::HEADER);
    let mut k = 0;
    // `NXKIT_LOOKUP_ALL=1`: the mesh and compute lines too (`N` counts them all)
    let all = std::env::var_os("NXKIT_LOOKUP_ALL").is_some();
    for l in text
        .lines()
        .filter(|l| l.starts_with("R\t") || all && (l.starts_with("M\t") || l.starts_with("C\t")))
    {
        if k < n {
            keep.push_str(l);
            keep.push('\n');
            k += 1;
        }
    }
    let seen = Seen::parse(&keep).unwrap();
    let ctx = Context::system_default().unwrap();
    let archive = match std::env::var("NXKIT_LOOKUP_ARCHIVE") {
        Ok(f) => nxkit_metal::ArchiveConfig {
            load: Some(PathBuf::from(f)),
            ..Default::default()
        },
        Err(_) => nxkit_metal::ArchiveConfig {
            shards: Some(app.join("pipelines")),
            ..Default::default()
        },
    };
    let shaders =
        std::env::var("NXKIT_LOOKUP_SHADERS").map_or_else(|_| app.join("shaders"), PathBuf::from);
    let p = Pipelines::new(&ctx, &archive).unwrap();
    p.prewarm(&seen, 0, &shaders, None, None, None);
    eprintln!("{}", crate::pipelines::coverage::describe());
}

/// The runtime archive of the host keeps what a start had to make: `NXKIT_LOOKUP_APP=<run folder> [NXKIT_LOOKUP_N=60]
/// cargo test -p nxkit-gpu --lib runtime_archive_keeps_what_the_start_made -- --ignored --nocapture`. A first
/// pipeline cache with a serializer makes the first N render pipelines of the list, hands its capture to an archive
/// file (`rotate_archive`, what `runtime.rs` does), and a second cache with that file as a runtime archive makes
/// the same pipelines again. The counts of both lines say what the second one found.
#[test]
#[ignore = "needs NXKIT_LOOKUP_APP, the run folder of a built app"]
fn runtime_archive_keeps_what_the_start_made() {
    let Ok(app) = std::env::var("NXKIT_LOOKUP_APP") else {
        return;
    };
    let app = PathBuf::from(app);
    let n: usize = std::env::var("NXKIT_LOOKUP_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let list = std::env::var("NXKIT_LOOKUP_LIST")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            std::fs::read_dir(app.join("pipecache"))
                .unwrap()
                .flatten()
                .map(|e| e.path())
                .find(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with("seen-"))
                })
                .expect("a seen-*.list in pipecache")
        });
    let text = std::fs::read_to_string(list).unwrap();
    let mut keep = format!("{}\n", nxkit_pipestate::list::HEADER);
    let all = std::env::var_os("NXKIT_LOOKUP_ALL").is_some();
    for l in text
        .lines()
        .filter(|l| l.starts_with("R\t") || all && (l.starts_with("M\t") || l.starts_with("C\t")))
        .take(n)
    {
        keep.push_str(l);
        keep.push('\n');
    }
    let seen = Seen::parse(&keep).unwrap();
    let ctx = Context::system_default().unwrap();
    let shaders = app.join("shaders");
    let tmp = std::env::temp_dir().join(format!("nxkit-rt-keep-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let file = tmp.join("rt-0001.mtl4archive");
    // the build's archive: shards of the app, or one file (`NXKIT_LOOKUP_ARCHIVE`)
    let build = |runtime: Vec<PathBuf>, collect: bool| match std::env::var("NXKIT_LOOKUP_ARCHIVE") {
        Ok(f) => nxkit_metal::ArchiveConfig {
            load: Some(PathBuf::from(f)),
            runtime,
            collect,
            ..Default::default()
        },
        Err(_) => nxkit_metal::ArchiveConfig {
            shards: Some(app.join("pipelines")),
            runtime,
            collect,
            ..Default::default()
        },
    };
    let first = nxkit_metal::ArchiveConfig {
        exact_only: std::env::var_os("NXKIT_LOOKUP_EXACT_ONLY").is_some(),
        ..build(Vec::new(), true)
    };
    let p = Pipelines::new(&ctx, &first).unwrap();
    p.prewarm(&seen, 0, &shaders, None, None, None);
    let t = std::time::Instant::now();
    let written = p.cache.rotate_archive(&file);
    eprintln!(
        "capture: {:?}, {} bytes, {:.1} s",
        written.map_err(|e| e.to_string()),
        std::fs::metadata(&file).map_or(0, |m| m.len()),
        t.elapsed().as_secs_f64()
    );
    drop(p);
    let second = build(vec![file], false);
    let p = Pipelines::new(&ctx, &second).unwrap();
    p.prewarm(&seen, 0, &shaders, None, None, None);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn read_stage_fc_parses_flags_and_falls_back_from_pull_stem() {
    let tmp = std::env::temp_dir().join(format!("nxkit-prewarm-fc-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(
        tmp.join("abcd_b.json"),
        br#"{"gmem_flat_fc":true,"pool_nomark_fc":true,"no_border_fc":true,"no_bz_fc":true}"#,
    )
    .unwrap();
    let fc = read_stage_fc(&tmp, "abcd_bp");
    assert!(fc.gmem_flat && fc.pool_nomark && fc.no_border && fc.no_bz);
    assert_eq!(fc.gmem_flat(false), Some(false));
    assert_eq!(fc.pool_nomark(true), Some(true));
    assert_eq!(fc.no_border(), Some(true));
    let _ = std::fs::remove_dir_all(&tmp);
}
