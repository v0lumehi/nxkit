//! Recompile nxb's retained MSL with the device SDK. The Mac libraries supply only the expected entry-point names.
use crate::Result;
use nxb_pyjson::Value;
use nxb_shader::target::{BRACKET_DEPTH, IOS, TargetConv};
use nxb_tool::{Io, MetalTools, ProcessRegistry, Resolver};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const IPA: TargetConv = TargetConv {
    compile_flags: &[
        "-c",
        "-O2",
        "-mios-version-min=26.2",
        "-fmetal-math-mode=relaxed",
        "-fpreserve-invariance",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
    ..IOS
};

pub(super) struct Plan {
    sources: BTreeMap<String, PathBuf>,
    libs: BTreeMap<String, BTreeSet<String>>,
    side: BTreeMap<String, Vec<String>>,
    tables: Vec<PathBuf>,
}

fn functions(bytes: &[u8], device: bool) -> Result<BTreeSet<String>> {
    let lib = air_lib::parse(bytes)?;
    let header = lib.header;
    let expected = if device { (1, 0x82) } else { (0x8001, 0x81) };
    if (header.platform, header.os) != expected
        || header.lib_type != 0
        || device && header.os_version != (26, 2)
    {
        return Err("unexpected Metal platform, library type or deployment target".into());
    }
    let mut out = BTreeSet::new();
    for f in lib.functions {
        let name = std::str::from_utf8(f.name())?;
        if name.is_empty() || !out.insert(name.to_owned()) {
            return Err("empty or duplicate Metal entry point".into());
        }
    }
    Ok(out)
}

fn sha256(bytes: &[u8]) -> String {
    air_lib::sha256(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// The stamp format also appears in the Mac producer's reflection.
fn compiler_stamp(target: TargetConv, compiler: &str) -> String {
    sha256(format!("dmsh_mtlcache 2\0{}\0{compiler}", target.record()).as_bytes())
}

fn library_key(stamp: &str, source: &[u8]) -> String {
    format!("{stamp}-{}", sha256(source))
}

fn reflection(src: &Path, target: TargetConv, stamp: &str) -> Result<String> {
    let original = fs::read_to_string(src)?;
    let mut v = nxb_pyjson::parse(&original)?;
    if !matches!(v, Value::Object(_)) {
        return Err(format!("invalid shader reflection {}", src.display()).into());
    }
    // Auto-analysis emits plain reflection; title builds also record the compiler that made the library.
    if v.get("chain_metal").is_none() && v.get("chain_compiler").is_none() {
        return Ok(original);
    }
    if v.get("chain_metal").is_some() {
        v.set("chain_metal", Value::str(target.record()));
    }
    if v.get("chain_compiler").is_some() {
        v.set("chain_compiler", Value::str(stamp));
    }
    Ok(nxb_pyjson::dumps_indent(&v, 1))
}

impl Plan {
    pub(super) fn read(run: &Path) -> Result<Self> {
        let dir = run.join("shaders");
        let mut p = Plan {
            sources: BTreeMap::new(),
            libs: BTreeMap::new(),
            side: BTreeMap::new(),
            tables: Vec::new(),
        };
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or("invalid shader filename")?;
            match path.extension().and_then(|s| s.to_str()) {
                Some("metallib") => {
                    p.libs
                        .insert(stem.to_owned(), functions(&fs::read(&path)?, false)?);
                }
                Some("metal") => {
                    p.sources.insert(stem.to_string(), path);
                }
                Some("json" | "tsv" | "txt") => p.tables.push(path),
                _ => return Err(format!("unrecognized shader output {}", path.display()).into()),
            }
        }
        let kept = run.join("shader-src");
        if kept.is_dir() {
            for e in fs::read_dir(&kept)? {
                let path = e?.path();
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or("invalid MSL filename")?
                    .to_owned();
                if path.extension().is_none_or(|x| x != "metal")
                    || p.sources.insert(stem.to_owned(), path).is_some()
                {
                    return Err(format!("ambiguous retained source for {stem}").into());
                }
            }
        }
        if p.libs.is_empty() || dir.join("_b_partial.json").exists() {
            return Err("expected a complete NVN shader build".into());
        }
        let report = dir.join("_b_build.json");
        if report.is_file() || kept.is_dir() {
            p.check_report(&fs::read_to_string(report)?)?;
        }
        for stem in p.libs.keys() {
            let (key, suffix) = stem.rsplit_once('_').ok_or("invalid shader library name")?;
            if !suffix.starts_with('b')
                || !p.libs.contains_key(&format!("{key}_b"))
                || !dir.join(format!("{key}_b.json")).is_file()
            {
                return Err(format!("missing base library or reflection for {stem}").into());
            }
            if !p.sources.contains_key(stem)
                && !(suffix == "bx" && p.sources.contains_key(&format!("{key}_b")))
            {
                return Err(
                    format!("missing {stem}.metal; prepare this game with NXB_KEEP_MSL=1").into(),
                );
            }
        }
        for stem in p.libs.keys().filter(|s| s.ends_with("_b")) {
            let r = nxb_pyjson::parse(&fs::read_to_string(dir.join(format!("{stem}.json")))?)?;
            let entry = r
                .get("entry")
                .and_then(Value::as_str)
                .ok_or("missing reflected entry")?;
            if !p.libs[stem].contains(entry) {
                return Err(format!("{stem} is missing its reflected entry {entry}").into());
            }
            // nxb removes these fields when it omits a variant (build_finish::outputs).
            for (field, suffix) in [("fetch", 'f'), ("pull", 'p'), ("vin", 'v'), ("kpass", 'k')] {
                let variant = format!("{stem}{suffix}");
                if r.get(field).is_some() != p.libs.contains_key(&variant) {
                    return Err(format!("{variant} disagrees with the {field} reflection").into());
                }
            }
            let mut names = BTreeSet::new();
            for field in ["alpha", "logic"] {
                if let Some(group) = r.get(field) {
                    let entries = group
                        .get("entries")
                        .and_then(Value::as_list)
                        .ok_or_else(|| format!("invalid {field} reflection for {stem}"))?;
                    for name in entries {
                        names.insert(name.as_str().ok_or("invalid reflected entry")?.to_owned());
                    }
                }
            }
            let side = format!("{stem}x");
            if p.libs.get(&side).is_some_and(|lib| !names.is_subset(lib))
                || !names.is_empty() && !p.libs.contains_key(&side)
            {
                return Err(format!("{side} does not match the side entries in reflection").into());
            }
            if let Some(lib) = p.libs.get(&side)
                && !p.sources.contains_key(&side)
            {
                if &names != lib {
                    return Err(format!("split functions in {side} differ from reflection").into());
                }
                p.side.insert(stem.clone(), names.into_iter().collect());
            }
        }
        if let Some(s) = p.sources.keys().find(|s| !p.libs.contains_key(*s)) {
            return Err(format!("orphan MSL source {s}").into());
        }
        Ok(p)
    }

    // A title build reports every attempted key, including refused shaders with no output.
    // Auto-analysis has no report and keeps its MSL beside the libraries.
    fn check_report(&self, text: &str) -> Result<()> {
        let report = nxb_pyjson::parse(text)?;
        let mut reported = BTreeSet::new();
        for row in report.as_list().ok_or("invalid shader build report")? {
            let text = |field| {
                row.get(field)
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            };
            let key = text("key").ok_or("missing shader key")?;
            let status = text("st").ok_or("missing shader status")?;
            if !reported.insert(key) {
                return Err(format!("duplicate shader report for {key}").into());
            }
            let err = row
                .get("err")
                .and_then(Value::as_str)
                .ok_or("missing shader detail")?;
            // The same "translation failed" status also covers bad inputs and translator panics.
            let valid = match status {
                "ok" => err.is_empty(),
                "translation failed" => err == format!("{key}: the split did not find it"),
                "not ported" => err
                    .strip_prefix("unported: ")
                    .is_some_and(|reason| !reason.is_empty()),
                "mesh stage failed" => {
                    err == "shared memory of its own, or stage memory past Metal's limit"
                        || err == "the body has shared memory besides the stage memory"
                        || err.ends_with(" primitives exceed a Metal mesh")
                }
                _ => false,
            };
            if !valid {
                return Err(format!("cannot package shader {key}: {status}: {err}").into());
            }
            if (status == "ok") != self.libs.contains_key(&format!("{key}_b")) {
                return Err(format!(
                    "library for {key} disagrees with its shader report ({status})"
                )
                .into());
            }
        }
        for key in self.libs.keys().filter_map(|stem| stem.strip_suffix("_b")) {
            if !reported.contains(key) {
                return Err(format!("library {key}_b has no shader report").into());
            }
        }
        Ok(())
    }

    fn write_lib(&self, out: &Path, stem: &str, bytes: &[u8]) -> Result<()> {
        if self.libs.get(stem) != Some(&functions(bytes, true)?) {
            return Err(format!("device entry points differ for {stem}").into());
        }
        fs::write(out.join(format!("{stem}.metallib")), bytes)?;
        Ok(())
    }

    fn write_unit(&self, out: &Path, stem: &str, bytes: &[u8]) -> Result<()> {
        let side = format!("{stem}x");
        if let Some(names) = self.side.get(stem) {
            let (base, split) = nxb_shader::side::cut(bytes, names)?;
            self.write_lib(out, stem, &base)?;
            self.write_lib(out, &side, &split)
        } else {
            self.write_lib(out, stem, bytes)
        }
    }

    pub(super) fn build(&self, work: &Path, out: &Path) -> Result<()> {
        let target = IPA;
        let resolver = Resolver::from_env();
        let reg = Arc::new(ProcessRegistry::new());
        let tools = MetalTools::for_target(&resolver, target.target, work.to_owned(), reg.clone())?;
        let (version, build) = resolver.sdk_version(target.target, &reg)?;
        let compiler = tools.compiler_id(&version, &build)?;
        let stamp = compiler_stamp(target, &compiler);
        let pch = tools.build_pch(
            &target.pch_flags(),
            target.compile_flags,
            &nxb_shader::pch::header(),
            nxb_shader::pch::PROBE,
            work,
        )?;
        fs::create_dir(out)?;
        for (stem, src) in &self.sources {
            let text = fs::read(src)?;
            let cache = work.join(library_key(&stamp, &text));
            let bytes = if cache.is_file() {
                fs::read(cache)?
            } else {
                let air = tools
                    .compile(target.compile_flags, pch.as_deref(), &text, Io::Pipes)?
                    .0;
                let bytes = tools.link(&air, Io::Pipes)?.0;
                fs::write(&cache, &bytes)?;
                bytes
            };
            self.write_unit(out, stem, &bytes)?;
        }
        for path in &self.tables {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or("invalid metadata filename")?;
            let dst = out.join(path.file_name().ok_or("invalid metadata filename")?);
            if path.extension().is_some_and(|x| x == "json") && !stem.starts_with('_') {
                if !self.libs.contains_key(stem) {
                    return Err(format!("orphan shader reflection {stem}").into());
                }
                fs::write(dst, reflection(path, target, &stamp)?)?;
            } else {
                fs::copy(path, dst)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use air_lib::{Function, Header, Library};
    use nxb_shader::target::MAC;

    fn fixture(device: bool, names: &[&str]) -> Vec<u8> {
        let header = Header {
            platform: if device { 1 } else { 0x8001 },
            version: (2, 8),
            lib_type: 0,
            os: if device { 0x82 } else { 0x81 },
            os_version: if device { (26, 2) } else { (18, 0) },
        };
        let functions = names
            .iter()
            .map(|n| Function::new(n, 1, [2, 7, 3, 2], vec![0; 16]))
            .collect();
        air_lib::write(&Library {
            header,
            functions,
            extension: vec![],
        })
    }

    #[test]
    fn split_source_preserves_both_function_sets_and_device_identity() -> Result<()> {
        let root = std::env::temp_dir().join(format!("nxkit-ios-split-{}", std::process::id()));
        fs::create_dir(&root)?;
        let result = check_split(&root);
        fs::remove_dir_all(root)?;
        result
    }

    #[test]
    fn build_report_matches_emitted_base_libraries() {
        let p = Plan {
            libs: BTreeMap::from([("emitted_b".into(), BTreeSet::new())]),
            sources: BTreeMap::new(),
            side: BTreeMap::new(),
            tables: Vec::new(),
        };
        let ok = r#"{"key":"emitted","st":"ok","err":""}"#;
        let refused = r#"{"key":"absent","st":"translation failed","err":"absent: the split did not find it"}"#;
        assert!(p.check_report(&format!("[{ok},{refused}]")).is_ok());
        for row in [
            r#"{"key":"absent","st":"ok","err":""}"#,
            r#"{"key":"absent","st":"metal failed","err":"linker failed"}"#,
            r#"{"key":"absent","st":"internal error","err":"no result"}"#,
            r#"{"key":"absent","st":"other","err":"unsupported"}"#,
            r#"{"key":"absent","st":"translation failed","err":"panic in the Rust translator"}"#,
            r#"{"key":"absent","st":"mesh stage failed","err":"the stage memory of the job does not match its mesh_stage"}"#,
            r#"{"key":"absent","st":"translation failed"}"#,
            r#"{"key":"absent","err":"absent: the split did not find it"}"#,
            ok,
        ] {
            assert!(p.check_report(&format!("[{ok},{row}]")).is_err());
        }
        assert!(p.check_report(&format!("[{refused}]")).is_err());
        let bad_ok = ok.replace(r#""err":"""#, r#""err":"failed""#);
        assert!(p.check_report(&format!("[{bad_ok}]")).is_err());
        let limit = r#"{"key":"absent","st":"mesh stage failed","err":"shared memory of its own, or stage memory past Metal's limit"}"#;
        assert!(p.check_report(&format!("[{ok},{limit}]")).is_ok());
        let stale = refused.replace("absent", "emitted");
        assert!(p.check_report(&format!("[{stale}]")).is_err());
    }

    fn check_split(root: &Path) -> Result<()> {
        let input = root.join("shaders");
        let output = root.join("device");
        fs::create_dir(&input)?;
        fs::create_dir(&output)?;
        let src = b"fixture MSL";
        fs::write(input.join("test_b.metal"), src)?;
        fs::write(input.join("test_b.metallib"), fixture(false, &["main"]))?;
        fs::write(
            input.join("test_bx.metallib"),
            fixture(false, &["alpha", "logic"]),
        )?;
        let json = input.join("test_b.json");
        fs::write(
            &json,
            r#"{"stage":"ps","entry":"main","alpha":{"entries":["alpha"]},"logic":{"entries":["logic"]},"chain_metal":"old","chain_compiler":"old"}"#,
        )?;
        let p = Plan::read(root)?;
        let device = fixture(true, &["main", "alpha", "logic"]);
        let mut other = air_lib::parse(&device)?;
        for version in [(26, 1), (26, 3)] {
            other.header.os_version = version;
            assert!(functions(&air_lib::write(&other), true).is_err());
        }
        p.write_unit(&output, "test_b", &device)?;
        for s in ["test_b", "test_bx"] {
            assert_eq!(
                functions(&fs::read(output.join(format!("{s}.metallib")))?, true)?,
                p.libs[s]
            );
        }
        assert!(
            p.write_unit(
                &output,
                "test_b",
                &fixture(false, &["main", "alpha", "logic"])
            )
            .is_err()
        );
        assert!(
            p.write_unit(&output, "test_b", &fixture(true, &["main", "alpha"]))
                .is_err()
        );
        let compiler = "fixture compiler";
        let stamp = compiler_stamp(IPA, compiler);
        assert_eq!(
            stamp,
            "8d641da6fd222d318f464836501d1a1d1dde1382a66328a8296751f76b643902"
        );
        let refl = nxb_pyjson::parse(&reflection(&json, IPA, &stamp)?)?;
        assert_eq!(refl.get("stage"), Some(&Value::str("ps")));
        let record = IOS
            .record()
            .replace("-mios-version-min=18.0", "-mios-version-min=26.2");
        assert_eq!(refl.get("chain_metal"), Some(&Value::str(record)));
        let mut flags = IOS.compile_flags.to_vec();
        let minimum = flags
            .iter_mut()
            .find(|f| **f == "-mios-version-min=18.0")
            .unwrap();
        *minimum = "-mios-version-min=26.2";
        assert_eq!(flags, IPA.compile_flags);
        assert!(IPA.pch_flags().contains(&"-mios-version-min=26.2"));
        assert_eq!(refl.get("chain_compiler"), Some(&Value::str(&stamp)));
        let key = library_key(&stamp, src);
        assert_ne!(key, library_key(&stamp, b"other source"));
        for other in [IOS, MAC] {
            assert_ne!(key, library_key(&compiler_stamp(other, compiler), src));
        }
        let correct = fs::read_to_string(&json)?;
        for field in ["fetch", "pull", "vin", "kpass"] {
            let mut declared = nxb_pyjson::parse(&correct)?;
            declared.set(field, Value::obj([]));
            fs::write(&json, nxb_pyjson::dumps(&declared))?;
            assert!(Plan::read(root).is_err(), "{field} requires its library");
        }
        let generic = r#"{"stage":"ps", "entry":"main"}"#;
        fs::write(&json, generic)?;
        assert_eq!(reflection(&json, IPA, &stamp)?, generic);
        fs::write(&json, correct.replace("\"logic\"]", "\"other\"]"))?;
        assert!(Plan::read(root).is_err());
        fs::write(&json, correct)?;
        let kept = root.join("shader-src");
        fs::create_dir(&kept)?;
        fs::rename(input.join("test_b.metal"), kept.join("test_b.metal"))?;
        assert!(Plan::read(root).is_err(), "title builds include a report");
        fs::write(
            input.join("_b_build.json"),
            r#"[{"key":"test","st":"ok","err":""},{"key":"unused","st":"not ported","err":"unported: hs stage"}]"#,
        )?;
        Plan::read(root)?;
        fs::remove_file(kept.join("test_b.metal"))?;
        assert!(Plan::read(root).is_err());
        Ok(())
    }
}
