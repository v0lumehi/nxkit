//! A synthetic NRO module bound, looked up, unloaded and bound again in real reserved memory (R76).

use super::*;
use crate::bind::Services;
use crate::guestsym;
use crate::json;
use crate::module::parse;
use crate::sys;

const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_JMPREL: u64 = 23;
const DT_PLTRELSZ: u64 = 2;
const DT_SYMTAB: u64 = 6;
const DT_STRTAB: u64 = 5;
const DT_INIT: u64 = 12;
const DT_FINI: u64 = 13;
const R_GLOB_DAT: u64 = 1025;
const R_JUMP_SLOT: u64 = 1026;
const R_RELATIVE: u64 = 1027;

/// The module's size in memory: text 0 to 0x8000 (r-x), data 0x8000 to 0x10000 (rw-: data 0x2000, bss 0x1000, key
/// page at 0xc000).
const SPAN: u64 = 0x10000;
/// Where the ExeFS slot that waits for the NRO lies, after the module.
const EXEFS_SLOT: u64 = SPAN + 0x100;

fn put(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// The image file: `MOD0` at 0x100, the dynamic section at 0x200, the relocations at 0x400 and 0x500, the symbols at
/// 0x700, the names at 0x800, `DT_INIT` at 0x1000, `DT_FINI` at 0x1100, the slots at 0x8000 and a marker at 0x8018.
fn image() -> Vec<u8> {
    let mut b = vec![0u8; 0xc000];
    b[0x10..0x14].copy_from_slice(b"NRO0");
    put32(&mut b, 4, 0x100);
    b[0x100..0x104].copy_from_slice(b"MOD0");
    put32(&mut b, 0x104, 0x100);
    let dynamic = [
        (DT_RELA, 0x400u64),
        (DT_RELASZ, 2 * 24),
        (DT_JMPREL, 0x500),
        (DT_PLTRELSZ, 24),
        (DT_SYMTAB, 0x700),
        (DT_STRTAB, 0x800),
        (DT_INIT, 0x1000),
        (DT_FINI, 0x1100),
    ];
    for (i, (t, v)) in dynamic.iter().enumerate() {
        put(&mut b, 0x200 + 16 * i, *t);
        put(&mut b, 0x208 + 16 * i, *v);
    }
    // symbol 1: own_export, defined global; symbol 2: imp_func, undefined global
    let names = b"\0own_export\0imp_func\0";
    b[0x800..0x800 + names.len()].copy_from_slice(names);
    put32(&mut b, 0x700 + 24, 1);
    b[0x700 + 24 + 4] = 0x12;
    b[0x700 + 24 + 6] = 1;
    put(&mut b, 0x700 + 24 + 8, 0x2000);
    put32(&mut b, 0x700 + 48, 12);
    b[0x700 + 48 + 4] = 0x12;
    // RELATIVE at 0x8000, GLOB_DAT of own_export at 0x8008, JUMP_SLOT of imp_func at 0x8010
    put(&mut b, 0x400, 0x8000);
    put(&mut b, 0x408, R_RELATIVE);
    put(&mut b, 0x410, 0x3000);
    put(&mut b, 0x418, 0x8008);
    put(&mut b, 0x420, (1 << 32) | R_GLOB_DAT);
    put(&mut b, 0x500, 0x8010);
    put(&mut b, 0x508, (2 << 32) | R_JUMP_SLOT);
    put(&mut b, 0x8018, 0xab);
    b
}

fn module(base: u64, image: &str) -> Module {
    let src = format!(
        r#"{{"name": "nro0", "base": "{base:#x}", "size": "0x10000", "low": 0, "span": "0x10000",
        "text": {{"offset": 0, "size": 16384}}, "rodata": {{"offset": 16384, "size": 16384}},
        "data": {{"offset": 32768, "size": 8192}}, "bss_size": 4096, "image": "{image}", "imports": "i.json",
        "exports": "e.json", "build_id": "00", "fixups": "f.tsv", "key_page": 49152, "gates": "g.tsv",
        "patch": {{"offset": 0, "size": 0}}, "nro": "{}", "nro_path": "/plugin.nro",
        "segments": [
          {{"name": "__NX_NRO0_TEXT", "offset": 0, "size": 32768, "file_offset": 0, "file_size": 32768, "prot": "r-x"}},
          {{"name": "__NX_NRO0_DATA", "offset": 32768, "size": 32768, "file_offset": 32768, "file_size": 16384, "prot": "rw-"}}]}}"#,
        "11".repeat(32)
    );
    parse(&json::parse(&src).unwrap(), 0).unwrap()
}

#[test]
fn an_nro_is_bound_by_its_hash_unloaded_and_bound_again() {
    let res: &'static Reservation = Box::leak(Box::new(
        sys::reserve_where(&[0], SPAN + 0x4000, |_| true).unwrap(),
    ));
    let base = res.base();
    let dir = std::env::temp_dir().join(format!("nxkit-nro-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("nro0.bin");
    std::fs::write(&file, image()).unwrap();
    let m = module(base, &file.display().to_string());
    m.check().unwrap();
    // `main` imports imp_func and waits for nro_func; the NRO exports own_export and nro_func
    guestsym::set([("imp_func".to_string(), 0x1234u64)].into_iter().collect());
    install(Setup {
        res,
        services: Services::none(),
        optional: vec![],
        nros: vec![Unloaded {
            module: m,
            image: file.clone(),
            imports: vec![Import {
                name: "imp_func".into(),
                slot: 0x8010,
                addend: 0,
                weak: false,
            }],
            exports: vec![
                Slot {
                    name: "own_export".into(),
                    slot: 0x2000,
                },
                Slot {
                    name: "nro_func".into(),
                    slot: 0x2100,
                },
            ],
        }],
        pending: vec![Pending {
            addr: base + EXEFS_SLOT,
            name: "nro_func".into(),
            addend: 8,
        }],
        exefs: guestsym::find_exefs,
    });
    let hash = [0x11u8; 32];
    assert!(matches!(load(&[0x22; 32]), Err(LoadError::Unknown)));
    assert_eq!(find_export("nro_func"), None);

    let l = load(&hash).unwrap();
    assert_eq!(
        l,
        Loaded {
            token: 1,
            init: Some(base + 0x1000)
        }
    );
    let at = |o: u64| res.read_u64(base + o).unwrap();
    assert_eq!(at(0x8000), base + 0x3000, "the relative relocation");
    assert_eq!(at(0x8008), base + 0x2000, "the own definition");
    assert_eq!(at(0x8010), 0x1234, "the import from an ExeFS module");
    assert_eq!(at(0x8018), 0xab, "the data of the file");
    assert_eq!(
        at(EXEFS_SLOT),
        base + 0x2108,
        "the pending slot with its addend"
    );
    assert_eq!(symbol(1, "nro_func"), Some(base + 0x2100));
    assert_eq!(symbol(1, "imp_func"), None);
    assert_eq!(guestsym::find("own_export"), Some(base + 0x2000));
    assert_eq!(fini(1), Some(base + 0x1100));
    assert!(matches!(load(&hash), Err(LoadError::Twice(p)) if p == "/plugin.nro"));

    // the game changes its data and bss, then unloads
    res.write_u64(base + 0x8018, 0xcd).unwrap();
    res.write_u64(base + 0xa000, 0xee).unwrap();
    unload(1).unwrap();
    assert_eq!(at(EXEFS_SLOT), 0, "the pending slot is empty again");
    assert_eq!(symbol(1, "nro_func"), None);
    assert_eq!(fini(1), None);
    assert_eq!(guestsym::find("own_export"), None);

    // a second load starts from the file again
    assert_eq!(load(&hash).unwrap().token, 1);
    assert_eq!(at(0x8018), 0xab);
    assert_eq!(at(0xa000), 0, "the bss is zero");
    assert_eq!(at(EXEFS_SLOT), base + 0x2108);
    unload(1).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
