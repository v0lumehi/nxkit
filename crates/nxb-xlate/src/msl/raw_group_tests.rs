//! Groups of raw global word loads: one resolve of the range, then loads at the host address (`GlobalToStorage`).
#![cfg(test)]

use super::{Context, translate};
use crate::front::emit_test_util::AEXIT;
use crate::job::parse_jobs;

/// `S2R Rd, SR_TID.X`.
fn s2r_tid(rd: u64) -> (u64, u64) {
    (0x7919 | rd << 16, 0x000e_2600_0000_2100)
}

/// The instruction waits on every scoreboard (control bits 116..121).
fn waiting((lo, hi): (u64, u64)) -> (u64, u64) {
    (lo, hi | 0x3f << 52)
}

/// `LDG.E R6, [R5.64 + UR4]`: R5 the thread index, an address the translator traces to no storage buffer.
const LDG: (u64, u64) = (0x0000_0004_0506_7981, 0x000e_a200_081e_890f);
/// `STS.U32 [R9 * 16 + 8], R6`: the sink, R9 the thread index.
const STORE: (u64, u64) = (0x0000_0806_0900_8388, 0x000f_e800_0000_c800);

/// `LDG` of the word `offset` bytes past the base.
fn ldg(offset: u64) -> (u64, u64) {
    (LDG.0 | offset << 40, LDG.1)
}

/// The MSL of a kernel that loads the words at these offsets from one base, each kept by a store to shared memory.
fn msl(offsets: &[u64]) -> String {
    let job = parse_jobs(
        r#"[{"key": "r", "stage": "cs", "arch": "sm86", "local": [1, 1, 1], "shared": 4096}]"#,
    )
    .expect("job")
    .remove(0);
    let mut ops = vec![s2r_tid(9), s2r_tid(5)];
    for o in offsets {
        ops.push(ldg(*o));
        ops.push(STORE);
    }
    let mut code = Vec::new();
    for (lo, hi) in ops.into_iter().map(waiting).chain([AEXIT]) {
        code.extend(lo.to_le_bytes());
        code.extend(hi.to_le_bytes());
    }
    let t = translate(&job, &code, &Context::default()).expect("translate");
    t.libraries[0].msl.clone()
}

/// The helpers of a library: name, number of word arguments and body (including its `dm_gmem_miss` slow body if split).
fn helpers(m: &str) -> Vec<(String, usize, String)> {
    let mut v = Vec::new();
    let mut rest = m;
    for prefix in [
        "\nstatic inline __attribute__((always_inline)) int fn",
        "\ninline __attribute__((always_inline)) int fn",
        "\nstatic int fn",
        "\nint fn",
    ] {
        rest = m;
        while let Some(at) = rest.find(prefix) {
            let def = &rest[at + 1..];
            let fn_at = def.find("fn").expect("fn");
            let name: String = def[fn_at..]
                .chars()
                .take_while(|c| c.is_alphanumeric())
                .collect();
            let head_end = def.find(")\n").expect("parameters");
            let head = &def[fn_at..head_end];
            let args = head.matches("int a").count();
            let body_start = head_end + 2;
            let body = &def[body_start..def.find("\n}\n").expect("end")];
            let id = &name[2..];
            let miss_head = format!("dm_slow_fn{id}(");
            let full_body = if let Some(mat) = m.find(&miss_head) {
                let mdef = &m[mat..];
                let mend = mdef.find("\n}\n").expect("miss end");
                format!("{}\n{}", &mdef[..mend], body)
            } else {
                body.to_string()
            };
            v.push((name, args, full_body));
            rest = &def[body.len()..];
        }
    }
    let _ = rest;
    v
}

/// The number of calls of the helper in the kernel.
fn calls(m: &str, name: &str) -> usize {
    m.matches(&format!(" = {name}(")).count()
}

/// The helper with this many word arguments.
fn with_args(m: &str, args: usize) -> Option<(String, String)> {
    helpers(m)
        .into_iter()
        .find(|h| h.1 == args)
        .map(|h| (h.0, h.2))
}

#[test]
fn loads_near_one_base_share_one_resolve() {
    let m = msl(&[0, 4, 8]);
    let (range, range_body) = with_args(&m, 4).expect("the range helper");
    let (load, load_body) = with_args(&m, 5).expect("the load helper");
    assert_eq!(calls(&m, &range), 1, "{m}");
    assert_eq!(calls(&m, &load), 3, "{m}");
    // No access in main0 searches the table by itself: the helper of one word accesses (two arguments) is not called directly
    let main = &m[m.find("kernel void main0").expect("entry")..];
    assert!(
        with_args(&m, 2).is_none_or(|(n, _)| calls(main, &n) == 0),
        "{m}"
    );
    // The resolve takes the first byte and the span of the range: 0 and 12 bytes
    let call = m
        .lines()
        .find(|l| l.contains(&format!(" = {range}(")))
        .expect("the call");
    assert!(call.contains(&format!("{range}(")), "{call}");
    assert!(m.contains(" = 12;"), "the span of three words\n{m}");
    // The resolve checks the end of the range against the entry's end
    assert!(range_body.contains("- 1u)"), "{range_body}");
    // The resolve and the load helper share one last-entry memory array per invocation
    let words = m
        .lines()
        .filter(|l| l.starts_with("    uint lm") && l.ends_with(" = {};"))
        .count();
    assert_eq!(words, 1, "{m}");
    // The loads read a device pointer made of the address and the entry's delta
    assert!(
        load_body.contains("reinterpret_cast<const device uint*>"),
        "{load_body}"
    );
}

#[test]
fn a_range_no_entry_holds_falls_back_to_the_search_per_word() {
    let m = msl(&[0, 4, 8]);
    let (range, range_body) = with_args(&m, 4).expect("the range helper");
    let (_, load_body) = with_args(&m, 5).expect("the load helper");
    // The resolve answers 0 (no entry) unless the first and the last byte are both below the entry's end
    assert!(
        range_body.contains("? ") && range_body.contains(": 0;"),
        "{range_body}"
    );
    assert!(calls(&m, &range) == 1);
    // The load helper takes the resolved branch only for a chosen entry, and delegates to the 2-arg search helper otherwise
    let early = load_body.find("(a2 != 0)").expect("the entry test");
    let (slow_name, slow_body) = with_args(&m, 2).expect("the slow search helper");
    let fallback = load_body
        .find(&format!("{slow_name}("))
        .expect("the fallback call");
    assert!(early < fallback, "{load_body}");
    // The fast branch returns before the fallback starts
    let ret = load_body[early..].find("return ").expect("early return") + early;
    assert!(ret < fallback, "{load_body}");
    // The cold lookup helper contains the hint check and binary search, while the inline 2-arg helper checks the cache first
    assert!(
        slow_body.contains("dm_gmem_lookup("),
        "expected 2-arg helper to delegate misses to dm_gmem_lookup\n{slow_body}"
    );
    let lookup_at = m.find("dm_gmem_lookup(").expect("dm_gmem_lookup");
    let lookup_body = &m[lookup_at..m[lookup_at..].find("\n}\n").expect("lookup end") + lookup_at];
    let hint = lookup_body.find(">> 21ul").expect("the hint of lookup");
    let search = lookup_body.find(": 4096u;").expect("the search of lookup");
    assert!(hint < search, "{lookup_body}");
    assert!(lookup_body[search..].contains("while ("), "{lookup_body}");
}

#[test]
fn a_single_load_searches_the_table_as_before() {
    let m = msl(&[0]);
    assert!(with_args(&m, 4).is_none(), "{m}");
    assert!(with_args(&m, 5).is_none(), "{m}");
    let (name, _) = with_args(&m, 2).expect("the helper of one access");
    assert_eq!(calls(&m, &name), 1, "{m}");
}

#[test]
fn two_far_loads_are_not_one_group() {
    // 4 KiB apart: more than a group spans
    let m = msl(&[0, 4096]);
    assert!(with_args(&m, 4).is_none(), "{m}");
}

#[test]
fn the_group_takes_the_delta_from_the_resolve_without_a_table_read() {
    let m = msl(&[0, 4, 8]);
    let (range, _) = with_args(&m, 4).expect("the range helper");
    let (load, _) = with_args(&m, 5).expect("the load helper");
    let main = &m[m.find("kernel void main0").expect("entry")..];
    let call = main.find(&format!(" = {range}(")).expect("the resolve");
    let first_load = main.find(&format!(" = {load}(")).expect("the first load");
    let between = &main[call..first_load];
    // The two delta words of the range helper's array, and no word of the pool table
    assert!(
        between.contains("[5])") && between.contains("[6])"),
        "{between}"
    );
    assert!(!between.contains("._m0["), "{between}");
}

#[test]
fn contiguous_loads_without_intervening_store_vectorize_into_packed_uint4() {
    // `LDG.E.128 R10, [R5.64 + UR4]` (size=6 in bits 73..76): emits 4 contiguous word loads in one basic block,
    // which vectorize into a single `packed_uint4` raw load helper.
    let job = parse_jobs(
        r#"[{"key": "rv", "stage": "cs", "arch": "sm86", "local": [1, 1, 1], "shared": 4096}]"#,
    )
    .expect("job")
    .remove(0);
    let ldg128 = (
        (LDG.0 & !(0xff << 16)) | (10 << 16),
        (LDG.1 & !(0x7 << 9)) | (6 << 9),
    );
    let sts_rs = |rs: u64, off: u64| {
        (
            (STORE.0 & !(0xff << 32) & !(0xff << 40)) | (rs << 32) | (off << 40),
            STORE.1,
        )
    };
    let ops = [
        s2r_tid(9),
        s2r_tid(5),
        ldg128,
        sts_rs(10, 0),
        sts_rs(11, 4),
        sts_rs(12, 8),
        sts_rs(13, 12),
    ];
    let mut code = Vec::new();
    for (lo, hi) in ops.into_iter().map(waiting).chain([AEXIT]) {
        code.extend(lo.to_le_bytes());
        code.extend(hi.to_le_bytes());
    }
    let m = translate(&job, &code, &Context::default())
        .expect("translate")
        .libraries[0]
        .msl
        .clone();
    assert!(
        m.contains("*reinterpret_cast<const device packed_uint4*>(dm_a + dm_d);"),
        "expected packed_uint4 vectorized raw load\n{m}"
    );
    assert!(
        m.contains("inline __attribute__((always_inline)) void fn"),
        "expected always_inline on LoadMultiRawVec4\n{m}"
    );
    assert!(
        m.contains("static uint4 dm_lraw_slow"),
        "expected cold dm_lraw_slow helper\n{m}"
    );
    assert!(
        m.contains("(int a0, int a1, int a2, int a3, int a4, thread int& a5,"),
        "expected by-value in_arguments on LoadMultiRawVec4\n{m}"
    );
    assert!(
        with_args(&m, 5).is_none(),
        "expected no scalar 5-arg helper when all 4 loads vectorized\n{m}"
    );
}

#[test]
fn gmem_flat_function_constant_and_reflection_are_emitted_only_with_gmem_map() {
    let job = parse_jobs(
        r#"[{"key": "r", "stage": "cs", "arch": "sm86", "local": [1, 1, 1], "shared": 4096}]"#,
    )
    .expect("job")
    .remove(0);
    let mut code = Vec::new();
    for (lo, hi) in [s2r_tid(9), s2r_tid(5), ldg(0), ldg(4), ldg(8), STORE]
        .into_iter()
        .map(waiting)
        .chain([AEXIT])
    {
        code.extend(lo.to_le_bytes());
        code.extend(hi.to_le_bytes());
    }
    let tr = translate(&job, &code, &Context::default()).expect("translate");
    let lib = &tr.libraries[0];
    let m = &lib.msl;
    assert!(
        m.contains("constant bool dm_gmem_flat [[function_constant(240)]];"),
        "{m}"
    );
    assert!(m.contains("if (dm_gmem_flat)"), "{m}");
    assert!(m.contains("._m0[8]"), "{m}");
    assert!(m.contains("._m0[12]"), "{m}");
    let refl = lib.reflection.as_ref().expect("refl");
    assert_eq!(
        refl.extra
            .iter()
            .find(|(k, _)| k == "gmem_flat_fc")
            .map(|(_, v)| v),
        Some(&nxb_pyjson::Value::Bool(true))
    );

    // Shader without untraced global memory omits `dm_gmem_flat` and `"gmem_flat_fc"`.
    let mut clean_code = Vec::new();
    for (lo, hi) in [s2r_tid(9), STORE].into_iter().map(waiting).chain([AEXIT]) {
        clean_code.extend(lo.to_le_bytes());
        clean_code.extend(hi.to_le_bytes());
    }
    let clean_tr = translate(&job, &clean_code, &Context::default()).expect("translate clean");
    let clean_lib = &clean_tr.libraries[0];
    assert!(!clean_lib.msl.contains("dm_gmem_flat"), "{}", clean_lib.msl);
    assert!(
        !clean_lib
            .reflection
            .as_ref()
            .expect("refl")
            .extra
            .iter()
            .any(|(k, _)| k == "gmem_flat_fc")
    );
}

#[test]
fn heavy_raw_calls_drop_always_inline_and_mark_slow_noinline_with_constant_map() {
    let job = parse_jobs(
        r#"[{"key": "rh", "stage": "cs", "arch": "sm86", "local": [1, 1, 1], "shared": 4096}]"#,
    )
    .expect("job")
    .remove(0);
    let ldg128 = (
        (LDG.0 & !(0xff << 16)) | (10 << 16),
        (LDG.1 & !(0x7 << 9)) | (6 << 9),
    );
    let sts_rs = |rs: u64, off: u64| {
        (
            (STORE.0 & !(0xff << 32) & !(0xff << 40)) | (rs << 32) | (off << 40),
            STORE.1,
        )
    };
    let mut ops = vec![s2r_tid(9), s2r_tid(5)];
    for k in 0..16u64 {
        let base = k * 16;
        let ldg_k = ((ldg128.0 & !(0xff << 40)) | (base << 40), ldg128.1);
        ops.extend([
            ldg_k,
            sts_rs(10, base),
            sts_rs(11, base + 4),
            sts_rs(12, base + 8),
            sts_rs(13, base + 12),
        ]);
    }
    let mut code = Vec::new();
    for (lo, hi) in ops.into_iter().map(waiting).chain([AEXIT]) {
        code.extend(lo.to_le_bytes());
        code.extend(hi.to_le_bytes());
    }
    let m = translate(&job, &code, &Context::default())
        .expect("translate")
        .libraries[0]
        .msl
        .clone();
    assert!(
        m.contains("constant cp_s0_block* cp_s0"),
        "expected constant address space on read-only gmem_map\n{m}"
    );
    assert!(
        m.contains("static void fn")
            && !m.contains("inline __attribute__((always_inline)) void fn"),
        "expected >=16 calls to drop always_inline on LoadMultiRawVec4\n{m}"
    );
    assert!(
        m.contains("__attribute__((noinline)) static uint4 dm_lraw_slow"),
        "expected >=16 calls to mark slow fallback noinline\n{m}"
    );
    assert!(
        m.contains("__attribute__((noinline)) static dm_gmem_slot dm_gmem_lookup")
            && m.contains("static int fn")
            && !m.contains("inline __attribute__((always_inline)) int fn"),
        "expected shared noinline dm_gmem_lookup and static cached gmem helpers under heavy calls\n{m}"
    );
}

#[test]
fn single_load_multi_raw_splits_slow_path_and_inlines_wrapper() {
    let m = msl(&[0]);
    assert!(
        m.contains("__attribute__((noinline)) static dm_gmem_slot dm_gmem_lookup")
            && m.contains("inline __attribute__((always_inline)) int fn"),
        "expected 2-arg LoadMultiRaw with gmem_map to inline cache check and delegate misses to noinline dm_gmem_lookup\n{m}"
    );
}
