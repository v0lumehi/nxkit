//! Vectorized MSL bodies for `LoadMultiRawVec{2,3,4}` (`opt/gts/group.rs`).
//!
//! When `LoadMultiRawRange` proved the entire 2..=4 word run resides in one pool entry (`a2 != 0`), emits a single
//! 64/96/128-bit `packed_uintN` device load (`airc`-compatible) instead of 2..=4 scalar loads, branches, and 64-bit
//! additions. Falls back to the shared 2-arg `LoadMultiRaw` helper when `a2 == 0`.

use super::abi::{self, Kind};
use super::args::{Res, SET_NAME};
use super::emit::{Em, R};
use crate::structured::StructInfo;
use std::fmt::Write;

/// Finds the `Kind::GmemMap` member name in `res.bindings`, if the shader accesses untraced global memory.
fn gmem_map_member(res: &Res) -> Option<&str> {
    res.bindings
        .iter()
        .find(|b| b.kind == Kind::GmemMap)
        .map(|b| b.msl_name.as_str())
}

/// Finds the `Kind::GmemLog` member name in `res.bindings`, if the shader writes untraced global memory.
fn gmem_log_member(res: &Res) -> Option<&str> {
    res.bindings
        .iter()
        .find(|b| b.kind == Kind::GmemLog)
        .map(|b| b.msl_name.as_str())
}

/// True when the shader binds `gmem_map` and can specialize on `dm_gmem_flat`.
pub(super) fn has_gmem_map(res: &Res) -> bool {
    gmem_map_member(res).is_some()
}

/// Function-constant declaration emitted after the descriptor-set struct when `gmem_map` is present.
pub(super) fn fc_decl(res: &Res) -> String {
    if has_gmem_map(res) {
        format!(
            "constant bool dm_gmem_flat [[function_constant({})]];\n",
            abi::GMEM_FLAT_FC
        )
    } else {
        String::new()
    }
}

fn map_u64_expr(map: &str, lo_word: usize) -> String {
    let arr = format!("(*{SET_NAME}.{map})._m0");
    format!(
        "as_type<ulong>(uint2({arr}[{lo_word}], {arr}[{}]))",
        lo_word + 1
    )
}

fn flat_log_stmt(log: Option<&str>) -> String {
    let Some(log) = log else {
        return String::new();
    };
    let word0 = format!("(*{SET_NAME}.{log})._m0[0]");
    format!(
        "        if (({word0} & 2u) == 0u) atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(&{word0}), 2u, memory_order_relaxed);\n"
    )
}

#[derive(Clone, Copy)]
enum RawKind {
    Vec(usize, usize),
    FastScalar(usize),
    SlowScalar,
    Range,
}

/// Parses `LoadMultiRawVec2`/`3`/`4` into its lane count `2..=4`.
fn parse_vec(name: &str) -> Option<usize> {
    match name {
        "LoadMultiRawVec2" => Some(2),
        "LoadMultiRawVec3" => Some(3),
        "LoadMultiRawVec4" => Some(4),
        _ => None,
    }
}

fn find_slow_scalar(info: &StructInfo) -> Option<usize> {
    info.functions
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, hf)| {
            hf.name == "LoadMultiRaw" && hf.in_arguments.len() == 2 && hf.out_arguments.is_empty()
        })
        .map(|(idx, _)| idx)
}

fn classify(info: &StructInfo, i: usize) -> Option<RawKind> {
    if i == 0 {
        return None;
    }
    let f = info.functions.get(i)?;
    if let Some(len) = parse_vec(&f.name) {
        if f.in_arguments.len() == 5 && f.out_arguments.len() == len {
            return Some(RawKind::Vec(len, find_slow_scalar(info)?));
        }
        return None;
    }
    if matches!(
        f.name.as_str(),
        "LoadMultiRaw"
            | "LoadS8MultiRaw"
            | "LoadU8MultiRaw"
            | "LoadS16MultiRaw"
            | "LoadU16MultiRaw"
    ) && f.out_arguments.is_empty()
    {
        return match f.in_arguments.len() {
            5 if f.name == "LoadMultiRaw" => Some(RawKind::FastScalar(find_slow_scalar(info)?)),
            2 => Some(RawKind::SlowScalar),
            _ => None,
        };
    }
    if f.name == "LoadMultiRawRange" && f.in_arguments.len() == 4 && f.out_arguments.is_empty() {
        return Some(RawKind::Range);
    }
    None
}

fn shared_decls_and_args(em: &Em<'_>) -> (String, String) {
    if em.shared.params.is_empty() {
        (String::new(), String::new())
    } else {
        let decls: Vec<&str> = em.shared.params.iter().map(|(d, _)| d.as_str()).collect();
        let names: Vec<&str> = em.shared.params.iter().map(|(_, a)| a.as_str()).collect();
        (
            format!(", {}", decls.join(", ")),
            format!(", {}", names.join(", ")),
        )
    }
}

/// True when function `i` is a `LoadMultiRaw*` helper whose `in_arguments` can be passed by value.
pub(super) fn by_value_inputs(info: &StructInfo, i: usize) -> bool {
    classify(info, i).is_some()
}

const HEAVY_CALL_THRESHOLD: usize = 16;

/// True when the program calls `LoadMultiRawVec*` / fast scalar helpers at least [`HEAVY_CALL_THRESHOLD`] times.
fn heavy_raw_calls(em: &Em<'_>) -> bool {
    let mut calls = 0usize;
    crate::structured::walk::for_each_node(em.info, &mut |_, k| {
        if let crate::structured::ast::Kind::Operation(o) = k
            && o.inst == crate::ir::Inst::Call
            && let Some(crate::structured::ast::Kind::Operand {
                ty: crate::ir::OperandType::Constant,
                value,
                ..
            }) = o.sources.first().map(|&a| em.info.ast.kind(a))
            && usize::try_from(*value).ok().is_some_and(|id| {
                matches!(
                    classify(em.info, id),
                    Some(RawKind::Vec(..) | RawKind::FastScalar(..))
                )
            })
        {
            calls += 1;
        }
    });
    calls >= HEAVY_CALL_THRESHOLD
}

/// Explicit inlining policy for raw gmem helpers (`Some(true)` forces `always_inline`, `Some(false)` suppresses it, `None` defers).
pub(super) fn inline_policy(em: &Em<'_>, i: usize) -> Option<bool> {
    let kind = classify(em.info, i);
    if has_gmem_map(em.res) {
        if heavy_raw_calls(em) {
            return kind.map(|k| matches!(k, RawKind::FastScalar(..)));
        }
        if kind.is_some() || flat_prefix(em, i).is_some() {
            return Some(true);
        }
        return None;
    }
    match kind {
        Some(RawKind::Vec(..) | RawKind::FastScalar(..)) => Some(!heavy_raw_calls(em)),
        _ => None,
    }
}

fn uses_gmem_cache(em: &Em<'_>, i: usize) -> bool {
    super::gmem_cache::gmem_map_info(em.res).is_some()
        && matches!(
            classify(em.info, i),
            Some(RawKind::Range | RawKind::SlowScalar)
        )
        && super::gmem_cache::find_cache_lm(em, i).is_some()
}

/// Emits shared `dm_gmem_slot` + `dm_gmem_lookup` once when any cached `Range`, 2-arg `Load*`, or `Vec*` helper runs.
pub(super) fn lookup_helper_def(em: &Em<'_>, order: &[usize]) -> Option<String> {
    let (_, qual) = super::gmem_cache::gmem_map_info(em.res)?;
    order
        .iter()
        .any(|&i| uses_gmem_cache(em, i) || matches!(classify(em.info, i), Some(RawKind::Vec(..))))
        .then(|| super::gmem_cache::emit_lookup_helper(qual))
}

/// Returns the 2-arg `LoadMultiRaw` callee index needed before helper `i` in topological order.
pub(super) fn slow_callee(em: &Em<'_>, i: usize) -> Option<usize> {
    if super::gmem_cache::gmem_map_info(em.res).is_some()
        && matches!(classify(em.info, i), Some(RawKind::Vec(..)))
    {
        return None;
    }
    match classify(em.info, i) {
        Some(RawKind::Vec(_, slow) | RawKind::FastScalar(slow)) => Some(slow),
        _ => None,
    }
}

/// Splits a helper with a `dm_gmem_flat` fast prefix into a `noinline` cold `dm_slow_fn{i}` plus an inline fast wrapper.
pub(super) fn split_flat_helper(em: &Em<'_>, i: usize, body: &str) -> R<Option<String>> {
    if uses_gmem_cache(em, i) {
        return Ok(None);
    }
    let Some(flat) = flat_prefix(em, i) else {
        return Ok(None);
    };
    let Some(slow_body) = body.strip_prefix(&flat) else {
        return Ok(None);
    };
    let f = em.info.functions.get(i).ok_or("unknown function")?;
    let by_val = by_value_inputs(em.info, i);
    let mut params = Vec::with_capacity(f.in_arguments.len() + em.shared.params.len());
    let mut args = Vec::with_capacity(f.in_arguments.len() + em.shared.params.len());
    for (n, t) in f.in_arguments.iter().enumerate() {
        let ty = super::types::msl_type(*t)?;
        params.push(if by_val {
            format!("{ty} a{n}")
        } else {
            format!("thread {ty}& a{n}")
        });
        args.push(format!("a{n}"));
    }
    for (decl, name) in &em.shared.params {
        params.push(decl.clone());
        args.push(name.clone());
    }
    let ret = super::types::msl_type(f.return_type)?;
    let ret_kw = if f.return_type == crate::ir::agg::AggType::VOID {
        ""
    } else {
        "return "
    };
    let sig = em.signature(i)?;
    let mut out = String::with_capacity(body.len() + 256);
    let _ = write!(
        out,
        "__attribute__((noinline)) static {ret} dm_slow_fn{i}({})\n{{\n{slow_body}}}\n{sig}\n{{\n{flat}    {ret_kw}dm_slow_fn{i}({});\n}}\n",
        params.join(", "),
        args.join(", "),
    );
    Ok(Some(out))
}

/// Emits the slow fallback helper for `LoadMultiRawVec{2,3,4}` helper `i`.
pub(super) fn slow_fallback_def(em: &Em<'_>, i: usize) -> Option<String> {
    let Some(RawKind::Vec(len, slow_idx)) = classify(em.info, i) else {
        return None;
    };
    let prefix = if heavy_raw_calls(em) || has_gmem_map(em.res) {
        "__attribute__((noinline)) "
    } else {
        ""
    };
    if let Some((_, qual)) = super::gmem_cache::gmem_map_info(em.res) {
        return Some(super::gmem_cache::vec_slow_def(i, len, prefix, qual));
    }
    let (shared_decls, shared_args) = shared_decls_and_args(em);
    let mut s = String::new();
    let _ = writeln!(
        s,
        "{prefix}static uint{len} dm_lraw_slow{i}(ulong dm_a{shared_decls})"
    );
    let _ = writeln!(s, "{{");
    let mut rets = Vec::with_capacity(len);
    for lane in 0..len {
        if lane == 0 {
            let _ = writeln!(s, "    int dm_lo0 = as_type<int>(uint(dm_a));");
            let _ = writeln!(s, "    int dm_hi0 = as_type<int>(uint(dm_a >> 32u));");
        } else {
            let _ = writeln!(s, "    ulong dm_a{lane} = dm_a + ulong({}u);", lane * 4);
            let _ = writeln!(s, "    int dm_lo{lane} = as_type<int>(uint(dm_a{lane}));");
            let _ = writeln!(
                s,
                "    int dm_hi{lane} = as_type<int>(uint(dm_a{lane} >> 32u));"
            );
        }
        let _ = writeln!(
            s,
            "    uint dm_r{lane} = as_type<uint>(fn{slow_idx}(dm_lo{lane}, dm_hi{lane}{shared_args}));"
        );
        rets.push(format!("dm_r{lane}"));
    }
    let _ = writeln!(s, "    return uint{len}({});", rets.join(", "));
    let _ = writeln!(s, "}}");
    Some(s)
}

fn delta_expr(em: &Em<'_>) -> String {
    let args_delta = "as_type<ulong>(uint2(as_type<uint>(a3), as_type<uint>(a4)))";
    match gmem_map_member(em.res) {
        Some(map) => format!("dm_gmem_flat ? {} : {args_delta}", map_u64_expr(map, 12)),
        None => args_delta.to_string(),
    }
}

/// The MSL body of function `i` when it is a `LoadMultiRawVec{2,3,4}` or 5-arg `LoadMultiRaw` helper.
pub(super) fn body(em: &Em<'_>, i: usize) -> R<Option<String>> {
    let f = &em.info.functions[i];
    if parse_vec(&f.name).is_some()
        && let Some(len) = parse_vec(&f.name)
        && (f.in_arguments.len() != 5 || f.out_arguments.len() != len)
    {
        return Err(format!("unported: {} with unexpected parameters", f.name));
    }
    let d_expr = delta_expr(em);
    match classify(em.info, i) {
        Some(RawKind::Vec(len, _)) => {
            let (_, shared_args) = shared_decls_and_args(em);
            let lanes = ["x", "y", "z", "w"];
            let mut s = String::new();
            let _ = writeln!(
                s,
                "    ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(s, "    if (a2 != 0)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(s, "        ulong dm_d = {d_expr};");
            let _ = writeln!(
                s,
                "        packed_uint{len} dm_v = *reinterpret_cast<const device packed_uint{len}*>(dm_a + dm_d);"
            );
            for (lane, comp) in lanes.iter().enumerate().take(len) {
                let _ = writeln!(s, "        a{} = as_type<int>(dm_v.{comp});", 5 + lane);
            }
            let _ = writeln!(s, "        return;");
            let _ = writeln!(s, "    }}");
            let call = if let Some((map, _)) = super::gmem_cache::gmem_map_info(em.res) {
                format!("dm_lraw_slow{i}(dm_a, &(*{SET_NAME}.{map})._m0[0])")
            } else {
                format!("dm_lraw_slow{i}(dm_a{shared_args})")
            };
            let _ = writeln!(s, "    uint{len} dm_s = {call};");
            for (lane, comp) in lanes.iter().enumerate().take(len) {
                let _ = writeln!(s, "    a{} = as_type<int>(dm_s.{comp});", 5 + lane);
            }
            Ok(Some(s))
        }
        Some(RawKind::FastScalar(slow_idx)) => {
            let (_, shared_args) = shared_decls_and_args(em);
            let mut s = String::new();
            let _ = writeln!(
                s,
                "    ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(s, "    if (a2 != 0)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(s, "        ulong dm_d = {d_expr};");
            let _ = writeln!(
                s,
                "        return as_type<int>(*reinterpret_cast<const device uint*>(dm_a + dm_d));"
            );
            let _ = writeln!(s, "    }}");
            let _ = writeln!(s, "    return fn{slow_idx}(a0, a1{shared_args});");
            Ok(Some(s))
        }
        Some(RawKind::Range) => {
            if let Some((map, _)) = super::gmem_cache::gmem_map_info(em.res)
                && let Some(lm) = super::gmem_cache::find_cache_lm(em, i)
            {
                return Ok(Some(super::gmem_cache::range_body(map, &lm)));
            }
            Ok(None)
        }
        Some(RawKind::SlowScalar) => {
            if let Some((map, _)) = super::gmem_cache::gmem_map_info(em.res)
                && let Some(lm) = super::gmem_cache::find_cache_lm(em, i)
            {
                return Ok(Some(super::gmem_cache::load2_body(&f.name, map, &lm)));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Optional `if (dm_gmem_flat)` fast-path prefix prepended to raw global memory helpers (`opt/gts_raw.rs`).
pub(super) fn flat_prefix(em: &Em<'_>, i: usize) -> Option<String> {
    if i == 0 {
        return None;
    }
    let map = gmem_map_member(em.res)?;
    let f = em.info.functions.get(i)?;
    if !f.out_arguments.is_empty() {
        return None;
    }
    let lo = map_u64_expr(map, 8);
    let hi = map_u64_expr(map, 10);
    let d = map_u64_expr(map, 12);
    let log = flat_log_stmt(gmem_log_member(em.res));
    let mut s = String::new();
    match (f.name.as_str(), f.in_arguments.len()) {
        ("LoadMultiRawRange", 4) => {
            let _ = writeln!(s, "    if (dm_gmem_flat)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(
                s,
                "        ulong dm_base = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(
                s,
                "        ulong dm_start = dm_base + ulong(as_type<uint>(a2));"
            );
            let _ = writeln!(
                s,
                "        ulong dm_last = dm_start + ulong(as_type<uint>(a3)) - 1ul;"
            );
            let _ = writeln!(s, "        ulong dm_lo = {lo};");
            let _ = writeln!(s, "        ulong dm_hi = {hi};");
            let _ = writeln!(
                s,
                "        return (dm_start >= dm_lo && dm_start < dm_hi && dm_last < dm_hi) ? 1 : 0;"
            );
            let _ = writeln!(s, "    }}");
            Some(s)
        }
        (
            "LoadMultiRaw" | "LoadS8MultiRaw" | "LoadU8MultiRaw" | "LoadS16MultiRaw"
            | "LoadU16MultiRaw",
            2,
        ) => {
            let _ = writeln!(s, "    if (dm_gmem_flat)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(
                s,
                "        ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(s, "        ulong dm_lo = {lo};");
            let _ = writeln!(s, "        ulong dm_hi = {hi};");
            let _ = writeln!(s, "        if (dm_a < dm_lo || dm_a >= dm_hi) return 0;");
            let _ = writeln!(s, "        ulong dm_d = {d};");
            match f.name.as_str() {
                "LoadMultiRaw" => {
                    let _ = writeln!(
                        s,
                        "        return as_type<int>(*reinterpret_cast<const device uint*>(dm_a + dm_d));"
                    );
                }
                small => {
                    let _ = writeln!(
                        s,
                        "        uint dm_v = *reinterpret_cast<const device uint*>((dm_a & ~3ul) + dm_d);"
                    );
                    let _ = writeln!(s, "        uint dm_bo = (uint(dm_a) & 3u) * 8u;");
                    let ret = match small {
                        "LoadU8MultiRaw" => "return as_type<int>((dm_v >> dm_bo) & 0xffu);",
                        "LoadU16MultiRaw" => "return as_type<int>((dm_v >> dm_bo) & 0xffffu);",
                        "LoadS8MultiRaw" => {
                            "return extract_bits(as_type<int>(dm_v >> dm_bo), 0u, 8u);"
                        }
                        "LoadS16MultiRaw" => {
                            "return extract_bits(as_type<int>(dm_v >> dm_bo), 0u, 16u);"
                        }
                        _ => unreachable!(),
                    };
                    let _ = writeln!(s, "        {ret}");
                }
            }
            let _ = writeln!(s, "    }}");
            Some(s)
        }
        (
            "StoreMultiRaw" | "StoreS8MultiRaw" | "StoreU8MultiRaw" | "StoreS16MultiRaw"
            | "StoreU16MultiRaw",
            3,
        ) => {
            let _ = writeln!(s, "    if (dm_gmem_flat)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(
                s,
                "        ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(s, "        ulong dm_lo = {lo};");
            let _ = writeln!(s, "        ulong dm_hi = {hi};");
            let _ = writeln!(s, "        if (dm_a < dm_lo || dm_a >= dm_hi) return;");
            s.push_str(&log);
            let _ = writeln!(s, "        ulong dm_d = {d};");
            if f.name == "StoreMultiRaw" {
                let _ = writeln!(
                    s,
                    "        (*reinterpret_cast<device uint*>(dm_a + dm_d)) = as_type<uint>(a2);"
                );
            } else {
                let bits = if f.name.contains('8') { 8u32 } else { 16u32 };
                let _ = writeln!(s, "        uint dm_bo = (uint(dm_a) & 3u) * 8u;");
                let _ = writeln!(
                    s,
                    "        device atomic_uint* dm_p = reinterpret_cast<device atomic_uint*>(reinterpret_cast<device uint*>((dm_a & ~3ul) + dm_d));"
                );
                let _ = writeln!(
                    s,
                    "        uint dm_old = *reinterpret_cast<const device uint*>((dm_a & ~3ul) + dm_d);"
                );
                let _ = writeln!(s, "        for (;;)");
                let _ = writeln!(s, "        {{");
                let _ = writeln!(
                    s,
                    "            uint dm_new = insert_bits(dm_old, as_type<uint>(a2), dm_bo, {bits}u);"
                );
                let _ = writeln!(
                    s,
                    "            if (atomic_compare_exchange_weak_explicit(dm_p, &dm_old, dm_new, memory_order_relaxed, memory_order_relaxed)) break;"
                );
                let _ = writeln!(s, "        }}");
            }
            let _ = writeln!(s, "        return;");
            let _ = writeln!(s, "    }}");
            Some(s)
        }
        ("AtomicCompareAndSwapMultiRaw", 4) => {
            let _ = writeln!(s, "    if (dm_gmem_flat)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(
                s,
                "        ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(s, "        ulong dm_lo = {lo};");
            let _ = writeln!(s, "        ulong dm_hi = {hi};");
            let _ = writeln!(s, "        if (dm_a < dm_lo || dm_a >= dm_hi) return 0;");
            s.push_str(&log);
            let _ = writeln!(s, "        ulong dm_d = {d};");
            let _ = writeln!(
                s,
                "        device atomic_uint* dm_p = reinterpret_cast<device atomic_uint*>(reinterpret_cast<device uint*>(dm_a + dm_d));"
            );
            let _ = writeln!(s, "        uint dm_e = as_type<uint>(a2);");
            let _ = writeln!(s, "        uint dm_c = dm_e;");
            let _ = writeln!(
                s,
                "        while (!atomic_compare_exchange_weak_explicit(dm_p, &dm_e, as_type<uint>(a3), memory_order_relaxed, memory_order_relaxed) && dm_e == dm_c) {{}}"
            );
            let _ = writeln!(s, "        return as_type<int>(dm_e);");
            let _ = writeln!(s, "    }}");
            Some(s)
        }
        (name, 3) => {
            let (op, signed) = match name {
                "AtomicAddMultiRaw" => ("atomic_fetch_add_explicit", false),
                "AtomicAndMultiRaw" => ("atomic_fetch_and_explicit", false),
                "AtomicOrMultiRaw" => ("atomic_fetch_or_explicit", false),
                "AtomicXorMultiRaw" => ("atomic_fetch_xor_explicit", false),
                "AtomicMinU32MultiRaw" => ("atomic_fetch_min_explicit", false),
                "AtomicMaxU32MultiRaw" => ("atomic_fetch_max_explicit", false),
                "AtomicMinS32MultiRaw" => ("atomic_fetch_min_explicit", true),
                "AtomicMaxS32MultiRaw" => ("atomic_fetch_max_explicit", true),
                "AtomicSwapMultiRaw" => ("atomic_exchange_explicit", false),
                _ => return None,
            };
            let _ = writeln!(s, "    if (dm_gmem_flat)");
            let _ = writeln!(s, "    {{");
            let _ = writeln!(
                s,
                "        ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));"
            );
            let _ = writeln!(s, "        ulong dm_lo = {lo};");
            let _ = writeln!(s, "        ulong dm_hi = {hi};");
            let _ = writeln!(s, "        if (dm_a < dm_lo || dm_a >= dm_hi) return 0;");
            s.push_str(&log);
            let _ = writeln!(s, "        ulong dm_d = {d};");
            if signed {
                let _ = writeln!(
                    s,
                    "        device atomic_int* dm_p = reinterpret_cast<device atomic_int*>(dm_a + dm_d);"
                );
                let _ = writeln!(s, "        return {op}(dm_p, a2, memory_order_relaxed);");
            } else {
                let _ = writeln!(
                    s,
                    "        device atomic_uint* dm_p = reinterpret_cast<device atomic_uint*>(reinterpret_cast<device uint*>(dm_a + dm_d));"
                );
                let _ = writeln!(
                    s,
                    "        return as_type<int>({op}(dm_p, as_type<uint>(a2), memory_order_relaxed));"
                );
            }
            let _ = writeln!(s, "    }}");
            Some(s)
        }
        _ => None,
    }
}
