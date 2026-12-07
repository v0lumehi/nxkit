//! Native 64-bit inline `gmem` cache and cold `noinline` `dm_gmem_lookup` emitter.
//!
//! Replaces 110-line `noinline dm_slow_fn*` helpers (whose `thread uint (&lm)[7]` reference parameter blocked LLVM SROA)
//! with a compact 64-bit `[lo, hi)` fast check in registers and a single by-value `dm_gmem_lookup` on miss.

use super::abi::Kind;
use super::args::{Res, SET_NAME};
use super::emit::Em;
use crate::ir::{Inst, OperandType, StorageKind};
use crate::structured::ast as sast;
use std::fmt::Write;

/// Returns `(msl_member_name, address_space_qualifier)` for the shader's `Kind::GmemMap` binding, if any.
pub(super) fn gmem_map_info(res: &Res) -> Option<(&str, &'static str)> {
    res.bindings
        .iter()
        .find(|b| b.kind == Kind::GmemMap)
        .map(|b| {
            let qual = if b.msl_type.starts_with("constant ") {
                "constant"
            } else {
                "const device"
            };
            (b.msl_name.as_str(), qual)
        })
}

/// Finds the 7-word last-entry local array (`lmN`) accessed by AST function `i`, if declared in `em.shared.params`.
pub(super) fn find_cache_lm(em: &Em<'_>, i: usize) -> Option<String> {
    let func = em.info.functions.get(i)?;
    let mut lm_id: Option<i32> = None;
    crate::structured::walk::visit(em.info, func.main_block, &mut |_, kind| {
        if lm_id.is_some() {
            return;
        }
        if let sast::Kind::Operation(o) = kind
            && matches!(o.inst, Inst::Load | Inst::Store)
            && o.storage_kind == StorageKind::LocalMemory
            && let Some(&first_src) = o.sources.first()
            && let sast::Kind::Operand {
                ty: OperandType::Constant,
                value,
                ..
            } = em.info.ast.kind(first_src)
        {
            lm_id = Some(*value);
        }
    });
    let id = lm_id?;
    let name = format!("lm{id}");
    em.shared
        .params
        .iter()
        .any(|(decl, pname)| pname == &name && decl.ends_with("[7]"))
        .then_some(name)
}

/// Emits `struct dm_gmem_slot` and `__attribute__((noinline)) static dm_gmem_slot dm_gmem_lookup(...)` once.
pub(super) fn emit_lookup_helper(qual: &str) -> String {
    format!(
        "struct dm_gmem_slot {{ ulong lo; ulong hi; ulong delta; uint idx; }};\n\
         __attribute__((noinline)) static dm_gmem_slot dm_gmem_lookup(ulong dm_a, {qual} uint* dm_map)\n\
         {{\n\
         \x20   uint dm_idx = 0u;\n\
         \x20   if ((dm_a >> 32ul) < 256ul)\n\
         \x20   {{\n\
         \x20       uint dm_chunk = uint(dm_a >> 21ul);\n\
         \x20       uint dm_hint = dm_map[(dm_chunk & 8191u) * 8u + 6u];\n\
         \x20       uint dm_hidx = dm_hint & 8191u;\n\
         \x20       if (dm_hidx != 0u && (dm_hint >> 13u) == dm_chunk) dm_idx = dm_hidx;\n\
         \x20   }}\n\
         \x20   if (dm_idx == 0u)\n\
         \x20   {{\n\
         \x20       uint dm_step = dm_map[7];\n\
         \x20       dm_step = dm_step != 0u ? dm_step : 4096u;\n\
         \x20       do\n\
         \x20       {{\n\
         \x20           uint dm_mid = dm_idx + dm_step;\n\
         \x20           ulong dm_mlo = as_type<ulong>(uint2(dm_map[dm_mid * 8u], dm_map[dm_mid * 8u + 1u]));\n\
         \x20           dm_idx = (dm_mlo <= dm_a) ? dm_mid : dm_idx;\n\
         \x20           dm_step >>= 1u;\n\
         \x20       }} while (dm_step != 0u);\n\
         \x20   }}\n\
         \x20   uint dm_off = dm_idx * 8u;\n\
         \x20   packed_uint4 dm_w0 = *({qual} packed_uint4*)&dm_map[dm_off];\n\
         \x20   packed_uint2 dm_w1 = *({qual} packed_uint2*)&dm_map[dm_off + 4u];\n\
         \x20   dm_gmem_slot dm_r;\n\
         \x20   dm_r.lo = as_type<ulong>(uint2(dm_w0.x, dm_w0.y));\n\
         \x20   dm_r.hi = as_type<ulong>(uint2(dm_w0.z, dm_w0.w));\n\
         \x20   dm_r.delta = as_type<ulong>(uint2(dm_w1.x, dm_w1.y));\n\
         \x20   dm_r.idx = dm_idx;\n\
         \x20   return dm_r;\n\
         }}\n"
    )
}

/// Emits the cold `dm_lraw_slow{i}` helper taking only `(dm_a, dm_map)` so `&lm` never escapes.
pub(super) fn vec_slow_def(i: usize, len: usize, prefix: &str, qual: &str) -> String {
    format!(
        "{prefix}static uint{len} dm_lraw_slow{i}(ulong dm_a, {qual} uint* dm_map)\n\
         {{\n\
         \x20   if (dm_gmem_flat)\n\
         \x20   {{\n\
         \x20       ulong dm_lo = as_type<ulong>(uint2(dm_map[8], dm_map[9]));\n\
         \x20       ulong dm_hi = as_type<ulong>(uint2(dm_map[10], dm_map[11]));\n\
         \x20       ulong dm_d = as_type<ulong>(uint2(dm_map[12], dm_map[13]));\n\
         \x20       uint{len} dm_out;\n\
         \x20       for (uint dm_i = 0u; dm_i < {len}u; ++dm_i)\n\
         \x20       {{\n\
         \x20           ulong dm_ai = dm_a + ulong(dm_i * 4u);\n\
         \x20           dm_out[dm_i] = (dm_ai >= dm_lo && dm_ai < dm_hi) ? *reinterpret_cast<const device uint*>(dm_ai + dm_d) : 0u;\n\
         \x20       }}\n\
         \x20       return dm_out;\n\
         \x20   }}\n\
         \x20   uint{len} dm_out;\n\
         \x20   dm_gmem_slot dm_s = dm_gmem_lookup(dm_a, dm_map);\n\
         \x20   for (uint dm_i = 0u; dm_i < {len}u; ++dm_i)\n\
         \x20   {{\n\
         \x20       ulong dm_ai = dm_a + ulong(dm_i * 4u);\n\
         \x20       if (dm_i > 0u && dm_ai >= dm_s.hi) dm_s = dm_gmem_lookup(dm_ai, dm_map);\n\
         \x20       dm_out[dm_i] = (dm_ai < dm_s.hi) ? *reinterpret_cast<const device uint*>(dm_ai + dm_s.delta) : 0u;\n\
         \x20   }}\n\
         \x20   return dm_out;\n\
         }}\n"
    )
}

fn cache_fill_lines(s: &mut String, lm: &str) {
    let _ = write!(
        s,
        "        {lm}[0] = dm_s.idx;\n\
         \x20       uint2 dm_lo2 = as_type<uint2>(dm_s.lo);\n\
         \x20       uint2 dm_hi2 = as_type<uint2>(dm_s.hi);\n\
         \x20       uint2 dm_d2 = as_type<uint2>(dm_s.delta);\n\
         \x20       {lm}[1] = dm_lo2.x;\n\
         \x20       {lm}[2] = dm_lo2.y;\n\
         \x20       {lm}[3] = dm_hi2.x;\n\
         \x20       {lm}[4] = dm_hi2.y;\n\
         \x20       {lm}[5] = dm_d2.x;\n\
         \x20       {lm}[6] = dm_d2.y;\n"
    );
}

/// Emits the inline 64-bit cached body for `LoadMultiRawRange` (`a0, a1, a2, a3`).
pub(super) fn range_body(map: &str, lm: &str) -> String {
    let arr = format!("(*{SET_NAME}.{map})._m0");
    let mut s = format!(
        "    ulong dm_base = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));\n\
         \x20   ulong dm_start = dm_base + ulong(as_type<uint>(a2));\n\
         \x20   ulong dm_last = dm_start + ulong(as_type<uint>(a3) - 1u);\n\
         \x20   if (dm_gmem_flat)\n\
         \x20   {{\n\
         \x20       ulong dm_lo = as_type<ulong>(uint2({arr}[8], {arr}[9]));\n\
         \x20       ulong dm_hi = as_type<ulong>(uint2({arr}[10], {arr}[11]));\n\
         \x20       return (dm_start >= dm_lo && dm_start < dm_hi && dm_last < dm_hi) ? 1 : 0;\n\
         \x20   }}\n\
         \x20   ulong dm_clo = as_type<ulong>(uint2({lm}[1], {lm}[2]));\n\
         \x20   ulong dm_chi = as_type<ulong>(uint2({lm}[3], {lm}[4]));\n\
         \x20   if (dm_start >= dm_clo && dm_start < dm_chi)\n\
         \x20   {{\n\
         \x20       return (dm_last < dm_chi) ? 1 : 0;\n\
         \x20   }}\n\
         \x20   dm_gmem_slot dm_s = dm_gmem_lookup(dm_start, &{arr}[0]);\n"
    );
    // Indent cache fill cleanly at 4 spaces for Miss path.
    let mut fill = String::new();
    cache_fill_lines(&mut fill, lm);
    for line in fill.lines() {
        let _ = writeln!(s, "{}", line.strip_prefix("    ").unwrap_or(line));
    }
    let _ = writeln!(
        s,
        "    return (dm_start < dm_s.hi && dm_last < dm_s.hi) ? 1 : 0;"
    );
    s
}

/// Emits the inline 64-bit cached body for 2-arg `Load{,U8,S8,U16,S16}MultiRaw` (`a0, a1`).
pub(super) fn load2_body(name: &str, map: &str, lm: &str) -> String {
    let arr = format!("(*{SET_NAME}.{map})._m0");
    let mut s = format!(
        "    ulong dm_a = as_type<ulong>(uint2(as_type<uint>(a0), as_type<uint>(a1)));\n\
         \x20   ulong dm_d;\n\
         \x20   if (dm_gmem_flat)\n\
         \x20   {{\n\
         \x20       ulong dm_lo = as_type<ulong>(uint2({arr}[8], {arr}[9]));\n\
         \x20       ulong dm_hi = as_type<ulong>(uint2({arr}[10], {arr}[11]));\n\
         \x20       if (dm_a < dm_lo || dm_a >= dm_hi) return 0;\n\
         \x20       dm_d = as_type<ulong>(uint2({arr}[12], {arr}[13]));\n\
         \x20   }}\n\
         \x20   else\n\
         \x20   {{\n\
         \x20       ulong dm_clo = as_type<ulong>(uint2({lm}[1], {lm}[2]));\n\
         \x20       ulong dm_chi = as_type<ulong>(uint2({lm}[3], {lm}[4]));\n\
         \x20       if (dm_a >= dm_clo && dm_a < dm_chi)\n\
         \x20       {{\n\
         \x20           dm_d = as_type<ulong>(uint2({lm}[5], {lm}[6]));\n\
         \x20       }}\n\
         \x20       else\n\
         \x20       {{\n\
         \x20           dm_gmem_slot dm_s = dm_gmem_lookup(dm_a, &{arr}[0]);\n"
    );
    let mut fill = String::new();
    cache_fill_lines(&mut fill, lm);
    for line in fill.lines() {
        let _ = writeln!(s, "    {line}");
    }
    let _ = writeln!(
        s,
        "            if (dm_a >= dm_s.hi) return 0;\n\
         \x20           dm_d = dm_s.delta;\n\
         \x20       }}\n\
         \x20   }}"
    );
    match name {
        "LoadMultiRaw" => {
            let _ = writeln!(
                s,
                "    return as_type<int>(*reinterpret_cast<const device uint*>(dm_a + dm_d));"
            );
        }
        small => {
            let _ = writeln!(
                s,
                "    uint dm_v = *reinterpret_cast<const device uint*>((dm_a & ~3ul) + dm_d);\n\
                 \x20   uint dm_bo = (uint(dm_a) & 3u) * 8u;"
            );
            let ret = match small {
                "LoadU8MultiRaw" => "    return as_type<int>((dm_v >> dm_bo) & 0xffu);",
                "LoadU16MultiRaw" => "    return as_type<int>((dm_v >> dm_bo) & 0xffffu);",
                "LoadS8MultiRaw" => "    return extract_bits(as_type<int>(dm_v >> dm_bo), 0u, 8u);",
                _ => "    return extract_bits(as_type<int>(dm_v >> dm_bo), 0u, 16u);",
            };
            let _ = writeln!(s, "{ret}");
        }
    }
    s
}
