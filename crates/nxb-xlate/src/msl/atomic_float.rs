//! Post-translation compute pass lowering float-add CAS spin-loops to Metal 3.0 native `atomic_float`.
//!
//! Lowered SPIR-V/GLSL `atomicAdd` on SSBO floats turns into a `do { ... } while` loop around
//! `atomic_compare_exchange_weak_explicit`. On Apple8+ GPUs with Metal 3.0 (`-std=metal3.0`),
//! replacing these spin-loops with `atomic_fetch_add_explicit(device atomic_float*, ...)` — and
//! subgroup coalescing with `simd_sum` when the old value is unused — eliminates contention.

use std::collections::HashMap;
use std::fmt::Write as _;

const MAX_SETUP_LINES: usize = 6;
const CAS_NEEDLE: &str = "atomic_compare_exchange_weak_explicit";
const SPV_PREFIX: &str = "(*spvDescriptorSet0.";

struct CasLoop<'a> {
    start_line: usize,
    end_line: usize,
    indent: &'a str,
    setup1: Vec<&'a str>,
    buf: &'a str,
    idx1: &'a str,
    val: &'a str,
    v_old: &'a str,
    v_new: &'a str,
    v_res: &'a str,
    v_cond: &'a str,
    live_after: bool,
    setup_live_after: bool,
}

/// Lowers eligible float-addition CAS spin-loops on SSBO elements to native Metal 3.0
/// `atomic_fetch_add_explicit` on `device atomic_float*`.
///
/// Returns `None` when no float-add CAS spin-loop can be safely lowered.
pub fn try_lower_atomic_float(msl: &str) -> Option<String> {
    if !msl.contains(CAS_NEEDLE) {
        return None;
    }

    let lines: Vec<&str> = msl.lines().collect();
    let mut matches: Vec<CasLoop<'_>> = Vec::new();
    let mut i = 0;

    while i + 2 < lines.len() {
        if lines[i].trim() == "do"
            && lines[i + 1].trim() == "{"
            && let Some(end_line) = find_flat_do_while_end(&lines, i + 2)
        {
            if let Some(m) = match_float_add_cas(&lines, i, end_line) {
                matches.push(m);
                i = end_line + 1;
                continue;
            }
            i = end_line + 1;
            continue;
        }
        i += 1;
    }

    if matches.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(msl.len());
    let mut cursor = 0usize;
    for (n, m) in matches.iter().enumerate() {
        for &l in &lines[cursor..m.start_line] {
            out.push_str(l);
            out.push('\n');
        }
        emit_lowered_block(&mut out, m, n);
        cursor = m.end_line + 1;
    }
    for (idx, &l) in lines[cursor..].iter().enumerate() {
        out.push_str(l);
        if cursor + idx + 1 < lines.len() || msl.ends_with('\n') {
            out.push('\n');
        }
    }
    Some(out)
}

fn find_flat_do_while_end(lines: &[&str], body_start: usize) -> Option<usize> {
    for (j, &line) in lines.iter().enumerate().skip(body_start) {
        let t = line.trim();
        if t.starts_with("} while (") && t.ends_with(");") {
            return Some(j);
        }
        if (t.contains('{') || t.contains('}')) && !(t.starts_with("while (") && t.ends_with("{}"))
        {
            return None;
        }
    }
    None
}

fn match_float_add_cas<'a>(
    lines: &[&'a str],
    start_line: usize,
    end_line: usize,
) -> Option<CasLoop<'a>> {
    let body = &lines[start_line + 2..end_line];
    if body.len() < 7 {
        return None;
    }

    let close_trim = lines[end_line].trim();
    let v_cond_while = close_trim
        .strip_prefix("} while (")?
        .strip_suffix(");")?
        .trim();
    if !is_v_ident(v_cond_while) {
        return None;
    }

    // Tail inside body:
    //   [ptr_idx]     device atomic_uint* tA = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.<BUF>)._m0[<IDX2>]);
    //   [ptr_idx + 1] uint tB = as_type<uint>(vOLD); uint tBc = tB;
    //   [ptr_idx + 2] while (!atomic_compare_exchange_weak_explicit(tA, &tB, as_type<uint>(vNEW), memory_order_relaxed, memory_order_relaxed) && tB == tBc) {}
    //   [ptr_idx + 3] vRES = tB;
    //   [ptr_idx + 4] vCOND = (as_type<int>(vRES) != as_type<int>(vOLD));
    let ptr_idx = body.len() - 5;
    let (v_old, buf1, idx1, load_idx, setup1) = find_load_and_setup1(body, ptr_idx)?;
    let add_idx = load_idx + 1;
    if add_idx >= ptr_idx {
        return None;
    }

    let (v_new, val) = parse_add_line(body[add_idx].trim(), v_old)?;
    if has_ident_use(val, v_old) {
        return None;
    }
    for &sline in &setup1 {
        let (var, _) = parse_pure_v_setup(sline.trim())?;
        if has_ident_use(val, var) {
            return None;
        }
    }

    if ptr_idx - (add_idx + 1) > MAX_SETUP_LINES {
        return None;
    }
    let setup2 = &body[add_idx + 1..ptr_idx];
    for &sline in setup2 {
        parse_pure_v_setup(sline.trim())?;
    }

    let (t_a, buf2, idx2) = parse_atomic_ptr_line(body[ptr_idx].trim())?;
    if buf1 != buf2 || !indices_match(idx1, &setup1, idx2, setup2) {
        return None;
    }

    let t_b = parse_init_expected_line(body[ptr_idx + 1].trim(), v_old)?;
    parse_cas_while_line(body[ptr_idx + 2].trim(), t_a, t_b, v_new)?;
    let v_res = parse_res_assign_line(body[ptr_idx + 3].trim(), t_b)?;
    let v_cond = parse_cond_line(body[ptr_idx + 4].trim(), v_res, v_old)?;
    if v_cond != v_cond_while {
        return None;
    }

    let rest = &lines[end_line + 1..];
    let live_after = [v_old, v_new, v_res, v_cond]
        .iter()
        .any(|id| any_line_uses_ident(rest, id));
    let setup_live_after = setup1
        .iter()
        .any(|l| parse_pure_v_setup(l.trim()).is_some_and(|(v, _)| any_line_uses_ident(rest, v)));

    let indent_len = lines[start_line]
        .bytes()
        .take_while(|b| *b == b' ' || *b == b'\t')
        .count();
    let indent = &lines[start_line][..indent_len];

    Some(CasLoop {
        start_line,
        end_line,
        indent,
        setup1,
        buf: buf1,
        idx1,
        val,
        v_old,
        v_new,
        v_res,
        v_cond,
        live_after,
        setup_live_after,
    })
}

fn find_load_and_setup1<'a>(
    body: &[&'a str],
    ptr_idx: usize,
) -> Option<(&'a str, &'a str, &'a str, usize, Vec<&'a str>)> {
    let max_load = MAX_SETUP_LINES.min(ptr_idx.saturating_sub(1));
    for load_idx in 0..=max_load {
        if let Some((v_old, buf, idx1)) = parse_float_load_line(body[load_idx].trim()) {
            let mut setup1 = Vec::with_capacity(load_idx);
            for &sline in &body[..load_idx] {
                parse_pure_v_setup(sline.trim())?;
                setup1.push(sline.trim());
            }
            return Some((v_old, buf, idx1, load_idx, setup1));
        }
    }
    None
}

fn parse_pure_v_setup(s: &str) -> Option<(&str, &str)> {
    const FORBIDDEN: &[&str] = &[
        "atomic_",
        "simd_",
        "threadgroup",
        "if ",
        "if(",
        "for ",
        "for(",
        "while ",
        "while(",
        "do ",
        "return",
        "{",
        "}",
    ];
    if !s.ends_with(';') || FORBIDDEN.iter().any(|k| s.contains(k)) {
        return None;
    }
    let body = &s[..s.len() - 1];
    let (lhs, rhs) = body.split_once(" = ")?;
    let lhs = lhs.trim();
    if !is_v_ident(lhs) {
        return None;
    }
    let rhs = rhs.trim();
    if rhs.is_empty() || rhs.starts_with('=') {
        return None;
    }
    Some((lhs, rhs))
}

fn parse_spv_sbuf_elem(s: &str) -> Option<(&str, &str)> {
    let after_prefix = s.strip_prefix(SPV_PREFIX)?;
    let (buf, rest) = after_prefix.split_once(")._m0[")?;
    if buf.is_empty() || !buf.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let idx = rest.strip_suffix(']')?;
    if idx.is_empty() {
        return None;
    }
    Some((buf, idx))
}

fn parse_float_load_line(s: &str) -> Option<(&str, &str, &str)> {
    let body = s.strip_suffix(';')?;
    let (lhs, rhs) = body.split_once(" = ")?;
    let v_old = lhs.trim();
    if !is_v_ident(v_old) {
        return None;
    }
    let inner = rhs
        .trim()
        .strip_prefix("as_type<float>(")?
        .strip_suffix(')')?;
    let (buf, idx) = parse_spv_sbuf_elem(inner)?;
    Some((v_old, buf, idx))
}

fn parse_add_line<'a>(s: &'a str, v_old: &str) -> Option<(&'a str, &'a str)> {
    let body = s.strip_suffix(';')?;
    let (lhs, rhs) = body.split_once(" = ")?;
    let v_new = lhs.trim();
    if !is_v_ident(v_new) {
        return None;
    }
    let inner = rhs.trim().strip_prefix('(')?.strip_suffix(')')?;
    let (a, b) = split_top_level_plus(inner)?;
    if a == v_old {
        Some((v_new, b))
    } else if b == v_old {
        Some((v_new, a))
    } else {
        None
    }
}

fn split_top_level_plus(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut split_pos = None;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'+' if paren == 0
                && bracket == 0
                && bytes[i..].starts_with(b"+ ")
                && i > 0
                && bytes[i - 1] == b' ' =>
            {
                if split_pos.is_some() {
                    return None;
                }
                split_pos = Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    let pos = split_pos?;
    let a = s[..pos].trim();
    let b = s[pos + 1..].trim();
    if a.is_empty() || b.is_empty() {
        return None;
    }
    Some((a, b))
}

fn parse_atomic_ptr_line(s: &str) -> Option<(&str, &str, &str)> {
    let rest = s.strip_prefix("device atomic_uint* ")?.strip_suffix(';')?;
    let (t_a, rhs) = rest.split_once(" = ")?;
    let t_a = t_a.trim();
    if !is_t_ident(t_a) {
        return None;
    }
    let inner = rhs
        .trim()
        .strip_prefix("reinterpret_cast<device atomic_uint*>(&")?
        .strip_suffix(')')?;
    let (buf, idx) = parse_spv_sbuf_elem(inner)?;
    Some((t_a, buf, idx))
}

fn parse_init_expected_line<'a>(s: &'a str, v_old: &str) -> Option<&'a str> {
    let rest = s.strip_prefix("uint ")?.strip_suffix(';')?;
    let (first, second) = rest.split_once("; uint ")?;
    let (t_b, rhs1) = first.split_once(" = ")?;
    let t_b = t_b.trim();
    if !is_t_ident(t_b) || rhs1.trim() != format!("as_type<uint>({v_old})") {
        return None;
    }
    let (t_bc, rhs2) = second.split_once(" = ")?;
    if t_bc.trim() != format!("{t_b}c") || rhs2.trim() != t_b {
        return None;
    }
    Some(t_b)
}

fn parse_cas_while_line(s: &str, t_a: &str, t_b: &str, v_new: &str) -> Option<()> {
    let expected = format!(
        "while (!atomic_compare_exchange_weak_explicit({t_a}, &{t_b}, as_type<uint>({v_new}), memory_order_relaxed, memory_order_relaxed) && {t_b} == {t_b}c) {{}}"
    );
    (s == expected).then_some(())
}

fn parse_res_assign_line<'a>(s: &'a str, t_b: &str) -> Option<&'a str> {
    let body = s.strip_suffix(';')?;
    let (v_res, rhs) = body.split_once(" = ")?;
    let v_res = v_res.trim();
    if !is_v_ident(v_res) || rhs.trim() != t_b {
        return None;
    }
    Some(v_res)
}

fn parse_cond_line<'a>(s: &'a str, v_res: &str, v_old: &str) -> Option<&'a str> {
    let body = s.strip_suffix(';')?;
    let (v_cond, rhs) = body.split_once(" = ")?;
    let v_cond = v_cond.trim();
    if !is_v_ident(v_cond) {
        return None;
    }
    let expected = format!("(as_type<int>({v_res}) != as_type<int>({v_old}))");
    (rhs.trim() == expected).then_some(v_cond)
}

fn indices_match(idx1: &str, setup1: &[&str], idx2: &str, setup2: &[&str]) -> bool {
    if idx1 == idx2 {
        return true;
    }
    expand_setup_expr(idx1, setup1) == expand_setup_expr(idx2, setup2)
}

fn expand_setup_expr(expr: &str, setup: &[&str]) -> String {
    let mut defs: HashMap<&str, &str> = HashMap::new();
    for &l in setup {
        if let Some((var, rhs)) = parse_pure_v_setup(l.trim()) {
            defs.insert(var, rhs);
        }
    }
    let mut cur = expr.to_string();
    for _ in 0..=setup.len() {
        let mut next = String::with_capacity(cur.len());
        let mut changed = false;
        let bytes = cur.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'v' && (i == 0 || !is_ident_byte(bytes[i - 1])) {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1 && (j == bytes.len() || !is_ident_byte(bytes[j])) {
                    let ident = &cur[i..j];
                    if let Some(&rhs) = defs.get(ident) {
                        next.push_str(rhs);
                        changed = true;
                        i = j;
                        continue;
                    }
                }
            }
            next.push(bytes[i] as char);
            i += 1;
        }
        cur = next;
        if !changed {
            break;
        }
    }
    cur
}

fn emit_lowered_block(out: &mut String, m: &CasLoop<'_>, n: usize) {
    let ind = m.indent;
    let _ = writeln!(out, "{ind}{{");
    let ind1 = format!("{ind}    ");
    if m.live_after {
        for &s in &m.setup1 {
            let _ = writeln!(out, "{ind1}{s}");
        }
        let _ = writeln!(
            out,
            "{ind1}float dm_af_old_{n} = atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&{SPV_PREFIX}{})._m0[{}]), {}, memory_order_relaxed);",
            m.buf, m.idx1, m.val
        );
        let _ = writeln!(out, "{ind1}{} = dm_af_old_{n};", m.v_old);
        let _ = writeln!(out, "{ind1}{} = as_type<uint>(dm_af_old_{n});", m.v_res);
        let _ = writeln!(out, "{ind1}{} = ({} + {});", m.v_new, m.v_old, m.val);
        let _ = writeln!(out, "{ind1}{} = false;", m.v_cond);
    } else if m.idx1.bytes().all(|b| b.is_ascii_digit()) {
        if m.setup_live_after {
            for &s in &m.setup1 {
                let _ = writeln!(out, "{ind1}{s}");
            }
        }
        let _ = writeln!(out, "{ind1}float dm_af_sum_{n} = simd_sum({});", m.val);
        let _ = writeln!(out, "{ind1}if (simd_is_first())");
        let _ = writeln!(out, "{ind1}{{");
        let _ = writeln!(
            out,
            "{ind1}    atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&{SPV_PREFIX}{})._m0[{}]), dm_af_sum_{n}, memory_order_relaxed);",
            m.buf, m.idx1
        );
        let _ = writeln!(out, "{ind1}}}");
    } else {
        for &s in &m.setup1 {
            let _ = writeln!(out, "{ind1}{s}");
        }
        let _ = writeln!(out, "{ind1}int dm_af_idx_{n} = {};", m.idx1);
        let _ = writeln!(out, "{ind1}float dm_af_val_{n} = {};", m.val);
        let _ = writeln!(
            out,
            "{ind1}if (simd_all(dm_af_idx_{n} == simd_broadcast_first(dm_af_idx_{n})))"
        );
        let _ = writeln!(out, "{ind1}{{");
        let _ = writeln!(
            out,
            "{ind1}    float dm_af_sum_{n} = simd_sum(dm_af_val_{n});"
        );
        let _ = writeln!(out, "{ind1}    if (simd_is_first())");
        let _ = writeln!(out, "{ind1}    {{");
        let _ = writeln!(
            out,
            "{ind1}        atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&{SPV_PREFIX}{})._m0[dm_af_idx_{n}]), dm_af_sum_{n}, memory_order_relaxed);",
            m.buf
        );
        let _ = writeln!(out, "{ind1}    }}");
        let _ = writeln!(out, "{ind1}}}");
        let _ = writeln!(out, "{ind1}else");
        let _ = writeln!(out, "{ind1}{{");
        let _ = writeln!(
            out,
            "{ind1}    atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&{SPV_PREFIX}{})._m0[dm_af_idx_{n}]), dm_af_val_{n}, memory_order_relaxed);",
            m.buf
        );
        let _ = writeln!(out, "{ind1}}}");
    }
    let _ = writeln!(out, "{ind}}}");
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_prefixed_num(s: &str, prefix: u8) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0] == prefix && b[1..].iter().all(u8::is_ascii_digit)
}

fn is_v_ident(s: &str) -> bool {
    is_prefixed_num(s, b'v')
}

fn is_t_ident(s: &str) -> bool {
    is_prefixed_num(s, b't')
}

fn any_line_uses_ident(lines: &[&str], ident: &str) -> bool {
    lines.iter().any(|&l| has_ident_use(l, ident))
}

fn has_ident_use(s: &str, ident: &str) -> bool {
    let bytes = s.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = s[from..].find(ident) {
        let start = from + rel;
        let end = start + ident.len();
        let left_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        let right_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}
