//! Textual MSL rewriter for [`super::frag_fp16`].

use std::collections::{HashMap, HashSet};

use super::frag_fp16_scan::{
    find_as_type_calls, is_ident_byte, next_float_lit, parse_float_decl, parse_v_assign,
    scan_v_idents, split_top_level_commas,
};

/// Rewrite declarations and statements inside `dm_body_main0` using the computed FP16 set.
#[allow(clippy::too_many_arguments)]
pub(super) fn rewrite_body(
    lines: &[&str],
    body_start: usize,
    frag_start: usize,
    decl_line_idx: &HashSet<usize>,
    float_scalars: &HashSet<&str>,
    float_vecs: &HashMap<&str, u8>,
    half_all: &HashSet<&str>,
    half_vecs: &HashMap<&str, u8>,
    existing_half: &HashMap<&str, u8>,
) -> String {
    let mut out: Vec<String> = lines.iter().map(|&l| l.to_string()).collect();
    let mut all_half = half_all.clone();
    all_half.extend(existing_half.keys().copied());
    let mut all_half_vecs = half_vecs.clone();
    for (&k, &w) in existing_half {
        if w > 1 {
            all_half_vecs.insert(k, w);
        }
    }

    for &i in decl_line_idx {
        let orig = lines[i];
        let trimmed = orig.trim();
        let indent = &orig[..orig.len() - orig.trim_start().len()];
        let Some((width, rest)) = parse_float_decl(trimmed) else {
            continue;
        };
        let w_suffix = if width == 1 {
            String::new()
        } else {
            width.to_string()
        };
        let mut f_items = Vec::new();
        let mut h_items = Vec::new();
        for part in split_top_level_commas(rest) {
            let p = part.trim();
            let v = p.split('=').next().unwrap_or("").trim();
            if half_all.contains(v) {
                h_items.push(p.replace("0.0f", "0.0h").replace("1.0f", "1.0h"));
            } else {
                f_items.push(p.to_string());
            }
        }
        let mut rebuilt = Vec::new();
        if !f_items.is_empty() {
            rebuilt.push(format!("{indent}float{w_suffix} {};", f_items.join(", ")));
        }
        if !h_items.is_empty() {
            rebuilt.push(format!("{indent}half{w_suffix} {};", h_items.join(", ")));
        }
        out[i] = rebuilt.join("\n");
    }

    for (i, &orig) in lines.iter().enumerate().take(frag_start).skip(body_start) {
        if decl_line_idx.contains(&i) {
            continue;
        }
        let s = orig.trim();
        let indent = &orig[..orig.len() - orig.trim_start().len()];
        if let Some((lhs_full, lhs_v, rhs)) = parse_v_assign(s) {
            if all_half.contains(lhs_v) {
                let new_rhs = wrap_for_half(
                    rhs,
                    lhs_v,
                    float_scalars,
                    float_vecs,
                    &all_half,
                    &all_half_vecs,
                );
                out[i] = format!("{indent}{lhs_full} = {new_rhs};");
            } else {
                let new_rhs = wrap_vars_as_float(rhs, &all_half);
                out[i] = format!("{indent}{lhs_full} = {new_rhs};");
            }
        } else {
            let mut has_half = false;
            scan_v_idents(s, |v| {
                if all_half.contains(v) {
                    has_half = true;
                }
            });
            if has_half {
                out[i] = format!("{indent}{}", wrap_vars_as_float(s, &all_half));
            }
        }
    }

    let mut joined = out.join("\n");
    joined.push('\n');
    joined
}

fn wrap_for_half(
    rhs: &str,
    lhs_v: &str,
    float_scalars: &HashSet<&str>,
    float_vecs: &HashMap<&str, u8>,
    half_all: &HashSet<&str>,
    half_vecs: &HashMap<&str, u8>,
) -> String {
    let lhs_w = half_vecs.get(lhs_v).copied().unwrap_or(1);
    if rhs.contains(".sample") || rhs.contains(".gather") || rhs.contains(".read") {
        return if lhs_w == 1 {
            format!("half({rhs})")
        } else {
            format!("half{lhs_w}({rhs})")
        };
    }

    let (e, placeholders) = extract_as_type_placeholders(rhs, half_all);
    let e = replace_float_vec_ctors(&e);
    let e = e.replace("precise::", "");
    let e = rewrite_float_lits_to_half(&e);
    let e = wrap_cbuf_loads(&e);
    let e = wrap_stage_inputs(&e);
    let e = wrap_fb_reads(&e);
    let e = unwrap_float_v_casts(&e, float_scalars, float_vecs, half_all);
    let mut e = wrap_fp32_vars_as_half(&e, float_scalars, float_vecs, half_all);
    for (idx, val) in placeholders.into_iter().enumerate() {
        let key = format!("__AST_{idx}__");
        e = e.replace(&key, &val);
    }
    e
}

fn extract_as_type_placeholders(rhs: &str, half_all: &HashSet<&str>) -> (String, Vec<String>) {
    let calls = find_as_type_calls(rhs);
    if calls.is_empty() {
        return (rhs.to_string(), Vec::new());
    }
    let mut out = String::with_capacity(rhs.len());
    let mut placeholders = Vec::with_capacity(calls.len());
    let mut pos = 0;
    for (start, end, ty, _) in calls {
        out.push_str(&rhs[pos..start]);
        let full = &rhs[start..end];
        let inner = wrap_plain_vars_as_float(full, half_all);
        let held = if ty.starts_with("float") {
            format!("half({inner})")
        } else {
            inner
        };
        let idx = placeholders.len();
        placeholders.push(held);
        out.push_str(&format!("__AST_{idx}__"));
        pos = end;
    }
    out.push_str(&rhs[pos..]);
    (out, placeholders)
}

fn replace_float_vec_ctors(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with("float")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && matches!(bytes.get(i + 5), Some(b'2'..=b'4'))
            && bytes.get(i + 6) == Some(&b'(')
        {
            out.push_str("half");
            out.push(bytes[i + 5] as char);
            out.push('(');
            i += 7;
        } else {
            let ch = s[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn rewrite_float_lits_to_half(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pos = 0;
    while let Some((start, end, num_s)) = next_float_lit(s, pos) {
        out.push_str(&s[pos..start]);
        if let Ok(val) = num_s.parse::<f64>() {
            let aval = val.abs();
            if aval == 0.0 || (1e-4..=60000.0).contains(&aval) {
                out.push_str(num_s);
                out.push('h');
            } else if aval > 0.0 && aval < 1e-4 {
                out.push_str(if val < 0.0 {
                    "-6.1035e-5h"
                } else {
                    "6.1035e-5h"
                });
            } else {
                out.push_str(&s[start..end]);
            }
        } else {
            out.push_str(&s[start..end]);
        }
        pos = end;
    }
    out.push_str(&s[pos..]);
    out
}

fn wrap_cbuf_loads(s: &str) -> String {
    const PREFIX: &str = "(*spvDescriptorSet0.";
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while let Some(rel) = s[i..].find(PREFIX) {
        let start = i + rel;
        let after_prefix = start + PREFIX.len();
        if let Some(close_rel) = s[after_prefix..].find(')') {
            let mut cur = after_prefix + close_rel + 1;
            if s[cur..].starts_with("._m") {
                cur += 3;
                let d_start = cur;
                while cur < bytes.len() && bytes[cur].is_ascii_digit() {
                    cur += 1;
                }
                if cur > d_start && bytes.get(cur) == Some(&b'[') {
                    while bytes.get(cur) == Some(&b'[') {
                        let Some(end_b_rel) = s[cur + 1..].find(']') else {
                            break;
                        };
                        if end_b_rel == 0 {
                            break;
                        }
                        cur = cur + 1 + end_b_rel + 1;
                    }
                    if bytes[cur - 1] == b']' {
                        let mut swiz_len = 0usize;
                        if bytes.get(cur) == Some(&b'.') {
                            let mut sw = cur + 1;
                            while sw < bytes.len()
                                && matches!(bytes[sw], b'x' | b'y' | b'z' | b'w')
                            {
                                sw += 1;
                            }
                            let len = sw - (cur + 1);
                            if (1..=4).contains(&len)
                                && !bytes.get(sw).copied().is_some_and(is_ident_byte)
                            {
                                swiz_len = len;
                                cur = sw;
                            }
                        }
                        out.push_str(&s[i..start]);
                        if swiz_len >= 2 {
                            out.push_str(&format!("half{swiz_len}("));
                        } else {
                            out.push_str("half(");
                        }
                        out.push_str(&s[start..cur]);
                        out.push(')');
                        i = cur;
                        continue;
                    }
                }
            }
        }
        out.push_str(&s[i..start + PREFIX.len()]);
        i = start + PREFIX.len();
    }
    out.push_str(&s[i..]);
    out
}

fn wrap_stage_inputs(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with("in.") && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut cur = i + 3;
            let field_start = cur;
            while cur < bytes.len() && is_ident_byte(bytes[cur]) {
                cur += 1;
            }
            if cur > field_start {
                if bytes.get(cur) == Some(&b'.') {
                    let mut sw = cur + 1;
                    while sw < bytes.len() && matches!(bytes[sw], b'x' | b'y' | b'z' | b'w') {
                        sw += 1;
                    }
                    if sw > cur + 1 && (sw == bytes.len() || !is_ident_byte(bytes[sw])) {
                        cur = sw;
                    }
                }
                if cur == bytes.len() || !is_ident_byte(bytes[cur]) {
                    out.push_str("half(");
                    out.push_str(&s[i..cur]);
                    out.push(')');
                    i = cur;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn wrap_fb_reads(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with("fb")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && matches!(bytes.get(i + 2), Some(b'0'..=b'7'))
            && (i + 3 == bytes.len() || !is_ident_byte(bytes[i + 3]))
        {
            out.push_str("half4(");
            out.push_str(&s[i..i + 3]);
            out.push(')');
            i += 3;
        } else {
            let ch = s[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn unwrap_float_v_casts(
    s: &str,
    float_scalars: &HashSet<&str>,
    float_vecs: &HashMap<&str, u8>,
    half_all: &HashSet<&str>,
) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if s[i..].starts_with("float(") && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let v_start = i + 6;
            if bytes.get(v_start) == Some(&b'v') {
                let mut j = v_start + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > v_start + 1 {
                    let base = &s[v_start..j];
                    let mut end = j;
                    if bytes.get(j) == Some(&b'[')
                        && matches!(bytes.get(j + 1), Some(b'0'..=b'3'))
                        && bytes.get(j + 2) == Some(&b']')
                    {
                        end = j + 3;
                    }
                    if bytes.get(end) == Some(&b')')
                        && (half_all.contains(base)
                            || float_scalars.contains(base)
                            || float_vecs.contains_key(base))
                    {
                        out.push_str(&s[v_start..end]);
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn wrap_fp32_vars_as_half(
    s: &str,
    float_scalars: &HashSet<&str>,
    float_vecs: &HashMap<&str, u8>,
    half_all: &HashSet<&str>,
) -> String {
    replace_v_tokens(s, |base, full| {
        if !half_all.contains(base)
            && (float_scalars.contains(base) || float_vecs.contains_key(base))
        {
            format!("half({full})")
        } else {
            full.to_string()
        }
    })
}

fn wrap_vars_as_float(s: &str, half_all: &HashSet<&str>) -> String {
    replace_v_tokens(s, |base, full| {
        if half_all.contains(base) {
            format!("float({full})")
        } else {
            full.to_string()
        }
    })
}

fn wrap_plain_vars_as_float(s: &str, half_all: &HashSet<&str>) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'v' && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_byte(bytes[j])) {
                let tok = &s[i..j];
                if half_all.contains(tok) {
                    out.push_str("float(");
                    out.push_str(tok);
                    out.push(')');
                } else {
                    out.push_str(tok);
                }
                i = j;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn replace_v_tokens<'a>(s: &'a str, mut repl: impl FnMut(&'a str, &'a str) -> String) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'v' && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_byte(bytes[j])) {
                let base = &s[i..j];
                let mut end = j;
                if bytes.get(j) == Some(&b'[')
                    && matches!(bytes.get(j + 1), Some(b'0'..=b'3'))
                    && bytes.get(j + 2) == Some(&b']')
                {
                    end = j + 3;
                }
                let full = &s[i..end];
                out.push_str(&repl(base, full));
                i = end;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}
