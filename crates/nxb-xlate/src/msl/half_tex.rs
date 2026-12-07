//! Post-translation texture element type narrowing (`texture*<float>` -> `texture*<half>`).
//!
//! When every `.sample(` of a color texture descriptor in a fragment or compute shader only feeds
//! `half`/`halfN` temporaries (directly or via single-assignment `floatN` temporaries whose only
//! uses convert every component to `half`), declaring that descriptor `texture*<half>` cuts
//! texture-pipe bandwidth/filtering cost on Apple GPUs without altering shader precision.

use std::collections::{HashMap, HashSet};

use super::frag_fp16_scan::{
    is_ident_byte, is_v_ident, parse_float_decl, parse_half_decl, parse_v_assign, scan_v_idents,
    split_top_level_commas,
};

#[derive(Clone, Copy)]
struct TexDecl<'a> {
    line_idx: usize,
    kind: &'a str,
    name: &'a str,
}

const FLOAT_TEX_KINDS: &[&str] = &[
    "texture2d_array",
    "texturecube_array",
    "texture2d",
    "texture3d",
    "texturecube",
];

fn find_descriptor_struct_range(lines: &[&str]) -> Option<(usize, usize)> {
    let start = lines
        .iter()
        .position(|l| l.trim_start().starts_with("struct spvDescriptorSetBuffer0"))?;
    let end = (start + 1..lines.len()).find(|&i| lines[i].trim() == "};")?;
    Some((start, end))
}

fn parse_float_tex_decl(trimmed: &str) -> Option<(&str, &str)> {
    for &kind in FLOAT_TEX_KINDS {
        let prefix = format!("{kind}<float>");
        if let Some(rest) = trimmed.strip_prefix(&prefix)
            && rest.starts_with(char::is_whitespace)
        {
            let rest = rest.trim_start();
            let name_len = rest
                .bytes()
                .take_while(|&b| is_ident_byte(b))
                .count();
            if name_len > 0 && rest[name_len..].trim_start().starts_with("[[id(") {
                return Some((kind, &rest[..name_len]));
            }
        }
    }
    None
}

fn contains_descriptor_ident(line: &str, name: &str) -> bool {
    let needle = format!("spvDescriptorSet0.{name}");
    let bytes = line.as_bytes();
    let mut from = 0;
    while let Some(rel) = line[from..].find(&needle) {
        let end = from + rel + needle.len();
        if !bytes.get(end).copied().is_some_and(is_ident_byte) {
            return true;
        }
        from += rel + 1;
    }
    false
}

fn is_unsafe_tex_use(line: &str) -> bool {
    !line.contains(".sample(")
        || line.contains(" ? fb")
        || line.contains(".read(")
        || line.contains(".gather(")
        || line.contains(".sample_compare(")
        || line.contains(".get_width")
        || line.contains(".get_height")
        || line.contains(".get_depth")
        || line.contains(".get_num_mip_levels")
        || line.contains(".get_array_size")
        || line.contains("as_type<")
        || line.contains("isnan(")
        || line.contains("isinf(")
}

fn is_half_extract_rhs(rhs: &str, var: &str) -> bool {
    let inner = if let Some(rest) = rhs.strip_prefix("half(").and_then(|s| s.strip_suffix(')')) {
        rest.trim()
    } else if let Some(w) = rhs.strip_prefix("half") {
        let b = w.as_bytes();
        if matches!(b.first(), Some(b'2'..=b'4')) && b.get(1) == Some(&b'(') && rhs.ends_with(')') {
            w[2..w.len() - 1].trim()
        } else {
            return false;
        }
    } else {
        return false;
    };
    let Some(suffix) = inner.strip_prefix(var) else {
        return false;
    };
    if suffix.is_empty() {
        return true;
    }
    if suffix.starts_with('[') && suffix.ends_with(']') {
        let idx = &suffix[1..suffix.len() - 1];
        return matches!(idx, "0" | "1" | "2" | "3");
    }
    if let Some(swiz) = suffix.strip_prefix('.') {
        return !swiz.is_empty()
            && swiz.len() <= 4
            && swiz.bytes().all(|b| matches!(b, b'x' | b'y' | b'z' | b'w'));
    }
    false
}

/// Narrows `texture*<float>` descriptor declarations to `texture*<half>` when every `.sample(`
/// result exclusively feeds `half`/`halfN` values. Returns `None` if no descriptor qualifies.
pub fn try_narrow_half_textures(msl: &str) -> Option<String> {
    let lines: Vec<&str> = msl.lines().collect();
    let (desc_start, desc_end) = find_descriptor_struct_range(&lines)?;

    let mut tex_decls = Vec::new();
    for (i, &l) in lines.iter().enumerate().take(desc_end).skip(desc_start + 1) {
        if let Some((kind, name)) = parse_float_tex_decl(l.trim()) {
            tex_decls.push(TexDecl {
                line_idx: i,
                kind,
                name,
            });
        }
    }
    if tex_decls.is_empty() {
        return None;
    }

    let mut half_vars: HashSet<&str> = HashSet::new();
    let mut float_vecs: HashMap<&str, u8> = HashMap::new();
    let mut decl_lines: HashSet<usize> = HashSet::new();
    let mut v_assigns: HashMap<&str, Vec<(usize, &str, &str)>> = HashMap::new();
    let mut v_all_lines: HashMap<&str, Vec<usize>> = HashMap::new();

    for (i, &line) in lines.iter().enumerate().skip(desc_end + 1) {
        let s = line.trim();
        if let Some((_, rest)) = parse_half_decl(s) {
            decl_lines.insert(i);
            for part in split_top_level_commas(rest) {
                let v = part.split('=').next().unwrap_or("").trim();
                if is_v_ident(v) {
                    half_vars.insert(v);
                }
            }
            continue;
        }
        if let Some((w, rest)) = parse_float_decl(s) {
            decl_lines.insert(i);
            if (2..=4).contains(&w) {
                for part in split_top_level_commas(rest) {
                    let v = part.split('=').next().unwrap_or("").trim();
                    if is_v_ident(v) && !part.contains('=') {
                        float_vecs.insert(v, w);
                    }
                }
            }
            continue;
        }
        if let Some((lhs_full, lhs_v, rhs)) = parse_v_assign(s) {
            v_assigns.entry(lhs_v).or_default().push((i, lhs_full, rhs));
        }
        scan_v_idents(s, |v| {
            v_all_lines.entry(v).or_default().push(i);
        });
    }

    if half_vars.is_empty() {
        return None;
    }

    let can_narrow_vec_temp = |var: &str, assign_line: usize| -> bool {
        if !float_vecs.contains_key(var) {
            return false;
        }
        let Some(assigns) = v_assigns.get(var) else {
            return false;
        };
        if assigns.len() != 1 || assigns[0].0 != assign_line || assigns[0].1 != var {
            return false;
        }
        let Some(all_lines) = v_all_lines.get(var) else {
            return false;
        };
        let mut saw_read = false;
        let ok = all_lines.iter().all(|&li| {
            if li == assign_line {
                return true;
            }
            saw_read = true;
            let s = lines[li].trim();
            let Some((_, dst_v, rhs)) = parse_v_assign(s) else {
                return false;
            };
            half_vars.contains(dst_v) && is_half_extract_rhs(rhs, var)
        });
        ok && saw_read
    };

    let mut narrow_tex: Vec<TexDecl<'_>> = Vec::new();
    let mut narrow_vecs: HashMap<&str, u8> = HashMap::new();

    for decl in tex_decls {
        let mut uses = Vec::new();
        for (i, &l) in lines.iter().enumerate() {
            if i >= desc_start && i <= desc_end {
                continue;
            }
            if contains_descriptor_ident(l, decl.name) {
                uses.push((i, l.trim()));
            }
        }
        if uses.is_empty() {
            continue;
        }
        let mut temp_vecs = Vec::new();
        let mut ok = true;
        for &(line_idx, s) in &uses {
            if is_unsafe_tex_use(s) {
                ok = false;
                break;
            }
            let Some((lhs_full, lhs_v, _rhs)) = parse_v_assign(s) else {
                ok = false;
                break;
            };
            if lhs_full != lhs_v {
                ok = false;
                break;
            }
            if half_vars.contains(lhs_v) {
                continue;
            }
            if can_narrow_vec_temp(lhs_v, line_idx) {
                temp_vecs.push((lhs_v, float_vecs[lhs_v]));
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            narrow_tex.push(decl);
            for (v, w) in temp_vecs {
                narrow_vecs.insert(v, w);
            }
        }
    }

    if narrow_tex.is_empty() {
        return None;
    }

    let mut out: Vec<String> = lines.iter().map(|&l| l.to_string()).collect();

    for decl in narrow_tex {
        let orig = &out[decl.line_idx];
        let from = format!("{}<float>", decl.kind);
        let to = format!("{}<half>", decl.kind);
        out[decl.line_idx] = orig.replacen(&from, &to, 1);
    }

    if !narrow_vecs.is_empty() {
        for &i in &decl_lines {
            let orig = lines[i];
            let trimmed = orig.trim();
            let Some((width, rest)) = parse_float_decl(trimmed) else {
                continue;
            };
            if !(2..=4).contains(&width) {
                continue;
            }
            let parts = split_top_level_commas(rest);
            let mut f_items = Vec::new();
            let mut h_items = Vec::new();
            for part in parts {
                let p = part.trim();
                let v = p.split('=').next().unwrap_or("").trim();
                if narrow_vecs.contains_key(v) {
                    h_items.push(p.to_string());
                } else {
                    f_items.push(p.to_string());
                }
            }
            if h_items.is_empty() {
                continue;
            }
            let indent = &orig[..orig.len() - orig.trim_start().len()];
            let mut rebuilt = Vec::new();
            if !f_items.is_empty() {
                rebuilt.push(format!("{indent}float{width} {};", f_items.join(", ")));
            }
            rebuilt.push(format!("{indent}half{width} {};", h_items.join(", ")));
            out[i] = rebuilt.join("\n");
        }
    }

    // Ensure pre-existing translated MSL with dm_bmix(float, ...) gets half overloads too.
    if msl.contains("dm_bmix(float r, float w, float4 k)") && !msl.contains("dm_bmix(half4 r,") {
        if let Some(pos) = out
            .iter()
            .position(|l| l.contains("dm_bmix(float r, float w, float4 k)"))
        {
            out.insert(
                pos + 1,
                "static inline __attribute__((always_inline)) half dm_bmix(half r, half w, float4 k) { return r + (w - r) * half(k.x); }".to_string(),
            );
            out.insert(
                pos + 1,
                "static inline __attribute__((always_inline)) half4 dm_bmix(half4 r, half4 w, float4 k) { return r + (w - r) * half4(k); }".to_string(),
            );
        }
    }

    let mut joined = out.join("\n");
    if msl.ends_with('\n') {
        joined.push('\n');
    }
    Some(joined)
}
