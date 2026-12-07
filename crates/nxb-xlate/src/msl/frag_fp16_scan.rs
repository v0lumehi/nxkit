//! Pure lexical/line scanning helpers for [`super::frag_fp16`] and [`super::frag_fp16_rewrite`].

use std::collections::{HashMap, HashSet, VecDeque};

pub(super) fn parse_temp_vec_def(s: &str) -> Option<(&str, &str)> {
    let rest = s
        .strip_prefix("float2 ")
        .or_else(|| s.strip_prefix("float3 "))
        .or_else(|| s.strip_prefix("float4 "))?;
    let (lhs, rhs_semi) = rest.split_once('=')?;
    let lhs = lhs.trim();
    if !is_t_ident(lhs) || !rhs_semi.ends_with(';') {
        return None;
    }
    let rhs = rhs_semi[..rhs_semi.len() - 1].trim_start();
    Some((lhs, rhs))
}

pub(super) fn parse_float_decl(s: &str) -> Option<(u8, &str)> {
    if s.starts_with("float4 out") || !s.ends_with(';') || parse_temp_vec_def(s).is_some() {
        return None;
    }
    let (w, prefix_len) = if s.starts_with("float ") {
        (1, 6)
    } else if s.starts_with("float2 ") {
        (2, 7)
    } else if s.starts_with("float3 ") {
        (3, 7)
    } else if s.starts_with("float4 ") {
        (4, 7)
    } else {
        return None;
    };
    let rest = s[prefix_len..s.len() - 1].trim_start();
    if rest.is_empty() {
        return None;
    }
    Some((w, rest))
}

pub(super) fn parse_half_decl(s: &str) -> Option<(u8, &str)> {
    if !s.ends_with(';') {
        return None;
    }
    let (w, prefix_len) = if s.starts_with("half ") {
        (1, 5)
    } else if s.starts_with("half2 ") {
        (2, 6)
    } else if s.starts_with("half3 ") {
        (3, 6)
    } else if s.starts_with("half4 ") {
        (4, 6)
    } else {
        return None;
    };
    let rest = s[prefix_len..s.len() - 1].trim_start();
    if rest.is_empty() {
        return None;
    }
    Some((w, rest))
}

pub(super) fn has_helper_fn_call(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 3 < bytes.len() {
        if bytes[i] == b'f'
            && bytes[i + 1] == b'n'
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && bytes[i + 2].is_ascii_digit()
        {
            let mut j = i + 3;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if bytes.get(j) == Some(&b'(') {
                return true;
            }
        }
        i += 1;
    }
    false
}

pub(super) fn parse_v_assign(s: &str) -> Option<(&str, &str, &str)> {
    if !s.ends_with(';') || !s.starts_with('v') {
        return None;
    }
    let bytes = s.as_bytes();
    let mut end_v = 1;
    while end_v < bytes.len() && bytes[end_v].is_ascii_digit() {
        end_v += 1;
    }
    if end_v == 1 {
        return None;
    }
    let lhs_v = &s[..end_v];
    let mut end_lhs = end_v;
    if bytes.get(end_v) == Some(&b'[')
        && matches!(bytes.get(end_v + 1), Some(b'0'..=b'3'))
        && bytes.get(end_v + 2) == Some(&b']')
    {
        end_lhs += 3;
    }
    let lhs_full = &s[..end_lhs];
    let after = s[end_lhs..s.len() - 1].trim_start();
    let rhs = after.strip_prefix('=')?;
    if rhs.starts_with('=') {
        return None;
    }
    Some((lhs_full, lhs_v, rhs.trim_start()))
}

pub(super) fn find_as_type_calls(s: &str) -> Vec<(usize, usize, &str, &str)> {
    let mut res = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while let Some(rel) = s[i..].find("as_type<") {
        let start = i + rel;
        let ty_start = start + "as_type<".len();
        if let Some(gt_rel) = s[ty_start..].find('>') {
            let gt = ty_start + gt_rel;
            let ty = &s[ty_start..gt];
            if bytes.get(gt + 1) == Some(&b'(') {
                let arg_start = gt + 2;
                let mut depth = 1usize;
                let mut k = arg_start;
                while k < bytes.len() && depth > 0 {
                    match bytes[k] {
                        b'(' => depth += 1,
                        b')' => depth -= 1,
                        _ => {}
                    }
                    k += 1;
                }
                if depth == 0 {
                    let arg_end = k - 1;
                    res.push((start, k, ty, &s[arg_start..arg_end]));
                    i = k;
                    continue;
                }
            }
        }
        i = ty_start;
    }
    res
}

pub(super) fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_prefixed_num_ident(s: &str, prefix: u8) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0] == prefix && b[1..].iter().all(u8::is_ascii_digit)
}

pub(super) fn is_v_ident(s: &str) -> bool {
    is_prefixed_num_ident(s, b'v')
}

pub(super) fn is_t_ident(s: &str) -> bool {
    is_prefixed_num_ident(s, b't')
}

pub(super) fn scan_v_idents<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'v' && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_byte(bytes[j])) {
                f(&s[i..j]);
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

pub(super) fn collect_v_idents<'a>(s: &'a str, out: &mut HashSet<&'a str>) {
    scan_v_idents(s, |v| {
        out.insert(v);
    });
}

pub(super) fn scan_t_idents<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b't' && (i == 0 || !is_ident_byte(bytes[i - 1])) {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && (j == bytes.len() || !is_ident_byte(bytes[j])) {
                f(&s[i..j]);
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

pub(super) fn has_ident_call(s: &str, name: &str) -> bool {
    let needle = format!("{name}(");
    let mut idx = 0;
    while let Some(rel) = s[idx..].find(&needle) {
        let start = idx + rel;
        if start == 0 || !is_ident_byte(s.as_bytes()[start - 1]) {
            return true;
        }
        idx = start + needle.len();
    }
    false
}

pub(super) fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

pub(super) fn scan_float_lits<'a>(s: &'a str, mut f: impl FnMut(&'a str)) {
    let mut i = 0;
    while let Some((start, end, num_s)) = next_float_lit(s, i) {
        f(num_s);
        i = end.max(start + 1);
    }
}

pub(super) fn next_float_lit(s: &str, from: usize) -> Option<(usize, usize, &str)> {
    let bytes = s.as_bytes();
    let mut i = from;
    while i < bytes.len() {
        let start = i;
        let has_minus = bytes[i] == b'-';
        let mut cur = if has_minus { i + 1 } else { i };
        let prev_ok = start == 0 || {
            let p = bytes[start - 1];
            !is_ident_byte(p) && p != b'.'
        };
        if prev_ok && cur < bytes.len() && bytes[cur].is_ascii_digit() {
            while cur < bytes.len() && bytes[cur].is_ascii_digit() {
                cur += 1;
            }
            if bytes.get(cur) == Some(&b'.') && bytes.get(cur + 1).is_some_and(u8::is_ascii_digit) {
                cur += 1;
                while cur < bytes.len() && bytes[cur].is_ascii_digit() {
                    cur += 1;
                }
            }
            if matches!(bytes.get(cur), Some(b'e' | b'E')) {
                let mut exp_cur = cur + 1;
                if matches!(bytes.get(exp_cur), Some(b'+' | b'-')) {
                    exp_cur += 1;
                }
                if bytes.get(exp_cur).is_some_and(u8::is_ascii_digit) {
                    cur = exp_cur;
                    while cur < bytes.len() && bytes[cur].is_ascii_digit() {
                        cur += 1;
                    }
                }
            }
            if bytes.get(cur) == Some(&b'f')
                && (cur + 1 == bytes.len() || !is_ident_byte(bytes[cur + 1]))
            {
                return Some((start, cur + 1, &s[start..cur]));
            }
        }
        i += 1;
    }
    None
}

pub(super) fn scan_as_type_int_vars<'a>(rhs: &'a str, mut f: impl FnMut(&'a str)) {
    for (_, _, ty, inner) in find_as_type_calls(rhs) {
        if matches!(ty, "int" | "uint") && is_v_ident(inner) {
            f(inner);
        }
    }
}

pub(super) fn propagate_directed<'a>(
    seeds: HashSet<&'a str>,
    adj: &HashMap<&'a str, Vec<&'a str>>,
) -> HashSet<&'a str> {
    let mut seen = seeds;
    let mut stack: Vec<&'a str> = seen.iter().copied().collect();
    while let Some(cur) = stack.pop() {
        if let Some(nexts) = adj.get(cur) {
            for &nxt in nexts {
                if seen.insert(nxt) {
                    stack.push(nxt);
                }
            }
        }
    }
    seen
}

pub(super) fn propagate_bounded<'a>(
    seeds: HashSet<&'a str>,
    adj: &HashMap<&'a str, Vec<&'a str>>,
    max_hops: usize,
) -> HashSet<&'a str> {
    let mut seen = seeds;
    let mut queue: VecDeque<(&'a str, usize)> = seen.iter().copied().map(|v| (v, 0)).collect();
    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_hops {
            continue;
        }
        if let Some(nexts) = adj.get(cur) {
            for &nxt in nexts {
                if seen.insert(nxt) {
                    queue.push_back((nxt, depth + 1));
                }
            }
        }
    }
    seen
}

pub(super) fn propagate_until_clamped<'a>(
    seeds: HashSet<&'a str>,
    adj: &HashMap<&'a str, Vec<&'a str>>,
    stop_after: &HashSet<&'a str>,
) -> HashSet<&'a str> {
    let mut seen = seeds;
    let mut stack: Vec<&'a str> = seen.iter().copied().collect();
    while let Some(cur) = stack.pop() {
        if stop_after.contains(cur) {
            continue;
        }
        if let Some(nexts) = adj.get(cur) {
            for &nxt in nexts {
                if seen.insert(nxt) {
                    stack.push(nxt);
                }
            }
        }
    }
    seen
}
