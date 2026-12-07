//! Post-translation fragment shader FP16 (`half`) lowering pass.
//!
//! Lowers ALU-heavy fragment shader `dm_body_main0` bodies containing loops from
//! `float`/`float2..4` to `half`/`half2..4` while keeping texture coordinates,
//! depth/derivative/conversion inputs, epilogue (post-loop & `floor`/`fract`/
//! `trunc`/`ceil`) chains, non-bitcast descriptor loads, and true bitcasts in FP32.

use std::collections::{HashMap, HashSet, VecDeque};

use super::frag_fp16_rewrite;
use super::frag_fp16_scan::{
    collect_v_idents, find_as_type_calls, has_helper_fn_call, has_ident_call, is_ident_byte,
    is_v_ident, parse_float_decl, parse_half_decl, parse_temp_vec_def, parse_v_assign,
    scan_float_lits, scan_t_idents, scan_v_idents, split_top_level_commas,
};

/// Minimum scalar `float` declarations in `dm_body_main0` for lowering.
const MIN_FLOAT_SCALARS: usize = 250;
/// Minimum scalar `half` candidates after FP32 slicing to apply lowering.
const MIN_HALF_SCALARS: usize = 64;

/// Lower an eligible fragment shader's `dm_body_main0` temporaries from FP32 to FP16.
///
/// Returns `None` when the shader is ineligible or produces too few `half`
/// scalar candidates.
pub fn try_lower_frag_fp16(msl: &str) -> Option<String> {
    if !msl.contains("dm_body_main0(") {
        return None;
    }

    let lines: Vec<&str> = msl.lines().collect();
    let body_start = find_body_start(&lines)?;
    let frag_start = find_frag_start(&lines, body_start)?;
    if lines[body_start..frag_start]
        .iter()
        .any(|l| l.contains("dm_gmem"))
    {
        return None;
    }
    let last_loop_close = find_last_loop_close(&lines, body_start, frag_start);

    let depth_texs = collect_float_tex_decls(&lines, "depth2d");
    let cube_texs = collect_float_tex_decls(&lines, "texturecube");
    let mut float_scalars = HashSet::new();
    let mut float_vecs = HashMap::new();
    let mut existing_half = HashMap::new();
    let mut decl_line_idx = HashSet::new();
    let mut temp_defs = HashMap::new();
    let mut helper_temps = HashSet::new();

    for (i, &line) in lines.iter().enumerate().take(frag_start).skip(body_start) {
        let s = line.trim();
        if has_helper_fn_call(s)
            && let Some((lhs_part, _)) = s.split_once('=')
        {
            scan_t_idents(lhs_part, |tn| {
                helper_temps.insert(tn);
            });
        }
        if let Some((name, rhs)) = parse_temp_vec_def(s) {
            temp_defs.insert(name, rhs);
            continue;
        }
        if let Some((width, rest)) = parse_float_decl(s) {
            decl_line_idx.insert(i);
            for part in split_top_level_commas(rest) {
                let lhs = part.split('=').next().unwrap_or("").trim();
                if !is_v_ident(lhs) {
                    continue;
                }
                if width == 1 {
                    float_scalars.insert(lhs);
                } else {
                    float_vecs.insert(lhs, width);
                }
            }
        } else if let Some((width, rest)) = parse_half_decl(s) {
            decl_line_idx.insert(i);
            for part in split_top_level_commas(rest) {
                let lhs = part.split('=').next().unwrap_or("").trim();
                if is_v_ident(lhs) {
                    existing_half.insert(lhs, width);
                }
            }
        }
    }

    if float_scalars.len() < MIN_FLOAT_SCALARS {
        return None;
    }

    let is_float_var = |v: &str| float_scalars.contains(v) || float_vecs.contains_key(v);

    let mut adj_rev: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut adj_fwd: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut adj_copy: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut seeds_bwd: HashSet<&str> = HashSet::new();
    let mut seeds_fwd: HashSet<&str> = HashSet::new();
    let mut seeds_copy: HashSet<&str> = HashSet::new();
    let mut epilogue_pin: HashSet<&str> = HashSet::new();
    let mut denom_bwd_seeds: HashSet<&str> = HashSet::new();
    let mut overflow_fwd_seeds: HashSet<&str> = HashSet::new();
    let mut clamped_vars: HashSet<&str> = HashSet::new();
    let mut div_lhs: Vec<&str> = Vec::new();
    let mut true_bitcast_pin: HashSet<&str> = HashSet::new();
    let mut int_from_f: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut int_copy_adj: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut bitwise_ints: HashSet<&str> = HashSet::new();

    for (i, &line) in lines.iter().enumerate().take(frag_start).skip(body_start) {
        if decl_line_idx.contains(&i) {
            continue;
        }
        let s = line.trim();
        if s.contains("out.gl_FragDepth") {
            collect_v_idents(s, &mut seeds_bwd);
            continue;
        }
        if s.contains("as_type<") {
            for (_, _, _, inner) in find_as_type_calls(s) {
                collect_v_idents(inner, &mut seeds_copy);
            }
        }
        if s.contains("as_type<half")
            || s.contains("simd_shuffle")
            || has_helper_fn_call(s)
        {
            scan_v_idents(s, |v| {
                if is_float_var(v) {
                    true_bitcast_pin.insert(v);
                }
            });
        }
        if s.starts_with("out.") {
            collect_v_idents(s, &mut epilogue_pin);
        }
        if s.contains("isnan(") || s.contains("isinf(") || s.contains("0x7f800000u") {
            collect_v_idents(s, &mut seeds_bwd);
        }

        let Some((_, lhs_v, rhs)) = parse_v_assign(s) else {
            continue;
        };

        // True bitcast tracking for integer copies/bitwise consumers.
        let rhs_trim = rhs.trim();
        if !lhs_v.is_empty() && !s[lhs_v.len()..].starts_with('[') {
            scan_as_type_int_vars(rhs, |fv| {
                int_from_f.entry(lhs_v).or_default().push(fv);
            });
            if has_bitwise_or_buf_op(rhs) {
                collect_v_idents(rhs, &mut bitwise_ints);
            } else if is_v_ident(rhs_trim) {
                int_copy_adj.entry(lhs_v).or_default().push(rhs_trim);
                int_copy_adj.entry(rhs_trim).or_default().push(lhs_v);
            }
        }

        if last_loop_close.is_some_and(|lc| i >= lc) && is_float_var(lhs_v) {
            epilogue_pin.insert(lhs_v);
        } else if last_loop_close.is_none()
            && (rhs.contains(" / ")
                || rhs.contains("rsqrt(")
                || rhs.contains("log2(")
                || rhs.contains("exp2("))
        {
            if is_float_var(lhs_v) {
                epilogue_pin.insert(lhs_v);
                div_lhs.push(lhs_v);
            }
            collect_v_idents(rhs, &mut epilogue_pin);
            if rhs.contains(" / ") || rhs.contains("rsqrt(") {
                collect_v_idents(rhs, &mut denom_bwd_seeds);
            }
            if (rhs.contains(" / ") || rhs.contains("rsqrt(") || rhs.contains("exp2("))
                && is_float_var(lhs_v)
            {
                overflow_fwd_seeds.insert(lhs_v);
            }
        }
        if has_rounding_call(rhs) {
            epilogue_pin.insert(lhs_v);
            collect_rounding_arg_vars(rhs, &mut epilogue_pin);
        }

        if rhs.contains("as_type<") && !is_dw_float_load(rhs_trim) {
            if is_float_var(lhs_v) {
                seeds_copy.insert(lhs_v);
            }
            collect_v_idents(rhs, &mut seeds_copy);
        }

        if is_v_ident(rhs_trim) {
            if is_float_var(rhs_trim) && is_float_var(lhs_v) {
                adj_copy.entry(rhs_trim).or_default().push(lhs_v);
            }
        } else if let Some((b_true, b_false)) = parse_ternary_copy(rhs_trim) {
            for rv in [b_true, b_false] {
                if is_float_var(rv) {
                    adj_copy.entry(rv).or_default().push(lhs_v);
                }
            }
        }

        if !helper_temps.is_empty() && is_float_var(lhs_v) {
            scan_t_idents(rhs, |tn| {
                if helper_temps.contains(tn) {
                    true_bitcast_pin.insert(lhs_v);
                }
            });
        }

        if has_texture_op(rhs) {
            let is_cube = !cube_texs.is_empty() && cube_texs.iter().any(|ct| rhs_uses_tex(rhs, ct));
            scan_t_idents(rhs, |tn| {
                if let Some(def) = temp_defs.get(tn) {
                    collect_v_idents(def, if is_cube { &mut epilogue_pin } else { &mut seeds_bwd });
                }
            });
            collect_texture_arg_vars(
                rhs,
                (!is_cube).then_some(&mut seeds_bwd),
                &mut epilogue_pin,
            );
            if rhs.contains(".gather(")
                || (!rhs.contains(".sample_compare(") && depth_texs.iter().any(|dt| rhs.contains(dt)))
            {
                seeds_fwd.insert(lhs_v);
            }
            continue;
        }

        if !rhs.contains("as_type<") {
            scan_v_idents(rhs, |rv| {
                adj_rev.entry(lhs_v).or_default().push(rv);
                if is_float_var(rv) {
                    adj_fwd.entry(rv).or_default().push(lhs_v);
                }
            });
        }

        if rhs.contains("in.position") || rhs.contains("dfdx(") || rhs.contains("dfdy(") {
            collect_v_idents(rhs, &mut seeds_bwd);
        }
        if has_ident_call(rhs, "int") || has_ident_call(rhs, "uint") {
            collect_v_idents(rhs, &mut seeds_bwd);
        }
        let mut has_float_lit = false;
        let mut has_huge_lit = false;
        let mut has_subhalf_lit = false;
        scan_float_lits(rhs, |num_s| {
            has_float_lit = true;
            if let Ok(val) = num_s.parse::<f64>() {
                let aval = val.abs();
                if aval != 0.0 && aval > 60000.0 {
                    seeds_fwd.insert(lhs_v);
                }
                if aval > 1000.0 {
                    has_huge_lit = true;
                }
                if aval != 0.0 && aval < 6.1e-5 {
                    has_subhalf_lit = true;
                }
            }
        });
        if last_loop_close.is_none() && has_subhalf_lit {
            collect_v_idents(rhs, &mut denom_bwd_seeds);
            if is_float_var(lhs_v) {
                overflow_fwd_seeds.insert(lhs_v);
            }
        }
        if is_float_var(lhs_v)
            && (rhs.contains("saturate(")
                || (rhs.contains("clamp(") && has_float_lit && !has_huge_lit))
        {
            clamped_vars.insert(lhs_v);
        }
    }

    for dv in div_lhs {
        if let Some(consumers) = adj_fwd.get(dv) {
            for &c in consumers {
                epilogue_pin.insert(c);
                if let Some(ops) = adj_rev.get(c) {
                    for &op in ops {
                        epilogue_pin.insert(op);
                    }
                }
            }
        }
    }

    let bwd = propagate_directed(seeds_bwd, &adj_rev);
    let fwd = propagate_directed(seeds_fwd, &adj_fwd);
    let denom_bwd = propagate_bounded(denom_bwd_seeds, &adj_rev, 4);
    let overflow_fwd = propagate_until_clamped(overflow_fwd_seeds, &adj_fwd, &clamped_vars);

    let copy_seeds: HashSet<&str> = seeds_copy.into_iter().filter(|v| is_float_var(v)).collect();
    let copy_pin = propagate_directed(copy_seeds, &adj_copy);

    let bitwise_all = propagate_directed(bitwise_ints, &int_copy_adj);
    for (iv, fvs) in int_from_f {
        if bitwise_all.contains(iv) {
            for fv in fvs {
                if is_float_var(fv) {
                    true_bitcast_pin.insert(fv);
                }
            }
        }
    }
    let true_bitcast_pin = propagate_directed(true_bitcast_pin, &adj_copy);

    let mut fp32: HashSet<&str> = HashSet::new();
    fp32.extend(bwd);
    fp32.extend(fwd);
    fp32.extend(denom_bwd);
    fp32.extend(overflow_fwd);
    fp32.extend(copy_pin);
    fp32.extend(true_bitcast_pin);
    fp32.extend(epilogue_pin);

    let half_scalars: HashSet<&str> = float_scalars
        .iter()
        .copied()
        .filter(|v| !fp32.contains(v))
        .collect();
    if half_scalars.len() < MIN_HALF_SCALARS {
        return None;
    }

    let half_vecs: HashMap<&str, u8> = float_vecs
        .iter()
        .filter(|(k, _)| !fp32.contains(*k))
        .map(|(&k, &w)| (k, w))
        .collect();
    let mut half_all: HashSet<&str> = half_scalars;
    half_all.extend(half_vecs.keys().copied());

    Some(frag_fp16_rewrite::rewrite_body(
        &lines,
        body_start,
        frag_start,
        &decl_line_idx,
        &float_scalars,
        &float_vecs,
        &half_all,
        &half_vecs,
        &existing_half,
    ))
}

fn find_body_start(lines: &[&str]) -> Option<usize> {
    lines.iter().enumerate().find_map(|(i, &l)| {
        if !l.contains("dm_body_main0(") {
            return None;
        }
        let has_brace = l.contains('{') || lines.get(i + 1).is_some_and(|n| n.contains('{'));
        has_brace.then_some(i)
    })
}

fn find_frag_start(lines: &[&str], body_start: usize) -> Option<usize> {
    (body_start + 1..lines.len()).find(|&i| {
        let l = lines[i];
        l == "}"
            || l.starts_with("fragment ")
            || l.starts_with("[[early_fragment_tests]] fragment ")
            || l.starts_with("static main0_out_u ")
    })
}

fn find_last_loop_close(lines: &[&str], body_start: usize, frag_start: usize) -> Option<usize> {
    let mut loop_stack: Vec<bool> = Vec::new();
    let mut pending_loop = false;
    let mut last_close = None;
    for (i, &line) in lines.iter().enumerate().take(frag_start).skip(body_start) {
        let t = line.trim();
        let is_hdr = t == "do" || t.starts_with("while (") || t.starts_with("for (");
        let opens = t.bytes().filter(|&b| b == b'{').count();
        let closes = t.bytes().filter(|&b| b == b'}').count();
        if is_hdr && opens == 0 {
            pending_loop = true;
        }
        for _ in 0..opens {
            loop_stack.push(pending_loop || is_hdr);
            pending_loop = false;
        }
        for _ in 0..closes {
            if loop_stack.pop() == Some(true) {
                last_close = Some(i);
            }
        }
    }
    last_close
}

fn collect_float_tex_decls<'a>(lines: &[&'a str], prefix: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    for &l in lines {
        if let Some(pos) = l.find(prefix) {
            let after = &l[pos..];
            if let Some(gt) = after.find("<float>") {
                let rest = after[gt + "<float>".len()..].trim_start();
                let name_len = rest
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    .count();
                if name_len > 0 && rest[name_len..].trim_start().starts_with("[[id(") {
                    out.push(&rest[..name_len]);
                }
            }
        }
    }
    out
}

fn rhs_uses_tex(rhs: &str, name: &str) -> bool {
    let bytes = rhs.as_bytes();
    let mut from = 0;
    while let Some(rel) = rhs[from..].find(name) {
        let start = from + rel;
        let end = start + name.len();
        let prev_ok = start == 0 || !is_ident_byte(bytes[start - 1]);
        let next_ok = end == bytes.len() || !is_ident_byte(bytes[end]);
        if prev_ok && next_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

fn is_dw_float_load(rhs: &str) -> bool {
    if let Some(inner) = rhs
        .strip_prefix("as_type<float>(dw")
        .and_then(|r| r.strip_suffix(')'))
        && let Some((digits, comp)) = inner.split_once('.')
    {
        return !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && matches!(comp, "x" | "y" | "z" | "w");
    }
    if let Some(inner) = rhs
        .strip_prefix("as_type<float>(lm")
        .and_then(|r| r.strip_suffix("])"))
        && let Some((arr_idx, elem_idx)) = inner.split_once('[')
    {
        return !arr_idx.is_empty()
            && arr_idx.bytes().all(|b| b.is_ascii_digit())
            && !elem_idx.is_empty()
            && elem_idx.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

fn parse_ternary_copy(rhs: &str) -> Option<(&str, &str)> {
    let inner = rhs.strip_prefix('(')?.strip_suffix(')')?;
    let (cond, rest) = inner.split_once(" ? ")?;
    let (v_true, v_false) = rest.split_once(" : ")?;
    if is_v_ident(cond) && is_v_ident(v_true) && is_v_ident(v_false) {
        Some((v_true, v_false))
    } else {
        None
    }
}

fn has_bitwise_or_buf_op(rhs: &str) -> bool {
    const OPS: &[&str] = &[
        " & ",
        " | ",
        " ^ ",
        " << ",
        " >> ",
        "as_type<half",
        "_m0[",
        "sm0[",
        "lm0[",
    ];
    OPS.iter().any(|op| rhs.contains(op))
}

fn has_texture_op(rhs: &str) -> bool {
    rhs.contains(".sample")
        || rhs.contains(".gather")
        || rhs.contains(".read")
        || rhs.contains(".calculate_")
}

fn has_rounding_call(rhs: &str) -> bool {
    ["floor(", "fract(", "trunc(", "ceil("]
        .iter()
        .any(|fn_name| rhs.contains(fn_name))
}

fn collect_rounding_arg_vars<'a>(rhs: &'a str, out: &mut HashSet<&'a str>) {
    for name in ["floor", "fract", "trunc", "ceil"] {
        let needle = format!("{name}(");
        let mut idx = 0;
        while let Some(rel) = rhs[idx..].find(&needle) {
            let start = idx + rel;
            let prev_ok = start == 0 || !is_ident_byte(rhs.as_bytes()[start - 1]);
            let arg_start = start + needle.len();
            if prev_ok && let Some(close_rel) = rhs[arg_start..].find(')') {
                let inner = &rhs[arg_start..arg_start + close_rel];
                if !inner.contains('(') {
                    collect_v_idents(inner, out);
                }
            }
            idx = arg_start;
        }
    }
}

fn collect_texture_arg_vars<'a>(
    rhs: &'a str,
    mut bwd_out: Option<&mut HashSet<&'a str>>,
    lod_out: &mut HashSet<&'a str>,
) {
    let mut idx = 0;
    let bytes = rhs.as_bytes();
    while let Some(rel) = rhs[idx..].find('.') {
        let dot = idx + rel;
        let after = &rhs[dot + 1..];
        let matched = after.starts_with("sample(")
            || after.starts_with("sample_compare(")
            || after.starts_with("gather(")
            || after.starts_with("read(")
            || after.starts_with("calculate_");
        if matched && let Some(open_rel) = after.find('(') {
            let args_start = dot + 1 + open_rel + 1;
            let mut depth = 1usize;
            let mut end = bytes.len();
            for (k, &b) in bytes[args_start..].iter().enumerate() {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            end = args_start + k;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            for arg in split_top_level_commas(&rhs[args_start..end]) {
                let a = arg.trim();
                let dst = if a.starts_with("level(") || a.starts_with("bias(") {
                    &mut *lod_out
                } else {
                    bwd_out.as_deref_mut().unwrap_or(&mut *lod_out)
                };
                collect_v_idents(a, dst);
            }
        }
        idx = (dot + 1).min(bytes.len());
    }
}

fn scan_as_type_int_vars<'a>(rhs: &'a str, mut f: impl FnMut(&'a str)) {
    for (_, _, ty, inner) in find_as_type_calls(rhs) {
        if matches!(ty, "int" | "uint") && is_v_ident(inner) {
            f(inner);
        }
    }
}

fn propagate_directed<'a>(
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

fn propagate_bounded<'a>(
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

fn propagate_until_clamped<'a>(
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
