//! AST-text parsing, safety validation, and `sm0` read/write helpers for [`super::mesh_direct`].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

#[derive(Clone)]
pub(super) struct MemberDefault {
    pub(super) member: String,
    pub(super) ty: String,
    pub(super) inits: Vec<String>,
    pub(super) written_idx: Vec<usize>,
}

pub(super) struct WriteSite<'a> {
    pub(super) line: usize,
    pub(super) indent: &'a str,
    pub(super) base: &'a str,
    pub(super) off: usize,
    pub(super) rhs: &'a str,
    pub(super) depth: usize,
}

pub(super) struct VIdxGroup {
    pub(super) v_idx: String,
    pub(super) defs: Vec<(usize, usize)>,
    pub(super) writes: Vec<usize>,
}

pub(super) struct EpilogueInfo {
    pub(super) byte_map: BTreeMap<usize, (String, Option<char>)>,
    pub(super) defaults: Vec<MemberDefault>,
    pub(super) max_v: usize,
    pub(super) max_p: usize,
    pub(super) prim_byte: usize,
    pub(super) stride_bytes: usize,
    pub(super) idx_base: usize,
    pub(super) idx_end: usize,
}

pub(super) fn leading_ws(s: &str) -> &str {
    &s[..s.len() - s.trim_start().len()]
}

pub(super) fn is_var(s: &str) -> bool {
    s.strip_prefix('v')
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn strip_sm0_param_and_arg(text: &str) -> String {
    let mut s = text.to_string();
    while let Some(pos) = s.find(", threadgroup uint (&sm0)[") {
        let Some(end) = s[pos..].find(']') else {
            break;
        };
        s.replace_range(pos..pos + end + 1, "");
    }
    s.replace(", sm0)", ")")
}

pub(super) fn parse_sm0_write(line: &str) -> Option<&str> {
    let rest = line.trim().strip_prefix("sm0[as_type<int>(")?;
    let (var, rhs_part) = rest.split_once(")] = ")?;
    is_var(var).then_some(())?;
    rhs_part.strip_suffix(';')
}

fn parse_add_const(stmt: &str) -> Option<(&str, usize)> {
    let inner = stmt.split_once(" = (")?.1.strip_suffix(");")?;
    let (base, off_s) = inner.split_once(" + ")?;
    is_var(base).then_some(())?;
    Some((base, off_s.parse().ok()?))
}

pub(super) fn count_assigns<'a>(lines: &[&'a str]) -> HashMap<&'a str, usize> {
    let mut map = HashMap::new();
    for &l in lines {
        if let Some((lhs, _)) = l.trim_start().split_once(" = ")
            && is_var(lhs)
        {
            *map.entry(lhs).or_insert(0) += 1;
        }
    }
    map
}

fn has_call_arg(line: &str, var: &str) -> bool {
    let t = line.trim_start();
    if !t.starts_with("fn") && !t.starts_with("int t") {
        return false;
    }
    let Some(open) = t.find('(') else {
        return false;
    };
    t[open + 1..]
        .split(&[',', ')'][..])
        .any(|arg| arg.trim() == var)
}

fn is_stable_vidx(
    lines: &[&str],
    assigns: &HashMap<&str, usize>,
    v_idx: &str,
    def_i: usize,
) -> bool {
    match assigns.get(v_idx).copied().unwrap_or(0) {
        1 => true,
        0 => {
            lines[..def_i].iter().any(|l| has_call_arg(l, v_idx))
                && !lines[def_i..].iter().any(|l| has_call_arg(l, v_idx))
        }
        _ => false,
    }
}

fn find_unique_assign<'a>(lines: &[&'a str], var: &str) -> Option<(usize, &'a str)> {
    let mut found = None;
    for (i, &l) in lines.iter().enumerate() {
        if let Some((lhs, rhs)) = l.trim().split_once(" = ")
            && lhs == var
            && let Some(r) = rhs.strip_suffix(';')
        {
            if found.is_some() {
                return None;
            }
            found = Some((i, r));
        }
    }
    found
}

fn is_loop_header(trimmed: &str) -> bool {
    trimmed == "do" || trimmed.starts_with("while (") || trimmed.starts_with("for (")
}

fn has_ident_call(line: &str, name: &str) -> bool {
    let pat = format!("{name}(");
    line.match_indices(&pat).any(|(at, _)| {
        !line[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// Collects every `sm0` vertex/primitive write and validates that all `sm0` reads occur strictly
/// before the earliest write or byte-index helper call and outside any loop.
pub(super) fn collect_sm0_accesses<'a>(
    body_lines: &[&'a str],
    task: bool,
    uchar_fn: &str,
) -> Option<(Vec<WriteSite<'a>>, Vec<isize>, BTreeSet<usize>)> {
    let mut writes = Vec::new();
    let mut read_lines = BTreeSet::new();
    let mut depth: isize = 0;
    let mut depth_after = Vec::with_capacity(body_lines.len());
    let mut block_loops: Vec<bool> = Vec::new();
    let mut pending_loop = false;
    let mut first_uchar: Option<usize> = None;

    for (i, &l) in body_lines.iter().enumerate() {
        let trimmed = l.trim();
        let opens = l.matches('{').count();
        let closes = l.matches('}').count();
        for _ in 0..closes {
            depth -= 1;
            block_loops.pop();
        }
        if is_loop_header(trimmed) && opens == 0 {
            pending_loop = true;
        }
        for _ in 0..opens {
            depth += 1;
            let is_lp = pending_loop || is_loop_header(trimmed);
            pending_loop = false;
            block_loops.push(is_lp);
        }
        depth_after.push(depth);

        if first_uchar.is_none() && has_ident_call(l, uchar_fn) {
            first_uchar = Some(i);
        }

        let hits = l.matches("sm0[").count();
        if let Some(rhs) = parse_sm0_write(l) {
            if hits != 1 || i < 2 {
                return None;
            }
            let (base, off) = parse_add_const(body_lines[i - 2].trim())?;
            writes.push(WriteSite {
                line: i,
                indent: leading_ws(l),
                base,
                off,
                rhs,
                depth: usize::try_from(depth).ok()?,
            });
        } else if hits > 0 {
            if l.contains("&sm0") || trimmed.starts_with("sm0[") || block_loops.iter().any(|&b| b) {
                return None;
            }
            if !task && (hits != 1 || !l.contains("sm0[0]") || !read_lines.is_empty()) {
                return None;
            }
            read_lines.insert(i);
        }
    }

    let first_write = writes.iter().map(|w| w.line).chain(first_uchar).min()?;
    if read_lines.iter().any(|&r| r >= first_write) {
        return None;
    }
    (!writes.is_empty()).then_some((writes, depth_after, read_lines))
}

/// Rewrites all `sm0[...]` read expressions in one line into `dm_wg` or `dm_payload.w[...]`.
pub(super) fn rewrite_sm0_reads(line: &str, pay_words: usize) -> Option<(String, bool)> {
    let mut out = String::with_capacity(line.len() + 32);
    let mut pos = 0usize;
    let mut uses_payload = false;
    let bytes = line.as_bytes();
    while let Some(rel) = line[pos..].find("sm0[") {
        let start = pos + rel;
        if start > 0 {
            let prev = bytes[start - 1];
            if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'&' {
                return None;
            }
        }
        out.push_str(&line[pos..start]);
        let expr_start = start + 4;
        let mut bracket = 1u32;
        let mut k = expr_start;
        while k < bytes.len() && bracket > 0 {
            match bytes[k] {
                b'[' => bracket += 1,
                b']' => bracket -= 1,
                _ => {}
            }
            k += 1;
        }
        if bracket != 0 {
            return None;
        }
        let expr = line[expr_start..k - 1].trim();
        if expr.contains("sm0") {
            return None;
        }
        let const_str = expr
            .strip_suffix('u')
            .or_else(|| expr.strip_suffix('U'))
            .unwrap_or(expr);
        if let Ok(idx) = const_str.parse::<usize>() {
            if idx == 0 || idx == 4 {
                out.push_str("dm_wg");
            } else if idx >= 5 && idx < 4 + pay_words {
                uses_payload = true;
                let _ = write!(out, "dm_payload.w[{}u]", idx - 4);
            } else {
                out.push_str("0u");
            }
        } else {
            uses_payload = true;
            let _ = write!(
                out,
                "((uint({expr}) == 0u || uint({expr}) == 4u) ? dm_wg : ((uint({expr}) >= 4u && uint({expr}) < {end}u) ? dm_payload.w[uint({expr}) - 4u] : 0u))",
                end = 4 + pay_words
            );
        }
        pos = k;
    }
    out.push_str(&line[pos..]);
    Some((out, uses_payload))
}

pub(super) fn group_by_vidx(
    lines: &[&str],
    depth_after: &[isize],
    assigns: &HashMap<&str, usize>,
    writes: &[WriteSite<'_>],
    stride_bytes: usize,
    attr_count: usize,
) -> Option<(BTreeMap<String, VIdxGroup>, HashMap<String, String>)> {
    let mut by_base: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (wi, w) in writes.iter().enumerate() {
        by_base.entry(w.base).or_default().push(wi);
    }
    let mut groups: BTreeMap<String, VIdxGroup> = BTreeMap::new();
    let mut base_to_gid = HashMap::new();

    for (v_base, w_indices) in by_base {
        if assigns.get(v_base).copied() != Some(1) {
            return None;
        }
        let (def_i, base_rhs) = find_unique_assign(lines, v_base)?;
        let (va, vb) = base_rhs
            .strip_prefix('(')?
            .strip_suffix(')')?
            .split_once(" + ")?;
        let va_in = find_unique_assign(lines, va)?
            .1
            .strip_prefix("(as_type<int>(")?
            .strip_suffix(')')?;
        let (v_wave, factor) = if let Some((w, f)) = va_in.split_once(") * ") {
            (w, f.parse::<usize>().ok()?)
        } else if let Some((w, sh)) = va_in.split_once(") << ") {
            (w, 1usize.checked_shl(sh.parse().ok()?)?)
        } else {
            return None;
        };
        if factor != stride_bytes {
            return None;
        }
        let wave_rhs = find_unique_assign(lines, v_wave)?
            .1
            .strip_prefix("as_type<uint>(as_type<int>(")?
            .strip_suffix(" >> 5u))")?;
        let v_idx = wave_rhs
            .strip_prefix("as_type<uint>(")
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(wave_rhs);
        let v_shl = find_unique_assign(lines, vb)?
            .1
            .strip_prefix("(124 & ")?
            .strip_suffix(')')?;
        let shl_rhs = find_unique_assign(lines, v_shl)?
            .1
            .strip_prefix('(')?
            .strip_suffix(')')?;
        fn strip_int(s: &str) -> &str {
            s.strip_prefix("as_type<int>(")
                .and_then(|t| t.strip_suffix(')'))
                .unwrap_or(s)
        }
        let shl_idx = shl_rhs
            .split_once(" << ")
            .filter(|&(_, s)| s == "2" || s == "2u")
            .map(|(l, _)| strip_int(l))
            .or_else(|| {
                shl_rhs
                    .split_once(" * 4")
                    .filter(|&(_, suf)| suf.is_empty())
                    .map(|(l, _)| strip_int(l))
            });
        if shl_idx != Some(v_idx) || !is_stable_vidx(lines, assigns, v_idx, def_i) {
            return None;
        }
        let uniq_offs: BTreeSet<usize> = w_indices.iter().map(|&wi| writes[wi].off).collect();
        let complete = w_indices.len() == attr_count && uniq_offs.len() == attr_count;
        let gid = if complete && groups.contains_key(v_idx) {
            v_base.to_string()
        } else {
            v_idx.to_string()
        };
        let dp = usize::try_from(depth_after[def_i]).ok()?;
        base_to_gid.insert(v_base.to_string(), gid.clone());
        let g = groups.entry(gid).or_insert_with(|| VIdxGroup {
            v_idx: v_idx.to_string(),
            defs: Vec::new(),
            writes: Vec::new(),
        });
        g.defs.push((def_i, dp));
        g.writes.extend(w_indices);
    }
    Some((groups, base_to_gid))
}

pub(super) type LineVars<'a> = HashMap<usize, &'a str>;
pub(super) type EndEmitVars<'a> = HashMap<usize, (&'a str, &'a str)>;

pub(super) fn validate_vidx_groups<'a>(
    by_vidx: &'a BTreeMap<String, VIdxGroup>,
    sm0_writes: &[WriteSite<'_>],
    depth_after: &[isize],
    attr_count: usize,
) -> Option<(LineVars<'a>, EndEmitVars<'a>)> {
    let mut first_def_line = HashMap::new();
    let mut last_write_line = HashMap::new();
    let mut spans_by_vidx: HashMap<&'a str, Vec<(usize, usize)>> = HashMap::new();
    for (gid, grp) in by_vidx {
        let seen_offs: BTreeSet<usize> = grp.writes.iter().map(|&wi| sm0_writes[wi].off).collect();
        if seen_offs.len() != grp.writes.len() || seen_offs.len() != attr_count {
            return None;
        }
        let &(first_i, d0) = grp.defs.iter().min()?;
        let last_i = grp.writes.iter().map(|&wi| sm0_writes[wi].line).max()?;
        if grp.defs.iter().any(|&(_, dp)| dp != d0)
            || grp.writes.iter().any(|&wi| sm0_writes[wi].depth != d0)
            || depth_after[first_i..=last_i]
                .iter()
                .any(|&dp| dp < d0 as isize)
        {
            return None;
        }
        if first_def_line.insert(first_i, gid.as_str()).is_some()
            || last_write_line
                .insert(last_i, (gid.as_str(), grp.v_idx.as_str()))
                .is_some()
        {
            return None;
        }
        spans_by_vidx
            .entry(grp.v_idx.as_str())
            .or_default()
            .push((first_i, last_i));
    }
    for mut spans in spans_by_vidx.into_values() {
        if spans.len() > 1 {
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[0].1 >= w[1].0) {
                return None;
            }
        }
    }
    Some((first_def_line, last_write_line))
}

/// Finds the primitive index/count byte store helper (`((threadgroup uchar*)&sm0[0])[uint(a0)] = ...`).
pub(super) fn find_uchar_fn(head_pre: &str) -> Option<(String, String)> {
    let needle = "((threadgroup uchar*)&sm0[0])[uint(a0)] = uchar(uint(a1));";
    let pos = head_pre.find(needle)?;
    let brace_open = head_pre[..pos].rfind("\n{")?;
    if !head_pre[brace_open + 2..pos].trim().is_empty() {
        return None;
    }
    let sig_start = head_pre[..brace_open].rfind('\n').map_or(0, |i| i + 1);
    let sig = &head_pre[sig_start..brace_open];
    let fn_name = sig.split_once("void ")?.1.split('(').next()?.trim();
    if !fn_name.starts_with("fn") || !fn_name[2..].bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let brace_end = head_pre[pos..].find("\n}")? + pos + 2;
    if head_pre[pos + needle.len()..brace_end].trim() != "}" {
        return None;
    }
    let end = if head_pre[brace_end..].starts_with('\n') {
        brace_end + 1
    } else {
        brace_end
    };
    Some((fn_name.to_string(), head_pre[sig_start..end].to_string()))
}

pub(super) fn try_inline_uchar_call(
    line: &str,
    uchar_fn: &str,
    idx_base: usize,
    idx_end: usize,
    prim_byte: usize,
) -> Option<String> {
    let ind = leading_ws(line);
    let args_s = line
        .trim()
        .strip_prefix(&format!("{uchar_fn}("))?
        .strip_suffix(");")?;
    let mut parts = args_s.split(", ");
    let (a0, a1) = (parts.next()?.trim(), parts.next()?.trim());
    (is_var(a0) && is_var(a1)).then(|| {
        format!(
            "{ind}{{ uint dm_u = uint({a0}); if (dm_u >= {idx_base}u && dm_u < {idx_end}u) dm_out.set_index(dm_u - {idx_base}u, uint({a1}) & 0xffu); else if (dm_u == {prim_byte}u) dm_np = uint({a1}) & 0xffu; }}"
        )
    })
}

fn dm_mem_word(expr: &str) -> Option<usize> {
    expr.strip_prefix("as_type<float>(dm_mem[b + ")?
        .strip_suffix("u])")?
        .parse()
        .ok()
}

pub(super) fn parse_epilogue(defs_block: &str, main0_sec: &str) -> Option<EpilogueInfo> {
    let mt_rest = defs_block
        .split_once("using dm_mesh_t = metal::mesh<dm_vertex_t, void, ")?
        .1;
    let (mv_s, mp_s) = mt_rest
        .split_once(", metal::topology::triangle>;")?
        .0
        .split_once(", ")?;
    let (max_v, max_p) = (mv_s.parse::<usize>().ok()?, mp_s.parse::<usize>().ok()?);

    let (pw_s, mp2_rest) = main0_sec
        .split_once("uint np = min(dm_mem[")?
        .1
        .split_once("] >> 24, ")?;
    let prim_w: usize = pw_s.parse().ok()?;
    if mp2_rest.split_once("u);")?.0.parse::<usize>().ok()? != max_p {
        return None;
    }

    let b_line = main0_sec.split_once("uint b = ")?.1.lines().next()?;
    let (vb_s, stride_rest) = b_line.split_once("u + (n / 32u) * ")?;
    let vert_base_words: usize = vb_s.parse().ok()?;
    let stride_words: usize = stride_rest.split_once("u + n % 32u;")?.0.parse().ok()?;
    let idx_base: usize = main0_sec
        .split_once("uint at = ")?
        .1
        .lines()
        .next()?
        .strip_suffix("u + n;")?
        .parse()
        .ok()?;

    let ep_block = main0_sec
        .split_once("dm_vertex_t v;\n")?
        .1
        .split_once("\n        v.position.z =")?
        .0;
    let comps = ['x', 'y', 'z', 'w'];
    let mut byte_map = BTreeMap::new();
    let mut defaults = Vec::new();

    for line in ep_block.lines().map(str::trim).filter(|t| !t.is_empty()) {
        let (lhs, rhs) = line.strip_suffix(';')?.split_once(" = ")?;
        let member = lhs.strip_prefix("v.")?.to_string();
        if let Some(w) = dm_mem_word(rhs) {
            byte_map.insert(vert_base_words * 4 + w * 4, (member.clone(), None));
            defaults.push(MemberDefault {
                member,
                ty: "float".into(),
                inits: vec!["0.0f".into()],
                written_idx: vec![0],
            });
            continue;
        }
        let (dim, ty, inner) = [(4, "float4"), (3, "float3"), (2, "float2")]
            .into_iter()
            .find_map(|(d, t)| {
                Some((d, t, rhs.strip_prefix(&format!("{t}("))?.strip_suffix(')')?))
            })?;
        let parts: Vec<&str> = inner.split(", ").collect();
        if parts.len() != dim {
            return None;
        }
        let (mut inits, mut written_idx) = (Vec::with_capacity(dim), Vec::new());
        for (idx, part) in parts.into_iter().enumerate() {
            if let Some(w) = dm_mem_word(part) {
                byte_map.insert(
                    vert_base_words * 4 + w * 4,
                    (member.clone(), Some(comps[idx])),
                );
                inits.push("0.0f".to_string());
                written_idx.push(idx);
            } else {
                inits.push(part.to_string());
            }
        }
        defaults.push(MemberDefault {
            member,
            ty: ty.to_string(),
            inits,
            written_idx,
        });
    }

    Some(EpilogueInfo {
        byte_map,
        defaults,
        max_v,
        max_p,
        prim_byte: prim_w * 4 + 3,
        stride_bytes: stride_words * 4,
        idx_base,
        idx_end: idx_base + max_p * 3,
    })
}
