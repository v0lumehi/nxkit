//! Direct mesh output transformation for taskless mesh shaders (`dm_out.set_vertex` / `dm_out.set_index`).
//!
//! When a taskless mesh shader writes every vertex attribute unconditionally into write-only stage memory
//! (`sm0` read at word 0 only for the workgroup index) grouped cleanly by SSA vertex index and emits primitives via
//! byte stores, staging through `threadgroup uint dm_mem[N]` collapses to a single `threadgroup uint dm_np;`.

use crate::job::MeshStage;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

#[derive(Clone)]
struct MemberDefault {
    member: String,
    ty: String,
    inits: Vec<String>,
    written_idx: Vec<usize>,
}

struct WriteSite<'a> {
    line: usize,
    indent: &'a str,
    base: &'a str,
    off: usize,
    rhs: &'a str,
    depth: usize,
}

struct VIdxGroup {
    defs: Vec<(usize, usize)>,
    writes: Vec<usize>,
}

struct EpilogueInfo {
    byte_map: BTreeMap<usize, (String, Option<char>)>,
    defaults: Vec<MemberDefault>,
    max_v: usize,
    max_p: usize,
    prim_byte: usize,
    stride_bytes: usize,
    idx_base: usize,
    idx_end: usize,
}

/// Attempts to rewrite a taskless mesh shader library from `dm_mem[N]` staging to direct `dm_out` emission.
pub(super) fn try_direct_mesh(msl: &str, m: &MeshStage, narrow: bool) -> Option<String> {
    if m.task || msl.contains("dm_prim_t") {
        return None;
    }
    let body_marker = "static inline __attribute__((always_inline)) void dm_body_main0(";
    let defs_marker = if msl.contains("struct dm_payload_t") {
        "struct dm_payload_t"
    } else {
        "struct dm_vertex_t"
    };
    let (head_pre, rest_from_body) = msl.split_once(body_marker)?;
    let (body_with_sig, rest_from_defs) = rest_from_body.split_once(defs_marker)?;
    let defs_and_tail = format!("{defs_marker}{rest_from_defs}");
    let (defs_block, tail_all) = defs_and_tail.split_once("[[mesh]] void main0(")?;
    let tail_main0 = format!("[[mesh]] void main0({tail_all}");
    let (main0_sec, main0z_rest) = tail_main0.split_once("[[mesh]] void main0_z(")?;
    let main0z_sec = format!("[[mesh]] void main0_z({main0z_rest}");

    let sig_end = body_with_sig.find(")\n{")?;
    let body_sig = &body_with_sig[..sig_end];
    let body_stmts = &body_with_sig[sig_end + 1..];
    let body_lines: Vec<&str> = body_stmts.lines().collect();

    let (sm0_writes, depth_after) = collect_sm0_writes(&body_lines)?;
    let info = parse_epilogue(defs_block, main0_sec)?;
    if sm0_writes
        .iter()
        .any(|w| !info.byte_map.contains_key(&w.off))
    {
        return None;
    }

    let (uchar_fn, uchar_def) = find_uchar_fn(head_pre)?;
    let assigns = count_assigns(&body_lines);
    let (by_vidx, base_to_vidx) = group_by_vidx(
        &body_lines,
        &depth_after,
        &assigns,
        &sm0_writes,
        info.stride_bytes,
    )?;
    let (first_def_line, last_write_line) =
        validate_vidx_groups(&by_vidx, &sm0_writes, &depth_after, info.byte_map.len())?;

    let (defs_new, defaults, narrowed) = if narrow {
        narrow_vertex_fields(defs_block, info.defaults)
    } else {
        (defs_block.to_string(), info.defaults, BTreeSet::new())
    };
    let write_by_line: HashMap<usize, usize> = sm0_writes
        .iter()
        .enumerate()
        .map(|(i, w)| (w.line, i))
        .collect();

    let mut new_body = String::with_capacity(body_stmts.len());
    for (i, &l) in body_lines.iter().enumerate() {
        if let Some(&v_idx) = first_def_line.get(&i) {
            emit_vertex_init(&mut new_body, leading_ws(l), v_idx, &defaults);
            new_body.push_str(l);
            new_body.push('\n');
            continue;
        }
        if let Some(&wi) = write_by_line.get(&i) {
            let w = &sm0_writes[wi];
            let v_idx = base_to_vidx.get(w.base)?.as_str();
            let (member, comp) = &info.byte_map[&w.off];
            match (comp, narrowed.contains(member)) {
                (Some(c), false) => {
                    let _ = writeln!(
                        new_body,
                        "{}dv_{v_idx}.{member}.{c} = as_type<float>({});",
                        w.indent, w.rhs
                    );
                }
                _ => {
                    let _ = writeln!(
                        new_body,
                        "{}dv_{v_idx}.{member} = as_type<float>({});",
                        w.indent, w.rhs
                    );
                }
            }
            if let Some(&end_vidx) = last_write_line.get(&i) {
                let _ = writeln!(
                    new_body,
                    "{0}if (dm_remap_z) dv_{end_vidx}.position.z = fma(dv_{end_vidx}.position.z, 0.5, dv_{end_vidx}.position.w * 0.5);\n\
                     {0}if (uint({end_vidx}) < {1}u) dm_out.set_vertex(uint({end_vidx}), dv_{end_vidx});",
                    w.indent, info.max_v
                );
            }
            continue;
        }
        if let Some(inlined) =
            try_inline_uchar_call(l, &uchar_fn, info.idx_base, info.idx_end, info.prim_byte)
        {
            new_body.push_str(&inlined);
            new_body.push('\n');
            continue;
        }
        if l.contains(&format!("{uchar_fn}(")) {
            return None;
        }
        new_body.push_str(&if l.contains("sm0[0]") {
            l.replace("sm0[0]", "dm_wg")
        } else {
            l.to_string()
        });
        new_body.push('\n');
    }

    let head_no_uchar = head_pre.replacen(&uchar_def, "", 1);
    if head_no_uchar.contains(&format!("{uchar_fn}(")) {
        return None;
    }
    let head_clean = strip_sm0_param_and_arg(&head_no_uchar);
    let body_sig_clean = strip_sm0_param_and_arg(body_sig);
    let new_body_clean = strip_sm0_param_and_arg(&new_body);
    let entry_main0 = rewrite_entry(main0_sec, true, info.max_p)?;
    let entry_main0z = rewrite_entry(&main0z_sec, false, info.max_p)?;

    let mut out = String::with_capacity(msl.len());
    let _ = write!(
        out,
        "{head_clean}{defs_new}\ntemplate<bool dm_remap_z>\n\
         {body_marker}{body_sig_clean}, dm_mesh_t dm_out, threadgroup uint& dm_np, uint dm_wg)\n\
         {new_body_clean}\n{entry_main0}\n{entry_main0z}"
    );
    Some(out)
}

fn collect_sm0_writes<'a>(body_lines: &[&'a str]) -> Option<(Vec<WriteSite<'a>>, Vec<isize>)> {
    let mut sm0_tot = 0usize;
    let mut writes = Vec::new();
    let mut depth: isize = 0;
    let mut depth_after = Vec::with_capacity(body_lines.len());
    for (i, &l) in body_lines.iter().enumerate() {
        depth += l.matches('{').count() as isize - l.matches('}').count() as isize;
        depth_after.push(depth);
        let hits = l.matches("sm0[").count();
        sm0_tot += hits;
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
        } else if hits > 0
            && (l.trim_start().starts_with("sm0[") || hits != 1 || !l.contains("sm0[0]"))
        {
            return None;
        }
    }
    (!writes.is_empty() && sm0_tot - writes.len() <= 1).then_some((writes, depth_after))
}

type LineVars<'a> = HashMap<usize, &'a str>;

fn validate_vidx_groups<'a>(
    by_vidx: &'a BTreeMap<String, VIdxGroup>,
    sm0_writes: &[WriteSite<'_>],
    depth_after: &[isize],
    attr_count: usize,
) -> Option<(LineVars<'a>, LineVars<'a>)> {
    let mut first_def_line = HashMap::new();
    let mut last_write_line = HashMap::new();
    for (v_idx, grp) in by_vidx {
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
        first_def_line.insert(first_i, v_idx.as_str());
        last_write_line.insert(last_i, v_idx.as_str());
    }
    Some((first_def_line, last_write_line))
}

fn leading_ws(s: &str) -> &str {
    &s[..s.len() - s.trim_start().len()]
}

fn strip_sm0_param_and_arg(text: &str) -> String {
    let mut s = text.to_string();
    while let Some(pos) = s.find(", threadgroup uint (&sm0)[") {
        let Some(end) = s[pos..].find(']') else { break };
        s.replace_range(pos..pos + end + 1, "");
    }
    s.replace(", sm0)", ")")
}

fn is_var(s: &str) -> bool {
    s.strip_prefix('v')
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

fn parse_sm0_write(line: &str) -> Option<&str> {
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

fn count_assigns<'a>(lines: &[&'a str]) -> HashMap<&'a str, usize> {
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

fn group_by_vidx(
    lines: &[&str],
    depth_after: &[isize],
    assigns: &HashMap<&str, usize>,
    writes: &[WriteSite<'_>],
    stride_bytes: usize,
) -> Option<(BTreeMap<String, VIdxGroup>, HashMap<String, String>)> {
    let mut by_base: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (wi, w) in writes.iter().enumerate() {
        by_base.entry(w.base).or_default().push(wi);
    }
    let mut by_vidx: BTreeMap<String, VIdxGroup> = BTreeMap::new();
    let mut base_to_vidx = HashMap::new();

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
        let v_idx = find_unique_assign(lines, v_wave)?
            .1
            .strip_prefix("as_type<uint>(as_type<int>(as_type<uint>(")?
            .strip_suffix(") >> 5u))")?;
        let v_shl = find_unique_assign(lines, vb)?
            .1
            .strip_prefix("(124 & ")?
            .strip_suffix(')')?;
        let (idx2, sh2) = find_unique_assign(lines, v_shl)?
            .1
            .strip_prefix('(')?
            .strip_suffix(')')?
            .split_once(" << ")?;
        if idx2 != v_idx || (sh2 != "2" && sh2 != "2u") || assigns.get(v_idx).copied() != Some(1) {
            return None;
        }
        let dp = usize::try_from(depth_after[def_i]).ok()?;
        base_to_vidx.insert(v_base.to_string(), v_idx.to_string());
        let g = by_vidx
            .entry(v_idx.to_string())
            .or_insert_with(|| VIdxGroup {
                defs: Vec::new(),
                writes: Vec::new(),
            });
        g.defs.push((def_i, dp));
        g.writes.extend(w_indices);
    }
    Some((by_vidx, base_to_vidx))
}

fn find_uchar_fn(head_pre: &str) -> Option<(String, String)> {
    let needle = "((threadgroup uchar*)&sm0[0])[uint(a0)] = uchar(uint(a1));";
    let pos = head_pre.find(needle)?;
    let sig_start = head_pre[..pos]
        .rfind("\nvoid fn")
        .map(|i| i + 1)
        .or_else(|| head_pre[..pos].starts_with("void fn").then_some(0))?;
    let brace_end = head_pre[pos..].find("\n}")? + pos + 2;
    let end = if head_pre[brace_end..].starts_with('\n') {
        brace_end + 1
    } else {
        brace_end
    };
    let fn_name = head_pre[sig_start + 5..].split('(').next()?;
    if !fn_name.starts_with("fn") || head_pre[pos + needle.len()..brace_end].trim() != "}" {
        return None;
    }
    Some((fn_name.to_string(), head_pre[sig_start..end].to_string()))
}

fn try_inline_uchar_call(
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
    (is_var(a0) && is_var(a1)).then(|| format!(
        "{ind}{{ uint dm_u = uint({a0}); if (dm_u >= {idx_base}u && dm_u < {idx_end}u) dm_out.set_index(dm_u - {idx_base}u, uint({a1}) & 0xffu); else if (dm_u == {prim_byte}u) dm_np = uint({a1}) & 0xffu; }}"
    ))
}

fn dm_mem_word(expr: &str) -> Option<usize> {
    expr.strip_prefix("as_type<float>(dm_mem[b + ")?
        .strip_suffix("u])")?
        .parse()
        .ok()
}

fn parse_epilogue(defs_block: &str, main0_sec: &str) -> Option<EpilogueInfo> {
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

fn narrow_vertex_fields(
    defs_block: &str,
    mut defaults: Vec<MemberDefault>,
) -> (String, Vec<MemberDefault>, BTreeSet<String>) {
    let metal_std = ["0.0", "0.0", "0.0", "1.0"];
    let mut defs_out = defs_block.to_string();
    let mut narrowed = BTreeSet::new();
    for d in &mut defaults {
        if d.member == "position" || d.ty != "float4" || d.written_idx.is_empty() {
            continue;
        }
        let max_i = *d.written_idx.iter().max().unwrap_or(&3);
        if max_i >= 3 || ((max_i + 1)..4).any(|j| d.inits[j] != metal_std[j]) {
            continue;
        }
        let new_ty = if max_i == 0 {
            "float".into()
        } else {
            format!("float{}", max_i + 1)
        };
        let old_pat = format!("    float4 {} [[user(", d.member);
        if defs_out.contains(&old_pat) {
            defs_out =
                defs_out.replacen(&old_pat, &format!("    {new_ty} {} [[user(", d.member), 1);
            d.ty = new_ty;
            d.inits.truncate(max_i + 1);
            if max_i == 0 {
                narrowed.insert(d.member.clone());
            }
        }
    }
    (defs_out, defaults, narrowed)
}

fn emit_vertex_init(out: &mut String, indent: &str, v_idx: &str, defaults: &[MemberDefault]) {
    let _ = writeln!(out, "{indent}dm_vertex_t dv_{v_idx};");
    for d in defaults {
        if d.ty == "float" {
            let _ = writeln!(out, "{indent}dv_{v_idx}.{} = {};", d.member, d.inits[0]);
        } else {
            let _ = writeln!(
                out,
                "{indent}dv_{v_idx}.{} = {}({});",
                d.member,
                d.ty,
                d.inits.join(", ")
            );
        }
    }
}

fn rewrite_entry(sec: &str, remap_z: bool, max_p: usize) -> Option<String> {
    let sig_line = sec.lines().next()?;
    let body_start = sec.find("{\n")? + 2;
    let decl_pos = sec.find("    threadgroup uint dm_mem[")?;
    let prelude = &sec[body_start..decl_pos];
    let body_call_pos = sec.find("    dm_body_main0(")?;
    let call_args = sec[body_call_pos..]
        .lines()
        .next()?
        .strip_prefix("    dm_body_main0(")?
        .strip_suffix(", dm_mem);")?;

    let wg_rest = sec[decl_pos..body_call_pos].split_once("] = ")?.1;
    let wg_expr = wg_rest
        .split_once("; dm_mem[")
        .or_else(|| wg_rest.split_once("; }"))
        .or_else(|| wg_rest.split_once(';'))
        .map(|(a, _)| a)?;

    let set_prim_at = sec.find(" == 0u) dm_out.set_primitive_count(np);")?;
    let lid = &sec[sec[..set_prim_at].rfind("if (")? + 4..set_prim_at];
    let sync = if sec.contains("simdgroup_barrier(mem_flags::mem_threadgroup);") {
        "simdgroup_barrier(mem_flags::mem_threadgroup);"
    } else {
        "threadgroup_barrier(mem_flags::mem_threadgroup);"
    };

    Some(format!(
        "{sig_line}\n{{\n{prelude}    threadgroup uint dm_np;\n    if ({lid} == 0u) dm_np = 0u;\n\
         \x20   dm_body_main0<{remap_z}>({call_args}, dm_out, dm_np, {wg_expr});\n    {sync}\n\
         \x20   if ({lid} == 0u) dm_out.set_primitive_count(min(dm_np, {max_p}u));\n}}\n"
    ))
}
