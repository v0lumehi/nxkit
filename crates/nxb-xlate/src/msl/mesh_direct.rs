//! Direct mesh output transformation (`dm_out.set_vertex` / `dm_out.set_index`).
//!
//! When a mesh shader (taskless or task-driven without `dm_prim_t`) writes every vertex attribute unconditionally into
//! write-only stage memory (`sm0` read only before the first stage-memory write and outside loops) grouped cleanly by
//! SSA vertex index and emits primitives via byte stores, staging through `threadgroup uint dm_mem[N]` collapses to a
//! single `threadgroup uint dm_np;`.

use std::collections::BTreeSet;
use std::fmt::Write;

use super::mesh_direct_parse::{
    MemberDefault, collect_sm0_accesses, count_assigns, find_uchar_fn, group_by_vidx, leading_ws,
    parse_epilogue, rewrite_sm0_reads, strip_sm0_param_and_arg, try_inline_uchar_call,
    validate_vidx_groups,
};
use crate::job::MeshStage;

/// Attempts to rewrite a mesh shader library from `dm_mem[N]` staging to direct `dm_out` emission.
pub(super) fn try_direct_mesh(msl: &str, m: &MeshStage, narrow: bool) -> Option<String> {
    if m.kind != "ms" || msl.contains("dm_prim_t") {
        return None;
    }
    let pay_words = ((m.payload + 3) >> 2) as usize;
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

    let (uchar_fn, uchar_def) = find_uchar_fn(head_pre)?;
    let (sm0_writes, depth_after, read_lines) =
        collect_sm0_accesses(&body_lines, m.task, &uchar_fn)?;
    let info = parse_epilogue(defs_block, main0_sec)?;
    if sm0_writes
        .iter()
        .any(|w| !info.byte_map.contains_key(&w.off))
    {
        return None;
    }

    let assigns = count_assigns(&body_lines);
    let (by_vidx, base_to_gid) = group_by_vidx(
        &body_lines,
        &depth_after,
        &assigns,
        &sm0_writes,
        info.stride_bytes,
        info.byte_map.len(),
    )?;
    let (first_def_line, last_write_line) =
        validate_vidx_groups(&by_vidx, &sm0_writes, &depth_after, info.byte_map.len())?;

    let (defs_new, defaults, narrowed) = if narrow {
        narrow_vertex_fields(defs_block, info.defaults)
    } else {
        (defs_block.to_string(), info.defaults, BTreeSet::new())
    };
    let write_by_line: std::collections::HashMap<usize, usize> = sm0_writes
        .iter()
        .enumerate()
        .map(|(i, w)| (w.line, i))
        .collect();

    let mut new_body = String::with_capacity(body_stmts.len());
    let mut uses_payload = false;
    for (i, &l) in body_lines.iter().enumerate() {
        if let Some(&gid) = first_def_line.get(&i) {
            emit_vertex_init(&mut new_body, leading_ws(l), gid, &defaults);
            new_body.push_str(l);
            new_body.push('\n');
            continue;
        }
        if let Some(&wi) = write_by_line.get(&i) {
            let w = &sm0_writes[wi];
            let gid = base_to_gid.get(w.base)?.as_str();
            let (member, comp) = &info.byte_map[&w.off];
            match (comp, narrowed.contains(member)) {
                (Some(c), false) => {
                    let _ = writeln!(
                        new_body,
                        "{}dv_{gid}.{member}.{c} = as_type<float>({});",
                        w.indent, w.rhs
                    );
                }
                _ => {
                    let _ = writeln!(
                        new_body,
                        "{}dv_{gid}.{member} = as_type<float>({});",
                        w.indent, w.rhs
                    );
                }
            }
            if let Some(&(end_gid, end_vidx)) = last_write_line.get(&i) {
                let _ = writeln!(
                    new_body,
                    "{0}if (dm_remap_z) dv_{end_gid}.position.z = fma(dv_{end_gid}.position.z, 0.5, dv_{end_gid}.position.w * 0.5);\n\
                     {0}if (uint({end_vidx}) < {1}u) dm_out.set_vertex(uint({end_vidx}), dv_{end_gid});",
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
        if read_lines.contains(&i) {
            let (rewritten, line_payload) = rewrite_sm0_reads(l, pay_words)?;
            uses_payload |= line_payload;
            new_body.push_str(&rewritten);
        } else {
            new_body.push_str(l);
        }
        new_body.push('\n');
    }

    let head_no_uchar = head_pre.replacen(&uchar_def, "", 1);
    if head_no_uchar.contains(&format!("{uchar_fn}(")) {
        return None;
    }
    let head_clean = strip_sm0_param_and_arg(&head_no_uchar);
    let body_sig_clean = strip_sm0_param_and_arg(body_sig);
    let new_body_clean = strip_sm0_param_and_arg(&new_body);
    let payload_param = if uses_payload {
        ", const object_data dm_payload_t& dm_payload"
    } else {
        ""
    };
    let entry_main0 = rewrite_entry(main0_sec, true, info.max_p, uses_payload)?;
    let entry_main0z = rewrite_entry(&main0z_sec, false, info.max_p, uses_payload)?;

    let mut out = String::with_capacity(msl.len());
    let _ = write!(
        out,
        "{head_clean}{defs_new}\ntemplate<bool dm_remap_z>\n\
         {body_marker}{body_sig_clean}, dm_mesh_t dm_out, threadgroup uint& dm_np, uint dm_wg{payload_param})\n\
         {new_body_clean}\n{entry_main0}\n{entry_main0z}"
    );
    (!out.contains("sm0")).then_some(out)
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

fn rewrite_entry(sec: &str, remap_z: bool, max_p: usize, uses_payload: bool) -> Option<String> {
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

    let setup_slice = &sec[decl_pos..body_call_pos];
    let lid_0 = setup_slice.rfind(" == 0u)")?;
    let wg_rest = setup_slice[lid_0..].split_once("] = ")?.1;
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
    let payload_arg = if uses_payload { ", dm_payload" } else { "" };

    Some(format!(
        "{sig_line}\n{{\n{prelude}    threadgroup uint dm_np;\n    if ({lid} == 0u) dm_np = 0u;\n\
         \x20   dm_body_main0<{remap_z}>({call_args}, dm_out, dm_np, {wg_expr}{payload_arg});\n    {sync}\n\
         \x20   if ({lid} == 0u) dm_out.set_primitive_count(min(dm_np, {max_p}u));\n}}\n"
    ))
}
