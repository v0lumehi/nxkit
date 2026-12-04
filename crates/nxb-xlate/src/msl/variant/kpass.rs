//! Kernel-pass (`_bk`) compute libraries for vertex and fragment stages (`docs/design/kernel-passes.md`).
//!
//! Decoupled 2-stage compute execution eliminates `(vs, fs)` pair combinatorics:
//! - A vertex shader's `_bk` library emits `kernel void main0_kp(...)` that evaluates `3..=6` vertices (using
//!   `dm_fetch` vertex pulling when it has vertex inputs) and writes `gl_Position` + `loc0..loc31` into a scratch
//!   buffer at stride 33 `float4`s per vertex.
//! - A fragment shader's `_bk` library emits `kernel void main0_kp(...)` that runs in Morton 2x2 quads (`64x1x1`
//!   threadgroups), rasterizes 1..=2 triangles with exact top-left fill and perspective-correct interpolation,
//!   computes quad derivatives via `quad_shuffle_xor` for `dfdx`/`dfdy`/implicit texture LOD, runs `dm_body_main0`,
//!   and writes `1..=4` `texture2d<float, access::read_write>` targets with optional read-modify-write NVN blending.

use super::super::args::{Res, SET_NAME, SET_TYPE};
use super::super::emit::{Em, Options, R, Shader, Shared};
use super::super::entry::{EntryName, Form, entry_text, shared_params};
use super::super::facts_ps::KILL;
use super::super::io::Plan;
use super::super::library::helper_functions;
use super::super::prelude;
use super::super::usage::Usage;
use super::pull;
use crate::front::msl_entry::Structured;
use crate::ir::Inst;
use crate::structured::ast::Kind as NodeKind;
use crate::structured::walk::for_each_node;
use nxb_pyjson::Value;
use std::fmt::Write;

/// Buffer slot for `dm_kp_vs_t` / `dm_kp_fs_t` parameter blocks.
pub const KP_SLOT: u32 = 15;
/// Stride in `float4`s per vertex in the `kpass` intermediate vertex buffer (`gl_Position` + `loc0..loc31`).
pub const VERTEX_STRIDE: u32 = 33;
/// Maximum colour targets supported by `kpass`.
pub const MAX_TARGETS: u32 = 4;

const KPASS_VS_STRUCT: &str = "struct dm_kp_vs_t {\n\
    device float4* out;\n\
    const device uchar* idx;\n\
    uint count;\n\
    uint first_or_base;\n\
    uint base_instance;\n\
    uint index_type;\n\
    uint gl_depth;\n\
    uint _pad;\n\
};\n";

const KPASS_HELPERS: &str = include_str!("dm_kpass.metal");

/// Strips `[[...]]` stage attributes from struct member declarations for compute use.
fn strip_struct_attrs(members: &[String], name: &str) -> String {
    if members.is_empty() {
        return String::new();
    }
    let mut s = format!("struct {name}\n{{\n");
    for m in members {
        let clean = match m.find(" [[") {
            Some(at) => format!("{};", m[..at].trim_end()),
            None => m.clone(),
        };
        let _ = writeln!(s, "    {clean}");
    }
    s.push_str("};\n");
    s
}

/// Parses a `main0_in` fragment member line into `(loc, msl_type, flat, nopersp)`.
fn parse_frag_varying(member: &str) -> Option<(u32, String, bool, bool)> {
    let loc_start = member.find("user(locn")? + "user(locn".len();
    let loc_end = member[loc_start..].find(')')? + loc_start;
    let loc: u32 = member[loc_start..loc_end].parse().ok()?;
    let head = member.split(" [[").next()?.trim();
    let ty = head.split_whitespace().next()?.to_string();
    let flat = member.contains("[[flat]]");
    let nopersp = member.contains("[[center_no_perspective]]");
    Some((loc, ty, flat, nopersp))
}

/// Emits the `_bk` compute library for a vertex shader, returning `(msl, reflection_value)` when eligible.
pub fn vertex_library(
    s: &Structured,
    em: &Em<'_>,
    res: &Res,
    plan: &Plan,
    bodies: &[String],
    vx_shared: &str,
    writes_memory: bool,
) -> R<Option<(String, Value)>> {
    if plan.domain || plan.layer || plan.viewport || writes_memory {
        return Ok(None);
    }
    let pull_info = if plan.attributes.is_empty() {
        None
    } else {
        match pull::build(plan) {
            Some(p) => Some(p),
            None => return Ok(None),
        }
    };
    if plan.user_locs.iter().any(|&l| l >= 32) {
        return Ok(None);
    }
    // Reject vertex shaders with array outputs or unsupported builtins.
    if plan.out_members.iter().any(|m| m.contains('['))
        && !plan.out_members.iter().all(|m| {
            let head = m.split(" [[").next().unwrap_or(m);
            !head.contains('[')
        })
    {
        return Ok(None);
    }
    for b in &plan.builtins {
        if !matches!(
            b.name,
            "gl_VertexIndex" | "gl_InstanceIndex" | "gl_BaseVertex" | "gl_BaseInstance"
        ) {
            return Ok(None);
        }
    }

    let mut msl = prelude::header(s.props.host.reduced_precision);
    let mut injected = String::new();
    if pull_info.is_some() {
        injected.push_str(pull::FETCH);
        injected.push('\n');
    }
    injected.push_str(KPASS_VS_STRUCT);
    msl = msl.replacen(
        "using namespace metal;\n",
        &format!("using namespace metal;\n\n{injected}\n"),
        1,
    );
    msl.push_str(&prelude::helpers(&em.helpers, res.border));
    msl.push_str(&res.text);
    msl.push_str(&super::super::gmem_raw::fc_decl(res));
    if let Some(p) = &pull_info {
        msl.push_str(&p.in_struct);
    }
    msl.push_str(&strip_struct_attrs(&plan.out_members, "main0_out"));
    msl.push_str(&helper_functions(em, bodies)?);

    // Emit `static main0_out dm_body_main0(...)` with plain struct input.
    let body_name = EntryName {
        form: Form::Body { inline: false },
        ..EntryName::new("main0")
    };
    msl.push_str(&entry_text(
        s,
        &body_name,
        Shader::Vertex,
        res,
        plan,
        vx_shared,
    )?);

    // Emit `kernel void main0_kp(...)`.
    let mut kparams: Vec<String> = Vec::new();
    if res.has_args {
        kparams.push(format!("constant {SET_TYPE}& {SET_NAME} [[buffer(0)]]"));
    }
    if pull_info.is_some() {
        kparams.push(format!(
            "constant dm_vlayout& dm_lay [[buffer({})]]",
            pull::SLOT
        ));
    }
    kparams.push(format!("constant dm_kp_vs_t& dm_kp [[buffer({KP_SLOT})]]"));
    kparams.push("uint dm_tid [[thread_position_in_grid]]".into());

    let mut call_args: Vec<String> = Vec::new();
    if pull_info.is_some() {
        call_args.push("in".into());
    }
    if res.has_args {
        call_args.push(SET_NAME.into());
    }
    for b in &plan.builtins {
        call_args.push(match b.name {
            "gl_VertexIndex" => "dm_vid".into(),
            "gl_InstanceIndex" => "dm_kp.base_instance".into(),
            "gl_BaseVertex" => "dm_kp.first_or_base".into(),
            "gl_BaseInstance" => "dm_kp.base_instance".into(),
            _ => "0u".into(),
        });
    }

    let _ = writeln!(msl, "\nkernel void main0_kp({})", kparams.join(", "));
    msl.push_str("{\n");
    msl.push_str("    if (dm_tid >= dm_kp.count) return;\n");
    msl.push_str("    uint dm_vid;\n");
    msl.push_str("    if (dm_kp.index_type == 3u) dm_vid = dm_kp.first_or_base + dm_tid;\n");
    msl.push_str("    else if (dm_kp.index_type == 0u) dm_vid = uint(dm_kp.idx[dm_tid]) + dm_kp.first_or_base;\n");
    msl.push_str("    else if (dm_kp.index_type == 1u) dm_vid = uint(reinterpret_cast<const device ushort*>(dm_kp.idx)[dm_tid]) + dm_kp.first_or_base;\n");
    msl.push_str("    else dm_vid = reinterpret_cast<const device uint*>(dm_kp.idx)[dm_tid] + dm_kp.first_or_base;\n");
    if pull_info.is_some() {
        msl.push_str("    main0_in in = {};\n");
        for (l, t) in &plan.attributes {
            let _ = writeln!(
                msl,
                "    in.loc{l} = as_type<{t}>(dm_fetch(dm_lay, {l}u, dm_vid, dm_kp.base_instance, dm_kp.base_instance));"
            );
        }
    }
    let _ = writeln!(
        msl,
        "    main0_out vo = dm_body_main0({});",
        call_args.join(", ")
    );
    msl.push_str("    if (dm_kp.gl_depth != 0u) vo.gl_Position.z = fma(vo.gl_Position.z, 0.5f, vo.gl_Position.w * 0.5f);\n");
    let _ = writeln!(
        msl,
        "    device float4* dst = dm_kp.out + dm_tid * {VERTEX_STRIDE}u;"
    );
    msl.push_str("    dst[0] = vo.gl_Position;\n");
    let mut written_mask = 0u32;
    for &l in &plan.user_locs {
        written_mask |= 1u32 << l;
        let _ = writeln!(msl, "    dst[{}u] = as_type<float4>(vo.loc{l});", 1 + l);
    }
    msl.push_str("}\n");

    let meta = Value::obj([
        ("entry", Value::str("main0_kp")),
        ("written_mask", Value::Int(i64::from(written_mask))),
        ("pull", Value::Bool(pull_info.is_some())),
    ]);
    Ok(Some((msl, meta)))
}

fn uses_unsupported_frag_op(s: &Structured) -> bool {
    let mut bad = false;
    for_each_node(&s.info, &mut |_, k| {
        if let NodeKind::Operation(o) = k {
            let inst = Inst(o.inst.0 & Inst::MASK);
            if matches!(inst, Inst::Lod | Inst::FSIBegin | Inst::FSIEnd) {
                bad = true;
            }
        }
    });
    bad
}

/// Emits the `_bk` compute library for a fragment shader, returning `(msl, reflection_value)` when eligible.
pub fn fragment_library(
    s: &Structured,
    res: &Res,
    plan: &Plan,
    usage: &Usage,
    opt: &Options,
) -> R<Option<(String, Value)>> {
    if plan.primitive_id
        || plan.sample_mask
        || usage.interlock
        || plan.frag_outs.is_empty()
        || plan.frag_outs.iter().any(|o| o.color.is_none())
        || plan.frag_outs.iter().any(|o| o.attr.contains("index(1)"))
        || plan.frag_outs.iter().any(|o| !o.ty.starts_with("float"))
        || uses_unsupported_frag_op(s)
    {
        return Ok(None);
    }
    let Some(max_color) = plan.frag_outs.iter().filter_map(|o| o.color).max() else {
        return Ok(None);
    };
    let target_count = max_color + 1;
    if target_count > MAX_TARGETS {
        return Ok(None);
    }
    for b in &plan.builtins {
        if !matches!(b.name, "gl_FrontFacing") {
            return Ok(None);
        }
    }
    let mut varyings = Vec::new();
    let mut has_frag_coord = false;
    for m in &plan.in_members {
        if m.contains("[[position]]") {
            has_frag_coord = true;
            continue;
        }
        if let Some(v) = parse_frag_varying(m) {
            if v.0 >= 32 {
                return Ok(None);
            }
            varyings.push(v);
        } else {
            return Ok(None);
        }
    }

    let mut sh: Shared = shared_params(s, res, plan, Shader::Fragment, None)?;
    sh.params.push(("uint dm_lid".into(), "dm_lid".into()));
    if usage.discard && !sh.params.iter().any(|(_, a)| a == KILL) {
        sh.params
            .push((format!("thread bool& {KILL}"), KILL.into()));
    }
    let mut em = Em::new(&s.info, &s.props, res, opt, &sh, plan, Shader::Fragment);
    em.kpass = true;
    let mut bodies = Vec::with_capacity(s.info.functions.len());
    for i in 0..s.info.functions.len() {
        bodies.push(em.body(i)?);
    }

    let mut msl = prelude::header(s.props.host.reduced_precision);
    msl = msl.replacen(
        "using namespace metal;\n",
        &format!("using namespace metal;\n\n{KPASS_HELPERS}\n"),
        1,
    );
    msl.push_str(&prelude::helpers(&em.helpers, res.border));
    msl.push_str(&res.text);
    msl.push_str(&super::super::gmem_raw::fc_decl(res));
    msl.push_str(&strip_struct_attrs(&plan.in_members, "main0_in"));
    msl.push_str(&strip_struct_attrs(&plan.out_members, "main0_out"));
    msl.push_str(&helper_functions(&em, &bodies)?);

    // Emit `static main0_out dm_body_main0(...)` taking plain `main0_in`, `spvDescriptorSet0`, `dm_lid`, and optional `dm_kill`.
    let mut bparams: Vec<String> = Vec::new();
    let mut bargs: Vec<String> = Vec::new();
    if !plan.in_members.is_empty() {
        bparams.push("main0_in in".into());
        bargs.push("in".into());
    }
    if res.has_args {
        bparams.push(format!("constant {SET_TYPE}& {SET_NAME}"));
        bargs.push(SET_NAME.into());
    }
    for b in &plan.builtins {
        bparams.push(format!("{} {}", b.ty, b.name));
        bargs.push("dm_hit.front".into());
    }
    bparams.push("uint dm_lid".into());
    bargs.push("dm_lid".into());
    if usage.discard {
        bparams.push(format!("thread bool& {KILL}"));
        bargs.push(KILL.into());
    }
    let _ = writeln!(
        msl,
        "static main0_out dm_body_main0({})\n{{\n    main0_out out = {{}};",
        bparams.join(", ")
    );
    for m in &s.props.properties.local_memories {
        let ty = super::super::types::msl_type(super::super::types::scalar(m.ty))?;
        let init = if m.zero_init { " = {}" } else { "" };
        if m.ty.has(crate::ir::agg::AggType::ARRAY) {
            let len = m.array_length.max(1);
            let _ = writeln!(msl, "    {ty} lm{}[{len}]{init};", m.id);
        } else {
            let _ = writeln!(msl, "    {ty} lm{}{init};", m.id);
        }
    }
    msl.push_str(&bodies[0]);
    let last = bodies[0].trim_end().lines().last().map(str::trim);
    if !last.is_some_and(|l| l.starts_with("return")) {
        msl.push_str("    return out;\n");
    }
    msl.push_str("}\n");

    // Emit `kernel void main0_kp(...)`.
    let mut kparams: Vec<String> = Vec::new();
    if res.has_args {
        kparams.push(format!("constant {SET_TYPE}& {SET_NAME} [[buffer(0)]]"));
    }
    kparams.push(format!("constant dm_kp_fs_t& dm_kp [[buffer({KP_SLOT})]]"));
    for k in 0..target_count {
        kparams.push(format!(
            "texture2d<float, access::read_write> dm_kp_c{k} [[texture({k})]]"
        ));
    }
    kparams.push("uint dm_lid [[thread_index_in_threadgroup]]".into());
    kparams.push("uint2 dm_tgid [[threadgroup_position_in_grid]]".into());

    let _ = writeln!(msl, "\nkernel void main0_kp({})", kparams.join(", "));
    msl.push_str("{\n");
    msl.push_str("    uint dm_q = dm_lid >> 2u;\n");
    msl.push_str("    uint dm_lx = ((dm_q & 3u) << 1u) | (dm_lid & 1u);\n");
    msl.push_str("    uint dm_ly = ((dm_q >> 2u) << 1u) | ((dm_lid >> 1u) & 1u);\n");
    msl.push_str("    uint dm_px = dm_kp.sc.x + dm_tgid.x * 8u + dm_lx;\n");
    msl.push_str("    uint dm_py = dm_kp.sc.y + dm_tgid.y * 8u + dm_ly;\n");
    msl.push_str("    bool dm_inb = (dm_px < dm_kp.sc.x + dm_kp.sc.z) && (dm_py < dm_kp.sc.y + dm_kp.sc.w);\n");
    msl.push_str("    dm_kp_hit_t dm_hit = dm_kp_raster(dm_kp, float2(float(dm_px) + 0.5f, float(dm_py) + 0.5f));\n");
    if !plan.in_members.is_empty() {
        msl.push_str("    main0_in in = {};\n");
        if has_frag_coord {
            msl.push_str("    in.gl_FragCoord = dm_hit.frag;\n");
        }
        if !varyings.is_empty() {
            let _ = writeln!(
                msl,
                "    const device float4* dm_v0 = dm_kp.verts + dm_hit.i0 * {VERTEX_STRIDE}u;"
            );
            let _ = writeln!(
                msl,
                "    const device float4* dm_v1 = dm_kp.verts + dm_hit.i1 * {VERTEX_STRIDE}u;"
            );
            let _ = writeln!(
                msl,
                "    const device float4* dm_v2 = dm_kp.verts + dm_hit.i2 * {VERTEX_STRIDE}u;"
            );
            for (loc, ty, flat, _nopersp) in &varyings {
                let slot = 1 + loc;
                let expr = if *flat {
                    format!("dm_v0[{slot}u]")
                } else {
                    format!(
                        "(dm_hit.b.x * dm_v0[{slot}u] + dm_hit.b.y * dm_v1[{slot}u] + dm_hit.b.z * dm_v2[{slot}u])"
                    )
                };
                let val = if ty == "float4" {
                    format!(
                        "((dm_kp.meta.x & (1u << {loc}u)) != 0u ? {expr} : float4(0.0f, 0.0f, 0.0f, 1.0f))"
                    )
                } else {
                    format!(
                        "as_type<{ty}>((dm_kp.meta.x & (1u << {loc}u)) != 0u ? dm_v0[{slot}u] : float4(0.0f, 0.0f, 0.0f, 1.0f))"
                    )
                };
                let _ = writeln!(msl, "    in.loc{loc} = {val};");
            }
        }
    }
    if usage.discard {
        let _ = writeln!(msl, "    bool {KILL} = false;");
    }
    let _ = writeln!(
        msl,
        "    main0_out dm_r = dm_body_main0({});",
        bargs.join(", ")
    );
    msl.push_str("    if (!dm_inb) return;\n");
    msl.push_str("    uint2 dm_coord = uint2(dm_px, dm_py);\n");
    let alive = if usage.discard {
        format!("(dm_hit.hit && !{KILL})")
    } else {
        "dm_hit.hit".to_string()
    };
    let _ = writeln!(msl, "    bool dm_alive = {alive};");
    for k in 0..target_count {
        let out_m = plan.frag_outs.iter().find(|o| o.color == Some(k));
        let _ = writeln!(msl, "    if ({k}u < dm_kp.meta.y) {{");
        let _ = writeln!(
            msl,
            "        bool dm_clr = (dm_kp.tri1.w & (16u << {k}u)) != 0u;"
        );
        if let Some(m) = out_m
            && !m.name.ends_with("_pad")
        {
            let _ = writeln!(msl, "        if (dm_alive) {{");
            let _ = writeln!(msl, "            uint4 dm_cfg = dm_kp.blend_cfg[{k}];");
            let _ = writeln!(msl, "            uint dm_wm = (dm_cfg.x >> 1u) & 0xfu;");
            let _ = writeln!(msl, "            if (dm_wm != 0u) {{");
            let _ = writeln!(
                msl,
                "                float4 dm_dst = ((dm_cfg.x & 1u) != 0u || dm_wm != 0xfu) ? (dm_clr ? dm_kp.clear_color[{k}] : dm_kp_c{k}.read(dm_coord)) : float4(0.0f);"
            );
            let _ = writeln!(
                msl,
                "                float4 dm_src = float4(dm_r.{});",
                m.name
            );
            let _ = writeln!(
                msl,
                "                dm_kp_c{k}.write(dm_kp_apply_blend(dm_src, dm_dst, dm_kp.blend_const, dm_cfg), dm_coord);"
            );
            let _ = writeln!(msl, "            }} else if (dm_clr) {{");
            let _ = writeln!(
                msl,
                "                dm_kp_c{k}.write(dm_kp.clear_color[{k}], dm_coord);"
            );
            let _ = writeln!(msl, "            }}");
            let _ = writeln!(msl, "        }} else if (dm_clr) {{");
            let _ = writeln!(
                msl,
                "            dm_kp_c{k}.write(dm_kp.clear_color[{k}], dm_coord);"
            );
            let _ = writeln!(msl, "        }}");
        } else {
            let _ = writeln!(
                msl,
                "        if (dm_clr) dm_kp_c{k}.write(dm_kp.clear_color[{k}], dm_coord);"
            );
        }
        msl.push_str("    }\n");
    }
    msl.push_str("}\n");

    let meta = Value::obj([
        ("entry", Value::str("main0_kp")),
        ("targets", Value::Int(i64::from(target_count))),
    ]);
    Ok(Some((msl, meta)))
}
