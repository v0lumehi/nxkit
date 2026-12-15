//! Stage I/O variables, built-ins, interpolation decorations, and execution modes.

use super::consts::*;
use super::refl::{Reflection, Stage, StageIo};
use super::types::{agg_type_id, io_type_of, lanes_of, scalar_of};
use super::writer::ModuleBuilder;
use crate::ir::agg::AggType;
use crate::ir::{IoVariable, StorageKind};
use crate::props::Props;
use crate::structured::StructInfo;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub(super) struct IoVar {
    pub(super) var_id: u32,
    pub(super) agg: AggType,
    /// The vertices of the input primitive when the variable is a per-vertex array of `agg` (geometry inputs).
    pub(super) per_vertex: Option<u32>,
}

#[derive(Default)]
pub(super) struct IoPlan {
    pub(super) inputs: BTreeMap<(u32, i32), IoVar>,
    pub(super) outputs: BTreeMap<(u32, i32), IoVar>,
    pub(super) globals: Vec<u32>,
    pub(super) builtin_inputs: BTreeSet<&'static str>,
    pub(super) builtin_outputs: BTreeSet<&'static str>,
    pub(super) stage_inputs: Vec<StageIo>,
    pub(super) stage_outputs: Vec<StageIo>,
    pub(super) uses_depth: bool,
    pub(super) uses_frag_coord: bool,
}

pub(super) fn builtin_name(bi: u32) -> &'static str {
    match bi {
        BI_POSITION => "Position",
        BI_POINT_SIZE => "PointSize",
        BI_CLIP_DISTANCE => "ClipDistance",
        BI_PRIMITIVE_ID => "PrimitiveId",
        BI_INVOCATION_ID => "InvocationId",
        BI_LAYER => "Layer",
        BI_VIEWPORT_INDEX => "ViewportIndex",
        BI_FRAG_COORD => "FragCoord",
        BI_POINT_COORD => "PointCoord",
        BI_FRONT_FACING => "FrontFacing",
        BI_SAMPLE_ID => "SampleId",
        BI_FRAG_DEPTH => "FragDepth",
        BI_HELPER_INVOCATION => "HelperInvocation",
        BI_WORKGROUP_ID => "WorkgroupId",
        BI_LOCAL_INVOCATION_ID => "LocalInvocationId",
        BI_GLOBAL_INVOCATION_ID => "GlobalInvocationId",
        BI_SUBGROUP_LOCAL_INVOCATION_ID => "SubgroupLocalInvocationId",
        BI_VERTEX_INDEX => "VertexIndex",
        BI_INSTANCE_INDEX => "InstanceIndex",
        BI_BASE_VERTEX => "BaseVertex",
        BI_BASE_INSTANCE => "BaseInstance",
        BI_DRAW_INDEX => "DrawIndex",
        BI_SUBGROUP_EQ_MASK => "SubgroupEqMask",
        BI_SUBGROUP_GE_MASK => "SubgroupGeMask",
        BI_SUBGROUP_GT_MASK => "SubgroupGtMask",
        BI_SUBGROUP_LE_MASK => "SubgroupLeMask",
        BI_SUBGROUP_LT_MASK => "SubgroupLtMask",
        _ => "Unknown",
    }
}

pub(super) fn declare_builtin(
    mb: &mut ModuleBuilder,
    plan: &mut IoPlan,
    v: IoVariable,
    out: bool,
    bi: u32,
    agg: AggType,
    array_len: Option<u32>,
) -> Result<u32, String> {
    let key = (v.0, 0);
    if out {
        if let Some(existing) = plan.outputs.get(&key) {
            return Ok(existing.var_id);
        }
    } else if let Some(existing) = plan.inputs.get(&key) {
        return Ok(existing.var_id);
    }

    let sc = if out { SC_OUTPUT } else { SC_INPUT };
    let base_ty = agg_type_id(mb, agg)?;
    let var_ty = match array_len {
        Some(len) => mb.ty_array(base_ty, len),
        None => base_ty,
    };
    let ptr_ty = mb.ty_ptr(sc, var_ty);
    let var_id = mb.global_var(ptr_ty, sc, None);
    let bname = builtin_name(bi);
    mb.name(var_id, &format!("bi_{bname}"));
    mb.decorate(var_id, DEC_BUILTIN, &[bi]);
    plan.globals.push(var_id);

    let iv = IoVar {
        var_id,
        agg,
        per_vertex: None,
    };
    if out {
        plan.builtin_outputs.insert(bname);
        plan.outputs.insert(key, iv);
    } else {
        plan.builtin_inputs.insert(bname);
        plan.inputs.insert(key, iv);
    }
    Ok(var_id)
}

struct UserIoSpec {
    v: IoVariable,
    loc: i32,
    out: bool,
    agg: AggType,
    interp: Option<u32>,
    dual_index: Option<u32>,
}

fn declare_user_io(
    mb: &mut ModuleBuilder,
    plan: &mut IoPlan,
    spec: UserIoSpec,
) -> Result<(), String> {
    let UserIoSpec {
        v,
        loc,
        out,
        agg,
        interp,
        dual_index,
    } = spec;
    let key = (v.0, loc);
    if (out && plan.outputs.contains_key(&key)) || (!out && plan.inputs.contains_key(&key)) {
        return Ok(());
    }
    let sc = if out { SC_OUTPUT } else { SC_INPUT };
    let ty_id = agg_type_id(mb, agg)?;
    let ptr_ty = mb.ty_ptr(sc, ty_id);
    let var_id = mb.global_var(ptr_ty, sc, None);
    let prefix = if out { "out" } else { "in" };
    let name = if v == IoVariable::FragmentOutputColor {
        format!("out_color{loc}")
    } else {
        format!("{prefix}_loc{loc}")
    };
    mb.name(var_id, &name);
    let spv_loc = if dual_index.is_some() { 0 } else { loc as u32 };
    mb.decorate(var_id, DEC_LOCATION, &[spv_loc]);
    if let Some(idx) = dual_index {
        mb.decorate(var_id, DEC_INDEX, &[idx]);
    }
    if let Some(dec) = interp {
        mb.decorate(var_id, dec, &[]);
    }
    plan.globals.push(var_id);

    let sio = StageIo {
        location: spv_loc,
        component: 0,
        ty: io_type_of(agg)?,
        name,
    };
    let iv = IoVar {
        var_id,
        agg,
        per_vertex: None,
    };
    if out {
        plan.stage_outputs.push(sio);
        plan.outputs.insert(key, iv);
    } else {
        plan.stage_inputs.push(sio);
        plan.inputs.insert(key, iv);
    }
    Ok(())
}

fn declare_indexed_io(
    mb: &mut ModuleBuilder,
    plan: &mut IoPlan,
    out: bool,
    agg: AggType,
) -> Result<(), String> {
    let key = (IoVariable::UserDefined.0, 0);
    if (out && plan.outputs.contains_key(&key)) || (!out && plan.inputs.contains_key(&key)) {
        return Ok(());
    }
    let sc = if out { SC_OUTPUT } else { SC_INPUT };
    let elem = agg_type_id(mb, agg)?;
    let arr = mb.ty_array(elem, 32);
    let ptr_ty = mb.ty_ptr(sc, arr);
    let var_id = mb.global_var(ptr_ty, sc, None);
    let name = if out { "out_locs" } else { "in_locs" };
    mb.name(var_id, name);
    mb.decorate(var_id, DEC_LOCATION, &[0]);
    plan.globals.push(var_id);
    let iv = IoVar {
        var_id,
        agg,
        per_vertex: None,
    };
    let sio = StageIo {
        location: 0,
        component: 0,
        ty: io_type_of(agg)?,
        name: name.to_string(),
    };
    if out {
        plan.stage_outputs.push(sio);
        plan.outputs.insert(key, iv);
    } else {
        plan.stage_inputs.push(sio);
        plan.inputs.insert(key, iv);
    }
    Ok(())
}

fn input_builtin_spec(stage: Stage, v: IoVariable) -> Option<(u32, AggType, Option<u32>)> {
    let f4 = AggType::VECTOR4 | AggType::FP32;
    let u3 = AggType::VECTOR3 | AggType::U32;
    let u4 = AggType::VECTOR4 | AggType::U32;
    match (stage, v) {
        (Stage::Vertex, IoVariable::VertexIndex) => Some((BI_VERTEX_INDEX, AggType::U32, None)),
        (Stage::Vertex, IoVariable::InstanceIndex) => Some((BI_INSTANCE_INDEX, AggType::U32, None)),
        (Stage::Vertex, IoVariable::BaseVertex) => {
            Some((BI_BASE_VERTEX, AggType::U32, Some(CAP_DRAW_PARAMETERS)))
        }
        (Stage::Vertex, IoVariable::BaseInstance) => {
            Some((BI_BASE_INSTANCE, AggType::U32, Some(CAP_DRAW_PARAMETERS)))
        }
        (Stage::Vertex, IoVariable::DrawIndex) => {
            Some((BI_DRAW_INDEX, AggType::U32, Some(CAP_DRAW_PARAMETERS)))
        }
        (Stage::Fragment, IoVariable::FragmentCoord) => Some((BI_FRAG_COORD, f4, None)),
        (Stage::Fragment, IoVariable::FrontFacing) => Some((BI_FRONT_FACING, AggType::BOOL, None)),
        (Stage::Fragment, IoVariable::PointCoord) => {
            Some((BI_POINT_COORD, AggType::VECTOR2 | AggType::FP32, None))
        }
        (Stage::Fragment, IoVariable::SampleId) => {
            Some((BI_SAMPLE_ID, AggType::U32, Some(CAP_SAMPLE_RATE_SHADING)))
        }
        (Stage::Fragment, IoVariable::PrimitiveId) => {
            Some((BI_PRIMITIVE_ID, AggType::U32, Some(CAP_GEOMETRY)))
        }
        (Stage::Fragment, IoVariable::Layer) => {
            Some((BI_LAYER, AggType::U32, Some(CAP_SHADER_LAYER)))
        }
        (Stage::Fragment, IoVariable::ViewportIndex) => {
            Some((BI_VIEWPORT_INDEX, AggType::U32, Some(CAP_MULTI_VIEWPORT)))
        }
        (Stage::Compute, IoVariable::ThreadId) => Some((BI_LOCAL_INVOCATION_ID, u3, None)),
        (Stage::Compute, IoVariable::CtaId) => Some((BI_WORKGROUP_ID, u3, None)),
        (Stage::Compute, IoVariable::GlobalId) => Some((BI_GLOBAL_INVOCATION_ID, u3, None)),
        (Stage::Fragment | Stage::Compute, IoVariable::SubgroupLaneId) => Some((
            BI_SUBGROUP_LOCAL_INVOCATION_ID,
            AggType::U32,
            Some(CAP_GROUP_NON_UNIFORM),
        )),
        (Stage::Fragment | Stage::Compute, IoVariable::SubgroupEqMask) => {
            Some((BI_SUBGROUP_EQ_MASK, u4, Some(CAP_GROUP_NON_UNIFORM_BALLOT)))
        }
        (Stage::Fragment | Stage::Compute, IoVariable::SubgroupGeMask) => {
            Some((BI_SUBGROUP_GE_MASK, u4, Some(CAP_GROUP_NON_UNIFORM_BALLOT)))
        }
        (Stage::Fragment | Stage::Compute, IoVariable::SubgroupGtMask) => {
            Some((BI_SUBGROUP_GT_MASK, u4, Some(CAP_GROUP_NON_UNIFORM_BALLOT)))
        }
        (Stage::Fragment | Stage::Compute, IoVariable::SubgroupLeMask) => {
            Some((BI_SUBGROUP_LE_MASK, u4, Some(CAP_GROUP_NON_UNIFORM_BALLOT)))
        }
        (Stage::Fragment | Stage::Compute, IoVariable::SubgroupLtMask) => {
            Some((BI_SUBGROUP_LT_MASK, u4, Some(CAP_GROUP_NON_UNIFORM_BALLOT)))
        }
        _ => None,
    }
}

pub(super) fn build_io(
    mb: &mut ModuleBuilder,
    info: &StructInfo,
    props: &Props,
    stage: Stage,
    subgroup_lane_used: bool,
) -> Result<IoPlan, String> {
    let mut plan = IoPlan::default();
    let d = &props.definitions;
    let f4 = AggType::VECTOR4 | AggType::FP32;

    let first_color = if d.dual_source_blend {
        info.io_definitions
            .iter()
            .filter(|i| i.io_variable == IoVariable::FragmentOutputColor)
            .map(|i| i.location)
            .min()
            .unwrap_or(0)
    } else {
        0
    };

    let mut seen = BTreeSet::new();
    for io in &info.io_definitions {
        if !seen.insert((io.storage_kind.0, io.io_variable.0, io.location)) {
            continue;
        }
        let out = match io.storage_kind {
            StorageKind::Output => true,
            StorageKind::Input => false,
            _ => return Err("unported: per-patch input or output in SPIR-V".into()),
        };
        let (v, loc) = (io.io_variable, io.location);
        if out {
            match (stage, v) {
                (Stage::Vertex | Stage::Geometry, IoVariable::UserDefined) if d.oa_indexing => {
                    declare_indexed_io(mb, &mut plan, true, f4)?;
                }
                (Stage::Vertex | Stage::Geometry, IoVariable::UserDefined) => {
                    let spec = UserIoSpec {
                        v,
                        loc,
                        out: true,
                        agg: f4,
                        interp: None,
                        dual_index: None,
                    };
                    declare_user_io(mb, &mut plan, spec)?;
                }
                (Stage::Vertex | Stage::Geometry, IoVariable::Position) => {
                    declare_builtin(mb, &mut plan, v, true, BI_POSITION, f4, None)?;
                }
                (Stage::Vertex | Stage::Geometry, IoVariable::PointSize) => {
                    declare_builtin(mb, &mut plan, v, true, BI_POINT_SIZE, AggType::FP32, None)?;
                }
                (Stage::Vertex | Stage::Geometry, IoVariable::ClipDistance) => {
                    mb.cap(CAP_CLIP_DISTANCE);
                    declare_builtin(
                        mb,
                        &mut plan,
                        v,
                        true,
                        BI_CLIP_DISTANCE,
                        AggType::FP32,
                        Some(8),
                    )?;
                }
                (Stage::Vertex | Stage::Geometry, IoVariable::Layer) => {
                    // a geometry shader writes Layer with the Geometry capability
                    if stage == Stage::Vertex {
                        mb.cap(CAP_SHADER_LAYER);
                    }
                    declare_builtin(mb, &mut plan, v, true, BI_LAYER, AggType::U32, None)?;
                }
                (Stage::Vertex | Stage::Geometry, IoVariable::ViewportIndex) => {
                    // Vulkan 1.2 VUID-ViewportIndex-ViewportIndex-04405.
                    mb.cap(if stage == Stage::Vertex {
                        CAP_SHADER_VIEWPORT_INDEX
                    } else {
                        CAP_MULTI_VIEWPORT
                    });
                    declare_builtin(
                        mb,
                        &mut plan,
                        v,
                        true,
                        BI_VIEWPORT_INDEX,
                        AggType::U32,
                        None,
                    )?;
                }
                (Stage::Geometry, IoVariable::PrimitiveId) => {
                    declare_builtin(mb, &mut plan, v, true, BI_PRIMITIVE_ID, AggType::U32, None)?;
                }
                (Stage::Fragment, IoVariable::FragmentOutputColor) => {
                    let ty = d.fragment_output_color_type(loc)?;
                    let dual = (d.dual_source_blend && ((loc - first_color) as u32) < 2)
                        .then_some((loc - first_color) as u32);
                    let spec = UserIoSpec {
                        v,
                        loc,
                        out: true,
                        agg: ty,
                        interp: None,
                        dual_index: dual,
                    };
                    declare_user_io(mb, &mut plan, spec)?;
                }
                (Stage::Fragment, IoVariable::FragmentOutputDepth) => {
                    plan.uses_depth = true;
                    declare_builtin(mb, &mut plan, v, true, BI_FRAG_DEPTH, AggType::FP32, None)?;
                }
                _ => {
                    return Err(format!(
                        "unported: output variable {} in stage {}",
                        v.0,
                        stage.as_str()
                    ));
                }
            }
        } else if stage == Stage::Geometry {
            super::io_geometry::declare_geometry_input(mb, &mut plan, d, v, loc)?;
        } else {
            match (stage, v) {
                (Stage::Vertex | Stage::Fragment, IoVariable::UserDefined) if d.ia_indexing => {
                    declare_indexed_io(mb, &mut plan, false, f4)?;
                }
                (Stage::Vertex, IoVariable::UserDefined) => {
                    let spec = UserIoSpec {
                        v,
                        loc,
                        out: false,
                        agg: d.user_defined_type(loc, false)?,
                        interp: None,
                        dual_index: None,
                    };
                    declare_user_io(mb, &mut plan, spec)?;
                }
                (Stage::Fragment, IoVariable::UserDefined) => {
                    let imap = d.imap_types.get(loc as usize).copied().unwrap_or([2; 4]);
                    let iq = imap.iter().copied().find(|&x| x != 0).unwrap_or(imap[3]);
                    let interp = match iq {
                        1 => Some(DEC_FLAT),
                        3 => Some(DEC_NO_PERSPECTIVE),
                        _ => None,
                    };
                    let spec = UserIoSpec {
                        v,
                        loc,
                        out: false,
                        agg: f4,
                        interp,
                        dual_index: None,
                    };
                    declare_user_io(mb, &mut plan, spec)?;
                }
                (Stage::Vertex, IoVariable::VertexId) => {
                    declare_builtin(
                        mb,
                        &mut plan,
                        IoVariable::VertexIndex,
                        false,
                        BI_VERTEX_INDEX,
                        AggType::U32,
                        None,
                    )?;
                    mb.cap(CAP_DRAW_PARAMETERS);
                    declare_builtin(
                        mb,
                        &mut plan,
                        IoVariable::BaseVertex,
                        false,
                        BI_BASE_VERTEX,
                        AggType::U32,
                        None,
                    )?;
                }
                (Stage::Vertex, IoVariable::InstanceId) => {
                    declare_builtin(
                        mb,
                        &mut plan,
                        IoVariable::InstanceIndex,
                        false,
                        BI_INSTANCE_INDEX,
                        AggType::U32,
                        None,
                    )?;
                    mb.cap(CAP_DRAW_PARAMETERS);
                    declare_builtin(
                        mb,
                        &mut plan,
                        IoVariable::BaseInstance,
                        false,
                        BI_BASE_INSTANCE,
                        AggType::U32,
                        None,
                    )?;
                }
                (Stage::Fragment, IoVariable::ThreadKill | IoVariable::HelperInvocation) => {
                    declare_builtin(
                        mb,
                        &mut plan,
                        IoVariable::HelperInvocation,
                        false,
                        BI_HELPER_INVOCATION,
                        AggType::BOOL,
                        None,
                    )?;
                }
                _ => {
                    let Some((bi, agg, cap)) = input_builtin_spec(stage, v) else {
                        return Err(format!(
                            "unported: input variable {} in stage {}",
                            v.0,
                            stage.as_str()
                        ));
                    };
                    if let Some(c) = cap {
                        mb.cap(c);
                        if c == CAP_GROUP_NON_UNIFORM_BALLOT {
                            mb.cap(CAP_GROUP_NON_UNIFORM);
                        }
                    }
                    if v == IoVariable::FragmentCoord {
                        plan.uses_frag_coord = true;
                    }
                    declare_builtin(mb, &mut plan, v, false, bi, agg, None)?;
                }
            }
        }
    }

    if subgroup_lane_used && matches!(stage, Stage::Fragment | Stage::Compute) {
        mb.cap(CAP_GROUP_NON_UNIFORM);
        declare_builtin(
            mb,
            &mut plan,
            IoVariable::SubgroupLaneId,
            false,
            BI_SUBGROUP_LOCAL_INVOCATION_ID,
            AggType::U32,
            None,
        )?;
    }

    plan.stage_inputs.sort_by_key(|s| (s.location, s.component));
    plan.stage_outputs
        .sort_by_key(|s| (s.location, s.component));
    Ok(plan)
}

pub(super) fn emit_execution_modes(
    mb: &mut ModuleBuilder,
    entry_id: u32,
    stage: Stage,
    props: &Props,
    plan: &IoPlan,
    local_size: Option<[u32; 3]>,
) {
    match stage {
        Stage::Vertex => {}
        Stage::Fragment => {
            mb.execution_mode(entry_id, MODE_ORIGIN_UPPER_LEFT, &[]);
            if props.definitions.early_z_force {
                mb.execution_mode(entry_id, MODE_EARLY_FRAGMENT_TESTS, &[]);
            }
            if plan.uses_depth {
                mb.execution_mode(entry_id, MODE_DEPTH_REPLACING, &[]);
            }
        }
        Stage::Compute => {
            let [x, y, z] = local_size.unwrap_or([1, 1, 1]);
            mb.execution_mode(entry_id, MODE_LOCAL_SIZE, &[x, y, z]);
        }
        Stage::Geometry => {
            super::io_geometry::emit_geometry_modes(mb, entry_id, &props.definitions)
        }
    }
}

pub(super) fn fill_reflection(
    refl: &mut Reflection,
    plan: &IoPlan,
    props: &Props,
    local_size: Option<[u32; 3]>,
    uses_discard: bool,
) {
    refl.inputs = plan.stage_inputs.clone();
    refl.outputs = plan.stage_outputs.clone();
    refl.builtin_inputs = plan
        .builtin_inputs
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    refl.builtin_outputs = plan
        .builtin_outputs
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    refl.local_size = local_size;
    refl.uses_discard = uses_discard;
    refl.early_fragment_tests = props.definitions.early_z_force;
    let _ = (lanes_of, scalar_of);
}
