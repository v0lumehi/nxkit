//! Geometry-shader stage I/O: the per-vertex input variables and the execution modes of the stage.

use super::consts::*;
use super::io::{IoPlan, IoVar, builtin_name, declare_builtin};
use super::refl::StageIo;
use super::types::{agg_type_id, io_type_of};
use super::writer::ModuleBuilder;
use crate::ir::IoVariable;
use crate::ir::agg::AggType;
use crate::props::Definitions;

/// The vertices of a geometry input primitive (`InputTopology.InputVertexCount`).
fn input_vertex_count(topology: i32) -> u32 {
    match topology {
        0 => 1,
        1 => 2,
        2 => 4,
        4 => 6,
        _ => 3,
    }
}

/// One per-vertex input of a geometry shader: `elem` (optionally an array of `inner_len`) for each of the `vertices`
/// of the input primitive, as a built-in or at a location.
struct GsInput {
    v: IoVariable,
    loc: i32,
    builtin: Option<u32>,
    agg: AggType,
    inner_len: Option<u32>,
    vertices: u32,
}

fn declare_gs_input(mb: &mut ModuleBuilder, plan: &mut IoPlan, g: GsInput) -> Result<(), String> {
    let key = (g.v.0, g.loc);
    if plan.inputs.contains_key(&key) {
        return Ok(());
    }
    let mut ty = agg_type_id(mb, g.agg)?;
    if let Some(len) = g.inner_len {
        ty = mb.ty_array(ty, len);
    }
    let arr = mb.ty_array(ty, g.vertices);
    let ptr_ty = mb.ty_ptr(SC_INPUT, arr);
    let var_id = mb.global_var(ptr_ty, SC_INPUT, None);
    plan.globals.push(var_id);
    if let Some(bi) = g.builtin {
        let bname = builtin_name(bi);
        mb.name(var_id, &format!("bi_{bname}"));
        mb.decorate(var_id, DEC_BUILTIN, &[bi]);
        plan.builtin_inputs.insert(bname);
    } else {
        let name = if g.inner_len.is_some() {
            "in_locs".to_string()
        } else {
            format!("in_loc{}", g.loc)
        };
        mb.name(var_id, &name);
        mb.decorate(var_id, DEC_LOCATION, &[g.loc as u32]);
        plan.stage_inputs.push(StageIo {
            location: g.loc as u32,
            component: 0,
            ty: io_type_of(g.agg)?,
            name,
        });
    }
    plan.inputs.insert(
        key,
        IoVar {
            var_id,
            agg: g.agg,
            per_vertex: Some(g.vertices),
        },
    );
    Ok(())
}

pub(super) fn declare_geometry_input(
    mb: &mut ModuleBuilder,
    plan: &mut IoPlan,
    d: &Definitions,
    v: IoVariable,
    loc: i32,
) -> Result<(), String> {
    let f4 = AggType::VECTOR4 | AggType::FP32;
    let vertices = input_vertex_count(d.input_topology);
    let g = |builtin, agg, inner_len| GsInput {
        v,
        loc,
        builtin,
        agg,
        inner_len,
        vertices,
    };
    match v {
        IoVariable::UserDefined if d.ia_indexing => {
            let mut spec = g(None, f4, Some(32));
            spec.loc = 0;
            declare_gs_input(mb, plan, spec)
        }
        IoVariable::UserDefined => declare_gs_input(mb, plan, g(None, f4, None)),
        IoVariable::Position => declare_gs_input(mb, plan, g(Some(BI_POSITION), f4, None)),
        IoVariable::PointSize => {
            declare_gs_input(mb, plan, g(Some(BI_POINT_SIZE), AggType::FP32, None))
        }
        IoVariable::ClipDistance => {
            mb.cap(CAP_CLIP_DISTANCE);
            declare_gs_input(mb, plan, g(Some(BI_CLIP_DISTANCE), AggType::FP32, Some(8)))
        }
        IoVariable::PrimitiveId => {
            declare_builtin(mb, plan, v, false, BI_PRIMITIVE_ID, AggType::U32, None).map(|_| ())
        }
        IoVariable::InvocationId => {
            declare_builtin(mb, plan, v, false, BI_INVOCATION_ID, AggType::U32, None).map(|_| ())
        }
        _ => Err(format!("unported: input variable {} in stage gs", v.0)),
    }
}

/// Emits the execution modes of a geometry shader: input and output primitive, invocations, and maximum vertices.
pub(super) fn emit_geometry_modes(mb: &mut ModuleBuilder, entry_id: u32, d: &Definitions) {
    let input = match d.input_topology {
        0 => MODE_INPUT_POINTS,
        1 => MODE_INPUT_LINES,
        2 => MODE_INPUT_LINES_ADJACENCY,
        4 => MODE_INPUT_TRIANGLES_ADJACENCY,
        _ => MODE_TRIANGLES,
    };
    // OutputTopology: PointList 1, LineStrip 6, TriangleStrip 7
    let output = match d.output_topology {
        1 => MODE_OUTPUT_POINTS,
        6 => MODE_OUTPUT_LINE_STRIP,
        _ => MODE_OUTPUT_TRIANGLE_STRIP,
    };
    let invocations = u32::try_from(d.threads_per_input_primitive)
        .unwrap_or(1)
        .max(1);
    let max_vertices = u32::try_from(d.max_output_vertices).unwrap_or(0);
    mb.execution_mode(entry_id, input, &[]);
    mb.execution_mode(entry_id, MODE_INVOCATIONS, &[invocations]);
    mb.execution_mode(entry_id, output, &[]);
    mb.execution_mode(entry_id, MODE_OUTPUT_VERTICES, &[max_vertices]);
}
