//! SPIR-V emission for memory loads/stores/atomics, stage I/O, barriers, and subgroup instructions.

use super::consts::*;
use super::ctx::{EmitCtx, Eval, R, Val};
use super::refl::Stage;
use super::types::{agg_scalar_type_id, agg_type_id, lanes_of, scalar_of};
use crate::ir::agg::AggType;
use crate::ir::{Inst, IoVariable, StorageKind};
use crate::structured::ast::OpData;

fn is_atomic(inst: Inst) -> bool {
    matches!(
        inst,
        Inst::AtomicAdd
            | Inst::AtomicAnd
            | Inst::AtomicCompareAndSwap
            | Inst::AtomicMinS32
            | Inst::AtomicMinU32
            | Inst::AtomicMaxS32
            | Inst::AtomicMaxU32
            | Inst::AtomicOr
            | Inst::AtomicSwap
            | Inst::AtomicXor
    )
}

enum Place {
    Ptr {
        ptr_id: u32,
        ty: AggType,
        mem: AggType,
        scope: u32,
        sem: u32,
        atomic_ok: bool,
    },
    Val(Val),
}

fn buffer_place(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
    trailing: usize,
) -> R<Place> {
    let cb = o.storage_kind == StorageKind::ConstantBuffer;
    let binding = ctx
        .const_of(ctx.src(o, 0)?)
        .ok_or("buffer access without constant binding")?;
    let field = ctx
        .const_of(ctx.src(o, 1)?)
        .ok_or("buffer access without constant field")?;
    let bv = if cb { &ctx.res.cbs } else { &ctx.res.sbs }
        .get(&binding)
        .ok_or_else(|| format!("buffer {binding} not declared"))?
        .clone();
    let f = bv
        .def
        .fields
        .get(field as usize)
        .ok_or("buffer field out of range")?;
    let ty = scalar_of(f.ty);
    let mem = if ty == AggType::BOOL {
        AggType::U32
    } else {
        ty
    };
    let sc = if cb { SC_UNIFORM } else { SC_STORAGE_BUFFER };
    let std140 = bv.def.layout != 1;
    let is_arr = f.ty.0 & AggType::ARRAY.0 != 0;
    let cas = usize::from(inst == Inst::AtomicCompareAndSwap);
    let end = o.sources.len() - trailing - cas;

    let mut chain = vec![bv.var_id, ctx.mb.const_s32(field)];
    if std140 && is_arr && lanes_of(f.ty) == 1 {
        let idx = ev.get(ctx, AggType::S32, ctx.src(o, 2)?)?;
        chain.push(idx.id);
        chain.push(ctx.mb.const_s32(0));
    } else {
        for i in 2..end {
            let idx = ev.get(ctx, AggType::S32, ctx.src(o, i)?)?;
            chain.push(idx.id);
        }
    }
    let elem_ty = agg_scalar_type_id(ctx.mb, mem)?;
    let ptr_ty = ctx.mb.ty_ptr(sc, elem_ty);
    let ptr_id = ctx.emit_op(OP_ACCESS_CHAIN, ptr_ty, &chain);
    Ok(Place::Ptr {
        ptr_id,
        ty,
        mem,
        scope: SCOPE_DEVICE,
        sem: SEM_RELAXED,
        atomic_ok: !cb,
    })
}

fn memory_place(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
    trailing: usize,
) -> R<Place> {
    let local = o.storage_kind == StorageKind::LocalMemory;
    let id = ctx
        .const_of(ctx.src(o, 0)?)
        .ok_or("memory access without constant id")?;
    let mv = if local {
        &ctx.res.local_mems
    } else {
        &ctx.res.shared_mems
    }
    .get(&id)
    .ok_or("memory variable not declared")?
    .clone();

    let cas = usize::from(inst == Inst::AtomicCompareAndSwap);
    let end = o.sources.len() - trailing - cas;
    let ptr_id = if mv.is_array || end > 1 {
        let mut chain = vec![mv.var_id];
        for i in 1..end {
            let idx = ev.get(ctx, AggType::S32, ctx.src(o, i)?)?;
            chain.push(idx.id);
        }
        let ptr_ty = ctx.mb.ty_ptr(mv.storage_class, mv.elem_ty);
        ctx.emit_op(OP_ACCESS_CHAIN, ptr_ty, &chain)
    } else {
        mv.var_id
    };
    Ok(Place::Ptr {
        ptr_id,
        ty: mv.scalar_agg,
        mem: mv.scalar_agg,
        scope: if local { SCOPE_DEVICE } else { SCOPE_WORKGROUP },
        sem: if local {
            SEM_RELAXED
        } else {
            SEM_WORKGROUP_MEMORY
        },
        atomic_ok: !local,
    })
}

fn io_place(ctx: &mut EmitCtx<'_>, ev: &mut dyn Eval, o: &OpData, trailing: usize) -> R<Place> {
    let out = o.storage_kind == StorageKind::Output;
    let var = IoVariable(
        ctx.const_of(ctx.src(o, 0)?)
            .ok_or("io access without constant variable")? as u32,
    );

    if !out && var == IoVariable::VertexId {
        let vi = ctx
            .io
            .inputs
            .get(&(IoVariable::VertexIndex.0, 0))
            .ok_or("VertexIndex missing")?
            .clone();
        let bv = ctx
            .io
            .inputs
            .get(&(IoVariable::BaseVertex.0, 0))
            .ok_or("BaseVertex missing")?
            .clone();
        let u_ty = agg_type_id(ctx.mb, AggType::U32)?;
        let vi_val = ctx.emit_op(OP_LOAD, u_ty, &[vi.var_id]);
        let bv_val = ctx.emit_op(OP_LOAD, u_ty, &[bv.var_id]);
        let diff = ctx.emit_op(OP_I_SUB, u_ty, &[vi_val, bv_val]);
        return Ok(Place::Val(Val::new(diff, AggType::U32)));
    }
    if !out && var == IoVariable::InstanceId {
        let ii = ctx
            .io
            .inputs
            .get(&(IoVariable::InstanceIndex.0, 0))
            .ok_or("InstanceIndex missing")?
            .clone();
        let bi = ctx
            .io
            .inputs
            .get(&(IoVariable::BaseInstance.0, 0))
            .ok_or("BaseInstance missing")?
            .clone();
        let u_ty = agg_type_id(ctx.mb, AggType::U32)?;
        let ii_val = ctx.emit_op(OP_LOAD, u_ty, &[ii.var_id]);
        let bi_val = ctx.emit_op(OP_LOAD, u_ty, &[bi.var_id]);
        let diff = ctx.emit_op(OP_I_SUB, u_ty, &[ii_val, bi_val]);
        return Ok(Place::Val(Val::new(diff, AggType::U32)));
    }

    let d = &ctx.props.definitions;
    let indexed = var == IoVariable::UserDefined && if out { d.oa_indexing } else { d.ia_indexing };
    let (at, loc) = if indexed {
        (1usize, 0i32)
    } else if d.has_per_location_input_or_output(var, out) {
        let l = ctx
            .const_of(ctx.src(o, 1)?)
            .ok_or("io access without constant location")?;
        (2usize, l)
    } else {
        (1usize, 0i32)
    };

    let lookup_var = if !out && var == IoVariable::ThreadKill {
        IoVariable::HelperInvocation
    } else {
        var
    };
    let iv = if out {
        ctx.io.outputs.get(&(lookup_var.0, loc))
    } else {
        ctx.io.inputs.get(&(lookup_var.0, loc))
    }
    .ok_or_else(|| format!("unported: io variable {} loc {loc}", var.0))?
    .clone();

    let end = o.sources.len() - trailing;
    let sc = if out { SC_OUTPUT } else { SC_INPUT };
    let elem_agg = scalar_of(iv.agg);
    let elem_ty = agg_type_id(ctx.mb, elem_agg)?;
    let indexable = indexed
        || var == IoVariable::ClipDistance
        || lanes_of(iv.agg) > 1
        || iv.per_vertex.is_some();

    if end > at && indexable {
        let mut chain = vec![iv.var_id];
        for i in at..end {
            let src = ctx.src(o, i)?;
            let idx = match iv.per_vertex {
                // The vertex of a geometry input comes first. Keep it inside the input primitive: an index past the
                // array is undefined behaviour in Vulkan.
                Some(n) if i == at => {
                    let v = ev.get(ctx, AggType::U32, src)?;
                    let u_ty = agg_type_id(ctx.mb, AggType::U32)?;
                    let last = ctx.mb.const_u32(n.saturating_sub(1));
                    ctx.emit_glsl(GLSL_UMIN, u_ty, &[v.id, last])
                }
                _ => ev.get(ctx, AggType::S32, src)?.id,
            };
            chain.push(idx);
        }
        let whole_vertex = iv.per_vertex.is_some() && end - at == 1;
        if whole_vertex && (indexed || var == IoVariable::ClipDistance) {
            return Err("unported: whole per-vertex array input in SPIR-V".into());
        }
        let (elem_agg, elem_ty) = if whole_vertex {
            (iv.agg, agg_type_id(ctx.mb, iv.agg)?)
        } else {
            (elem_agg, elem_ty)
        };
        let ptr_ty = ctx.mb.ty_ptr(sc, elem_ty);
        let ptr_id = ctx.emit_op(OP_ACCESS_CHAIN, ptr_ty, &chain);
        Ok(Place::Ptr {
            ptr_id,
            ty: elem_agg,
            mem: elem_agg,
            scope: SCOPE_DEVICE,
            sem: SEM_RELAXED,
            atomic_ok: false,
        })
    } else {
        Ok(Place::Ptr {
            ptr_id: iv.var_id,
            ty: iv.agg,
            mem: iv.agg,
            scope: SCOPE_DEVICE,
            sem: SEM_RELAXED,
            atomic_ok: false,
        })
    }
}

struct AtomicTarget {
    ptr_id: u32,
    ty: AggType,
    scope: u32,
    sem: u32,
}

fn emit_atomic(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
    tgt: AtomicTarget,
) -> R<Val> {
    let signed = matches!(inst, Inst::AtomicMinS32 | Inst::AtomicMaxS32);
    let vty = if signed { AggType::S32 } else { AggType::U32 };
    let spv_vty = agg_type_id(ctx.mb, vty)?;
    let scope_id = ctx.mb.const_u32(tgt.scope);
    let sem_id = ctx.mb.const_u32(tgt.sem);
    let n = o.sources.len();

    let id = if inst == Inst::AtomicCompareAndSwap {
        let cmp = ev.get(ctx, tgt.ty, ctx.src(o, n - 2)?)?;
        let cmp = ctx.cast_val(cmp, vty)?;
        let val = ev.get(ctx, tgt.ty, ctx.src(o, n - 1)?)?;
        let val = ctx.cast_val(val, vty)?;
        ctx.emit_op(
            OP_ATOMIC_COMPARE_EXCHANGE,
            spv_vty,
            &[tgt.ptr_id, scope_id, sem_id, sem_id, val.id, cmp.id],
        )
    } else {
        let val = ev.get(ctx, tgt.ty, ctx.src(o, n - 1)?)?;
        let val = ctx.cast_val(val, vty)?;
        let op = match inst {
            Inst::AtomicAdd => OP_ATOMIC_I_ADD,
            Inst::AtomicAnd => OP_ATOMIC_AND,
            Inst::AtomicOr => OP_ATOMIC_OR,
            Inst::AtomicXor => OP_ATOMIC_XOR,
            Inst::AtomicMinS32 => OP_ATOMIC_S_MIN,
            Inst::AtomicMinU32 => OP_ATOMIC_U_MIN,
            Inst::AtomicMaxS32 => OP_ATOMIC_S_MAX,
            Inst::AtomicMaxU32 => OP_ATOMIC_U_MAX,
            Inst::AtomicSwap => OP_ATOMIC_EXCHANGE,
            _ => return Err("unsupported atomic instruction".into()),
        };
        ctx.emit_op(op, spv_vty, &[tgt.ptr_id, scope_id, sem_id, val.id])
    };
    ctx.cast_val(Val::new(id, vty), tgt.ty)
}

pub(super) fn emit_memory(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
) -> R<Option<Val>> {
    let trailing = usize::from(inst == Inst::Store || is_atomic(inst));
    let place = match o.storage_kind {
        StorageKind::ConstantBuffer | StorageKind::StorageBuffer => {
            buffer_place(ctx, ev, inst, o, trailing)?
        }
        StorageKind::LocalMemory | StorageKind::SharedMemory => {
            memory_place(ctx, ev, inst, o, trailing)?
        }
        StorageKind::Input | StorageKind::Output => io_place(ctx, ev, o, trailing)?,
        StorageKind::GlobalMemory => {
            return Err("unported: raw global memory pointer in SPIR-V".into());
        }
        other => return Err(format!("unported: storage kind {}", other.0)),
    };

    match place {
        Place::Val(v) => match inst {
            Inst::Load => Ok(Some(v)),
            _ => Err("cannot store or atomic to read-only built-in expression".into()),
        },
        Place::Ptr {
            ptr_id,
            ty,
            mem,
            scope,
            sem,
            atomic_ok,
        } => match inst {
            Inst::Load => {
                let spv_mem = agg_type_id(ctx.mb, mem)?;
                let loaded = ctx.emit_op(OP_LOAD, spv_mem, &[ptr_id]);
                Ok(Some(ctx.cast_val(Val::new(loaded, mem), ty)?))
            }
            Inst::Store => {
                let last = ctx.src(o, o.sources.len() - 1)?;
                let v = ev.get(ctx, ty, last)?;
                let v = ctx.cast_val(v, mem)?;
                ctx.emit_void(OP_STORE, &[ptr_id, v.id]);
                Ok(None)
            }
            _ => {
                if !atomic_ok {
                    return Err("unported: atomic on non-shared/storage memory".into());
                }
                emit_atomic(
                    ctx,
                    ev,
                    inst,
                    o,
                    AtomicTarget {
                        ptr_id,
                        ty,
                        scope,
                        sem,
                    },
                )
                .map(Some)
            }
        },
    }
}

pub(super) fn emit_subgroup_barrier(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
) -> R<Option<Val>> {
    let scope_sg = ctx.mb.const_u32(SCOPE_SUBGROUP);
    match inst {
        Inst::Ballot => {
            ctx.mb.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
            let p = ev.get(ctx, AggType::BOOL, ctx.src(o, 0)?)?;
            let u4 = agg_type_id(ctx.mb, AggType::U32 | AggType::VECTOR4)?;
            let ballot = ctx.emit_op(OP_GROUP_NON_UNIFORM_BALLOT, u4, &[scope_sg, p.id]);
            let uty = agg_type_id(ctx.mb, AggType::U32)?;
            let idx = (o.index as u32).min(3);
            let word = ctx.emit_op(OP_COMPOSITE_EXTRACT, uty, &[ballot, idx]);
            Ok(Some(Val::new(word, AggType::U32)))
        }
        Inst::VoteAll | Inst::VoteAny | Inst::VoteAllEqual => {
            ctx.mb.cap(CAP_GROUP_NON_UNIFORM_VOTE);
            let p = ev.get(ctx, AggType::BOOL, ctx.src(o, 0)?)?;
            let bty = agg_type_id(ctx.mb, AggType::BOOL)?;
            let op = match inst {
                Inst::VoteAll => OP_GROUP_NON_UNIFORM_ALL,
                Inst::VoteAny => OP_GROUP_NON_UNIFORM_ANY,
                _ => OP_GROUP_NON_UNIFORM_ALL_EQUAL,
            };
            Ok(Some(Val::new(
                ctx.emit_op(op, bty, &[scope_sg, p.id]),
                AggType::BOOL,
            )))
        }
        Inst::Shuffle | Inst::ShuffleDown | Inst::ShuffleUp | Inst::ShuffleXor => {
            if matches!(inst, Inst::Shuffle | Inst::ShuffleXor) {
                ctx.mb.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
            } else {
                ctx.mb.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
            }
            let val = ev.get(ctx, AggType::FP32, ctx.src(o, 0)?)?;
            let idx = ev.get(ctx, AggType::U32, ctx.src(o, 1)?)?;
            let fty = agg_type_id(ctx.mb, AggType::FP32)?;
            let op = match inst {
                Inst::Shuffle => OP_GROUP_NON_UNIFORM_SHUFFLE,
                Inst::ShuffleXor => OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
                Inst::ShuffleUp => OP_GROUP_NON_UNIFORM_SHUFFLE_UP,
                _ => OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN,
            };
            Ok(Some(Val::new(
                ctx.emit_op(op, fty, &[scope_sg, val.id, idx.id]),
                AggType::FP32,
            )))
        }
        Inst::SwizzleAdd => {
            let x = ev.get(ctx, AggType::FP32, ctx.src(o, 0)?)?;
            let y = ev.get(ctx, AggType::FP32, ctx.src(o, 1)?)?;
            let mask = ev.get(ctx, AggType::U32, ctx.src(o, 2)?)?;
            let lane_var = ctx
                .io
                .inputs
                .get(&(IoVariable::SubgroupLaneId.0, 0))
                .ok_or("SubgroupLaneId missing for SwizzleAdd")?;
            let uty = agg_type_id(ctx.mb, AggType::U32)?;
            let fty = agg_type_id(ctx.mb, AggType::FP32)?;
            let f4ty = agg_type_id(ctx.mb, AggType::FP32 | AggType::VECTOR4)?;
            let lane = ctx.emit_op(OP_LOAD, uty, &[lane_var.var_id]);
            let three = ctx.mb.const_u32(3);
            let one = ctx.mb.const_u32(1);
            let q = ctx.emit_op(OP_BITWISE_AND, uty, &[lane, three]);
            let sh = ctx.emit_op(OP_SHIFT_LEFT_LOGICAL, uty, &[q, one]);
            let shifted = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[mask.id, sh]);
            let idx = ctx.emit_op(OP_BITWISE_AND, uty, &[shifted, three]);

            let p1 = ctx.mb.const_f32(1.0);
            let n1 = ctx.mb.const_f32(-1.0);
            let z0 = ctx.mb.const_f32(0.0);
            let vx_tbl = ctx.mb.const_composite(f4ty, &[p1, n1, p1, z0]);
            let vy_tbl = ctx.mb.const_composite(f4ty, &[p1, p1, n1, p1]);
            let sx = ctx.emit_op(OP_VECTOR_EXTRACT_DYNAMIC, fty, &[vx_tbl, idx]);
            let sy = ctx.emit_op(OP_VECTOR_EXTRACT_DYNAMIC, fty, &[vy_tbl, idx]);
            let px = ctx.emit_op(OP_F_MUL, fty, &[x.id, sx]);
            let py = ctx.emit_op(OP_F_MUL, fty, &[y.id, sy]);
            let sum = ctx.emit_op(OP_F_ADD, fty, &[px, py]);
            Ok(Some(Val::new(sum, AggType::FP32)))
        }
        Inst::Barrier => {
            if ctx.stage == Stage::Compute {
                let exec = ctx.mb.const_u32(SCOPE_WORKGROUP);
                let mem = ctx.mb.const_u32(SCOPE_WORKGROUP);
                let sem = ctx.mb.const_u32(SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY);
                ctx.emit_void(OP_CONTROL_BARRIER, &[exec, mem, sem]);
            }
            Ok(None)
        }
        Inst::SubgroupBarrier => {
            let exec = ctx.mb.const_u32(SCOPE_SUBGROUP);
            let mem = ctx.mb.const_u32(SCOPE_WORKGROUP);
            let sem = ctx.mb.const_u32(SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY);
            ctx.emit_void(OP_CONTROL_BARRIER, &[exec, mem, sem]);
            Ok(None)
        }
        Inst::GroupMemoryBarrier | Inst::MemoryBarrier => {
            let (mem_scope, sem_bits) = if inst == Inst::MemoryBarrier {
                (
                    SCOPE_DEVICE,
                    SEM_ACQUIRE_RELEASE
                        | SEM_UNIFORM_MEMORY
                        | SEM_WORKGROUP_MEMORY
                        | SEM_IMAGE_MEMORY,
                )
            } else {
                (SCOPE_WORKGROUP, SEM_ACQUIRE_RELEASE | SEM_WORKGROUP_MEMORY)
            };
            let m_id = ctx.mb.const_u32(mem_scope);
            let s_id = ctx.mb.const_u32(sem_bits);
            ctx.emit_void(OP_MEMORY_BARRIER, &[m_id, s_id]);
            Ok(None)
        }
        _ => Err(format!("unported: instruction {:x}", o.inst.0)),
    }
}
