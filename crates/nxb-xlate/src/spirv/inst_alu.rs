//! SPIR-V emission for arithmetic, logic, comparison, conversion, bitfield, half2, and derivative instructions.

use super::consts::*;
use super::ctx::{EmitCtx, Eval, R, Val};
use super::types::{agg_type_id, const_of_agg, lanes_of, scalar_of};
use crate::ir::Inst;
use crate::ir::agg::AggType;
use crate::structured::ast::OpData;

const F: AggType = AggType::FP32;
const S: AggType = AggType::S32;
const U: AggType = AggType::U32;
const B: AggType = AggType::BOOL;

fn flags(o: &OpData) -> R<AggType> {
    if o.inst.0 & Inst::FP64 != 0 {
        Err("unported: 64 bit float in SPIR-V".into())
    } else if o.inst.0 & Inst::FP32 != 0 {
        Ok(F)
    } else {
        Ok(S)
    }
}

fn glsl_un(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    o: &OpData,
    f_op: u32,
    s_op: Option<u32>,
) -> R<Val> {
    let t = flags(o)?;
    let a = ev.get(ctx, t, ctx.src(o, 0)?)?;
    let gop = if t == F {
        f_op
    } else {
        s_op.ok_or("no integer form of this instruction")?
    };
    let ty = agg_type_id(ctx.mb, t)?;
    let id = ctx.emit_glsl(gop, ty, &[a.id]);
    Ok(Val::new(id, t))
}

fn bin_op(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    o: &OpData,
    f_op: u16,
    s_op: Option<u16>,
) -> R<Val> {
    let t = flags(o)?;
    let spv_op = if t == F {
        f_op
    } else {
        s_op.ok_or("no integer form of this instruction")?
    };
    let a = ev.get(ctx, t, ctx.src(o, 0)?)?;
    let b = ev.get(ctx, t, ctx.src(o, 1)?)?;
    let ty = agg_type_id(ctx.mb, t)?;
    let id = ctx.emit_op(spv_op, ty, &[a.id, b.id]);
    Ok(Val::new(id, t))
}

fn glsl_bin(ctx: &mut EmitCtx<'_>, ev: &mut dyn Eval, o: &OpData, t: AggType, gop: u32) -> R<Val> {
    let a = ev.get(ctx, t, ctx.src(o, 0)?)?;
    let b = ev.get(ctx, t, ctx.src(o, 1)?)?;
    let ty = agg_type_id(ctx.mb, t)?;
    let id = ctx.emit_glsl(gop, ty, &[a.id, b.id]);
    Ok(Val::new(id, t))
}

fn glsl_tri(ctx: &mut EmitCtx<'_>, ev: &mut dyn Eval, o: &OpData, t: AggType, gop: u32) -> R<Val> {
    let a = ev.get(ctx, t, ctx.src(o, 0)?)?;
    let b = ev.get(ctx, t, ctx.src(o, 1)?)?;
    let c = ev.get(ctx, t, ctx.src(o, 2)?)?;
    let ty = agg_type_id(ctx.mb, t)?;
    let id = ctx.emit_glsl(gop, ty, &[a.id, b.id, c.id]);
    Ok(Val::new(id, t))
}

fn cmp_op(ctx: &mut EmitCtx<'_>, ev: &mut dyn Eval, o: &OpData, t: AggType, spv_op: u16) -> R<Val> {
    let a = ev.get(ctx, t, ctx.src(o, 0)?)?;
    let b = ev.get(ctx, t, ctx.src(o, 1)?)?;
    let bty = agg_type_id(ctx.mb, B)?;
    let id = ctx.emit_op(spv_op, bty, &[a.id, b.id]);
    Ok(Val::new(id, B))
}

fn conv_op(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    o: &OpData,
    from: AggType,
    to: AggType,
    spv_op: u16,
) -> R<Val> {
    let a = ev.get(ctx, from, ctx.src(o, 0)?)?;
    let ty = agg_type_id(ctx.mb, to)?;
    let id = ctx.emit_op(spv_op, ty, &[a.id]);
    Ok(Val::new(id, to))
}

pub(super) fn emit_alu(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
) -> R<Option<Val>> {
    let v = match inst {
        Inst::Absolute => glsl_un(ctx, ev, o, GLSL_FABS, Some(GLSL_SABS))?,
        Inst::Add => bin_op(ctx, ev, o, OP_F_ADD, Some(OP_I_ADD))?,
        Inst::Subtract => bin_op(ctx, ev, o, OP_F_SUB, Some(OP_I_SUB))?,
        Inst::Multiply => bin_op(ctx, ev, o, OP_F_MUL, Some(OP_I_MUL))?,
        Inst::Divide => bin_op(ctx, ev, o, OP_F_DIV, Some(OP_S_DIV))?,
        Inst::Negate => {
            let t = flags(o)?;
            let a = ev.get(ctx, t, ctx.src(o, 0)?)?;
            let ty = agg_type_id(ctx.mb, t)?;
            let op = if t == F { OP_F_NEGATE } else { OP_S_NEGATE };
            Val::new(ctx.emit_op(op, ty, &[a.id]), t)
        }
        Inst::Ceiling => glsl_un(ctx, ev, o, GLSL_CEIL, None)?,
        Inst::Floor => glsl_un(ctx, ev, o, GLSL_FLOOR, None)?,
        Inst::Truncate => glsl_un(ctx, ev, o, GLSL_TRUNC, None)?,
        Inst::Round => glsl_un(ctx, ev, o, GLSL_ROUND_EVEN, None)?,
        Inst::Cosine => glsl_un(ctx, ev, o, GLSL_COS, None)?,
        Inst::Sine => glsl_un(ctx, ev, o, GLSL_SIN, None)?,
        Inst::ExponentB2 => glsl_un(ctx, ev, o, GLSL_EXP2, None)?,
        Inst::LogarithmB2 => glsl_un(ctx, ev, o, GLSL_LOG2, None)?,
        Inst::SquareRoot => glsl_un(ctx, ev, o, GLSL_SQRT, None)?,
        Inst::ReciprocalSquareRoot => glsl_un(ctx, ev, o, GLSL_INV_SQRT, None)?,
        Inst::FusedMultiplyAdd => {
            if flags(o)? != F {
                return Err("no integer form of FusedMultiplyAdd".into());
            }
            glsl_tri(ctx, ev, o, F, GLSL_FMA)?
        }
        Inst::Clamp => {
            let t = flags(o)?;
            let gop = if t == F { GLSL_FCLAMP } else { GLSL_SCLAMP };
            glsl_tri(ctx, ev, o, t, gop)?
        }
        Inst::Minimum => {
            let t = flags(o)?;
            let gop = if t == F { GLSL_FMIN } else { GLSL_SMIN };
            glsl_bin(ctx, ev, o, t, gop)?
        }
        Inst::Maximum => {
            let t = flags(o)?;
            let gop = if t == F { GLSL_FMAX } else { GLSL_SMAX };
            glsl_bin(ctx, ev, o, t, gop)?
        }
        Inst::ClampU32 => glsl_tri(ctx, ev, o, U, GLSL_UCLAMP)?,
        Inst::MinimumU32 => glsl_bin(ctx, ev, o, U, GLSL_UMIN)?,
        Inst::MaximumU32 => glsl_bin(ctx, ev, o, U, GLSL_UMAX)?,
        Inst::Modulo => {
            if flags(o)? != F {
                return Err("no integer form of Modulo".into());
            }
            let x = ev.get(ctx, F, ctx.src(o, 0)?)?;
            let y = ev.get(ctx, F, ctx.src(o, 1)?)?;
            let fty = agg_type_id(ctx.mb, F)?;
            let q = ctx.emit_op(OP_F_DIV, fty, &[x.id, y.id]);
            let fl = ctx.emit_glsl(GLSL_FLOOR, fty, &[q]);
            let prod = ctx.emit_op(OP_F_MUL, fty, &[y.id, fl]);
            let res = ctx.emit_op(OP_F_SUB, fty, &[x.id, prod]);
            Val::new(res, F)
        }
        Inst::CompareEqual => {
            let t = flags(o)?;
            cmp_op(
                ctx,
                ev,
                o,
                t,
                if t == F { OP_F_ORD_EQUAL } else { OP_I_EQUAL },
            )?
        }
        Inst::CompareGreater => {
            let t = flags(o)?;
            cmp_op(
                ctx,
                ev,
                o,
                t,
                if t == F {
                    OP_F_ORD_GREATER_THAN
                } else {
                    OP_S_GREATER_THAN
                },
            )?
        }
        Inst::CompareGreaterOrEqual => {
            let t = flags(o)?;
            cmp_op(
                ctx,
                ev,
                o,
                t,
                if t == F {
                    OP_F_ORD_GREATER_THAN_EQUAL
                } else {
                    OP_S_GREATER_THAN_EQUAL
                },
            )?
        }
        Inst::CompareLess => {
            let t = flags(o)?;
            cmp_op(
                ctx,
                ev,
                o,
                t,
                if t == F {
                    OP_F_ORD_LESS_THAN
                } else {
                    OP_S_LESS_THAN
                },
            )?
        }
        Inst::CompareLessOrEqual => {
            let t = flags(o)?;
            cmp_op(
                ctx,
                ev,
                o,
                t,
                if t == F {
                    OP_F_ORD_LESS_THAN_EQUAL
                } else {
                    OP_S_LESS_THAN_EQUAL
                },
            )?
        }
        Inst::CompareNotEqual => {
            let t = flags(o)?;
            cmp_op(
                ctx,
                ev,
                o,
                t,
                if t == F {
                    OP_F_UNORD_NOT_EQUAL
                } else {
                    OP_I_NOT_EQUAL
                },
            )?
        }
        Inst::CompareGreaterU32 => cmp_op(ctx, ev, o, U, OP_U_GREATER_THAN)?,
        Inst::CompareGreaterOrEqualU32 => cmp_op(ctx, ev, o, U, OP_U_GREATER_THAN_EQUAL)?,
        Inst::CompareLessU32 => cmp_op(ctx, ev, o, U, OP_U_LESS_THAN)?,
        Inst::CompareLessOrEqualU32 => cmp_op(ctx, ev, o, U, OP_U_LESS_THAN_EQUAL)?,
        Inst::ConditionalSelect => {
            let t = flags(o)?;
            let c = ev.get(ctx, B, ctx.src(o, 0)?)?;
            let a = ev.get(ctx, t, ctx.src(o, 1)?)?;
            let b = ev.get(ctx, t, ctx.src(o, 2)?)?;
            let ty = agg_type_id(ctx.mb, t)?;
            let id = ctx.emit_op(OP_SELECT, ty, &[c.id, a.id, b.id]);
            Val::new(id, t)
        }
        Inst::ConvertFP32ToS32 => conv_op(ctx, ev, o, F, S, OP_CONVERT_F_TO_S)?,
        Inst::ConvertFP32ToU32 => conv_op(ctx, ev, o, F, U, OP_CONVERT_F_TO_U)?,
        Inst::ConvertS32ToFP32 => conv_op(ctx, ev, o, S, F, OP_CONVERT_S_TO_F)?,
        Inst::ConvertU32ToFP32 => conv_op(ctx, ev, o, U, F, OP_CONVERT_U_TO_F)?,
        Inst::ConvertFP32ToFP64
        | Inst::ConvertFP64ToFP32
        | Inst::ConvertFP64ToS32
        | Inst::ConvertFP64ToU32
        | Inst::ConvertS32ToFP64
        | Inst::ConvertU32ToFP64
        | Inst::PackDouble2x32
        | Inst::UnpackDouble2x32 => return Err("unported: 64 bit float in SPIR-V".into()),
        Inst::Ddx | Inst::Ddy => {
            ctx.mb.cap(CAP_DERIVATIVE_CONTROL);
            let a = ev.get(ctx, F, ctx.src(o, 0)?)?;
            let fty = agg_type_id(ctx.mb, F)?;
            let op = if inst == Inst::Ddx { OP_DPDX } else { OP_DPDY };
            Val::new(ctx.emit_op(op, fty, &[a.id]), F)
        }
        Inst::BitCount => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            Val::new(ctx.emit_op(OP_BIT_COUNT, sty, &[a.id]), S)
        }
        Inst::BitfieldExtractS32 => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, U, ctx.src(o, 1)?)?;
            let c = ev.get(ctx, U, ctx.src(o, 2)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            Val::new(
                ctx.emit_op(OP_BIT_FIELD_S_EXTRACT, sty, &[a.id, b.id, c.id]),
                S,
            )
        }
        Inst::BitfieldExtractU32 => {
            let a = ev.get(ctx, U, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, U, ctx.src(o, 1)?)?;
            let c = ev.get(ctx, U, ctx.src(o, 2)?)?;
            let uty = agg_type_id(ctx.mb, U)?;
            Val::new(
                ctx.emit_op(OP_BIT_FIELD_U_EXTRACT, uty, &[a.id, b.id, c.id]),
                U,
            )
        }
        Inst::BitfieldInsert => {
            let a = ev.get(ctx, U, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, U, ctx.src(o, 1)?)?;
            let c = ev.get(ctx, U, ctx.src(o, 2)?)?;
            let d = ev.get(ctx, U, ctx.src(o, 3)?)?;
            let uty = agg_type_id(ctx.mb, U)?;
            Val::new(
                ctx.emit_op(OP_BIT_FIELD_INSERT, uty, &[a.id, b.id, c.id, d.id]),
                U,
            )
        }
        Inst::BitfieldReverse => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            Val::new(ctx.emit_op(OP_BIT_REVERSE, sty, &[a.id]), S)
        }
        Inst::BitwiseAnd | Inst::BitwiseOr | Inst::BitwiseExclusiveOr => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, S, ctx.src(o, 1)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            let op = match inst {
                Inst::BitwiseAnd => OP_BITWISE_AND,
                Inst::BitwiseOr => OP_BITWISE_OR,
                _ => OP_BITWISE_XOR,
            };
            Val::new(ctx.emit_op(op, sty, &[a.id, b.id]), S)
        }
        Inst::BitwiseNot => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            Val::new(ctx.emit_op(OP_NOT, sty, &[a.id]), S)
        }
        Inst::ShiftLeft | Inst::ShiftRightS32 => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, U, ctx.src(o, 1)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            let op = if inst == Inst::ShiftLeft {
                OP_SHIFT_LEFT_LOGICAL
            } else {
                OP_SHIFT_RIGHT_ARITHMETIC
            };
            Val::new(ctx.emit_op(op, sty, &[a.id, b.id]), S)
        }
        Inst::ShiftRightU32 => {
            let a = ev.get(ctx, U, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, U, ctx.src(o, 1)?)?;
            let uty = agg_type_id(ctx.mb, U)?;
            Val::new(ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[a.id, b.id]), U)
        }
        Inst::FindLSB => {
            let a = ev.get(ctx, U, ctx.src(o, 0)?)?;
            let uty = agg_type_id(ctx.mb, U)?;
            let id = ctx.emit_glsl(GLSL_FIND_I_LSB, uty, &[a.id]);
            Val::new(id, U)
        }
        Inst::FindMSBS32 => {
            let a = ev.get(ctx, S, ctx.src(o, 0)?)?;
            let sty = agg_type_id(ctx.mb, S)?;
            Val::new(ctx.emit_glsl(GLSL_FIND_S_MSB, sty, &[a.id]), S)
        }
        Inst::FindMSBU32 => {
            let a = ev.get(ctx, U, ctx.src(o, 0)?)?;
            let uty = agg_type_id(ctx.mb, U)?;
            Val::new(ctx.emit_glsl(GLSL_FIND_U_MSB, uty, &[a.id]), U)
        }
        Inst::MultiplyHighS32 | Inst::MultiplyHighU32 => {
            let signed = inst == Inst::MultiplyHighS32;
            let a_u = ev.get(ctx, U, ctx.src(o, 0)?)?.id;
            let b_u = ev.get(ctx, U, ctx.src(o, 1)?)?.id;
            let uty = agg_type_id(ctx.mb, U)?;
            let mask16 = ctx.mb.const_u32(0xffff);
            let sh16 = ctx.mb.const_u32(16);
            let a0 = ctx.emit_op(OP_BITWISE_AND, uty, &[a_u, mask16]);
            let a1 = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[a_u, sh16]);
            let b0 = ctx.emit_op(OP_BITWISE_AND, uty, &[b_u, mask16]);
            let b1 = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[b_u, sh16]);
            let p00 = ctx.emit_op(OP_I_MUL, uty, &[a0, b0]);
            let p01 = ctx.emit_op(OP_I_MUL, uty, &[a0, b1]);
            let p10 = ctx.emit_op(OP_I_MUL, uty, &[a1, b0]);
            let p11 = ctx.emit_op(OP_I_MUL, uty, &[a1, b1]);
            let p00_hi = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[p00, sh16]);
            let p01_lo = ctx.emit_op(OP_BITWISE_AND, uty, &[p01, mask16]);
            let p10_lo = ctx.emit_op(OP_BITWISE_AND, uty, &[p10, mask16]);
            let m0 = ctx.emit_op(OP_I_ADD, uty, &[p00_hi, p01_lo]);
            let mid = ctx.emit_op(OP_I_ADD, uty, &[m0, p10_lo]);
            let mid_hi = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[mid, sh16]);
            let p01_hi = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[p01, sh16]);
            let p10_hi = ctx.emit_op(OP_SHIFT_RIGHT_LOGICAL, uty, &[p10, sh16]);
            let h0 = ctx.emit_op(OP_I_ADD, uty, &[p11, p01_hi]);
            let h1 = ctx.emit_op(OP_I_ADD, uty, &[h0, p10_hi]);
            let hi_u = ctx.emit_op(OP_I_ADD, uty, &[h1, mid_hi]);
            if !signed {
                Val::new(hi_u, U)
            } else {
                let sty = agg_type_id(ctx.mb, S)?;
                let bty = agg_type_id(ctx.mb, B)?;
                let a_s = ctx.emit_op(OP_BITCAST, sty, &[a_u]);
                let b_s = ctx.emit_op(OP_BITCAST, sty, &[b_u]);
                let hi_s = ctx.emit_op(OP_BITCAST, sty, &[hi_u]);
                let zero_s = ctx.mb.const_s32(0);
                let a_neg = ctx.emit_op(OP_S_LESS_THAN, bty, &[a_s, zero_s]);
                let b_neg = ctx.emit_op(OP_S_LESS_THAN, bty, &[b_s, zero_s]);
                let adj_a = ctx.emit_op(OP_SELECT, sty, &[a_neg, b_s, zero_s]);
                let adj_b = ctx.emit_op(OP_SELECT, sty, &[b_neg, a_s, zero_s]);
                let s1 = ctx.emit_op(OP_I_SUB, sty, &[hi_s, adj_a]);
                let s2 = ctx.emit_op(OP_I_SUB, sty, &[s1, adj_b]);
                Val::new(s2, S)
            }
        }
        Inst::PackHalf2x16 => {
            let a = ev.get(ctx, F, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, F, ctx.src(o, 1)?)?;
            let v2ty = agg_type_id(ctx.mb, F | AggType::VECTOR2)?;
            let vec = ctx.emit_op(OP_COMPOSITE_CONSTRUCT, v2ty, &[a.id, b.id]);
            let uty = agg_type_id(ctx.mb, U)?;
            Val::new(ctx.emit_glsl(GLSL_PACK_HALF_2X16, uty, &[vec]), U)
        }
        Inst::UnpackHalf2x16 => {
            let a = ev.get(ctx, U, ctx.src(o, 0)?)?;
            let v2ty = agg_type_id(ctx.mb, F | AggType::VECTOR2)?;
            let vec = ctx.emit_glsl(GLSL_UNPACK_HALF_2X16, v2ty, &[a.id]);
            let fty = agg_type_id(ctx.mb, F)?;
            let comp = (o.index as u32).min(1);
            Val::new(ctx.emit_op(OP_COMPOSITE_EXTRACT, fty, &[vec, comp]), F)
        }
        Inst::IsNan => {
            if flags(o)? != F {
                return Err("no integer form of IsNan".into());
            }
            let a = ev.get(ctx, F, ctx.src(o, 0)?)?;
            let bty = agg_type_id(ctx.mb, B)?;
            Val::new(ctx.emit_op(OP_IS_NAN, bty, &[a.id]), B)
        }
        Inst::LogicalAnd | Inst::LogicalOr | Inst::LogicalExclusiveOr => {
            let a = ev.get(ctx, B, ctx.src(o, 0)?)?;
            let b = ev.get(ctx, B, ctx.src(o, 1)?)?;
            let bty = agg_type_id(ctx.mb, B)?;
            let op = match inst {
                Inst::LogicalAnd => OP_LOGICAL_AND,
                Inst::LogicalOr => OP_LOGICAL_OR,
                _ => OP_LOGICAL_NOT_EQUAL,
            };
            Val::new(ctx.emit_op(op, bty, &[a.id, b.id]), B)
        }
        Inst::LogicalNot => {
            let a = ev.get(ctx, B, ctx.src(o, 0)?)?;
            let bty = agg_type_id(ctx.mb, B)?;
            Val::new(ctx.emit_op(OP_LOGICAL_NOT, bty, &[a.id]), B)
        }
        Inst::VectorExtract => {
            let v = ev.eval(ctx, ctx.src(o, 0)?)?;
            let elem_agg = scalar_of(v.ty);
            if lanes_of(v.ty) <= 1 {
                return Ok(Some(Val::new(v.id, elem_agg)));
            }
            let elem_ty = agg_type_id(ctx.mb, elem_agg)?;
            let idx_node = ctx.src(o, 1)?;
            let id = if let Some(c) = ctx.const_of(idx_node) {
                ctx.emit_op(OP_COMPOSITE_EXTRACT, elem_ty, &[v.id, c as u32])
            } else {
                let idx = ev.get(ctx, S, idx_node)?;
                ctx.emit_op(OP_VECTOR_EXTRACT_DYNAMIC, elem_ty, &[v.id, idx.id])
            };
            Val::new(id, elem_agg)
        }
        Inst::Copy => ev.eval(ctx, ctx.src(o, 0)?)?,
        _ => return Ok(None),
    };
    let _ = const_of_agg;
    Ok(Some(v))
}
