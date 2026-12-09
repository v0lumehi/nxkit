//! SPIR-V emission for texture sampling, gathers, fetches, size/LOD queries, and storage images.

use super::consts::*;
use super::ctx::{EmitCtx, Eval, R, Val};
use super::refl::Stage;
use super::resources::TexVar;
use super::types::{agg_type_id, with_lanes};
use crate::ir::Inst;
use crate::ir::agg::{AggType, format_component_type};
use crate::structured::ast::{AstTex, OpData};
use crate::types::SamplerType;

const GATHER: u32 = 1 << 1;
const DERIVATIVES: u32 = 1 << 2;
const INT_COORDS: u32 = 1 << 3;
const LOD_BIAS: u32 = 1 << 4;
const LOD_LEVEL: u32 = 1 << 5;
const OFFSET: u32 = 1 << 6;
const OFFSETS: u32 = 1 << 7;

const ATOMIC_MASK: u32 = 15 << 16;

fn dims_of(t: SamplerType) -> R<usize> {
    match t.0 & SamplerType::MASK {
        1 | 2 => Ok(1),
        3 => Ok(2),
        4 | 5 => Ok(3),
        other => Err(format!("invalid sampler dimension {other:#x}")),
    }
}

fn load_tex_var(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    o: &OpData,
    i: &mut usize,
    tv: &TexVar,
) -> R<u32> {
    let ptr = if tv.def.array_length != 1 {
        let idx = ev.get(ctx, AggType::S32, ctx.src(o, *i)?)?;
        *i += 1;
        ctx.emit_op(OP_ACCESS_CHAIN, tv.ptr_elem_ty, &[tv.var_id, idx.id])
    } else {
        tv.var_id
    };
    Ok(ctx.emit_op(OP_LOAD, tv.elem_ty, &[ptr]))
}

fn build_vec(ctx: &mut EmitCtx<'_>, elem: AggType, ids: &[u32]) -> R<(u32, AggType)> {
    if ids.len() == 1 {
        return Ok((ids[0], elem));
    }
    let agg = with_lanes(elem, ids.len() as u32);
    let ty = agg_type_id(ctx.mb, agg)?;
    Ok((ctx.emit_op(OP_COMPOSITE_CONSTRUCT, ty, ids), agg))
}

fn swizzle_result(ctx: &mut EmitCtx<'_>, v4_id: u32, comp: AggType, mask: i32) -> R<Val> {
    let lanes: Vec<u32> = (0..4u32).filter(|i| mask & (1 << i) != 0).collect();
    if lanes.len() == 4 || lanes.is_empty() {
        return Ok(Val::new(v4_id, with_lanes(comp, 4)));
    }
    if lanes.len() == 1 {
        let ty = agg_type_id(ctx.mb, comp)?;
        let id = ctx.emit_op(OP_COMPOSITE_EXTRACT, ty, &[v4_id, lanes[0]]);
        return Ok(Val::new(id, comp));
    }
    let agg = with_lanes(comp, lanes.len() as u32);
    let ty = agg_type_id(ctx.mb, agg)?;
    let mut w = vec![v4_id, v4_id];
    w.extend(lanes);
    let id = ctx.emit_op(OP_VECTOR_SHUFFLE, ty, &w);
    Ok(Val::new(id, agg))
}

fn read_offset(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    o: &OpData,
    i: &mut usize,
    dims: usize,
) -> R<(u32, bool)> {
    let mut vals = Vec::with_capacity(dims);
    let mut all_const = true;
    let mut const_vals = Vec::with_capacity(dims);
    for _ in 0..dims {
        let node = ctx.src(o, *i)?;
        *i += 1;
        if let Some(c) = ctx.const_of(node) {
            const_vals.push(c);
        } else {
            all_const = false;
        }
        vals.push(ev.get(ctx, AggType::S32, node)?.id);
    }
    if all_const {
        if dims == 1 {
            return Ok((ctx.mb.const_s32(const_vals[0]), true));
        }
        let vty = agg_type_id(ctx.mb, with_lanes(AggType::S32, dims as u32))?;
        let c_ids: Vec<u32> = const_vals.iter().map(|&c| ctx.mb.const_s32(c)).collect();
        return Ok((ctx.mb.const_composite(vty, &c_ids), true));
    }
    let (id, _) = build_vec(ctx, AggType::S32, &vals)?;
    Ok((id, false))
}

fn get_tex_and_sampled(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    o: &OpData,
    i: &mut usize,
    t: &AstTex,
    need_sampler: bool,
) -> R<(u32, u32, TexVar)> {
    let tv = ctx
        .res
        .texs
        .get(&(t.set, t.binding))
        .ok_or("texture not declared")?
        .clone();
    let tex_val = load_tex_var(ctx, ev, o, i, &tv)?;
    if !t.is_separate() {
        if !need_sampler {
            let img_val = if tv.is_combined {
                ctx.emit_op(OP_IMAGE, tv.image_ty, &[tex_val])
            } else {
                tex_val
            };
            return Ok((img_val, 0, tv));
        }
        return Ok((0, tex_val, tv));
    }
    let smp_tv = ctx
        .res
        .texs
        .get(&(t.sampler_set, t.sampler_binding))
        .cloned();
    let smp_val = if let Some(s) = smp_tv {
        Some(load_tex_var(ctx, ev, o, i, &s)?)
    } else {
        None
    };
    if !need_sampler {
        return Ok((tex_val, 0, tv));
    }
    let smp = smp_val.ok_or("separate sampler missing")?;
    let si_ty = ctx.mb.ty_sampled_image(tv.image_ty);
    let si_val = ctx.emit_op(OP_SAMPLED_IMAGE, si_ty, &[tex_val, smp]);
    Ok((tex_val, si_val, tv))
}

fn emit_sample(ctx: &mut EmitCtx<'_>, ev: &mut dyn Eval, o: &OpData, t: &AstTex) -> R<Val> {
    let f = t.flags;
    let gather = (f & GATHER) != 0;
    let grad = (f & DERIVATIVES) != 0;
    let int_coords = (f & INT_COORDS) != 0;
    let is_array = (t.ty.0 & SamplerType::ARRAY) != 0 && (t.ty.0 & SamplerType::MASK) != 4;
    let ms = (t.ty.0 & SamplerType::MULTISAMPLE) != 0;
    let shadow = (t.ty.0 & SamplerType::SHADOW) != 0;
    let dims = dims_of(t.ty)?;

    let mut i = 0;
    let need_sampler = !int_coords;
    let (img_val, si_val, _tv) = get_tex_and_sampled(ctx, ev, o, &mut i, t, need_sampler)?;

    let coord_scalar = if int_coords {
        AggType::S32
    } else {
        AggType::FP32
    };
    let mut coords = Vec::with_capacity(dims + 1);
    for _ in 0..dims {
        coords.push(ev.get(ctx, coord_scalar, ctx.src(o, i)?)?.id);
        i += 1;
    }
    if is_array {
        let layer = ev.get(ctx, coord_scalar, ctx.src(o, i)?)?;
        i += 1;
        coords.push(layer.id);
    }
    let (coord_id, _) = build_vec(ctx, coord_scalar, &coords)?;

    let dref = if shadow {
        let d = ev.get(ctx, AggType::FP32, ctx.src(o, i)?)?.id;
        i += 1;
        Some(d)
    } else {
        None
    };

    let mut dxy = None;
    if grad {
        let mut dx = Vec::with_capacity(dims);
        let mut dy = Vec::with_capacity(dims);
        for _ in 0..dims {
            dx.push(ev.get(ctx, AggType::FP32, ctx.src(o, i)?)?.id);
            i += 1;
        }
        for _ in 0..dims {
            dy.push(ev.get(ctx, AggType::FP32, ctx.src(o, i)?)?.id);
            i += 1;
        }
        let (dx_id, _) = build_vec(ctx, AggType::FP32, &dx)?;
        let (dy_id, _) = build_vec(ctx, AggType::FP32, &dy)?;
        dxy = Some((dx_id, dy_id));
    }

    let mut sample_idx = None;
    let mut lod = None;
    if ms {
        sample_idx = Some(ev.get(ctx, AggType::S32, ctx.src(o, i)?)?.id);
        i += 1;
    } else if (f & LOD_LEVEL) != 0 {
        lod = Some(ev.get(ctx, coord_scalar, ctx.src(o, i)?)?.id);
        i += 1;
    }

    let mut offset = None;
    // Four offsets (TLD4.PTP): an OpConstantComposite array when all are constant. SPIR-V takes ConstOffsets
    // only as a constant, so offsets read from registers are kept apart and the gather is split below.
    let mut offsets_arr = None;
    let mut offsets_runtime = None;
    if (f & OFFSET) != 0 {
        offset = Some(read_offset(ctx, ev, o, &mut i, dims)?);
    } else if (f & OFFSETS) != 0 {
        let mut off_ids = Vec::with_capacity(4);
        let mut all_const = true;
        for _ in 0..4 {
            let (id, is_c) = read_offset(ctx, ev, o, &mut i, dims)?;
            all_const &= is_c;
            off_ids.push(id);
        }
        if all_const {
            let elem_ty = agg_type_id(ctx.mb, with_lanes(AggType::S32, dims as u32))?;
            let arr_ty = ctx.mb.ty_array(elem_ty, 4);
            offsets_arr = Some(ctx.mb.const_composite(arr_ty, &off_ids));
        } else {
            offsets_runtime = Some(off_ids);
        }
    }

    let mut bias = None;
    if (f & LOD_BIAS) != 0 {
        bias = Some(ev.get(ctx, AggType::FP32, ctx.src(o, i)?)?.id);
        i += 1;
    }

    let comp = if gather && !shadow {
        let c = ctx
            .const_of(ctx.src(o, i)?)
            .ok_or("gather component must be constant")?;
        ctx.mb.const_u32(c as u32)
    } else {
        ctx.mb.const_u32(0)
    };

    // Vertex and Compute stages cannot use implicit LOD in Vulkan SPIR-V.
    if !gather
        && !int_coords
        && !ms
        && lod.is_none()
        && dxy.is_none()
        && ctx.stage != Stage::Fragment
    {
        lod = Some(bias.take().unwrap_or_else(|| ctx.mb.const_f32(0.0)));
    }

    let f4_ty = agg_type_id(ctx.mb, AggType::FP32 | AggType::VECTOR4)?;
    let f1_ty = agg_type_id(ctx.mb, AggType::FP32)?;

    if int_coords {
        let mut mask = 0u32;
        let mut ops = Vec::new();
        if let Some(l) = lod {
            mask |= IMG_OP_LOD;
            ops.push(l);
        }
        if let Some(s) = sample_idx {
            mask |= IMG_OP_SAMPLE;
            ops.push(s);
        }
        if let Some((off, is_c)) = offset {
            mask |= if is_c {
                IMG_OP_CONST_OFFSET
            } else {
                IMG_OP_OFFSET
            };
            ops.push(off);
        }
        let mut w = vec![img_val, coord_id];
        if mask != 0 {
            w.push(mask);
            w.extend(ops);
        }
        let raw = ctx.emit_op(OP_IMAGE_FETCH, f4_ty, &w);
        return swizzle_result(ctx, raw, AggType::FP32, o.index);
    }

    if gather {
        if offsets_arr.is_some()
            || offset.is_some_and(|(_, is_c)| !is_c)
            || offsets_runtime.is_some()
        {
            ctx.mb.cap(CAP_IMAGE_GATHER_EXTENDED);
        }
        if let Some(offs) = offsets_runtime {
            // Each texel of a gather with four offsets is texel i0j0 (component w) of a gather at that
            // offset, so four gathers with one Offset each give the same result.
            let mut texels = Vec::with_capacity(4);
            for off in offs {
                let g = if let Some(d) = dref {
                    ctx.emit_op(
                        OP_IMAGE_DREF_GATHER,
                        f4_ty,
                        &[si_val, coord_id, d, IMG_OP_OFFSET, off],
                    )
                } else {
                    ctx.emit_op(
                        OP_IMAGE_GATHER,
                        f4_ty,
                        &[si_val, coord_id, comp, IMG_OP_OFFSET, off],
                    )
                };
                texels.push(ctx.emit_op(OP_COMPOSITE_EXTRACT, f1_ty, &[g, 3]));
            }
            let raw = ctx.emit_op(OP_COMPOSITE_CONSTRUCT, f4_ty, &texels);
            return swizzle_result(ctx, raw, AggType::FP32, o.index);
        }
        let mut mask = 0u32;
        let mut ops = Vec::new();
        if let Some(arr) = offsets_arr {
            mask |= IMG_OP_CONST_OFFSETS;
            ops.push(arr);
        } else if let Some((off, is_c)) = offset {
            mask |= if is_c {
                IMG_OP_CONST_OFFSET
            } else {
                IMG_OP_OFFSET
            };
            ops.push(off);
        }
        let raw = if let Some(d) = dref {
            let mut w = vec![si_val, coord_id, d];
            if mask != 0 {
                w.push(mask);
                w.extend(ops);
            }
            ctx.emit_op(OP_IMAGE_DREF_GATHER, f4_ty, &w)
        } else {
            let mut w = vec![si_val, coord_id, comp];
            if mask != 0 {
                w.push(mask);
                w.extend(ops);
            }
            ctx.emit_op(OP_IMAGE_GATHER, f4_ty, &w)
        };
        return swizzle_result(ctx, raw, AggType::FP32, o.index);
    }

    let mut mask = 0u32;
    let mut ops = Vec::new();
    let explicit = lod.is_some() || dxy.is_some();
    if let Some(b) = bias {
        mask |= IMG_OP_BIAS;
        ops.push(b);
    }
    if let Some(l) = lod {
        mask |= IMG_OP_LOD;
        ops.push(l);
    }
    if let Some((dx, dy)) = dxy {
        mask |= IMG_OP_GRAD;
        ops.push(dx);
        ops.push(dy);
    }
    if let Some((off, is_c)) = offset {
        mask |= if is_c {
            IMG_OP_CONST_OFFSET
        } else {
            IMG_OP_OFFSET
        };
        ops.push(off);
    }

    if let Some(d) = dref {
        let mut w = vec![si_val, coord_id, d];
        if mask != 0 {
            w.push(mask);
            w.extend(ops);
        }
        let op = if explicit {
            OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        } else {
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        };
        let scalar = ctx.emit_op(op, f1_ty, &w);
        return Ok(Val::new(scalar, AggType::FP32));
    }

    let mut w = vec![si_val, coord_id];
    if mask != 0 {
        w.push(mask);
        w.extend(ops);
    }
    let op = if explicit {
        OP_IMAGE_SAMPLE_EXPLICIT_LOD
    } else {
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
    };
    let raw = ctx.emit_op(op, f4_ty, &w);
    swizzle_result(ctx, raw, AggType::FP32, o.index)
}

fn emit_query_size(ctx: &mut EmitCtx<'_>, ev: &mut dyn Eval, o: &OpData, t: &AstTex) -> R<Val> {
    ctx.mb.cap(CAP_IMAGE_QUERY);
    let mut i = 0;
    let (img_val, _, _) = get_tex_and_sampled(ctx, ev, o, &mut i, t, false)?;
    let sty = agg_type_id(ctx.mb, AggType::S32)?;
    if o.index == 3 {
        let id = ctx.emit_op(OP_IMAGE_QUERY_LEVELS, sty, &[img_val]);
        return Ok(Val::new(id, AggType::S32));
    }
    let dims = dims_of(t.ty)?;
    let is_array = (t.ty.0 & SamplerType::ARRAY) != 0 && (t.ty.0 & SamplerType::MASK) != 4;
    let total = if (t.ty.0 & SamplerType::MASK) == 5 {
        2 + usize::from(is_array)
    } else {
        dims + usize::from(is_array)
    };
    let is_buf = (t.ty.0 & SamplerType::MASK) == 2;
    let has_lod = (t.ty.0 & SamplerType::MULTISAMPLE) == 0 && !is_buf;
    let ret_agg = with_lanes(AggType::S32, total as u32);
    let ret_ty = agg_type_id(ctx.mb, ret_agg)?;
    let size_val = if has_lod {
        let lod = ev.get(ctx, AggType::S32, ctx.src(o, i)?)?;
        ctx.emit_op(OP_IMAGE_QUERY_SIZE_LOD, ret_ty, &[img_val, lod.id])
    } else {
        ctx.emit_op(OP_IMAGE_QUERY_SIZE, ret_ty, &[img_val])
    };
    let comp = (o.index as usize).min(total.saturating_sub(1));
    if total == 1 {
        Ok(Val::new(size_val, AggType::S32))
    } else {
        Ok(Val::new(
            ctx.emit_op(OP_COMPOSITE_EXTRACT, sty, &[size_val, comp as u32]),
            AggType::S32,
        ))
    }
}

pub(super) fn emit_texture(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
) -> R<Option<Val>> {
    let t = o.tex.clone().ok_or("texture op missing AstTex")?;
    match inst {
        Inst::TextureSample => emit_sample(ctx, ev, o, &t).map(Some),
        Inst::TextureQuerySamples => {
            ctx.mb.cap(CAP_IMAGE_QUERY);
            let mut i = 0;
            let (img_val, _, _) = get_tex_and_sampled(ctx, ev, o, &mut i, &t, false)?;
            let sty = agg_type_id(ctx.mb, AggType::S32)?;
            Ok(Some(Val::new(
                ctx.emit_op(OP_IMAGE_QUERY_SAMPLES, sty, &[img_val]),
                AggType::S32,
            )))
        }
        Inst::TextureQuerySize => emit_query_size(ctx, ev, o, &t).map(Some),
        Inst::Lod => {
            ctx.mb.cap(CAP_IMAGE_QUERY);
            let mut i = 0;
            let (_, si_val, _) = get_tex_and_sampled(ctx, ev, o, &mut i, &t, true)?;
            let dims = dims_of(t.ty)?;
            let mut c = Vec::with_capacity(dims);
            for _ in 0..dims {
                c.push(ev.get(ctx, AggType::FP32, ctx.src(o, i)?)?.id);
                i += 1;
            }
            let (coord_id, _) = build_vec(ctx, AggType::FP32, &c)?;
            let f2 = agg_type_id(ctx.mb, AggType::FP32 | AggType::VECTOR2)?;
            let f1 = agg_type_id(ctx.mb, AggType::FP32)?;
            let res = ctx.emit_op(OP_IMAGE_QUERY_LOD, f2, &[si_val, coord_id]);
            let comp = u32::from(o.index != 0);
            Ok(Some(Val::new(
                ctx.emit_op(OP_COMPOSITE_EXTRACT, f1, &[res, comp]),
                AggType::FP32,
            )))
        }
        _ => Err(format!("unported: texture instruction {:x}", o.inst.0)),
    }
}

pub(super) fn emit_image(
    ctx: &mut EmitCtx<'_>,
    ev: &mut dyn Eval,
    inst: Inst,
    o: &OpData,
) -> R<Option<Val>> {
    let t = o.tex.clone().ok_or("image op missing AstTex")?;
    let iv = ctx
        .res
        .imgs
        .get(&(t.set, t.binding))
        .ok_or("storage image not declared")?
        .clone();
    let comp = format_component_type(t.format);
    let mut i = 0;
    let ptr_var = if iv.def.array_length != 1 {
        let idx = ev.get(ctx, AggType::S32, ctx.src(o, i)?)?;
        i += 1;
        ctx.emit_op(OP_ACCESS_CHAIN, iv.ptr_elem_ty, &[iv.var_id, idx.id])
    } else {
        iv.var_id
    };

    let dims = dims_of(t.ty)?;
    let is_array = (t.ty.0 & SamplerType::ARRAY) != 0 && (t.ty.0 & SamplerType::MASK) != 4;
    let mut coords = Vec::with_capacity(dims + 1);
    for _ in 0..dims {
        coords.push(ev.get(ctx, AggType::S32, ctx.src(o, i)?)?.id);
        i += 1;
    }
    if is_array {
        coords.push(ev.get(ctx, AggType::S32, ctx.src(o, i)?)?.id);
        i += 1;
    }
    let (coord_id, _) = build_vec(ctx, AggType::S32, &coords)?;

    match inst {
        Inst::ImageLoad => {
            let img_val = ctx.emit_op(OP_LOAD, iv.elem_ty, &[ptr_var]);
            let v4_ty = agg_type_id(ctx.mb, with_lanes(comp, 4))?;
            let raw = ctx.emit_op(OP_IMAGE_READ, v4_ty, &[img_val, coord_id]);
            swizzle_result(ctx, raw, comp, o.index).map(Some)
        }
        Inst::ImageStore => {
            let img_val = ctx.emit_op(OP_LOAD, iv.elem_ty, &[ptr_var]);
            let zero = super::types::const_of_agg(ctx.mb, comp, 0)?;
            let mut texel = Vec::with_capacity(4);
            for _ in 0..4 {
                if i < o.sources.len() {
                    texel.push(ev.get(ctx, comp, ctx.src(o, i)?)?.id);
                    i += 1;
                } else {
                    texel.push(zero);
                }
            }
            let (texel_id, _) = build_vec(ctx, comp, &texel)?;
            ctx.emit_void(OP_IMAGE_WRITE, &[img_val, coord_id, texel_id]);
            Ok(None)
        }
        Inst::ImageAtomic => {
            let sample = ctx.mb.const_u32(0);
            let comp_ty = agg_type_id(ctx.mb, comp)?;
            let ptr_ty = ctx.mb.ty_ptr(SC_IMAGE, comp_ty);
            let texel_ptr =
                ctx.emit_op(OP_IMAGE_TEXEL_POINTER, ptr_ty, &[ptr_var, coord_id, sample]);
            let val = ev.get(ctx, comp, ctx.src(o, i)?)?;
            i += 1;
            let scope = ctx.mb.const_u32(SCOPE_DEVICE);
            let sem = ctx.mb.const_u32(SEM_RELAXED);
            let op_bits = t.flags & ATOMIC_MASK;
            let res = if op_bits == 9 << 16 {
                let cmp = ev.get(ctx, comp, ctx.src(o, i)?)?;
                ctx.emit_op(
                    OP_ATOMIC_COMPARE_EXCHANGE,
                    comp_ty,
                    &[texel_ptr, scope, sem, sem, val.id, cmp.id],
                )
            } else {
                let is_u = comp == AggType::U32;
                let spv_op = match op_bits {
                    x if x == 1 << 16 => {
                        if is_u {
                            OP_ATOMIC_U_MIN
                        } else {
                            OP_ATOMIC_S_MIN
                        }
                    }
                    x if x == 2 << 16 => {
                        if is_u {
                            OP_ATOMIC_U_MAX
                        } else {
                            OP_ATOMIC_S_MAX
                        }
                    }
                    x if x == 5 << 16 => OP_ATOMIC_AND,
                    x if x == 6 << 16 => OP_ATOMIC_OR,
                    x if x == 7 << 16 => OP_ATOMIC_XOR,
                    x if x == 8 << 16 => OP_ATOMIC_EXCHANGE,
                    _ => OP_ATOMIC_I_ADD,
                };
                ctx.emit_op(spv_op, comp_ty, &[texel_ptr, scope, sem, val.id])
            };
            Ok(Some(Val::new(res, comp)))
        }
        _ => Err(format!("unported: image instruction {:x}", o.inst.0)),
    }
}
