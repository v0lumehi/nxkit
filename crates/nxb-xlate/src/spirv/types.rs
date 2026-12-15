//! Type mapping between `nxb-xlate` IR (`AggType`, `SamplerType`, `BufferDef`) and SPIR-V type IDs.

use super::consts::*;
use super::refl::{IoType, ScalarType};
use super::writer::{ImageKey, ModuleBuilder};
use crate::ir::agg::AggType;
use crate::props::{BufferDef, Field};
use crate::types::{SamplerType, TEXTURE_FORMATS};

pub(super) fn dims_of(t: SamplerType) -> Result<usize, String> {
    match t.0 & SamplerType::MASK {
        1 | 2 => Ok(1),
        3 => Ok(2),
        4 | 5 => Ok(3),
        other => Err(format!("invalid sampler dimension {other:#x}")),
    }
}

pub(super) fn scalar_of(t: AggType) -> AggType {
    AggType(t.0 & AggType::ELEMENT_TYPE_MASK)
}

pub(super) fn lanes_of(t: AggType) -> u32 {
    match t.0 & AggType::ELEMENT_COUNT_MASK {
        x if x == AggType::VECTOR2.0 => 2,
        x if x == AggType::VECTOR3.0 => 3,
        x if x == AggType::VECTOR4.0 => 4,
        _ => 1,
    }
}

pub(super) fn with_lanes(scalar: AggType, lanes: u32) -> AggType {
    let v = match lanes {
        2 => AggType::VECTOR2,
        3 => AggType::VECTOR3,
        4 => AggType::VECTOR4,
        _ => AggType::SCALAR,
    };
    AggType(scalar_of(scalar).0 | v.0)
}

pub(super) fn agg_scalar_type_id(mb: &mut ModuleBuilder, t: AggType) -> Result<u32, String> {
    match scalar_of(t) {
        x if x == AggType::VOID => Ok(mb.ty_void()),
        x if x == AggType::BOOL => Ok(mb.ty_bool()),
        x if x == AggType::FP32 => Ok(mb.ty_f32()),
        x if x == AggType::S32 => Ok(mb.ty_s32()),
        x if x == AggType::U32 => Ok(mb.ty_u32()),
        x if x == AggType::FP64 => Err("unported: 64 bit float in SPIR-V".into()),
        _ => Err(format!("unported: aggregate scalar type {:#x}", t.0)),
    }
}

pub(super) fn agg_type_id(mb: &mut ModuleBuilder, t: AggType) -> Result<u32, String> {
    let s = agg_scalar_type_id(mb, t)?;
    let n = lanes_of(t);
    if n <= 1 || scalar_of(t) == AggType::VOID {
        Ok(s)
    } else {
        Ok(mb.ty_vec(s, n))
    }
}

pub(super) fn io_type_of(t: AggType) -> Result<IoType, String> {
    let scalar = match scalar_of(t) {
        x if x == AggType::FP32 => ScalarType::Float32,
        x if x == AggType::S32 => ScalarType::Int32,
        x if x == AggType::U32 => ScalarType::Uint32,
        x if x == AggType::BOOL => ScalarType::Bool,
        _ => return Err(format!("unported: stage I/O scalar type {:#x}", t.0)),
    };
    Ok(IoType {
        scalar,
        components: lanes_of(t) as u8,
    })
}

pub(super) fn const_of_agg(mb: &mut ModuleBuilder, t: AggType, bits: i32) -> Result<u32, String> {
    let sc = scalar_of(t);
    let val = match sc {
        x if x == AggType::BOOL => mb.const_bool(bits != 0),
        x if x == AggType::FP32 => {
            let fty = mb.ty_f32();
            mb.const_32(fty, bits as u32)
        }
        x if x == AggType::S32 => mb.const_s32(bits),
        x if x == AggType::U32 => mb.const_u32(bits as u32),
        _ => return Err(format!("unported: constant type {:#x}", t.0)),
    };
    let n = lanes_of(t);
    if n <= 1 {
        Ok(val)
    } else {
        let vec_ty = agg_type_id(mb, t)?;
        Ok(mb.const_composite(vec_ty, &vec![val; n as usize]))
    }
}

pub(super) fn null_of_agg(mb: &mut ModuleBuilder, t: AggType) -> Result<u32, String> {
    const_of_agg(mb, t, 0)
}

fn field_elem_type(mb: &mut ModuleBuilder, f: &Field) -> Result<u32, String> {
    let sc = match scalar_of(f.ty) {
        x if x == AggType::FP32 => AggType::FP32,
        x if x == AggType::S32 => AggType::S32,
        x if x == AggType::U32 || x == AggType::BOOL => AggType::U32,
        _ => return Err("unported: 64 bit field of a buffer".into()),
    };
    agg_type_id(mb, with_lanes(sc, lanes_of(f.ty)))
}

fn field_stride(f: &Field, std140: bool) -> u32 {
    let lanes = lanes_of(f.ty);
    if std140 {
        16
    } else {
        match lanes {
            1 => 4,
            2 => 8,
            _ => 16,
        }
    }
}

fn align_up(v: u32, align: u32) -> u32 {
    if align <= 1 {
        v
    } else {
        v.div_ceil(align) * align
    }
}

fn field_align(f: &Field, std140: bool) -> u32 {
    if std140 && (f.ty.0 & AggType::ARRAY.0 != 0) {
        return 16;
    }
    match lanes_of(f.ty) {
        1 => 4,
        2 => 8,
        _ => 16,
    }
}

/// Build a `Block`-decorated struct type for a `BufferDef`, returning `(struct_id, byte_size)`.
/// If the buffer has a runtime-sized trailing array (`array_length == 0`), `byte_size` is `0`.
pub(super) fn buffer_struct_type(
    mb: &mut ModuleBuilder,
    b: &BufferDef,
) -> Result<(u32, u32), String> {
    let std140 = b.layout != 1;
    let mut member_types = Vec::with_capacity(b.fields.len());
    let mut offsets = Vec::with_capacity(b.fields.len());
    let mut cursor = 0u32;
    let mut runtime = false;

    for f in &b.fields {
        let is_arr = f.ty.0 & AggType::ARRAY.0 != 0;
        let elem = if std140 && is_arr && lanes_of(f.ty) == 1 {
            // In std140, scalar array elements have 16-byte stride; keep scalar element type with ArrayStride 16
            // or vec4. Keeping the natural element type + ArrayStride 16 works cleanly with `naga` when `ArrayStride`
            // is 16? Wait: naga requires ArrayStride >= size and multiple of 16 for std140, OR vec4 in std140!
            // Using vec4 for std140 scalar arrays matches `msl/buffers.rs` and naga's std140 expectations!
            let sc = match scalar_of(f.ty) {
                x if x == AggType::FP32 => AggType::FP32,
                x if x == AggType::S32 => AggType::S32,
                _ => AggType::U32,
            };
            agg_type_id(mb, with_lanes(sc, 4))?
        } else {
            field_elem_type(mb, f)?
        };
        let align = field_align(f, std140);
        cursor = align_up(cursor, align);
        offsets.push(cursor);

        if is_arr || f.array_length == 0 {
            let stride = field_stride(f, std140);
            if f.array_length <= 0 {
                let rt = mb.ty_rt_array(elem);
                mb.decorate_array_stride(rt, stride);
                member_types.push(rt);
                runtime = true;
            } else {
                let len = f.array_length as u32;
                let arr = mb.ty_array(elem, len);
                mb.decorate_array_stride(arr, stride);
                member_types.push(arr);
                cursor += stride * len;
            }
        } else {
            member_types.push(elem);
            cursor += lanes_of(f.ty) * 4;
        }
    }

    let st = mb.ty_struct(&member_types);
    mb.name(st, &format!("{}_block", b.name));
    mb.decorate(st, DEC_BLOCK, &[]);
    for (idx, off) in offsets.iter().enumerate() {
        mb.member_decorate(st, idx as u32, DEC_OFFSET, &[*off]);
        if let Some(f) = b.fields.get(idx) {
            mb.member_name(st, idx as u32, &f.name);
        }
    }
    let size = if runtime { 0 } else { align_up(cursor, 16) };
    Ok((st, size))
}

pub(super) fn sampler_dim_of(
    mb: &mut ModuleBuilder,
    ty: SamplerType,
) -> Result<(u32, u32, u32, u32), String> {
    let dim = match ty.0 & SamplerType::MASK {
        1 => {
            mb.cap(CAP_SAMPLED_1D);
            DIM_1D
        }
        2 => {
            mb.cap(CAP_SAMPLED_BUFFER);
            DIM_BUFFER
        }
        3 => DIM_2D,
        4 => DIM_3D,
        5 => DIM_CUBE,
        other => return Err(format!("unported: sampler dimension {other:#x}")),
    };
    let arrayed = u32::from((ty.0 & SamplerType::ARRAY != 0) && dim != DIM_3D);
    if dim == DIM_CUBE && arrayed != 0 {
        mb.cap(CAP_SAMPLED_CUBE_ARRAY);
    }
    let ms = u32::from(ty.0 & SamplerType::MULTISAMPLE != 0);
    // Depth flag in OpTypeImage: 0 = not depth, 1 = depth, 2 = unknown. Using 0 (or 1 for shadow? In Vulkan/naga,
    // depth = 1 is valid for Dref ops; 0 is non-depth).
    let depth = u32::from(ty.0 & SamplerType::SHADOW != 0);
    Ok((dim, depth, arrayed, ms))
}

pub(super) fn image_format_of(format_idx: usize) -> u32 {
    let name = TEXTURE_FORMATS
        .get(format_idx)
        .copied()
        .unwrap_or("Unknown");
    match name {
        "R8Unorm" => 15,
        "R8Snorm" => 20,
        "R8Uint" => 39,
        "R8Sint" => 29,
        "R16Float" => 9,
        "R16Unorm" => 14,
        "R16Snorm" => 19,
        "R16Uint" => 38,
        "R16Sint" => 28,
        "R32Float" => 3,
        "R32Uint" => 33,
        "R32Sint" => 24,
        "R8G8Unorm" => 13,
        "R8G8Snorm" => 18,
        "R8G8Uint" => 37,
        "R8G8Sint" => 27,
        "R16G16Float" => 7,
        "R16G16Unorm" => 12,
        "R16G16Snorm" => 17,
        "R16G16Uint" => 36,
        "R16G16Sint" => 26,
        "R32G32Float" => 6,
        "R32G32Uint" => 35,
        "R32G32Sint" => 25,
        "R8G8B8A8Unorm" => 4,
        "R8G8B8A8Snorm" => 5,
        "R8G8B8A8Uint" => 32,
        "R8G8B8A8Sint" => 23,
        "R16G16B16A16Float" => 2,
        "R16G16B16A16Unorm" => 10,
        "R16G16B16A16Snorm" => 16,
        "R16G16B16A16Uint" => 31,
        "R16G16B16A16Sint" => 22,
        "R32G32B32A32Float" => 1,
        "R32G32B32A32Uint" => 30,
        "R32G32B32A32Sint" => 21,
        "R10G10B10A2Unorm" => 11,
        "R10G10B10A2Uint" => 34,
        "R11G11B10Float" => 8,
        _ => 0,
    }
}

pub(super) fn image_type_id(
    mb: &mut ModuleBuilder,
    ty: SamplerType,
    format_idx: usize,
    storage: bool,
) -> Result<u32, String> {
    let (dim, depth, arrayed, ms) = sampler_dim_of(mb, ty)?;
    if storage && dim == DIM_1D {
        mb.cap(CAP_IMAGE_1D);
    }
    if storage && dim == DIM_BUFFER {
        mb.cap(CAP_IMAGE_BUFFER);
    }
    if storage && dim == DIM_CUBE && arrayed != 0 {
        mb.cap(CAP_IMAGE_CUBE_ARRAY);
    }
    let fmt = if storage {
        image_format_of(format_idx)
    } else {
        0
    };
    if storage && fmt == 0 {
        mb.cap(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        mb.cap(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
    }
    let sampled_agg = if storage {
        crate::ir::agg::format_component_type(format_idx)
    } else {
        AggType::FP32
    };
    let sampled_type = agg_scalar_type_id(mb, sampled_agg)?;
    Ok(mb.ty_image(ImageKey {
        sampled_type,
        dim,
        depth: if storage { 0 } else { depth },
        arrayed,
        ms,
        sampled: if storage { 2 } else { 1 },
        format: fmt,
    }))
}
