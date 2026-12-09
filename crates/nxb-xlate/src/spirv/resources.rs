//! SPIR-V descriptor resource declarations (UBOs, SSBOs, textures, samplers, storage images, local/shared memory).

use super::consts::*;
use super::refl::{DescriptorBinding, DescriptorKind};
use super::types::{
    agg_scalar_type_id, agg_type_id, buffer_struct_type, image_type_id, null_of_agg,
};
use super::writer::ModuleBuilder;
use crate::driver::{Program, TexInfo};
use crate::ir::agg::AggType;
use crate::ir::{Inst, StorageKind};
use crate::props::{BufferDef, MemoryDef, Props, TextureDef};
use crate::structured::StructInfo;
use crate::structured::ast::Kind;
use crate::structured::walk::for_each_node;
use crate::types::SamplerType;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub(super) struct BufferVar {
    pub(super) var_id: u32,
    pub(super) def: BufferDef,
}

#[derive(Clone, Debug)]
pub(super) struct TexVar {
    pub(super) var_id: u32,
    pub(super) elem_ty: u32,
    pub(super) ptr_elem_ty: u32,
    pub(super) image_ty: u32,
    pub(super) def: TextureDef,
    pub(super) is_combined: bool,
}

#[derive(Clone, Debug)]
pub(super) struct MemVar {
    pub(super) var_id: u32,
    pub(super) elem_ty: u32,
    pub(super) scalar_agg: AggType,
    pub(super) is_array: bool,
    pub(super) storage_class: u32,
}

#[derive(Default)]
pub(super) struct Resources {
    pub(super) cbs: BTreeMap<i32, BufferVar>,
    pub(super) sbs: BTreeMap<i32, BufferVar>,
    pub(super) texs: BTreeMap<(i32, i32), TexVar>,
    pub(super) imgs: BTreeMap<(i32, i32), TexVar>,
    pub(super) local_mems: BTreeMap<i32, MemVar>,
    pub(super) shared_mems: BTreeMap<i32, MemVar>,
    pub(super) globals: Vec<u32>,
    pub(super) bindings: Vec<DescriptorBinding>,
}

#[derive(Default)]
struct ResourceUsage {
    cb: BTreeSet<i32>,
    sb_write: BTreeMap<i32, bool>,
    tex: BTreeSet<(i32, i32)>,
    smp: BTreeSet<(i32, i32)>,
    img_write: BTreeMap<(i32, i32), bool>,
}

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

fn scan_usage(info: &StructInfo) -> ResourceUsage {
    let mut u = ResourceUsage::default();
    for_each_node(info, &mut |_, k| {
        let Kind::Operation(o) = k else { return };
        let inst = Inst(o.inst.0 & Inst::MASK);
        let const_at = |idx: usize| -> Option<i32> {
            let a = *o.sources.get(idx)?;
            match info.ast.kind(a) {
                Kind::Operand {
                    ty: crate::ir::OperandType::Constant,
                    value,
                    ..
                } => Some(*value),
                _ => None,
            }
        };
        let write_like = inst == Inst::Store || is_atomic(inst);
        match o.storage_kind {
            StorageKind::ConstantBuffer => {
                if let Some(b) = const_at(0) {
                    u.cb.insert(b);
                }
            }
            StorageKind::StorageBuffer => {
                if let Some(b) = const_at(0) {
                    let w = u.sb_write.entry(b).or_insert(false);
                    *w |= write_like;
                }
            }
            _ => {}
        }
        if let Some(t) = &o.tex {
            match inst {
                Inst::ImageLoad | Inst::ImageStore | Inst::ImageAtomic => {
                    let w = u.img_write.entry((t.set, t.binding)).or_insert(false);
                    *w |= matches!(inst, Inst::ImageStore | Inst::ImageAtomic);
                }
                _ => {
                    u.tex.insert((t.set, t.binding));
                    let fetch = inst == Inst::TextureSample && (t.flags & (1 << 3)) != 0;
                    if matches!(inst, Inst::TextureSample | Inst::Lod) && !fetch && t.is_separate()
                    {
                        u.smp.insert((t.sampler_set, t.sampler_binding));
                    }
                }
            }
        }
    });
    u
}

fn cbuf_slot_from_name(name: &str) -> Option<i32> {
    let (_, tail) = name.split_once("_c")?;
    tail.parse::<i32>().ok()
}

/// The NVN slot of a storage buffer (`nvnCommandBufferBindStorageBuffer`): the row of the stage's storage buffer
/// table in the driver bank c0 that holds the buffer's address, as the Metal backend finds it. The slot the front end
/// gives a buffer only counts the buffers in the order the shader first uses them.
fn sbuf_slot_from_info(program: &Program, def: &BufferDef, stage: &str) -> Option<i32> {
    if let Some(b) = program
        .sbufs
        .iter()
        .find(|b| b.binding == i64::from(def.binding))
    {
        return c0_ssbo_slot(stage, b.cb_slot, b.cb_offset).or_else(|| i32::try_from(b.slot).ok());
    }
    let (_, tail) = def.name.split_once("_s")?;
    tail.parse::<i32>().ok()
}

/// The row of the stage's storage buffer table in c0 at word `cb_offset` of bank `cb_slot`, when the word is there.
pub(super) fn c0_ssbo_slot(stage: &str, cb_slot: i64, cb_offset: i64) -> Option<i32> {
    use crate::msl::abi::{C0_ROW, C0_SSBO_SLOTS, c0_ssbo};
    if cb_slot != 0 {
        return None;
    }
    let d = cb_offset * 4 - i64::from(c0_ssbo(stage)?);
    let row = i64::from(C0_ROW);
    ((0..row * i64::from(C0_SSBO_SLOTS)).contains(&d) && d % row == 0)
        .then(|| i32::try_from(d / row).ok())
        .flatten()
}

fn tex_slot_from_info(list: &[TexInfo], def: &TextureDef, is_image: bool) -> Option<i32> {
    let info = list.iter().find(|t| {
        t.binding == i64::from(def.binding) && t.array_length == i64::from(def.array_length)
    })?;
    let s = crate::accessor::slot(info.handle as i32, info.cbuf_slot as i32, is_image);
    (s >= 0).then_some(s)
}

fn sampler_slot_from_info(list: &[TexInfo], def: &TextureDef) -> Option<i32> {
    let info = list.iter().find(|t| {
        t.binding == i64::from(def.binding) && t.array_length == i64::from(def.array_length)
    })?;
    let s = crate::accessor::sampler_slot(info.handle as i32, info.cbuf_slot as i32);
    (s >= 0).then_some(s)
}

fn declare_buffer(
    mb: &mut ModuleBuilder,
    res: &mut Resources,
    def: &BufferDef,
    is_ssbo: bool,
    writable: bool,
    nvn_slot: Option<i32>,
) -> Result<(), String> {
    let (struct_ty, size_bytes) = buffer_struct_type(mb, def)?;
    let sc = if is_ssbo {
        SC_STORAGE_BUFFER
    } else {
        SC_UNIFORM
    };
    let ptr_ty = mb.ty_ptr(sc, struct_ty);
    let var_id = mb.global_var(ptr_ty, sc, None);
    mb.name(var_id, &def.name);
    mb.decorate(var_id, DEC_DESCRIPTOR_SET, &[def.set as u32]);
    mb.decorate(var_id, DEC_BINDING, &[def.binding as u32]);
    if is_ssbo && !writable {
        mb.decorate(var_id, DEC_NON_WRITABLE, &[]);
    }
    res.globals.push(var_id);
    res.bindings.push(DescriptorBinding {
        set: def.set as u32,
        binding: def.binding as u32,
        kind: if is_ssbo {
            DescriptorKind::StorageBuffer
        } else {
            DescriptorKind::UniformBuffer
        },
        count: 1,
        nvn_slot,
        sampler_slot: None,
        writable: is_ssbo && writable,
        size_bytes,
        name: def.name.clone(),
    });
    let bv = BufferVar {
        var_id,
        def: def.clone(),
    };
    if is_ssbo {
        res.sbs.insert(def.binding, bv);
    } else {
        res.cbs.insert(def.binding, bv);
    }
    Ok(())
}

fn declare_texture(
    mb: &mut ModuleBuilder,
    res: &mut Resources,
    def: &TextureDef,
    program: &Program,
) -> Result<(), String> {
    let (elem_ty, image_ty, kind, is_combined) = if def.ty == SamplerType::NONE {
        let s = mb.ty_sampler();
        (s, 0, DescriptorKind::Sampler, false)
    } else {
        let img = image_type_id(mb, def.ty, def.format, false)?;
        if def.separate {
            (img, img, DescriptorKind::SampledImage, false)
        } else {
            let si = mb.ty_sampled_image(img);
            (si, img, DescriptorKind::CombinedImageSampler, true)
        }
    };

    let count = def.array_length.max(1) as u32;
    let var_pointee = if def.array_length != 1 {
        mb.ty_array(elem_ty, count)
    } else {
        elem_ty
    };
    let ptr_var_ty = mb.ty_ptr(SC_UNIFORM_CONSTANT, var_pointee);
    let ptr_elem_ty = mb.ty_ptr(SC_UNIFORM_CONSTANT, elem_ty);
    let var_id = mb.global_var(ptr_var_ty, SC_UNIFORM_CONSTANT, None);
    mb.name(var_id, &def.name);
    mb.decorate(var_id, DEC_DESCRIPTOR_SET, &[def.set as u32]);
    mb.decorate(var_id, DEC_BINDING, &[def.binding as u32]);
    res.globals.push(var_id);

    let nvn_slot = tex_slot_from_info(&program.textures, def, false);
    let sampler_slot = sampler_slot_from_info(&program.textures, def);
    res.bindings.push(DescriptorBinding {
        set: def.set as u32,
        binding: def.binding as u32,
        kind,
        count,
        nvn_slot,
        sampler_slot,
        writable: false,
        size_bytes: 0,
        name: def.name.clone(),
    });
    res.texs.insert(
        (def.set, def.binding),
        TexVar {
            var_id,
            elem_ty,
            ptr_elem_ty,
            image_ty,
            def: def.clone(),
            is_combined,
        },
    );
    Ok(())
}

fn declare_image(
    mb: &mut ModuleBuilder,
    res: &mut Resources,
    def: &TextureDef,
    writable: bool,
    program: &Program,
) -> Result<(), String> {
    let elem_ty = image_type_id(mb, def.ty, def.format, true)?;
    let count = def.array_length.max(1) as u32;
    let var_pointee = if def.array_length != 1 {
        mb.ty_array(elem_ty, count)
    } else {
        elem_ty
    };
    let ptr_var_ty = mb.ty_ptr(SC_UNIFORM_CONSTANT, var_pointee);
    let ptr_elem_ty = mb.ty_ptr(SC_UNIFORM_CONSTANT, elem_ty);
    let var_id = mb.global_var(ptr_var_ty, SC_UNIFORM_CONSTANT, None);
    mb.name(var_id, &def.name);
    mb.decorate(var_id, DEC_DESCRIPTOR_SET, &[def.set as u32]);
    mb.decorate(var_id, DEC_BINDING, &[def.binding as u32]);
    if !writable {
        mb.decorate(var_id, DEC_NON_WRITABLE, &[]);
    }
    res.globals.push(var_id);

    let nvn_slot = tex_slot_from_info(&program.images, def, true);
    res.bindings.push(DescriptorBinding {
        set: def.set as u32,
        binding: def.binding as u32,
        kind: DescriptorKind::StorageImage,
        count,
        nvn_slot,
        sampler_slot: None,
        writable,
        size_bytes: 0,
        name: def.name.clone(),
    });
    res.imgs.insert(
        (def.set, def.binding),
        TexVar {
            var_id,
            elem_ty,
            ptr_elem_ty,
            image_ty: elem_ty,
            def: def.clone(),
            is_combined: false,
        },
    );
    Ok(())
}

fn declare_memory(
    mb: &mut ModuleBuilder,
    res: &mut Resources,
    m: &MemoryDef,
    local: bool,
) -> Result<(), String> {
    let sc = if local { SC_PRIVATE } else { SC_WORKGROUP };
    let is_array = m.ty.has(AggType::ARRAY) || m.array_length > 1;
    let scalar_agg = AggType(m.ty.0 & AggType::ELEMENT_TYPE_MASK);
    let (var_ty, elem_ty) = if is_array {
        let e = agg_scalar_type_id(mb, m.ty)?;
        let len = m.array_length.max(1) as u32;
        (mb.ty_array(e, len), e)
    } else {
        let t = agg_type_id(mb, m.ty)?;
        (t, t)
    };
    let ptr_ty = mb.ty_ptr(sc, var_ty);
    let init = if local {
        Some(if is_array {
            mb.const_null(var_ty)
        } else {
            null_of_agg(mb, m.ty)?
        })
    } else {
        None
    };
    let var_id = mb.global_var(ptr_ty, sc, init);
    mb.name(var_id, &m.name);
    res.globals.push(var_id);
    let mv = MemVar {
        var_id,
        elem_ty,
        scalar_agg,
        is_array,
        storage_class: sc,
    };
    if local {
        res.local_mems.insert(m.id, mv);
    } else {
        res.shared_mems.insert(m.id, mv);
    }
    Ok(())
}

pub(super) fn build_resources(
    mb: &mut ModuleBuilder,
    info: &StructInfo,
    props: &Props,
    program: &Program,
    stage: &str,
) -> Result<Resources, String> {
    let usage = scan_usage(info);
    let mut res = Resources::default();

    let mut cbs: Vec<&BufferDef> = props
        .properties
        .constant_buffers
        .iter()
        .filter(|d| usage.cb.contains(&d.binding))
        .collect();
    cbs.sort_by_key(|d| (d.set, d.binding));
    for d in cbs {
        declare_buffer(mb, &mut res, d, false, false, cbuf_slot_from_name(&d.name))?;
    }

    let mut sbs: Vec<&BufferDef> = props
        .properties
        .storage_buffers
        .iter()
        .filter(|d| usage.sb_write.contains_key(&d.binding))
        .collect();
    sbs.sort_by_key(|d| (d.set, d.binding));
    for d in sbs {
        let info_write = program
            .sbufs
            .iter()
            .find(|b| b.binding == i64::from(d.binding))
            .is_some_and(|b| b.flags & 1 != 0);
        let writable = usage.sb_write.get(&d.binding).copied().unwrap_or(false) || info_write;
        let slot = sbuf_slot_from_info(program, d, stage);
        declare_buffer(mb, &mut res, d, true, writable, slot)?;
    }

    for d in &props.properties.textures {
        let key = (d.set, d.binding);
        let used = if d.ty == SamplerType::NONE {
            usage.smp.contains(&key)
        } else {
            usage.tex.contains(&key)
        };
        if used {
            declare_texture(mb, &mut res, d, program)?;
        }
    }

    for d in &props.properties.images {
        let key = (d.set, d.binding);
        if let Some(&writable) = usage.img_write.get(&key) {
            declare_image(mb, &mut res, d, writable, program)?;
        }
    }

    for m in &props.properties.local_memories {
        declare_memory(mb, &mut res, m, true)?;
    }
    for m in &props.properties.shared_memories {
        declare_memory(mb, &mut res, m, false)?;
    }

    res.bindings.sort_by_key(|b| (b.set, b.binding));
    Ok(res)
}
