#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Unit tests validating emitted Vulkan 1.2 SPIR-V modules with `naga::front::spv` + `naga::valid::Validator`.

use super::*;
use crate::attr::Stage as AttrStage;
use crate::driver::Program;
use crate::front::msl_entry::Structured;
use crate::ir::agg::AggType;
use crate::ir::{Inst, IoVariable, OperandType, StorageKind};
use crate::job::parse_jobs;
use crate::props::{BufferDef, Field, MemoryDef, Props, TextureDef};
use crate::structured::ast::{A, AstTex, BlockType};
use crate::structured::{StructFunction, StructInfo};
use crate::types::SamplerType;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

pub(super) const F4: AggType = AggType(AggType::VECTOR4.0 | AggType::FP32.0);
pub(super) const ONE_F32: i32 = 0x3f80_0000;

pub(super) fn validate_spv(words: &[u32]) -> (naga::Module, ModuleInfo) {
    assert_eq!(words.first().copied(), Some(0x0723_0203), "bad SPIR-V magic");
    assert_eq!(words.get(1).copied(), Some(0x0001_0500), "expected SPIR-V 1.5 (Vulkan 1.2)");
    let opts = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };
    let module = naga::front::spv::Frontend::new(words.iter().copied(), &opts)
        .parse()
        .unwrap_or_else(|e| panic!("naga spv-in failed: {e:?}"));
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("naga validator failed: {e:?}"));
    (module, info)
}

/// Test-only helper to split `OpTypeSampledImage` global variables into `OpTypeImage` + `OpTypeSampler` so `naga`'s
/// `spv-in` frontend (which does not accept `OpTypeSampledImage` globals directly) can validate the module.
fn split_combined_for_naga(words: &[u32]) -> Vec<u32> {
    let mut insts: Vec<(u16, Vec<u32>)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let op = (words[i] & 0xffff) as u16;
        insts.push((op, words[i + 1..i + len].to_vec()));
        i += len;
    }
    let mut bound = words[3];
    let mut fresh = || {
        let id = bound;
        bound += 1;
        id
    };

    let sampled_imgs: std::collections::BTreeMap<u32, u32> = insts
        .iter()
        .filter(|(op, w)| *op == 27 && w.len() >= 2)
        .map(|(_, w)| (w[0], w[1]))
        .collect();
    if sampled_imgs.is_empty() {
        return words.to_vec();
    }
    let ptrs: std::collections::BTreeMap<u32, u32> = insts
        .iter()
        .filter(|(op, w)| *op == 32 && w.len() >= 3 && sampled_imgs.contains_key(&w[2]))
        .map(|(_, w)| (w[0], w[2]))
        .collect();
    let sampler_ty = insts
        .iter()
        .find(|(op, _)| *op == 26)
        .map(|(_, w)| w[0])
        .unwrap_or_else(|| {
            let id = fresh();
            let pos = insts.iter().position(|(op, _)| *op == 27).unwrap_or(0);
            insts.insert(pos, (26, vec![id]));
            id
        });

    let mut ptr_map: std::collections::BTreeMap<u32, (u32, u32)> = Default::default();
    for (&ptr_ty, &si_ty) in &ptrs {
        let img_ty = sampled_imgs[&si_ty];
        let p_img = fresh();
        let p_smp = fresh();
        let pos = insts
            .iter()
            .position(|(op, w)| *op == 32 && w[0] == ptr_ty)
            .unwrap()
            + 1;
        insts.insert(pos, (32, vec![p_img, 0, img_ty]));
        insts.insert(pos + 1, (32, vec![p_smp, 0, sampler_ty]));
        ptr_map.insert(ptr_ty, (p_img, p_smp));
    }

    let mut var_twins: std::collections::BTreeMap<u32, (u32, u32, u32, u32)> = Default::default();
    let mut extra_decs = Vec::new();
    let mut out_insts = Vec::new();
    for (op, mut w) in insts {
        if op == 59 && w.len() >= 3 && ptr_map.contains_key(&w[0]) {
            let (p_img, p_smp) = ptr_map[&w[0]];
            let si_ty = ptrs[&w[0]];
            let img_ty = sampled_imgs[&si_ty];
            let v_img = w[1];
            let v_smp = fresh();
            w[0] = p_img;
            out_insts.push((59, w));
            out_insts.push((59, vec![p_smp, v_smp, 0]));
            var_twins.insert(v_img, (v_smp, img_ty, sampler_ty, si_ty));
        } else {
            out_insts.push((op, w));
        }
    }

    for (op, w) in &out_insts {
        if *op == 71 && w.len() >= 3 && (w[1] == 33 || w[1] == 34)
            && let Some(&(v_smp, _, _, _)) = var_twins.get(&w[0])
        {
            let val = if w[1] == 33 { w[2] | (1 << 16) } else { w[2] };
            extra_decs.push((71, vec![v_smp, w[1], val]));
        }
    }
    if let Some(pos) = out_insts.iter().rposition(|(op, _)| *op == 71 || *op == 72) {
        out_insts.splice(pos + 1..pos + 1, extra_decs);
    }

    let mut final_insts = Vec::new();
    for (op, mut w) in out_insts {
        if op == 15 {
            let mut extra = Vec::new();
            for &id in &w[2..] {
                if let Some(&(v_smp, _, _, _)) = var_twins.get(&id) {
                    extra.push(v_smp);
                }
            }
            w.extend(extra);
            final_insts.push((op, w));
        } else if op == 61 && w.len() >= 3 && var_twins.contains_key(&w[2]) {
            let (v_smp, img_ty, smp_ty, si_ty) = var_twins[&w[2]];
            let l_img = fresh();
            let l_smp = fresh();
            final_insts.push((61, vec![img_ty, l_img, w[2]]));
            final_insts.push((61, vec![smp_ty, l_smp, v_smp]));
            final_insts.push((86, vec![si_ty, w[1], l_img, l_smp]));
        } else {
            final_insts.push((op, w));
        }
    }

    let mut out = words[..5].to_vec();
    out[3] = bound;
    for (op, w) in final_insts {
        out.push((((w.len() + 1) as u32) << 16) | u32::from(op));
        out.extend(w);
    }
    out
}

pub(super) struct Builder {
    pub(super) s: Structured,
    pub(super) main: A,
}

impl Builder {
    pub(super) fn new(stage: AttrStage, name: &str, key: &str) -> Self {
        let job = parse_jobs(&format!(
            r#"[{{"key": "{key}", "stage": "{name}", "local": [8, 4, 1]}}]"#
        ))
        .unwrap()
        .remove(0);
        let mut info = StructInfo::default();
        let main = info.ast.new_block(BlockType::Main, None);
        info.functions.push(StructFunction {
            main_block: main,
            name: "main".into(),
            return_type: AggType::VOID,
            in_arguments: vec![],
            out_arguments: vec![],
            locals: vec![],
        });
        let mut props = Props::default();
        props.definitions.stage = Some(stage);
        props.definitions.compute_local_size = [8, 4, 1];
        Self {
            s: Structured {
                job,
                info,
                props,
                program: Program::default(),
                notes: vec![],
                fetch1d: Default::default(),
                geometry_reader: false,
            },
            main,
        }
    }

    pub(super) fn k(&mut self, v: i32) -> A {
        self.s.info.ast.new_const(v)
    }

    pub(super) fn local(&mut self, ty: AggType) -> A {
        let l = self.s.info.ast.new_local(ty);
        self.s.info.functions[0].locals.push(l);
        l
    }

    pub(super) fn put(&mut self, n: A) {
        self.s.info.ast.add(self.main, n).unwrap();
    }

    pub(super) fn op(&mut self, inst: Inst, kind: StorageKind, index: i32, src: Vec<A>) -> A {
        self.s.info.ast.new_op(inst, kind, false, index, src)
    }

    pub(super) fn def(&mut self, ty: AggType, op: A) -> A {
        let l = self.local(ty);
        let a = self.s.info.ast.new_assign(l, op);
        self.put(a);
        l
    }

    pub(super) fn io(&mut self, kind: StorageKind, var: IoVariable, loc: i32) {
        self.s.info.add_io(crate::structured::IoDef {
            storage_kind: kind,
            io_variable: var,
            location: loc,
            component: 0,
        });
    }

    pub(super) fn load_io(&mut self, var: IoVariable, loc: Option<i32>, comp: i32, ty: AggType) -> A {
        let mut src = vec![self.k(var.0 as i32)];
        if let Some(l) = loc {
            src.push(self.k(l));
        }
        src.push(self.k(comp));
        let op = self.op(Inst::Load, StorageKind::Input, 0, src);
        self.def(ty, op)
    }

    pub(super) fn load_scalar(&mut self, var: IoVariable, ty: AggType) -> A {
        let src = vec![self.k(var.0 as i32)];
        let op = self.op(Inst::Load, StorageKind::Input, 0, src);
        self.def(ty, op)
    }

    pub(super) fn store_io(&mut self, var: IoVariable, loc: Option<i32>, comp: i32, v: A) {
        let mut src = vec![self.k(var.0 as i32)];
        if let Some(l) = loc {
            src.push(self.k(l));
        }
        src.push(self.k(comp));
        src.push(v);
        let op = self.op(Inst::Store, StorageKind::Output, 0, src);
        self.put(op);
    }

    pub(super) fn translate_with(&self, opts: &Options) -> Translated {
        translate_structured(&self.s, opts).unwrap_or_else(|f| panic!("translate failed: {f:?}"))
    }
}

pub(super) fn fp(i: Inst) -> Inst {
    Inst(i.0 | Inst::FP32)
}

#[test]
fn key_parsing_and_hash_bytes() {
    let key = "0123456789abcdef";
    let parsed = parse_key(key).unwrap();
    assert_eq!(parsed, [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
    assert_eq!(key_hash(key), parsed);
    assert!(parse_key("not-a-hex-key").is_none());
    assert_eq!(key_hash("abc"), [0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea]);
}

#[test]
fn vertex_shader_with_ubo_io_and_epilogue_validates_with_naga() {
    let mut b = Builder::new(AttrStage::Vertex, "vs", "0123456789abcdef");
    b.s.props.definitions.attribute_types = vec![0];
    b.s.props.properties.constant_buffers.push(BufferDef {
        layout: 0,
        set: 0,
        binding: 1,
        name: "vp_c3".into(),
        fields: vec![Field {
            ty: AggType::ARRAY | AggType::VECTOR4 | AggType::FP32,
            array_length: 4,
            name: "data".into(),
        }],
    });
    b.io(StorageKind::Input, IoVariable::UserDefined, 0);
    b.io(StorageKind::Input, IoVariable::VertexIndex, 0);
    b.io(StorageKind::Input, IoVariable::InstanceIndex, 0);
    b.io(StorageKind::Output, IoVariable::Position, 0);
    b.io(StorageKind::Output, IoVariable::UserDefined, 0);

    let x = b.load_io(IoVariable::UserDefined, Some(0), 0, AggType::FP32);
    let _vi = b.load_scalar(IoVariable::VertexIndex, AggType::U32);
    let _ii = b.load_scalar(IoVariable::InstanceIndex, AggType::U32);
    let cb_src = vec![b.k(1), b.k(0), b.k(0), b.k(0)];
    let cb_op = b.op(Inst::Load, StorageKind::ConstantBuffer, 0, cb_src);
    let cb_val = b.def(AggType::FP32, cb_op);
    let add_op = b.op(fp(Inst::Add), StorageKind::None, 0, vec![x, cb_val]);
    let sum = b.def(AggType::FP32, add_op);
    let one = b.k(ONE_F32);
    b.store_io(IoVariable::Position, None, 0, sum);
    b.store_io(IoVariable::Position, None, 1, one);
    b.store_io(IoVariable::Position, None, 2, one);
    b.store_io(IoVariable::Position, None, 3, one);
    b.store_io(IoVariable::UserDefined, Some(0), 0, sum);

    let opts = Options {
        entry_point: "main".into(),
        flip_y: true,
        remap_ndc_z: true,
    };
    let tr = b.translate_with(&opts);
    assert_eq!(tr.stage, Stage::Vertex);
    assert_eq!(tr.hash, [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
    assert_eq!(tr.bytes().len(), tr.words.len() * 4);

    let (m, _) = validate_spv(&tr.words);
    assert_eq!(m.entry_points.len(), 1);
    assert_eq!(m.entry_points[0].stage, naga::ShaderStage::Vertex);

    assert_eq!(tr.reflection.bindings.len(), 1);
    assert_eq!(tr.reflection.bindings[0].kind, DescriptorKind::UniformBuffer);
    assert_eq!(tr.reflection.bindings[0].nvn_slot, Some(3));
    assert_eq!(tr.reflection.bindings[0].size_bytes, 64);
    assert_eq!(tr.reflection.inputs.len(), 1);
    assert_eq!(tr.reflection.outputs.len(), 1);
    assert!(tr.reflection.builtin_inputs.contains(&"VertexIndex".to_string()));
    assert!(tr.reflection.builtin_outputs.contains(&"Position".to_string()));
}

#[test]
fn fragment_shader_with_textures_discard_and_derivatives_validates() {
    let mut b = Builder::new(AttrStage::Fragment, "ps", "fedcba9876543210");
    b.s.props.definitions.imap_types = vec![[2; 4], [1; 4]];
    b.s.props.definitions.fragment_output_types = vec![F4];
    b.s.props.definitions.early_z_force = true;

    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 1,
        array_length: 1,
        separate: true,
        name: "fp_tex".into(),
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 0,
    });
    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 2,
        array_length: 1,
        separate: true,
        name: "fp_smp".into(),
        ty: SamplerType::NONE,
        format: 0,
        flags: 0,
    });

    b.io(StorageKind::Input, IoVariable::UserDefined, 0);
    b.io(StorageKind::Input, IoVariable::UserDefined, 1);
    b.io(StorageKind::Input, IoVariable::FragmentCoord, 0);
    b.io(StorageKind::Input, IoVariable::FrontFacing, 0);
    b.io(StorageKind::Output, IoVariable::FragmentOutputColor, 0);

    let u = b.load_io(IoVariable::UserDefined, Some(0), 0, AggType::FP32);
    let v = b.load_io(IoVariable::UserDefined, Some(0), 1, AggType::FP32);
    let _flat = b.load_io(IoVariable::UserDefined, Some(1), 0, AggType::FP32);
    let _fc = b.load_io(IoVariable::FragmentCoord, None, 0, AggType::FP32);
    let ff = b.load_scalar(IoVariable::FrontFacing, AggType::BOOL);

    let dx_op = b.op(fp(Inst::Ddx), StorageKind::None, 0, vec![u]);
    let dx = b.def(AggType::FP32, dx_op);
    let tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 0,
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: 2,
    };
    let s_op = b.s.info.ast.new_tex_op(Inst::TextureSample, tex, 1, vec![u, v]);
    let texel = b.def(AggType::FP32, s_op);
    let sum_op = b.op(fp(Inst::Add), StorageKind::None, 0, vec![texel, dx]);
    let sum = b.def(AggType::FP32, sum_op);

    // Conditional discard: if (!ff) discard;
    let not_ff = b.op(Inst::LogicalNot, StorageKind::None, 0, vec![ff]);
    let cond = b.def(AggType::BOOL, not_ff);
    let if_blk = b.s.info.ast.new_block(BlockType::If, Some(cond));
    let disc = b.op(Inst::Discard, StorageKind::None, 0, vec![]);
    b.s.info.ast.add(if_blk, disc).unwrap();
    b.put(if_blk);

    b.store_io(IoVariable::FragmentOutputColor, Some(0), 0, sum);
    b.store_io(IoVariable::FragmentOutputColor, Some(0), 1, sum);
    b.store_io(IoVariable::FragmentOutputColor, Some(0), 2, sum);
    b.store_io(IoVariable::FragmentOutputColor, Some(0), 3, sum);

    let tr = b.translate_with(&Options::default());
    assert_eq!(tr.stage, Stage::Fragment);
    assert!(tr.reflection.uses_discard);
    assert!(tr.reflection.early_fragment_tests);
    assert_eq!(tr.reflection.bindings.len(), 2);
    assert_eq!(tr.reflection.bindings[0].kind, DescriptorKind::SampledImage);
    assert_eq!(tr.reflection.bindings[1].kind, DescriptorKind::Sampler);

    let (m, _) = validate_spv(&tr.words);
    assert_eq!(m.entry_points[0].stage, naga::ShaderStage::Fragment);
}

#[test]
fn fragment_shader_combined_sampler_splits_for_naga_validation() {
    let mut b = Builder::new(AttrStage::Fragment, "ps", "aaaaaaaaaaaaaaaa");
    b.s.props.definitions.imap_types = vec![[2; 4]];
    b.s.props.definitions.fragment_output_types = vec![F4];
    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 1,
        array_length: 1,
        separate: false,
        name: "fp_comb".into(),
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 0,
    });
    b.io(StorageKind::Input, IoVariable::UserDefined, 0);
    b.io(StorageKind::Output, IoVariable::FragmentOutputColor, 0);

    let u = b.load_io(IoVariable::UserDefined, Some(0), 0, AggType::FP32);
    let v = b.load_io(IoVariable::UserDefined, Some(0), 1, AggType::FP32);
    let tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 0,
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: -1,
    };
    let s_op = b.s.info.ast.new_tex_op(Inst::TextureSample, tex, 15, vec![u, v]);
    let c = b.def(F4, s_op);
    for comp in 0..4 {
        let kc = b.k(comp);
        let ex = b.op(Inst::VectorExtract, StorageKind::None, 0, vec![c, kc]);
        let lane = b.def(AggType::FP32, ex);
        b.store_io(IoVariable::FragmentOutputColor, Some(0), comp, lane);
    }

    let tr = b.translate_with(&Options::default());
    assert_eq!(tr.reflection.bindings[0].kind, DescriptorKind::CombinedImageSampler);
    let split = split_combined_for_naga(&tr.words);
    validate_spv(&split);
}

#[test]
fn compute_shader_ssbo_shared_memory_loop_barriers_and_image_validate() {
    let mut b = Builder::new(AttrStage::Compute, "cs", "1122334455667788");
    b.s.props.properties.storage_buffers.push(BufferDef {
        layout: 1,
        set: 0,
        binding: 1,
        name: "cp_s0".into(),
        fields: vec![Field {
            ty: AggType::ARRAY | AggType::U32,
            array_length: 0,
            name: "words".into(),
        }],
    });
    b.s.props.properties.shared_memories.push(MemoryDef {
        id: 0,
        name: "smem".into(),
        ty: AggType::ARRAY | AggType::U32,
        array_length: 64,
        zero_init: false,
    });
    b.s.props.properties.images.push(TextureDef {
        set: 0,
        binding: 2,
        array_length: 1,
        separate: true,
        name: "cp_img".into(),
        ty: SamplerType::TEXTURE_2D,
        format: 11, // R32Uint
        flags: 0,
    });

    b.io(StorageKind::Input, IoVariable::GlobalId, 0);
    b.io(StorageKind::Input, IoVariable::ThreadId, 0);

    let gx = b.load_io(IoVariable::GlobalId, None, 0, AggType::U32);
    let lx = b.load_io(IoVariable::ThreadId, None, 0, AggType::U32);
    let (k1, k0) = (b.k(1), b.k(0));
    let ld_op = b.op(Inst::Load, StorageKind::StorageBuffer, 0, vec![k1, k0, gx]);
    let val = b.def(AggType::U32, ld_op);
    let sm_st = b.op(Inst::Store, StorageKind::SharedMemory, 0, vec![k0, lx, val]);
    b.put(sm_st);
    let bar = b.op(Inst::Barrier, StorageKind::None, 0, vec![]);
    b.put(bar);

    let iter = b.local(AggType::S32);
    let init_asg = b.s.info.ast.new_assign(iter, k0);
    b.put(init_asg);

    let c_true = b.k(4);
    let lt_op = b.op(Inst::CompareLess, StorageKind::None, 0, vec![iter, c_true]);
    let loop_cond = b.def(AggType::BOOL, lt_op);
    let loop_blk = b.s.info.ast.new_block(BlockType::DoWhile, Some(loop_cond));
    let inc_op = b.op(Inst::Add, StorageKind::None, 0, vec![iter, k1]);
    let inc_asg = b.s.info.ast.new_assign(iter, inc_op);
    b.s.info.ast.add(loop_blk, inc_asg).unwrap();
    let k2 = b.k(2);
    let eq_op = b.op(Inst::CompareEqual, StorageKind::None, 0, vec![iter, k2]);
    let if_brk = b.s.info.ast.new_block(BlockType::If, Some(eq_op));
    let brk = b.op(Inst::LoopBreak, StorageKind::None, 0, vec![]);
    b.s.info.ast.add(if_brk, brk).unwrap();
    b.s.info.ast.add(loop_blk, if_brk).unwrap();
    b.put(loop_blk);

    let sm_ld = b.op(Inst::Load, StorageKind::SharedMemory, 0, vec![k0, lx]);
    let sm_v = b.def(AggType::U32, sm_ld);
    let at_op = b.op(Inst::AtomicAdd, StorageKind::StorageBuffer, 0, vec![k1, k0, gx, sm_v]);
    let prev = b.def(AggType::U32, at_op);

    let img_tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 11,
        flags: 0,
        set: 0,
        binding: 2,
        sampler_set: 0,
        sampler_binding: -1,
    };
    let im_st = b.s.info.ast.new_tex_op(
        Inst::ImageStore,
        img_tex,
        0,
        vec![gx, lx, prev],
    );
    b.put(im_st);

    let tr = b.translate_with(&Options::default());
    assert_eq!(tr.stage, Stage::Compute);
    assert_eq!(tr.reflection.local_size, Some([8, 4, 1]));
    assert_eq!(tr.reflection.bindings.len(), 2);
    assert_eq!(tr.reflection.bindings[0].kind, DescriptorKind::StorageBuffer);
    assert!(tr.reflection.bindings[0].writable);
    assert_eq!(tr.reflection.bindings[1].kind, DescriptorKind::StorageImage);
    assert!(tr.reflection.bindings[1].writable);

    let (m, _) = validate_spv(&tr.words);
    assert_eq!(m.entry_points[0].stage, naga::ShaderStage::Compute);
    assert_eq!(m.entry_points[0].workgroup_size, [8, 4, 1]);
}

#[test]
fn helper_function_call_with_in_and_out_arguments_validates() {
    let mut b = Builder::new(AttrStage::Compute, "cs", "2233445566778899");
    let fn1_blk = b.s.info.ast.new_block(BlockType::Main, None);
    let a0 = b.s.info.ast.new_operand(OperandType::Argument, 0);
    let a1 = b.s.info.ast.new_operand(OperandType::Argument, 1);
    let k7 = b.k(7);
    let add = b.op(Inst::Add, StorageKind::None, 0, vec![a0, k7]);
    let asg_out = b.s.info.ast.new_assign(a1, add);
    b.s.info.ast.add(fn1_blk, asg_out).unwrap();
    let ret = b.op(Inst::Return, StorageKind::None, 0, vec![a0]);
    b.s.info.ast.add(fn1_blk, ret).unwrap();
    b.s.info.functions.push(StructFunction {
        main_block: fn1_blk,
        name: "helper".into(),
        return_type: AggType::S32,
        in_arguments: vec![AggType::S32],
        out_arguments: vec![AggType::S32],
        locals: vec![],
    });

    let out_var = b.local(AggType::S32);
    let (k1, k5) = (b.k(1), b.k(5));
    let call = b.op(Inst::Call, StorageKind::None, 0, vec![k1, k5, out_var]);
    let _res = b.def(AggType::S32, call);

    let tr = b.translate_with(&Options::default());
    validate_spv(&tr.words);
}
