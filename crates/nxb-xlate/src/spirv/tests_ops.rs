#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Additional ALU, texture-mode, subgroup, control-flow, and Maxwell/Ampere end-to-end tests.

use super::tests::{Builder, F4, ONE_F32, fp, validate_spv};
use super::*;
use crate::attr::Stage as AttrStage;
use crate::ir::agg::AggType;
use crate::ir::{Inst, IoVariable, StorageKind};
use crate::job::parse_jobs;
use crate::props::{BufferDef, Field, MemoryDef, TextureDef};
use crate::structured::ast::{AstTex, BlockType};
use crate::types::SamplerType;

#[test]
fn comprehensive_alu_bitfield_pack_and_conversions_validate() {
    let mut b = Builder::new(AttrStage::Compute, "cs", "aaaa1111bbbb2222");
    let a = b.k(ONE_F32);
    let b_k = b.k(0x4000_0000);
    let c_k = b.k(0x3f00_0000);
    let i1 = b.k(42);
    let i2 = b.k(7);

    let ops_f_un = [
        Inst::Absolute,
        Inst::Negate,
        Inst::Ceiling,
        Inst::Floor,
        Inst::Truncate,
        Inst::Round,
        Inst::Cosine,
        Inst::Sine,
        Inst::ExponentB2,
        Inst::LogarithmB2,
        Inst::SquareRoot,
        Inst::ReciprocalSquareRoot,
    ];
    for inst in ops_f_un {
        let op = b.op(fp(inst), StorageKind::None, 0, vec![a]);
        b.def(AggType::FP32, op);
    }

    for inst in [
        Inst::Add,
        Inst::Subtract,
        Inst::Multiply,
        Inst::Divide,
        Inst::Minimum,
        Inst::Maximum,
        Inst::Modulo,
    ] {
        let op = b.op(fp(inst), StorageKind::None, 0, vec![a, b_k]);
        b.def(AggType::FP32, op);
    }

    for inst in [Inst::FusedMultiplyAdd, Inst::Clamp] {
        let op = b.op(fp(inst), StorageKind::None, 0, vec![a, b_k, c_k]);
        b.def(AggType::FP32, op);
    }

    for inst in [
        Inst::CompareEqual,
        Inst::CompareNotEqual,
        Inst::CompareLess,
        Inst::CompareLessOrEqual,
        Inst::CompareGreater,
        Inst::CompareGreaterOrEqual,
    ] {
        let op = b.op(fp(inst), StorageKind::None, 0, vec![a, b_k]);
        b.def(AggType::BOOL, op);
    }
    let isnan_op = b.op(fp(Inst::IsNan), StorageKind::None, 0, vec![a]);
    let cond = b.def(AggType::BOOL, isnan_op);
    let sel_op = b.op(
        fp(Inst::ConditionalSelect),
        StorageKind::None,
        0,
        vec![cond, a, b_k],
    );
    b.def(AggType::FP32, sel_op);

    for inst in [
        Inst::BitwiseAnd,
        Inst::BitwiseOr,
        Inst::BitwiseExclusiveOr,
        Inst::ShiftLeft,
        Inst::ShiftRightS32,
        Inst::ShiftRightU32,
        Inst::MultiplyHighS32,
        Inst::MultiplyHighU32,
    ] {
        let op = b.op(inst, StorageKind::None, 0, vec![i1, i2]);
        b.def(AggType::S32, op);
    }
    for inst in [
        Inst::BitCount,
        Inst::BitfieldReverse,
        Inst::BitwiseNot,
        Inst::FindLSB,
        Inst::FindMSBS32,
        Inst::FindMSBU32,
    ] {
        let op = b.op(inst, StorageKind::None, 0, vec![i1]);
        b.def(AggType::S32, op);
    }
    let bfe = b.op(
        Inst::BitfieldExtractS32,
        StorageKind::None,
        0,
        vec![i1, i2, i2],
    );
    b.def(AggType::S32, bfe);
    let bfi = b.op(
        Inst::BitfieldInsert,
        StorageKind::None,
        0,
        vec![i1, i2, i2, i2],
    );
    b.def(AggType::U32, bfi);

    let pk = b.op(Inst::PackHalf2x16, StorageKind::None, 0, vec![a, b_k]);
    let packed = b.def(AggType::U32, pk);
    let upk = b.op(Inst::UnpackHalf2x16, StorageKind::None, 1, vec![packed]);
    b.def(AggType::FP32, upk);

    let tr = b.translate_with(&Options::default());
    validate_spv(&tr.words);
}

#[test]
fn texture_fetch_lod_shadow_gather_and_queries_validate() {
    let mut b = Builder::new(AttrStage::Fragment, "ps", "ccccccccdddddddd");
    b.s.props.definitions.imap_types = vec![[2; 4]];
    b.s.props.definitions.fragment_output_types = vec![F4];
    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 1,
        array_length: 1,
        separate: true,
        name: "fp_t2d".into(),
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
    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 3,
        array_length: 1,
        separate: true,
        name: "fp_shadow".into(),
        ty: SamplerType::TEXTURE_2D.with(SamplerType::SHADOW),
        format: 0,
        flags: 0,
    });
    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 4,
        array_length: 1,
        separate: true,
        name: "fp_cmp_smp".into(),
        ty: SamplerType::NONE,
        format: 0,
        flags: 0,
    });

    b.io(StorageKind::Input, IoVariable::UserDefined, 0);
    b.io(StorageKind::Output, IoVariable::FragmentOutputColor, 0);
    b.io(StorageKind::Output, IoVariable::FragmentOutputDepth, 0);

    let u = b.load_io(IoVariable::UserDefined, Some(0), 0, AggType::FP32);
    let v = b.load_io(IoVariable::UserDefined, Some(0), 1, AggType::FP32);
    let k0 = b.k(0);
    let k1 = b.k(1);

    // Texel fetch (INT_COORDS = 1<<3, LOD_LEVEL = 1<<5)
    let fetch_tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: (1 << 3) | (1 << 5),
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: -1,
    };
    let fetch_op =
        b.s.info
            .ast
            .new_tex_op(Inst::TextureSample, fetch_tex, 1, vec![k0, k1, k0]);
    let fetched = b.def(AggType::FP32, fetch_op);

    // Shadow sample
    let sh_tex = AstTex {
        ty: SamplerType::TEXTURE_2D.with(SamplerType::SHADOW),
        format: 0,
        flags: 0,
        set: 0,
        binding: 3,
        sampler_set: 0,
        sampler_binding: 4,
    };
    let sh_op =
        b.s.info
            .ast
            .new_tex_op(Inst::TextureSample, sh_tex, 1, vec![u, v, u]);
    let sh = b.def(AggType::FP32, sh_op);

    // Gather (GATHER = 1<<1)
    let g_tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 1 << 1,
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: 2,
    };
    let g_op =
        b.s.info
            .ast
            .new_tex_op(Inst::TextureSample, g_tex, 1, vec![u, v, k0]);
    let gath = b.def(AggType::FP32, g_op);

    // TextureQuerySize
    let q_tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 0,
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: 2,
    };
    let qs =
        b.s.info
            .ast
            .new_tex_op(Inst::TextureQuerySize, q_tex, 0, vec![k0]);
    b.def(AggType::S32, qs);

    let sum_op = b.op(fp(Inst::Add), StorageKind::None, 0, vec![fetched, sh]);
    let s1 = b.def(AggType::FP32, sum_op);
    let sum2_op = b.op(fp(Inst::Add), StorageKind::None, 0, vec![s1, gath]);
    let s2 = b.def(AggType::FP32, sum2_op);
    b.store_io(IoVariable::FragmentOutputColor, Some(0), 0, s2);
    b.store_io(IoVariable::FragmentOutputDepth, None, 0, sh);

    let tr = b.translate_with(&Options::default());
    assert!(
        tr.reflection
            .builtin_outputs
            .contains(&"FragDepth".to_string())
    );
    validate_spv(&tr.words);
}

#[test]
fn lod_query_emits_op_image_query_lod_with_image_query_capability() {
    let mut b = Builder::new(AttrStage::Fragment, "ps", "dddd1111eeee2222");
    b.s.props.definitions.imap_types = vec![[2; 4]];
    b.s.props.definitions.fragment_output_types = vec![F4];
    b.s.props.properties.textures.push(TextureDef {
        set: 0,
        binding: 1,
        array_length: 1,
        separate: true,
        name: "fp_t2d".into(),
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
    b.io(StorageKind::Output, IoVariable::FragmentOutputColor, 0);
    let u = b.load_io(IoVariable::UserDefined, Some(0), 0, AggType::FP32);
    let v = b.load_io(IoVariable::UserDefined, Some(0), 1, AggType::FP32);
    let q_tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: 0,
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: 2,
    };
    let ql = b.s.info.ast.new_tex_op(Inst::Lod, q_tex, 0, vec![u, v]);
    let lod = b.def(AggType::FP32, ql);
    b.store_io(IoVariable::FragmentOutputColor, Some(0), 0, lod);
    let tr = b.translate_with(&Options::default());
    // Verify OpImageQueryLod (opcode 105) is present in the emitted SPIR-V words
    let mut i = 5;
    let mut has_lod_op = false;
    while i < tr.words.len() {
        let len = (tr.words[i] >> 16) as usize;
        let op = (tr.words[i] & 0xffff) as u16;
        if op == 105 {
            has_lod_op = true;
        }
        i += len;
    }
    assert!(
        has_lod_op,
        "expected OpImageQueryLod (105) in emitted SPIR-V"
    );
}

#[test]
fn compute_subgroup_and_control_flow_both_return_validate() {
    let mut b = Builder::new(AttrStage::Compute, "cs", "eeeeffff00001111");
    b.s.props.definitions.compute_local_size = [32, 1, 1];
    b.s.props.properties.local_memories.push(MemoryDef {
        id: 0,
        name: "lmem".into(),
        ty: AggType::ARRAY | AggType::U32,
        array_length: 4,
        zero_init: true,
    });
    b.s.props.properties.constant_buffers.push(BufferDef {
        layout: 0,
        set: 0,
        binding: 0,
        name: "support_buffer".into(),
        fields: vec![Field {
            ty: AggType::U32,
            array_length: 1,
            name: "flags".into(),
        }],
    });
    b.io(StorageKind::Input, IoVariable::SubgroupLaneId, 0);
    let lane = b.load_scalar(IoVariable::SubgroupLaneId, AggType::U32);
    let k0 = b.k(0);
    let eq = b.op(Inst::CompareEqual, StorageKind::None, 0, vec![lane, k0]);
    let cond = b.def(AggType::BOOL, eq);

    let bl = b.op(Inst::Ballot, StorageKind::None, 0, vec![cond]);
    b.def(AggType::U32, bl);
    let va = b.op(Inst::VoteAll, StorageKind::None, 0, vec![cond]);
    b.def(AggType::BOOL, va);
    let sh = b.op(Inst::ShuffleXor, StorageKind::None, 0, vec![lane, k0]);
    b.def(AggType::U32, sh);
    let sw = b.op(Inst::SwizzleAdd, StorageKind::None, 0, vec![lane, lane, k0]);
    b.def(AggType::FP32, sw);

    let st = b.op(Inst::Store, StorageKind::LocalMemory, 0, vec![k0, k0, lane]);
    b.put(st);
    let cb = b.op(Inst::Load, StorageKind::ConstantBuffer, 0, vec![k0, k0]);
    b.def(AggType::U32, cb);

    // If / Else where both branches return
    let if_b = b.s.info.ast.new_block(BlockType::If, Some(cond));
    let r1 = b.op(Inst::Return, StorageKind::None, 0, vec![]);
    b.s.info.ast.add(if_b, r1).unwrap();
    let el_b = b.s.info.ast.new_block(BlockType::Else, None);
    let r2 = b.op(Inst::Return, StorageKind::None, 0, vec![]);
    b.s.info.ast.add(el_b, r2).unwrap();
    b.put(if_b);
    b.put(el_b);

    let tr = b.translate_with(&Options::default());
    validate_spv(&tr.words);
}

#[test]
fn end_to_end_maxwell_and_ampere_shaders_translate_to_valid_spirv() {
    // 1. Maxwell compute shader
    let cs_jobs =
        parse_jobs(r#"[{"key": "0011223344556677", "stage": "cs", "local": [4, 1, 1]}]"#).unwrap();
    let cs_words: Vec<u64> = vec![
        0,
        0x5c98_0780_0000_0000u64 | (0x7 << 16), // MOV/FADD-like or simple EXIT
        0xe300_0000_0000_0000 | 0x70000 | 0xf,
        0,
    ];
    let cs_code: Vec<u8> = cs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let tr_cs = translate(&cs_jobs[0], &cs_code, &Options::default()).unwrap();
    assert_eq!(tr_cs.stage, Stage::Compute);
    let (m_cs, _) = validate_spv(&tr_cs.words);
    assert_eq!(m_cs.entry_points[0].workgroup_size, [4, 1, 1]);

    // 2. Ampere vertex shader (0x80-byte zero SPH + EXIT)
    let vs_jobs =
        parse_jobs(r#"[{"key": "1122334455667788", "stage": "vs", "arch": "sm86"}]"#).unwrap();
    let mut vs_code = vec![0u8; 0x80];
    let apt = 0x7u64 << 12;
    let aexit: (u64, u64) = (0x94d | apt | (1 << 23), 0);
    vs_code.extend(aexit.0.to_le_bytes());
    vs_code.extend(aexit.1.to_le_bytes());
    let tr_vs = translate(&vs_jobs[0], &vs_code, &Options::default()).unwrap();
    assert_eq!(tr_vs.stage, Stage::Vertex);
    validate_spv(&tr_vs.words);

    // 3. Ampere fragment shader (0x80-byte SPH with stage=5 + EXIT)
    let ps_jobs =
        parse_jobs(r#"[{"key": "8877665544332211", "stage": "ps", "arch": "sm86"}]"#).unwrap();
    let mut ps_code = vec![0u8; 0x80];
    ps_code[..4].copy_from_slice(&(5u32 << 10).to_le_bytes());
    ps_code.extend(aexit.0.to_le_bytes());
    ps_code.extend(aexit.1.to_le_bytes());
    let tr_ps = translate(&ps_jobs[0], &ps_code, &Options::default()).unwrap();
    assert_eq!(tr_ps.stage, Stage::Fragment);
    validate_spv(&tr_ps.words);
}

#[test]
fn vertex_id_instance_id_clip_distance_and_point_size_validate() {
    let mut b = Builder::new(AttrStage::Vertex, "vs", "9988776655443322");
    b.io(StorageKind::Input, IoVariable::VertexId, 0);
    b.io(StorageKind::Input, IoVariable::InstanceId, 0);
    b.io(StorageKind::Output, IoVariable::Position, 0);
    b.io(StorageKind::Output, IoVariable::PointSize, 0);
    b.io(StorageKind::Output, IoVariable::ClipDistance, 0);

    let vid = b.load_scalar(IoVariable::VertexId, AggType::U32);
    let _iid = b.load_scalar(IoVariable::InstanceId, AggType::U32);
    let vf_op = b.op(Inst::ConvertU32ToFP32, StorageKind::None, 0, vec![vid]);
    let vf = b.def(AggType::FP32, vf_op);
    let one = b.k(ONE_F32);
    b.store_io(IoVariable::Position, None, 0, vf);
    b.store_io(IoVariable::Position, None, 1, one);
    b.store_io(IoVariable::Position, None, 2, one);
    b.store_io(IoVariable::Position, None, 3, one);
    b.store_io(IoVariable::PointSize, None, 0, one);
    b.store_io(IoVariable::ClipDistance, None, 0, vf);

    let tr = b.translate_with(&Options::default());
    assert!(
        tr.reflection
            .builtin_inputs
            .contains(&"BaseVertex".to_string())
    );
    assert!(
        tr.reflection
            .builtin_outputs
            .contains(&"ClipDistance".to_string())
    );
    assert!(
        tr.reflection
            .builtin_outputs
            .contains(&"PointSize".to_string())
    );
    validate_spv(&tr.words);
}

#[test]
fn image_load_validates_with_naga_and_image_atomic_emits_texel_pointer() {
    let mut b = Builder::new(AttrStage::Compute, "cs", "1234123412341234");
    b.s.props.properties.images.push(TextureDef {
        set: 0,
        binding: 1,
        array_length: 1,
        separate: true,
        name: "cp_img".into(),
        ty: SamplerType::TEXTURE_2D,
        format: 11, // R32Uint
        flags: 0,
    });
    b.io(StorageKind::Input, IoVariable::GlobalId, 0);
    let gx = b.load_io(IoVariable::GlobalId, None, 0, AggType::U32);
    let gy = b.load_io(IoVariable::GlobalId, None, 1, AggType::U32);
    let img_tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 11,
        flags: 3 << 16,
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: -1,
    };
    let ld =
        b.s.info
            .ast
            .new_tex_op(Inst::ImageLoad, img_tex.clone(), 1, vec![gx, gy]);
    let old = b.def(AggType::U32, ld);
    let tr_load = b.translate_with(&Options::default());
    validate_spv(&tr_load.words);

    let at =
        b.s.info
            .ast
            .new_tex_op(Inst::ImageAtomic, img_tex, 0, vec![gx, gy, old]);
    b.def(AggType::U32, at);
    let tr_atom = b.translate_with(&Options::default());
    let mut i = 5;
    let (mut has_texel_ptr, mut has_atomic_add) = (false, false);
    while i < tr_atom.words.len() {
        let len = (tr_atom.words[i] >> 16) as usize;
        let op = (tr_atom.words[i] & 0xffff) as u16;
        has_texel_ptr |= op == 60;
        has_atomic_add |= op == 234;
        i += len;
    }
    assert!(has_texel_ptr && has_atomic_add);
}

/// The opcodes of a SPIR-V module, in order.
fn opcodes(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        out.push((
            (words[i] & 0xffff) as u16,
            words[i + 1..i + n.max(1)].to_vec(),
        ));
        i += n.max(1);
    }
    out
}

#[test]
fn gather_with_four_offsets_from_registers_is_split_into_four_valid_gathers() {
    // Super Smash Bros. Ultimate: a TLD4.PTP whose offsets come from a register gave an OpConstantComposite of
    // OpCompositeConstruct results, which the driver refused (pipeline error -13).
    let mut b = Builder::new(AttrStage::Fragment, "ps", "546b2a793e03c4a2");
    b.s.props.definitions.imap_types = vec![[2; 4]];
    b.s.props.definitions.fragment_output_types = vec![F4];
    for (binding, ty, name) in [
        (1, SamplerType::TEXTURE_2D, "fp_t2d"),
        (2, SamplerType::NONE, "fp_smp"),
    ] {
        b.s.props.properties.textures.push(TextureDef {
            set: 0,
            binding,
            array_length: 1,
            separate: true,
            name: name.into(),
            ty,
            format: 0,
            flags: 0,
        });
    }
    b.io(StorageKind::Input, IoVariable::UserDefined, 0);
    b.io(StorageKind::Output, IoVariable::FragmentOutputColor, 0);
    let u = b.load_io(IoVariable::UserDefined, Some(0), 0, AggType::FP32);
    let v = b.load_io(IoVariable::UserDefined, Some(0), 1, AggType::FP32);
    let reg = b.load_io(IoVariable::UserDefined, Some(0), 2, AggType::S32);
    let k0 = b.k(0);
    let k1 = b.k(1);
    let tex = AstTex {
        ty: SamplerType::TEXTURE_2D,
        format: 0,
        flags: (1 << 1) | (1 << 7),
        set: 0,
        binding: 1,
        sampler_set: 0,
        sampler_binding: 2,
    };
    let mut srcs = vec![u, v];
    srcs.extend([reg, k0, k1, reg, k0, k0, reg, reg]);
    srcs.push(k0);
    let g_op = b.s.info.ast.new_tex_op(Inst::TextureSample, tex, 1, srcs);
    let g = b.def(AggType::FP32, g_op);
    b.store_io(IoVariable::FragmentOutputColor, Some(0), 0, g);

    let tr = b.translate_with(&Options::default());
    let ops = opcodes(&tr.words);
    assert_eq!(
        ops.iter().filter(|(op, _)| *op == 96).count(),
        4,
        "four OpImageGather"
    );
    assert!(
        ops.iter()
            .any(|(op, a)| *op == 17 && a.first() == Some(&25)),
        "OpCapability ImageGatherExtended"
    );
    // Every id an OpConstantComposite names is defined before it.
    let mut defined = std::collections::BTreeSet::new();
    for (op, a) in &ops {
        if *op == 44 {
            for id in &a[2..] {
                assert!(
                    defined.contains(id),
                    "OpConstantComposite names %{id} before it is defined"
                );
            }
        }
        if let Some(res) = result_id(*op, a) {
            defined.insert(res);
        }
    }
    validate_spv(&tr.words);
}

/// The result id of an instruction that has a result type and a result (the common shape), or of a type.
fn result_id(op: u16, a: &[u32]) -> Option<u32> {
    match op {
        19..=39 => a.first().copied(),
        17 | 14 | 15 | 16 | 71 | 72 | 5 | 6 | 3 | 11 => None,
        _ if a.len() >= 2 => Some(a[1]),
        _ => None,
    }
}
