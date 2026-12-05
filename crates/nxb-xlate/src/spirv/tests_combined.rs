#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Combined image-sampler validation test (splits `OpTypeSampledImage` globals for `naga::front::spv`).

use super::tests::{Builder, F4, validate_spv};
use super::*;
use crate::attr::Stage as AttrStage;
use crate::ir::agg::AggType;
use crate::ir::{Inst, IoVariable, StorageKind};
use crate::props::TextureDef;
use crate::structured::ast::AstTex;
use crate::types::SamplerType;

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
        if *op == 71
            && w.len() >= 3
            && (w[1] == 33 || w[1] == 34)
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
    let s_op =
        b.s.info
            .ast
            .new_tex_op(Inst::TextureSample, tex, 15, vec![u, v]);
    let c = b.def(F4, s_op);
    for comp in 0..4 {
        let kc = b.k(comp);
        let ex = b.op(Inst::VectorExtract, StorageKind::None, 0, vec![c, kc]);
        let lane = b.def(AggType::FP32, ex);
        b.store_io(IoVariable::FragmentOutputColor, Some(0), comp, lane);
    }

    let tr = b.translate_with(&Options::default());
    assert_eq!(
        tr.reflection.bindings[0].kind,
        DescriptorKind::CombinedImageSampler
    );
    let split = split_combined_for_naga(&tr.words);
    validate_spv(&split);
}
