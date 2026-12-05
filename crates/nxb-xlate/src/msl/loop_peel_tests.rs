//! Unit tests for first-iteration loop peeling (`loop_peel`).

use super::gaps_tests::msl;
use super::tests::{B, compute, fragment};
use crate::ir::agg::AggType;
use crate::ir::{Inst, IoVariable, StorageKind};
use crate::structured::ast::{A, BlockType};

fn build_peel_case(
    mut b: B,
    init_zero: bool,
    modify_iv_in_else: bool,
    early_break_in_sun: bool,
) -> (B, A) {
    b.io(StorageKind::Input, IoVariable::UserDefined, 0);
    let f_in = b.load_io(
        StorageKind::Input,
        IoVariable::UserDefined,
        Some(0),
        0,
        AggType::FP32,
    );
    let b_op = b.op(Inst::ConvertFP32ToS32, StorageKind::None, 0, vec![f_in]);
    let bound = b.def(AggType::S32, b_op);
    let zero = b.k(0);
    let one = b.k(1);
    let iv = b.local(AggType::S32);
    let acc = b.local(AggType::S32);
    let flag = b.local(AggType::BOOL);
    let init_src = if init_zero { zero } else { bound };
    let a_init = b.s.info.ast.new_assign(iv, init_src);
    b.put(a_init);
    let a_acc0 = b.s.info.ast.new_assign(acc, zero);
    b.put(a_acc0);
    let a_flg0 = b.s.info.ast.new_assign(flag, zero);
    b.put(a_flg0);

    let lp = b.s.info.ast.new_block(BlockType::DoWhile, Some(one));
    let iter = b.local(AggType::S32);
    let a_iter = b.s.info.ast.new_assign(iter, iv);
    b.s.info.ast.add(lp, a_iter).expect("add");

    let ne0 = b.op(
        Inst::CompareNotEqual,
        StorageKind::None,
        0,
        vec![iter, zero],
    );
    let c = b.local(AggType::BOOL);
    let a_c = b.s.info.ast.new_assign(c, ne0);
    b.s.info.ast.add(lp, a_c).expect("add");

    let not_c = b.op(Inst::LogicalNot, StorageKind::None, 0, vec![c]);
    let if_blk = b.s.info.ast.new_block(BlockType::If, Some(not_c));
    let sun_add = b.op(Inst::Add, StorageKind::None, 0, vec![acc, one]);
    let sun_res = b.local(AggType::S32);
    let a_sun = b.s.info.ast.new_assign(sun_res, sun_add);
    b.s.info.ast.add(if_blk, a_sun).expect("add");
    if early_break_in_sun {
        let brk = b.s.info.ast.new_simple_op(Inst::LoopBreak, vec![]);
        b.s.info.ast.add(if_blk, brk).expect("add");
    }
    b.s.info.ast.add(lp, if_blk).expect("add");

    let else_blk = b.s.info.ast.new_block(BlockType::Else, None);
    let pt_add = b.op(Inst::Add, StorageKind::None, 0, vec![acc, iter]);
    let pt_res = b.local(AggType::S32);
    let a_pt = b.s.info.ast.new_assign(pt_res, pt_add);
    b.s.info.ast.add(else_blk, a_pt).expect("add");
    if modify_iv_in_else {
        let a_bad = b.s.info.ast.new_assign(iv, zero);
        b.s.info.ast.add(else_blk, a_bad).expect("add");
    }
    b.s.info.ast.add(lp, else_blk).expect("add");

    let next_op = b.op(Inst::Add, StorageKind::None, 0, vec![iter, one]);
    let next_v = b.local(AggType::S32);
    let a_next = b.s.info.ast.new_assign(next_v, next_op);
    b.s.info.ast.add(lp, a_next).expect("add");

    let cmp_op = b.op(
        Inst::CompareGreaterOrEqual,
        StorageKind::None,
        0,
        vec![next_v, bound],
    );
    let done = b.local(AggType::BOOL);
    let a_done = b.s.info.ast.new_assign(done, cmp_op);
    b.s.info.ast.add(lp, a_done).expect("add");

    let a_iv_upd = b.s.info.ast.new_assign(iv, next_v);
    b.s.info.ast.add(lp, a_iv_upd).expect("add");

    let brk_if = b.s.info.ast.new_block(BlockType::If, Some(done));
    let brk_flag = b.local(AggType::BOOL);
    let a_f = b.s.info.ast.new_assign(brk_flag, one);
    b.s.info.ast.add(brk_if, a_f).expect("add");
    let f_if = b.s.info.ast.new_block(BlockType::If, Some(brk_flag));
    let brk_op = b.s.info.ast.new_simple_op(Inst::LoopBreak, vec![]);
    b.s.info.ast.add(f_if, brk_op).expect("add");
    b.s.info.ast.add(brk_if, f_if).expect("add");
    b.s.info.ast.add(lp, brk_if).expect("add");

    b.put(lp);
    let out_op = b.op(Inst::ConvertS32ToFP32, StorageKind::None, 0, vec![acc]);
    let out_f = b.def(AggType::FP32, out_op);
    b.store_io(IoVariable::FragmentOutputColor, Some(1), 0, out_f);
    (b, flag)
}

#[test]
fn peels_fragment_iter0_with_comments_and_skips_loop_when_done() {
    let (mut b, _) = build_peel_case(fragment(), true, false, false);
    // Real structured ASTs contain `Kind::Comment` nodes inside loops and `break_if` blocks.
    let lp =
        b.s.info
            .ast
            .children(b.s.info.functions[0].main_block)
            .into_iter()
            .find(|&n| b.s.info.ast.block_type(n) == Some(BlockType::DoWhile))
            .expect("loop");
    let brk_if = *b.s.info.ast.children(lp).last().expect("break_if");
    let c_tail = b.s.info.ast.new_comment("tail");
    b.s.info.ast.add(lp, c_tail).expect("add");
    let c_brk = b.s.info.ast.new_comment("brk");
    b.s.info.ast.add(brk_if, c_brk).expect("add");
    let m = msl(&b);
    assert!(m.contains("= false;"), "expected peeled vc=false:\n{m}");
    assert!(m.contains("= true;"), "expected loop vc=true:\n{m}");
    assert!(m.contains("if (!("), "expected remainder guard:\n{m}");
    assert_eq!(m.matches("do\n").count(), 1, "{m}");
    assert!(!m.contains("!= 0);"), "v_c compare should be folded:\n{m}");
}

#[test]
fn does_not_peel_when_unsafe_or_compute() {
    for (b, label) in [
        build_peel_case(fragment(), false, false, false).0,
        build_peel_case(fragment(), true, true, false).0,
        build_peel_case(fragment(), true, false, true).0,
    ]
    .into_iter()
    .zip(["non_zero_init", "mod_iv_in_else", "early_break_in_sun"])
    {
        let m = msl(&b);
        assert!(m.contains("!= 0);"), "{label} should stay unpeeled:\n{m}");
    }

    let mut c = compute();
    let one = c.k(1);
    let zero = c.k(0);
    let iv = c.local(AggType::S32);
    let a_iv = c.s.info.ast.new_assign(iv, zero);
    c.put(a_iv);
    let lp = c.s.info.ast.new_block(BlockType::DoWhile, Some(one));
    let iter = c.local(AggType::S32);
    let a0 = c.s.info.ast.new_assign(iter, iv);
    c.s.info.ast.add(lp, a0).expect("add");
    let brk = c.s.info.ast.new_simple_op(Inst::LoopBreak, vec![]);
    c.s.info.ast.add(lp, brk).expect("add");
    c.put(lp);
    let mc = msl(&c);
    assert!(!mc.contains("if (!("), "compute must not peel:\n{mc}");
}
