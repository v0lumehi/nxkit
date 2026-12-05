use super::*;
use crate::ir::{Inst, StorageKind};

fn link_preds(blocks: &mut [Block]) {
    for b in blocks.iter_mut() {
        b.preds.clear();
    }
    for i in 0..blocks.len() {
        if let Some(n) = blocks[i].next {
            blocks[n].preds.push(i);
        }
        if let Some(br) = blocks[i].branch {
            blocks[br].preds.push(i);
        }
    }
}

#[test]
fn eliminates_dead_phi_cycle() {
    // Block 0 -> Block 1 (loop: phi v1 = (0: c0, 1: v1); add v2 = v1 + 1; v1 gets v2 via phi) -> exit Block 2
    let mut ir = Ir::default();
    let c0 = ir.const_(0);
    let c1 = ir.const_(1);
    let p_dest = ir.local();
    let v_next = ir.local();
    let phi = ir.new_phi(p_dest);
    ir.phi_add_source(phi, 0, c0);
    ir.phi_add_source(phi, 1, v_next);
    let add = ir.new_op(Inst::Add, StorageKind::None, Some(v_next), &[p_dest, c1]);
    let br_loop = ir.new_op(Inst::Branch, StorageKind::None, None, &[]);
    let ret = ir.new_op(Inst::Return, StorageKind::None, None, &[]);

    let mut blocks = vec![
        Block {
            index: 0,
            ops: vec![],
            next: Some(1),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 1,
            ops: vec![phi, add, br_loop],
            next: Some(2),
            branch: Some(1),
            preds: vec![],
        },
        Block {
            index: 2,
            ops: vec![ret],
            next: None,
            branch: None,
            preds: vec![],
        },
    ];
    link_preds(&mut blocks);
    assert!(run_pass(&mut ir, &mut blocks).expect("run_pass"));
    assert_eq!(blocks[1].ops, vec![br_loop]);
    assert!(ir.data(p_dest).asg_op.is_none());
}

#[test]
fn breaks_guarded_loop_carried_phi_cycle_when_live_arms_overwrite() {
    // Block 0 (init) -> Block 1 (loop header: branch cond? -> 2 or 3)
    // Block 2 (valid arm: computes g=1, x=42) -> Block 4
    // Block 3 (skip arm:  computes g=0, x=phi_hdr) -> Block 4
    // Block 4 (join J: phi g=(2:1, 3:0), phi x=(2:42, 3:phi_hdr); if (g & 1) == 0 -> skip Block 6 else Block 5)
    // Block 5 (guarded consumer: Store(x)) -> Block 6 (latch -> back to Block 1 or exit Block 7)
    let mut ir = Ir::default();
    let c0 = ir.const_(0);
    let c1 = ir.const_(1);
    let c42 = ir.const_(42);
    let undef = ir.undef();

    let hdr_dest = ir.local();
    let j_x_dest = ir.local();
    let j_g_dest = ir.local();
    let cond_bit = ir.local();
    let cond_nz = ir.local();
    let slot0 = ir.const_(0);

    // Block 1: header phi
    let hdr_phi = ir.new_phi(hdr_dest);
    ir.phi_add_source(hdr_phi, 0, undef);
    ir.phi_add_source(hdr_phi, 6, j_x_dest);
    let cond_hdr = ir.local();
    let hdr_op = ir.new_op(
        Inst::CompareEqual,
        StorageKind::None,
        Some(cond_hdr),
        &[hdr_dest, c0],
    );
    // Actually use uniform loop condition unrelated to hdr_dest:
    ir.turn_into_copy(hdr_op, c1);
    let b1_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[cond_hdr]);

    // Block 4: join
    let j_g_phi = ir.new_phi(j_g_dest);
    ir.phi_add_source(j_g_phi, 2, c1);
    ir.phi_add_source(j_g_phi, 3, c0);
    let j_x_phi = ir.new_phi(j_x_dest);
    ir.phi_add_source(j_x_phi, 2, c42);
    ir.phi_add_source(j_x_phi, 3, hdr_dest);
    let mask = ir.new_op(
        Inst::BitwiseAnd,
        StorageKind::None,
        Some(cond_bit),
        &[j_g_dest, c1],
    );
    let cmp = ir.new_op(
        Inst::CompareEqual,
        StorageKind::None,
        Some(cond_nz),
        &[cond_bit, c0],
    );
    // Branch to Block 6 (skip Block 5) if (g & 1) == 0:
    let j_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[cond_nz]);

    // Block 5: Store(x) into storage buffer
    let st = ir.new_op(
        Inst::Store,
        StorageKind::StorageBuffer,
        None,
        &[slot0, j_x_dest],
    );
    // Block 6: backedge
    let back = ir.new_op(Inst::Branch, StorageKind::None, None, &[]);
    let ret = ir.new_op(Inst::Return, StorageKind::None, None, &[]);

    let mut blocks = vec![
        Block {
            index: 0,
            ops: vec![],
            next: Some(1),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 1,
            ops: vec![hdr_phi, hdr_op, b1_br],
            next: Some(3),
            branch: Some(2),
            preds: vec![],
        },
        Block {
            index: 2,
            ops: vec![],
            next: Some(4),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 3,
            ops: vec![],
            next: Some(4),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 4,
            ops: vec![j_g_phi, j_x_phi, mask, cmp, j_br],
            next: Some(5),
            branch: Some(6),
            preds: vec![],
        },
        Block {
            index: 5,
            ops: vec![st],
            next: Some(6),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 6,
            ops: vec![back],
            next: Some(7),
            branch: Some(1),
            preds: vec![],
        },
        Block {
            index: 7,
            ops: vec![ret],
            next: None,
            branch: None,
            preds: vec![],
        },
    ];
    link_preds(&mut blocks);
    assert!(run_pass(&mut ir, &mut blocks).expect("run_pass"));
    // hdr_phi must be dead and removed from Block 1, and j_x_dest must only hold 42/0.
    assert!(!blocks[1].ops.contains(&hdr_phi));
    assert!(blocks[5].ops.contains(&st));
}

#[test]
fn preserves_loop_carried_phi_when_live_edge_reads_header() {
    // Same diamond, EXCEPT Block 2 (live arm where g=1) reads hdr_dest! Must NOT break.
    let mut ir = Ir::default();
    let c0 = ir.const_(0);
    let c1 = ir.const_(1);
    let hdr_dest = ir.local();
    let j_x_dest = ir.local();
    let j_g_dest = ir.local();
    let b2_val = ir.local();
    let cond_nz = ir.local();

    let hdr_phi = ir.new_phi(hdr_dest);
    ir.phi_add_source(hdr_phi, 0, c1);
    ir.phi_add_source(hdr_phi, 6, j_x_dest);
    let b1_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[c1]);
    let b2_add = ir.new_op(Inst::Add, StorageKind::None, Some(b2_val), &[hdr_dest, c1]);
    let j_g_phi = ir.new_phi(j_g_dest);
    ir.phi_add_source(j_g_phi, 2, c1);
    ir.phi_add_source(j_g_phi, 3, c0);
    let j_x_phi = ir.new_phi(j_x_dest);
    // Block 2 (live!) reads hdr_dest via b2_add:
    ir.phi_add_source(j_x_phi, 2, b2_val);
    ir.phi_add_source(j_x_phi, 3, hdr_dest);
    let cmp = ir.new_op(
        Inst::CompareEqual,
        StorageKind::None,
        Some(cond_nz),
        &[j_g_dest, c0],
    );
    let j_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[cond_nz]);
    let st = ir.new_op(
        Inst::Store,
        StorageKind::StorageBuffer,
        None,
        &[c0, j_x_dest],
    );
    let back = ir.new_op(Inst::Branch, StorageKind::None, None, &[]);
    let ret = ir.new_op(Inst::Return, StorageKind::None, None, &[]);

    let mut blocks = vec![
        Block {
            index: 0,
            ops: vec![],
            next: Some(1),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 1,
            ops: vec![hdr_phi, b1_br],
            next: Some(3),
            branch: Some(2),
            preds: vec![],
        },
        Block {
            index: 2,
            ops: vec![b2_add],
            next: Some(4),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 3,
            ops: vec![],
            next: Some(4),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 4,
            ops: vec![j_g_phi, j_x_phi, cmp, j_br],
            next: Some(5),
            branch: Some(6),
            preds: vec![],
        },
        Block {
            index: 5,
            ops: vec![st],
            next: Some(6),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 6,
            ops: vec![back],
            next: Some(7),
            branch: Some(1),
            preds: vec![],
        },
        Block {
            index: 7,
            ops: vec![ret],
            next: None,
            branch: None,
            preds: vec![],
        },
    ];
    link_preds(&mut blocks);
    assert!(!run_pass(&mut ir, &mut blocks).expect("run_pass"));
    assert!(blocks[1].ops.contains(&hdr_phi));
}

#[test]
fn breaks_guarded_phi_across_nested_intermediate_join() {
    // Block 4 joins Block 2 (g=1, x=42) and Block 3 (sub-join: phi g_sub=(31:0, 32:0), x_sub=(31:hdr, 32:hdr))
    let mut ir = Ir::default();
    let c0 = ir.const_(0);
    let c1 = ir.const_(1);
    let c42 = ir.const_(42);
    let hdr_dest = ir.local();
    let sub_g_dest = ir.local();
    let sub_x_dest = ir.local();
    let j_g_dest = ir.local();
    let j_x_dest = ir.local();
    let cond_nz = ir.local();

    let hdr_phi = ir.new_phi(hdr_dest);
    ir.phi_add_source(hdr_phi, 0, c0);
    ir.phi_add_source(hdr_phi, 8, j_x_dest);
    let b1_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[c1]);
    let b3_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[c1]);

    // Block 5 (nested sub-join from 3 and 4)
    let sub_g_phi = ir.new_phi(sub_g_dest);
    ir.phi_add_source(sub_g_phi, 3, c0);
    ir.phi_add_source(sub_g_phi, 4, c0);
    let sub_x_phi = ir.new_phi(sub_x_dest);
    ir.phi_add_source(sub_x_phi, 3, hdr_dest);
    ir.phi_add_source(sub_x_phi, 4, c0);

    // Block 6 (outer join J from 2 and 5)
    let j_g_phi = ir.new_phi(j_g_dest);
    ir.phi_add_source(j_g_phi, 2, c1);
    ir.phi_add_source(j_g_phi, 5, sub_g_dest);
    let j_x_phi = ir.new_phi(j_x_dest);
    ir.phi_add_source(j_x_phi, 2, c42);
    ir.phi_add_source(j_x_phi, 5, sub_x_dest);
    let cmp = ir.new_op(
        Inst::CompareEqual,
        StorageKind::None,
        Some(cond_nz),
        &[j_g_dest, c0],
    );
    let j_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[cond_nz]);
    let st = ir.new_op(
        Inst::Store,
        StorageKind::StorageBuffer,
        None,
        &[c0, j_x_dest],
    );
    let back = ir.new_op(Inst::Branch, StorageKind::None, None, &[]);
    let ret = ir.new_op(Inst::Return, StorageKind::None, None, &[]);

    let mut blocks = vec![
        Block {
            index: 0,
            ops: vec![],
            next: Some(1),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 1,
            ops: vec![hdr_phi, b1_br],
            next: Some(3),
            branch: Some(2),
            preds: vec![],
        },
        Block {
            index: 2,
            ops: vec![],
            next: Some(6),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 3,
            ops: vec![b3_br],
            next: Some(5),
            branch: Some(4),
            preds: vec![],
        },
        Block {
            index: 4,
            ops: vec![],
            next: Some(5),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 5,
            ops: vec![sub_g_phi, sub_x_phi],
            next: Some(6),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 6,
            ops: vec![j_g_phi, j_x_phi, cmp, j_br],
            next: Some(7),
            branch: Some(8),
            preds: vec![],
        },
        Block {
            index: 7,
            ops: vec![st],
            next: Some(8),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 8,
            ops: vec![back],
            next: Some(9),
            branch: Some(1),
            preds: vec![],
        },
        Block {
            index: 9,
            ops: vec![ret],
            next: None,
            branch: None,
            preds: vec![],
        },
    ];
    link_preds(&mut blocks);
    assert!(run_pass(&mut ir, &mut blocks).expect("run_pass"));
    assert!(!blocks[1].ops.contains(&hdr_phi));
}

#[test]
fn breaks_guarded_phi_with_idom_hoisted_source_block() {
    // Matches `cfg/ssa.rs:124` where pred=3 inherits hdr_dest defined at idom block 1:
    // j_x_phi records (1, hdr_dest) while j_g_phi records (3, 0).
    let mut ir = Ir::default();
    let c0 = ir.const_(0);
    let c1 = ir.const_(1);
    let c42 = ir.const_(42);
    let hdr_dest = ir.local();
    let j_g_dest = ir.local();
    let j_x_dest = ir.local();
    let cond_nz = ir.local();

    let hdr_phi = ir.new_phi(hdr_dest);
    ir.phi_add_source(hdr_phi, 0, c0);
    ir.phi_add_source(hdr_phi, 6, j_x_dest);
    let b1_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[c1]);
    let j_g_phi = ir.new_phi(j_g_dest);
    ir.phi_add_source(j_g_phi, 2, c1);
    ir.phi_add_source(j_g_phi, 3, c0);
    let j_x_phi = ir.new_phi(j_x_dest);
    ir.phi_add_source(j_x_phi, 2, c42);
    ir.phi_add_source(j_x_phi, 1, hdr_dest);
    let cmp = ir.new_op(
        Inst::CompareEqual,
        StorageKind::None,
        Some(cond_nz),
        &[j_g_dest, c0],
    );
    let j_br = ir.new_op(Inst::BranchIfTrue, StorageKind::None, None, &[cond_nz]);
    let st = ir.new_op(
        Inst::Store,
        StorageKind::StorageBuffer,
        None,
        &[c0, j_x_dest],
    );
    let back = ir.new_op(Inst::Branch, StorageKind::None, None, &[]);
    let ret = ir.new_op(Inst::Return, StorageKind::None, None, &[]);

    let mut blocks = vec![
        Block {
            index: 0,
            ops: vec![],
            next: Some(1),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 1,
            ops: vec![hdr_phi, b1_br],
            next: Some(3),
            branch: Some(2),
            preds: vec![],
        },
        Block {
            index: 2,
            ops: vec![],
            next: Some(4),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 3,
            ops: vec![],
            next: Some(4),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 4,
            ops: vec![j_g_phi, j_x_phi, cmp, j_br],
            next: Some(5),
            branch: Some(6),
            preds: vec![],
        },
        Block {
            index: 5,
            ops: vec![st],
            next: Some(6),
            branch: None,
            preds: vec![],
        },
        Block {
            index: 6,
            ops: vec![back],
            next: Some(7),
            branch: Some(1),
            preds: vec![],
        },
        Block {
            index: 7,
            ops: vec![ret],
            next: None,
            branch: None,
            preds: vec![],
        },
    ];
    link_preds(&mut blocks);
    assert!(run_pass(&mut ir, &mut blocks).expect("run_pass"));
    assert!(!blocks[1].ops.contains(&hdr_phi));
}
