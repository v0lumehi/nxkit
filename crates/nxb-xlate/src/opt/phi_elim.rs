//! Dead and guarded loop-carried Phi-cycle elimination on SSA IR.
//!
//! Maxwell predicated shader code often lowers disjoint iteration-local temporaries through
//! loop-header Phi nodes back into guarded blocks (`if (valid) { ... }`). Every bypassed branch
//! leaves a self-referential back-edge in the loop header Phi even though live iterations
//! overwrite every component before any use inside the guarded block. Breaking those dead
//! back-edges and running mark-and-sweep dead-cycle elimination slashes live registers across
//! loop headers without changing any reachable computation.

use crate::ir::{Block, Ir, Node, NodeId, Opd, OperandType};
use std::collections::VecDeque;

const MAX_ROUNDS: usize = 8;

/// Eliminates dead SSA cycles, trivial self-referential Phis, and guarded loop-carried Phi
/// back-edges across `blocks` until a fixed point is reached.
pub fn run_pass(ir: &mut Ir, blocks: &mut [Block]) -> Result<bool, String> {
    let mut any_changed = false;
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        changed |= eliminate_dead_cycles(ir, blocks);
        changed |= simplify_self_phis(ir, blocks)?;
        changed |= super::phi_guard::break_guarded_phi_cycles(ir, blocks)?;
        if !changed {
            break;
        }
        any_changed = true;
    }
    if any_changed {
        eliminate_dead_cycles(ir, blocks);
    }
    Ok(any_changed)
}

/// Mark-and-sweep ADCE over SSA blocks, removing isolated dead Phi cycles.
fn eliminate_dead_cycles(ir: &mut Ir, blocks: &mut [Block]) -> bool {
    let mut live = vec![false; ir.nodes.len()];
    let mut work: VecDeque<NodeId> = VecDeque::new();
    for b in blocks.iter() {
        for &n in &b.ops {
            let is_root = matches!(ir.nodes[n.0 as usize], Node::Comment(_))
                || super::has_side_effects(ir, n)
                || !super::dest_is_local_var(ir, n);
            if is_root && !live[n.0 as usize] {
                live[n.0 as usize] = true;
                work.push_back(n);
            }
        }
    }
    while let Some(n) = work.pop_front() {
        for s in ir.node_sources(n).into_iter().flatten() {
            if ir.ty(s) != OperandType::LocalVariable {
                continue;
            }
            if let Some(def) = ir.data(s).asg_op
                && !live[def.0 as usize]
            {
                live[def.0 as usize] = true;
                work.push_back(def);
            }
        }
    }
    let mut removed = false;
    for b in blocks.iter_mut() {
        let dead: Vec<NodeId> = b
            .ops
            .iter()
            .copied()
            .filter(|n| !live[n.0 as usize])
            .collect();
        if dead.is_empty() {
            continue;
        }
        removed = true;
        for d in dead {
            for s in ir.node_sources(d).into_iter().flatten() {
                if ir.ty(s) == OperandType::LocalVariable {
                    ir.operands[s.0 as usize].use_ops.remove(d);
                }
            }
            for dst in ir.node_dests(d).into_iter().flatten() {
                if ir.ty(dst) == OperandType::LocalVariable
                    && ir.operands[dst.0 as usize].asg_op == Some(d)
                {
                    ir.operands[dst.0 as usize].asg_op = None;
                }
            }
        }
        b.ops.retain(|n| live[n.0 as usize]);
    }
    removed
}

fn first_dominates_phi(
    ir: &Ir,
    blocks: &[Block],
    idom: &[Option<usize>],
    node_block: &[Option<usize>],
    bi: usize,
    phi_pos: usize,
    first: Opd,
) -> bool {
    if ir.ty(first) != OperandType::LocalVariable {
        return true;
    }
    let Some(def) = ir.data(first).asg_op else {
        return true;
    };
    let Some(def_blk) = node_block.get(def.0 as usize).copied().flatten() else {
        return false;
    };
    if def_blk == bi {
        blocks[bi].ops[..phi_pos].contains(&def)
    } else {
        super::phi_guard::dominates(idom, def_blk, bi)
    }
}

/// Replaces any Phi whose non-self sources all agree on the same value (`Phi(x, self, x) -> x`).
fn simplify_self_phis(ir: &mut Ir, blocks: &mut [Block]) -> Result<bool, String> {
    let idom = super::phi_guard::immediate_dominators(blocks);
    let mut node_block = vec![None; ir.nodes.len()];
    for (bi, b) in blocks.iter().enumerate() {
        for &n in &b.ops {
            node_block[n.0 as usize] = Some(bi);
        }
    }
    let mut modified = false;
    for bi in 0..blocks.len() {
        let mut i = 0;
        while i < blocks[bi].ops.len() {
            let n = blocks[bi].ops[i];
            let replacement = if let Node::Phi(p) = &ir.nodes[n.0 as usize]
                && let Some(dest) = p.dest
                && ir.ty(dest) == OperandType::LocalVariable
            {
                let mut non_self = p.sources.iter().map(|&(_, s)| s).filter(|&s| s != dest);
                if let Some(first) = non_self.next() {
                    let all_same = non_self.all(|s| {
                        s == first
                            || (ir.ty(s) == OperandType::Constant
                                && ir.ty(first) == OperandType::Constant
                                && ir.value(s) == ir.value(first))
                    });
                    (all_same && first_dominates_phi(ir, blocks, &idom, &node_block, bi, i, first))
                        .then_some((dest, first))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((dest, first)) = replacement {
                super::replace_uses(ir, dest, first);
                super::remove_node(ir, &mut blocks[bi], i);
                modified = true;
                continue;
            }
            i += 1;
        }
    }
    Ok(modified)
}

#[cfg(test)]
#[path = "phi_elim_tests.rs"]
mod tests;
