//! Correlated-branch guard resolution helper for `phi_guard`.

use crate::ir::{Block, Inst, Ir, Node, NodeId, Opd};

const MAX_EXPR_DEPTH: u8 = 8;
const MAX_CORR_HOPS: usize = 8;

/// Returns `(cond, truth)` if `blocks[from] -> blocks[to]` is a conditional edge on `cond == truth`,
/// unwrapping `Copy` and `LogicalNot`.
pub(super) fn extract_edge_cond(
    ir: &Ir,
    blocks: &[Block],
    from: usize,
    to: usize,
) -> Option<(Opd, bool)> {
    let blk = blocks.get(from)?;
    let (Some(s_next), Some(s_branch)) = (blk.next, blk.branch) else {
        return None;
    };
    if s_next == s_branch || (to != s_next && to != s_branch) {
        return None;
    }
    let &last_op = blk.ops.last()?;
    let Node::Op(br) = &ir.nodes[last_op.0 as usize] else {
        return None;
    };
    let (br_inst, Some(mut cond)) = (br.inst, br.sources.first().copied().flatten()) else {
        return None;
    };
    if !matches!(br_inst, Inst::BranchIfTrue | Inst::BranchIfFalse) {
        return None;
    }
    let mut truth = (br_inst == Inst::BranchIfTrue) == (to == s_branch);
    for _ in 0..MAX_EXPR_DEPTH {
        let Some(def) = ir.asg_operation(cond) else {
            break;
        };
        let o = ir.op(def);
        match Inst(o.inst.0 & Inst::MASK) {
            Inst::Copy => cond = (*o.sources.first()?)?,
            Inst::LogicalNot => {
                cond = (*o.sources.first()?)?;
                truth = !truth;
            }
            _ => break,
        }
    }
    Some((cond, truth))
}

fn edge_contradicts(
    ir: &Ir,
    blocks: &[Block],
    pred: usize,
    gs_blk: usize,
    cond: Opd,
    truth: bool,
) -> bool {
    if extract_edge_cond(ir, blocks, pred, gs_blk).is_some_and(|(c2, t2)| c2 == cond && t2 != truth)
    {
        return true;
    }
    if let Some(pb) = blocks.get(pred)
        && pb.preds.len() == 1
    {
        let pp = pb.preds[0];
        if extract_edge_cond(ir, blocks, pp, pred).is_some_and(|(c2, t2)| c2 == cond && t2 != truth)
        {
            return true;
        }
    }
    false
}

/// Resolves feasible incoming sources of `gs` when `cfg_pred -> phi_blk` is guarded by the same
/// condition (up to `LogicalNot`/`Copy` and single-predecessor hops) as predecessors of `gs`'s block.
pub(super) fn correlated_phi_sources(
    ir: &Ir,
    blocks: &[Block],
    idom: &[Option<usize>],
    node_block: &[Option<usize>],
    cfg_pred: usize,
    phi_blk: usize,
    gs: NodeId,
) -> Option<Vec<Opd>> {
    let gs_blk = node_block.get(gs.0 as usize).copied().flatten()?;
    let (mut edge_src, mut edge_dst) = (cfg_pred, phi_blk);
    for _ in 0..MAX_CORR_HOPS {
        if edge_src == gs_blk {
            break;
        }
        let pb = blocks.get(edge_src)?;
        if pb.preds.len() != 1 {
            return None;
        }
        edge_dst = edge_src;
        edge_src = pb.preds[0];
    }
    if edge_src != gs_blk {
        return None;
    }
    let (cond, truth) = extract_edge_cond(ir, blocks, edge_src, edge_dst)?;
    let Node::Phi(gp_sub) = &ir.nodes[gs.0 as usize] else {
        return None;
    };
    let mut srcs = Vec::new();
    let mut filtered = 0usize;
    for &p in &blocks.get(gs_blk)?.preds {
        if edge_contradicts(ir, blocks, p, gs_blk, cond, truth) {
            filtered += 1;
            continue;
        }
        let (_, src) = super::phi_guard::resolve_phi_entry(idom, &gp_sub.sources, p)?;
        srcs.push(src);
    }
    (filtered > 0 && !srcs.is_empty()).then_some(srcs)
}
