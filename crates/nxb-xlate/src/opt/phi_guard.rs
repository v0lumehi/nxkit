//! Dominance-based breaking of guarded loop-carried Phi back-edges (`phi_elim` helper).

use crate::ir::{Block, FALSE, Inst, Ir, Node, NodeId, Opd, OperandType, TRUE};
use std::collections::{HashSet, VecDeque};

const MAX_EXPR_DEPTH: u8 = 8;
const MAX_SUBPHI_DEPTH: u8 = 6;

/// Cooper-Harvey-Kennedy iterative dominator tree from entry block `0`.
pub(super) fn immediate_dominators(blocks: &[Block]) -> Vec<Option<usize>> {
    let n = blocks.len();
    let mut idom = vec![None; n];
    if n == 0 {
        return idom;
    }
    let mut post = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((b, k)) = stack.pop() {
        let succ = [blocks[b].next, blocks[b].branch];
        if k < 2 {
            stack.push((b, k + 1));
            if let Some(c) = succ[k]
                && c < n
                && !seen[c]
            {
                seen[c] = true;
                stack.push((c, 0));
            }
        } else {
            post.push(b);
        }
    }
    let mut number = vec![usize::MAX; n];
    for (i, &b) in post.iter().enumerate() {
        number[b] = i;
    }
    idom[0] = Some(0);
    loop {
        let mut changed = false;
        for &b in post.iter().rev().skip(1) {
            let mut new_idom: Option<usize> = None;
            for &p in &blocks[b].preds {
                if p >= n || idom[p].is_none() || number[p] == usize::MAX {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(mut x) => {
                        let mut y = p;
                        while x != y {
                            while number[x] < number[y] {
                                x = idom[x].unwrap_or(0);
                            }
                            while number[y] < number[x] {
                                y = idom[y].unwrap_or(0);
                            }
                        }
                        x
                    }
                });
            }
            if idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
        if !changed {
            return idom;
        }
    }
}

pub(super) fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    let mut steps = 0usize;
    while steps <= idom.len() {
        if b == a {
            return true;
        }
        match idom[b] {
            Some(parent) if parent != b => {
                b = parent;
                steps += 1;
            }
            _ => return false,
        }
    }
    false
}

/// Evaluates `opd` if it is a pure integer/boolean expression of `guard_dest` (substituted with `c`)
/// and constants.
fn eval_const_from(ir: &Ir, opd: Opd, guard_dest: Opd, c: i32, depth: u8) -> Option<i32> {
    if opd == guard_dest {
        return Some(c);
    }
    if ir.ty(opd) == OperandType::Constant {
        return Some(ir.value(opd));
    }
    if depth >= MAX_EXPR_DEPTH {
        return None;
    }
    let o = ir.op(ir.asg_operation(opd)?);
    if o.inst.0 & (Inst::FP32 | Inst::FP64) != 0 {
        return None;
    }
    let src0 = eval_const_from(ir, (*o.sources.first()?)?, guard_dest, c, depth + 1)?;
    let inst = Inst(o.inst.0 & Inst::MASK);
    let tf = |cond: bool| if cond { TRUE } else { FALSE };
    match inst {
        Inst::Copy => Some(src0),
        Inst::BitwiseNot => Some(!src0),
        Inst::LogicalNot => Some(tf(src0 == 0)),
        _ => {
            let b = eval_const_from(ir, (*o.sources.get(1)?)?, guard_dest, c, depth + 1)?;
            match inst {
                Inst::BitwiseAnd => Some(src0 & b),
                Inst::BitwiseOr => Some(src0 | b),
                Inst::BitwiseExclusiveOr => Some(src0 ^ b),
                Inst::LogicalAnd => Some(tf(src0 != 0 && b != 0)),
                Inst::LogicalOr => Some(tf(src0 != 0 || b != 0)),
                Inst::CompareEqual => Some(tf(src0 == b)),
                Inst::CompareNotEqual => Some(tf(src0 != b)),
                Inst::CompareLess => Some(tf(src0 < b)),
                Inst::CompareLessOrEqual => Some(tf(src0 <= b)),
                Inst::CompareGreater => Some(tf(src0 > b)),
                Inst::CompareGreaterOrEqual => Some(tf(src0 >= b)),
                Inst::CompareLessU32 => Some(tf((src0 as u32) < (b as u32))),
                Inst::CompareLessOrEqualU32 => Some(tf((src0 as u32) <= (b as u32))),
                Inst::CompareGreaterU32 => Some(tf((src0 as u32) > (b as u32))),
                Inst::CompareGreaterOrEqualU32 => Some(tf((src0 as u32) >= (b as u32))),
                _ => None,
            }
        }
    }
}

/// Collects candidate Phi nodes in `block_idx` appearing as leaves of `cond_opd`.
fn collect_cond_phis(
    ir: &Ir,
    node_block: &[Option<usize>],
    block_idx: usize,
    opd: Opd,
    depth: u8,
    seen: &mut HashSet<Opd>,
    out: &mut Vec<NodeId>,
) {
    if depth > MAX_EXPR_DEPTH || !seen.insert(opd) {
        return;
    }
    let Some(def) = ir.data(opd).asg_op else {
        return;
    };
    match &ir.nodes[def.0 as usize] {
        Node::Phi(_) if node_block[def.0 as usize] == Some(block_idx) => out.push(def),
        Node::Op(o) if o.inst.0 & (Inst::FP32 | Inst::FP64) == 0 => {
            for s in o.sources.iter().flatten() {
                collect_cond_phis(ir, node_block, block_idx, *s, depth + 1, seen, out);
            }
        }
        _ => {}
    }
}

/// Checks whether a guard expression outcome can pass or fail `cond_truth` across leaf constants of `g_phi`.
fn phi_guard_outcomes(
    ir: &Ir,
    g_phi: NodeId,
    cond_opd: Opd,
    g_dest: Opd,
    cond_truth: bool,
    visited: &mut HashSet<NodeId>,
) -> (bool, bool) {
    if !visited.insert(g_phi) {
        return (false, false);
    }
    let Node::Phi(gp) = &ir.nodes[g_phi.0 as usize] else {
        return (true, true);
    };
    let (mut can_pass, mut can_fail) = (false, false);
    for &(_, src) in &gp.sources {
        if ir.ty(src) == OperandType::Constant {
            if let Some(res) = eval_const_from(ir, cond_opd, g_dest, ir.value(src), 0) {
                if (res != 0) == cond_truth {
                    can_pass = true;
                } else {
                    can_fail = true;
                }
            } else {
                can_pass = true;
                can_fail = true;
            }
        } else if let Some(sub) = ir.data(src).asg_op
            && ir.is_phi(sub)
        {
            let (p, f) = phi_guard_outcomes(ir, sub, cond_opd, g_dest, cond_truth, visited);
            can_pass |= p;
            can_fail |= f;
        } else {
            can_pass = true;
            can_fail = true;
        }
        if can_pass && can_fail {
            break;
        }
    }
    (can_pass, can_fail)
}

/// Collects the forward Phi/Copy closure from `seed_phi` and verifies all real uses are dominated by `guarded_succ`.
fn collect_phi_cluster(
    ir: &Ir,
    idom: &[Option<usize>],
    node_block: &[Option<usize>],
    guarded_succ: usize,
    seed_phi: NodeId,
    cluster_nodes: &mut HashSet<NodeId>,
    cluster_dests: &mut HashSet<Opd>,
) -> bool {
    let mut queue = VecDeque::new();
    if cluster_nodes.insert(seed_phi) {
        queue.push_back(seed_phi);
    }
    while let Some(n) = queue.pop_front() {
        let Some(Some(dest)) = ir.node_dests(n).into_iter().next() else {
            return false;
        };
        if ir.ty(dest) != OperandType::LocalVariable {
            return false;
        }
        cluster_dests.insert(dest);
        for u in ir.data(dest).use_ops.iter() {
            let Some(u_blk) = node_block.get(u.0 as usize).copied().flatten() else {
                return false;
            };
            let is_relay = match &ir.nodes[u.0 as usize] {
                Node::Phi(_) => true,
                Node::Op(o) => {
                    o.inst == Inst::Copy
                        && o.dests
                            .first()
                            .copied()
                            .flatten()
                            .is_some_and(|d| ir.ty(d) == OperandType::LocalVariable)
                }
                _ => false,
            };
            if is_relay {
                if cluster_nodes.insert(u) {
                    queue.push_back(u);
                }
            } else if !dominates(idom, guarded_succ, u_blk) {
                return false;
            }
        }
    }
    true
}

/// Finds the `(src_idx, src_opd)` entry in `sources` reaching CFG predecessor `cfg_pred` via `idom`.
pub(super) fn resolve_phi_entry(
    idom: &[Option<usize>],
    sources: &[(u32, Opd)],
    cfg_pred: usize,
) -> Option<(usize, Opd)> {
    let mut cur = cfg_pred;
    for _ in 0..=idom.len() {
        if let Some((idx, &(_, src))) = sources
            .iter()
            .enumerate()
            .find(|&(_, &(b, _))| b as usize == cur)
        {
            return Some((idx, src));
        }
        match idom.get(cur).copied().flatten() {
            Some(parent) if parent != cur => cur = parent,
            _ => return None,
        }
    }
    None
}

struct EdgeCollector<'a> {
    ir: &'a Ir,
    blocks: &'a [Block],
    idom: &'a [Option<usize>],
    node_block: &'a [Option<usize>],
    guarded_succ: usize,
    cond_opd: Opd,
    g_dest: Opd,
    cond_truth: bool,
    cluster_nodes: HashSet<NodeId>,
    cluster_dests: HashSet<Opd>,
    visited_pairs: HashSet<(NodeId, NodeId)>,
    edge_has_dead: HashSet<(NodeId, usize, Opd)>,
    edge_has_live: HashSet<(NodeId, usize)>,
    live_srcs: Vec<Opd>,
}

impl EdgeCollector<'_> {
    fn guard_fails(&self, c: i32) -> Option<bool> {
        eval_const_from(self.ir, self.cond_opd, self.g_dest, c, 0)
            .map(|res| (res != 0) != self.cond_truth)
    }

    fn record_live(&mut self, p_phi: NodeId, p_idx: usize, p_src: Opd) {
        self.edge_has_live.insert((p_phi, p_idx));
        self.live_srcs.push(p_src);
    }

    fn collect(&mut self, phi_blk: usize, g_phi: NodeId, p_phi: NodeId, depth: u8) -> bool {
        if depth > MAX_SUBPHI_DEPTH || phi_blk >= self.blocks.len() {
            return false;
        }
        if !self.visited_pairs.insert((g_phi, p_phi)) {
            return true;
        }
        let (Node::Phi(gp), Node::Phi(pp)) = (
            &self.ir.nodes[g_phi.0 as usize],
            &self.ir.nodes[p_phi.0 as usize],
        ) else {
            return false;
        };
        let preds = &self.blocks[phi_blk].preds;
        if preds.is_empty() {
            return false;
        }
        let mut sub_calls = Vec::new();
        for &cfg_pred in preds {
            let Some((_, g_src)) = resolve_phi_entry(self.idom, &gp.sources, cfg_pred) else {
                return false;
            };
            let Some((p_idx, p_src)) = resolve_phi_entry(self.idom, &pp.sources, cfg_pred) else {
                return false;
            };
            if self.ir.ty(g_src) == OperandType::Constant {
                if self.guard_fails(self.ir.value(g_src)) == Some(true) {
                    self.edge_has_dead.insert((p_phi, p_idx, p_src));
                } else {
                    self.record_live(p_phi, p_idx, p_src);
                }
                continue;
            }
            let g_sub = self.ir.data(g_src).asg_op.filter(|&id| self.ir.is_phi(id));
            let p_sub = self.ir.data(p_src).asg_op.filter(|&id| self.ir.is_phi(id));
            if let (Some(gs), Some(ps)) = (g_sub, p_sub)
                && let (Some(gb), Some(pb)) = (
                    self.node_block.get(gs.0 as usize).copied().flatten(),
                    self.node_block.get(ps.0 as usize).copied().flatten(),
                )
                && gb == pb
            {
                if !collect_phi_cluster(
                    self.ir,
                    self.idom,
                    self.node_block,
                    self.guarded_succ,
                    ps,
                    &mut self.cluster_nodes,
                    &mut self.cluster_dests,
                ) {
                    return false;
                }
                sub_calls.push((pb, gs, ps));
                continue;
            }
            if let Some(gs) = g_sub {
                let all_corr_fail = super::phi_corr::correlated_phi_sources(
                    self.ir,
                    self.blocks,
                    self.idom,
                    self.node_block,
                    cfg_pred,
                    phi_blk,
                    gs,
                )
                .is_some_and(|feasible| {
                    feasible.into_iter().all(|fs| {
                        if self.ir.ty(fs) == OperandType::Constant {
                            self.guard_fails(self.ir.value(fs)) == Some(true)
                        } else if let Some(sub) = self.ir.data(fs).asg_op
                            && self.ir.is_phi(sub)
                        {
                            let mut vis = HashSet::new();
                            let (can_pass, can_fail) = phi_guard_outcomes(
                                self.ir,
                                sub,
                                self.cond_opd,
                                self.g_dest,
                                self.cond_truth,
                                &mut vis,
                            );
                            !can_pass && can_fail
                        } else {
                            false
                        }
                    })
                });
                if all_corr_fail {
                    self.edge_has_dead.insert((p_phi, p_idx, p_src));
                } else {
                    let mut vis = HashSet::new();
                    let (can_pass, can_fail) = phi_guard_outcomes(
                        self.ir,
                        gs,
                        self.cond_opd,
                        self.g_dest,
                        self.cond_truth,
                        &mut vis,
                    );
                    if !can_pass && can_fail {
                        self.edge_has_dead.insert((p_phi, p_idx, p_src));
                    } else {
                        self.record_live(p_phi, p_idx, p_src);
                    }
                }
            } else {
                self.record_live(p_phi, p_idx, p_src);
            }
        }
        for (pb, gs, ps) in sub_calls {
            if !self.collect(pb, gs, ps, depth + 1) {
                return false;
            }
        }
        true
    }
}

/// Attempts to break guarded-out sources for a single `(guard_phi, candidate_phi)` pair.
#[allow(clippy::too_many_arguments)]
fn collect_and_rewrite(
    ir: &mut Ir,
    blocks: &[Block],
    idom: &[Option<usize>],
    node_block: &[Option<usize>],
    phi_blk: usize,
    guarded_succ: usize,
    cond_opd: Opd,
    g_dest: Opd,
    cond_truth: bool,
    g: NodeId,
    p: NodeId,
    zero_const: &mut Option<Opd>,
) -> bool {
    let mut collector = EdgeCollector {
        ir,
        blocks,
        idom,
        node_block,
        guarded_succ,
        cond_opd,
        g_dest,
        cond_truth,
        cluster_nodes: HashSet::new(),
        cluster_dests: HashSet::new(),
        visited_pairs: HashSet::new(),
        edge_has_dead: HashSet::new(),
        edge_has_live: HashSet::new(),
        live_srcs: Vec::new(),
    };
    if !collect_phi_cluster(
        ir,
        idom,
        node_block,
        guarded_succ,
        p,
        &mut collector.cluster_nodes,
        &mut collector.cluster_dests,
    ) || !collector.collect(phi_blk, g, p, 0)
    {
        return false;
    }
    if !collector
        .live_srcs
        .iter()
        .all(|s| !collector.cluster_dests.contains(s))
    {
        return false;
    }
    let live_edges = collector.edge_has_live;
    let dead: Vec<(NodeId, usize, Opd)> = collector
        .edge_has_dead
        .into_iter()
        .filter(|&(p_phi, idx, s)| {
            !live_edges.contains(&(p_phi, idx)) && ir.ty(s) == OperandType::LocalVariable
        })
        .collect();
    if dead.is_empty() {
        return false;
    }
    let zero = *zero_const.get_or_insert_with(|| ir.const_(0));
    for (p_phi, src_idx, _) in dead {
        ir.set_node_source(p_phi, src_idx, Some(zero));
    }
    true
}

/// Replaces guarded-out incoming sources (including loop back-edges) on dominated Phis with `0`.
pub(super) fn break_guarded_phi_cycles(ir: &mut Ir, blocks: &[Block]) -> Result<bool, String> {
    let idom = immediate_dominators(blocks);
    let mut node_block = vec![None; ir.nodes.len()];
    for (bi, b) in blocks.iter().enumerate() {
        for &n in &b.ops {
            node_block[n.0 as usize] = Some(bi);
        }
    }
    let (mut modified, mut zero_const) = (false, None);
    for (j, blk) in blocks.iter().enumerate() {
        let (Some(s_next), Some(s_branch)) = (blk.next, blk.branch) else {
            continue;
        };
        let Some(&last_op) = (s_next != s_branch).then(|| blk.ops.last()).flatten() else {
            continue;
        };
        let Node::Op(br) = &ir.nodes[last_op.0 as usize] else {
            continue;
        };
        let (br_inst, Some(cond_opd)) = (br.inst, br.sources.first().copied().flatten()) else {
            continue;
        };
        if !matches!(br_inst, Inst::BranchIfTrue | Inst::BranchIfFalse) {
            continue;
        }
        let phis: Vec<NodeId> = blk.ops.iter().copied().filter(|&n| ir.is_phi(n)).collect();
        if phis.len() < 2 {
            continue;
        }
        for guarded_succ in [s_next, s_branch] {
            if guarded_succ >= blocks.len() || blocks[guarded_succ].preds.as_slice() != [j] {
                continue;
            }
            let cond_truth = (br_inst == Inst::BranchIfTrue) == (guarded_succ == s_branch);
            let mut cond_phis = Vec::new();
            collect_cond_phis(
                ir,
                &node_block,
                j,
                cond_opd,
                0,
                &mut HashSet::new(),
                &mut cond_phis,
            );
            for g in cond_phis {
                let Some(Some(g_dest)) = ir.node_dests(g).into_iter().next() else {
                    continue;
                };
                if !phi_guard_outcomes(ir, g, cond_opd, g_dest, cond_truth, &mut HashSet::new()).1 {
                    continue;
                }
                for &p in &phis {
                    if p != g
                        && collect_and_rewrite(
                            ir,
                            blocks,
                            &idom,
                            &node_block,
                            j,
                            guarded_succ,
                            cond_opd,
                            g_dest,
                            cond_truth,
                            g,
                            p,
                            &mut zero_const,
                        )
                    {
                        modified = true;
                    }
                }
            }
        }
    }
    Ok(modified)
}
