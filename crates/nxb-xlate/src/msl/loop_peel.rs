//! First-iteration loop peeling for induction-guarded `DoWhile` loops in fragment shaders.
//!
//! Many fragment shaders carry a unified light loop `v_iv = 0; do { v_iter = v_iv; v_c = (v_iter != 0);
//! if (!v_c) { <sun> } else { <lights> } <tail> v_next = v_iter + 1; v_iv = v_next; if (v_done) break; } while (true);`.
//! Peeling iteration 0 out of the loop lets 0-light pixels skip the loop entirely, eliminates the iter-0 branch inside the
//! loop, and enables constant folding on iteration 0's accumulators and predicates with bit-exact semantics.

use super::control;
use super::emit::{Em, R, Shader};
use super::types::literal;
use crate::ir::agg::AggType;
use crate::ir::{Inst, OperandType};
use crate::structured::ast::{A, Ast, BlockType, Kind, OpData};
use std::collections::BTreeSet;

/// Maximum top-level tail statements after the iter-0/rest `if/else` to bound code size.
const MAX_TAIL_STMTS: usize = 400;

struct PeelPlan {
    pre_before_cond: Vec<A>,
    v_c: A,
    vc_iter0: bool,
    vc_rest: bool,
    pre_after_cond: Vec<A>,
    iter0_blk: A,
    rest_blk: A,
    tail_before: Vec<A>,
    break_if: A,
    break_cond: A,
    break_assigns: Vec<A>,
}

impl Em<'_> {
    /// Attempts to peel iteration 0 from `loop_blk` (`do { ... } while (true);`). Returns `Ok(true)` if emitted.
    pub(super) fn try_peel_iter0(&mut self, prev: &[A], loop_blk: A, cond: Option<A>) -> R<bool> {
        if self.shader != Shader::Fragment || self.fetch.is_some() {
            return Ok(false);
        }
        let Some(plan) = find_plan(&self.info.ast, &self.shared.skip, prev, loop_blk, cond) else {
            return Ok(false);
        };

        // Iteration 0 (runs unconditionally once).
        self.line("{");
        self.ind += 1;
        self.emit_slice(loop_blk, &plan.pre_before_cond)?;
        let c_name = local_name(&self.info.ast, plan.v_c)?;
        self.line(&format!("{c_name} = {};", bool_lit(plan.vc_iter0)));
        self.emit_slice(loop_blk, &plan.pre_after_cond)?;
        let iter0_stmts = live_children(&self.info.ast, &self.shared.skip, plan.iter0_blk);
        self.emit_slice(plan.iter0_blk, &iter0_stmts)?;
        self.emit_slice(loop_blk, &plan.tail_before)?;
        self.ind -= 1;
        self.raw("}");

        // Remainder iterations (`1..bound`).
        self.cur = Some(loop_blk);
        let brk_val = self.get(AggType::BOOL, plan.break_cond)?;
        self.line(&format!("if (!({}))", brk_val.s));
        self.raw("{");
        self.ind += 1;
        self.raw("do");
        self.raw("{");
        self.ind += 1;
        self.loops.push(None);
        let r = (|| -> R<()> {
            self.emit_slice(loop_blk, &plan.pre_before_cond)?;
            self.line(&format!("{c_name} = {};", bool_lit(plan.vc_rest)));
            self.emit_slice(loop_blk, &plan.pre_after_cond)?;
            let rest_stmts = live_children(&self.info.ast, &self.shared.skip, plan.rest_blk);
            self.emit_slice(plan.rest_blk, &rest_stmts)?;
            self.emit_slice(loop_blk, &plan.tail_before)?;
            self.emit_slice(loop_blk, &[plan.break_if])?;
            Ok(())
        })();
        self.loops.pop();
        r?;
        self.ind -= 1;
        self.raw("} while (true);");
        self.ind -= 1;
        self.raw("}");
        if !plan.break_assigns.is_empty() {
            self.raw("else");
            self.raw("{");
            self.ind += 1;
            self.emit_slice(plan.break_if, &plan.break_assigns)?;
            self.ind -= 1;
            self.raw("}");
        }
        Ok(true)
    }
}

fn bool_lit(b: bool) -> String {
    literal(AggType::BOOL, i32::from(b))
}

fn local_name(ast: &Ast, a: A) -> R<String> {
    match ast.kind(a) {
        Kind::Operand {
            ty: OperandType::LocalVariable,
            ..
        } => Ok(format!("v{}", a.0)),
        _ => Err("loop_peel: condition target is not a local variable".into()),
    }
}

fn live_children(ast: &Ast, skip: &BTreeSet<A>, blk: A) -> Vec<A> {
    ast.children(blk)
        .into_iter()
        .filter(|n| {
            !skip.contains(n)
                && matches!(
                    ast.kind(*n),
                    Kind::Block(_) | Kind::Assign { .. } | Kind::Operation(_)
                )
        })
        .collect()
}

fn is_const(ast: &Ast, a: A, want: Option<i32>) -> bool {
    matches!(
        ast.kind(a),
        Kind::Operand {
            ty: OperandType::Constant,
            value,
            ..
        } if want.is_none_or(|w| *value == w)
    )
}

fn is_nonzero_const(ast: &Ast, a: A) -> bool {
    matches!(
        ast.kind(a),
        Kind::Operand {
            ty: OperandType::Constant,
            value,
            ..
        } if *value != 0
    )
}

fn is_local(ast: &Ast, a: A) -> Option<A> {
    matches!(
        ast.kind(a),
        Kind::Operand {
            ty: OperandType::LocalVariable,
            ..
        }
    )
    .then_some(a)
}

fn unwrap_bool_cond(ast: &Ast, c: A) -> Option<(A, bool)> {
    if let Some(v) = is_local(ast, c) {
        return Some((v, false));
    }
    if let Kind::Operation(o) = ast.kind(c)
        && control::inst_mask(o) == Inst::LogicalNot
        && o.sources.len() == 1
        && let Some(v) = is_local(ast, o.sources[0])
    {
        return Some((v, true));
    }
    None
}

fn cmp_local_zero(ast: &Ast, o: &OpData) -> Option<(A, bool)> {
    let inst = control::inst_mask(o);
    let vc_iter0 = match inst {
        Inst::CompareNotEqual => false,
        Inst::CompareEqual => true,
        _ => return None,
    };
    if (o.inst.0 & Inst::FP32) != 0 || (o.inst.0 & Inst::FP64) != 0 || o.sources.len() != 2 {
        return None;
    }
    let (s0, s1) = (o.sources[0], o.sources[1]);
    if let Some(v) = is_local(ast, s0).filter(|_| is_const(ast, s1, Some(0))) {
        return Some((v, vc_iter0));
    }
    if let Some(v) = is_local(ast, s1).filter(|_| is_const(ast, s0, Some(0))) {
        return Some((v, vc_iter0));
    }
    None
}

fn is_inc_by_one(ast: &Ast, o: &OpData, v_iter: A) -> bool {
    if control::inst_mask(o) != Inst::Add
        || (o.inst.0 & Inst::FP32) != 0
        || (o.inst.0 & Inst::FP64) != 0
        || o.sources.len() != 2
    {
        return false;
    }
    let (s0, s1) = (o.sources[0], o.sources[1]);
    (s0 == v_iter && is_const(ast, s1, Some(1))) || (s1 == v_iter && is_const(ast, s0, Some(1)))
}

fn is_int_cmp_of(o: &OpData, target: A) -> bool {
    let inst = control::inst_mask(o);
    let ok = matches!(
        inst,
        Inst::CompareGreaterOrEqual
            | Inst::CompareGreaterOrEqualU32
            | Inst::CompareGreater
            | Inst::CompareGreaterU32
            | Inst::CompareLessOrEqual
            | Inst::CompareLessOrEqualU32
            | Inst::CompareLess
            | Inst::CompareLessU32
            | Inst::CompareEqual
            | Inst::CompareNotEqual
    );
    ok && (o.inst.0 & Inst::FP32) == 0
        && (o.inst.0 & Inst::FP64) == 0
        && o.sources.contains(&target)
}

fn count_assigns_in(ast: &Ast, skip: &BTreeSet<A>, node: A, target: A) -> usize {
    if skip.contains(&node) {
        return 0;
    }
    match ast.kind(node) {
        Kind::Assign { dest, .. } => usize::from(*dest == target),
        Kind::Block(_) => ast
            .children(node)
            .into_iter()
            .map(|c| count_assigns_in(ast, skip, c, target))
            .sum(),
        _ => 0,
    }
}

fn has_loop_exit_or_continue(ast: &Ast, skip: &BTreeSet<A>, node: A) -> bool {
    if skip.contains(&node) {
        return false;
    }
    match ast.kind(node) {
        Kind::Operation(o) => {
            matches!(control::inst_mask(o), Inst::LoopBreak | Inst::LoopContinue)
        }
        Kind::Block(_) => ast
            .children(node)
            .into_iter()
            .any(|c| has_loop_exit_or_continue(ast, skip, c)),
        _ => false,
    }
}

/// Validates that `break_if` ends unconditionally in `LoopBreak` without any side effects other
/// than top-level local `Assign`s (`break_assigns`).
fn parse_break_if(ast: &Ast, skip: &BTreeSet<A>, break_if: A) -> Option<(A, Vec<A>)> {
    let Kind::Block(d) = ast.kind(break_if) else {
        return None;
    };
    if d.ty != BlockType::If {
        return None;
    }
    let cond = d.cond?;
    let (v_done, _) = unwrap_bool_cond(ast, cond)?;
    let ch = live_children(ast, skip, break_if);
    if ch.is_empty() {
        return None;
    }
    let last = ch[ch.len() - 1];
    let mut assigns = Vec::new();
    for &n in &ch[..ch.len() - 1] {
        let Kind::Assign { dest, src } = ast.kind(n) else {
            return None;
        };
        is_local(ast, *dest)?;
        if !matches!(ast.kind(*src), Kind::Operand { .. }) || *dest == v_done {
            return None;
        }
        assigns.push(n);
    }
    match ast.kind(last) {
        Kind::Operation(o) if control::inst_mask(o) == Inst::LoopBreak => Some((cond, assigns)),
        Kind::Block(fd) if fd.ty == BlockType::If => {
            let f_var = fd.cond.and_then(|c| is_local(ast, c))?;
            // Must be preceded by `f_var = Constant(1)` and contain only `LoopBreak`.
            let set_one = assigns.iter().rev().find_map(|&a| match ast.kind(a) {
                Kind::Assign { dest, src } if *dest == f_var => Some(is_nonzero_const(ast, *src)),
                _ => None,
            })?;
            if !set_one {
                return None;
            }
            let f_ch = live_children(ast, skip, last);
            if f_ch.len() == 1
                && let Kind::Operation(o) = ast.kind(f_ch[0])
                && control::inst_mask(o) == Inst::LoopBreak
            {
                Some((cond, assigns))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn find_plan(
    ast: &Ast,
    skip: &BTreeSet<A>,
    prev: &[A],
    loop_blk: A,
    cond: Option<A>,
) -> Option<PeelPlan> {
    let cond = cond?;
    if !is_nonzero_const(ast, cond) {
        return None;
    }
    let body = live_children(ast, skip, loop_blk);
    let if_idx = body.iter().position(|&n| match ast.kind(n) {
        Kind::Block(d) => d.ty == BlockType::If,
        _ => false,
    })?;
    if if_idx == 0 || if_idx + 2 >= body.len() {
        return None;
    }
    // No nested blocks in `body[..if_idx]`, and `if_idx + 1` must be `Else`.
    if body[..if_idx]
        .iter()
        .any(|&n| matches!(ast.kind(n), Kind::Block(_)))
    {
        return None;
    }
    let if_blk = body[if_idx];
    let else_blk = body[if_idx + 1];
    let (Kind::Block(if_d), Kind::Block(else_d)) = (ast.kind(if_blk), ast.kind(else_blk)) else {
        return None;
    };
    if else_d.ty != BlockType::Else {
        return None;
    }
    let (v_c, neg) = unwrap_bool_cond(ast, if_d.cond?)?;

    // Locate `v_c = (v_iter != 0)` (or `== 0`) inside `body[..if_idx]`.
    let mut cond_match = None;
    for (idx, &n) in body[..if_idx].iter().enumerate() {
        if let Kind::Assign { dest, src } = ast.kind(n)
            && *dest == v_c
        {
            if cond_match.is_some() {
                return None;
            }
            let Kind::Operation(o) = ast.kind(*src) else {
                return None;
            };
            let (v_iter, vc_iter0) = cmp_local_zero(ast, o)?;
            cond_match = Some((idx, v_iter, vc_iter0));
        }
    }
    let (cond_idx, v_iter, vc_iter0) = cond_match?;
    if count_assigns_in(ast, skip, loop_blk, v_c) != 1
        || count_assigns_in(ast, skip, loop_blk, v_iter) != 1
    {
        return None;
    }

    // Locate `v_iter = v_iv;` in `body[..cond_idx]`.
    let mut v_iv = None;
    for &n in &body[..cond_idx] {
        if let Kind::Assign { dest, src } = ast.kind(n)
            && *dest == v_iter
        {
            v_iv = is_local(ast, *src);
            break;
        }
    }
    let v_iv = v_iv?;

    // Check `v_iv = 0;` immediately before the loop without intervening blocks/calls.
    let mut iv_zero = false;
    for &p in prev.iter().rev() {
        if skip.contains(&p) {
            continue;
        }
        match ast.kind(p) {
            Kind::Block(_) => return None,
            Kind::Operation(o) if control::inst_mask(o) == Inst::Call => return None,
            Kind::Assign { dest, src } if *dest == v_iv => {
                if is_const(ast, *src, Some(0)) {
                    iv_zero = true;
                    break;
                }
                return None;
            }
            _ => {}
        }
    }
    if !iv_zero {
        return None;
    }

    let tail = &body[if_idx + 2..];
    if tail.len() < 2 || tail.len() > MAX_TAIL_STMTS {
        return None;
    }
    let break_if = tail[tail.len() - 1];
    let tail_before = &tail[..tail.len() - 1];
    let (break_cond, break_assigns) = parse_break_if(ast, skip, break_if)?;
    let (v_done, _) = unwrap_bool_cond(ast, break_cond)?;

    // Check back-edge induction in `tail_before` and absence of `v_iv` writes elsewhere.
    if count_assigns_in(ast, skip, if_blk, v_iv) != 0
        || count_assigns_in(ast, skip, else_blk, v_iv) != 0
    {
        return None;
    }
    let mut v_next = None;
    let mut iv_update_count = 0usize;
    let mut done_cmp = false;
    for &n in tail_before {
        if let Kind::Block(_) = ast.kind(n) {
            if count_assigns_in(ast, skip, n, v_iv) != 0 {
                return None;
            }
            continue;
        }
        if let Kind::Assign { dest, src } = ast.kind(n) {
            if *dest == v_iv {
                iv_update_count += 1;
                if let Kind::Operation(o) = ast.kind(*src)
                    && is_inc_by_one(ast, o, v_iter)
                {
                    v_next = Some(v_iv);
                } else if v_next.is_some_and(|vn| vn == *src) {
                    // `v_iv = v_next;`
                } else {
                    return None;
                }
            } else if let Kind::Operation(o) = ast.kind(*src)
                && is_inc_by_one(ast, o, v_iter)
                && is_local(ast, *dest).is_some()
            {
                if v_next.is_some() {
                    return None;
                }
                v_next = Some(*dest);
            } else if *dest == v_done {
                if let Kind::Operation(o) = ast.kind(*src)
                    && (is_int_cmp_of(o, v_iter)
                        || v_next.is_some_and(|vn| is_int_cmp_of(o, vn)))
                {
                    done_cmp = true;
                } else if let Kind::Operation(o) = ast.kind(*src)
                    && control::inst_mask(o) == Inst::LogicalNot
                    && o.sources.len() == 1
                    && let Some(inner) = is_local(ast, o.sources[0])
                    && tail_before.iter().any(|&t| {
                        matches!(ast.kind(t), Kind::Assign { dest: d, src: s }
                            if *d == inner && matches!(ast.kind(*s), Kind::Operation(co)
                                if is_int_cmp_of(co, v_iter) || v_next.is_some_and(|vn| is_int_cmp_of(co, vn))))
                    })
                {
                    done_cmp = true;
                }
            }
        }
    }
    if iv_update_count != 1 || v_next.is_none() || !done_cmp {
        return None;
    }

    let iter0_takes_if = vc_iter0 ^ neg;
    let (iter0_blk, rest_blk) = if iter0_takes_if {
        (if_blk, else_blk)
    } else {
        (else_blk, if_blk)
    };
    if body[..if_idx]
        .iter()
        .any(|&n| has_loop_exit_or_continue(ast, skip, n))
        || has_loop_exit_or_continue(ast, skip, iter0_blk)
        || tail_before
            .iter()
            .any(|&n| has_loop_exit_or_continue(ast, skip, n))
    {
        return None;
    }

    Some(PeelPlan {
        pre_before_cond: body[..cond_idx].to_vec(),
        v_c,
        vc_iter0,
        vc_rest: !vc_iter0,
        pre_after_cond: body[cond_idx + 1..if_idx].to_vec(),
        iter0_blk,
        rest_blk,
        tail_before: tail_before.to_vec(),
        break_if,
        break_cond,
        break_assigns,
    })
}
