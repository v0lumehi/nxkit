//! Fragment `.FTZ` denormal-flush elision under `-fmetal-math-mode=fast`.

use crate::ir::{Block, Inst, Ir, NodeId, OperandType};

fn src(ir: &Ir, n: NodeId, i: usize) -> Option<crate::ir::Opd> {
    ir.op(n).sources.get(i).copied().flatten()
}

/// Replaces `ConditionalSelect(CompareLess(Absolute(x), f32::MIN_POSITIVE), 0.0f, x)` with `Copy(x)`.
pub fn run_block(ir: &mut Ir, block: &Block) -> Result<(), String> {
    let min_pos_bits = f32::MIN_POSITIVE.to_bits();
    for &n in &block.ops {
        if !ir.is_op(n) || ir.op(n).inst != Inst::ConditionalSelect {
            continue;
        }
        let (Some(cond), Some(t_val), Some(f_val)) = (src(ir, n, 0), src(ir, n, 1), src(ir, n, 2))
        else {
            continue;
        };
        if ir.ty(t_val) != OperandType::Constant || ir.value(t_val) != 0 {
            continue;
        }
        let Some(cmp_id) = ir.asg_operation(cond) else {
            continue;
        };
        let cmp = ir.op(cmp_id);
        if cmp.inst != (Inst(Inst::FP32) | Inst::CompareLess) {
            continue;
        }
        let (Some(abs_opd), Some(min_opd)) = (src(ir, cmp_id, 0), src(ir, cmp_id, 1)) else {
            continue;
        };
        if ir.ty(min_opd) != OperandType::Constant || ir.as_float(min_opd).to_bits() != min_pos_bits
        {
            continue;
        }
        let Some(abs_id) = ir.asg_operation(abs_opd) else {
            continue;
        };
        let abs = ir.op(abs_id);
        if abs.inst != (Inst(Inst::FP32) | Inst::Absolute) || src(ir, abs_id, 0) != Some(f_val) {
            continue;
        }
        ir.turn_into_copy(n, f_val);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::StorageKind;

    #[test]
    fn elides_ftz_denormal_flush_and_keeps_other_selects() {
        let mut ir = Ir::default();
        let x = ir.local();
        let y = ir.local();
        let loc0 = ir.const_(0);
        let zero = ir.const_f(0.0);
        let min_pos = ir.const_f(f32::MIN_POSITIVE);
        let other_lim = ir.const_f(0.5);
        let abs_x = ir.local();
        let cmp = ir.local();
        let sel = ir.local();
        let cmp2 = ir.local();
        let sel2 = ir.local();

        let ld_x = ir.new_op(Inst::Load, StorageKind::Input, Some(x), &[loc0]);
        let ld_y = ir.new_op(Inst::Load, StorageKind::Input, Some(y), &[loc0]);
        let n_abs = ir.new_op(
            Inst(Inst::FP32) | Inst::Absolute,
            StorageKind::None,
            Some(abs_x),
            &[x],
        );
        let n_cmp = ir.new_op(
            Inst(Inst::FP32) | Inst::CompareLess,
            StorageKind::None,
            Some(cmp),
            &[abs_x, min_pos],
        );
        let n_sel = ir.new_op(
            Inst::ConditionalSelect,
            StorageKind::None,
            Some(sel),
            &[cmp, zero, x],
        );
        let n_cmp2 = ir.new_op(
            Inst(Inst::FP32) | Inst::CompareLess,
            StorageKind::None,
            Some(cmp2),
            &[abs_x, other_lim],
        );
        let n_sel2 = ir.new_op(
            Inst::ConditionalSelect,
            StorageKind::None,
            Some(sel2),
            &[cmp2, zero, y],
        );
        let blk = Block {
            ops: vec![ld_x, ld_y, n_abs, n_cmp, n_sel, n_cmp2, n_sel2],
            ..Block::default()
        };
        run_block(&mut ir, &blk).expect("ftz_elim");
        assert_eq!(ir.op(n_sel).inst, Inst::Copy);
        assert_eq!(ir.op(n_sel).sources[0], Some(x));
        assert_eq!(ir.op(n_sel2).inst, Inst::ConditionalSelect);
    }
}
