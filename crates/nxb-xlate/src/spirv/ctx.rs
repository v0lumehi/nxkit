//! Emitter context, block builder, operand evaluation, and type-casting helpers.

use super::consts::*;
use super::io::IoPlan;
use super::refl::{Options, Stage};
use super::resources::Resources;
use super::types::{agg_type_id, const_of_agg, lanes_of, null_of_agg, scalar_of};
use super::writer::{ModuleBuilder, SpvInst};
use crate::ir::OperandType;
use crate::ir::agg::AggType;
use crate::props::Props;
use crate::structured::StructInfo;
use crate::structured::ast::{A, Kind, OpData};
use std::collections::BTreeMap;

pub(super) type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug)]
pub(super) struct Val {
    pub id: u32,
    pub ty: AggType,
}

impl Val {
    pub(super) fn new(id: u32, ty: AggType) -> Self {
        Self { id, ty }
    }
}

/// Callback interface allowing instruction emitters to evaluate AST sub-expressions without creating module cycles.
pub(super) trait Eval {
    fn get(&mut self, ctx: &mut EmitCtx<'_>, ty: AggType, a: A) -> R<Val>;
    fn eval(&mut self, ctx: &mut EmitCtx<'_>, a: A) -> R<Val>;
    fn call(&mut self, ctx: &mut EmitCtx<'_>, o: &OpData) -> R<Option<Val>>;
}

pub(super) struct EmitCtx<'a> {
    pub(super) mb: &'a mut ModuleBuilder,
    pub(super) info: &'a StructInfo,
    pub(super) props: &'a Props,
    pub(super) res: &'a Resources,
    pub(super) io: &'a IoPlan,
    pub(super) stage: Stage,
    pub(super) options: &'a Options,
    pub(super) func_ids: Vec<u32>,
    pub(super) cur_func: usize,
    pub(super) local_vars: BTreeMap<A, (u32, AggType)>,
    pub(super) arg_vars: BTreeMap<i32, (u32, AggType)>,
    pub(super) entry_vars: Vec<SpvInst>,
    pub(super) cur_label: u32,
    pub(super) cur_insts: Vec<SpvInst>,
    pub(super) terminated: bool,
    pub(super) blocks: Vec<SpvInst>,
    pub(super) loop_stack: Vec<(u32, u32)>,
    pub(super) uses_discard: bool,
}

impl<'a> EmitCtx<'a> {
    pub(super) fn new(
        mb: &'a mut ModuleBuilder,
        info: &'a StructInfo,
        props: &'a Props,
        res: &'a Resources,
        io: &'a IoPlan,
        target: (Stage, &'a Options),
        func_ids: Vec<u32>,
    ) -> Self {
        let (stage, options) = target;
        Self {
            mb,
            info,
            props,
            res,
            io,
            stage,
            options,
            func_ids,
            cur_func: 0,
            local_vars: BTreeMap::new(),
            arg_vars: BTreeMap::new(),
            entry_vars: Vec::new(),
            cur_label: 0,
            cur_insts: Vec::new(),
            terminated: false,
            blocks: Vec::new(),
            loop_stack: Vec::new(),
            uses_discard: false,
        }
    }

    pub(super) fn emit_op(&mut self, op: u16, ret_ty: u32, args: &[u32]) -> u32 {
        let id = self.mb.fresh();
        let mut w = Vec::with_capacity(2 + args.len());
        w.push(ret_ty);
        w.push(id);
        w.extend_from_slice(args);
        self.cur_insts.push(SpvInst::new(op, w));
        id
    }

    pub(super) fn emit_void(&mut self, op: u16, args: &[u32]) {
        self.cur_insts.push(SpvInst::new(op, args.to_vec()));
    }

    pub(super) fn emit_glsl(&mut self, glsl_op: u32, ret_ty: u32, args: &[u32]) -> u32 {
        let ext = self.mb.glsl450();
        let id = self.mb.fresh();
        let mut w = Vec::with_capacity(4 + args.len());
        w.push(ret_ty);
        w.push(id);
        w.push(ext);
        w.push(glsl_op);
        w.extend_from_slice(args);
        self.cur_insts.push(SpvInst::new(OP_EXT_INST, w));
        id
    }

    pub(super) fn start_block(&mut self, label: u32) {
        self.cur_label = label;
        self.cur_insts.clear();
        self.terminated = false;
    }

    pub(super) fn flush_block(&mut self) {
        if self.cur_label == 0 {
            return;
        }
        self.blocks.push(SpvInst::new(OP_LABEL, vec![self.cur_label]));
        self.blocks.append(&mut self.cur_insts);
        self.cur_label = 0;
        self.terminated = true;
    }

    pub(super) fn end_block_branch(&mut self, target: u32) {
        if !self.terminated {
            self.emit_void(OP_BRANCH, &[target]);
            self.terminated = true;
        }
        self.flush_block();
    }

    pub(super) fn new_fn_var(&mut self, agg: AggType, init: bool) -> R<u32> {
        let ty = agg_type_id(self.mb, agg)?;
        let ptr_ty = self.mb.ty_ptr(SC_FUNCTION, ty);
        let id = self.mb.fresh();
        let mut w = vec![ptr_ty, id, SC_FUNCTION];
        if init {
            w.push(null_of_agg(self.mb, agg)?);
        }
        self.entry_vars.push(SpvInst::new(OP_VARIABLE, w));
        Ok(id)
    }

    pub(super) fn const_of(&self, a: A) -> Option<i32> {
        match self.info.ast.kind(a) {
            Kind::Operand {
                ty: OperandType::Constant,
                value,
                ..
            } => Some(*value),
            _ => None,
        }
    }

    pub(super) fn src(&self, o: &OpData, idx: usize) -> R<A> {
        o.sources
            .get(idx)
            .copied()
            .ok_or_else(|| "missing source".to_string())
    }

    pub(super) fn load_var(&mut self, ptr_id: u32, ty: AggType) -> R<u32> {
        let spv_ty = agg_type_id(self.mb, ty)?;
        Ok(self.emit_op(OP_LOAD, spv_ty, &[ptr_id]))
    }

    pub(super) fn cast_val(&mut self, v: Val, to: AggType) -> R<Val> {
        let (fs, ts) = (scalar_of(v.ty), scalar_of(to));
        let (fl, tl) = (lanes_of(v.ty), lanes_of(to));
        if fs == ts && fl == tl {
            return Ok(v);
        }
        if fl != tl {
            return Err(format!(
                "cannot bitcast {fl}-lane type to {tl}-lane type in SPIR-V"
            ));
        }
        let target_ty = agg_type_id(self.mb, to)?;
        if ts == AggType::BOOL {
            let as_s32 = if fs == AggType::FP32 {
                let s32_ty = agg_type_id(self.mb, AggType(AggType::S32.0 | (v.ty.0 & AggType::ELEMENT_COUNT_MASK)))?;
                self.emit_op(OP_BITCAST, s32_ty, &[v.id])
            } else {
                v.id
            };
            let zero = const_of_agg(
                self.mb,
                AggType(AggType::S32.0 | (v.ty.0 & AggType::ELEMENT_COUNT_MASK)),
                0,
            )?;
            let cmp = self.emit_op(OP_I_NOT_EQUAL, target_ty, &[as_s32, zero]);
            return Ok(Val::new(cmp, to));
        }
        if fs == AggType::BOOL {
            let int_agg = AggType(AggType::S32.0 | (to.0 & AggType::ELEMENT_COUNT_MASK));
            let int_ty = agg_type_id(self.mb, int_agg)?;
            let all_ones = const_of_agg(self.mb, int_agg, -1)?;
            let zero = const_of_agg(self.mb, int_agg, 0)?;
            let sel = self.emit_op(OP_SELECT, int_ty, &[v.id, all_ones, zero]);
            let id = if ts == AggType::FP32 {
                self.emit_op(OP_BITCAST, target_ty, &[sel])
            } else {
                sel
            };
            return Ok(Val::new(id, to));
        }
        let id = self.emit_op(OP_BITCAST, target_ty, &[v.id]);
        Ok(Val::new(id, to))
    }

    pub(super) fn eval_operand(&mut self, a: A) -> R<Option<Val>> {
        match self.info.ast.kind(a).clone() {
            Kind::Operand {
                ty,
                var_type: _,
                value,
            } => match ty {
                OperandType::Constant => {
                    let id = const_of_agg(self.mb, AggType::S32, value)?;
                    Ok(Some(Val::new(id, AggType::S32)))
                }
                OperandType::Undefined => {
                    let id = const_of_agg(self.mb, AggType::S32, 0)?;
                    Ok(Some(Val::new(id, AggType::S32)))
                }
                OperandType::LocalVariable => {
                    let &(ptr, vty) = self
                        .local_vars
                        .get(&a)
                        .ok_or("undeclared local variable")?;
                    let id = self.load_var(ptr, vty)?;
                    Ok(Some(Val::new(id, vty)))
                }
                OperandType::Argument => {
                    let &(ptr, aty) = self
                        .arg_vars
                        .get(&value)
                        .ok_or("undeclared function argument")?;
                    let id = self.load_var(ptr, aty)?;
                    Ok(Some(Val::new(id, aty)))
                }
                other => Err(format!("invalid operand type {other:?}")),
            },
            _ => Ok(None),
        }
    }

    pub(super) fn get_constant_typed(&mut self, ty: AggType, a: A) -> R<Option<Val>> {
        match self.info.ast.kind(a) {
            Kind::Operand {
                ty: OperandType::Constant,
                value,
                ..
            } => Ok(Some(Val::new(const_of_agg(self.mb, ty, *value)?, ty))),
            Kind::Operand {
                ty: OperandType::Undefined,
                ..
            } => Ok(Some(Val::new(const_of_agg(self.mb, ty, 0)?, ty))),
            _ => Ok(None),
        }
    }
}
