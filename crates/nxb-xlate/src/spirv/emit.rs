//! Structured AST to SPIR-V function and control-flow emission.

use super::consts::*;
use super::ctx::{EmitCtx, Eval, R, Val};
use super::inst_alu::emit_alu;
use super::inst_mem::{emit_memory, emit_subgroup_barrier};
use super::inst_tex::{emit_image, emit_texture};
use super::io::{build_io, emit_execution_modes, fill_reflection};
use super::refl::{Failure, Options, Reflection, Stage, Translated, key_hash};
use super::resources::build_resources;
use super::types::{agg_type_id, null_of_agg};
use super::writer::{ModuleBuilder, SpvInst};
use crate::front::msl_entry::Structured;
use crate::ir::agg::AggType;
use crate::ir::{Inst, IoVariable, OperandType};
use crate::structured::StructInfo;
use crate::structured::ast::{A, BlockType, Kind, OpData};
use crate::structured::walk::for_each_node;

struct Driver;

impl Eval for Driver {
    fn get(&mut self, ctx: &mut EmitCtx<'_>, ty: AggType, a: A) -> R<Val> {
        if let Some(c) = ctx.get_constant_typed(ty, a)? {
            return Ok(c);
        }
        let v = self.eval(ctx, a)?;
        ctx.cast_val(v, ty)
    }

    fn eval(&mut self, ctx: &mut EmitCtx<'_>, a: A) -> R<Val> {
        if let Some(v) = ctx.eval_operand(a)? {
            return Ok(v);
        }
        match ctx.info.ast.kind(a).clone() {
            Kind::Operation(o) => emit_op_node(ctx, self, &o)?
                .ok_or_else(|| "operation produced no value".to_string()),
            _ => Err("AST node is neither an operand nor an operation".into()),
        }
    }

    fn call(&mut self, ctx: &mut EmitCtx<'_>, o: &OpData) -> R<Option<Val>> {
        let id = ctx
            .const_of(ctx.src(o, 0)?)
            .ok_or("call without constant function id")?;
        let idx = usize::try_from(id).map_err(|_| "negative function id")?;
        let f = ctx
            .info
            .functions
            .get(idx)
            .ok_or("call to unknown function")?;
        let fn_id = ctx.func_ids[idx];
        let ret_agg = f.return_type;
        let in_len = f.in_arguments.len();
        let params: Vec<AggType> = f
            .in_arguments
            .iter()
            .chain(f.out_arguments.iter())
            .copied()
            .collect();

        let mut arg_ptrs = Vec::with_capacity(params.len());
        for (p_idx, &p_ty) in params.iter().enumerate() {
            let src_a = ctx.src(o, 1 + p_idx)?;
            if p_idx < in_len {
                let v = self.get(ctx, p_ty, src_a)?;
                let var = ctx.new_fn_var(p_ty, false)?;
                ctx.emit_void(OP_STORE, &[var, v.id]);
                arg_ptrs.push(var);
            } else {
                match ctx.info.ast.kind(src_a).clone() {
                    Kind::Operand {
                        ty: OperandType::LocalVariable,
                        ..
                    } => {
                        let &(ptr, _) = ctx
                            .local_vars
                            .get(&src_a)
                            .ok_or("undeclared out-arg local")?;
                        arg_ptrs.push(ptr);
                    }
                    Kind::Operand {
                        ty: OperandType::Argument,
                        value,
                        ..
                    } => {
                        let &(ptr, _) = ctx
                            .arg_vars
                            .get(&value)
                            .ok_or("undeclared out-arg parameter")?;
                        arg_ptrs.push(ptr);
                    }
                    _ => {
                        let var = ctx.new_fn_var(p_ty, true)?;
                        arg_ptrs.push(var);
                    }
                }
            }
        }

        let ret_spv = agg_type_id(ctx.mb, ret_agg)?;
        let mut call_args = Vec::with_capacity(1 + arg_ptrs.len());
        call_args.push(fn_id);
        call_args.extend(arg_ptrs);
        let res_id = ctx.emit_op(OP_FUNCTION_CALL, ret_spv, &call_args);
        if ret_agg == AggType::VOID {
            Ok(None)
        } else {
            Ok(Some(Val::new(res_id, ret_agg)))
        }
    }
}

fn emit_op_node(ctx: &mut EmitCtx<'_>, ev: &mut Driver, o: &OpData) -> R<Option<Val>> {
    let inst = Inst(o.inst.0 & Inst::MASK);
    if let Some(v) = emit_alu(ctx, ev, inst, o)? {
        return Ok(Some(v));
    }
    match inst {
        Inst::Load
        | Inst::Store
        | Inst::AtomicAdd
        | Inst::AtomicAnd
        | Inst::AtomicCompareAndSwap
        | Inst::AtomicMinS32
        | Inst::AtomicMinU32
        | Inst::AtomicMaxS32
        | Inst::AtomicMaxU32
        | Inst::AtomicOr
        | Inst::AtomicSwap
        | Inst::AtomicXor => emit_memory(ctx, ev, inst, o),
        Inst::Call => ev.call(ctx, o),
        Inst::Ballot
        | Inst::VoteAll
        | Inst::VoteAllEqual
        | Inst::VoteAny
        | Inst::Shuffle
        | Inst::ShuffleDown
        | Inst::ShuffleUp
        | Inst::ShuffleXor
        | Inst::SwizzleAdd
        | Inst::Barrier
        | Inst::SubgroupBarrier
        | Inst::GroupMemoryBarrier
        | Inst::MemoryBarrier => emit_subgroup_barrier(ctx, ev, inst, o),
        Inst::TextureSample | Inst::TextureQuerySamples | Inst::TextureQuerySize | Inst::Lod => {
            emit_texture(ctx, ev, inst, o)
        }
        Inst::ImageLoad | Inst::ImageStore | Inst::ImageAtomic => emit_image(ctx, ev, inst, o),
        Inst::Return
        | Inst::Discard
        | Inst::LoopBreak
        | Inst::LoopContinue
        | Inst::FSIBegin
        | Inst::FSIEnd
        | Inst::Comment => emit_control_op(ctx, ev, inst, o),
        Inst::EmitVertex | Inst::EndPrimitive => emit_geometry_op(ctx, inst),
        _ => Err(format!("unported: instruction {:x}", o.inst.0)),
    }
}

fn emit_geometry_op(ctx: &mut EmitCtx<'_>, inst: Inst) -> R<Option<Val>> {
    if ctx.stage != Stage::Geometry {
        return Err("unported: EmitVertex or EndPrimitive outside geometry shader".into());
    }
    let op = if inst == Inst::EmitVertex {
        OP_EMIT_VERTEX
    } else {
        OP_END_PRIMITIVE
    };
    ctx.emit_void(op, &[]);
    Ok(None)
}

fn emit_vertex_epilogue(ctx: &mut EmitCtx<'_>) -> R<()> {
    if ctx.stage != Stage::Vertex || (!ctx.options.flip_y && !ctx.options.remap_ndc_z) {
        return Ok(());
    }
    let Some(pos) = ctx.io.outputs.get(&(IoVariable::Position.0, 0)).cloned() else {
        return Ok(());
    };
    let f4_ty = agg_type_id(ctx.mb, AggType::FP32 | AggType::VECTOR4)?;
    let f1_ty = agg_type_id(ctx.mb, AggType::FP32)?;
    let ptr_f1 = ctx.mb.ty_ptr(SC_OUTPUT, f1_ty);
    if ctx.options.flip_y {
        let c1 = ctx.mb.const_u32(1);
        let py_ptr = ctx.emit_op(OP_ACCESS_CHAIN, ptr_f1, &[pos.var_id, c1]);
        let py = ctx.emit_op(OP_LOAD, f1_ty, &[py_ptr]);
        let neg = ctx.emit_op(OP_F_NEGATE, f1_ty, &[py]);
        ctx.emit_void(OP_STORE, &[py_ptr, neg]);
    }
    if ctx.options.remap_ndc_z {
        let c2 = ctx.mb.const_u32(2);
        let c3 = ctx.mb.const_u32(3);
        let pz_ptr = ctx.emit_op(OP_ACCESS_CHAIN, ptr_f1, &[pos.var_id, c2]);
        let pw_ptr = ctx.emit_op(OP_ACCESS_CHAIN, ptr_f1, &[pos.var_id, c3]);
        let pz = ctx.emit_op(OP_LOAD, f1_ty, &[pz_ptr]);
        let pw = ctx.emit_op(OP_LOAD, f1_ty, &[pw_ptr]);
        let half = ctx.mb.const_f32(0.5);
        let sum = ctx.emit_op(OP_F_ADD, f1_ty, &[pz, pw]);
        let remapped = ctx.emit_op(OP_F_MUL, f1_ty, &[sum, half]);
        ctx.emit_void(OP_STORE, &[pz_ptr, remapped]);
        let _ = f4_ty;
    }
    Ok(())
}

fn emit_return_default(ctx: &mut EmitCtx<'_>) -> R<()> {
    if ctx.cur_func == 0 {
        emit_vertex_epilogue(ctx)?;
        ctx.emit_void(OP_RETURN, &[]);
    } else {
        let ret = ctx.info.functions[ctx.cur_func].return_type;
        if ret == AggType::VOID {
            ctx.emit_void(OP_RETURN, &[]);
        } else {
            let z = null_of_agg(ctx.mb, ret)?;
            ctx.emit_void(OP_RETURN_VALUE, &[z]);
        }
    }
    ctx.terminated = true;
    Ok(())
}

fn emit_control_op(
    ctx: &mut EmitCtx<'_>,
    ev: &mut Driver,
    inst: Inst,
    o: &OpData,
) -> R<Option<Val>> {
    match inst {
        Inst::Return => {
            if let Some(a) = o.sources.first() {
                let ty = ctx.info.functions[ctx.cur_func].return_type;
                let v = ev.get(ctx, ty, *a)?;
                ctx.emit_void(OP_RETURN_VALUE, &[v.id]);
                ctx.terminated = true;
            } else {
                emit_return_default(ctx)?;
            }
        }
        Inst::Discard => {
            if ctx.stage != Stage::Fragment {
                return Err("unported: Discard outside fragment shader".into());
            }
            ctx.uses_discard = true;
            ctx.emit_void(OP_KILL, &[]);
            ctx.terminated = true;
        }
        Inst::LoopBreak => {
            let (merge_lbl, _) = ctx
                .loop_stack
                .last()
                .copied()
                .ok_or("LoopBreak outside loop")?;
            ctx.emit_void(OP_BRANCH, &[merge_lbl]);
            ctx.terminated = true;
        }
        Inst::LoopContinue => {
            let (_, cont_lbl) = ctx
                .loop_stack
                .last()
                .copied()
                .ok_or("LoopContinue outside loop")?;
            ctx.emit_void(OP_BRANCH, &[cont_lbl]);
            ctx.terminated = true;
        }
        Inst::FSIBegin | Inst::FSIEnd => {
            if ctx.stage != Stage::Fragment {
                return Err("unported: fragment shader interlock outside fragment stage".into());
            }
        }
        Inst::Comment => {}
        _ => return Err("unported control instruction".into()),
    }
    Ok(None)
}

fn emit_assign(ctx: &mut EmitCtx<'_>, ev: &mut Driver, dest: A, src: A) -> R<()> {
    let Kind::Operand {
        ty,
        var_type,
        value,
    } = ctx.info.ast.kind(dest).clone()
    else {
        return Err("assignment destination is not an operand".into());
    };
    let v = ev.get(ctx, var_type, src)?;
    let ptr = match ty {
        OperandType::LocalVariable => {
            ctx.local_vars
                .get(&dest)
                .ok_or("undeclared local variable")?
                .0
        }
        OperandType::Argument => ctx.arg_vars.get(&value).ok_or("undeclared argument")?.0,
        other => return Err(format!("invalid assignment destination {other:?}")),
    };
    ctx.emit_void(OP_STORE, &[ptr, v.id]);
    Ok(())
}

fn emit_if(
    ctx: &mut EmitCtx<'_>,
    ev: &mut Driver,
    then_b: A,
    cond: Option<A>,
    else_b: Option<A>,
) -> R<()> {
    let c = cond.ok_or("if block without condition")?;
    let cv = ev.get(ctx, AggType::BOOL, c)?;
    let then_lbl = ctx.mb.fresh();
    let else_lbl = else_b.map(|_| ctx.mb.fresh());
    let merge_lbl = ctx.mb.fresh();
    let false_target = else_lbl.unwrap_or(merge_lbl);
    ctx.emit_void(OP_SELECTION_MERGE, &[merge_lbl, 0]);
    ctx.emit_void(OP_BRANCH_CONDITIONAL, &[cv.id, then_lbl, false_target]);
    ctx.flush_block();

    ctx.start_block(then_lbl);
    emit_block(ctx, ev, then_b)?;
    let then_term = ctx.terminated;
    ctx.end_block_branch(merge_lbl);

    let else_term = if let (Some(eb), Some(el)) = (else_b, else_lbl) {
        ctx.start_block(el);
        emit_block(ctx, ev, eb)?;
        let t = ctx.terminated;
        ctx.end_block_branch(merge_lbl);
        t
    } else {
        false
    };

    ctx.start_block(merge_lbl);
    if then_term && else_term {
        ctx.emit_void(OP_UNREACHABLE, &[]);
        ctx.flush_block();
    }
    Ok(())
}

fn emit_do_while(ctx: &mut EmitCtx<'_>, ev: &mut Driver, body_b: A, cond: Option<A>) -> R<()> {
    let c = cond.ok_or("DoWhile block without condition")?;
    let header_lbl = ctx.mb.fresh();
    let body_lbl = ctx.mb.fresh();
    let cont_lbl = ctx.mb.fresh();
    let merge_lbl = ctx.mb.fresh();

    ctx.end_block_branch(header_lbl);

    ctx.start_block(header_lbl);
    ctx.emit_void(OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
    ctx.emit_void(OP_BRANCH, &[body_lbl]);
    ctx.flush_block();

    ctx.start_block(body_lbl);
    ctx.loop_stack.push((merge_lbl, cont_lbl));
    emit_block(ctx, ev, body_b)?;
    ctx.loop_stack.pop();
    ctx.end_block_branch(cont_lbl);

    ctx.start_block(cont_lbl);
    let cv = ev.get(ctx, AggType::BOOL, c)?;
    ctx.emit_void(OP_BRANCH_CONDITIONAL, &[cv.id, header_lbl, merge_lbl]);
    ctx.flush_block();

    ctx.start_block(merge_lbl);
    Ok(())
}

fn emit_block(ctx: &mut EmitCtx<'_>, ev: &mut Driver, b: A) -> R<()> {
    let list = ctx.info.ast.children(b);
    let mut k = 0;
    while k < list.len() {
        if ctx.terminated {
            break;
        }
        let n = list[k];
        k += 1;
        match ctx.info.ast.kind(n).clone() {
            Kind::Block(d) => match d.ty {
                BlockType::If => {
                    let has_else = list
                        .get(k)
                        .is_some_and(|e| ctx.info.ast.block_type(*e) == Some(BlockType::Else));
                    let else_b = has_else.then(|| list[k]);
                    k += usize::from(has_else);
                    emit_if(ctx, ev, n, d.cond, else_b)?;
                }
                BlockType::DoWhile => emit_do_while(ctx, ev, n, d.cond)?,
                other => return Err(format!("unported: block type {other:?}")),
            },
            Kind::Assign { dest, src } => emit_assign(ctx, ev, dest, src)?,
            Kind::Operation(o) => {
                emit_op_node(ctx, ev, &o)?;
            }
            Kind::Comment(_) | Kind::Operand { .. } => {}
        }
    }
    Ok(())
}

fn emit_function(ctx: &mut EmitCtx<'_>, ev: &mut Driver, idx: usize) -> R<()> {
    let f = ctx.info.functions[idx].clone();
    ctx.cur_func = idx;
    ctx.local_vars.clear();
    ctx.arg_vars.clear();
    ctx.entry_vars.clear();
    ctx.blocks.clear();

    let fn_id = ctx.func_ids[idx];
    let ret_ty = agg_type_id(ctx.mb, f.return_type)?;
    let mut param_ptr_tys = Vec::new();
    let mut param_aggs = Vec::new();
    if idx != 0 {
        for &t in f.in_arguments.iter().chain(f.out_arguments.iter()) {
            let elem = agg_type_id(ctx.mb, t)?;
            param_ptr_tys.push(ctx.mb.ty_ptr(SC_FUNCTION, elem));
            param_aggs.push(t);
        }
    }
    let fn_ty = ctx.mb.ty_fn(ret_ty, &param_ptr_tys);

    let mut fn_insts = vec![SpvInst::new(OP_FUNCTION, vec![ret_ty, fn_id, 0, fn_ty])];
    for (arg_idx, (&p_ptr, &p_agg)) in param_ptr_tys.iter().zip(param_aggs.iter()).enumerate() {
        let pid = ctx.mb.fresh();
        ctx.mb.name(pid, &format!("a{arg_idx}"));
        fn_insts.push(SpvInst::new(OP_FUNCTION_PARAMETER, vec![p_ptr, pid]));
        ctx.arg_vars.insert(arg_idx as i32, (pid, p_agg));
    }

    for &l in &f.locals {
        let Kind::Operand { var_type, .. } = ctx.info.ast.kind(l) else {
            return Err("local is not an operand".into());
        };
        let var_id = ctx.new_fn_var(*var_type, true)?;
        ctx.mb.name(var_id, &format!("v{}", l.0));
        ctx.local_vars.insert(l, (var_id, *var_type));
    }

    let entry_lbl = ctx.mb.fresh();
    ctx.start_block(entry_lbl);
    emit_block(ctx, ev, f.main_block)?;
    if !ctx.terminated {
        emit_return_default(ctx)?;
    }
    ctx.flush_block();

    // Insert local OpVariable Function instructions immediately after the entry OpLabel.
    if !ctx.blocks.is_empty() {
        let mut head = vec![ctx.blocks.remove(0)];
        head.append(&mut ctx.entry_vars);
        head.append(&mut ctx.blocks);
        fn_insts.extend(head);
    }
    fn_insts.push(SpvInst::new(OP_FUNCTION_END, vec![]));
    ctx.mb.push_fn_insts(&fn_insts);
    Ok(())
}

fn detect_stage(s: &Structured) -> R<(Stage, Option<[u32; 3]>)> {
    match s.job.stage.as_str() {
        "vs" => Ok((Stage::Vertex, None)),
        "ps" => Ok((Stage::Fragment, None)),
        "gs" => Ok((Stage::Geometry, None)),
        "cs" => {
            let l = &s.props.definitions.compute_local_size;
            let local_size = [
                u32::try_from(l[0]).unwrap_or(1).max(1),
                u32::try_from(l[1]).unwrap_or(1).max(1),
                u32::try_from(l[2]).unwrap_or(1).max(1),
            ];
            Ok((Stage::Compute, Some(local_size)))
        }
        other => Err(format!("unported: {other} stage in SPIR-V backend")),
    }
}

fn uses_subgroup_lane(info: &StructInfo) -> bool {
    let mut used = false;
    for_each_node(info, &mut |_, k| {
        if let Kind::Operation(o) = k {
            let inst = Inst(o.inst.0 & Inst::MASK);
            if inst == Inst::SwizzleAdd {
                used = true;
            }
        }
    });
    used
}

/// Emit a Vulkan 1.2 SPIR-V module and static reflection from a structured program.
pub(super) fn emit_module(s: &Structured, options: &Options) -> Result<Translated, Failure> {
    emit_module_inner(s, options).map_err(Failure::from_err)
}

fn emit_module_inner(s: &Structured, options: &Options) -> R<Translated> {
    if s.props.definitions.transform_feedback_enabled {
        return Err("unported: transform feedback in SPIR-V backend".into());
    }
    if s.info.functions.is_empty() {
        return Err("structured program has no entry function".into());
    }
    let (stage, local_size) = detect_stage(s)?;
    let entry_name = if options.entry_point.is_empty() {
        "main".to_string()
    } else {
        options.entry_point.clone()
    };

    let mut mb = ModuleBuilder::new();
    if stage == Stage::Geometry {
        mb.cap(CAP_GEOMETRY);
    }
    let res = build_resources(&mut mb, &s.info, &s.props, &s.program, &s.job.stage)?;
    let io = build_io(
        &mut mb,
        &s.info,
        &s.props,
        stage,
        uses_subgroup_lane(&s.info),
    )?;

    let func_ids: Vec<u32> = (0..s.info.functions.len()).map(|_| mb.fresh()).collect();
    let entry_fn_id = func_ids[0];
    mb.name(entry_fn_id, &entry_name);
    for (idx, &fid) in func_ids.iter().enumerate().skip(1) {
        mb.name(fid, &format!("fn{idx}"));
    }

    let mut iface = Vec::new();
    iface.extend_from_slice(&io.globals);
    iface.extend_from_slice(&res.globals);
    mb.entry_point(stage.execution_model(), entry_fn_id, &entry_name, &iface);
    emit_execution_modes(&mut mb, entry_fn_id, stage, &s.props, &io, local_size);

    let mut ctx = EmitCtx::new(
        &mut mb,
        &s.info,
        &s.props,
        &res,
        &io,
        (stage, options),
        func_ids,
    );
    let mut ev = Driver;
    for idx in 0..s.info.functions.len() {
        emit_function(&mut ctx, &mut ev, idx)?;
    }
    let uses_discard = ctx.uses_discard;

    let mut reflection = Reflection {
        bindings: res.bindings,
        push_constants: Vec::new(),
        ..Reflection::default()
    };
    fill_reflection(&mut reflection, &io, &s.props, local_size, uses_discard);

    let words = mb.finish();
    Ok(Translated {
        key: s.job.key.clone(),
        hash: key_hash(&s.job.key),
        stage,
        entry_point: entry_name,
        words,
        reflection,
    })
}
