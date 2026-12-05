//! Low-level SPIR-V 1.5 binary module builder with section ordering and type/constant deduplication.

use super::consts::*;
use std::collections::{BTreeMap, BTreeSet};

/// One encoded SPIR-V instruction (opcode + operand words).
#[derive(Clone, Debug)]
pub(super) struct SpvInst {
    pub(super) op: u16,
    pub(super) words: Vec<u32>,
}

impl SpvInst {
    pub(super) fn new(op: u16, words: Vec<u32>) -> Self {
        Self { op, words }
    }

    fn write_into(&self, out: &mut Vec<u32>) {
        let len = (self.words.len() + 1) as u32;
        out.push((len << 16) | u32::from(self.op));
        out.extend_from_slice(&self.words);
    }
}

/// Encode a UTF-8 string as NUL-terminated SPIR-V literal words.
pub(super) fn encode_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let total = bytes.len() + 1;
    let words = total.div_ceil(4);
    let mut out = vec![0u32; words];
    for (i, &b) in bytes.iter().enumerate() {
        out[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ImageKey {
    pub sampled_type: u32,
    pub dim: u32,
    pub depth: u32,
    pub arrayed: u32,
    pub ms: u32,
    pub sampled: u32,
    pub format: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ConstValKey {
    True,
    False,
    Scalar32(u32, u32), // (type_id, bits)
}

/// Accumulates all SPIR-V sections and assembles a valid binary module.
pub(super) struct ModuleBuilder {
    next_id: u32,
    capabilities: BTreeSet<u32>,
    ext_glsl_450: Option<u32>,
    entry_points: Vec<SpvInst>,
    execution_modes: Vec<SpvInst>,
    names: Vec<SpvInst>,
    decorations: Vec<SpvInst>,
    types_globals: Vec<SpvInst>,
    functions: Vec<SpvInst>,

    t_void: Option<u32>,
    t_bool: Option<u32>,
    t_int: BTreeMap<(u32, u32), u32>,
    t_float: BTreeMap<u32, u32>,
    t_vec: BTreeMap<(u32, u32), u32>,
    t_array: BTreeMap<(u32, u32), u32>,
    t_rt_array: BTreeMap<u32, u32>,
    t_image: BTreeMap<ImageKey, u32>,
    t_sampler: Option<u32>,
    t_sampled_image: BTreeMap<u32, u32>,
    t_ptr: BTreeMap<(u32, u32), u32>,
    t_fn: BTreeMap<(u32, Vec<u32>), u32>,
    consts: BTreeMap<ConstValKey, u32>,
    const_comp: BTreeMap<(u32, Vec<u32>), u32>,
    const_null: BTreeMap<u32, u32>,
    array_strides: BTreeSet<(u32, u32)>,
}

impl ModuleBuilder {
    pub(super) fn new() -> Self {
        Self {
            next_id: 1,
            capabilities: BTreeSet::from([CAP_SHADER]),
            ext_glsl_450: None,
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_globals: Vec::new(),
            functions: Vec::new(),
            t_void: None,
            t_bool: None,
            t_int: BTreeMap::new(),
            t_float: BTreeMap::new(),
            t_vec: BTreeMap::new(),
            t_array: BTreeMap::new(),
            t_rt_array: BTreeMap::new(),
            t_image: BTreeMap::new(),
            t_sampler: None,
            t_sampled_image: BTreeMap::new(),
            t_ptr: BTreeMap::new(),
            t_fn: BTreeMap::new(),
            consts: BTreeMap::new(),
            const_comp: BTreeMap::new(),
            const_null: BTreeMap::new(),
            array_strides: BTreeSet::new(),
        }
    }

    pub(super) fn fresh(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(super) fn cap(&mut self, c: u32) {
        self.capabilities.insert(c);
    }

    pub(super) fn glsl450(&mut self) -> u32 {
        if let Some(id) = self.ext_glsl_450 {
            return id;
        }
        let id = self.fresh();
        self.ext_glsl_450 = Some(id);
        id
    }

    pub(super) fn name(&mut self, id: u32, name: &str) {
        let mut w = vec![id];
        w.extend(encode_str(name));
        self.names.push(SpvInst::new(OP_NAME, w));
    }

    pub(super) fn member_name(&mut self, st: u32, member: u32, name: &str) {
        let mut w = vec![st, member];
        w.extend(encode_str(name));
        self.names.push(SpvInst::new(OP_MEMBER_NAME, w));
    }

    pub(super) fn decorate(&mut self, id: u32, dec: u32, args: &[u32]) {
        let mut w = vec![id, dec];
        w.extend_from_slice(args);
        self.decorations.push(SpvInst::new(OP_DECORATE, w));
    }

    pub(super) fn member_decorate(&mut self, st: u32, member: u32, dec: u32, args: &[u32]) {
        let mut w = vec![st, member, dec];
        w.extend_from_slice(args);
        self.decorations.push(SpvInst::new(OP_MEMBER_DECORATE, w));
    }

    pub(super) fn decorate_array_stride(&mut self, arr_ty: u32, stride: u32) {
        if self.array_strides.insert((arr_ty, stride)) {
            self.decorate(arr_ty, DEC_ARRAY_STRIDE, &[stride]);
        }
    }

    pub(super) fn entry_point(
        &mut self,
        exec_model: u32,
        func_id: u32,
        name: &str,
        interface: &[u32],
    ) {
        let mut w = vec![exec_model, func_id];
        w.extend(encode_str(name));
        w.extend_from_slice(interface);
        self.entry_points.push(SpvInst::new(OP_ENTRY_POINT, w));
    }

    pub(super) fn execution_mode(&mut self, func_id: u32, mode: u32, args: &[u32]) {
        let mut w = vec![func_id, mode];
        w.extend_from_slice(args);
        self.execution_modes
            .push(SpvInst::new(OP_EXECUTION_MODE, w));
    }

    pub(super) fn ty_void(&mut self) -> u32 {
        if let Some(id) = self.t_void {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_VOID, vec![id]));
        self.t_void = Some(id);
        id
    }

    pub(super) fn ty_bool(&mut self) -> u32 {
        if let Some(id) = self.t_bool {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_BOOL, vec![id]));
        self.t_bool = Some(id);
        id
    }

    pub(super) fn ty_int(&mut self, width: u32, signed: u32) -> u32 {
        if let Some(&id) = self.t_int.get(&(width, signed)) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_INT, vec![id, width, signed]));
        self.t_int.insert((width, signed), id);
        id
    }

    pub(super) fn ty_s32(&mut self) -> u32 {
        self.ty_int(32, 1)
    }

    pub(super) fn ty_u32(&mut self) -> u32 {
        self.ty_int(32, 0)
    }

    pub(super) fn ty_f32(&mut self) -> u32 {
        if let Some(&id) = self.t_float.get(&32) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_FLOAT, vec![id, 32]));
        self.t_float.insert(32, id);
        id
    }

    pub(super) fn ty_vec(&mut self, elem: u32, count: u32) -> u32 {
        if let Some(&id) = self.t_vec.get(&(elem, count)) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_VECTOR, vec![id, elem, count]));
        self.t_vec.insert((elem, count), id);
        id
    }

    pub(super) fn ty_array(&mut self, elem: u32, len: u32) -> u32 {
        let len_u = self.const_u32(len);
        if let Some(&id) = self.t_array.get(&(elem, len_u)) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_ARRAY, vec![id, elem, len_u]));
        self.t_array.insert((elem, len_u), id);
        id
    }

    pub(super) fn ty_rt_array(&mut self, elem: u32) -> u32 {
        if let Some(&id) = self.t_rt_array.get(&elem) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_RUNTIME_ARRAY, vec![id, elem]));
        self.t_rt_array.insert(elem, id);
        id
    }

    pub(super) fn ty_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.fresh();
        let mut w = vec![id];
        w.extend_from_slice(members);
        self.types_globals.push(SpvInst::new(OP_TYPE_STRUCT, w));
        id
    }

    pub(super) fn ty_image(&mut self, key: ImageKey) -> u32 {
        if let Some(&id) = self.t_image.get(&key) {
            return id;
        }
        let id = self.fresh();
        self.types_globals.push(SpvInst::new(
            OP_TYPE_IMAGE,
            vec![
                id,
                key.sampled_type,
                key.dim,
                key.depth,
                key.arrayed,
                key.ms,
                key.sampled,
                key.format,
            ],
        ));
        self.t_image.insert(key, id);
        id
    }

    pub(super) fn ty_sampler(&mut self) -> u32 {
        if let Some(id) = self.t_sampler {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_SAMPLER, vec![id]));
        self.t_sampler = Some(id);
        id
    }

    pub(super) fn ty_sampled_image(&mut self, img_ty: u32) -> u32 {
        if let Some(&id) = self.t_sampled_image.get(&img_ty) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_SAMPLED_IMAGE, vec![id, img_ty]));
        self.t_sampled_image.insert(img_ty, id);
        id
    }

    pub(super) fn ty_ptr(&mut self, sc: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.t_ptr.get(&(sc, pointee)) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_TYPE_POINTER, vec![id, sc, pointee]));
        self.t_ptr.insert((sc, pointee), id);
        id
    }

    pub(super) fn ty_fn(&mut self, ret: u32, params: &[u32]) -> u32 {
        let key = (ret, params.to_vec());
        if let Some(&id) = self.t_fn.get(&key) {
            return id;
        }
        let id = self.fresh();
        let mut w = vec![id, ret];
        w.extend_from_slice(params);
        self.types_globals.push(SpvInst::new(OP_TYPE_FUNCTION, w));
        self.t_fn.insert(key, id);
        id
    }

    pub(super) fn const_bool(&mut self, v: bool) -> u32 {
        let key = if v {
            ConstValKey::True
        } else {
            ConstValKey::False
        };
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let ty = self.ty_bool();
        let id = self.fresh();
        let op = if v {
            OP_CONSTANT_TRUE
        } else {
            OP_CONSTANT_FALSE
        };
        self.types_globals.push(SpvInst::new(op, vec![ty, id]));
        self.consts.insert(key, id);
        id
    }

    pub(super) fn const_s32(&mut self, v: i32) -> u32 {
        let ty = self.ty_s32();
        self.const_32(ty, v as u32)
    }

    pub(super) fn const_u32(&mut self, v: u32) -> u32 {
        let ty = self.ty_u32();
        self.const_32(ty, v)
    }

    pub(super) fn const_f32(&mut self, v: f32) -> u32 {
        let ty = self.ty_f32();
        self.const_32(ty, v.to_bits())
    }

    pub(super) fn const_32(&mut self, ty: u32, bits: u32) -> u32 {
        let key = ConstValKey::Scalar32(ty, bits);
        if let Some(&id) = self.consts.get(&key) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_CONSTANT, vec![ty, id, bits]));
        self.consts.insert(key, id);
        id
    }

    pub(super) fn const_composite(&mut self, ty: u32, constituents: &[u32]) -> u32 {
        let key = (ty, constituents.to_vec());
        if let Some(&id) = self.const_comp.get(&key) {
            return id;
        }
        let id = self.fresh();
        let mut w = vec![ty, id];
        w.extend_from_slice(constituents);
        self.types_globals
            .push(SpvInst::new(OP_CONSTANT_COMPOSITE, w));
        self.const_comp.insert(key, id);
        id
    }

    pub(super) fn const_null(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.const_null.get(&ty) {
            return id;
        }
        let id = self.fresh();
        self.types_globals
            .push(SpvInst::new(OP_CONSTANT_NULL, vec![ty, id]));
        self.const_null.insert(ty, id);
        id
    }

    pub(super) fn global_var(&mut self, ptr_ty: u32, sc: u32, init: Option<u32>) -> u32 {
        let id = self.fresh();
        let mut w = vec![ptr_ty, id, sc];
        if let Some(i) = init {
            w.push(i);
        }
        self.types_globals.push(SpvInst::new(OP_VARIABLE, w));
        id
    }

    pub(super) fn push_fn_insts(&mut self, insts: &[SpvInst]) {
        self.functions.extend_from_slice(insts);
    }

    /// Assemble all SPIR-V sections into the final word stream.
    pub(super) fn finish(self) -> Vec<u32> {
        let mut out = vec![MAGIC, VERSION_1_5, GENERATOR_ID, self.next_id, 0];
        for c in &self.capabilities {
            SpvInst::new(OP_CAPABILITY, vec![*c]).write_into(&mut out);
        }
        if let Some(id) = self.ext_glsl_450 {
            let mut w = vec![id];
            w.extend(encode_str(GLSL_STD_450));
            SpvInst::new(OP_EXT_INST_IMPORT, w).write_into(&mut out);
        }
        SpvInst::new(OP_MEMORY_MODEL, vec![ADDR_LOGICAL, MEM_GLSL450]).write_into(&mut out);
        for i in &self.entry_points {
            i.write_into(&mut out);
        }
        for i in &self.execution_modes {
            i.write_into(&mut out);
        }
        for i in &self.names {
            i.write_into(&mut out);
        }
        for i in &self.decorations {
            i.write_into(&mut out);
        }
        for i in &self.types_globals {
            i.write_into(&mut out);
        }
        for i in &self.functions {
            i.write_into(&mut out);
        }
        out
    }
}
