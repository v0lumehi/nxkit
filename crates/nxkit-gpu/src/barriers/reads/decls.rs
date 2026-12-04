//! Cached per-stage texture declarations for `barriers::reads`.

use crate::fastmap::FastMap;
use crate::programs::{BindKind, Programs};

/// Texture slots declared by one translated shader stage (`BindKind::Tex`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageTexDecl {
    /// Declared `BindKind::Tex` register bitmask for slots `0..64`.
    pub(crate) slots_mask: u64,
    /// Declared `BindKind::Tex` registers `>= 64` (including `ubotex` slots at `SLOT_BASE + i`).
    pub(crate) high_slots: Box<[u32]>,
    /// True when the stage binds `tex_pool` (unbounded bindless reads; requires `PassPlan` fallback).
    pub(crate) binds_pool: bool,
    /// True when the stage declares any texture, image, image-words, or texture-pool binding.
    pub(crate) samples_textures: bool,
}

impl StageTexDecl {
    /// True when this shader stage declares a sampled texture binding at register `slot`.
    #[inline]
    pub(crate) fn has_slot(&self, slot: u32) -> bool {
        if slot < 64 {
            (self.slots_mask & (1u64 << slot)) != 0
        } else {
            self.high_slots.contains(&slot)
        }
    }

    pub(crate) fn from_binds(
        binds: &[crate::programs::Bind],
        binds_pool: bool,
        samples_textures: bool,
    ) -> Self {
        let (mut slots_mask, mut high) = (0u64, Vec::new());
        for b in binds {
            if b.kind != BindKind::Tex {
                continue;
            }
            if b.reg < 64 {
                slots_mask |= 1u64 << b.reg;
            } else if !high.contains(&b.reg) {
                high.push(b.reg);
            }
        }
        Self {
            slots_mask,
            high_slots: high.into_boxed_slice(),
            binds_pool,
            samples_textures,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum StageSlot {
    Absent,
    Failed,
    Decl(usize),
}

#[derive(Clone, Copy)]
pub(super) struct ComboTexInfo {
    pub(super) stages: [StageSlot; 4],
    pub(super) stage_mask: [u64; 4],
    pub(super) has_high_mask: u8,
    pub(super) use_plan_fallback: bool,
    pub(super) pre_frag_fallback: bool,
    pub(super) mesh_fallback: bool,
    pub(super) mesh_samples: bool,
    pub(super) any_frag_slots: bool,
    pub(super) any_pre_slots: bool,
}

/// Persistent per-program [`StageTexDecl`] arena (`index 0`: non-vertex, `index 1`: vertex).
#[derive(Default)]
pub(crate) struct TexDecls {
    by_key: [FastMap<String, Option<usize>>; 2],
    pub(super) arena: Vec<StageTexDecl>,
}

impl TexDecls {
    /// Drops cached declarations (for example after a shader hot swap).
    pub(crate) fn clear(&mut self) {
        self.by_key[0].clear();
        self.by_key[1].clear();
        self.arena.clear();
    }

    #[cfg(test)]
    pub(crate) fn insert_for_test(&mut self, vertex: bool, key: &str, decl: Option<StageTexDecl>) {
        let slot = decl.map(|d| {
            let idx = self.arena.len();
            self.arena.push(d);
            idx
        });
        self.by_key[usize::from(vertex)].insert(key.to_owned(), slot);
    }

    pub(super) fn lookup_or_load(
        &mut self,
        programs: &Programs,
        key: &str,
        vertex: bool,
    ) -> StageSlot {
        let vi = usize::from(vertex);
        if let Some(&opt) = self.by_key[vi].get(key) {
            return opt.map_or(StageSlot::Failed, StageSlot::Decl);
        }
        let loaded = programs.stage(key, vertex).ok().map(|p| {
            let p_tex_pool = p.binds.iter().any(|b| b.kind == BindKind::TexPool);
            StageTexDecl::from_binds(&p.binds, p_tex_pool, p.samples_textures)
        });
        let slot = loaded.map(|d| {
            let idx = self.arena.len();
            self.arena.push(d);
            idx
        });
        self.by_key[vi].insert(key.to_owned(), slot);
        slot.map_or(StageSlot::Failed, StageSlot::Decl)
    }
}
