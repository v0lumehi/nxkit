//! Cached per-stage texture declarations for `barriers::reads`.

use nxkit_metal::TextureKind;

use crate::fastmap::FastMap;
use crate::programs::{BindKind, Programs};

/// Bitmask covering every [`TextureKind`] for unbounded/unknown `tex_pool` fallbacks.
pub(crate) const POOL_KIND_ALL: u8 = 0x1f;

/// Bitmask bit for one [`TextureKind`].
#[inline]
pub(crate) const fn texture_kind_bit(kind: TextureKind) -> u8 {
    match kind {
        TextureKind::D2 => 1 << 0,
        TextureKind::D2Array => 1 << 1,
        TextureKind::D3 => 1 << 2,
        TextureKind::Cube => 1 << 3,
        TextureKind::CubeArray => 1 << 4,
    }
}

/// Bitmask of backing `TextureKind`s a `tex_pool` element declaration can alias (`describe.rs:83` backs cubes as `D2Array`).
#[inline]
fn pool_kind_bits(dim: Option<TextureKind>) -> u8 {
    match dim {
        None => POOL_KIND_ALL,
        Some(k @ (TextureKind::Cube | TextureKind::CubeArray)) => {
            texture_kind_bit(k) | texture_kind_bit(TextureKind::D2Array)
        }
        Some(k) => texture_kind_bit(k),
    }
}

pub(super) fn build_combo(
    cache: &mut TexDecls,
    programs: &Programs,
    idx_map: &mut FastMap<(usize, bool), StageSlot>,
    prg: &crate::detail::ProgramRef,
) -> ComboTexInfo {
    let mut decl_slot = |key: Option<&str>, vertex: bool| -> StageSlot {
        let Some(k) = key.filter(|k| !k.is_empty()) else {
            return StageSlot::Absent;
        };
        let ptr = k.as_ptr() as usize;
        if let Some(&slot) = idx_map.get(&(ptr, vertex)) {
            return slot;
        }
        let slot = cache.lookup_or_load(programs, k, vertex);
        idx_map.insert((ptr, vertex), slot);
        slot
    };
    let stages = [
        decl_slot(Some(&prg.vertex), true),
        decl_slot(prg.fragment.as_deref(), false),
        decl_slot(prg.task.as_deref(), false),
        decl_slot(prg.mesh.as_deref(), false),
    ];
    let mut info = ComboTexInfo {
        stages,
        stage_mask: [0; 4],
        has_high_mask: 0,
        use_plan_fallback: false,
        pre_frag_fallback: false,
        mesh_fallback: false,
        frag_pool_kinds: 0,
        pre_frag_pool_kinds: 0,
        mesh_pool_kinds: 0,
        mesh_samples: false,
        any_frag_slots: false,
        any_pre_slots: false,
    };
    for (si, s) in stages.iter().enumerate() {
        let (is_vs, is_mesh) = (si == 0, si >= 2);
        let is_pre = is_vs || is_mesh;
        match *s {
            StageSlot::Absent => {}
            StageSlot::Failed => {
                info.use_plan_fallback = true;
                if is_vs {
                    info.pre_frag_fallback = true;
                    info.pre_frag_pool_kinds |= POOL_KIND_ALL;
                } else if is_mesh {
                    info.mesh_fallback = true;
                    info.mesh_pool_kinds |= POOL_KIND_ALL;
                    info.mesh_samples = true;
                } else {
                    info.frag_pool_kinds |= POOL_KIND_ALL;
                }
            }
            StageSlot::Decl(i) => {
                let decl = &cache.arena[i];
                info.stage_mask[si] = decl.slots_mask;
                if !decl.high_slots.is_empty() {
                    info.has_high_mask |= 1u8 << si;
                }
                if decl.binds_pool {
                    info.use_plan_fallback = true;
                    let pk = if decl.pool_kinds == 0 {
                        POOL_KIND_ALL
                    } else {
                        decl.pool_kinds
                    };
                    if is_vs {
                        info.pre_frag_fallback = true;
                        info.pre_frag_pool_kinds |= pk;
                    } else if is_mesh {
                        info.mesh_fallback = true;
                        info.mesh_pool_kinds |= pk;
                        info.mesh_samples = true;
                    } else {
                        info.frag_pool_kinds |= pk;
                    }
                }
                info.mesh_samples |= is_mesh && decl.samples_textures;
                if decl.slots_mask != 0 || !decl.high_slots.is_empty() {
                    if is_pre {
                        info.any_pre_slots = true;
                    } else {
                        info.any_frag_slots = true;
                    }
                }
            }
        }
    }
    info
}

/// Texture slots declared by one translated shader stage (`BindKind::Tex`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageTexDecl {
    /// Declared `BindKind::Tex` register bitmask for slots `0..64`.
    pub(crate) slots_mask: u64,
    /// Declared `BindKind::Tex` registers `>= 64` (including `ubotex` slots at `SLOT_BASE + i`).
    pub(crate) high_slots: Box<[u32]>,
    /// True when the stage binds `tex_pool` (unbounded bindless reads; requires `PassPlan` fallback).
    pub(crate) binds_pool: bool,
    /// Backing `TextureKind` bitmask readable through this stage's `tex_pool` bindings (`POOL_KIND_ALL` if unknown).
    pub(crate) pool_kinds: u8,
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
        let (mut slots_mask, mut high, mut pool_kinds) = (0u64, Vec::new(), 0u8);
        for b in binds {
            match b.kind {
                BindKind::Tex => {
                    if b.reg < 64 {
                        slots_mask |= 1u64 << b.reg;
                    } else if !high.contains(&b.reg) {
                        high.push(b.reg);
                    }
                }
                BindKind::TexPool => pool_kinds |= pool_kind_bits(b.dim),
                _ => {}
            }
        }
        if binds_pool && pool_kinds == 0 {
            pool_kinds = POOL_KIND_ALL;
        }
        Self {
            slots_mask,
            high_slots: high.into_boxed_slice(),
            binds_pool,
            pool_kinds,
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
    pub(super) frag_pool_kinds: u8,
    pub(super) pre_frag_pool_kinds: u8,
    pub(super) mesh_pool_kinds: u8,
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
