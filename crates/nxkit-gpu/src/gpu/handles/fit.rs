//! Per-shader texture view kind fitting (`Gpu::fit_handles`).

use super::*;

#[derive(Clone, Copy)]
struct ComboViews {
    stages: [Option<usize>; 4],
    stage_decl_mask: [u64; 4],
    stage_has_high_decl: [bool; 4],
    stage_non_d2_mask: [u32; 4],
    stage_has_high_non_d2: [bool; 4],
    non_empty: bool,
    any_decl_non_d2: bool,
    only_frag: bool,
}

type SeenTexKey = (usize, (usize, usize, usize, usize), u32);

/// Reusable per-frame scratch collections for [`Gpu::fit_handles`].
pub(in crate::gpu) struct FitScratch {
    needed: Vec<(u64, nxkit_metal::TextureKind)>,
    decl_arena: Vec<DeclViews>,
    decl_by_key: [FastMap<String, usize>; 2],
    decl_idx: FastMap<(usize, bool), usize>,
    combo_cache: FastMap<(usize, usize, usize, usize), ComboViews>,
    quick_fit: Box<[(u64, nxkit_metal::TextureKind, u32); 4096]>,
    seen_draws: Box<[(usize, u32); 1024]>,
    seen_tex: Box<[SeenTexKey; 256]>,
    epoch: u32,
}

impl Default for FitScratch {
    fn default() -> Self {
        Self {
            needed: Vec::new(),
            decl_arena: Vec::new(),
            decl_by_key: [FastMap::default(), FastMap::default()],
            decl_idx: FastMap::default(),
            combo_cache: FastMap::default(),
            quick_fit: Box::new([(0, nxkit_metal::TextureKind::D2, 0); 4096]),
            seen_draws: Box::new([(0, 0); 1024]),
            seen_tex: Box::new([(0, (0, 0, 0, 0), 0); 256]),
            epoch: 0,
        }
    }
}

fn intern_stage(
    fit_decl: &mut [FastMap<String, DeclViews>; 2],
    programs: &crate::programs::Programs,
    decl_idx: &mut FastMap<(usize, bool), usize>,
    decl_by_key: &mut [FastMap<String, usize>; 2],
    decl_arena: &mut Vec<DeclViews>,
    key: Option<&Arc<str>>,
    vertex: bool,
) -> Option<usize> {
    let k = key.filter(|k| !k.is_empty())?;
    let p = Arc::as_ptr(k).cast::<u8>() as usize;
    if let Some(&idx) = decl_idx.get(&(p, vertex)) {
        return Some(idx);
    }
    let vi = usize::from(vertex);
    let idx = if let Some(&idx) = decl_by_key[vi].get(k.as_ref()) {
        idx
    } else {
        let idx = decl_arena.len();
        decl_arena.push(declared_views(fit_decl, programs, k, vertex));
        decl_by_key[vi].insert(k.as_ref().to_owned(), idx);
        idx
    };
    decl_idx.insert((p, vertex), idx);
    Some(idx)
}

impl Gpu {
    /// Scans shaders in the frame to collect handle/kind mismatches that need explicit views (`apply_fits`).
    pub(in crate::gpu) fn scan_fits(
        fit_decl: &mut [FastMap<String, DeclViews>; 2],
        fs: &mut FitScratch,
        programs: &crate::programs::Programs,
        detail: &FrameDetail,
        handles: &Handles,
    ) {
        fs.needed.clear();
        if fit_decl[0].is_empty() && fit_decl[1].is_empty() && !fs.decl_arena.is_empty() {
            fs.decl_arena.clear();
            fs.decl_by_key[0].clear();
            fs.decl_by_key[1].clear();
        }
        fs.decl_idx.clear();
        fs.combo_cache.clear();
        fs.epoch = fs.epoch.wrapping_add(1);
        if fs.epoch == 0 {
            fs.quick_fit.fill((0, nxkit_metal::TextureKind::D2, 0));
            fs.seen_draws.fill((0, 0));
            fs.seen_tex.fill((0, (0, 0, 0, 0), 0));
            fs.epoch = 1;
        }
        let fit_gen = fs.epoch;
        let needed = &mut fs.needed;
        let decl_arena = &mut fs.decl_arena;
        let decl_by_key = &mut fs.decl_by_key;
        let decl_idx = &mut fs.decl_idx;
        let combo_cache = &mut fs.combo_cache;
        let quick_fit = &mut *fs.quick_fit;
        let seen_draws = &mut *fs.seen_draws;
        let seen_tex = &mut *fs.seen_tex;
        let note_pair =
            |h: u64,
             k: nxkit_metal::TextureKind,
             quick: &mut [(u64, nxkit_metal::TextureKind, u32); 4096],
             needed: &mut Vec<(u64, nxkit_metal::TextureKind)>| {
                if h == 0 {
                    return;
                }
                let slot = (((h ^ (k as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 52) as usize;
                let cur = (h, k, fit_gen);
                if quick[slot] == cur {
                    return;
                }
                quick[slot] = cur;
                if handles.map.get(&h).is_some_and(|r| r.kind != k) && !needed.contains(&(h, k)) {
                    needed.push((h, k));
                }
            };
        let key_ptr = |k: Option<&Arc<str>>| {
            k.filter(|k| !k.is_empty())
                .map_or(0, |k| Arc::as_ptr(k).cast::<u8>() as usize)
        };
        let non_d2_empty = handles.non_d2.is_empty();
        let mut prev_ptr = 0usize;
        let mut prev_tex: (usize, usize, (usize, usize, usize, usize)) = (0, 0, (0, 0, 0, 0));
        let mut last_combo: ((usize, usize, usize, usize), ComboViews) = (
            (usize::MAX, 0, 0, 0),
            ComboViews {
                stages: [None; 4],
                stage_decl_mask: [0; 4],
                stage_has_high_decl: [false; 4],
                stage_non_d2_mask: [0; 4],
                stage_has_high_non_d2: [false; 4],
                non_empty: false,
                any_decl_non_d2: false,
                only_frag: false,
            },
        );
        for d in &detail.draws {
            let ptr = Arc::as_ptr(d) as usize;
            if ptr == prev_ptr || d.textures.is_empty() {
                continue;
            }
            prev_ptr = ptr;
            let dslot = ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54;
            if seen_draws[dslot] == (ptr, fit_gen) {
                continue;
            }
            seen_draws[dslot] = (ptr, fit_gen);
            let combo = (
                key_ptr(Some(&d.program.vertex)),
                key_ptr(d.program.fragment.as_ref()),
                key_ptr(d.program.task.as_ref()),
                key_ptr(d.program.mesh.as_ref()),
            );
            let cv = if combo == last_combo.0 {
                last_combo.1
            } else {
                let cv = if let Some(&cached) = combo_cache.get(&combo) {
                    cached
                } else {
                    let stages = [
                        intern_stage(
                            fit_decl,
                            programs,
                            decl_idx,
                            decl_by_key,
                            decl_arena,
                            Some(&d.program.vertex),
                            true,
                        ),
                        intern_stage(
                            fit_decl,
                            programs,
                            decl_idx,
                            decl_by_key,
                            decl_arena,
                            d.program.fragment.as_ref(),
                            false,
                        ),
                        intern_stage(
                            fit_decl,
                            programs,
                            decl_idx,
                            decl_by_key,
                            decl_arena,
                            d.program.task.as_ref(),
                            false,
                        ),
                        intern_stage(
                            fit_decl,
                            programs,
                            decl_idx,
                            decl_by_key,
                            decl_arena,
                            d.program.mesh.as_ref(),
                            false,
                        ),
                    ];
                    let mut stage_decl_mask = [0u64; 4];
                    let mut stage_has_high_decl = [false; 4];
                    let mut stage_non_d2_mask = [0u32; 4];
                    let mut stage_has_high_non_d2 = [false; 4];
                    let mut non_empty = false;
                    let mut any_decl_non_d2 = false;
                    let mut has_non_frag = false;
                    for (si, idx) in stages.into_iter().enumerate() {
                        if let Some(i) = idx {
                            let v = &decl_arena[i];
                            let ne = !v.is_empty();
                            non_empty |= ne;
                            if ne && si != 1 {
                                has_non_frag = true;
                            }
                            any_decl_non_d2 |= v.has_non_d2;
                            stage_decl_mask[si] = v.decl_mask;
                            stage_has_high_decl[si] = v.has_high_decl;
                            stage_non_d2_mask[si] = v.non_d2_mask;
                            stage_has_high_non_d2[si] = v.has_high_non_d2;
                        }
                    }
                    let cv = ComboViews {
                        stages,
                        stage_decl_mask,
                        stage_has_high_decl,
                        stage_non_d2_mask,
                        stage_has_high_non_d2,
                        non_empty,
                        any_decl_non_d2,
                        only_frag: non_empty && !has_non_frag,
                    };
                    combo_cache.insert(combo, cv);
                    cv
                };
                last_combo = (combo, cv);
                cv
            };
            if !cv.non_empty || (non_d2_empty && !cv.any_decl_non_d2) {
                continue;
            }
            let tex_id = if d.tex_gen != 0 {
                d.tex_gen as usize
            } else {
                d.textures.as_ptr() as usize
            };
            let tex_slice = (tex_id, d.textures.len(), combo);
            if tex_slice == prev_tex {
                continue;
            }
            prev_tex = tex_slice;
            let tslot = (tex_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) & 255;
            if seen_tex[tslot] == (tex_id, combo, fit_gen) {
                continue;
            }
            seen_tex[tslot] = (tex_id, combo, fit_gen);
            let binds = if cv.only_frag && usize::from(d.frag_tex_start) <= d.textures.len() {
                &d.textures[usize::from(d.frag_tex_start)..]
            } else {
                &d.textures[..]
            };
            if !cv.any_decl_non_d2 {
                for t in binds {
                    if t.handle == 0 {
                        continue;
                    }
                    let si = match t.stage {
                        crate::detail::Stage::Vertex => 0,
                        crate::detail::Stage::Fragment => 1,
                        crate::detail::Stage::Task => 2,
                        crate::detail::Stage::Mesh => 3,
                        _ => continue,
                    };
                    let declared = if t.slot < 64 {
                        (cv.stage_decl_mask[si] & (1u64 << t.slot)) != 0
                    } else {
                        cv.stage_has_high_decl[si]
                    };
                    if !declared || !handles.maybe_non_d2(t.handle) {
                        continue;
                    }
                    let Some(idx) = cv.stages[si] else { continue };
                    if let Some(k) = decl_arena[idx].kind(t.slot) {
                        note_pair(t.handle, k, quick_fit, needed);
                    }
                }
            } else {
                for t in binds {
                    if t.handle == 0 {
                        continue;
                    }
                    let si = match t.stage {
                        crate::detail::Stage::Vertex => 0,
                        crate::detail::Stage::Fragment => 1,
                        crate::detail::Stage::Task => 2,
                        crate::detail::Stage::Mesh => 3,
                        _ => continue,
                    };
                    let declared = if t.slot < 64 {
                        (cv.stage_decl_mask[si] & (1u64 << t.slot)) != 0
                    } else {
                        cv.stage_has_high_decl[si]
                    };
                    if !declared {
                        continue;
                    }
                    let Some(idx) = cv.stages[si] else { continue };
                    let slot_non_d2 = if t.slot < 32 {
                        (cv.stage_non_d2_mask[si] & (1u32 << t.slot)) != 0
                    } else {
                        cv.stage_has_high_non_d2[si]
                    };
                    if !slot_non_d2 && (non_d2_empty || !handles.maybe_non_d2(t.handle)) {
                        continue;
                    }
                    if let Some(k) = decl_arena[idx].kind(t.slot) {
                        note_pair(t.handle, k, quick_fit, needed);
                    }
                }
            }
        }
        let mut last_cs: (usize, Option<DeclViews>) = (0, None);
        for d in &detail.dispatches {
            if d.textures.is_empty() || d.program.is_empty() {
                continue;
            }
            let ptr = d.program.as_ptr() as usize;
            let views = if last_cs.0 == ptr
                && let Some(v) = &last_cs.1
            {
                v
            } else {
                let v = declared_views(fit_decl, programs, &d.program, false);
                last_cs.0 = ptr;
                &*last_cs.1.insert(v)
            };
            if views.is_empty() || (handles.non_d2.is_empty() && !views.has_non_d2) {
                continue;
            }
            for t in &d.textures {
                if t.stage == crate::detail::Stage::Compute
                    && (views.has_non_d2 || handles.maybe_non_d2(t.handle))
                    && let Some(k) = views.kind(t.slot)
                {
                    note_pair(t.handle, k, quick_fit, needed);
                }
            }
        }
    }

    /// Materializes any mismatched-kind views collected by [`Self::scan_fits`].
    pub(in crate::gpu) fn apply_fits(
        &mut self,
        view: &dyn EncodeView,
        textures: &FastMap<TexId, Res>,
        handles: &mut Handles,
        stats: &mut EncodeStats,
    ) {
        let mut needed_list = std::mem::take(&mut self.fit_scratch.needed);
        for &(h, k) in &needed_list {
            let Ok((slot, _)) = view.resolve(h) else {
                continue;
            };
            let Some(res) = textures.get(&slot.texture) else {
                continue;
            };
            if let Ok(t) = self
                .store
                .view_as(slot.texture, res, &slot.header, Some(k), stats)
            {
                static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if crate::diag("fit") && crate::diag::first(&SHOWN, 300) {
                    eprintln!(
                        "DIAG fit handle {h:#x} {:?} {:?} -> {k:?}",
                        slot.texture,
                        handles.map.get(&h).map(|r| r.kind)
                    );
                }
                handles.insert_fit(h, k, t.gpu_resource_id());
                handles.keep.push(t);
            }
        }
        needed_list.clear();
        self.fit_scratch.needed = needed_list;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindless::Resolved;
    use crate::detail::{DrawArgs, ProgramRef, Stage, TextureBind};
    use crate::programs::Programs;

    #[test]
    fn scan_fits_slices_only_frag_reuses_tex_gen_and_filters_decl_mask() {
        let Ok(ctx) = nxkit_metal::Context::system_default() else {
            return;
        };
        let programs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
        let make_decl = |pairs: &[(u32, nxkit_metal::TextureKind)]| -> DeclViews {
            let mut by_slot = [None; 32];
            let mut decl_mask = 0u64;
            let mut has_high_decl = false;
            let mut has_non_d2 = false;
            let mut non_d2_mask = 0u32;
            let mut has_high_non_d2 = false;
            for &(reg, k) in pairs {
                if reg < 64 {
                    decl_mask |= 1u64 << reg;
                } else {
                    has_high_decl = true;
                }
                if let Some(s) = by_slot.get_mut(reg as usize) {
                    *s = Some(k);
                }
                if k != nxkit_metal::TextureKind::D2 {
                    has_non_d2 = true;
                    if reg < 32 {
                        non_d2_mask |= 1u32 << reg;
                    } else {
                        has_high_non_d2 = true;
                    }
                }
            }
            Arc::new(crate::gpu::uses::DeclViewsData {
                pairs: pairs.to_vec().into_boxed_slice(),
                by_slot,
                decl_mask,
                has_high_decl,
                has_non_d2,
                non_d2_mask,
                has_high_non_d2,
            })
        };
        let mut fit_decl = [FastMap::default(), FastMap::default()];
        fit_decl[1].insert("vs_empty".to_owned(), make_decl(&[]));
        fit_decl[1].insert(
            "vs_cube".to_owned(),
            make_decl(&[(0, nxkit_metal::TextureKind::Cube)]),
        );
        fit_decl[0].insert(
            "fs".to_owned(),
            make_decl(&[(2, nxkit_metal::TextureKind::Cube)]),
        );

        let mut handles = Handles::default();
        let res = Resolved {
            texture: 1,
            kind: nxkit_metal::TextureKind::D2,
            tex_id: Some(nxkit_nvn::resource::TexId(1)),
            ..Resolved::default()
        };
        handles.map.insert(0x101, res);
        handles.map.insert(0x202, res);
        handles.map.insert(0x303, res);
        handles.map.insert(0x404, res);

        let mut draw1 = crate::walk::empty_draw();
        draw1.program = ProgramRef {
            vertex: Arc::from("vs_empty"),
            fragment: Some(Arc::from("fs")),
            task: None,
            mesh: None,
            geometry: None,
        };
        // VS bind at slot 0 precedes frag binds (`frag_tex_start = 1`); slot 1 is undeclared in `fs`.
        draw1.textures = vec![
            TextureBind {
                stage: Stage::Vertex,
                slot: 0,
                handle: 0x101,
            },
            TextureBind {
                stage: Stage::Fragment,
                slot: 1,
                handle: 0x202,
            },
            TextureBind {
                stage: Stage::Fragment,
                slot: 2,
                handle: 0x303,
            },
        ];
        draw1.tex_gen = 77;
        draw1.frag_tex_start = 1;

        // Distinct `DrawDetail` with identical `tex_gen = 77` and combo hits `seen_tex` cache.
        let mut draw2 = draw1.clone();
        draw2.args = DrawArgs::Arrays {
            first: 3,
            count: 3,
            instances: 1,
            base_instance: 0,
        };
        draw2.textures[2].handle = 0x404;

        let mut detail = FrameDetail::default();
        detail.draws.push(Arc::new(draw1));
        detail.draws.push(Arc::new(draw2));

        let mut fs = FitScratch::default();
        Gpu::scan_fits(&mut fit_decl, &mut fs, &programs, &detail, &handles);
        assert_eq!(fs.needed, vec![(0x303, nxkit_metal::TextureKind::Cube)]);

        // With declared VS cube slot and distinct `tex_gen`, VS slot 0 is scanned (no `only_frag` skip).
        let mut draw3 = (*detail.draws[0]).clone();
        draw3.program.vertex = Arc::from("vs_cube");
        draw3.tex_gen = 88;
        detail.draws.push(Arc::new(draw3));
        Gpu::scan_fits(&mut fit_decl, &mut fs, &programs, &detail, &handles);
        assert_eq!(
            fs.needed,
            vec![
                (0x303, nxkit_metal::TextureKind::Cube),
                (0x101, nxkit_metal::TextureKind::Cube),
            ]
        );
    }
}
