use super::*;

/// Returns whether pass `p` contains a draw or dispatch that binds `tex_pool`.
pub(super) fn pass_has_pool_bind(
    pool_decl: &mut [FastMap<String, bool>; 2],
    programs: &crate::programs::Programs,
    p: &nxkit_nvn::passes::Pass,
    detail: &FrameDetail,
    ords: &[crate::ordinal::Ordinal],
    combo_cache: &mut FastMap<(usize, usize, usize, usize), bool>,
    stage_cache: &mut FastMap<(usize, bool), bool>,
) -> bool {
    let key_ptr = |k: Option<&Arc<str>>| {
        k.filter(|k| !k.is_empty())
            .map_or(0, |k| Arc::as_ptr(k).cast::<u8>() as usize)
    };
    match p.kind {
        PassKind::Render => {
            let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw) as usize;
            let end = ords
                .get(p.cmds.end as usize)
                .map_or(first, |o| o.draw as usize)
                .max(first);
            let Some(draws) = detail.draws.get(first..end) else {
                return true;
            };
            let mut prev_ptr = 0usize;
            let mut last_combo: ((usize, usize, usize, usize), bool) =
                ((usize::MAX, 0, 0, 0), false);
            for d in draws {
                let ptr = Arc::as_ptr(d) as usize;
                if ptr == prev_ptr {
                    continue;
                }
                prev_ptr = ptr;
                let pr = &d.program;
                let combo = (
                    key_ptr(Some(&pr.vertex)),
                    key_ptr(pr.fragment.as_ref()),
                    key_ptr(pr.task.as_ref()),
                    key_ptr(pr.mesh.as_ref()),
                );
                let has = if combo == last_combo.0 {
                    last_combo.1
                } else if let Some(&cached) = combo_cache.get(&combo) {
                    last_combo = (combo, cached);
                    cached
                } else {
                    let stages = [
                        Some((&pr.vertex, true)),
                        pr.fragment.as_ref().map(|k| (k, false)),
                        pr.task.as_ref().map(|k| (k, false)),
                        pr.mesh.as_ref().map(|k| (k, false)),
                    ];
                    let mut any = false;
                    for (key, vertex) in stages.into_iter().flatten() {
                        if key.is_empty() {
                            continue;
                        }
                        let kptr = Arc::as_ptr(key).cast::<u8>() as usize;
                        let h = *stage_cache
                            .entry((kptr, vertex))
                            .or_insert_with(|| stage_reads_pool(pool_decl, programs, key, vertex));
                        if h {
                            any = true;
                            break;
                        }
                    }
                    combo_cache.insert(combo, any);
                    last_combo = (combo, any);
                    any
                };
                if has {
                    return true;
                }
            }
            false
        }
        PassKind::Compute => {
            let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.dispatch) as usize;
            let end = ords
                .get(p.cmds.end as usize)
                .map_or(first, |o| o.dispatch as usize)
                .max(first);
            let Some(dispatches) = detail.dispatches.get(first..end) else {
                return true;
            };
            for d in dispatches {
                let key = d.program.as_str();
                if key.is_empty() {
                    continue;
                }
                let kptr = key.as_ptr() as usize;
                let h = *stage_cache
                    .entry((kptr, false))
                    .or_insert_with(|| stage_reads_pool(pool_decl, programs, key, false));
                if h {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

impl super::super::Gpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_clear_fold_with(
        pool_decl: &mut [FastMap<String, bool>; 2],
        programs: &Programs,
        bindless: &Bindless,
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        ords: &[crate::ordinal::Ordinal],
        textures: &FastMap<TexId, Res>,
        handles: &FastMap<u64, crate::bindless::Resolved>,
        view: &dyn EncodeView,
        pass_images: &[crate::images::PassImages],
        reads_pool: bool,
    ) -> crate::clearfold::ClearFold {
        let fold_on =
            nxkit_nvn::passes::merge_on() && !crate::nanscan::active() && !crate::diag("watch");
        if !fold_on || plan.passes.is_empty() {
            return crate::clearfold::ClearFold::empty();
        }
        let has_candidate = plan.passes.iter().any(|p| {
            if p.kind != PassKind::Render {
                return false;
            }
            let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw);
            let end = ords
                .get(p.cmds.end as usize)
                .map_or(first, |o| o.draw)
                .max(first);
            first == end
        });
        if !has_candidate {
            return crate::clearfold::ClearFold::empty();
        }
        if reads_pool {
            let published = bindless.published(textures);
            let mut combo_cache: FastMap<(usize, usize, usize, usize), bool> = Default::default();
            let mut stage_cache: FastMap<(usize, bool), bool> = Default::default();
            crate::clearfold::plan(
                frame,
                plan,
                detail,
                ords,
                textures,
                Some(handles),
                view,
                pass_images,
                |q_idx| {
                    pass_has_pool_bind(
                        pool_decl,
                        programs,
                        &plan.passes[q_idx],
                        detail,
                        ords,
                        &mut combo_cache,
                        &mut stage_cache,
                    )
                },
                &published,
                true,
            )
        } else {
            crate::clearfold::plan(
                frame,
                plan,
                detail,
                ords,
                textures,
                Some(handles),
                view,
                pass_images,
                |_| false,
                &FastSet::default(),
                true,
            )
        }
    }
}

impl<R> crate::clearfold::Published for crate::bindless::owners::PublishedBids<'_, R> {
    fn holds(&self, bid: TexId) -> bool {
        Self::holds(self, bid)
    }
}
