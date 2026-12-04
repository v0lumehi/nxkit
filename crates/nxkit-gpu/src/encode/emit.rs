//! The encoding of draws and of replayed recordings.

use super::EncodeCtx;
use super::*;

/// Per-chunk reusable scratch across all render passes encoded by one worker thread.
#[derive(Default)]
pub(crate) struct ChunkScratch {
    /// Argument-buffer memo reused across passes after calling [`ArgsMemo::reset`].
    pub(crate) memo: ArgsMemo,
    /// Per-chunk program lookup cache keyed by `Arc<str>` pointer.
    pub(crate) stages: crate::drawctx::StageCache,
}

impl ChunkScratch {
    /// Resets per-frame and per-pass scratch while retaining backing allocations across frames.
    pub(crate) fn reset_frame(&mut self) {
        self.memo.set_immutable(true);
        self.memo.reset();
        self.stages.clear();
    }
}

/// Sets the visibility offset that the next draws count into (None: they do not count). False when the encoder
/// refused it: the draws after it are not counted.
pub(super) fn set_counting(
    rp: &mut RenderPass<'_>,
    counting: &mut Option<u64>,
    want: Option<u64>,
    stats: &mut EncodeStats,
) -> bool {
    if *counting == want {
        return true;
    }
    let cmd = RenderCommand::SetVisibility {
        counting: want.is_some(),
        offset: want.unwrap_or(0),
    };
    if rp.encode(&cmd).is_err() {
        stats.skipped[Skip::Encode as usize] += 1;
        return false;
    }
    *counting = want;
    true
}

/// What a GPU driven draw needs besides its [`Prep`]: the table of the object stage and the records that the pre-pass
/// of the render pass copied for it.
pub(super) struct Driven<'a> {
    pub(super) object: &'a ArgumentTable,
    pub(super) copies: Option<u64>,
}

pub(super) fn emit(
    rp: &mut RenderPass<'_>,
    tr: &mut Tracker,
    pc: &PassCtx,
    d: &DynamicDetail,
    p: &Prep,
    x: &Driven<'_>,
    stats: &mut EncodeStats,
) -> Result<(), MetalError> {
    if tr.pipeline != Some(p.key) {
        rp.encode(&RenderCommand::SetPipeline(p.pipeline.clone()))?;
        tr.pipeline = Some(p.key);
        stats.pipeline_switches += 1;
    }
    if tr.depth_stencil != Some(p.depth_stencil_desc) {
        rp.encode(&RenderCommand::SetDepthStencil(p.depth_stencil.clone()))?;
        tr.depth_stencil = Some(p.depth_stencil_desc);
    }
    if tr.winding != Some(p.winding) {
        rp.encode(&RenderCommand::SetWinding(p.winding))?;
        tr.winding = Some(p.winding);
    }
    if tr.fill != Some(p.fill) {
        rp.encode(&RenderCommand::SetFillMode(p.fill))?;
        tr.fill = Some(p.fill);
    }
    if tr.bias != Some(p.bias) {
        rp.encode(&RenderCommand::SetDepthBias(p.bias))?;
        tr.bias = Some(p.bias);
    }
    if tr.clip != Some(p.clip) {
        rp.encode(&RenderCommand::SetDepthClip(p.clip))?;
        tr.clip = Some(p.clip);
    }
    tr.dynamic(rp, pc, d, p.cull)?;
    if tr.vertex_args != Some(p.vertex_args) {
        rp.encode(&RenderCommand::SetBuffer {
            index: 0,
            gpu_addr: p.vertex_args,
        })?;
        tr.vertex_args = Some(p.vertex_args);
    }
    if let Some(a) = p.fragment_args.filter(|a| tr.fragment_args != Some(*a)) {
        rp.encode(&RenderCommand::SetFragmentBuffer {
            index: 0,
            gpu_addr: a,
        })?;
        tr.fragment_args = Some(a);
    }
    for (slot, addr) in p.streams.entries() {
        let at = *slot as usize;
        if tr.streams.get(at).copied().flatten() != Some(*addr) {
            rp.encode(&RenderCommand::SetBuffer {
                index: *slot,
                gpu_addr: *addr,
            })?;
            if let Some(c) = tr.streams.get_mut(at) {
                *c = Some(*addr);
            }
        }
    }
    if let Some(a) = p.object_args.filter(|a| tr.object_args != Some(*a)) {
        if !rp.has_object_table() {
            rp.set_object_table(x.object);
        }
        rp.encode(&RenderCommand::SetObjectBuffer {
            index: 0,
            gpu_addr: a,
        })?;
        tr.object_args = Some(a);
    }
    let copies = || {
        x.copies.ok_or(MetalError::Invalid(
            "the pre-pass made no copy for the draw",
        ))
    };
    let first_slot = crate::mesh::MESH_FIRST_SLOT;
    // The first workgroup goes to the object stage when there is a task shader, else to the mesh stage. The slot of
    // the mesh stage is a vertex stream slot of the vertex stage, so the tracker forgets it.
    let first = |rp: &mut RenderPass<'_>, tr: &mut Tracker, task: bool, gpu_addr: u64| {
        if task {
            rp.encode(&RenderCommand::SetObjectBuffer {
                index: first_slot,
                gpu_addr,
            })
        } else {
            tr.streams[first_slot as usize] = None;
            rp.encode(&RenderCommand::SetBuffer {
                index: first_slot,
                gpu_addr,
            })
        }
    };
    match p.geom {
        Geom::Mesh {
            first: at,
            count,
            object_threads,
            mesh_threads,
            task,
            grid_2d,
        } => {
            let n = if grid_2d {
                u32::from(count > 0)
            } else {
                crate::mesh::splits(count, task)
            };
            let cap = if grid_2d {
                crate::mesh::MAX_GRID * crate::mesh::MAX_SPLITS
            } else {
                n * crate::mesh::MAX_GRID
            };
            if !task {
                stats.kinds.clamped += count.saturating_sub(cap);
            }
            for k in 0..n {
                first(rp, tr, task, at + crate::mesh::FIRST_STRIDE * u64::from(k))?;
                let (gx, gy) = if grid_2d {
                    crate::mesh::grid_2d_dims(count)
                } else if task {
                    (count, 1)
                } else {
                    (
                        (count - k * crate::mesh::MAX_GRID).min(crate::mesh::MAX_GRID),
                        1,
                    )
                };
                rp.encode(&RenderCommand::DrawMeshThreadgroups {
                    groups: [gx, gy, 1],
                    object_threads,
                    mesh_threads,
                })?;
            }
            stats.kinds.metal_draws += n;
            return Ok(());
        }
        Geom::MeshIndirect {
            splits,
            object_threads,
            mesh_threads,
            task,
        } => {
            let base = copies()?;
            for k in 0..u64::from(splits) {
                let rec = base + crate::indirect::RECORD * k;
                first(rp, tr, task, rec + 16)?;
                rp.encode(&RenderCommand::DrawMeshThreadgroupsIndirect {
                    indirect_addr: rec,
                    object_threads,
                    mesh_threads,
                })?;
            }
            stats.kinds.metal_draws += splits;
            return Ok(());
        }
        Geom::MultiIndirect {
            primitive,
            index,
            draws,
        } => {
            let base = copies()?;
            for i in 0..u64::from(draws) {
                let indirect_addr = base + crate::indirect::RECORD * i;
                rp.encode(&match index {
                    None => RenderCommand::DrawIndirect {
                        primitive,
                        indirect_addr,
                    },
                    Some((index_type, index_addr, index_bytes)) => {
                        RenderCommand::DrawIndexedIndirect {
                            primitive,
                            index_type,
                            index_addr,
                            index_bytes,
                            indirect_addr,
                        }
                    }
                })?;
            }
            stats.kinds.metal_draws += draws;
            return Ok(());
        }
        _ => {}
    }
    rp.encode(&match p.geom {
        Geom::Indirect {
            primitive,
            indirect,
        } => {
            stats.kinds.metal_draws += 1;
            RenderCommand::DrawIndirect {
                primitive,
                indirect_addr: indirect,
            }
        }
        Geom::IndexedIndirect {
            primitive,
            index_type,
            address,
            index_bytes,
            indirect,
        } => {
            stats.kinds.metal_draws += 1;
            RenderCommand::DrawIndexedIndirect {
                primitive,
                index_type,
                index_addr: address,
                index_bytes,
                indirect_addr: indirect,
            }
        }
        Geom::Mesh { .. } | Geom::MeshIndirect { .. } | Geom::MultiIndirect { .. } => return Ok(()),
        Geom::Arrays {
            primitive,
            first,
            count,
            instances,
            base_instance,
        } => RenderCommand::Draw {
            primitive,
            first_vertex: first,
            vertex_count: count,
            instance_count: instances,
            base_instance,
        },
        Geom::Indexed {
            primitive,
            index_type,
            address,
            count,
            instances,
            base_vertex,
            base_instance,
            ..
        } => RenderCommand::DrawIndexed {
            primitive,
            index_type,
            index_addr: address,
            index_bytes: u64::from(count) * index_type.bytes(),
            index_count: count,
            instance_count: instances,
            base_vertex,
            base_instance,
        },
    })
}

/// True when `NXKIT_SKIP_PROGRAMS` or `NXKIT_SKIP_FILE` lists a program of the draw.
fn listed_skip(p: &crate::detail::ProgramRef) -> bool {
    let keys = [
        Some(&p.vertex),
        p.fragment.as_ref(),
        p.task.as_ref(),
        p.mesh.as_ref(),
    ];
    keys.into_iter()
        .flatten()
        .any(|k| !k.is_empty() && crate::diag::skipped_program(k))
}

/// The most `draw` lines that `NXKIT_DIAG_FS` prints for one fragment program in a run.
const FS_DRAW_LINES: u32 = 200;

/// True while `NXKIT_DIAG_FS` lists the fragment program of the draw and its lines are within the limit.
fn listed_draw(d: &crate::detail::DrawDetail) -> bool {
    static SHOWN: std::sync::Mutex<Vec<(String, u32)>> = std::sync::Mutex::new(Vec::new());
    let Some(key) = d.program.fragment.as_deref() else {
        return false;
    };
    if !crate::diag::fs_programs().iter().any(|k| k == key) || crate::diag::knob("fsquiet") {
        return false;
    }
    let Ok(mut shown) = SHOWN.lock() else {
        return false;
    };
    match shown.iter_mut().find(|(k, _)| k == key) {
        Some((_, count)) if *count >= FS_DRAW_LINES => false,
        Some((_, count)) => {
            *count += 1;
            true
        }
        None => {
            shown.push((key.to_owned(), 1));
            true
        }
    }
}

/// The colour targets of a draw for the `draw` line: for each slot its format, and the blend state as the NVN
/// numbers (`off`, or `on src/dst op` of RGB).
fn target_state(pc: &PassCtx, d: &crate::detail::DrawDetail) -> String {
    let slots: Vec<String> = pc
        .targets
        .colors
        .iter()
        .enumerate()
        .filter_map(|(i, f)| {
            let f = (*f)?;
            let b = d.blend.get(i)?;
            let blend = if b.enable {
                format!("on {}/{} op {}", b.src_rgb, b.dst_rgb, b.op_rgb)
            } else {
                "off".to_owned()
            };
            Some(format!("{i}:{f:?} blend {blend}"))
        })
        .collect();
    format!("[{}]", slots.join(", "))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    sh: &EncodeCtx<'_>,
    pc: &PassCtx,
    rp: &mut RenderPass<'_>,
    tr: &mut Tracker,
    scratch: &Scratch,
    memo: &mut ArgsMemo,
    stages: &mut crate::drawctx::StageCache,
    pre: &Prepass,
    object: &ArgumentTable,
    n: u32,
    stats: &mut EncodeStats,
) {
    let Some(d) = sh.detail.draws.get(n as usize) else {
        return stats.skip(Skip::Detail);
    };
    let patched;
    let d = if sh.draw_diag_any {
        if crate::diag::skip_list_on() && listed_skip(&d.program) {
            return stats.skip_draw(Some(&d.args), Skip::Listed);
        }
        // A patch module (W38) may skip the draw or change its blend state, textures and stencil reference.
        let d = match crate::patch::draw(sh, DIAG_PASS.with(std::cell::Cell::get), n, d) {
            crate::patch::Draw::Keep => d,
            crate::patch::Draw::Skip => return stats.skip_draw(Some(&d.args), Skip::Listed),
            crate::patch::Draw::Replace(p) => {
                patched = p;
                &*patched
            }
        };
        static DRAW_SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        // With NXKIT_DIAG_FS, every draw of a listed fragment program prints, on every frame.
        let listed = crate::diag("draw") && listed_draw(d);
        if listed || draw_diag("draw", &DRAW_SHOWN) {
            let targets = if crate::diag::fs_programs().is_empty() {
                String::new()
            } else {
                format!(
                    " pass {} size {:?} targets {}",
                    DIAG_PASS.with(std::cell::Cell::get),
                    pc.size,
                    target_state(pc, d)
                )
            };
            eprintln!(
                "DIAG draw {n} vs {} fs {:?} topology {} args {:?} depth {:?} raster {:?} masks {:?} blend {:?} inputs {:?} streams {:?} ubos {:?} textures {:?}{targets}",
                d.program.vertex,
                d.program.fragment,
                d.topology,
                d.args,
                d.depth_stencil,
                d.raster,
                d.write_masks,
                d.blend,
                d.attributes,
                d.streams,
                d.ubos
                    .iter()
                    .map(|u| (
                        u.stage,
                        u.slot,
                        u.address,
                        u.size,
                        u.snapshot.as_ref().map(|s| s.len())
                    ))
                    .collect::<Vec<_>>(),
                d.textures
            );
        }
        if crate::diag("ubodump") && crate::diag::sampled() {
            ubo_dump_draw(sh, n, d);
        }
        static UBO_SHOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if (listed && crate::diag("ubo")) || draw_diag("ubo", &UBO_SHOWN) {
            ubo_diag(sh, n, d, listed);
        }
        if crate::diag("tex") {
            let unresolved: Vec<_> = d
                .textures
                .iter()
                .filter(|t| t.handle != 0 && !sh.env.handles.contains_key(&t.handle))
                .map(|t| (t.stage, t.slot, format!("{:#x}", t.handle)))
                .collect();
            static SEEN: std::sync::Mutex<Vec<(String, String)>> =
                std::sync::Mutex::new(Vec::new());
            if !unresolved.is_empty() {
                let key = (
                    format!("{:?}", d.program.fragment),
                    format!("{unresolved:?}"),
                );
                if let Ok(mut seen) = SEEN.lock()
                    && !seen.contains(&key)
                    && seen.len() < 400
                {
                    seen.push(key);
                    eprintln!(
                        "DIAG tex unresolved draw {n} pass {:?} vs {} fs {:?} {unresolved:?}",
                        pc.size, d.program.vertex, d.program.fragment
                    );
                }
            }
        }
        d
    } else {
        d
    };
    let p = prepare(
        sh,
        pc,
        d,
        &mut ScratchSink::new(scratch, sh.uploaded, Some(memo)).with_preloaded(sh.preloaded),
        stages,
        false,
        pre.cond_indirect.get(&n).copied(),
        pre.cond_mesh.contains(&n),
    );
    if sh.draw_diag_any
        && crate::diag("pixel")
        && crate::diag::sampled()
        && FOCUS_PASS.with(std::cell::Cell::get)
    {
        static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SHOWN
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(97)
        {
            eprintln!(
                "DIAG pixel draw {:?} vs {} fs {:?} tex {:?} args {:?} vp {:?}",
                p.as_ref().err(),
                d.program.vertex,
                d.program.fragment,
                d.textures,
                d.args,
                d.dynamic
            );
            for t in d
                .textures
                .iter()
                .filter(|t| t.stage == crate::detail::Stage::Fragment && t.slot == 0)
            {
                eprintln!(
                    "DIAG pixel draw fs0 handle {:#x} resolved {:?}",
                    t.handle,
                    sh.env.handles.get(&t.handle).map(|r| r.texture)
                );
            }
        }
    }
    let copies = match pre.copies.get(&n).copied() {
        Some(Err(why)) => return stats.skip_draw(Some(&d.args), why),
        c => c.map(|c| c.unwrap_or_default()),
    };
    let p = match p {
        Ok(p) => p,
        Err(why) => return stats.skip_draw(Some(&d.args), why),
    };
    if let Some(q) = sh.queries.filter(|_| d.args.is_mesh()) {
        q.mesh_note(n, &p);
    }
    let x = Driven { object, copies };
    match emit(rp, tr, pc, &d.dynamic, &p, &x, stats) {
        Ok(()) => {
            stats.draws += 1;
            if let Some(c) = crate::stats::DrawClass::of(&d.args) {
                stats.kinds.encoded[c as usize] += 1;
            }
        }
        Err(_) => stats.skip_draw(Some(&d.args), Skip::Encode),
    }
}

/// Encodes draw `n` with visibility sample counting when active on the pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_counted(
    sh: &EncodeCtx<'_>,
    pc: &PassCtx,
    rp: &mut RenderPass<'_>,
    tr: &mut Tracker,
    scratch: &Scratch,
    memo: &mut ArgsMemo,
    stages: &mut crate::drawctx::StageCache,
    pre: &Prepass,
    object: &ArgumentTable,
    vis: Option<&(&crate::queries::FrameQueries, crate::queries::PassVis<'_>)>,
    counts: &dyn Fn(u32) -> Option<u64>,
    counting: &mut Option<u64>,
    n: u32,
    stats: &mut EncodeStats,
) {
    let want = counts(n);
    let counted = vis.is_some() && set_counting(rp, counting, want, stats);
    let before = stats.draws;
    draw(sh, pc, rp, tr, scratch, memo, stages, pre, object, n, stats);
    if counted
        && want.is_some()
        && stats.draws > before
        && let Some((q, _)) = vis
    {
        if let Some(slot) = q.draw_slot(n) {
            q.encoded(slot);
        }
        q.mesh_encoded(n);
    }
}
