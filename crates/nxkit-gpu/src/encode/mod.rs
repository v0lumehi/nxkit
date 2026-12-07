//! Render pass encoding.
//!
//! A render pass of the plan becomes one Metal render pass. The attachments, load actions, store actions and the
//! memoryless choice come from the analysis. The draws go in one by one, or a replayed recording goes in as one
//! indirect command buffer execution. A [`Tracker`] remembers the encoder state, so that a draw only sets what
//! changed.
//!
//! The viewport and the scissor rectangle of NVN are in the size of the game. When the attachments are scaled (R19)
//! the pass multiplies them by the scale of the frame. The walker converts the viewport direction for the device
//! origin and the supported viewport swizzle. Scissor coordinates still name the same memory rows.

/// What the encoding of one frame reads: the planning context [`Shared`] and what only the encoder uses, the indirect
/// command buffers, the native plan, the GPU counters, the pass profile and the hooks of the analyses. It derefs to [`Shared`], so the planning
/// functions take it as it is (W29).
pub(crate) struct EncodeCtx<'a> {
    pub(crate) sh: crate::drawctx::Shared<'a>,
    pub(crate) icbs: &'a std::sync::Mutex<crate::icbs::Icbs>,
    /// The run of dispatches that a native plan replaces in this frame, when there is one.
    pub(crate) native: Option<&'a crate::native::Prepared>,
    /// The draws that the temporal upscale replaces in this frame, when it runs (`tupscale`).
    pub(crate) tupscale: Option<&'a crate::tupscale::Prepared>,
    /// The visibility offsets and counted draws of the GPU counters of the frame (`queries`).
    pub(crate) queries: Option<&'a crate::queries::FrameQueries>,
    /// The pass profile of this frame (`NXKIT_DIAG=passprof`).
    pub(crate) prof: Option<&'a dyn crate::probe::PassClock>,
    /// The hooks of the analyses (`crate::probe`).
    pub(crate) probes: &'a crate::probe::Probes,
    /// Pre-prepared draws for mega render passes (`encode::preprep`).
    pub(crate) prepped: &'a PreppedPasses,
}

impl<'a> std::ops::Deref for EncodeCtx<'a> {
    type Target = crate::drawctx::Shared<'a>;

    fn deref(&self) -> &Self::Target {
        &self.sh
    }
}

use nxkit_metal::{
    ArgumentTable, ColorAttachment, CommandBuffer, Context, CullMode, Dependency, DepthAttachment,
    DepthBias, DepthClip, DepthStencilDesc, FillMode, LoadAction as MLoad, MetalError,
    RenderCommand, RenderPass, RenderPassDesc, Scissor, Scope, Scratch, Stages, StencilAttachment,
    Storage, StoreAction as MStore, Viewport, Visibility, Winding,
};
use nxkit_nvn::frame::{ClearKeeps, Cmd};
use nxkit_nvn::passes::{LoadAction, Pass, Slot, StoreAction};
use nxkit_nvn::resource::TexId;

use crate::bindless::{ArgsMemo, ScratchSink};
use crate::detail::{ClearDetail, DynamicDetail};
use crate::drawctx::{Geom, PassCtx, Prep};
use crate::draws::prepare;
use crate::indirect::Prepass;
use crate::pipelines::Targets;
use crate::skip::Skip;
use crate::stats::EncodeStats;
use crate::textures::BlockTarget;

mod batch;
mod blocks;
mod cover;
#[cfg(test)]
mod cover_tests;
mod diag;
mod emit;
mod icb;
mod partial;
mod preprep;
mod setup;
mod split;
mod tail;
#[cfg(test)]
mod tests;
mod tracker;

pub(crate) use batch::try_batch;

use diag::*;
pub(crate) use emit::ChunkScratch;
use emit::*;
use icb::run_icb;
pub(crate) use preprep::{PreppedPasses, adjust_weights as preprep_weights, prepare_mega_passes};
use setup::*;
use tracker::*;

/// The argument tables of one encoding task. A vertex and a fragment stage need their own table. The mesh stage of a
/// mesh draw shares the vertex table and the object stage (a task shader) has the third.
pub(crate) struct Tables {
    pub(crate) vertex: ArgumentTable,
    pub(crate) fragment: ArgumentTable,
    pub(crate) object: ArgumentTable,
    /// The table of a copy pass: the kernel of a stretching texture copy binds two textures and a buffer.
    pub(crate) copy: ArgumentTable,
}

impl Tables {
    /// Makes the tables. A translated shader binds at most 31 buffers and no textures, since textures are bindless.
    pub(crate) fn new(ctx: &Context) -> Result<Self, MetalError> {
        Ok(Self {
            vertex: ArgumentTable::new(ctx, 31, 0)?,
            fragment: ArgumentTable::new(ctx, 31, 0)?,
            object: ArgumentTable::new(ctx, 31, 0)?,
            copy: ArgumentTable::new(ctx, 31, 4)?,
        })
    }
}

pub(crate) fn range_draws(
    ordinals: &[crate::ordinal::Ordinal],
    pass: &Pass,
) -> std::ops::Range<u32> {
    let first = ordinals.get(pass.cmds.start as usize).map_or(0, |o| o.draw);
    let end = ordinals
        .get(pass.cmds.end as usize)
        .map_or(first, |o| o.draw);
    first..end.max(first)
}

pub(super) fn draw_range(sh: &EncodeCtx<'_>, pass: &Pass) -> std::ops::Range<u32> {
    range_draws(sh.ordinals, pass)
}

/// Which draws of `range` (the draws of `pass`) a false render condition leaves out, by their place in the range.
/// None when the frame has no such command.
pub(super) fn disabled_in_pass(
    frame: &nxkit_nvn::frame::Frame,
    pass: &Pass,
    range: &std::ops::Range<u32>,
) -> Option<Vec<bool>> {
    if frame.disabled.is_empty() {
        return None;
    }
    let off: Vec<bool> = pass
        .cmds
        .clone()
        .filter(|i| matches!(frame.cmds.get(*i as usize), Some(Cmd::Draw { .. })))
        .map(|i| frame.skips(i))
        .collect();
    (off.len() == range.len() && off.contains(&true)).then_some(off)
}

pub(super) fn disabled_draws(
    sh: &EncodeCtx<'_>,
    pass: &Pass,
    range: &std::ops::Range<u32>,
) -> Option<Vec<bool>> {
    disabled_in_pass(sh.frame, pass, range)
}

/// Whether draw `n` is a transform feedback capture, which `feedback::run` encodes before its pass.
fn is_capture(sh: &EncodeCtx<'_>, n: u32) -> bool {
    sh.detail
        .draws
        .get(n as usize)
        .is_some_and(|d| d.capture.is_some())
}

/// Encodes one render pass into `cb`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_pass(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    scratch: &Scratch,
    cs: &mut ChunkScratch,
    index: usize,
    pass: &Pass,
    stats: &mut EncodeStats,
) {
    render_pass_inner(sh, cb, tables, scratch, cs, index, pass, None, None, stats);
}

/// Encodes one render pass into `cb` with an optional extra pre-pass dependency barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_pass_with_dep(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    scratch: &Scratch,
    cs: &mut ChunkScratch,
    index: usize,
    pass: &Pass,
    extra_dep: Option<Dependency>,
    stats: &mut EncodeStats,
) {
    render_pass_inner(
        sh,
        cb,
        tables,
        scratch,
        cs,
        index,
        pass,
        None,
        extra_dep,
        stats,
    );
}

/// Encodes one render pass into `cb`, optionally reusing a pre-batched indirect [`Prepass`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_pass_with_pre(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    scratch: &Scratch,
    cs: &mut ChunkScratch,
    index: usize,
    pass: &Pass,
    pre_override: Option<Prepass>,
    stats: &mut EncodeStats,
) {
    render_pass_inner(
        sh,
        cb,
        tables,
        scratch,
        cs,
        index,
        pass,
        pre_override,
        None,
        stats,
    );
}

#[allow(clippy::too_many_arguments)]
fn render_pass_inner(
    sh: &EncodeCtx<'_>,
    cb: &mut CommandBuffer,
    tables: &Tables,
    scratch: &Scratch,
    cs: &mut ChunkScratch,
    index: usize,
    pass: &Pass,
    pre_override: Option<Prepass>,
    extra_dep: Option<Dependency>,
    stats: &mut EncodeStats,
) {
    if sh.clear_fold.skips(index) {
        return;
    }
    cs.memo.reset();
    let range = draw_range(sh, pass);
    DIAG_PASS.with(|c| c.set(index));
    if crate::diag::tex_filtered() {
        let focus = sh.plan.attachments_of(pass).iter().any(|a| {
            sh.textures.get(&a.tex).is_some_and(|r| {
                crate::diag::tex_match(
                    r.desc.format,
                    r.desc.width,
                    r.desc.height,
                    r.desc.array_layers,
                )
            })
        });
        FOCUS_PASS.with(|c| c.set(focus));
    }
    let lost = |cb: &mut CommandBuffer, stats: &mut EncodeStats, why: Skip| {
        for n in range.clone() {
            stats.skip_draw(sh.detail.draws.get(n as usize).map(|d| &d.args), why);
        }
        crate::fence::signal_skipped(sh, cb, &tables.copy, index, stats);
    };
    pass_barr_diag(sh, index, pass, &range);
    // The transform feedback captures of the pass run before it: they draw nothing into its targets, and a draw of
    // the pass may read what they write (`feedback`).
    let captures: Vec<u32> = if sh.has_captures {
        range.clone().filter(|n| is_capture(sh, *n)).collect()
    } else {
        Vec::new()
    };
    if !captures.is_empty() {
        crate::feedback::run(
            sh,
            cb,
            (&tables.vertex, &tables.fragment),
            scratch,
            &captures,
            stats,
        );
    }
    let s = setup(sh, index, pass);
    pass_watch_diag(sh, index, pass, &range, s.as_ref().err());
    let mut s = match s {
        Ok(s) => s,
        Err(why) => return lost(cb, stats, why),
    };
    // A patch module (W38) may skip the pass, change its loads, mark it for capture and ask for a full barrier.
    let patch = crate::patch::pass(sh, pass, index, &range, &s.desc);
    if let Some(a) = &patch {
        if a.flags & nxkit_patch_abi::PASS_SKIP != 0 {
            return lost(cb, stats, Skip::Listed);
        }
        crate::patch::apply_load(&mut s.desc, a);
        if a.flags & nxkit_patch_abi::PASS_CAPTURE != 0 {
            FOCUS_PASS.with(|c| c.set(true));
        }
    }
    // The block shadows that the pass loads get the blocks of their compressed texture first.
    let mut has_block_loads = false;
    if !s.blocks.is_empty() {
        let loads: Vec<&BlockTarget> = s.blocks.iter().filter(|b| b.1).map(|b| &b.0).collect();
        has_block_loads = !loads.is_empty();
        if has_block_loads && !blocks::copy(sh.ctx, cb, &tables.vertex, &loads, blocks::Way::Load) {
            return lost(cb, stats, Skip::Copy);
        }
    }
    let tails = sh.pass_merge.tails(index);
    let pre = match pre_override {
        Some(p) => p,
        None => tail::prepass_with_tails(
            sh,
            cb,
            &tables.vertex,
            scratch,
            index,
            range.clone(),
            tails,
            stats,
        ),
    };
    // The draws of a slot of the GPU counters count their samples (`queries`).
    let vis = sh.queries.and_then(|q| Some((q, q.pass(index)?)));
    let visibility = tail::visibility_buffer(sh, index, tails);
    // The temporal upscale encodes its own passes in place of the first draw (`tupscale`). The pass then loads colour 0.
    let replaced = !range.is_empty()
        && sh
            .tupscale
            .is_some_and(|t| t.before_pass(&tables.copy, cb, scratch, range.start, &mut s.desc));
    let scan = (sh.probes.render)(sh, cb, index, pass, range.clone(), &s.desc);
    cb.layer_next_pass(s.layers);
    // A pass with draws that only store from their vertex stage between other draws is split around them (`split`).
    let resume = if !replaced
        && !crate::diag::knob_on(crate::diag::KnobBits::NO_SPLIT)
        && split::needed(sh.detail, range.clone())
    {
        split::descs(&s.desc).map(|(first, again)| {
            s.desc = first;
            again
        })
    } else {
        None
    };
    let Ok(mut rp) =
        cb.begin_render_pass_counted(&s.desc, &tables.vertex, &tables.fragment, visibility)
    else {
        return lost(cb, stats, Skip::Encode);
    };
    stats.render_passes += 1;
    if crate::diag::gpu_labels() {
        let first = s
            .desc
            .colors
            .iter()
            .flatten()
            .map(|c| c.texture.desc())
            .next()
            .or_else(|| s.desc.depth.as_ref().map(|d| d.texture.desc()));
        let what = first.map_or_else(String::new, |d| {
            format!("{}x{} {:?}", d.width, d.height, d.format)
        });
        // The fragment program keys of the draws are the keys of the NXKIT_DIAG output, so a pass of a GPU trace maps back.
        let mut keys: Vec<&str> = Vec::new();
        for d in range
            .clone()
            .filter_map(|n| sh.detail.draws.get(n as usize))
        {
            if let Some(k) = d.program.fragment.as_deref()
                && !keys.contains(&k)
                && keys.len() < 4
            {
                keys.push(k);
            }
        }
        rp.set_label(&format!(
            "r{index} {what} d{} fs {}",
            range.len(),
            if keys.is_empty() {
                "-".to_owned()
            } else {
                keys.join(",")
            }
        ));
    }
    // Coalesce texture, patch, upscale, block-load, and GPU-driven indirect barriers before encoding draws.
    let mut entry = [None; 6];
    let mut entry_len = 0usize;
    let mut push_dep = |d| push_render_barrier(&mut entry, &mut entry_len, d);
    if let Some(dep) = sh.barriers.before_pre.get(index).copied().flatten() {
        push_dep(dep);
    }
    if let Some(dep) = sh.barriers.before.get(index).copied().flatten() {
        push_dep(dep);
    }
    if let Some(dep) = extra_dep {
        push_dep(dep);
    }
    if patch.is_some_and(|a| a.flags & nxkit_patch_abi::PASS_BARRIER != 0) {
        push_dep(crate::patch::full_barrier());
    }
    if replaced {
        push_dep(crate::tupscale::LOAD_AFTER_COPY);
    }
    if has_block_loads {
        let after = Stages::BLIT;
        let before = Stages::FRAGMENT;
        push_dep(Dependency {
            scope: Scope::FromEarlierPasses,
            after,
            before,
            visibility: Visibility::Device,
        });
    }
    let mut indirect_barrier = pre.cond_stages.is_some();
    if let Some(before) = pre.cond_stages {
        push_dep(Dependency {
            scope: Scope::FromEarlierPasses,
            after: Stages::DISPATCH,
            before,
            visibility: Visibility::Device,
        });
    }
    for dep in entry[..entry_len].iter().flatten() {
        match rp.encode(&RenderCommand::Depend(*dep)) {
            Ok(()) if indirect_barrier => {
                stats.barriers_emitted += 1;
                indirect_barrier = false;
            }
            Ok(()) => {}
            Err(_) => stats.skipped[Skip::Encode as usize] += 1,
        }
    }
    crate::fence::render_wait(sh, &mut rp, index, stats);
    if let Some(fence) = &pre.prepass_fence {
        let before = pre
            .gpu_driven_stages
            .unwrap_or(Stages::VERTEX | Stages::OBJECT | Stages::MESH);
        if rp
            .encode(&RenderCommand::WaitFence {
                fence: fence.clone(),
                before,
            })
            .is_err()
        {
            stats.skipped[Skip::Encode as usize] += 1;
        }
    }
    let mut tr = Tracker::new(s.pc.size);
    let off = disabled_draws(sh, pass, &range);
    let is_off = |n: u32| off.as_ref().is_some_and(|o| o[(n - range.start) as usize]);
    let counts = |n: u32| {
        vis.as_ref().and_then(|(q, v)| match q.draw_slot(n) {
            Some(slot) => v.offset(slot),
            None => q.mesh_offset(n),
        })
    };
    // The visibility offset that counts now, None while nothing counts.
    let mut counting: Option<u64> = None;
    // The partial clears of the pass, each before the draw it precedes (`partial`).
    let mut clears = partial::PartialQueue::new(sh.frame, pass, range.start, &s.promoted_clears);
    let prepped_pass = sh.prepped.get(&index);
    let mut had_store = false;
    let mut n = range.start;
    while n < range.end {
        clears.encode_before(sh, &s.pc, &mut rp, &mut tr, stats, n);
        if replaced && n == range.start {
            n += 1;
            continue;
        }
        if is_off(n) {
            stats.render_cond_draws += 1;
            n += 1;
            continue;
        }
        if is_capture(sh, n) {
            n += 1;
            continue;
        }
        if let Some(again) = &resume
            && split::is_store(sh, n)
        {
            // The run of stores draws in a pass without attachments, between the two parts of this pass.
            let m = split::run_end(sh, n, range.end);
            rp.end();
            let bare = PassCtx {
                targets: crate::pipelines::Targets {
                    colors: Vec::new(),
                    samples: 1,
                },
                has_depth: false,
                has_stencil: false,
                sampled_depth_only: false,
                ..s.pc.clone()
            };
            if let Ok(mut sp) = cb.begin_render_pass_split(
                &nxkit_metal::RenderPassDesc::default(),
                &tables.vertex,
                &tables.fragment,
            ) {
                stats.render_passes += 1;
                if sp.encode(&RenderCommand::Depend(split::barrier())).is_err() {
                    stats.skipped[Skip::Encode as usize] += 1;
                }
                let mut str = Tracker::new(s.pc.size);
                let mut smemo = ArgsMemo::default();
                for k in n..m {
                    draw(
                        sh,
                        &bare,
                        &mut sp,
                        &mut str,
                        scratch,
                        &mut smemo,
                        &mut cs.stages,
                        &pre,
                        &tables.object,
                        k,
                        stats,
                    );
                }
                if sp.encode(&RenderCommand::Depend(split::after_store())).is_err() {
                    stats.skipped[Skip::Encode as usize] += 1;
                }
                sp.end();
            }
            let Ok(next) =
                cb.begin_render_pass_counted(again, &tables.vertex, &tables.fragment, visibility)
            else {
                for k in m..range.end {
                    stats.skip_draw(
                        sh.detail.draws.get(k as usize).map(|d| &d.args),
                        Skip::Encode,
                    );
                }
                crate::fence::signal_skipped(sh, cb, &tables.copy, index, stats);
                return;
            };
            rp = next;
            stats.render_passes += 1;
            if rp.encode(&RenderCommand::Depend(split::barrier())).is_err() {
                stats.skipped[Skip::Encode as usize] += 1;
            }
            tr = Tracker::new(s.pc.size);
            if sh.clear_fold.skips(index) {
                return;
            }
            cs.memo.reset();
            counting = None;
            n = m;
            continue;
        }
        if let Some(run) = sh
            .run_at
            .get(&n)
            .filter(|r| {
                n + r.draws <= range.end && !crate::diag::skip_list_on() && !crate::patch::draw_on()
            })
            .filter(|r| !clears.has_between(n, n + r.draws))
            .filter(|r| !(n..n + r.draws).any(|d| is_capture(sh, d) || split::is_store(sh, d)))
            && (n..n + run.draws).all(|d| {
                !is_off(d)
                    && counts(d).is_none()
                    && !pre.cond_indirect.contains_key(&d)
                    && !pre.cond_mesh.contains(&d)
            })
            && set_counting(&mut rp, &mut counting, None, stats)
            && run_icb(sh, &s.pc, &mut rp, &mut tr, run, stats)
        {
            n += run.draws;
            continue;
        }
        if resume.is_none() && sh.detail.has_discard_draws() && split::is_store(sh, n) {
            had_store = true;
        }
        if let Some(prep) = prepped_pass.and_then(|p| p.get(n)) {
            preprep::draw_counted(
                sh,
                &s.pc,
                &mut rp,
                &mut tr,
                &pre,
                &tables.object,
                vis.as_ref(),
                &counts,
                &mut counting,
                prep,
                n,
                stats,
            );
        } else {
            draw_counted(
                sh,
                &s.pc,
                &mut rp,
                &mut tr,
                scratch,
                &mut cs.memo,
                &mut cs.stages,
                &pre,
                &tables.object,
                vis.as_ref(),
                &counts,
                &mut counting,
                n,
                stats,
            );
        }
        n += 1;
    }
    clears.encode_before(sh, &s.pc, &mut rp, &mut tr, stats, range.end);
    tail::encode_merged_tails(
        sh,
        &s.pc,
        &mut rp,
        &mut tr,
        scratch,
        cs,
        &pre,
        &tables.object,
        &mut counting,
        tails,
        stats,
    );
    if let Some(p) = sh.prof {
        p.end_pass_render(&mut rp, index);
    }
    if had_store && rp.encode(&RenderCommand::Depend(split::after_store())).is_err() {
        stats.skipped[Skip::Encode as usize] += 1;
    }
    crate::fence::render_signal(sh, &mut rp, index, stats);
    rp.end();
    // The barrier plan counts the blit stage as a writer of a compressed attachment (`BarrierState::plan`).
    if !s.blocks.is_empty() {
        let stores: Vec<&BlockTarget> = s.blocks.iter().filter(|b| b.2).map(|b| &b.0).collect();
        if !stores.is_empty()
            && !blocks::copy(sh.ctx, cb, &tables.vertex, &stores, blocks::Way::Store)
        {
            stats.skipped[Skip::Copy as usize] += stores.len() as u32;
        }
    }
    if let Some(scan) = scan {
        scan.after(sh, cb);
    }
    if (sh.probes.stored_on)() && FOCUS_PASS.with(std::cell::Cell::get) {
        for a in sh.plan.attachments_of(pass) {
            if matches!(a.slot, Slot::Color(_))
                && a.store == StoreAction::Store
                && let Slot::Color(slot) = a.slot
            {
                let Some(Some(color)) = s.desc.colors.get(usize::from(slot)) else {
                    continue;
                };
                (sh.probes.stored)(
                    sh.ctx,
                    cb,
                    &tables.vertex,
                    pass.cmds.start,
                    a.tex,
                    &color.texture,
                    color.depth_plane,
                );
            }
        }
    }
}
