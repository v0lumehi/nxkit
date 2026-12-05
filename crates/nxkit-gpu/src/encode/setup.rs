//! The setup of a render pass: attachments, load and store actions and the clear values.

use super::EncodeCtx;
use super::*;
use crate::textures::Res;

pub(super) struct Setup {
    pub(super) desc: RenderPassDesc,
    pub(super) pc: PassCtx,
    /// The colour attachments that render the blocks of a compressed texture into a shadow, and whether the pass loads
    /// (true) the old blocks and stores (second) the new ones.
    pub(super) blocks: Vec<(BlockTarget, bool, bool)>,
    /// The layers of a layered pass (`CommandBuffer::layer_next_pass`), 0 for a pass that is not layered.
    pub(super) layers: u32,
    /// `Frame::cmds` indices of `full: false` clears promoted to hardware `LoadAction::Clear` in `desc`.
    pub(super) promoted_clears: Vec<u32>,
}

pub(super) fn load(a: LoadAction, memoryless: bool) -> MLoad {
    match a {
        LoadAction::Clear => MLoad::Clear,
        LoadAction::Load if !memoryless => MLoad::Load,
        _ => MLoad::DontCare,
    }
}

pub(super) fn store(a: StoreAction, memoryless: bool) -> MStore {
    if memoryless || a == StoreAction::DontCare {
        MStore::DontCare
    } else {
        MStore::Store
    }
}

/// Looks up the clear values for a clear command index in `Frame::cmds`.
pub(super) fn clear_at(sh: &EncodeCtx<'_>, cmd_idx: u32) -> ClearDetail {
    let at = sh
        .ordinals
        .get(cmd_idx as usize)
        .map_or(0, |o| o.clear as usize);
    sh.detail.clears.get(at).copied().unwrap_or_default()
}

/// The clear values that a pass starts with. The analysis cut the pass at the first full clear of a slot, so the
/// command is inside the pass.
pub(super) fn clear_of(sh: &EncodeCtx<'_>, pass: &Pass, slot: Slot) -> ClearDetail {
    for i in pass.cmds.clone() {
        let hit = match (sh.frame.cmds.get(i as usize), slot) {
            (
                Some(Cmd::ClearColor {
                    slot: s,
                    full: true,
                }),
                Slot::Color(n),
            ) => *s == n,
            (Some(Cmd::ClearDepthStencil { full: true, keeps }), Slot::Depth) => {
                *keeps != ClearKeeps::Both
            }
            _ => false,
        };
        if hit {
            return clear_at(sh, i);
        }
    }
    ClearDetail::default()
}

/// True when draw `d` covers every texel of colour slot `slot` of size `size` (at `scale`) with its raster and
/// geometry state: a full-screen triangle or quad with no vertex inputs/streams, unmasked/unblended opaque colour
/// writes, no depth/stencil/alpha-to-coverage tests, fill polygon mode, and neither rasterizer discard nor
/// front-and-back culling.
#[cfg(test)]
pub(super) fn draw_covers_target(
    d: &crate::detail::DrawDetail,
    slot: u8,
    size: [u32; 2],
    scale: f32,
) -> bool {
    draw_covers_target_mask(d, slot, size, scale, 0xf)
}

pub(super) use crate::drawctx::target_write_mask;

fn draw_covers_target_mask(
    d: &crate::detail::DrawDetail,
    slot: u8,
    size: [u32; 2],
    scale: f32,
    required_mask: u8,
) -> bool {
    let vertices_ok = matches!(
        (d.topology, d.args),
        (
            4,
            DrawArgs::Arrays {
                count: 3 | 6,
                instances: 1,
                ..
            }
        ) | (
            5,
            DrawArgs::Arrays {
                count: 4,
                instances: 1,
                ..
            }
        )
    );
    let holds = |r: [f32; 4]| holds_target(r, size);
    let scissor_ok = d
        .dynamic
        .scissor
        .is_none_or(|r| holds(r.map(|v| v as f32 * scale)));
    let i = usize::from(slot).min(7);
    vertices_ok
        && d.capture.is_none()
        && d.program.geometry.is_none()
        && d.program.task.is_none()
        && d.program.mesh.is_none()
        && d.attributes.is_empty()
        && d.streams.is_empty()
        && holds(d.dynamic.viewport.map(|v| v * scale))
        && scissor_ok
        && d.write_masks[i] & required_mask == required_mask
        && !d.blend[i].enable
        && (!d.depth_stencil.depth_test || d.depth_stencil.depth_func == 7)
        && !d.depth_stencil.stencil_test
        && !d.raster.alpha_to_coverage
        && !d.raster.discard
        && d.raster.cull != 3
        && d.raster.polygon_mode == 2
}

/// True when the first draw of `pass` provably overwrites every texel of colour slot `slot` (`size` after `scale`):
/// it satisfies [`draw_covers_target`], is not skipped by a render condition, its vertex shader has no stage inputs,
/// and its fragment shader has no discard/sample-mask and declares slot `slot` as an output.
pub(super) fn first_draw_covers(
    sh: &EncodeCtx<'_>,
    pass: &Pass,
    slot: u8,
    size: [u32; 2],
    scale: f32,
    required_mask: u8,
) -> bool {
    if !sh.frame.disabled.is_empty()
        && pass
            .cmds
            .clone()
            .find(|&c| matches!(sh.frame.cmds.get(c as usize), Some(Cmd::Draw { .. })))
            .is_some_and(|c| sh.frame.skips(c))
    {
        return false;
    }
    let Some(d) = draw_range(sh, pass)
        .next()
        .and_then(|n| sh.detail.draws.get(n as usize))
    else {
        return false;
    };
    if !draw_covers_target_mask(d, slot, size, scale, required_mask) {
        return false;
    }
    let Some(fs_key) = d.program.fragment.as_deref() else {
        return false;
    };
    let Ok(fs) = sh.programs.stage(fs_key, false) else {
        return false;
    };
    if !fs.no_discard || !fs.colors.as_ref().is_some_and(|c| c.contains(&slot)) {
        return false;
    }
    sh.programs
        .stage(&d.program.vertex, true)
        .is_ok_and(|vs| vs.inputs.is_empty())
}

/// True when the rectangle `[x, y, w, h]` holds a target of `size`. A viewport flipped for a lower-left origin has a
/// negative height and starts at its bottom row, so it is made upright first.
pub(super) fn holds_target([x, y, w, h]: [f32; 4], size: [u32; 2]) -> bool {
    let (y, h) = if h < 0.0 { (y + h, -h) } else { (y, h) };
    x <= 0.5 && y <= 0.5 && x + w >= size[0] as f32 - 0.5 && y + h >= size[1] as f32 - 0.5
}

struct ResolvedTarget<'a> {
    att: &'a nxkit_nvn::passes::AttachmentPlan,
    res: &'a Res,
    texture: nxkit_metal::Texture,
    block: Option<BlockTarget>,
    mem: bool,
}

fn select_color_slots(
    sh: &crate::drawctx::Shared<'_>,
    pass: &Pass,
    attachments: &[nxkit_nvn::passes::AttachmentPlan],
) -> Result<u8, Skip> {
    let mut color_aliases = [(0u8, (TexId(0), 0u32, 0u32), false); 8];
    let mut alias_len = 0usize;
    for a in attachments {
        if let Slot::Color(slot) = a.slot
            && alias_len < color_aliases.len()
            && let Some(res) = sh.textures.get(&a.tex)
        {
            color_aliases[alias_len] = (
                slot,
                (res.barrier_id, a.view.level(), a.view.layer()),
                a.load == LoadAction::Clear,
            );
            alias_len += 1;
        }
    }
    let color_aliases = &color_aliases[..alias_len];
    let has_aliases = color_aliases
        .iter()
        .enumerate()
        .any(|(i, a)| color_aliases[..i].iter().any(|b| a.1 == b.1));
    if !has_aliases {
        return Ok(u8::MAX);
    }
    let range = super::range_draws(sh.ordinals, pass);
    let mut written = 0u8;
    let mut outputs = crate::fastmap::FastMap::default();
    for n in range.clone() {
        let Some(d) = sh.detail.draws.get(n as usize) else {
            continue;
        };
        let Some(key) = &d.program.fragment else {
            continue;
        };
        let locations = if let Some(mask) = outputs.get(key) {
            *mask
        } else {
            let fs = sh.programs.stage(key, false)?;
            let mask = fs.colors.as_ref().map_or(u8::MAX, |colors| {
                colors
                    .iter()
                    .filter(|c| **c < 8)
                    .fold(0, |m, c| m | (1 << c))
            });
            outputs.insert(key, mask);
            mask
        };
        for (slot, &m) in d.write_masks.iter().enumerate().take(8) {
            if m != 0 && locations & (1 << slot) != 0 {
                written |= 1 << slot;
            }
        }
    }
    match distinct_color_slots(color_aliases, written) {
        Ok(selected) => Ok(selected),
        Err(why) => {
            if crate::diag("target") && crate::diag::sampled() {
                eprintln!(
                    "DIAG alias conflict cmds {:?} attachments {:?}",
                    pass.cmds, color_aliases
                );
                for n in range {
                    if let Some(d) = sh.detail.draws.get(n as usize) {
                        eprintln!(
                            "DIAG alias draw {n} fs {:?} masks {:?}",
                            d.program.fragment, d.write_masks
                        );
                    }
                }
            }
            Err(why)
        }
    }
}

fn resolve_pass_targets<'a>(
    sh: &'a crate::drawctx::Shared<'a>,
    pass: &Pass,
    mut out: Option<&mut Vec<ResolvedTarget<'a>>>,
    diag_log: bool,
) -> Result<PassCtx, Skip> {
    let attachments = sh.plan.attachments_of(pass);
    let selected = select_color_slots(sh, pass, attachments)?;
    let mut color_formats: [Option<nxkit_metal::Format>; 8] = [None; 8];
    let mut color_seen = 0u8;
    let mut color_slots = 0usize;
    let mut size: Option<[u32; 2]> = None;
    let mut scale = 1.0;
    let mut has_depth = false;
    let mut has_stencil = false;
    let has_touched = attachments.iter().any(|a| !a.is_untouched());
    for a in attachments {
        if matches!(a.slot, Slot::Color(n) if selected & (1 << n) == 0)
            || (has_touched && a.is_untouched())
        {
            continue;
        }
        let res = sh.textures.get(&a.tex).ok_or(Skip::Texture)?;
        let block = if matches!(a.slot, Slot::Color(_)) && res.desc.format.is_compressed() {
            Some(sh.texture_store.block_target(res, a.view)?)
        } else {
            None
        };
        let texture = match &block {
            Some(b) => b.shadow.clone(),
            None => sh.texture_store.target_view(res, a.view)?,
        };
        let d = texture.desc();
        if diag_log
            && crate::diag("draw")
            && crate::diag::sampled()
            && crate::diag::tex_match(d.format, d.width, d.height, d.array_layers)
        {
            eprintln!(
                "DIAG attachment {:?} {:?} backing {:?} {:?} {}x{} cmds {:?}",
                a.slot, a.tex, res.barrier_id, d.format, d.width, d.height, pass.cmds
            );
        }
        if matches!(a.slot, Slot::Color(_)) && (d.format.is_compressed() || d.format.is_depth()) {
            if diag_log {
                target_diag(format_args!(
                    "not renderable {:?} {}x{} cmds {:?}",
                    d.format, d.width, d.height, pass.cmds
                ));
                nxkit_nvn::diag::example(
                    nxkit_nvn::diag::Reason::SkipFormat,
                    format_args!(
                        "colour target {:?} {:?} {}x{}x{}",
                        a.slot, d.format, d.width, d.height, d.depth
                    ),
                );
            }
            return Err(Skip::Format);
        }
        let s = size.get_or_insert([d.width, d.height]);
        if *s != [d.width, d.height] {
            if diag_log {
                target_diag(format_args!(
                    "size mismatch {:?} vs {}x{} slot {:?}",
                    s, d.width, d.height, a.slot
                ));
            }
            *s = [s[0].min(d.width), s[1].min(d.height)];
        }
        if res.scaled {
            scale = res.scale;
        }
        match a.slot {
            Slot::Color(n) => {
                let idx = usize::from(n);
                if idx >= color_formats.len() || color_seen & (1 << n) != 0 {
                    if diag_log {
                        target_diag(format_args!("twice {n}"));
                    }
                    return Err(Skip::Target);
                }
                color_seen |= 1 << n;
                color_formats[idx] = Some(d.format);
                color_slots = color_slots.max(idx + 1);
            }
            Slot::Depth => {
                has_depth = true;
                has_stencil |= d.format.has_stencil();
            }
        }
        if let Some(list) = out.as_deref_mut() {
            list.push(ResolvedTarget {
                att: a,
                res,
                mem: d.storage == Storage::Memoryless,
                texture,
                block,
            });
        }
    }
    if diag_log && size.is_none() {
        target_diag(format_args!("none, cmds {:?}", pass.cmds));
    }
    let size = size.ok_or(Skip::Target)?;
    Ok(PassCtx {
        targets: Targets {
            colors: color_formats.into_iter().take(color_slots).collect(),
            samples: nxkit_pipestate::draw::PASS_SAMPLES,
        },
        size,
        scale,
        has_depth,
        has_stencil,
    })
}

/// Computes `PassCtx` for a render pass using only pre-barrier shared state (`preprep`).
pub(super) fn pass_ctx(sh: &crate::drawctx::Shared<'_>, pass: &Pass) -> Result<PassCtx, Skip> {
    resolve_pass_targets(sh, pass, None, false)
}

pub(super) fn setup(sh: &EncodeCtx<'_>, index: usize, pass: &Pass) -> Result<Setup, Skip> {
    let mut resolved = Vec::with_capacity(9);
    let mut pc = resolve_pass_targets(&sh.sh, pass, Some(&mut resolved), true)?;
    let mut desc = RenderPassDesc::default();
    let color_slots = pc.targets.colors.len();
    let mut colors: [Option<ColorAttachment>; 8] = [const { None }; 8];
    let mut blocks = Vec::new();
    let mut promoted_clears = Vec::new();
    for t in resolved {
        let a = t.att;
        let d = t.texture.desc();
        let (mut l, clear, ck) = partial::resolve_load_clear(
            sh,
            index,
            pass,
            a,
            t.mem,
            d.format.has_stencil(),
            &mut promoted_clears,
        );
        if let Slot::Color(n) = a.slot
            && a.load_is_default()
            && !t.mem
            && l == MLoad::Load
            && first_draw_covers(
                sh,
                pass,
                n,
                [d.width, d.height],
                if t.res.scaled { t.res.scale } else { 1.0 },
                target_write_mask(d.format),
            )
        {
            l = MLoad::DontCare;
        }
        let depth_ro = a.slot == Slot::Depth
            && sh.depth_ro.get(index).copied().unwrap_or(false)
            && sh
                .pass_merge
                .tails(index)
                .iter()
                .all(|&ti| sh.depth_ro.get(ti).copied().unwrap_or(false));
        let s = if depth_ro {
            MStore::DontCare
        } else {
            store(tail::merged_store(sh, index, a.slot, a.store), t.mem)
        };
        if l == MLoad::Clear && matches!(a.slot, Slot::Color(_)) && crate::diag("clear") {
            static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if nxkit_nvn::diag::first(&SHOWN, 60) {
                eprintln!(
                    "DIAG clear encode colour {:?} {:?} {:?} {}x{} colour {:?} cmds {:?}",
                    a.slot, a.tex, d.format, d.width, d.height, clear.color, pass.cmds
                );
            }
        }
        if let Some(b) = t.block {
            blocks.push((b, l == MLoad::Load, s == MStore::Store));
        }
        match a.slot {
            Slot::Color(n) => {
                colors[usize::from(n)] = Some(ColorAttachment {
                    depth_plane: if d.kind == nxkit_metal::TextureKind::D3 {
                        a.view.layer()
                    } else {
                        0
                    },
                    texture: t.texture,
                    load: l,
                    store: s,
                    clear: clear.color.map(f64::from),
                    memoryless: t.mem,
                });
            }
            Slot::Depth => {
                if crate::diag("depth") {
                    static SHOWN: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 500 < 20 {
                        eprintln!(
                            "DIAG depth pass {:?} {}x{} {:?} load {:?} store {:?} clear {} cmds {:?}",
                            a.tex,
                            d.width,
                            d.height,
                            d.format,
                            a.load,
                            a.store,
                            clear.depth,
                            pass.cmds
                        );
                    }
                }
                let kept = |keeps: bool| {
                    if keeps && l == MLoad::Clear {
                        MLoad::Load
                    } else {
                        l
                    }
                };
                desc.depth = Some(DepthAttachment {
                    texture: t.texture.clone(),
                    load: kept(ck.depth()),
                    store: s,
                    clear: f64::from(clear.depth),
                    memoryless: t.mem,
                });
                if d.format.has_stencil() {
                    desc.stencil = Some(StencilAttachment {
                        texture: t.texture,
                        load: kept(ck.stencil()),
                        store: s,
                        clear: clear.stencil,
                        memoryless: t.mem,
                    });
                }
            }
        }
    }
    desc.colors = colors.into_iter().take(color_slots).collect();
    let layers = layers_of(sh, pass, &mut desc);
    pc.has_depth = desc.depth.is_some();
    Ok(Setup {
        desc,
        pc,
        blocks,
        layers,
        promoted_clears,
    })
}

/// The layers of a pass that draws through the layer entry of a vertex shader (`pipelines::render::layered`): the
/// depth planes of its 3D colour attachments, which then start at plane 0, and the vertex function picks the plane. A
/// pass whose attachments are not all 3D colour targets stays unlayered (its layered draws land in the attached plane,
/// as before), with a note.
fn layers_of(sh: &EncodeCtx<'_>, pass: &Pass, desc: &mut RenderPassDesc) -> u32 {
    if !sh.detail.has_geometry_draws() {
        return 0;
    }
    let layered = draw_range(sh, pass).any(|n| {
        sh.detail.draws.get(n as usize).is_some_and(|d| {
            d.program.geometry.is_some()
                && sh
                    .programs
                    .stage(&d.program.vertex, true)
                    .is_ok_and(|vs| crate::pipelines::layered(d, &vs))
        })
    });
    if !layered {
        return 0;
    }
    let colors: Vec<&mut ColorAttachment> = desc.colors.iter_mut().flatten().collect();
    if colors.is_empty()
        || desc.depth.is_some()
        || colors
            .iter()
            .any(|c| c.texture.desc().kind != nxkit_metal::TextureKind::D3)
    {
        nxkit_nvn::diag::note(
            nxkit_nvn::diag::Reason::StageIgnored,
            format_args!(
                "layered draws into attachments that are not 3D colour targets, cmds {:?}",
                pass.cmds
            ),
        );
        return 0;
    }
    let mut layers = u32::MAX;
    for c in colors {
        layers = layers.min(c.texture.desc().depth);
        c.depth_plane = 0;
    }
    layers
}

/// NVN may bind a texture to several slots and select the writer with channel masks. Metal gives each attachment
/// its own tile storage, so storing an inactive alias can overwrite the active output. Preserve the slot of the
/// actual writer (or clear), leaving the other aliases empty rather than compacting the output locations.
pub(super) fn distinct_color_slots<K: Copy + Eq + std::fmt::Debug>(
    colors: &[(u8, K, bool)],
    written: u8,
) -> Result<u8, Skip> {
    let mut selected = 0u8;
    for (i, &(slot, backing, _)) in colors.iter().enumerate() {
        if colors[..i].iter().any(|c| c.1 == backing) {
            continue;
        }
        let aliases: Vec<_> = colors.iter().filter(|c| c.1 == backing).collect();
        let writers: Vec<_> = aliases
            .iter()
            .filter(|c| written & (1 << c.0) != 0)
            .collect();
        if writers.len() > 1 {
            if crate::diag("target") && crate::diag::sampled() {
                eprintln!("DIAG target competing aliases {backing:?} written {written:#x}");
            }
            return Err(Skip::Target);
        }
        let winner = writers
            .first()
            .map(|c| c.0)
            .or_else(|| aliases.iter().find(|c| c.2).map(|c| c.0))
            .unwrap_or(slot);
        selected |= 1 << winner;
    }
    Ok(selected)
}
