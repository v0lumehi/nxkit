//! The `freshzero` knob: a new Metal texture that gets no upload starts at zero.
//!
//! A Metal texture that the store made new for this frame holds whatever Metal gave it. When its record needs no
//! upload (the GPU wrote the guest copy last, or the texture is scaled or widened, which the plain upload does not
//! handle) the frame uses it as it is. With the knob on, [`Zeroer`] clears every such texture to zero before the frame
//! uses it: one render pass per mip level, layer and depth plane, with the load action clear and the store action
//! store, in the first command buffer of the frame, which holds the uploads. It is a diagnostic, not a fix.
//!
//! A texture that is compressed, has no render target usage, has no colour or depth aspect (stencil only) or is
//! memoryless is skipped and counted.

use super::*;
use crate::clearfold::ClearFold;
use crate::fastmap::{FastMap, FastSet};
use crate::images::PassImages;
use nxkit_metal::{
    ArgumentTable, ColorAttachment, DepthAttachment, FormatClass, LoadAction, RenderPassDesc,
    StencilAttachment, Storage, StoreAction, TextureKind, ViewDesc,
};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{LoadAction as NvnLoad, PassKind, PassPlan, Slot};

/// Barrier IDs whose first touch in the frame is a full colour clear with no prior read, write, copy, or alias.
pub(super) fn first_use_clears(
    frame: &Frame,
    plan: &PassPlan,
    textures: &FastMap<TexId, Res>,
    pass_images: &[PassImages],
    clear_fold: &ClearFold,
) -> FastSet<TexId> {
    if !textures
        .values()
        .any(|r| r.fresh && TextureStore::is_float_color(r.desc.format))
    {
        return FastSet::default();
    }
    let bid_of = |id: TexId| textures.get(&id).map_or(id, |r| r.barrier_id);
    let mut seen: FastSet<TexId> = FastSet::default();
    let mut cleared: FastSet<TexId> = FastSet::default();
    for (p_idx, p) in plan.passes.iter().enumerate() {
        if p.kind == PassKind::Sync || clear_fold.skips(p_idx) {
            continue;
        }
        for &t in plan.reads_of(p) {
            seen.insert(bid_of(t));
        }
        for &t in &plan.all_writes()[p.write_range()] {
            seen.insert(bid_of(t));
        }
        if let Some(imgs) = pass_images.get(p_idx) {
            for &t in imgs.reads.iter().chain(&imgs.writes) {
                seen.insert(bid_of(t));
            }
        }
        for cmd_idx in p.cmds.clone() {
            match frame.cmds.get(cmd_idx as usize) {
                Some(Cmd::Copy { src, dst }) => {
                    if let Some(t) = src {
                        seen.insert(bid_of(*t));
                    }
                    if let Some(t) = dst {
                        seen.insert(bid_of(*t));
                    }
                }
                Some(Cmd::Downsample { src, dst }) => {
                    seen.insert(bid_of(*src));
                    seen.insert(bid_of(*dst));
                }
                Some(Cmd::Present(t) | Cmd::CpuRead(t)) => {
                    seen.insert(bid_of(*t));
                }
                _ => {}
            }
        }
        if p.kind != PassKind::Render {
            continue;
        }
        for a in plan.attachments_of(p) {
            let bid = bid_of(a.tex);
            if !seen.insert(bid) {
                continue;
            }
            if !matches!(a.slot, Slot::Color(_))
                || (a.load != NvnLoad::Clear && clear_fold.folded_clear(p_idx, a.slot).is_none())
            {
                continue;
            }
            let single_whole = textures.get(&a.tex).is_some_and(|r| {
                r.desc.mip_levels <= 1 && r.desc.slice_count() == 1 && r.desc.depth <= 1
            }) && textures.values().filter(|r| r.barrier_id == bid).count() == 1;
            if single_whole {
                cleared.insert(bid);
            }
        }
    }
    cleared
}

/// The textures that the zeroer cleared and skipped in one frame.
pub(super) struct Zeroer {
    all_fresh: bool,
    skip_cleared: FastSet<TexId>,
    table: Option<ArgumentTable>,
    cleared: u32,
    skipped: u32,
}

impl Zeroer {
    /// Zeroes fresh float colour targets by default, or all fresh non-compressed targets when `all_fresh` (`freshzero`).
    pub(super) fn new(all_fresh: bool) -> Self {
        Self::with_skip(all_fresh, FastSet::default())
    }

    /// Like [`Zeroer::new`], omitting pre-frame clears for barrier IDs in `skip_cleared` when `!all_fresh`.
    pub(super) fn with_skip(all_fresh: bool, skip_cleared: FastSet<TexId>) -> Self {
        Self {
            all_fresh,
            skip_cleared,
            table: None,
            cleared: 0,
            skipped: 0,
        }
    }

    /// Clears `res` when it is a new texture without an upload. True when it was cleared: its next reader needs a
    /// barrier from the fragment stage.
    pub(super) fn zero(&mut self, ctx: &Context, cb: &mut CommandBuffer, res: &Res) -> bool {
        // A texture over guest memory holds the game's bytes: clearing it would clear guest memory.
        if !res.fresh || res.in_place.is_some() {
            return false;
        }
        if !self.all_fresh && self.skip_cleared.contains(&res.barrier_id) {
            return false;
        }
        let d = res.desc;
        if !self.all_fresh && !TextureStore::is_float_color(d.format) {
            return false;
        }
        let class = d.format.class();
        if d.storage == Storage::Memoryless
            || !d.render_target
            || d.format.is_compressed()
            || class == FormatClass::Stencil
        {
            if self.all_fresh {
                self.skipped += 1;
            }
            return false;
        }
        if self.table.is_none() {
            self.table = ArgumentTable::new(ctx, 1, 0).ok();
        }
        let done = self
            .table
            .as_ref()
            .is_some_and(|t| clear_all(cb, t, res).is_ok());
        if done {
            self.cleared += 1;
        } else if self.all_fresh {
            self.skipped += 1;
        }
        done
    }

    /// Prints the line of the frame, on a sampled frame under `rendercond` or `life`.
    pub(super) fn report(&self) {
        if self.all_fresh
            && crate::diag::sampled()
            && (crate::diag("rendercond") || crate::diag("life"))
        {
            eprintln!(
                "DIAG freshzero cleared {} skipped {}",
                self.cleared, self.skipped
            );
        }
    }
}

/// One clear pass for each level, layer and depth plane of `res`.
fn clear_all(cb: &mut CommandBuffer, table: &ArgumentTable, res: &Res) -> Result<()> {
    let d = res.desc;
    let three_d = d.kind == TextureKind::D3;
    for level in 0..d.mip_levels.max(1) {
        let planes = if three_d {
            (d.depth >> level).max(1)
        } else {
            1
        };
        for slice in 0..d.slice_count() {
            let texture = if d.kind == TextureKind::D2 && d.mip_levels <= 1 {
                res.tex.clone()
            } else {
                res.tex.view(&ViewDesc {
                    format: d.format,
                    kind: if three_d {
                        TextureKind::D3
                    } else {
                        TextureKind::D2
                    },
                    first_level: level,
                    level_count: 1,
                    first_slice: slice,
                    slice_count: 1,
                })?
            };
            for plane in 0..planes {
                let mut desc = RenderPassDesc::default();
                if d.format.class() == FormatClass::Color {
                    desc.colors.push(Some(ColorAttachment {
                        texture: texture.clone(),
                        depth_plane: plane,
                        load: LoadAction::Clear,
                        store: StoreAction::Store,
                        clear: [0.0; 4],
                        memoryless: false,
                    }));
                } else {
                    desc.depth = Some(DepthAttachment {
                        texture: texture.clone(),
                        load: LoadAction::Clear,
                        store: StoreAction::Store,
                        clear: 0.0,
                        memoryless: false,
                    });
                    if d.format.has_stencil() {
                        desc.stencil = Some(StencilAttachment {
                            texture: texture.clone(),
                            load: LoadAction::Clear,
                            store: StoreAction::Store,
                            clear: 0,
                            memoryless: false,
                        });
                    }
                }
                cb.begin_render_pass(&desc, table)?.end();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxkit_metal::{Context, Format, Texture, TextureDesc};
    use nxkit_nvn::layout::{Target, TextureDesc as NvnDesc};
    use nxkit_nvn::resource::ResourceTable;
    use nxkit_nvn::space::GpuAddr;

    fn make_res(format: Format, fresh: bool, storage: Storage, render_target: bool) -> Res {
        let ctx = Context::system_default().unwrap();
        let desc = TextureDesc {
            kind: TextureKind::D2,
            width: 32,
            height: 32,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            allow_views: false,
            format,
            shader_read: true,
            shader_write: false,
            render_target,
            storage,
            shader_atomic: false,
        };
        let tex = Texture::new(&ctx, desc).unwrap();
        Res {
            barrier_id: nxkit_nvn::resource::TexId(1),
            tex,
            desc,
            generation: 1,
            scaled: false,
            fresh,
            widened: false,
            guest_address: 0x1000,
            guest_size: 4096,
            scale: 1.0,
            in_place: None,
            reupload: false,
            ensure_sig: (
                NvnDesc {
                    target: Target::D2,
                    format: 0x25,
                    flags: 0,
                    samples: 0,
                    width: 32,
                    height: 32,
                    depth: 1,
                    levels: 1,
                    stride: 0,
                    packaged_block: None,
                },
                1.0f32.to_bits(),
                0,
            ),
            last_used: (0, false),
        }
    }

    #[test]
    fn wants_zero_only_for_fresh_un_uploaded_float_color_render_targets() {
        if Context::system_default().is_err() {
            return;
        }
        let mut table = ResourceTable::new();
        let nvn_desc = NvnDesc {
            target: Target::D2,
            format: 0x25,
            flags: 0,
            samples: 0,
            width: 32,
            height: 32,
            depth: 1,
            levels: 1,
            stride: 0,
            packaged_block: None,
        };
        let id = table
            .create(nvn_desc, GpuAddr::new(0x1000).unwrap())
            .unwrap();
        table.gpu_wrote(id).unwrap();
        let rec = table.get(id).unwrap();
        assert!(TextureStore::wants_zero(
            &make_res(Format::Rg11B10Float, true, Storage::Private, true),
            rec
        ));
        assert!(TextureStore::wants_zero(
            &make_res(Format::Rgba16Float, true, Storage::Private, true),
            rec
        ));
        assert!(!TextureStore::wants_zero(
            &make_res(Format::Rg11B10Float, false, Storage::Private, true),
            rec
        ));
        assert!(!TextureStore::wants_zero(
            &make_res(Format::Rgba8Unorm, true, Storage::Private, true),
            rec
        ));
        assert!(!TextureStore::wants_zero(
            &make_res(Format::Depth32Float, true, Storage::Private, true),
            rec
        ));
        assert!(!TextureStore::wants_zero(
            &make_res(Format::Rg11B10Float, true, Storage::Memoryless, true),
            rec
        ));
    }

    fn make_res_with_mips(id: TexId, mip_levels: u32) -> Res {
        let mut r = make_res(Format::Rg11B10Float, true, Storage::Private, true);
        r.barrier_id = id;
        r.desc.mip_levels = mip_levels;
        r
    }

    #[test]
    fn first_use_clears_skips_clear_first_and_respects_guards() {
        if Context::system_default().is_err() {
            return;
        }
        use nxkit_nvn::analyse::Analyser;
        use nxkit_nvn::frame::{DrawState, RtSet, Span};

        let ctx = Context::system_default().unwrap();
        let nvn_desc = NvnDesc {
            target: Target::D2,
            format: 0x25,
            flags: 0,
            samples: 0,
            width: 32,
            height: 32,
            depth: 1,
            levels: 1,
            stride: 0,
            packaged_block: None,
        };
        let mut table = ResourceTable::new();
        let t_clear = table
            .create(nvn_desc, GpuAddr::new(0x1000).unwrap())
            .unwrap();
        let t_read_first = table
            .create(nvn_desc, GpuAddr::new(0x4000).unwrap())
            .unwrap();
        let t_mips = table
            .create(nvn_desc, GpuAddr::new(0x8000).unwrap())
            .unwrap();

        let rt = |t: TexId| RtSet {
            color: [Some(t), None, None, None, None, None, None, None],
            ..RtSet::default()
        };
        let draw_plain = Cmd::Draw {
            state: DrawState {
                color_write: 1,
                ..DrawState::default()
            },
            reads: Span::default(),
        };
        let frame = Frame {
            cmds: vec![
                // Pass 0 reads t_read_first before it is cleared in pass 2.
                Cmd::Dispatch {
                    reads: Span { start: 0, len: 1 },
                    writes: Span::default(),
                },
                // Pass 1 clears t_clear first.
                Cmd::SetRenderTargets(0),
                Cmd::ClearColor {
                    slot: 0,
                    full: true,
                },
                draw_plain,
                // Pass 2 clears t_read_first, but dispatch already touched it.
                Cmd::SetRenderTargets(1),
                Cmd::ClearColor {
                    slot: 0,
                    full: true,
                },
                draw_plain,
                // Pass 3 clears multi-mip t_mips first.
                Cmd::SetRenderTargets(2),
                Cmd::ClearColor {
                    slot: 0,
                    full: true,
                },
                draw_plain,
            ],
            lists: vec![t_read_first],
            rt_sets: vec![rt(t_clear), rt(t_read_first), rt(t_mips)],
            disabled: Vec::new(),
            counters: Default::default(),
            gates: Vec::new(),
            gpu_conds: Vec::new(),
        };
        let mut plan = PassPlan::default();
        Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
        let mut textures = FastMap::default();
        textures.insert(t_clear, make_res_with_mips(t_clear, 1));
        textures.insert(t_read_first, make_res_with_mips(t_read_first, 1));
        textures.insert(t_mips, make_res_with_mips(t_mips, 4));

        let skip = first_use_clears(&frame, &plan, &textures, &[], &ClearFold::empty());
        assert!(skip.contains(&t_clear));
        assert!(!skip.contains(&t_read_first));
        assert!(!skip.contains(&t_mips));

        let mut ring = nxkit_metal::BatchRing::new(&ctx, 1).unwrap();
        let mut batch = ring.begin(1).unwrap();
        let cb = &mut batch.buffers()[0];
        let mut z = Zeroer::with_skip(false, skip.clone());
        assert!(!z.zero(&ctx, cb, &textures[&t_clear]));
        assert!(z.zero(&ctx, cb, &textures[&t_read_first]));

        // `all_fresh` ignores `skip_cleared`.
        let mut z_all = Zeroer::with_skip(true, skip);
        assert!(z_all.zero(&ctx, cb, &textures[&t_clear]));
    }
}
