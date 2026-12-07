//! Read-only depth/stencil attachment detection for barriers, pass merging, and store actions.

use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{LoadAction, Pass, PassKind, PassPlan, Slot};
use nxkit_nvn::resource::TexId;

use crate::clearfold::ClearFold;
use crate::detail::{DrawDetail, FrameDetail};
use crate::fastmap::FastMap;
use crate::ordinal::Ordinal;
use crate::textures::Res;

fn draw_range(ords: &[Ordinal], p: &Pass) -> std::ops::Range<u32> {
    let first = ords.get(p.cmds.start as usize).map_or(0, |o| o.draw);
    let end = ords
        .get(p.cmds.end as usize)
        .map_or(first, |o| o.draw)
        .max(first);
    first..end
}

fn draw_is_depth_ro(d: &DrawDetail, has_stencil: bool) -> bool {
    if d.depth_stencil.depth_write {
        return false;
    }
    if !has_stencil || !d.depth_stencil.stencil_test {
        return true;
    }
    d.depth_stencil.front.write_mask == 0 && d.depth_stencil.back.write_mask == 0
}

/// True when merged tail pass `tail_idx` preserves a head pass's read-only `Slot::Depth` attachment.
pub(crate) fn tail_keeps_depth_ro(plan: &PassPlan, depth_ro: &[bool], tail_idx: usize) -> bool {
    if depth_ro.get(tail_idx).copied().unwrap_or(false) {
        return true;
    }
    plan.passes.get(tail_idx).is_some_and(|p| {
        plan.attachments_of(p)
            .iter()
            .all(|a| a.is_untouched() || a.slot != Slot::Depth)
    })
}

/// Marks render passes whose `Slot::Depth` attachment is never cleared or written by any command or draw.
pub(crate) fn readonly_depth_passes(
    frame: &Frame,
    plan: &PassPlan,
    detail: &FrameDetail,
    ords: &[Ordinal],
    textures: &FastMap<TexId, Res>,
    clear_fold: &ClearFold,
) -> Vec<bool> {
    plan.passes
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            if p.kind != PassKind::Render || clear_fold.skips(idx) {
                return false;
            }
            let Some(att) = plan
                .attachments_of(p)
                .iter()
                .find(|a| !a.is_untouched() && a.slot == Slot::Depth)
            else {
                return false;
            };
            if att.load == LoadAction::Clear || clear_fold.folded_clear(idx, Slot::Depth).is_some()
            {
                return false;
            }
            if p.cmds.clone().any(|c| {
                matches!(
                    frame.cmds.get(c as usize),
                    Some(Cmd::ClearDepthStencil { .. })
                )
            }) {
                return false;
            }
            let has_stencil = textures
                .get(&att.tex)
                .is_none_or(|r| r.desc.format.has_stencil());
            draw_range(ords, p).all(|n| {
                detail
                    .draws
                    .get(n as usize)
                    .is_some_and(|d| draw_is_depth_ro(d, has_stencil))
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxkit_nvn::analyse::Analyser;
    use nxkit_nvn::frame::{ClearKeeps, CmdStream, DrawState, RtSet};
    use nxkit_nvn::layout::{Target, TextureDesc};
    use nxkit_nvn::resource::ResourceTable;
    use nxkit_nvn::space::GpuAddr;

    fn mk_draw(
        depth_write: bool,
        stencil_test: bool,
        write_mask: u8,
    ) -> std::sync::Arc<DrawDetail> {
        let mut ds = crate::detail::DepthStencilDetail {
            depth_test: true,
            depth_write,
            stencil_test,
            ..Default::default()
        };
        ds.front.write_mask = write_mask;
        ds.back.write_mask = write_mask;
        std::sync::Arc::new(DrawDetail {
            program: crate::detail::ProgramRef {
                vertex: std::sync::Arc::from(""),
                fragment: None,
                task: None,
                mesh: None,
                geometry: None,
            },
            push: None,
            blend: Default::default(),
            write_masks: [0xf; 8],
            depth_stencil: ds,
            raster: Default::default(),
            topology: 4,
            attributes: Vec::new(),
            streams: Vec::new(),
            args: crate::detail::DrawArgs::Arrays {
                first: 0,
                count: 3,
                instances: 1,
                base_instance: 0,
            },
            ubos: Vec::new(),
            sbufs: Vec::new(),
            has_snapshot: false,
            textures: Vec::new(),
            tex_gen: 0,
            frag_tex_start: 0,
            samplers: Vec::new(),
            images: Vec::new(),
            dynamic: Default::default(),
            capture: None,
            feedback_input: false,
        })
    }

    #[test]
    fn classifies_depth_ro_and_writing_passes() {
        let mut table = ResourceTable::new();
        let desc = TextureDesc {
            target: Target::D2,
            format: 0x13,
            flags: 0,
            samples: 0,
            width: 8,
            height: 8,
            depth: 1,
            levels: 1,
            stride: 0,
            packaged_block: None,
        };
        let depth = table
            .create(desc, GpuAddr::new(0x10_0000).unwrap())
            .unwrap();
        let color = table
            .create(desc, GpuAddr::new(0x20_0000).unwrap())
            .unwrap();

        let mut rec = CmdStream::new();
        let mut rt = RtSet::default();
        rt.color[0] = Some(color);
        rt.depth = Some(depth);
        let rti0 = rec.push_rt_set(rt);
        rec.cmds.push(Cmd::SetRenderTargets(rti0));
        // Pass 0: clears depth + draws with depth_write.
        rec.cmds.push(Cmd::ClearDepthStencil {
            full: true,
            keeps: ClearKeeps::Nothing,
        });
        rec.cmds.push(Cmd::Draw {
            state: DrawState {
                color_write: 1,
                depth_write: true,
                depth_test: true,
                ..Default::default()
            },
            reads: Default::default(),
        });
        // Force pass break via Copy, then Pass 1: reads depth only (depth_write = false, stencil_test = false).
        rec.cmds.push(Cmd::Copy {
            src: Some(color),
            dst: None,
        });
        let mut rt1 = rt;
        rt1.color[0] = Some(color);
        let rti1 = rec.push_rt_set(rt1);
        rec.cmds.push(Cmd::SetRenderTargets(rti1));
        rec.cmds.push(Cmd::Draw {
            state: DrawState {
                color_write: 1,
                depth_write: false,
                depth_test: true,
                ..Default::default()
            },
            reads: Default::default(),
        });
        // Force pass break via Copy, then Pass 2: stencil test on with zero write mask -> still ro.
        rec.cmds.push(Cmd::Copy {
            src: Some(color),
            dst: None,
        });
        rec.cmds.push(Cmd::SetRenderTargets(rti1));
        rec.cmds.push(Cmd::Draw {
            state: DrawState {
                color_write: 1,
                depth_write: false,
                depth_test: true,
                stencil_test: true,
                ..Default::default()
            },
            reads: Default::default(),
        });
        // Force pass break via Copy, then Pass 3: stencil test on with non-zero write mask -> NOT ro.
        rec.cmds.push(Cmd::Copy {
            src: Some(color),
            dst: None,
        });
        rec.cmds.push(Cmd::SetRenderTargets(rti1));
        rec.cmds.push(Cmd::Draw {
            state: DrawState {
                color_write: 1,
                depth_write: false,
                depth_test: true,
                stencil_test: true,
                ..Default::default()
            },
            reads: Default::default(),
        });

        let mut frame = Frame::default();
        frame.append(&rec);
        let mut plan = PassPlan::default();
        Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
        let ords = crate::ordinal::ordinals(&frame);
        let detail = FrameDetail {
            draws: vec![
                mk_draw(true, false, 0),
                mk_draw(false, false, 0),
                mk_draw(false, true, 0),
                mk_draw(false, true, 0xff),
            ],
            ..Default::default()
        };
        let render_passes: Vec<usize> = plan
            .passes
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.kind == PassKind::Render).then_some(i))
            .collect();
        assert_eq!(render_passes.len(), 4);
        let ro = readonly_depth_passes(
            &frame,
            &plan,
            &detail,
            &ords,
            &FastMap::default(),
            &ClearFold::empty(),
        );
        assert!(
            !ro[render_passes[0]],
            "clearing/depth-writing pass is not ro"
        );
        assert!(ro[render_passes[1]], "depth-read-only pass must be ro");
        assert!(ro[render_passes[2]], "zero-mask stencil pass must be ro");
        assert!(!ro[render_passes[3]], "stencil-writing pass is not ro");
    }

    #[test]
    fn readonly_depth_keeps_raw_and_war_without_serializing_two_ro_readers() {
        use super::super::BarrierState;
        use crate::fastmap::FastSet;
        use nxkit_metal::Stages;
        use nxkit_nvn::frame::TargetView;
        use nxkit_nvn::passes::{AttachmentPlan, Boundary, StoreAction};

        let depth_att = |load: LoadAction| {
            AttachmentPlan::from_parts(
                TexId(0),
                Slot::Depth,
                TargetView::from_words([0x0003u32, 0, 0, 0]),
                0,
                load,
                StoreAction::Store,
                false,
                false,
                ClearKeeps::Nothing,
                32,
            )
        };
        let color_att = |id: TexId| {
            AttachmentPlan::from_parts(
                id,
                Slot::Color(0),
                TargetView::from_words([0x0003u32, 0, 0, 0]),
                0,
                LoadAction::Clear,
                StoreAction::Store,
                false,
                false,
                ClearKeeps::Nothing,
                32,
            )
        };
        let frame = Frame::default();
        let plan = PassPlan::from_parts(
            vec![
                Pass::from_parts(PassKind::Render, Boundary::Start, 0..0, 0..2, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..4, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 4..6, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 6..8, 0..0, 0..0),
            ],
            vec![
                color_att(TexId(1)),
                depth_att(LoadAction::Clear),
                color_att(TexId(2)),
                depth_att(LoadAction::Load),
                color_att(TexId(3)),
                depth_att(LoadAction::Load),
                color_att(TexId(4)),
                depth_att(LoadAction::Clear),
            ],
            Vec::new(),
            Vec::new(),
            Default::default(),
        );
        let single: FastSet<TexId> = (0..5).map(TexId).collect();
        let mut state = BarrierState::default();
        let barriers = state.plan_ordered(
            &frame,
            &plan,
            &FastMap::default(),
            None,
            &[],
            &FastSet::default(),
            &ClearFold::empty(),
            &[0, 1, 2, 3],
            &FastMap::default(),
            &[false; 4],
            &[false, true, true, false],
            &single,
        );
        assert!(barriers.before[1].is_none());
        assert_eq!(barriers.wait_fences[1].len(), 1);
        assert_eq!(barriers.wait_fences[1][0].prod_exec, 0);
        assert_eq!(barriers.signal_fences[0][0].after, Stages::FRAGMENT);
        assert!(
            barriers.before[2].is_none(),
            "second ro_depth reader waits on Pass 0 fence (not Pass 1)"
        );
        assert_eq!(barriers.wait_fences[2].len(), 1);
        assert_eq!(barriers.wait_fences[2][0].prod_exec, 0);
        assert_eq!(barriers.nearest_exec[2], Some(0));
        assert!(
            barriers.before[3].is_none(),
            "subsequent depth writer inserts WAR fences against prior depth readers"
        );
        assert_eq!(barriers.wait_fences[3].len(), 2);
        let prods: Vec<usize> = barriers.wait_fences[3]
            .iter()
            .map(|w| w.prod_exec)
            .collect();
        assert!(prods.contains(&1) && prods.contains(&2));
    }
}
