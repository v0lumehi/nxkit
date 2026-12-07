use super::*;
use crate::detail::{ClearDetail, DrawArgs, DrawDetail, ProgramRef, RasterDetail, TextureBind};
use crate::ordinal::ordinals;
use crate::snapshot::Snapshot;
use nxkit_nvn::analyse::Analyser;
use nxkit_nvn::frame::{ClearKeeps, Cmd, CmdStream, DrawState, RtSet};
use nxkit_nvn::layout::{Target, TextureDesc};
use nxkit_nvn::resource::{ResourceTable, TexId};
use nxkit_nvn::space::GpuAddr;
use std::sync::Arc;

fn tex_desc() -> TextureDesc {
    TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 64,
        height: 64,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    }
}

fn empty_draw_with_reads(reads: Vec<TextureBind>) -> Arc<DrawDetail> {
    Arc::new(DrawDetail {
        program: ProgramRef {
            vertex: Arc::from("v"),
            fragment: Some(Arc::from("f")),
            task: None,
            mesh: None,
            geometry: None,
        },
        push: None,
        blend: Default::default(),
        write_masks: [0xf; 8],
        depth_stencil: Default::default(),
        raster: RasterDetail::default(),
        topology: 4,
        attributes: Vec::new(),
        streams: Vec::new(),
        args: DrawArgs::Arrays {
            first: 0,
            count: 3,
            instances: 1,
            base_instance: 0,
        },
        ubos: Vec::new(),
        sbufs: Vec::new(),
        has_snapshot: false,
        textures: reads,
        tex_gen: 0,
        frag_tex_start: 0,
        samplers: Vec::new(),
        images: Vec::new(),
        dynamic: Default::default(),
        capture: None,
        feedback_input: false,
    })
}

fn setup_tex_res(table: &mut ResourceTable, count: u64) -> (FastMap<TexId, Res>, Snapshot) {
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        // Tests below only inspect texture metadata/res map without touching Metal commands;
        // if no Metal device exists (e.g. headless VM), skip via caller guard.
        return (FastMap::default(), Snapshot::default());
    };
    let mut map = FastMap::default();
    let mdesc = nxkit_metal::TextureDesc::render_target_2d(64, 64, nxkit_metal::Format::Rgba8Unorm);
    for i in 0..count {
        let tid = table
            .create(tex_desc(), GpuAddr::new(0x10_000 + i * 0x1_0000).unwrap())
            .unwrap();
        let tex = nxkit_metal::Texture::new(&ctx, mdesc).unwrap();
        map.insert(
            tid,
            Res {
                barrier_id: tid,
                tex,
                desc: mdesc,
                generation: 1,
                scaled: false,
                fresh: false,
                widened: false,
                guest_address: 0x10_000 + i * 0x1_0000,
                guest_size: 0x1_0000,
                scale: 1.0,
                in_place: None,
                reupload: false,
                ensure_sig: (tex_desc(), 1.0f32.to_bits(), 0),
                last_used: (u64::MAX, false),
            },
        );
    }
    (map, Snapshot::default())
}

#[test]
fn folds_standalone_full_clear_into_later_load_pass_and_drops_dead_clear() {
    let mut table = ResourceTable::new();
    let (textures, snap) = setup_tex_res(&mut table, 3);
    if textures.is_empty() {
        return;
    }
    let t0 = TexId(0);
    let t1 = TexId(1);
    let t2 = TexId(2);
    let mut rec = CmdStream::new();
    // Pass A: standalone full clear of t0 (cmds 0..2).
    let mut rt0 = RtSet::default();
    rt0.color[0] = Some(t0);
    let rti0 = rec.push_rt_set(rt0);
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: true,
    });
    // Pass B: unrelated draw on t1 (keeps t0 untouched).
    let mut rt1 = RtSet::default();
    rt1.color[0] = Some(t1);
    let rti1 = rec.push_rt_set(rt1);
    rec.cmds.push(Cmd::SetRenderTargets(rti1));
    let empty = rec.push_list(&[]);
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: empty,
    });
    // Pass C: loads t0 (blended draw on t0).
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            blend: true,
            ..Default::default()
        },
        reads: empty,
    });
    // Pass D: standalone full clear of t2, immediately overwritten by full clear + draw in Pass E (-> StoreAction::DontCare).
    let mut rt2 = RtSet::default();
    rt2.color[0] = Some(t2);
    let rti2 = rec.push_rt_set(rt2);
    rec.cmds.push(Cmd::SetRenderTargets(rti2));
    rec.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: true,
    });
    rec.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: true,
    });
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: empty,
    });

    let mut frame = Frame::default();
    frame.append(&rec);
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let ords = ordinals(&frame);
    let detail = FrameDetail {
        draws: vec![
            empty_draw_with_reads(vec![]),
            empty_draw_with_reads(vec![]),
            empty_draw_with_reads(vec![]),
        ],
        clears: vec![
            ClearDetail {
                color: [1.0, 0.25, 0.5, 1.0],
                ..Default::default()
            },
            ClearDetail::default(),
            ClearDetail::default(),
        ],
        ..Default::default()
    };

    let cf = super::plan(
        &frame,
        &plan,
        &detail,
        &ords,
        &textures,
        None,
        &snap,
        &[],
        |_| false,
        &FastSet::default(),
        true,
    );
    assert!(cf.skips(0), "standalone clear pass 0 folded into pass 2");
    assert!(!cf.skips(1), "draw pass 1 stays");
    assert!(!cf.skips(2), "target draw pass 2 stays");
    assert!(cf.skips(3), "dead DontCare clear pass 3 dropped");
    assert!(!cf.skips(4), "overwriting pass 4 stays");
    assert_eq!(cf.folded_clear(2, Slot::Color(0)), Some(1));
    assert_eq!(cf.skipped_passes(), 2);
    assert_eq!(cf.folded_count(), 1);
}

#[test]
fn does_not_fold_when_sampled_or_partial_or_reads_pool() {
    let mut table = ResourceTable::new();
    let (textures, snap) = setup_tex_res(&mut table, 2);
    if textures.is_empty() {
        return;
    }
    let t0 = TexId(0);
    let t1 = TexId(1);
    let mut rec = CmdStream::new();
    let mut rt0 = RtSet::default();
    rt0.color[0] = Some(t0);
    let rti0 = rec.push_rt_set(rt0);
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: true,
    });
    let mut rt1 = RtSet::default();
    rt1.color[0] = Some(t1);
    let rti1 = rec.push_rt_set(rt1);
    rec.cmds.push(Cmd::SetRenderTargets(rti1));
    let reads_t0 = rec.push_list(&[t0]);
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: reads_t0,
    });
    let empty = rec.push_list(&[]);
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            blend: true,
            ..Default::default()
        },
        reads: empty,
    });

    let mut frame = Frame::default();
    frame.append(&rec);
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let ords = ordinals(&frame);
    let detail = FrameDetail {
        draws: vec![empty_draw_with_reads(vec![]), empty_draw_with_reads(vec![])],
        clears: vec![ClearDetail::default()],
        ..Default::default()
    };

    // Pass 1 samples t0 before pass 2 -> must NOT fold pass 0!
    let mut cf = super::plan(
        &frame,
        &plan,
        &detail,
        &ords,
        &textures,
        None,
        &snap,
        &[],
        |_| false,
        &FastSet::default(),
        true,
    );
    assert_eq!(cf.skipped_passes(), 0);
    assert_eq!(cf.folded_count(), 0);

    // Partial clear or disabled (`enabled = false`) must not fold.
    let mut rec2 = CmdStream::new();
    let r2i0 = rec2.push_rt_set(rt0);
    rec2.cmds.push(Cmd::SetRenderTargets(r2i0));
    rec2.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: false,
    });
    let r2i1 = rec2.push_rt_set(rt1);
    rec2.cmds.push(Cmd::SetRenderTargets(r2i1));
    let e2 = rec2.push_list(&[]);
    rec2.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: e2,
    });
    let mut frame2 = Frame::default();
    frame2.append(&rec2);
    let mut plan2 = PassPlan::default();
    Analyser::new()
        .analyse(&frame2, &table, &mut plan2)
        .unwrap();
    let ords2 = ordinals(&frame2);
    cf = super::plan(
        &frame2,
        &plan2,
        &detail,
        &ords2,
        &textures,
        None,
        &snap,
        &[],
        |_| false,
        &FastSet::default(),
        true,
    );
    assert_eq!(cf.skipped_passes(), 0);
    cf = super::plan(
        &frame2,
        &plan2,
        &detail,
        &ords2,
        &textures,
        None,
        &snap,
        &[],
        |_| false,
        &FastSet::default(),
        false,
    );
    assert_eq!(cf.skipped_passes(), 0);
}

#[test]
fn folds_multi_attachment_clear_into_distinct_target_passes() {
    let mut table = ResourceTable::new();
    let (textures, snap) = setup_tex_res(&mut table, 2);
    if textures.is_empty() {
        return;
    }
    let c0 = TexId(0);
    let d0 = TexId(1);
    let mut rec = CmdStream::new();
    let mut rt_both = RtSet::default();
    rt_both.color[0] = Some(c0);
    rt_both.depth = Some(d0);
    let rti_both = rec.push_rt_set(rt_both);
    rec.cmds.push(Cmd::SetRenderTargets(rti_both));
    rec.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: true,
    });
    rec.cmds.push(Cmd::ClearDepthStencil {
        full: true,
        keeps: ClearKeeps::Nothing,
    });
    let empty = rec.push_list(&[]);
    let mut rt_c = RtSet::default();
    rt_c.color[0] = Some(c0);
    let rti_c = rec.push_rt_set(rt_c);
    rec.cmds.push(Cmd::SetRenderTargets(rti_c));
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            blend: true,
            ..Default::default()
        },
        reads: empty,
    });
    let rt_d = RtSet {
        depth: Some(d0),
        ..Default::default()
    };
    let rti_d = rec.push_rt_set(rt_d);
    rec.cmds.push(Cmd::SetRenderTargets(rti_d));
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            depth_test: true,
            depth_write: true,
            ..Default::default()
        },
        reads: empty,
    });

    let mut frame = Frame::default();
    frame.append(&rec);
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let ords = ordinals(&frame);
    let detail = FrameDetail {
        draws: vec![empty_draw_with_reads(vec![]), empty_draw_with_reads(vec![])],
        clears: vec![
            ClearDetail {
                color: [0.2, 0.4, 0.6, 1.0],
                ..Default::default()
            },
            ClearDetail {
                depth: 0.75,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let cf = super::plan(
        &frame,
        &plan,
        &detail,
        &ords,
        &textures,
        None,
        &snap,
        &[],
        |_| false,
        &FastSet::default(),
        true,
    );
    assert!(cf.skips(0), "standalone C+D clear pass skipped");
    assert_eq!(cf.folded_clear(1, Slot::Color(0)), Some(1));
    assert_eq!(cf.folded_clear(2, Slot::Depth), Some(2));
}

#[test]
fn tex_pool_pass_blocks_only_when_target_is_published_in_between() {
    let mut table = ResourceTable::new();
    let (textures, snap) = setup_tex_res(&mut table, 2);
    if textures.is_empty() {
        return;
    }
    let t0 = TexId(0);
    let t1 = TexId(1);
    let mut rec = CmdStream::new();
    let mut rt0 = RtSet::default();
    rt0.color[0] = Some(t0);
    // Pass 0: standalone full clear of t0.
    let rti0 = rec.push_rt_set(rt0);
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::ClearColor {
        slot: 0,
        full: true,
    });
    // Pass 1: unrelated pass on t1 (may bind tex_pool).
    let mut rt1 = RtSet::default();
    rt1.color[0] = Some(t1);
    let rti1 = rec.push_rt_set(rt1);
    rec.cmds.push(Cmd::SetRenderTargets(rti1));
    let empty = rec.push_list(&[]);
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: empty,
    });
    // Pass 2: loads t0.
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            blend: true,
            ..Default::default()
        },
        reads: empty,
    });
    // Pass 3: another unrelated pass on t1 after pass 2.
    rec.cmds.push(Cmd::SetRenderTargets(rti1));
    rec.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: empty,
    });

    let mut frame = Frame::default();
    frame.append(&rec);
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let ords = ordinals(&frame);
    let detail = FrameDetail {
        draws: vec![
            empty_draw_with_reads(vec![]),
            empty_draw_with_reads(vec![]),
            empty_draw_with_reads(vec![]),
        ],
        clears: vec![ClearDetail::default()],
        ..Default::default()
    };

    let mut pub_t0 = FastSet::default();
    pub_t0.insert(t0);
    let mut pub_t1 = FastSet::default();
    pub_t1.insert(t1);

    // 1. Intervening tex_pool pass 1 + t0 published -> must NOT fold.
    let flags_1 = [false, true, false, false];
    let cf_block = super::plan(
        &frame,
        &plan,
        &detail,
        &ords,
        &textures,
        None,
        &snap,
        &[],
        |i| flags_1.get(i).copied().unwrap_or(false),
        &pub_t0,
        true,
    );
    assert_eq!(cf_block.skipped_passes(), 0);
    assert_eq!(cf_block.folded_count(), 0);

    // 2. Intervening tex_pool pass 1 + t0 NOT published -> DOES fold.
    let cf_unpub = super::plan(
        &frame,
        &plan,
        &detail,
        &ords,
        &textures,
        None,
        &snap,
        &[],
        |i| flags_1.get(i).copied().unwrap_or(false),
        &pub_t1,
        true,
    );
    assert!(cf_unpub.skips(0));
    assert_eq!(cf_unpub.folded_clear(2, Slot::Color(0)), Some(1));

    // 3. Later tex_pool pass 3 (after pass 2) + t0 published -> DOES fold.
    let flags_3 = [false, false, false, true];
    let cf_later = super::plan(
        &frame,
        &plan,
        &detail,
        &ords,
        &textures,
        None,
        &snap,
        &[],
        |i| flags_3.get(i).copied().unwrap_or(false),
        &pub_t0,
        true,
    );
    assert!(cf_later.skips(0));
    assert_eq!(cf_later.folded_clear(2, Slot::Color(0)), Some(1));
}

#[test]
fn clear_covers_full_checks_scissor_and_write_masks() {
    let full_color = Cmd::ClearColor {
        slot: 0,
        full: false,
    };
    let mut cd = ClearDetail {
        scissor: Some([0, 0, 960, 544]),
        color_mask: 0xf,
        depth_write: true,
        stencil_mask: 0xff,
        ..Default::default()
    };
    assert!(super::clear_covers_full(full_color, &cd, [960, 544], false));
    cd.scissor = Some([0, 0, 959, 544]);
    assert!(!super::clear_covers_full(
        full_color,
        &cd,
        [960, 544],
        false
    ));
    cd.scissor = Some([0, 0, 960, 544]);
    cd.color_mask = 0x7;
    assert!(!super::clear_covers_full(
        full_color,
        &cd,
        [960, 544],
        false
    ));

    let keep_stencil = Cmd::ClearDepthStencil {
        full: false,
        keeps: ClearKeeps::Stencil,
    };
    cd.stencil_mask = 0;
    assert!(super::clear_covers_full(
        keep_stencil,
        &cd,
        [960, 544],
        true
    ));
    let clear_both = Cmd::ClearDepthStencil {
        full: false,
        keeps: ClearKeeps::Nothing,
    };
    assert!(!super::clear_covers_full(clear_both, &cd, [960, 544], true));
    cd.stencil_mask = 0xff;
    assert!(super::clear_covers_full(clear_both, &cd, [960, 544], true));
}
