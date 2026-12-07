use super::*;
use nxkit_nvn::layout::{Target, TextureDesc};
use nxkit_nvn::space::GpuAddr;

#[test]
fn a_snapshot_keeps_the_record_that_the_table_later_changes() {
    let mut table = ResourceTable::new();
    let desc = TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let id = table.create(desc, GpuAddr::new(0x1000).unwrap()).unwrap();
    let mut frame = Frame::new();
    frame.cmds.push(nxkit_nvn::frame::Cmd::Present(id));
    let snap = Snapshot::capture(
        &frame,
        &PassPlan::default(),
        &FrameDetail::default(),
        &table,
        &Descriptors::new(),
        &[],
        u64::MAX,
    );
    table.finalize(id).unwrap();
    assert!(table.get(id).is_err());
    assert_eq!(snap.record(id).unwrap().id, id);
    assert!(snap.resolve(5).is_err());
}

#[test]
fn for_each_tex_handle_skips_image_only_and_dedups_unresolved() {
    use std::sync::Arc;
    let mut table = ResourceTable::new();
    let desc = TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let t1 = table.create(desc, GpuAddr::new(0x1000).unwrap()).unwrap();
    let t2 = table.create(desc, GpuAddr::new(0x2000).unwrap()).unwrap();
    let mut descriptors = Descriptors::new();
    descriptors
        .add_texture_pool(0, 16, GpuAddr::new(0x3000).unwrap())
        .unwrap();
    descriptors
        .register_texture(&table, 1, t1, Default::default())
        .unwrap();
    descriptors
        .register_texture(&table, 2, t2, Default::default())
        .unwrap();
    let h_tex = Descriptors::handle(1, 0);
    let h_img_only = Descriptors::handle(2, 0);
    let h_missing = Descriptors::handle(9, 0);

    let tex_bind = |stage, slot, handle| crate::detail::TextureBind {
        stage,
        slot,
        handle,
    };
    let detail = FrameDetail {
        draws: vec![Arc::new(crate::detail::DrawDetail {
            textures: vec![
                tex_bind(crate::detail::Stage::Fragment, 0, h_tex),
                tex_bind(crate::detail::Stage::Fragment, 1, h_missing),
                tex_bind(crate::detail::Stage::Fragment, 2, h_missing),
            ],
            ..crate::walk::empty_draw()
        })],
        dispatches: vec![crate::detail::DispatchDetail {
            program: String::new(),
            push: None,
            groups: [1, 1, 1],
            indirect: None,
            ubos: Vec::new(),
            sbufs: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            images: vec![tex_bind(crate::detail::Stage::Compute, 0, h_img_only)],
        }],
        ..Default::default()
    };
    let snap = Snapshot::capture(
        &Frame::new(),
        &PassPlan::default(),
        &detail,
        &table,
        &descriptors,
        &[],
        u64::MAX,
    );
    let mut visited = Vec::new();
    let mut missing = Vec::new();
    assert!(snap.for_each_tex_handle(&mut |h, resolved| match resolved {
        Some((slot, _)) => visited.push((h, slot.texture)),
        None => missing.push(h),
    }));
    assert_eq!(visited, vec![(h_tex, t1)]);
    assert_eq!(missing, vec![h_missing]);
    assert!(snap.resolve(h_img_only).is_ok());

    let from_parts = Snapshot::from_parts(
        Default::default(),
        Default::default(),
        vec![],
        Default::default(),
        None,
        0,
        vec![],
    );
    assert!(!from_parts.for_each_tex_handle(&mut |_, _| {}));
}

#[test]
fn capture_into_resets_epoch_scratch_between_frames() {
    use std::sync::Arc;
    let mut table = ResourceTable::new();
    let desc = TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let t1 = table.create(desc, GpuAddr::new(0x1000).unwrap()).unwrap();
    let t2 = table.create(desc, GpuAddr::new(0x2000).unwrap()).unwrap();
    let mut descriptors = Descriptors::new();
    descriptors
        .add_texture_pool(0, 16, GpuAddr::new(0x3000).unwrap())
        .unwrap();
    descriptors
        .register_texture(&table, 1, t1, Default::default())
        .unwrap();
    descriptors
        .register_texture(&table, 2, t2, Default::default())
        .unwrap();
    let h1 = Descriptors::handle(1, 0);
    let h2 = Descriptors::handle(2, 0);
    let draw = |h| {
        Arc::new(crate::detail::DrawDetail {
            textures: vec![crate::detail::TextureBind {
                stage: crate::detail::Stage::Fragment,
                slot: 0,
                handle: h,
            }],
            ..crate::walk::empty_draw()
        })
    };

    let mut snap = Snapshot::default();
    let mut f1 = Frame::new();
    f1.cmds.push(nxkit_nvn::frame::Cmd::Present(t1));
    let d1 = FrameDetail {
        draws: vec![draw(h1)],
        ..Default::default()
    };
    snap.capture_into(
        &f1,
        &PassPlan::default(),
        &d1,
        &table,
        &descriptors,
        &[],
        u64::MAX,
    );
    assert!(snap.record(t1).is_ok());
    assert!(snap.resolve(h1).is_ok());

    let mut f2 = Frame::new();
    f2.cmds.push(nxkit_nvn::frame::Cmd::Present(t2));
    let d2 = FrameDetail {
        draws: vec![draw(h2)],
        ..Default::default()
    };
    snap.capture_into(
        &f2,
        &PassPlan::default(),
        &d2,
        &table,
        &descriptors,
        &[],
        u64::MAX,
    );
    assert!(snap.record(t1).is_err());
    assert!(snap.record(t2).is_ok());
    assert!(snap.resolve(h1).is_err());
    assert!(snap.resolve(h2).is_ok());

    // Re-capturing frame 1 must still capture t1/h1 cleanly despite prior epochs.
    snap.capture_into(
        &f1,
        &PassPlan::default(),
        &d1,
        &table,
        &descriptors,
        &[],
        u64::MAX,
    );
    assert!(snap.record(t1).is_ok());
    assert!(snap.resolve(h1).is_ok());
    assert!(snap.record(t2).is_err());
}

#[test]
fn the_handle_lists_of_the_walker_give_the_capture_of_the_scan() {
    use crate::detail::{DispatchDetail, DrawDetail, Stage, TextureBind};
    use std::sync::Arc;
    let mut table = ResourceTable::new();
    let desc = TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let mut descriptors = Descriptors::new();
    descriptors
        .add_texture_pool(0, 64, GpuAddr::new(0x9000).unwrap())
        .unwrap();
    for id in 1..=6u32 {
        let t = table
            .create(desc, GpuAddr::new(0x1000 * u64::from(id)).unwrap())
            .unwrap();
        descriptors
            .register_texture(&table, id, t, Default::default())
            .unwrap();
    }
    let h = |id: u32| Descriptors::handle(id, 0);
    let binds = |ids: &[u32]| -> Vec<TextureBind> {
        ids.iter()
            .map(|id| TextureBind {
                stage: Stage::Fragment,
                slot: 0,
                handle: if *id == 0 { 0 } else { h(*id) },
            })
            .collect()
    };
    // Handles 40 to 43 name no texture: the capture lists them as not resolved, in the order of first use.
    let draws: Vec<Arc<DrawDetail>> = [&[1, 41, 0, 2][..], &[2, 1, 40], &[], &[3, 41, 43, 1]]
        .iter()
        .map(|ids| {
            Arc::new(DrawDetail {
                textures: binds(ids),
                ..crate::walk::empty_draw()
            })
        })
        .collect();
    let dispatches: Vec<DispatchDetail> = [&[5, 42, 1][..], &[40, 6, 0]]
        .iter()
        .map(|ids| DispatchDetail {
            program: String::new(),
            push: None,
            groups: [1, 1, 1],
            indirect: None,
            ubos: Vec::new(),
            sbufs: Vec::new(),
            textures: binds(ids),
            samplers: Vec::new(),
            images: binds(&[4, 5]),
        })
        .collect();
    let scanned = FrameDetail {
        draws: draws.clone(),
        dispatches: dispatches.clone(),
        ..FrameDetail::default()
    };
    assert!(scanned.tex_handles().is_none(), "built from its parts");
    // The walker adds a dispatch between the draws.
    let mut listed = FrameDetail::default();
    listed.push_draw(draws[0].clone());
    listed.push_dispatch(dispatches[0].clone());
    for d in &draws[1..] {
        listed.push_draw(d.clone());
    }
    listed.push_dispatch(dispatches[1].clone());
    assert!(listed.tex_handles().is_some());
    let capture = |detail: &FrameDetail| {
        Snapshot::capture(
            &Frame::new(),
            &PassPlan::default(),
            detail,
            &table,
            &descriptors,
            &[],
            u64::MAX,
        )
    };
    let (a, b) = (capture(&scanned), capture(&listed));
    let sorted = |s: &Snapshot| {
        let mut handles: Vec<u64> = s.handles.keys().copied().collect();
        handles.sort_unstable();
        let mut records: Vec<u32> = s.records.keys().map(|id| id.0).collect();
        records.sort_unstable();
        let mut image_only: Vec<u64> = s.image_only.iter().copied().collect();
        image_only.sort_unstable();
        (handles, records, image_only)
    };
    assert_eq!(sorted(&a), sorted(&b));
    assert_eq!(a.unresolved_tex_handles, b.unresolved_tex_handles);
    assert_eq!(
        b.unresolved_tex_handles,
        vec![h(41), h(40), h(43), h(42)],
        "the draws first, then the dispatches"
    );
    assert_eq!(sorted(&b).0, vec![h(1), h(2), h(3), h(4), h(5), h(6)]);
    assert_eq!(
        sorted(&b).2,
        vec![h(4)],
        "handle 5 is a texture of a dispatch too"
    );
}

#[test]
fn index_tex_handles_marks_image_only_and_unresolved_with_nonzero_epoch() {
    use std::sync::Arc;
    let h_tex = Descriptors::handle(1, 0);
    let h_img = Descriptors::handle(2, 0);
    let h_missing = Descriptors::handle(9, 0);
    let tex_bind = |stage, slot, handle| crate::detail::TextureBind {
        stage,
        slot,
        handle,
    };
    let desc = TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let header = nxkit_nvn::tic::Tic::for_texture(
        &desc,
        GpuAddr::new(0x1000).unwrap(),
        nxkit_nvn::tic::TextureView::identity(),
    )
    .unwrap();
    let slot_of = |tex| nxkit_nvn::descriptors::TextureSlot {
        texture: TexId(tex),
        header,
    };
    let mut handles = crate::fastmap::FastMap::default();
    handles.insert(h_tex, (slot_of(1), None));
    handles.insert(h_img, (slot_of(2), None));

    let detail = FrameDetail {
        draws: vec![Arc::new(crate::detail::DrawDetail {
            textures: vec![
                tex_bind(crate::detail::Stage::Fragment, 0, h_tex),
                tex_bind(crate::detail::Stage::Fragment, 1, h_missing),
                tex_bind(crate::detail::Stage::Fragment, 2, h_missing),
            ],
            ..crate::walk::empty_draw()
        })],
        dispatches: vec![crate::detail::DispatchDetail {
            program: String::new(),
            push: None,
            groups: [1, 1, 1],
            indirect: None,
            ubos: Vec::new(),
            sbufs: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            images: vec![tex_bind(crate::detail::Stage::Compute, 0, h_img)],
        }],
        ..Default::default()
    };

    let mut handles_b = crate::fastmap::FastMap::default();
    handles_b.insert(h_tex, (slot_of(3), None));

    let mut snap_a = Snapshot::from_parts(
        Default::default(),
        handles,
        vec![],
        Default::default(),
        None,
        0,
        vec![],
    );
    snap_a.index_tex_handles(&detail);
    let mut snap_b = Snapshot::from_parts(
        Default::default(),
        handles_b,
        vec![],
        Default::default(),
        None,
        0,
        vec![],
    );
    snap_b.index_tex_handles(&detail);

    assert_ne!(snap_a.desc_epoch(), 0);
    assert_ne!(snap_a.desc_epoch(), snap_b.desc_epoch());

    let mut visited = Vec::new();
    let mut missing = Vec::new();
    assert!(
        snap_a.for_each_tex_handle(&mut |h, resolved| match resolved {
            Some((slot, _)) => visited.push((h, slot.texture)),
            None => missing.push(h),
        })
    );
    assert_eq!(visited, vec![(h_tex, TexId(1))]);
    assert_eq!(missing, vec![h_missing]);
}

#[test]
fn live_snapshot_is_not_replay_while_from_parts_is_replay() {
    let table = ResourceTable::new();
    let descriptors = Descriptors::new();
    let frame = Frame::new();
    let plan = PassPlan::default();
    let detail = FrameDetail::default();

    let cap = Snapshot::capture(&frame, &plan, &detail, &table, &descriptors, &[], u64::MAX);
    assert!(!cap.is_replay());

    let mut into = Snapshot::from_parts(
        Default::default(),
        Default::default(),
        vec![],
        Default::default(),
        None,
        0,
        vec![],
    );
    assert!(into.is_replay());

    into.capture_into(&frame, &plan, &detail, &table, &descriptors, &[], u64::MAX);
    assert!(!into.is_replay());
}

#[test]
fn capture_into_uses_pass_plan_reads_and_writes_when_plan_is_nonempty() {
    use nxkit_nvn::frame::{Cmd, DrawState, RtSet, Span};
    let mut table = ResourceTable::new();
    let descriptors = Descriptors::new();
    let desc = TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let t1 = table.create(desc, GpuAddr::new(0x1000).unwrap()).unwrap();
    let t2 = table.create(desc, GpuAddr::new(0x1_0000).unwrap()).unwrap();
    let t3 = table.create(desc, GpuAddr::new(0x2_0000).unwrap()).unwrap();

    let mut frame = Frame::new();
    let r1 = Span {
        start: frame.lists.len() as u32,
        len: 1,
    };
    frame.lists.push(t2);
    let mut rt = RtSet::default();
    rt.color[0] = Some(t1);
    let rt_idx = frame.push_rt_set(rt);
    frame.cmds.push(Cmd::SetRenderTargets(rt_idx));
    frame.cmds.push(Cmd::Draw {
        state: DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads: r1,
    });
    let r2 = Span {
        start: frame.lists.len() as u32,
        len: 1,
    };
    frame.lists.push(t3);
    let w1 = Span {
        start: frame.lists.len() as u32,
        len: 1,
    };
    frame.lists.push(t1);
    frame.cmds.push(Cmd::Dispatch {
        reads: r2,
        writes: w1,
    });

    let mut plan = PassPlan::default();
    let mut analyser = nxkit_nvn::analyse::Analyser::new();
    analyser.analyse(&frame, &table, &mut plan).unwrap();
    assert!(!plan.passes.is_empty());

    // Strip Cmd::Draw / Cmd::Dispatch reads from a cloned frame so capture_into proves it sourced t1/t2/t3 via plan.
    let mut empty_cmds_frame = Frame::new();
    empty_cmds_frame.cmds.push(Cmd::Draw {
        state: Default::default(),
        reads: Span::default(),
    });

    let mut snap = Snapshot::capture(
        &empty_cmds_frame,
        &plan,
        &FrameDetail::default(),
        &table,
        &descriptors,
        &[],
        u64::MAX,
    );
    assert!(snap.record(t1).is_ok());
    assert!(snap.record(t2).is_ok());
    assert!(snap.record(t3).is_ok());

    snap.capture_into(
        &empty_cmds_frame,
        &plan,
        &FrameDetail::default(),
        &table,
        &descriptors,
        &[],
        u64::MAX,
    );
    assert!(snap.record(t1).is_ok());
    assert!(snap.record(t2).is_ok());
    assert!(snap.record(t3).is_ok());
}
