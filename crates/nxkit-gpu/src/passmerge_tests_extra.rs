use super::*;

#[test]
fn ro_depth_head_merges_depthless_tail_unless_it_samples_depth_or_tests_depth() {
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        return;
    };
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let td = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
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
    let mut textures = FastMap::default();
    for i in 0..2u64 {
        let id = table
            .create(
                td,
                nxkit_nvn::space::GpuAddr::new(0x10_000 + i * 0x1_0000).unwrap(),
            )
            .unwrap();
        textures.insert(id, dummy_res(&ctx, id, i));
    }
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let ds0 = nxkit_nvn::frame::DrawState {
        color_write: 1,
        blend: true,
        depth_test: true,
        ..Default::default()
    };
    let ds = nxkit_nvn::frame::DrawState {
        color_write: 1,
        blend: true,
        ..Default::default()
    };
    // Pass 0: Color(0)=0, Depth=1 (RO)
    let mut rt0 = nxkit_nvn::frame::RtSet::default();
    rt0.color[0] = Some(TexId(0));
    rt0.depth = Some(TexId(1));
    let rti0 = rec.push_rt_set(rt0);
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::Draw {
        state: ds0,
        reads: Default::default(),
    });
    // Pass 1: Color(0)=0 only, no depth ops -> must merge into Pass 0
    let mut rt1 = nxkit_nvn::frame::RtSet::default();
    rt1.color[0] = Some(TexId(0));
    let rti1 = rec.push_rt_set(rt1);
    rec.cmds.push(Cmd::SetRenderTargets(rti1));
    rec.cmds.push(Cmd::Draw {
        state: ds,
        reads: Default::default(),
    });

    let mut frame = Frame::default();
    frame.append(&rec);
    let mut p = PassPlan::default();
    nxkit_nvn::analyse::Analyser::new()
        .analyse(&frame, &table, &mut p)
        .unwrap();
    assert_eq!(p.passes.len(), 2);
    assert!(!same_touched_attachments(
        p.attachments_of(&p.passes[0]),
        p.attachments_of(&p.passes[1]),
    ));
    let detail = FrameDetail {
        draws: vec![dummy_draw(), dummy_draw()],
        ..Default::default()
    };
    let mut reads = ReadsScratch::default();
    reads.passes.resize(p.passes.len(), Default::default());

    let depth_ro = vec![true, false];
    let programs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let res = plan(
        &frame,
        &p,
        &detail,
        &crate::ordinal::ordinals(&frame),
        &textures,
        &programs,
        &mut Default::default(),
        &reads,
        &vec![Default::default(); p.passes.len()],
        &ClearFold::empty(),
        &|_, _| false,
        &[],
        &[],
        &depth_ro,
        true,
    );
    assert_eq!(res.merged, 1, "Pass 1 should merge into RO-depth Pass 0");
    assert_eq!(res.tails(0), &[1]);
    assert_eq!(res.order, vec![0]);
    assert!(crate::barriers::depth::tail_keeps_depth_ro(
        &p, &depth_ro, 1
    ));

    // Negative guards via `can_merge`:
    let fa = PassFacts {
        kind: PassKind::Render,
        eligible: true,
        ro_depth_tex: Some(TexId(1)),
        all_writes: vec![TexId(0)],
        ..Default::default()
    };
    let fb_reads_depth = PassFacts {
        kind: PassKind::Render,
        eligible: true,
        no_depth_ops: true,
        shader_reads: vec![TexId(1)],
        ..Default::default()
    };
    assert!(!can_merge(&p, &fa, 0, &fb_reads_depth, 1));
    let fb_uses_depth = PassFacts {
        kind: PassKind::Render,
        eligible: true,
        no_depth_ops: false,
        ..Default::default()
    };
    assert!(!can_merge(&p, &fa, 0, &fb_uses_depth, 1));
}

#[test]
fn tupscale_pinned_pass_stays_anchored_while_neighbors_merge() {
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        return;
    };
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let mdesc = nxkit_metal::TextureDesc::render_target_2d(32, 32, nxkit_metal::Format::Rgba8Unorm);
    let td = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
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
    let mut textures = FastMap::default();
    for i in 0..4u64 {
        let id = table
            .create(
                td,
                nxkit_nvn::space::GpuAddr::new(0x10_000 + i * 0x1_0000).unwrap(),
            )
            .unwrap();
        let tex = nxkit_metal::Texture::new(&ctx, mdesc).unwrap();
        textures.insert(
            id,
            Res {
                barrier_id: id,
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
                ensure_sig: (td, 1.0f32.to_bits(), 0),
                last_used: (u64::MAX, false),
            },
        );
    }
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let ds = nxkit_nvn::frame::DrawState {
        color_write: 1,
        blend: true,
        ..Default::default()
    };
    // Passes: 0(T0), 1(T1), 2(T0 - merges into 0), 3(T2 - pinned anchor!), 4(T0 - blocked by anchor 3), 5(T3), 6(T0 - merges into 4).
    for tid in [0u32, 1, 0, 2, 0, 3, 0] {
        let mut rt = nxkit_nvn::frame::RtSet::default();
        rt.color[0] = Some(TexId(tid));
        let rti = rec.push_rt_set(rt);
        rec.cmds.push(Cmd::SetRenderTargets(rti));
        rec.cmds.push(Cmd::Draw {
            state: ds,
            reads: Default::default(),
        });
    }
    let mut frame = Frame::default();
    frame.append(&rec);
    let mut p = PassPlan::default();
    nxkit_nvn::analyse::Analyser::new()
        .analyse(&frame, &table, &mut p)
        .unwrap();
    let mut detail = FrameDetail::default();
    detail.draws.resize_with(7, dummy_draw);
    let mut reads = ReadsScratch::default();
    reads.passes.resize(p.passes.len(), Default::default());
    let programs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let pinned = vec![false, false, false, true, false, false, false];
    let res = plan(
        &frame,
        &p,
        &detail,
        &crate::ordinal::ordinals(&frame),
        &textures,
        &programs,
        &mut Default::default(),
        &reads,
        &vec![Default::default(); p.passes.len()],
        &ClearFold::empty(),
        &|_, _| false,
        &pinned,
        &[],
        &[],
        true,
    );
    assert_eq!(res.tails(0), &[2]);
    assert!(res.tails(3).is_empty());
    assert_eq!(res.tails(4), &[6]);
    assert_eq!(res.order, vec![1, 0, 3, 5, 4]);
}
