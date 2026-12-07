use super::*;
use nxkit_nvn::frame::Cmd;

fn facts(reads: &[u32], writes: &[u32], shader_reads: &[u32]) -> PassFacts {
    let sort_vec = |xs: &[u32]| {
        let mut v: Vec<TexId> = xs.iter().copied().map(TexId).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    PassFacts {
        eligible: true,
        all_reads: sort_vec(reads),
        all_writes: sort_vec(writes),
        shader_reads: sort_vec(shader_reads),
        ..Default::default()
    }
}

#[test]
fn independent_detects_raw_war_and_waw_hazards() {
    let a = facts(&[1], &[2], &[1]);
    let disjoint = facts(&[3], &[4], &[3]);
    assert!(independent(&a, &disjoint));

    let raw = facts(&[2], &[4], &[2]);
    assert!(!independent(&a, &raw));

    let war = facts(&[3], &[1], &[3]);
    assert!(!independent(&a, &war));

    let waw = facts(&[3], &[2], &[3]);
    assert!(!independent(&a, &waw));
}

#[test]
fn merge_into_unions_hazards_and_records_tail() {
    let mut fs = vec![facts(&[1], &[2], &[1]), facts(&[3], &[4], &[3])];
    fs[1].writes_memory = true;
    let mut tails = FastMap::default();
    merge_into(&mut fs, &mut tails, 0, 1);
    assert_eq!(tails.get(&0).map(Vec::as_slice), Some(&[1][..]));
    assert!(fs[0].writes_memory);
    assert!(fs[0].all_reads.contains(&TexId(3)));
    assert!(fs[0].all_writes.contains(&TexId(4)));
}

#[test]
fn candidate_mask_skips_distinct_depth_only_passes() {
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let td = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
        format: 0x13,
        flags: 0,
        samples: 0,
        width: 32,
        height: 32,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let d0 = table
        .create(td, nxkit_nvn::space::GpuAddr::new(0x10_000).unwrap())
        .unwrap();
    let d1 = table
        .create(td, nxkit_nvn::space::GpuAddr::new(0x20_000).unwrap())
        .unwrap();
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let ds = nxkit_nvn::frame::DrawState::default();
    for did in [d0, d1] {
        let mut rt = nxkit_nvn::frame::RtSet::default();
        rt.depth = Some(did);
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
    assert_eq!(p.passes.len(), 2);
    let mask = candidate_pass_mask(&p, &ClearFold::empty(), &[false; 2], &[false; 2]);
    assert_eq!(mask, vec![false, false]);
}

#[test]
fn merge_window_skips_unrelated_and_preserves_chained_hoist() {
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
    for i in 0..5u64 {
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
    for tid in [0, 1, 2, 1, 3, 1, 4] {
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
    let win = compute_merge_window(&p, &ClearFold::empty(), &[]);
    assert_eq!(win, vec![false, true, true, true, true, true, false]);
    let mut detail = FrameDetail::default();
    detail.draws.resize_with(7, || {
        std::sync::Arc::new(crate::detail::DrawDetail {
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
            depth_stencil: Default::default(),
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
    });
    let mut reads = ReadsScratch::default();
    reads.passes.resize(p.passes.len(), Default::default());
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
        &[],
        true,
    );
    assert_eq!((res.hoisted, res.merged), (2, 2));
    assert_eq!(res.tails(1), &[3, 5]);
    assert_eq!(res.order, vec![0, 2, 4, 1, 6]);
}

fn dummy_draw() -> std::sync::Arc<crate::detail::DrawDetail> {
    std::sync::Arc::new(crate::detail::DrawDetail {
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
        depth_stencil: Default::default(),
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

fn dummy_res(ctx: &nxkit_metal::Context, id: TexId, i: u64) -> Res {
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
    let tex = nxkit_metal::Texture::new(ctx, mdesc).unwrap();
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
    }
}

#[test]
fn dag_hoists_four_interleaved_shadows_and_merges_four_projections() {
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
    // 0..4 are shadows, 4 is the shared projection target, 5 is an anchor Copy dst.
    for i in 0..6u64 {
        let id = table
            .create(
                td,
                nxkit_nvn::space::GpuAddr::new(0x10_000 + i * 0x1_0000).unwrap(),
            )
            .unwrap();
        textures.insert(id, dummy_res(&ctx, id, i));
    }
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let ds = nxkit_nvn::frame::DrawState {
        color_write: 1,
        blend: true,
        ..Default::default()
    };
    // 4 interleaved pairs: S0->P0, S1->P1, S2->P2, S3->P3, then Copy anchor 8.
    for s in 0..4u32 {
        let mut rt_s = nxkit_nvn::frame::RtSet::default();
        rt_s.color[0] = Some(TexId(s));
        let rti_s = rec.push_rt_set(rt_s);
        rec.cmds.push(Cmd::SetRenderTargets(rti_s));
        rec.cmds.push(Cmd::Draw {
            state: ds,
            reads: Default::default(),
        });

        let mut rt_p = nxkit_nvn::frame::RtSet::default();
        rt_p.color[0] = Some(TexId(4));
        let rti_p = rec.push_rt_set(rt_p);
        rec.cmds.push(Cmd::SetRenderTargets(rti_p));
        let reads = rec.push_list(&[TexId(s)]);
        rec.cmds.push(Cmd::Draw { state: ds, reads });
    }
    rec.cmds.push(Cmd::Copy {
        src: Some(TexId(4)),
        dst: Some(TexId(5)),
    });

    let mut frame = Frame::default();
    frame.append(&rec);
    let mut p = PassPlan::default();
    nxkit_nvn::analyse::Analyser::new()
        .analyse(&frame, &table, &mut p)
        .unwrap();
    let mut detail = FrameDetail::default();
    detail.draws.resize_with(8, dummy_draw);
    let mut reads = ReadsScratch::default();
    reads.passes.resize(
        p.passes.len(),
        crate::barriers::reads::PassReadMeta {
            use_plan_fallback: false,
            ..Default::default()
        },
    );
    // Simulate shader-accurate reads via `pass_images`? Better: populate `flat_reads` directly per P0..P3.
    reads.flat_reads = vec![TexId(0), TexId(1), TexId(2), TexId(3)];
    for k in 0..4 {
        let proj = k * 2 + 1;
        reads.passes[proj].frag_start = k as u32;
        reads.passes[proj].frag_len = 1;
    }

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
        &[],
        true,
    );
    assert_eq!(res.merged, 3, "P1, P2, P3 must all merge into P0");
    assert!(res.hoisted >= 3, "S1, S2, S3 must hoist ahead of P0");
    assert_eq!(res.tails(1), &[3, 5, 7]);
    // All 4 shadows [0, 2, 4, 6] run before head 1, and anchor Copy pass 8 stays last.
    assert_eq!(res.order, vec![0, 2, 4, 6, 1, 8]);
}

#[test]
fn dag_separates_producer_consumer_pair_with_independent_pass() {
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
    for i in 0..3u64 {
        let id = table
            .create(
                td,
                nxkit_nvn::space::GpuAddr::new(0x10_000 + i * 0x1_0000).unwrap(),
            )
            .unwrap();
        textures.insert(id, dummy_res(&ctx, id, i));
    }
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let ds = nxkit_nvn::frame::DrawState {
        color_write: 1,
        blend: true,
        ..Default::default()
    };
    // Pass 0 writes TexId(0); Pass 1 reads TexId(0) & writes TexId(1); Pass 2 independently writes TexId(2).
    let mut rt0 = nxkit_nvn::frame::RtSet::default();
    rt0.color[0] = Some(TexId(0));
    let rti0 = rec.push_rt_set(rt0);
    rec.cmds.push(Cmd::SetRenderTargets(rti0));
    rec.cmds.push(Cmd::Draw {
        state: ds,
        reads: Default::default(),
    });

    let mut rt1 = nxkit_nvn::frame::RtSet::default();
    rt1.color[0] = Some(TexId(1));
    let rti1 = rec.push_rt_set(rt1);
    rec.cmds.push(Cmd::SetRenderTargets(rti1));
    let r0 = rec.push_list(&[TexId(0)]);
    rec.cmds.push(Cmd::Draw {
        state: ds,
        reads: r0,
    });

    let mut rt2 = nxkit_nvn::frame::RtSet::default();
    rt2.color[0] = Some(TexId(2));
    let rti2 = rec.push_rt_set(rt2);
    rec.cmds.push(Cmd::SetRenderTargets(rti2));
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
    let mut detail = FrameDetail::default();
    detail.draws.resize_with(3, dummy_draw);
    let mut reads = ReadsScratch::default();
    reads.passes.resize(p.passes.len(), Default::default());
    reads.flat_reads = vec![TexId(0)];
    reads.passes[1].frag_start = 0;
    reads.passes[1].frag_len = 1;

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
        &[],
        true,
    );
    assert_eq!(
        res.order,
        vec![0, 1, 2],
        "passmerge preserves original order when no render pass merge is possible"
    );
}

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
    let mut detail = FrameDetail::default();
    detail.draws = vec![dummy_draw(), dummy_draw()];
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
        &p,
        &depth_ro,
        1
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
