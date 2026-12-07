use super::*;
use crate::bindless::Handles;
use crate::programs::Bind;

fn tex_bind(reg: u32, kind: BindKind) -> Bind {
    Bind {
        arg_id: 0,
        kind,
        reg,
        dim: None,
        rw: false,
        bank: 0,
        rscale: None,
        img: None,
        ubo: None,
    }
}

#[test]
fn stage_tex_decl_checks_low_and_high_slots() {
    let decl = StageTexDecl::from_binds(
        &[
            tex_bind(0, BindKind::Tex),
            tex_bind(63, BindKind::Tex),
            tex_bind(256, BindKind::Tex),
            tex_bind(3, BindKind::Cbuf),
        ],
        false,
        true,
    );
    assert!(decl.has_slot(0));
    assert!(decl.has_slot(63));
    assert!(decl.has_slot(256));
    assert!(!decl.has_slot(1));
    assert!(!decl.has_slot(3));
    assert!(!decl.has_slot(64));
    assert!(!decl.has_slot(257));
}

#[test]
fn collect_filters_sticky_unbound_slots_and_preserves_ubotex_on_pool_fallback() {
    let mut handles = Handles::default();
    handles.map.insert(
        100,
        Resolved {
            tex_id: Some(TexId(10)),
            ..Resolved::default()
        },
    );
    handles.map.insert(
        200,
        Resolved {
            tex_id: Some(TexId(20)),
            ..Resolved::default()
        },
    );
    handles.map.insert(
        300,
        Resolved {
            tex_id: Some(TexId(30)),
            ..Resolved::default()
        },
    );
    let decl = StageTexDecl::from_binds(&[tex_bind(1, BindKind::Tex)], false, true);
    let binds = vec![
        TextureBind {
            stage: Stage::Compute,
            slot: 0,
            handle: 100,
        },
        TextureBind {
            stage: Stage::Compute,
            slot: 1,
            handle: 200,
        },
        TextureBind {
            stage: Stage::Compute,
            slot: crate::ubotex::SLOT_BASE,
            handle: 300,
        },
    ];
    let mut out = Vec::new();
    resolve_binds(&binds, Stage::Compute, &decl, &handles.map, &mut out);
    assert_eq!(out, vec![TexId(20)]);

    // Run full `collect` over a compute pass whose program hits cache without `tex_pool` vs with `tex_pool`,
    // then reuse `ReadsScratch` across another frame to verify epoch state does not leak.
    let frame = Frame {
        cmds: vec![Cmd::Dispatch {
            reads: nxkit_nvn::frame::Span { start: 0, len: 1 },
            writes: nxkit_nvn::frame::Span::default(),
        }],
        lists: vec![TexId(0)],
        ..Frame::default()
    };
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let tdesc = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 1,
        height: 1,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    table
        .create(tdesc, nxkit_nvn::space::GpuAddr::new(0x2000).unwrap())
        .unwrap();
    let mut plan = PassPlan::default();
    nxkit_nvn::analyse::Analyser::new()
        .analyse(&frame, &table, &mut plan)
        .unwrap();
    let mut detail = FrameDetail::default();
    detail.dispatches.push(crate::detail::DispatchDetail {
        program: "cs_cached".into(),
        push: None,
        groups: [1; 3],
        indirect: None,
        ubos: vec![],
        sbufs: vec![],
        textures: binds,
        samplers: vec![],
        images: vec![],
    });
    let ords = crate::ordinal::ordinals(&frame);
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        return;
    };
    let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let mut cache = TexDecls::default();
    let mut scratch = ReadsScratch::default();
    cache.insert_for_test(false, "cs_cached", Some(decl));
    collect(
        &frame,
        &plan,
        &detail,
        &ords,
        &handles.map,
        &progs,
        &mut cache,
        &mut scratch,
        |_| false,
    );
    let meta = *scratch.pass(0).unwrap();
    assert_eq!(scratch.frag_reads(&meta), &[TexId(20)]);
    assert!(scratch.pre_frag_reads(&meta).is_empty());
    assert!(!meta.use_plan_fallback);

    // Repeat with the same scratch to ensure repeated frame collection stays identical.
    collect(
        &frame,
        &plan,
        &detail,
        &ords,
        &handles.map,
        &progs,
        &mut cache,
        &mut scratch,
        |_| false,
    );
    let meta2 = *scratch.pass(0).unwrap();
    assert_eq!(scratch.frag_reads(&meta2), &[TexId(20)]);

    // With `binds_pool: true`, fallback activates and still captures `ubotex` (`SLOT_BASE`).
    cache.clear();
    let pool_decl = StageTexDecl::from_binds(&[], true, true);
    cache.insert_for_test(false, "cs_cached", Some(pool_decl));
    collect(
        &frame,
        &plan,
        &detail,
        &ords,
        &handles.map,
        &progs,
        &mut cache,
        &mut scratch,
        |_| false,
    );
    let meta_pool = *scratch.pass(0).unwrap();
    assert!(meta_pool.use_plan_fallback);
    assert_eq!(scratch.frag_reads(&meta_pool), &[TexId(30)]);
}

#[test]
fn render_pass_splits_pre_frag_and_frag_reads_and_ignores_sticky_unbound() {
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        return;
    };
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let mut rt = nxkit_nvn::frame::RtSet::default();
    rt.color[0] = Some(TexId(3));
    let rt_idx = rec.push_rt_set(rt);
    rec.cmds.push(Cmd::SetRenderTargets(rt_idx));
    let reads = rec.push_list(&[TexId(0), TexId(1), TexId(2)]);
    rec.cmds.push(Cmd::Draw {
        state: nxkit_nvn::frame::DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads,
    });
    let mut frame = Frame::default();
    frame.append(&rec);
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let tdesc = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 4,
        height: 4,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    for i in 0..4 {
        table
            .create(
                tdesc,
                nxkit_nvn::space::GpuAddr::new(0x10_0000 + i * 0x1000).unwrap(),
            )
            .unwrap();
    }
    let mut plan = PassPlan::default();
    nxkit_nvn::analyse::Analyser::new()
        .analyse(&frame, &table, &mut plan)
        .unwrap();
    let render_idx = plan
        .passes
        .iter()
        .position(|p| p.kind == PassKind::Render)
        .unwrap();

    let mut handles = Handles::default();
    for (h, tid) in [(10, TexId(0)), (20, TexId(1)), (30, TexId(2))] {
        handles.map.insert(
            h,
            Resolved {
                tex_id: Some(tid),
                ..Resolved::default()
            },
        );
    }
    let mut detail = FrameDetail::default();
    detail.draws.push(Arc::new(crate::detail::DrawDetail {
        program: crate::detail::ProgramRef {
            vertex: "vs".into(),
            fragment: Some("fs".into()),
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
        textures: vec![
            TextureBind {
                stage: Stage::Vertex,
                slot: 0,
                handle: 10,
            },
            // Sticky leftover in VS slot 1 (undeclared in `vs`)
            TextureBind {
                stage: Stage::Vertex,
                slot: 1,
                handle: 20,
            },
            TextureBind {
                stage: Stage::Fragment,
                slot: 2,
                handle: 30,
            },
        ],
        tex_gen: 0,
        frag_tex_start: 0,
        samplers: Vec::new(),
        images: Vec::new(),
        dynamic: Default::default(),
        capture: None,
        feedback_input: false,
    }));

    let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let mut cache = TexDecls::default();
    cache.insert_for_test(
        true,
        "vs",
        Some(StageTexDecl::from_binds(
            &[tex_bind(0, BindKind::Tex)],
            false,
            true,
        )),
    );
    cache.insert_for_test(
        false,
        "fs",
        Some(StageTexDecl::from_binds(
            &[tex_bind(2, BindKind::Tex)],
            false,
            true,
        )),
    );
    let ords = crate::ordinal::ordinals(&frame);
    let mut scratch = ReadsScratch::default();
    collect(
        &frame,
        &plan,
        &detail,
        &ords,
        &handles.map,
        &progs,
        &mut cache,
        &mut scratch,
        |_| false,
    );
    let m = *scratch.pass(render_idx).unwrap();
    assert_eq!(scratch.pre_frag_reads(&m), &[TexId(0)]);
    assert_eq!(scratch.frag_reads(&m), &[TexId(2)]);
    assert!(!m.use_plan_fallback);
    assert!(!m.pre_frag_fallback);
    assert!(!m.mesh_samples);
}

#[test]
fn d2array_tex_pool_excludes_d2_rts_and_includes_d2array_and_unknown_in_pre_reads() {
    use nxkit_metal::TextureKind;
    use nxkit_nvn::passes::{Boundary, Pass};

    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let reads_span = rec.push_list(&[TexId(0), TexId(1), TexId(2)]);
    rec.cmds.push(Cmd::Draw {
        state: nxkit_nvn::frame::DrawState::default(),
        reads: reads_span,
    });
    let mut frame = Frame::default();
    frame.append(&rec);
    // TexId(0) = D2 RT, TexId(1) = D2Array, TexId(2) = unrealized (unknown)
    let plan = PassPlan::from_parts(
        vec![Pass::from_parts(
            PassKind::Render,
            Boundary::Start,
            0..1,
            0..0,
            0..3,
            0..0,
        )],
        Vec::new(),
        vec![TexId(0), TexId(1), TexId(2)],
        Vec::new(),
        Default::default(),
    );

    let mut scratch = ReadsScratch::default();
    scratch
        .tex_kinds
        .insert(TexId(0), texture_kind_bit(TextureKind::D2));
    scratch
        .tex_kinds
        .insert(TexId(1), texture_kind_bit(TextureKind::D2Array));

    // VS has D2Array-only tex_pool; FS has explicit Tex slot (no pool); Cube/Unknown also tested below.
    let vs_pool = Bind {
        dim: Some(TextureKind::D2Array),
        ..tex_bind(0, BindKind::TexPool)
    };
    let vs_decl = StageTexDecl::from_binds(&[vs_pool], true, true);
    assert_eq!(vs_decl.pool_kinds, texture_kind_bit(TextureKind::D2Array));

    scratch.passes.push(PassReadMeta {
        pre_frag_fallback: true,
        pre_frag_pool_kinds: vs_decl.pool_kinds,
        ..Default::default()
    });
    let mut state = crate::barriers::BarrierState::default();
    state.seed(TexId(0), nxkit_metal::Stages::FRAGMENT);
    state.seed(TexId(1), nxkit_metal::Stages::FRAGMENT);
    state.seed(TexId(2), nxkit_metal::Stages::FRAGMENT);
    let mut t = crate::barriers::Touch::default();
    crate::barriers::touch::touch_into_seen(
        &mut t,
        None,
        None,
        None,
        &frame,
        &plan,
        &plan.passes[0],
        &crate::clearfold::ClearFold::empty(),
        0,
        Some(&scratch),
        &[],
        &[],
    );
    assert!(
        !t.pre_reads.contains(&TexId(0)),
        "D2 RT must be filtered out of D2Array VS tex_pool pre_reads"
    );
    assert!(
        t.pre_reads.contains(&TexId(1)),
        "D2Array texture must remain in D2Array VS tex_pool pre_reads"
    );
    assert!(
        t.pre_reads.contains(&TexId(2)),
        "unrealized texture must conservatively stay in pre_reads"
    );
    // Cube tex_pool includes D2Array backing (`describe.rs:83`), and Failed/unknown uses POOL_KIND_ALL.
    let cube_decl = StageTexDecl::from_binds(
        &[Bind {
            dim: Some(TextureKind::Cube),
            ..tex_bind(0, BindKind::TexPool)
        }],
        true,
        true,
    );
    assert_ne!(
        cube_decl.pool_kinds & texture_kind_bit(TextureKind::D2Array),
        0
    );
    let unk_decl = StageTexDecl::from_binds(&[tex_bind(0, BindKind::TexPool)], true, true);
    assert_eq!(unk_decl.pool_kinds, POOL_KIND_ALL);
}
