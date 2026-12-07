use super::*;
use nxkit_nvn::{
    analyse::Analyser,
    frame::{Cmd, Span},
    resource::ResourceTable,
};

#[test]
fn sampling_an_alias_waits_for_the_original_storage_write() {
    let frame = Frame {
        cmds: vec![Cmd::Dispatch {
            reads: Span { start: 0, len: 1 },
            writes: Span::default(),
        }],
        lists: vec![TexId(2)],
        rt_sets: Vec::new(),
        disabled: Vec::new(),
        counters: Default::default(),
        gates: Vec::new(),
        gpu_conds: Vec::new(),
    };
    let mut plan = PassPlan::default();
    let mut table = ResourceTable::new();
    let desc = nxkit_nvn::layout::TextureDesc {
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
    for i in 0..3 {
        table
            .create(
                desc,
                nxkit_nvn::space::GpuAddr::new(0x2000 + i * 4096).unwrap(),
            )
            .unwrap();
    }
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let mut state = BarrierState::default();
    state.seed(TexId(1), Stages::FRAGMENT);
    let aliases: FastMap<TexId, TexId> = [(TexId(2), TexId(1))].into_iter().collect();
    let barriers = state.plan(
        &frame,
        &plan,
        &aliases,
        None,
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert_eq!(barriers.emitted, 1);
    let dep = barriers.before[0].unwrap();
    assert_eq!(dep.after, Stages::FRAGMENT);
    assert_eq!(dep.before, Stages::DISPATCH);
    assert_eq!(dep.visibility, Visibility::Device);
}

#[test]
fn every_reader_after_a_write_waits_for_the_writer_itself() {
    let t = Span { start: 0, len: 1 };
    let frame = Frame {
        cmds: vec![
            Cmd::Dispatch {
                reads: Span::default(),
                writes: t,
            },
            Cmd::Barrier(0),
            Cmd::Dispatch {
                reads: t,
                writes: Span::default(),
            },
            Cmd::Barrier(0),
            Cmd::Dispatch {
                reads: t,
                writes: Span::default(),
            },
        ],
        lists: vec![TexId(0)],
        ..Frame::default()
    };
    let mut table = ResourceTable::new();
    let desc = nxkit_nvn::layout::TextureDesc {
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
    table
        .create(desc, nxkit_nvn::space::GpuAddr::new(0x10_0000).unwrap())
        .unwrap();
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let computes: Vec<usize> = plan
        .passes
        .iter()
        .enumerate()
        .filter(|(_, p)| p.kind == PassKind::Compute)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(computes.len(), 3, "the barriers keep the dispatches apart");
    let mut state = BarrierState::default();
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert!(barriers.before[computes[0]].is_none());
    let writer_exec = barriers.exec_pos[computes[0]].unwrap();
    for &reader in &computes[1..] {
        assert!(barriers.before[reader].is_none());
        let waits = &barriers.wait_fences[reader];
        assert_eq!(waits.len(), 1, "each reader waits for the write");
        assert_eq!(waits[0].prod_exec, writer_exec);
        assert_eq!(waits[0].before, Stages::DISPATCH);
    }
}

#[test]
fn the_pass_after_a_buffer_command_waits_once_for_it() {
    let dispatch = Cmd::Dispatch {
        reads: Span::default(),
        writes: Span::default(),
    };
    let frame = Frame {
        cmds: vec![dispatch, Cmd::BufferCopy, dispatch, Cmd::BufferCopy],
        ..Frame::default()
    };
    let mut plan = PassPlan::default();
    Analyser::new()
        .analyse(&frame, &ResourceTable::new(), &mut plan)
        .unwrap();
    let kinds: Vec<_> = plan.passes.iter().map(|p| p.kind).collect();
    assert_eq!(
        kinds,
        [
            PassKind::Compute,
            PassKind::Copy,
            PassKind::Compute,
            PassKind::Copy
        ]
    );
    let mut state = BarrierState::default();
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert!(barriers.before[0].is_none());
    let dep = barriers.before[2].unwrap();
    assert_eq!(dep.after, Stages::DISPATCH | Stages::BLIT);
    assert_eq!(dep.before, Stages::DISPATCH | Stages::BLIT);
    assert_eq!(dep.visibility, Visibility::Device);
}

#[test]
fn a_render_pass_holds_its_vertex_stage_only_when_a_vertex_shader_samples() {
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let mut rt = nxkit_nvn::frame::RtSet::default();
    rt.color[0] = Some(TexId(2));
    let rt_idx = rec.push_rt_set(rt);
    rec.cmds.push(Cmd::SetRenderTargets(rt_idx));
    let reads = rec.push_list(&[TexId(0), TexId(1)]);
    rec.cmds.push(Cmd::Draw {
        state: nxkit_nvn::frame::DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads,
    });
    let mut frame = Frame::default();
    frame.append(&rec);
    let mut table = ResourceTable::new();
    let desc = nxkit_nvn::layout::TextureDesc {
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
    for i in 0..3 {
        table
            .create(
                desc,
                nxkit_nvn::space::GpuAddr::new(0x10_0000 + i * 0x1000).unwrap(),
            )
            .unwrap();
    }
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let render = plan
        .passes
        .iter()
        .position(|p| p.kind == PassKind::Render)
        .unwrap();

    // Case 1: VS samples static TexId(0) (not pending), FS samples GPU-written TexId(1) -> only FRAGMENT stalls.
    let mut state = BarrierState::default();
    state.seed(TexId(1), Stages::FRAGMENT);
    let mut scratch = reads::ReadsScratch::default();
    scratch.passes = vec![reads::PassReadMeta::default(); plan.passes.len()];
    scratch.flat_reads = vec![TexId(1), TexId(0)];
    scratch.passes[render] = reads::PassReadMeta {
        frag_start: 0,
        frag_len: 1,
        pre_frag_start: 1,
        pre_frag_len: 1,
        mesh_start: 2,
        mesh_len: 0,
        use_plan_fallback: false,
        pre_frag_fallback: false,
        mesh_fallback: false,
        mesh_samples: false,
        ..Default::default()
    };
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        Some(&scratch),
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert_eq!(barriers.before[render].unwrap().before, Stages::FRAGMENT);

    // Case 2: VS samples GPU-written TexId(0) while FS samples only static TexId(1) -> VERTEX stalls only.
    let mut state = BarrierState::default();
    state.seed(TexId(0), Stages::FRAGMENT);
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        Some(&scratch),
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert_eq!(barriers.before[render].unwrap().before, Stages::VERTEX);
    assert!(barriers.before_pre[render].is_none());

    // Case 2b: VS samples BLIT-written TexId(0) and FS samples FRAGMENT-written TexId(1) -> split barriers.
    let mut state = BarrierState::default();
    state.seed(TexId(0), Stages::BLIT);
    state.seed(TexId(1), Stages::FRAGMENT);
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        Some(&scratch),
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    let pre = barriers.before_pre[render].expect("pre-fragment barrier expected");
    let frag = barriers.before[render].expect("fragment barrier expected");
    assert_eq!(pre.after, Stages::BLIT);
    assert_eq!(pre.before, Stages::VERTEX);
    assert_eq!(frag.after, Stages::FRAGMENT);
    assert_eq!(frag.before, Stages::FRAGMENT);

    // Case 3: FS binds tex_pool (use_plan_fallback = true, pre_frag_fallback = false) -> plan.reads_of stalls FRAGMENT only.
    let mut state = BarrierState::default();
    state.seed(TexId(0), Stages::FRAGMENT);
    scratch.flat_reads.clear();
    scratch.passes[render] = reads::PassReadMeta {
        frag_start: 0,
        frag_len: 0,
        pre_frag_start: 0,
        pre_frag_len: 0,
        mesh_start: 0,
        mesh_len: 0,
        use_plan_fallback: true,
        pre_frag_fallback: false,
        mesh_fallback: false,
        mesh_samples: false,
        ..Default::default()
    };
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        Some(&scratch),
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert_eq!(barriers.before[render].unwrap().before, Stages::FRAGMENT);
}

#[test]
fn clear_completed_drops_cross_frame_hazards_but_keeps_subsequent_seed() {
    let t = Span { start: 0, len: 1 };
    let frame = Frame {
        cmds: vec![Cmd::Dispatch {
            reads: t,
            writes: Span::default(),
        }],
        lists: vec![TexId(1)],
        ..Frame::default()
    };
    let mut plan = PassPlan::default();
    let mut table = ResourceTable::new();
    let desc = nxkit_nvn::layout::TextureDesc {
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
    for i in 0..2 {
        table
            .create(
                desc,
                nxkit_nvn::space::GpuAddr::new(0x2000 + i * 4096).unwrap(),
            )
            .unwrap();
    }
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let mut state = BarrierState::default();
    let mut th = TexHazard::default();
    th.whole = Hazard {
        write: Some(Stages::FRAGMENT),
        alias_write: false,
        last_write: Some(0),
        ..Hazard::default()
    };
    state.pending.insert(TexId(0), th);
    state.buffer_write = Some(Stages::DISPATCH);
    state.clear_completed();
    state.seed(TexId(1), Stages::BLIT);
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    assert_eq!(barriers.emitted, 1);
    assert_eq!(barriers.before[0].unwrap().after, Stages::BLIT);
}

#[test]
fn contiguous_kpass_run_shares_one_fence_without_buf_pollution() {
    use nxkit_nvn::frame::{ClearKeeps, Cmd, Span};
    use nxkit_nvn::passes::{AttachmentPlan, Boundary, LoadAction, Pass, Slot, StoreAction};

    let att = |tex: TexId, load: LoadAction| {
        AttachmentPlan::from_parts(
            tex,
            Slot::Color(0),
            Default::default(),
            0,
            load,
            StoreAction::Store,
            false,
            false,
            ClearKeeps::Nothing,
            32,
        )
    };
    let span = |start: u32| Span { start, len: 1 };
    let frame = Frame {
        cmds: vec![Cmd::Draw {
            state: nxkit_nvn::frame::DrawState {
                color_write: 1,
                ..Default::default()
            },
            reads: span(0),
        }],
        lists: vec![TexId(1)],
        ..Frame::default()
    };
    let img = |reads: Vec<TexId>| crate::images::PassImages {
        reads,
        writes: Vec::new(),
        conservative_writes: false,
    };
    let mut plan = PassPlan::default();
    plan.passes = vec![
        Pass::from_parts(PassKind::Render, Boundary::Start, 0..0, 0..1, 0..0, 0..0),
        Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
        Pass::from_parts(PassKind::Render, Boundary::Targets, 0..1, 2..3, 0..0, 0..0),
    ];
    plan.attachments = vec![
        att(TexId(1), LoadAction::Clear),
        att(TexId(2), LoadAction::Clear),
        att(TexId(3), LoadAction::Clear),
    ];
    let images = [img(vec![]), img(vec![]), img(vec![TexId(1), TexId(2)])];
    let direct: FastSet<TexId> = [TexId(1), TexId(2)].into_iter().collect();
    let mut state = BarrierState::default();
    let barriers = state.plan_ordered_with_buf(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &images,
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
        &[0, 1, 2],
        &FastMap::default(),
        &[true, true, false],
        &[],
        &FastSet::default(),
        &[(None, false), (None, false), (Some(Stages::VERTEX), false)],
        &[false, false, false],
        &direct,
    );
    assert!(barriers.before[0].is_none());
    assert!(barriers.before[1].is_none());
    assert!(barriers.before[2].is_none());
    assert!(barriers.before_pre[2].is_none());
    assert_eq!(barriers.fence_count, 1);
    assert_eq!(barriers.signal_fences[0].len(), 1);
    assert!(barriers.signal_fences[1].is_empty());
    assert_eq!(barriers.wait_fences[2].len(), 1);
    assert_eq!(barriers.wait_fences[2][0].fence, 0);
}

#[test]
fn contiguous_kpass_run_suppresses_intra_run_alias_barrier_but_keeps_external_device_alias() {
    use nxkit_metal::Visibility;
    use nxkit_nvn::frame::{ClearKeeps, Cmd, Frame};
    use nxkit_nvn::passes::{AttachmentPlan, Boundary, LoadAction, Pass, Slot, StoreAction};

    let att = |tex: TexId, load: LoadAction| {
        AttachmentPlan::from_parts(
            tex,
            Slot::Color(0),
            Default::default(),
            0,
            load,
            StoreAction::Store,
            false,
            false,
            ClearKeeps::Nothing,
            32,
        )
    };
    let frame = Frame {
        cmds: vec![Cmd::Draw {
            state: nxkit_nvn::frame::DrawState {
                color_write: 1,
                ..Default::default()
            },
            reads: Span::default(),
        }],
        ..Frame::default()
    };
    let img = |reads: Vec<TexId>| crate::images::PassImages {
        reads,
        writes: Vec::new(),
        conservative_writes: false,
    };
    let mut plan = PassPlan::default();
    plan.passes = vec![
        Pass::from_parts(PassKind::Render, Boundary::Start, 0..0, 0..1, 0..0, 0..0),
        Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
        Pass::from_parts(PassKind::Render, Boundary::Targets, 0..1, 2..3, 0..0, 0..0),
    ];
    plan.attachments = vec![
        att(TexId(1), LoadAction::Clear),
        att(TexId(2), LoadAction::Clear),
        att(TexId(3), LoadAction::Clear),
    ];
    let images = [img(vec![]), img(vec![TexId(1)]), img(vec![TexId(2)])];
    let mut state = BarrierState::default();
    let barriers = state.plan_ordered_with_buf(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &images,
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
        &[0, 1, 2],
        &FastMap::default(),
        &[true, true, false],
        &[],
        &FastSet::default(),
        &[(None, false), (None, false), (None, false)],
        &[false, false, false],
        &FastSet::default(),
    );
    assert!(barriers.before[1].is_none());
    let dep = barriers.before[2].expect("external consumer needs DeviceAlias barrier");
    assert_eq!(dep.visibility, Visibility::DeviceAlias);
}

#[test]
fn disjoint_attachment_subresources_avoid_waw_while_whole_read_waits_for_all() {
    use nxkit_nvn::frame::{ClearKeeps, TargetView};
    use nxkit_nvn::passes::{AttachmentPlan, Boundary, LoadAction, Pass, Slot, StoreAction};

    let att = |layer: u32, load: LoadAction| {
        let words = [0x0003u32, (layer << 16), 0, 0];
        AttachmentPlan::from_parts(
            TexId(0),
            Slot::Color(0),
            TargetView::from_words(words),
            0,
            load,
            StoreAction::Store,
            false,
            false,
            ClearKeeps::Nothing,
            32,
        )
    };
    // Pass 0 writes layer 0, Pass 1 writes layer 1 (disjoint), Pass 2 writes layer 0 again (WAW with Pass 0),
    // Pass 3 is a Compute pass reading whole TexId(0).
    let span0 = nxkit_nvn::frame::Span { start: 0, len: 1 };
    let frame = Frame {
        cmds: vec![Cmd::Dispatch {
            reads: span0,
            writes: nxkit_nvn::frame::Span::default(),
        }],
        lists: vec![TexId(0)],
        ..Frame::default()
    };
    let plan = PassPlan::from_parts(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Start, 0..0, 0..1, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..0, 0..0),
            Pass::from_parts(PassKind::Compute, Boundary::Foreign, 0..1, 0..0, 0..1, 0..0),
        ],
        vec![
            att(0, LoadAction::Load),
            att(1, LoadAction::Load),
            att(0, LoadAction::Load),
        ],
        vec![TexId(0)],
        Vec::new(),
        Default::default(),
    );

    let mut state = BarrierState::default();
    let barriers = state.plan_ordered(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
        &[0, 1, 2, 3],
        &FastMap::default(),
        &[false; 4],
        &[],
        &FastSet::default(),
    );
    assert!(barriers.before[0].is_none());
    assert!(
        barriers.before[1].is_none() && barriers.wait_fences[1].is_empty(),
        "disjoint layer 1 write/load must not stall on layer 0"
    );
    assert!(
        barriers.before[2].is_some() || !barriers.wait_fences[2].is_empty(),
        "same layer 0 access must still synchronize"
    );
    assert!(barriers.before[3].is_none());
    let mut waited_prods: Vec<usize> = barriers.wait_fences[3]
        .iter()
        .map(|w| w.prod_exec)
        .collect();
    waited_prods.sort_unstable();
    assert_eq!(
        waited_prods,
        vec![barriers.exec_pos[1].unwrap(), barriers.exec_pos[2].unwrap()],
        "whole-texture read must wait for prior slice writes"
    );
}

#[test]
fn mesh_reads_do_not_stall_on_vertex_pool_fallback() {
    let mut rec = nxkit_nvn::frame::CmdStream::new();
    let mut rt = nxkit_nvn::frame::RtSet::default();
    rt.color[0] = Some(TexId(2));
    let rt_idx = rec.push_rt_set(rt);
    rec.cmds.push(Cmd::SetRenderTargets(rt_idx));
    let reads = rec.push_list(&[TexId(0), TexId(1)]);
    rec.cmds.push(Cmd::Draw {
        state: nxkit_nvn::frame::DrawState {
            color_write: 1,
            ..Default::default()
        },
        reads,
    });
    let mut frame = Frame::default();
    frame.append(&rec);
    let mut table = ResourceTable::new();
    let desc = nxkit_nvn::layout::TextureDesc {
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
    for i in 0..3 {
        table
            .create(
                desc,
                nxkit_nvn::space::GpuAddr::new(0x10_0000 + i * 0x1000).unwrap(),
            )
            .unwrap();
    }
    let mut plan = PassPlan::default();
    Analyser::new().analyse(&frame, &table, &mut plan).unwrap();
    let render = plan
        .passes
        .iter()
        .position(|p| p.kind == PassKind::Render)
        .unwrap();

    // VS uses tex_pool fallback (TexId(0) written by Fragment); Mesh explicitly samples only static TexId(1).
    let mut state = BarrierState::default();
    state.seed(TexId(0), Stages::FRAGMENT);
    let mut scratch = reads::ReadsScratch::default();
    scratch.passes = vec![reads::PassReadMeta::default(); plan.passes.len()];
    scratch.flat_reads = vec![TexId(1)];
    scratch.passes[render] = reads::PassReadMeta {
        frag_start: 0,
        frag_len: 0,
        pre_frag_start: 0,
        pre_frag_len: 0,
        mesh_start: 0,
        mesh_len: 1,
        use_plan_fallback: true,
        pre_frag_fallback: true,
        mesh_fallback: false,
        mesh_samples: true,
        ..Default::default()
    };
    let barriers = state.plan(
        &frame,
        &plan,
        &FastMap::default(),
        Some(&scratch),
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
    );
    let before = barriers.before[render].unwrap().before;
    assert!(before.contains(Stages::VERTEX));
    assert!(
        !before.contains(Stages::OBJECT) && !before.contains(Stages::MESH),
        "vertex pool fallback must not stall OBJECT|MESH when mesh only samples static TexId(1)"
    );
}
