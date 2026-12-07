use super::*;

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
