use super::super::BarrierState;
use crate::fastmap::{FastMap, FastSet};
use nxkit_metal::{Stages, Visibility};
use nxkit_nvn::frame::{ClearKeeps, Frame, TargetView};
use nxkit_nvn::passes::{
    AttachmentPlan, Boundary, LoadAction, Pass, PassKind, PassPlan, PassStats, Slot, StoreAction,
};
use nxkit_nvn::resource::TexId;

fn make_plan(passes: Vec<Pass>, atts: Vec<AttachmentPlan>, reads: Vec<TexId>) -> PassPlan {
    PassPlan::from_parts(passes, atts, reads, Vec::new(), PassStats::default())
}

fn color_att(tex: TexId) -> AttachmentPlan {
    AttachmentPlan::from_parts(
        tex,
        Slot::Color(0),
        TargetView::from_words([0, 0, 0, 0]),
        0,
        LoadAction::Clear,
        StoreAction::Store,
        false,
        false,
        ClearKeeps::Nothing,
        32,
    )
}

fn frag_images(reads: Vec<TexId>) -> crate::images::PassImages {
    crate::images::PassImages {
        reads,
        writes: Vec::new(),
        conservative_writes: false,
    }
}

fn run_plan(
    plan: &PassPlan,
    imgs: &[crate::images::PassImages],
    kpass: &[bool],
) -> super::super::BarrierPlan {
    let order: Vec<usize> = (0..plan.passes.len()).collect();
    let ro = vec![false; order.len()];
    BarrierState::default().plan_ordered(
        &Frame::default(),
        plan,
        &FastMap::default(),
        None,
        imgs,
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
        &order,
        &FastMap::default(),
        kpass,
        &ro,
        &FastSet::default(),
    )
}

#[test]
fn fences_enable_independent_pass_overlap() {
    let atts = vec![
        color_att(TexId(0)),
        color_att(TexId(1)),
        color_att(TexId(2)),
    ];
    let plan = make_plan(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..1, 0..0),
        ],
        atts,
        vec![TexId(0)],
    );
    let b = run_plan(&plan, &[], &[false; 3]);
    assert!(b.before[2].is_none() && b.before_pre[2].is_none());
    assert_eq!(b.wait_fences[2].len(), 1);
    assert_eq!(b.wait_fences[2][0].prod_exec, 0);
    assert!(b.wait_fences[1].is_empty() && b.signal_fences[1].is_empty());
}

#[test]
fn fences_prune_transitive_edges() {
    let atts = vec![
        color_att(TexId(0)),
        color_att(TexId(1)),
        color_att(TexId(2)),
    ];
    let plan = make_plan(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..0, 0..0),
        ],
        atts,
        Vec::new(),
    );
    let imgs = [
        frag_images(Vec::new()),
        frag_images(vec![TexId(0)]),
        frag_images(vec![TexId(0), TexId(1)]),
    ];
    let b = run_plan(&plan, &imgs, &[false; 3]);
    assert!(b.before[2].is_none());
    assert_eq!(b.wait_fences[2].len(), 1);
    assert_eq!(b.wait_fences[2][0].prod_exec, 1);
}

#[test]
fn alias_write_stays_queue_barrier_while_non_alias_uses_fence() {
    let frame = Frame::default();
    let atts = vec![
        color_att(TexId(0)),
        color_att(TexId(1)),
        color_att(TexId(2)),
    ];
    let plan = make_plan(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..2, 0..0),
        ],
        atts,
        vec![TexId(0), TexId(1)],
    );
    let b = BarrierState::default().plan_ordered(
        &frame,
        &plan,
        &FastMap::default(),
        None,
        &[],
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
        &[0, 1, 2],
        &FastMap::default(),
        &[true, false, false],
        &[false; 3],
        &FastSet::default(),
    );
    let dep = b.before[2].expect("kpass alias write uses queue barrier");
    assert_eq!(dep.after, Stages::DISPATCH);
    assert_eq!(dep.visibility, Visibility::DeviceAlias);
    assert_eq!(b.wait_fences[2].len(), 1);
    assert_eq!(b.wait_fences[2][0].prod_exec, 1);
}

#[test]
fn fences_war_handles_concurrent_readers_and_overflow_falls_back() {
    let frame = Frame::default();
    // Case A: Pass 0 writes TexId(0), Passes 1..=2 read it, Pass 3 writes it -> 2 WAR fences.
    let atts_a = vec![
        color_att(TexId(0)),
        color_att(TexId(1)),
        color_att(TexId(2)),
        color_att(TexId(0)),
    ];
    let plan_a = make_plan(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 3..4, 0..0, 0..0),
        ],
        atts_a,
        Vec::new(),
    );
    let imgs_a = [
        frag_images(Vec::new()),
        frag_images(vec![TexId(0)]),
        frag_images(vec![TexId(0)]),
        frag_images(Vec::new()),
    ];
    let ba = BarrierState::default().plan_ordered(
        &frame,
        &plan_a,
        &FastMap::default(),
        None,
        &imgs_a,
        &FastSet::default(),
        &crate::clearfold::ClearFold::empty(),
        &[0, 1, 2, 3],
        &FastMap::default(),
        &[false; 4],
        &[false; 4],
        &FastSet::default(),
    );
    assert!(ba.before[3].is_none());
    let mut prods: Vec<usize> = ba.wait_fences[3].iter().map(|w| w.prod_exec).collect();
    prods.sort_unstable();
    assert_eq!(prods, vec![1, 2]);

    // Case B: 17 concurrent readers overflow the 16 inline slots and fall back cleanly to queue barrier.
    let mut atts_b = vec![color_att(TexId(0))];
    let mut passes_b = vec![Pass::from_parts(
        PassKind::Render,
        Boundary::Targets,
        0..0,
        0..1,
        0..0,
        0..0,
    )];
    let mut imgs_b = vec![frag_images(Vec::new())];
    for i in 1..=17usize {
        atts_b.push(color_att(TexId(i as u32)));
        passes_b.push(Pass::from_parts(
            PassKind::Render,
            Boundary::Targets,
            0..0,
            i..i + 1,
            0..0,
            0..0,
        ));
        imgs_b.push(frag_images(vec![TexId(0)]));
    }
    atts_b.push(color_att(TexId(0)));
    passes_b.push(Pass::from_parts(
        PassKind::Render,
        Boundary::Targets,
        0..0,
        18..19,
        0..0,
        0..0,
    ));
    imgs_b.push(frag_images(Vec::new()));
    let plan_b = make_plan(passes_b, atts_b, Vec::new());
    let bb = run_plan(&plan_b, &imgs_b, &[false; 19]);
    assert!(bb.before[18].is_some());
    assert_eq!(bb.before[18].unwrap().after, Stages::FRAGMENT);
}
