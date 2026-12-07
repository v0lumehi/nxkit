use super::*;

fn t(n: u32) -> TexId {
    TexId(n)
}

#[test]
fn the_masks_of_a_depth_clear_tell_what_it_keeps() {
    assert_eq!(ClearKeeps::of_masks(true, 0xff), ClearKeeps::Nothing);
    assert_eq!(ClearKeeps::of_masks(false, 0xff), ClearKeeps::Depth);
    assert_eq!(ClearKeeps::of_masks(true, 0), ClearKeeps::Stencil);
    assert_eq!(ClearKeeps::of_masks(false, 0x100), ClearKeeps::Both);
    for k in [
        ClearKeeps::Nothing,
        ClearKeeps::Depth,
        ClearKeeps::Stencil,
        ClearKeeps::Both,
    ] {
        assert_eq!(ClearKeeps::from_code(k.code()), Some(k));
    }
}

#[test]
fn append_moves_the_spans_and_keeps_the_stream() {
    let mut a = CmdStream::new();
    let s = a.push_list(&[t(1), t(2)]);
    a.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: s,
    });
    let mut f = Frame::new();
    f.append(&a);
    f.append(&a);
    let spans: Vec<Span> = f
        .cmds
        .iter()
        .map(|c| match c {
            Cmd::Draw { reads, .. } => *reads,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(spans[0].start, 0);
    assert_eq!(spans[1].start, 2);
    assert_eq!(f.list(spans[1]), [t(1), t(2)]);
    assert_eq!(a.cmds.len(), 1);
}

#[test]
fn a_sealed_stream_appends_like_an_unsealed_one() {
    let mut a = CmdStream::new();
    let r = a.push_list(&[t(1), t(2)]);
    let w = a.push_list(&[t(3)]);
    a.cmds.push(Cmd::Barrier(1));
    a.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: r,
    });
    a.cmds.push(Cmd::Dispatch {
        reads: r,
        writes: w,
    });
    a.cmds.push(Cmd::Present(t(9)));
    let mut sealed = CmdStream::new();
    sealed.lists = a.lists.clone();
    sealed.cmds = a.cmds.clone();
    sealed.seal();
    for pre in [0usize, 3] {
        let (mut x, mut y) = (Frame::new(), Frame::new());
        for _ in 0..pre {
            x.lists.push(t(7));
            y.lists.push(t(7));
        }
        x.append(&a);
        x.append(&a);
        y.append(&sealed);
        y.append(&sealed);
        assert_eq!(x.cmds, y.cmds);
        assert_eq!(x.lists, y.lists);
    }
}

#[test]
fn clearing_keeps_the_capacity() {
    let mut f = Frame::new();
    let mut a = CmdStream::new();
    for i in 0..100 {
        a.cmds.push(Cmd::Present(t(i)));
    }
    f.append(&a);
    let cap = f.cmds.capacity();
    f.clear();
    f.append(&a);
    assert_eq!(f.cmds.capacity(), cap);
}

#[test]
fn a_command_is_small() {
    assert_eq!(std::mem::size_of::<TargetView>(), 4);
    assert!(std::mem::size_of::<Cmd>() <= 24);
}

#[test]
fn render_views_decode_mips_layers_and_optional_formats() {
    let view = TargetView::from_words([0x01020007, 0x00050025, 1, 0]);
    assert_eq!(
        (view.level(), view.layer(), view.format()),
        (2, 5, Some(0x25))
    );
    let identity = TargetView::from_words([0, u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(identity, TargetView::default());
}

#[test]
fn piece_compacts_lists_and_reconstructs_full_frame_identically() {
    let mut s = CmdStream::new();
    let l0 = s.push_list(&[t(10), t(11)]);
    let l1 = s.push_list(&[t(20)]);
    let l2 = s.push_list(&[t(30), t(31), t(32)]);
    let l3 = s.push_list(&[t(40)]);
    let mut rt0 = RtSet::default();
    rt0.color[0] = Some(t(50));
    let mut rt1 = RtSet::default();
    rt1.color[0] = Some(t(51));
    let rti0 = s.push_rt_set(rt0);
    let rti1 = s.push_rt_set(rt1);
    s.cmds.push(Cmd::SetRenderTargets(rti0));
    s.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: l0,
    });
    s.cmds.push(Cmd::Dispatch {
        reads: l1,
        writes: l2,
    });
    s.cmds.push(Cmd::SetRenderTargets(rti1));
    s.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: Span::default(),
    });
    s.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: l3,
    });
    s.marks.push(Mark {
        at: 3,
        op: crate::marks::MarkOp::RenderEnable(false),
    });

    let p0 = s.piece(0..3, 0..0);
    let p1 = s.piece(3..6, 0..1);
    assert_eq!(p0.lists, vec![t(10), t(11), t(20), t(30), t(31), t(32)]);
    assert_eq!(p1.lists, vec![t(40)]);
    assert_eq!(p0.rt_sets, vec![rt0]);
    assert_eq!(p1.rt_sets, vec![rt1]);
    assert_eq!(p0.sealed, p0.cmds.len());
    assert_eq!(p1.sealed, p1.cmds.len());
    assert_eq!(p1.marks[0].at, 0);

    let (mut full, mut split) = (Frame::new(), Frame::new());
    full.append(&s);
    split.append(&p0);
    split.append(&p1);
    assert_eq!(full.cmds.len(), split.cmds.len());
    for (a, b) in full.cmds.iter().zip(split.cmds.iter()) {
        match (*a, *b) {
            (Cmd::SetRenderTargets(ia), Cmd::SetRenderTargets(ib)) => {
                assert_eq!(full.rt_set(ia), split.rt_set(ib));
            }
            (Cmd::Draw { reads: ra, .. }, Cmd::Draw { reads: rb, .. }) => {
                assert_eq!(full.list(ra), split.list(rb));
            }
            (
                Cmd::Dispatch {
                    reads: ra,
                    writes: wa,
                },
                Cmd::Dispatch {
                    reads: rb,
                    writes: wb,
                },
            ) => {
                assert_eq!(full.list(ra), split.list(rb));
                assert_eq!(full.list(wa), split.list(wb));
            }
            _ => assert_eq!(a, b),
        }
    }
}

#[test]
fn piece_preserves_shared_consecutive_span() {
    let mut s = CmdStream::new();
    let l0 = s.push_list(&[t(10), t(11), t(12)]);
    let d0 = DrawState::default();
    let d1 = DrawState {
        blend: true,
        ..DrawState::default()
    };
    s.cmds.push(Cmd::Draw {
        state: d0,
        reads: l0,
    });
    s.cmds.push(Cmd::Draw {
        state: d1,
        reads: l0,
    });

    let p = s.piece(0..2, 0..0);
    assert_eq!(p.lists, vec![t(10), t(11), t(12)]);
    let (Cmd::Draw { reads: r0, .. }, Cmd::Draw { reads: r1, .. }) = (p.cmds[0], p.cmds[1]) else {
        unreachable!();
    };
    assert_eq!(r0, r1);

    let mut f = Frame::new();
    f.append(&p);
    assert_eq!(f.list(r0), [t(10), t(11), t(12)]);
}
