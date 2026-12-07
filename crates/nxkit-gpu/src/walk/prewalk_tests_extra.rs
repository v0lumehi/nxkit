use super::*;

#[test]
fn prewalk_ops_gen_fast_path_chains_and_detects_state_or_origin_mutation() {
    use nxkit_nvn::backend::PrewalkOp;
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x400).unwrap();
    let mut mem = VecMem::new(0x1000, 0x400);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let other_draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(1)
        .u32(6);
    let vp_change = Ext::new(ExtCode::Viewport, 0)
        .u32(10)
        .u32(20)
        .u32(300)
        .u32(400);
    write_records(&mut mem, 0x1000, &[Record::Ext(draw), Record::End]);
    write_records(&mut mem, 0x1100, &[Record::Ext(other_draw), Record::End]);
    write_records(&mut mem, 0x1200, &[Record::Ext(vp_change), Record::End]);

    let h0 = CommandHandle(0x1000);
    let h1 = CommandHandle(0x1100);
    let h_mut = CommandHandle(0x1200);

    // Chained ops with matching origin share exact out_gen -> in_gen and leave queues[q].gen == pw.out_gen.
    let mut w = Walker::new(Default::default(), map);
    w.queue_origin(1, true);
    let ops = vec![
        PrewalkOp::Submit {
            handles: vec![h0],
            origin: true,
        },
        PrewalkOp::Submit {
            handles: vec![h1],
            origin: true,
        },
    ];
    w.prewalk_ops(&mut mem, 1, &ops);
    let q = w.prewalked_ops.get(&1).unwrap();
    assert_eq!(q[0].pw.in_gen, 0);
    assert_eq!(q[1].pw.in_gen, q[0].pw.out_gen);
    assert_ne!(q[1].pw.in_gen, u64::MAX);
    let expected_final_gen = q[1].pw.out_gen;

    w.submit(&mut mem, 1, &[h0]);
    w.submit(&mut mem, 1, &[h1]);
    assert_eq!(w.pw_stats.hits, 2);
    assert_eq!(w.pw_stats.misses, 0);
    assert_eq!(w.queues.get(&1).unwrap().state_gen, expected_final_gen);

    // Mutating queue state between prewalk_ops and submit invalidates the generation stamp -> state miss.
    w.prewalk_ops(&mut mem, 1, &[ops[0].clone()]);
    w.queue_origin(1, false);
    let misses_before = w.pw_stats.miss_state;
    w.submit(&mut mem, 1, &[h0]);
    assert_eq!(w.pw_stats.miss_state, misses_before + 1);
    // Applying another command via direct walk bumps state_gen past prewalked expectations cleanly.
    w.submit(&mut mem, 1, &[h_mut]);

    // Flipping queue_origin forces slow-path compare (in_gen = u64::MAX when origins[1] differs) cleanly.
    w.queue_origin(2, true);
    w.prewalk_ops(
        &mut mem,
        2,
        &[PrewalkOp::Submit {
            handles: vec![h0],
            origin: false,
        }],
    );
    assert_eq!(w.prewalked_ops[&2][0].pw.in_gen, u64::MAX);
    // Applying without updating queue_origin must miss on state check (origins[1] true != false).
    let miss_before = w.pw_stats.miss_state;
    w.submit(&mut mem, 2, &[h0]);
    assert_eq!(w.pw_stats.miss_state, miss_before + 1);
    // Updating queue_origin(2, false) before submit hits cleanly.
    w.prewalk_ops(
        &mut mem,
        2,
        &[PrewalkOp::Submit {
            handles: vec![h0],
            origin: false,
        }],
    );
    w.queue_origin(2, false);
    let hits_before = w.pw_stats.hits;
    w.submit(&mut mem, 2, &[h0]);
    assert_eq!(w.pw_stats.hits, hits_before + 1);
}
