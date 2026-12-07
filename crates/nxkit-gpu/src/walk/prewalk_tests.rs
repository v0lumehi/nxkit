use super::*;
use nxkit_metal::AddressMap;
use nxkit_nvn::mem::VecMem;
use nxkit_nvn::record::Record;
use nxkit_nvn::record::ext::{Ext, ExtCode};

fn write_records(mem: &mut VecMem, at: u64, recs: &[Record]) {
    let mut pos = at;
    for r in recs {
        let enc = r.encode().unwrap();
        let bytes = enc.as_bytes();
        mem.write(pos, bytes).unwrap();
        pos += bytes.len() as u64;
    }
}

#[test]
fn prewalk_followed_by_submit_matches_direct_submit_bit_for_bit() {
    let map = AddressMap::new(0x1000, 0x2000, 0x100).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x100);
    let mut mem_dir = VecMem::new(0x1000, 0x100);
    let clear = Ext::new(ExtCode::ClearColor, 0).u32(0xf);
    let recs = [Record::Ext(clear), Record::Draw, Record::End];
    write_records(&mut mem_pre, 0x1000, &recs);
    write_records(&mut mem_dir, 0x1000, &recs);

    let h = [CommandHandle(0x1000)];
    w_pre.prewalk(&mut mem_pre, 7, &h, true);
    w_pre.submit(&mut mem_pre, 7, &h);
    w_dir.submit(&mut mem_dir, 7, &h);

    let d_pre = w_pre.take();
    let d_dir = w_dir.take();
    assert_eq!(d_pre.draws, d_dir.draws);
    assert_eq!(d_pre.clears, d_dir.clears);
    assert!(w_pre.queues.get(&7).map(|qs| &qs.state) == w_dir.queues.get(&7).map(|qs| &qs.state));
}

#[test]
fn prewalk_defers_update_uniform_without_mutating_guest_memory_and_matches_direct_submit() {
    use nxkit_nvn::backend::{ShaderKey, StageKey};
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x200).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x200);
    let mut mem_dir = VecMem::new(0x1000, 0x200);
    let sk = [StageKey {
        index: 0,
        key: Some(ShaderKey([1; 8])),
        code: 0,
        code_len: 0,
    }];
    w_pre.program_set(0x2000, &sk);
    w_dir.program_set(0x2000, &sk);

    let prog = Ext::new(ExtCode::Program, 0).u64(0x2000).u32(0b01);
    let bind = Ext::new(ExtCode::UniformBuffer, 0).u64(0x2180).u64(16);
    let upd1 = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2180)
        .u64(16)
        .u64(0)
        .u32(0xdead_beef);
    let upd2 = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2180)
        .u64(16)
        .u64(0)
        .u32(0xcafe_babe);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let recs = [
        Record::Ext(prog),
        Record::Ext(bind),
        Record::Ext(upd1),
        Record::Ext(draw),
        Record::Ext(upd2),
        Record::Ext(draw),
        Record::End,
    ];
    write_records(&mut mem_pre, 0x1000, &recs);
    write_records(&mut mem_dir, 0x1000, &recs);

    let h = [CommandHandle(0x1000)];
    w_pre.prewalk(&mut mem_pre, 1, &h, true);
    let mut buf = [0u8; 4];
    mem_pre.read(0x1180, &mut buf).unwrap();
    assert_eq!(buf, [0, 0, 0, 0]);
    assert!(w_pre.prewalked.contains_key(&1));

    w_pre.submit(&mut mem_pre, 1, &h);
    w_dir.submit(&mut mem_dir, 1, &h);
    mem_pre.read(0x1180, &mut buf).unwrap();
    assert_eq!(u32::from_le_bytes(buf), 0xcafe_babe);
    let d_pre = w_pre.take();
    let d_dir = w_dir.take();
    assert_eq!(d_pre.draws, d_dir.draws);
    assert_eq!(
        &d_pre.draws[0].ubos[0].snapshot.as_ref().unwrap()[..4],
        &0xdead_beef_u32.to_le_bytes()
    );
    assert_eq!(
        &d_pre.draws[1].ubos[0].snapshot.as_ref().unwrap()[..4],
        &0xcafe_babe_u32.to_le_bytes()
    );
}

#[test]
fn prewalk_invalidates_on_program_set_and_recording_invalidation() {
    let map = AddressMap::new(0x1000, 0x2000, 0x100).unwrap();
    let mut w = Walker::new(Default::default(), map);
    let mut mem = VecMem::new(0x1000, 0x100);
    write_records(&mut mem, 0x1000, &[Record::Draw, Record::End]);
    let h = [CommandHandle(0x1000)];

    w.prewalk(&mut mem, 2, &h, true);
    assert!(w.prewalked.contains_key(&2));
    w.program_set(0x3000, &[]);
    assert!(!w.prewalked.contains_key(&2));

    w.prewalk(&mut mem, 2, &h, true);
    assert!(w.prewalked.contains_key(&2));
    // Unrelated invalidation outside the recording's span keeps the speculative walk cached.
    w.invalidations().push(0x1080, 0x10c0);
    w.drain_invalidations();
    assert!(w.prewalked.contains_key(&2));
    // Overlapping invalidation evicts the cached walk, falling back cleanly to a direct submit.
    w.invalidations().push(0x1000, 0x1040);
    w.submit(&mut mem, 2, &h);
    assert!(!w.prewalked.contains_key(&2));
    assert_eq!(w.take().draws.len(), 1);
}

#[test]
fn prewalk_works_after_prior_update_uniform_and_refreshes_overlapping_ubos_on_apply() {
    use nxkit_nvn::backend::{ShaderKey, StageKey};
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x200).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x200);
    let mut mem_dir = VecMem::new(0x1000, 0x200);
    let sk = [StageKey {
        index: 0,
        key: Some(ShaderKey([1; 8])),
        code: 0,
        code_len: 0,
    }];
    w_pre.program_set(0x2000, &sk);
    w_dir.program_set(0x2000, &sk);

    // Prior UpdateUniform marks GPU 0x2100..0x2104 (host 0x1100..0x1104) in self.updated permanently.
    let upd = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2100)
        .u64(16)
        .u64(0)
        .u32(0x1122_3344);
    write_records(&mut mem_pre, 0x1000, &[Record::Ext(upd), Record::End]);
    write_records(&mut mem_dir, 0x1000, &[Record::Ext(upd), Record::End]);
    w_pre.submit(&mut mem_pre, 1, &[CommandHandle(0x1000)]);
    w_dir.submit(&mut mem_dir, 1, &[CommandHandle(0x1000)]);
    w_pre.take();
    w_dir.take();

    // Second recording binds vertex program, overlapping UBO (slot 0 at 0x2100), and non-overlapping UBO (slot 1 at 0x2140).
    let prog = Ext::new(ExtCode::Program, 0).u64(0x2000).u32(0b01);
    let bind0 = Ext::new(ExtCode::UniformBuffer, 0).u64(0x2100).u64(16);
    let bind1 = Ext::new(ExtCode::UniformBuffer, 1).u64(0x2140).u64(16);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let recs = [
        Record::Ext(prog),
        Record::Ext(bind0),
        Record::Ext(bind1),
        Record::Ext(draw),
        Record::End,
    ];
    write_records(&mut mem_pre, 0x1060, &recs);
    write_records(&mut mem_dir, 0x1060, &recs);
    let h = [CommandHandle(0x1060)];

    w_pre.prewalk(&mut mem_pre, 1, &h, true);
    assert!(w_pre.prewalked.contains_key(&1));

    // Mutate overlapping UBO in guest memory before CPU signals release / submit runs.
    mem_pre
        .write(0x1100, &0xaabb_ccdd_u32.to_le_bytes())
        .unwrap();
    mem_dir
        .write(0x1100, &0xaabb_ccdd_u32.to_le_bytes())
        .unwrap();

    w_pre.submit(&mut mem_pre, 1, &h);
    w_dir.submit(&mut mem_dir, 1, &h);
    let d_pre = w_pre.take();
    let d_dir = w_dir.take();
    assert_eq!(d_pre.draws, d_dir.draws);
    let snap = d_pre.draws[0].ubos[0].snapshot.as_ref().unwrap();
    assert_eq!(&snap[..4], &0xaabb_ccdd_u32.to_le_bytes());
    assert!(d_pre.draws[0].ubos[1].snapshot.is_none());
}

#[test]
fn prewalk_disjoint_update_uniform_takes_fast_path_and_matches_direct_submit() {
    use nxkit_nvn::backend::{ShaderKey, StageKey};
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x200).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x200);
    let mut mem_dir = VecMem::new(0x1000, 0x200);
    let sk = [StageKey {
        index: 0,
        key: Some(ShaderKey([1; 8])),
        code: 0,
        code_len: 0,
    }];
    w_pre.program_set(0x2000, &sk);
    w_dir.program_set(0x2000, &sk);

    let prog = Ext::new(ExtCode::Program, 0).u64(0x2000).u32(0b01);
    let bind = Ext::new(ExtCode::UniformBuffer, 0).u64(0x2140).u64(16);
    let upd = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2180)
        .u64(16)
        .u64(0)
        .u32(0x1234_5678);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let recs = [
        Record::Ext(prog),
        Record::Ext(bind),
        Record::Ext(upd),
        Record::Ext(draw),
        Record::End,
    ];
    write_records(&mut mem_pre, 0x1000, &recs);
    write_records(&mut mem_dir, 0x1000, &recs);

    let h = [CommandHandle(0x1000)];
    w_pre.prewalk(&mut mem_pre, 1, &h, true);
    let pw = w_pre.prewalked.get(&1).unwrap();
    assert!(!pw.needs_snaps);
    assert_eq!(pw.unique_ubos, vec![(0x2140, 16)]);
    assert_eq!(pw.updates.len(), 1);

    w_pre.submit(&mut mem_pre, 1, &h);
    w_dir.submit(&mut mem_dir, 1, &h);
    let mut buf = [0u8; 4];
    mem_pre.read(0x1180, &mut buf).unwrap();
    assert_eq!(u32::from_le_bytes(buf), 0x1234_5678);
    let d_pre = w_pre.take();
    let d_dir = w_dir.take();
    assert_eq!(d_pre.draws, d_dir.draws);
    assert!(d_pre.draws[0].ubos[0].snapshot.is_none());
}

#[test]
fn insert_merged_and_ranges_overlap_coalesce_alternating_writes() {
    let mut ranges = Vec::new();
    Walker::insert_merged(&mut ranges, 0x2000, 0x2010, 512);
    Walker::insert_merged(&mut ranges, 0x4000, 0x4010, 512);
    Walker::insert_merged(&mut ranges, 0x2010, 0x2020, 512);
    Walker::insert_merged(&mut ranges, 0x4010, 0x4020, 512);
    Walker::insert_merged(&mut ranges, 0x2008, 0x2030, 512);
    assert_eq!(ranges, vec![(0x2000, 0x2030), (0x4000, 0x4020)]);
    assert!(!Walker::ranges_overlap(&ranges, 0x2030, 16));
    assert!(Walker::ranges_overlap(&ranges, 0x2028, 16));
    assert!(Walker::ranges_overlap(&ranges, 0x3ff0, 32));
    assert!(!Walker::ranges_overlap(&ranges, 0x5000, 64));
}

#[test]
fn sort_and_merge_and_two_pointer_overlaps_any_match_unsorted_intervals() {
    let mut spans = vec![
        (0x3000, 0x3020),
        (0x1000, 0x1010),
        (0x1010, 0x1040),
        (0x2000, 0x2000),
    ];
    sort_and_merge(&mut spans);
    assert_eq!(spans, vec![(0x1000, 0x1040), (0x3000, 0x3020)]);
    let pw = PreWalked {
        handles: Vec::new(),
        origin_lower_left: true,
        in_state: Box::new(State::default()),
        out_state: Box::new(State::default()),
        in_gen: 0,
        out_gen: 1,
        prog_epoch: 0,
        updated_epoch: 0,
        needs_snaps: false,
        spans,
        updates: Vec::new(),
        unique_ubos: Vec::new(),
        ubo_draws: FastMap::default(),
        detail: FrameDetail::default(),
        records: 0,
    };
    assert!(!pw.overlaps_any(&[]));
    assert!(!pw.overlaps_any(&[(0x500, 0x1000), (0x1040, 0x3000), (0x3020, 0x4000)]));
    assert!(pw.overlaps_any(&[(0x1030, 0x1050)]));
    assert!(pw.overlaps_any(&[(0x500, 0x900), (0x2ff0, 0x3010)]));
}

#[test]
fn targeted_ubo_draws_refresh_only_affected_draws_and_matches_direct_submit() {
    use nxkit_nvn::backend::{ShaderKey, StageKey};
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x300).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x300);
    let mut mem_dir = VecMem::new(0x1000, 0x300);
    let sk = [StageKey {
        index: 0,
        key: Some(ShaderKey([1; 8])),
        code: 0,
        code_len: 0,
    }];
    w_pre.program_set(0x2000, &sk);
    w_dir.program_set(0x2000, &sk);

    let prog = Ext::new(ExtCode::Program, 0).u64(0x2000).u32(0b01);
    let bind_a = Ext::new(ExtCode::UniformBuffer, 0).u64(0x2200).u64(16);
    let bind_b = Ext::new(ExtCode::UniformBuffer, 0).u64(0x2240).u64(16);
    let upd_a1 = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2200)
        .u64(16)
        .u64(0)
        .u32(0xaaaa_0001);
    let upd_a2 = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2200)
        .u64(16)
        .u64(0)
        .u32(0xaaaa_0002);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let recs = [
        Record::Ext(prog),
        Record::Ext(bind_b),
        Record::Ext(draw), // 0: binds B only
        Record::Ext(bind_a),
        Record::Ext(upd_a1),
        Record::Ext(draw), // 1: binds A with a1
        Record::Ext(bind_b),
        Record::Ext(draw), // 2: binds B only
        Record::Ext(upd_a2),
        Record::Ext(bind_a),
        Record::Ext(draw), // 3: binds A with a2
        Record::End,
    ];
    write_records(&mut mem_pre, 0x1000, &recs);
    write_records(&mut mem_dir, 0x1000, &recs);

    let h = [CommandHandle(0x1000)];
    w_pre.prewalk(&mut mem_pre, 1, &h, true);
    w_pre.submit(&mut mem_pre, 1, &h);
    w_dir.submit(&mut mem_dir, 1, &h);

    let d_pre = w_pre.take();
    let d_dir = w_dir.take();
    assert_eq!(d_pre.draws, d_dir.draws);
    assert!(d_pre.draws[0].ubos[0].snapshot.is_none());
    assert_eq!(
        &d_pre.draws[1].ubos[0].snapshot.as_ref().unwrap()[..4],
        &0xaaaa_0001_u32.to_le_bytes()
    );
    assert!(d_pre.draws[2].ubos[0].snapshot.is_none());
    assert_eq!(
        &d_pre.draws[3].ubos[0].snapshot.as_ref().unwrap()[..4],
        &0xaaaa_0002_u32.to_le_bytes()
    );
}

#[test]
fn prewalk_pieces_followed_by_submit_range_matches_direct_walk_and_drains() {
    use nxkit_nvn::backend::{ShaderKey, StageKey};
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x400).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x400);
    let mut mem_dir = VecMem::new(0x1000, 0x400);
    let sk = [StageKey {
        index: 0,
        key: Some(ShaderKey([1; 8])),
        code: 0,
        code_len: 0,
    }];
    w_pre.program_set(0x2000, &sk);
    w_dir.program_set(0x2000, &sk);

    let prog = Ext::new(ExtCode::Program, 0).u64(0x2000).u32(0b01);
    let bind = Ext::new(ExtCode::UniformBuffer, 0).u64(0x2200).u64(16);
    let upd = Ext::new(ExtCode::UpdateUniform, 4)
        .u64(0x2240)
        .u64(16)
        .u64(0)
        .u32(0x1122_3344);
    let wait = Ext::new(ExtCode::WaitEvent, 0)
        .u64(0x2300)
        .u64(0x0000_0003);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let recs = [
        Record::Ext(prog),
        Record::Ext(bind),
        Record::Ext(draw),
        Record::Ext(wait),
        Record::Ext(upd),
        Record::Ext(draw),
        Record::End,
    ];
    write_records(&mut mem_pre, 0x1000, &recs);
    write_records(&mut mem_dir, 0x1000, &recs);

    let mut at = Vec::new();
    nxkit_nvn::decode::queue_marks_at(&mem_pre, 0x1000, &mut at).unwrap();
    assert_eq!(at.len(), 1);
    let place = at[0].1.clone();
    let h = CommandHandle(0x1000);
    let pieces = vec![
        (h, vec![0x1000], Some(place.clone())),
        (h, place.clone(), None),
    ];

    w_pre.prewalk_pieces(&mut mem_pre, 1, &pieces, true);
    assert_eq!(w_pre.prewalked_pieces.get(&1).map(|q| q.len()), Some(2));

    w_pre.submit_range(&mut mem_pre, 1, 0x1000, &[0x1000], Some(place.clone()));
    assert_eq!(w_pre.prewalked_pieces.get(&1).map(|q| q.len()), Some(1));
    w_pre.submit_range(&mut mem_pre, 1, 0x1000, &place, None);
    assert!(!w_pre.prewalked_pieces.contains_key(&1));

    w_dir.submit_range(&mut mem_dir, 1, 0x1000, &[0x1000], Some(place.clone()));
    w_dir.submit_range(&mut mem_dir, 1, 0x1000, &place, None);

    let d_pre = w_pre.take();
    let d_dir = w_dir.take();
    assert_eq!(d_pre.draws, d_dir.draws);
    let mut buf = [0u8; 4];
    mem_pre.read(0x1240, &mut buf).unwrap();
    assert_eq!(
        u32::from_le_bytes(buf),
        0x1122_3344
    );
}

#[test]
fn prewalk_ops_incrementally_reuses_prefix_and_truncates_on_invalidation() {
    use nxkit_nvn::backend::{PrewalkOp, ShaderKey, StageKey};
    use nxkit_nvn::ext::DrawKind;

    let map = AddressMap::new(0x1000, 0x2000, 0x1000).unwrap();
    let mut w_pre = Walker::new(Default::default(), map);
    let mut w_dir = Walker::new(Default::default(), map);
    let mut mem_pre = VecMem::new(0x1000, 0x1000);
    let mut mem_dir = VecMem::new(0x1000, 0x1000);
    let sk = [StageKey {
        index: 0,
        key: Some(ShaderKey([2; 8])),
        code: 0,
        code_len: 0,
    }];
    w_pre.program_set(0x2000, &sk);
    w_dir.program_set(0x2000, &sk);

    let prog = Ext::new(ExtCode::Program, 0).u64(0x2000).u32(0b01);
    let draw = Ext::new(ExtCode::Draw, DrawKind::Arrays as u16)
        .u32(4)
        .u32(0)
        .u32(3);
    let wait = Ext::new(ExtCode::WaitEvent, 0).u64(0x2800).u64(1);

    // Submits at 0x1000 (Whole), 0x1200 (Piece + Piece), and 0x1400 (Whole tail).
    write_records(
        &mut mem_pre,
        0x1000,
        &[Record::Ext(prog), Record::Ext(draw), Record::End],
    );
    write_records(
        &mut mem_dir,
        0x1000,
        &[Record::Ext(prog), Record::Ext(draw), Record::End],
    );
    let split_recs = [
        Record::Ext(draw),
        Record::Ext(wait),
        Record::Ext(draw),
        Record::End,
    ];
    write_records(&mut mem_pre, 0x1200, &split_recs);
    write_records(&mut mem_dir, 0x1200, &split_recs);
    write_records(&mut mem_pre, 0x1400, &[Record::Ext(draw), Record::End]);
    write_records(&mut mem_dir, 0x1400, &[Record::Ext(draw), Record::End]);

    let mut at = Vec::new();
    nxkit_nvn::decode::queue_marks_at(&mem_pre, 0x1200, &mut at).unwrap();
    let place = at[0].1.clone();

    let h0 = CommandHandle(0x1000);
    let h1 = CommandHandle(0x1200);
    let h2 = CommandHandle(0x1400);
    let ops_initial = vec![
        PrewalkOp::Submit {
            handles: vec![h0],
            origin: true,
        },
        PrewalkOp::Piece {
            handle: h1,
            start: vec![0x1200],
            stop: Some(place.clone()),
            origin: false,
        },
    ];
    w_pre.prewalk_ops(&mut mem_pre, 1, &ops_initial);
    assert_eq!(w_pre.prewalked_ops.get(&1).map(|q| q.len()), Some(2));
    // Mark first entry so we verify prefix reuse preserves it across incremental extension.
    let first_ptr = std::sync::Arc::as_ptr(&w_pre.prewalked_ops[&1][0].pw.detail.draws[0]);

    let ops_extended = vec![
        ops_initial[0].clone(),
        ops_initial[1].clone(),
        PrewalkOp::Piece {
            handle: h1,
            start: place.clone(),
            stop: None,
            origin: false,
        },
        PrewalkOp::Submit {
            handles: vec![h2],
            origin: true,
        },
    ];
    w_pre.prewalk_ops(&mut mem_pre, 1, &ops_extended);
    assert_eq!(w_pre.prewalked_ops.get(&1).map(|q| q.len()), Some(4));
    assert_eq!(
        std::sync::Arc::as_ptr(&w_pre.prewalked_ops[&1][0].pw.detail.draws[0]),
        first_ptr,
        "matching prefix entry must be reused"
    );

    // Invalidating 0x1200..0x1280 drops op 1..3 while keeping op 0 (at 0x1000).
    w_pre.invalidations().push(0x1200, 0x1280);
    w_pre.drain_invalidations();
    assert_eq!(w_pre.prewalked_ops.get(&1).map(|q| q.len()), Some(1));

    // Re-prewalk remaining ops and consume all 4 in order.
    w_pre.prewalk_ops(&mut mem_pre, 1, &ops_extended);
    w_pre.queue_origin(1, true);
    w_pre.submit(&mut mem_pre, 1, &[h0]);
    w_pre.queue_origin(1, false);
    w_pre.submit_range(&mut mem_pre, 1, 0x1200, &[0x1200], Some(place.clone()));
    w_pre.submit_range(&mut mem_pre, 1, 0x1200, &place, None);
    w_pre.queue_origin(1, true);
    w_pre.submit(&mut mem_pre, 1, &[h2]);
    assert_eq!(w_pre.pw_stats.hits, 4);
    assert_eq!(w_pre.pw_stats.misses, 0);
    assert!(!w_pre.prewalked_ops.contains_key(&1));

    w_dir.queue_origin(1, true);
    w_dir.submit(&mut mem_dir, 1, &[h0]);
    w_dir.queue_origin(1, false);
    w_dir.submit_range(&mut mem_dir, 1, 0x1200, &[0x1200], Some(place.clone()));
    w_dir.submit_range(&mut mem_dir, 1, 0x1200, &place, None);
    w_dir.queue_origin(1, true);
    w_dir.submit(&mut mem_dir, 1, &[h2]);

    assert_eq!(w_pre.take().draws, w_dir.take().draws);
}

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
