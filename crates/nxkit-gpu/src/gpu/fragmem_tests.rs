use super::*;
use crate::detail::{DrawDetail, ProgramRef, UboDetail};
use crate::ordinal::ordinals;
use crate::passmerge::PassMerge;
use nxkit_metal::Context;
use nxkit_nvn::frame::{CmdStream, DrawState};
use nxkit_nvn::passes::{Boundary, Pass, PassKind};
use std::sync::Arc;

fn empty_draw() -> DrawDetail {
    DrawDetail {
        program: ProgramRef {
            vertex: Arc::<str>::from(""),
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
        args: DrawArgs::Arrays {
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
        feedback_input: false,
        capture: None,
    }
}

#[test]
fn draw_range_overlap_checks_exec_order_and_addresses() {
    let writes = [FragWrite {
        exec_pos: 2,
        start: 0x1000,
        end: 0x1400,
    }];
    let mut draw = empty_draw();
    draw.sbufs.push(UboDetail {
        stage: Stage::Compute,
        slot: 0,
        address: 0x2000,
        size: 0x100,
        snapshot: None,
    });
    let bounds = (0x1000, 0x1400);
    assert!(!draw_touches_write(&draw, &writes, bounds, 3));
    draw.sbufs[0].address = 0x1200;
    assert!(!draw_touches_write(&draw, &writes, bounds, 2));
    assert!(draw_touches_write(&draw, &writes, bounds, 3));
    draw.sbufs.clear();
    draw.args = DrawArgs::MeshTasksIndirect { indirect: 0x13fc };
    assert!(draw_touches_write(&draw, &writes, bounds, 4));
}

#[test]
fn conservative_fallback_and_copy_overlap_respect_exec_order() {
    let writes = [FragWrite {
        exec_pos: 1,
        start: 0x5000,
        end: 0x5100,
    }];
    let mut detail = FrameDetail::default();
    detail.copies.push(crate::detail::CopyDetail {
        kind: CopyKind::BufferToBuffer,
        src_addr: 0x5080,
        dst_addr: 0x8000,
        bytes: 16,
        ..Default::default()
    });
    let mut rec = CmdStream::new();
    let empty = rec.push_list(&[]);
    rec.cmds.push(Cmd::Dispatch {
        reads: empty,
        writes: empty,
    });
    rec.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: empty,
    });
    rec.cmds.push(Cmd::BufferCopy);
    let mut frame = Frame::default();
    frame.append(&rec);
    let plan = PassPlan::from_parts(
        vec![
            Pass::from_parts(PassKind::Compute, Boundary::Start, 0..1, 0..0, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Foreign, 1..2, 0..0, 0..0, 0..0),
            Pass::from_parts(PassKind::Copy, Boundary::Foreign, 2..3, 0..0, 0..0, 0..0),
        ],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Default::default(),
    );
    let ords = ordinals(&frame);
    let exec_of: Vec<usize> = (0..plan.passes.len()).collect();
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let mut cache = FragMemCache::default();
    let r = evaluate_passes(
        &progs, &frame, &plan, &detail, &ords, &exec_of, &writes, None, &mut cache,
    );
    assert_eq!(r, vec![false, false, true]);
    detail.copies[0].src_addr = 0x9000;
    let mut r2 = evaluate_passes(
        &progs,
        &frame,
        &plan,
        &detail,
        &ords,
        &exec_of,
        &writes,
        Some(0),
        &mut cache,
    );
    assert_eq!(r2, vec![false, true, true]);
    let mut arrays = empty_draw();
    arrays.sbufs.push(UboDetail {
        stage: Stage::Fragment,
        slot: 0,
        address: 0x5040,
        size: 64,
        snapshot: None,
    });
    detail.draws.push(Arc::new(arrays));
    let writes0 = [FragWrite {
        exec_pos: 0,
        start: 0x5000,
        end: 0x5100,
    }];
    r2 = evaluate_passes(
        &progs, &frame, &plan, &detail, &ords, &exec_of, &writes0, None, &mut cache,
    );
    assert!(!r2[1]);
    let mut mesh_ind = empty_draw();
    mesh_ind.args = DrawArgs::MeshTasksIndirect { indirect: 0x5040 };
    detail.draws[0] = Arc::new(mesh_ind);
    let r3 = evaluate_passes(
        &progs, &frame, &plan, &detail, &ords, &exec_of, &writes0, None, &mut cache,
    );
    assert!(r3[1]);
}

#[test]
fn frag_keys_fast_path_and_slow_path_match() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let merge = PassMerge::default();
    let mut cache = FragMemCache::default();
    let k_clean: Arc<str> = Arc::from("clean_fs");
    let k_write: Arc<str> = Arc::from("write_fs");
    cache.by_key[0].insert(
        k_clean.to_string(),
        StageMeta {
            writes_memory: false,
            ..Default::default()
        },
    );
    cache.by_key[0].insert(
        k_write.to_string(),
        StageMeta {
            writes_memory: true,
            rw_sbuf_mask: 1,
            ..Default::default()
        },
    );

    let mut rec = CmdStream::new();
    let empty = rec.push_list(&[]);
    rec.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: empty,
    });
    rec.cmds.push(Cmd::BufferCopy);
    let mut frame = Frame::default();
    frame.append(&rec);
    let plan = PassPlan::from_parts(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Start, 0..1, 0..0, 0..0, 0..0),
            Pass::from_parts(PassKind::Copy, Boundary::Foreign, 1..2, 0..0, 0..0, 0..0),
        ],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Default::default(),
    );
    let ords = ordinals(&frame);

    // Fast path: frag_keys has only non-writing shaders -> skips pass scan and returns all false.
    let mut d_clean = empty_draw();
    d_clean.program.fragment = Some(Arc::clone(&k_clean));
    let mut fast = FrameDetail::default();
    fast.push_draw(Arc::new(d_clean));
    assert_eq!(
        pass_frag_mem_barriers(&mut cache, &progs, &frame, &plan, &fast, &ords, &merge),
        vec![false, false]
    );

    // Slow path: frag_keys contains a writing shader -> runs full overlap check and flags overlapping copy.
    let mut d_write = empty_draw();
    d_write.program.fragment = Some(Arc::clone(&k_write));
    d_write.sbufs.push(UboDetail {
        stage: Stage::Fragment,
        slot: 0,
        address: 0x5000,
        size: 0x100,
        snapshot: None,
    });
    let mut slow = FrameDetail::default();
    slow.push_draw(Arc::new(d_write));
    slow.copies.push(crate::detail::CopyDetail {
        kind: CopyKind::BufferToBuffer,
        src_addr: 0x5080,
        dst_addr: 0x9000,
        bytes: 16,
        ..Default::default()
    });
    assert_eq!(
        pass_frag_mem_barriers(&mut cache, &progs, &frame, &plan, &slow, &ords, &merge),
        vec![false, true]
    );
}

#[test]
fn mixed_writer_and_repeated_non_writer_draws_track_exact_barriers() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let k_clean: Arc<str> = Arc::from("clean_fs");
    let k_write: Arc<str> = Arc::from("write_fs");
    let mut cache = FragMemCache::default();
    cache.by_key[0].insert(
        k_clean.to_string(),
        StageMeta {
            writes_memory: false,
            ..Default::default()
        },
    );
    cache.by_key[0].insert(
        k_write.to_string(),
        StageMeta {
            writes_memory: true,
            rw_sbuf_mask: 1,
            ..Default::default()
        },
    );
    let mut rec = CmdStream::new();
    let empty = rec.push_list(&[]);
    for _ in 0..4 {
        rec.cmds.push(Cmd::Draw {
            state: DrawState::default(),
            reads: empty,
        });
    }
    rec.cmds.push(Cmd::BufferCopy);
    let mut frame = Frame::default();
    frame.append(&rec);
    let plan = PassPlan::from_parts(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Start, 0..4, 0..0, 0..0, 0..0),
            Pass::from_parts(PassKind::Copy, Boundary::Foreign, 4..5, 0..0, 0..0, 0..0),
        ],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Default::default(),
    );
    let ords = ordinals(&frame);
    let merge = PassMerge::identity(plan.passes.len());

    let mut d_clean1 = empty_draw();
    d_clean1.program.fragment = Some(Arc::clone(&k_clean));
    let mut d_clean2 = empty_draw();
    d_clean2.program.fragment = Some(Arc::clone(&k_clean));
    d_clean2.raster.depth_clamp = true;
    let mut d_write = empty_draw();
    d_write.program.fragment = Some(Arc::clone(&k_write));
    d_write.sbufs.push(UboDetail {
        stage: Stage::Fragment,
        slot: 0,
        address: 0x8000,
        size: 0x100,
        snapshot: None,
    });

    let arc_clean1 = Arc::new(d_clean1);
    let mut detail = FrameDetail::default();
    detail.push_draw(Arc::clone(&arc_clean1));
    detail.push_draw(arc_clean1); // adjacent repeated Arc<DrawDetail>
    detail.push_draw(Arc::new(d_clean2)); // distinct draw sharing non-writer kptr
    detail.push_draw(Arc::new(d_write));
    detail.copies.push(crate::detail::CopyDetail {
        kind: CopyKind::BufferToBuffer,
        src_addr: 0x8040,
        dst_addr: 0xa000,
        bytes: 32,
        ..Default::default()
    });
    assert_eq!(
        pass_frag_mem_barriers(&mut cache, &progs, &frame, &plan, &detail, &ords, &merge),
        vec![false, true]
    );
}

#[test]
fn raw_plus_fold_merged_tails_matches_pass_frag_mem_barriers() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let progs = Programs::new(&ctx, std::path::PathBuf::from("/nonexistent"));
    let mut cache = FragMemCache::default();
    let k_write = Arc::<str>::from("anchor_writer");
    cache.by_key[0].insert(
        k_write.to_string(),
        StageMeta {
            writes_memory: true,
            rw_sbuf_mask: 1,
            ..Default::default()
        },
    );

    let mut rec = CmdStream::new();
    let empty = rec.push_list(&[]);
    rec.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: empty,
    });
    rec.cmds.push(Cmd::BufferCopy);
    rec.cmds.push(Cmd::Draw {
        state: DrawState::default(),
        reads: empty,
    });
    let mut frame = Frame::default();
    frame.append(&rec);
    let plan = PassPlan::from_parts(
        vec![
            Pass::from_parts(PassKind::Render, Boundary::Start, 0..1, 0..0, 0..0, 0..0),
            Pass::from_parts(PassKind::Copy, Boundary::Foreign, 1..2, 0..0, 0..0, 0..0),
            Pass::from_parts(PassKind::Render, Boundary::Foreign, 2..3, 0..0, 0..0, 0..0),
        ],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Default::default(),
    );
    let ords = ordinals(&frame);

    let mut tails = FastMap::default();
    tails.insert(2usize, vec![1usize]);
    let merge = PassMerge {
        order: vec![0, 2],
        tails,
        hoisted: 0,
        merged: 1,
    };

    let mut d_write = empty_draw();
    d_write.program.fragment = Some(Arc::clone(&k_write));
    d_write.sbufs.push(UboDetail {
        stage: Stage::Fragment,
        slot: 0,
        address: 0x9000,
        size: 0x100,
        snapshot: None,
    });
    let d_tail = empty_draw();
    let mut detail = FrameDetail::default();
    detail.push_draw(Arc::new(d_write));
    detail.push_draw(Arc::new(d_tail));
    detail.copies.push(crate::detail::CopyDetail {
        kind: CopyKind::BufferToBuffer,
        src_addr: 0x9020,
        dst_addr: 0xb000,
        bytes: 32,
        ..Default::default()
    });

    let via_barriers =
        pass_frag_mem_barriers(&mut cache, &progs, &frame, &plan, &detail, &ords, &merge);
    let mut via_raw = pass_frag_mem_raw(&mut cache, &progs, &frame, &plan, &detail, &ords);
    fold_merged_tails(&mut via_raw, &merge.tails);
    assert_eq!(via_raw, vec![false, true, true]);
    assert_eq!(via_raw, via_barriers);
}
