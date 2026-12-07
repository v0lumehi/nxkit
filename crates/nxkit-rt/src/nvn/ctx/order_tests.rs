use super::*;

fn piece_op(handle: u64, start: Vec<u64>, stop: Option<Vec<u64>>) -> Op {
    Op::Piece {
        handle: CommandHandle(handle),
        start,
        stop,
        origin: true,
        cuts: Vec::new(),
    }
}

#[test]
fn pick_pretarget_skips_syncs_and_collects_all_queue_ops_in_order() {
    use nxkit_nvn::backend::PrewalkOp;

    let mut gate = Gate::new(true);
    gate.push(1, Op::Wait { sync: 1 });
    gate.push(
        1,
        Op::Submit {
            handles: vec![CommandHandle(0x100)],
            origin: false,
        },
    );
    gate.push(1, Op::Fence { sync: 2 });
    gate.push(1, piece_op(0x300, vec![0x300], Some(vec![0x340])));
    gate.push(1, piece_op(0x300, vec![0x340], None));
    gate.push(
        1,
        Op::Submit {
            handles: vec![CommandHandle(0x200), CommandHandle(0x100)],
            origin: true,
        },
    );
    // Ops on another queue are excluded.
    gate.push(
        2,
        Op::Submit {
            handles: vec![CommandHandle(0x900)],
            origin: false,
        },
    );

    let Some(PreTarget::Ops { ops, pre_handles }) = pick_pretarget(&gate, 1) else {
        panic!("expected Ops target");
    };
    assert_eq!(
        ops,
        vec![
            PrewalkOp::Submit {
                handles: vec![CommandHandle(0x100)],
                origin: false,
            },
            PrewalkOp::Piece {
                handle: CommandHandle(0x300),
                start: vec![0x300],
                stop: Some(vec![0x340]),
                origin: true,
            },
            PrewalkOp::Piece {
                handle: CommandHandle(0x300),
                start: vec![0x340],
                stop: None,
                origin: true,
            },
            PrewalkOp::Submit {
                handles: vec![CommandHandle(0x200), CommandHandle(0x100)],
                origin: true,
            },
        ]
    );
    assert_eq!(
        pre_handles,
        vec![
            CommandHandle(0x100),
            CommandHandle(0x300),
            CommandHandle(0x200),
        ]
    );
}
