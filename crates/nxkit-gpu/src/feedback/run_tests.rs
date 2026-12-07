use super::*;
use nxkit_metal::{Context, FrameRing};

#[test]
fn feedback_barriers_encode_on_their_passes() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let table = ArgumentTable::new(&ctx, 1, 1).unwrap();
    let mut ring = FrameRing::new(&ctx).unwrap();
    let mut frame = ring.begin().unwrap();
    let (before_compute, before_render, after_render) = feedback_barriers();
    let mut cp = frame.commands().begin_compute_pass(&table).unwrap();
    assert!(cp.encode(&ComputeCommand::Depend(before_compute)).is_ok());
    cp.end();
    let mut rp = frame
        .commands()
        .begin_render_pass(&RenderPassDesc::default(), &table)
        .unwrap();
    assert!(rp.encode(&RenderCommand::Depend(before_render)).is_ok());
    assert!(rp.encode(&RenderCommand::Depend(after_render)).is_ok());
    rp.end();
    let _ = frame.submit();
}
