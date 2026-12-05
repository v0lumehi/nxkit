//! GPU pass-to-pass synchronization fences (`MTLFence`).
//!
//! A `Fence` orders specific encoder stages on one pass after specific encoder stages on an earlier pass without
//! draining unrelated passes in the queue. Updating and waiting on the same fence inside the same command encoder is a
//! GPU deadlock; callers must synchronize within a single encoder using `Dependency` (`Scope::WithinPass`).

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTL4CommandEncoder, MTLFence, MTLStages};

use crate::barrier::Stages;
use crate::error::{MetalError, Result};

/// A Metal GPU fence shared across encoders in a command buffer or across command buffers on a queue.
#[derive(Clone)]
pub struct Fence {
    raw: Retained<ProtocolObject<dyn MTLFence>>,
}

// SAFETY: `MTLFence` is an opaque Metal synchronization handle safe to clone and pass between threads; actual
// ordering happens on the GPU timeline via serialized command buffer submission on one queue.
unsafe impl Send for Fence {}
// SAFETY: see `Send`.
unsafe impl Sync for Fence {}

impl Fence {
    pub(crate) fn new(raw: Retained<ProtocolObject<dyn MTLFence>>) -> Self {
        Self { raw }
    }

    pub(crate) fn update<E: MTL4CommandEncoder + Message>(
        &self,
        enc: &E,
        stages: Stages,
        allowed: Stages,
    ) -> Result<()> {
        let mtl = stages_to_mtl(stages, allowed)?;
        enc.updateFence_afterEncoderStages(&self.raw, mtl);
        Ok(())
    }

    pub(crate) fn wait<E: MTL4CommandEncoder + Message>(
        &self,
        enc: &E,
        stages: Stages,
        allowed: Stages,
    ) -> Result<()> {
        let mtl = stages_to_mtl(stages, allowed)?;
        enc.waitForFence_beforeEncoderStages(&self.raw, mtl);
        Ok(())
    }

    pub(crate) fn apply_render<E: MTL4CommandEncoder + Message>(
        &self,
        enc: &E,
        stages: Stages,
        is_wait: bool,
    ) -> Result<()> {
        let allowed = Stages::VERTEX | Stages::FRAGMENT | Stages::OBJECT | Stages::MESH;
        if is_wait {
            self.wait(enc, stages, allowed)
        } else {
            self.update(enc, stages, allowed)
        }
    }
}

fn stages_to_mtl(stages: Stages, allowed: Stages) -> Result<MTLStages> {
    if !allowed.contains(stages) {
        return Err(MetalError::Invalid(
            "fence stages are not supported by this encoder",
        ));
    }
    let mut mtl = MTLStages::empty();
    if stages.contains(Stages::VERTEX) {
        mtl |= MTLStages::Vertex;
    }
    if stages.contains(Stages::FRAGMENT) {
        mtl |= MTLStages::Fragment;
    }
    if stages.contains(Stages::OBJECT) {
        mtl |= MTLStages::Object;
    }
    if stages.contains(Stages::MESH) {
        mtl |= MTLStages::Mesh;
    }
    if stages.contains(Stages::DISPATCH) {
        mtl |= MTLStages::Dispatch;
    }
    if stages.contains(Stages::BLIT) {
        mtl |= MTLStages::Blit;
    }
    if mtl.is_empty() {
        return Err(MetalError::Invalid("fence stages must not be empty"));
    }
    Ok(mtl)
}
