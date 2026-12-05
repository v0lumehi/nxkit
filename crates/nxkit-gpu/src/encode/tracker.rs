//! What the encoder has set on the render pass.

use super::*;

/// What the encoder has set. It starts empty, so the first draw sets everything.
pub(super) struct Tracker {
    size: [u32; 2],
    pub(super) pipeline: Option<u64>,
    pub(super) depth_stencil: Option<DepthStencilDesc>,
    cull: Option<CullMode>,
    pub(super) winding: Option<Winding>,
    pub(super) fill: Option<FillMode>,
    pub(super) bias: Option<DepthBias>,
    pub(super) clip: Option<DepthClip>,
    dynamic: Option<DynamicDetail>,
    pub(super) vertex_args: Option<u64>,
    pub(super) fragment_args: Option<u64>,
    pub(super) object_args: Option<u64>,
    pub(super) streams: [Option<u64>; 32],
}

impl Tracker {
    pub(super) fn new(size: [u32; 2]) -> Self {
        Self {
            size,
            pipeline: None,
            depth_stencil: None,
            cull: None,
            winding: None,
            fill: None,
            bias: None,
            clip: None,
            dynamic: None,
            vertex_args: None,
            fragment_args: None,
            object_args: None,
            streams: [None; 32],
        }
    }

    /// The state that an ICB execution leaves undefined.
    pub(super) fn after_icb(&mut self) {
        let (size, dynamic, cull) = (self.size, self.dynamic, self.cull);
        *self = Self::new(size);
        self.dynamic = dynamic;
        self.cull = cull;
    }

    /// Forgets everything that was set: a partial clear (`partial`) set its own pipeline and state.
    pub(super) fn forget(&mut self) {
        *self = Self::new(self.size);
    }

    pub(super) fn scissor(&self, s: Option<[u32; 4]>, scale: f32) -> Scissor {
        let [w, h] = self.size;
        let Some([x, y, sw, sh]) = s else {
            return Scissor {
                x: 0,
                y: 0,
                width: w,
                height: h,
            };
        };
        let up = |v: u32| (v as f32 * scale).round() as u32;
        let (x, y) = (
            up(x).min(w.saturating_sub(1)),
            up(y).min(h.saturating_sub(1)),
        );
        Scissor {
            x,
            y,
            width: up(sw).max(1).min((w - x).max(1)),
            height: up(sh).max(1).min((h - y).max(1)),
        }
    }

    /// Sets the viewport, the scissor rectangle, the stencil reference, the blend colour and the cull mode.
    pub(super) fn dynamic(
        &mut self,
        rp: &mut RenderPass<'_>,
        pc: &PassCtx,
        d: &DynamicDetail,
        cull: CullMode,
    ) -> Result<(), MetalError> {
        let last = self.dynamic;
        if last.is_none_or(|l| l.viewport != d.viewport || l.depth_range != d.depth_range) {
            let [x, y, w, h] = d.viewport.map(|v| f64::from(v * pc.scale));
            let [near, far] = d.depth_range.map(f64::from);
            rp.encode(&RenderCommand::SetViewport(Viewport {
                x,
                y,
                width: w,
                height: h,
                z_near: near,
                z_far: far,
            }))?;
        }
        if last.is_none_or(|l| l.scissor != d.scissor) {
            rp.encode(&RenderCommand::SetScissor(
                self.scissor(d.scissor, pc.scale),
            ))?;
        }
        if last.is_none_or(|l| l.stencil_ref != d.stencil_ref) {
            rp.encode(&RenderCommand::SetStencilRef {
                front: d.stencil_ref[0],
                back: d.stencil_ref[1],
            })?;
        }
        if last.is_none_or(|l| l.blend_color != d.blend_color) {
            rp.encode(&RenderCommand::SetBlendColor(d.blend_color))?;
        }
        if self.cull != Some(cull) {
            rp.encode(&RenderCommand::SetCullMode(cull))?;
            self.cull = Some(cull);
        }
        self.dynamic = Some(*d);
        Ok(())
    }
}

pub(super) fn vis_covers(a: Visibility, b: Visibility) -> bool {
    a == b || (a == Visibility::Device && b == Visibility::None)
}

/// Inserts a `FromEarlierPasses` barrier into `list`, coalescing exact subsumptions or equal-endpoint stage unions.
pub(super) fn push_render_barrier(
    list: &mut [Option<Dependency>],
    len: &mut usize,
    dep: Dependency,
) {
    let mut i = 0usize;
    while i < *len {
        if let Some(e) = list[i] {
            if e.after.contains(dep.after)
                && e.before.contains(dep.before)
                && vis_covers(e.visibility, dep.visibility)
            {
                return;
            }
            if dep.after.contains(e.after)
                && dep.before.contains(e.before)
                && vis_covers(dep.visibility, e.visibility)
            {
                list[i] = Some(dep);
                let mut j = i + 1;
                while j < *len {
                    if let Some(other) = list[j]
                        && dep.after.contains(other.after)
                        && dep.before.contains(other.before)
                        && vis_covers(dep.visibility, other.visibility)
                    {
                        for k in j..*len - 1 {
                            list[k] = list[k + 1];
                        }
                        *len -= 1;
                        list[*len] = None;
                        continue;
                    }
                    j += 1;
                }
                return;
            }
            if e.after == dep.after && e.visibility == dep.visibility {
                list[i] = Some(Dependency {
                    before: e.before | dep.before,
                    ..e
                });
                return;
            }
            if e.before == dep.before && e.visibility == dep.visibility {
                list[i] = Some(Dependency {
                    after: e.after | dep.after,
                    ..e
                });
                return;
            }
        }
        i += 1;
    }
    if *len < list.len() {
        list[*len] = Some(dep);
        *len += 1;
    }
}
