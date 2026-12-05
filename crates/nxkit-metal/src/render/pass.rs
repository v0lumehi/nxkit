//! The render pass: how a command buffer begins one, and the encoder that replays the commands into it.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTL4CommandBuffer, MTL4CommandEncoder, MTL4RenderCommandEncoder, MTL4VisibilityOptions,
    MTLClearColor, MTLCullMode, MTLRenderStages, MTLScissorRect, MTLSize, MTLStages, MTLViewport,
    MTLVisibilityResultMode, MTLVisibilityResultType,
};

use super::{CullMode, RenderCommand, RenderPassDesc, check_attachment};
use crate::barrier::Stages;
use crate::compute_icb::check_range_buffer;
use crate::databuf::DataBuffer;
use crate::encode::CommandBuffer;
use crate::error::{MetalError, Result, create};
use crate::passdesc::PassDescriptor;
use crate::table::{ArgumentTable, check_real};
use crate::texture::Texture;

impl CommandBuffer {
    /// Starts a render pass. `table` is the argument table of its draws, for both stages.
    pub fn begin_render_pass(
        &mut self,
        desc: &RenderPassDesc,
        table: &ArgumentTable,
    ) -> Result<RenderPass<'_>> {
        self.begin_render_pass_with(desc, table, None, None, &[])
    }

    /// Starts a render pass with one argument table per stage. A translated shader reads its argument buffer at
    /// `[[buffer(0)]]` in both stages, and the two stages have different buffers.
    pub fn begin_render_pass_split(
        &mut self,
        desc: &RenderPassDesc,
        vertex_table: &ArgumentTable,
        fragment_table: &ArgumentTable,
    ) -> Result<RenderPass<'_>> {
        self.begin_render_pass_with(desc, vertex_table, Some(fragment_table), None, &[])
    }

    /// [`CommandBuffer::begin_render_pass_split`] with an optional visibility result buffer: the draws after a
    /// [`RenderCommand::SetVisibility`] count their samples into it. The pass adds to what the buffer holds
    /// (`MTLVisibilityResultTypeAccumulate`), so the caller zeroes it and gives each pass offsets of its own. The caller
    /// keeps the buffer alive until the GPU finished the command buffer.
    pub fn begin_render_pass_counted(
        &mut self,
        desc: &RenderPassDesc,
        vertex_table: &ArgumentTable,
        fragment_table: &ArgumentTable,
        visibility: Option<&DataBuffer>,
    ) -> Result<RenderPass<'_>> {
        self.begin_render_pass_with(desc, vertex_table, Some(fragment_table), visibility, &[])
    }

    pub(super) fn begin_render_pass_with(
        &mut self,
        desc: &RenderPassDesc,
        table: &ArgumentTable,
        fragment_table: Option<&ArgumentTable>,
        visibility: Option<&DataBuffer>,
        resolves: &[Option<Texture>],
    ) -> Result<RenderPass<'_>> {
        // A pass without attachments runs draws without rasterization only (their vertex stages store to buffers).
        let first = desc
            .colors
            .iter()
            .flatten()
            .next()
            .map(|c| &c.texture)
            .or(desc.depth.as_ref().map(|d| &d.texture));
        let mut pd = self.pass_desc.take().unwrap_or_else(PassDescriptor::new);
        let result = self
            .fill_pass(&mut pd, desc, first)
            .and_then(|()| self.set_resolves(&pd, desc, resolves));
        // SAFETY: the buffer is a live shared buffer in the residency set. The GPU writes it while the pass runs. The
        // caller keeps it alive and reads it only after the command buffer finished.
        unsafe {
            pd.raw
                .setVisibilityResultBuffer(visibility.map(|v| &*v.raw))
        };
        pd.raw
            .setRenderTargetArrayLength(std::mem::take(&mut self.next_pass_layers) as usize);
        pd.raw.setVisibilityResultType(if visibility.is_some() {
            MTLVisibilityResultType::Accumulate
        } else {
            MTLVisibilityResultType::Reset
        });
        let enc = result.and_then(|()| {
            self.raw
                .renderCommandEncoderWithDescriptor(&pd.raw)
                .ok_or_else(|| {
                    create(
                        "render encoder",
                        "renderCommandEncoderWithDescriptor returned nil",
                    )
                })
        });
        self.pass_desc = Some(pd);
        let enc = enc?;
        match fragment_table {
            Some(ft) => {
                // The mesh stage takes the place of the vertex stage, so it shares its table.
                enc.setArgumentTable_atStages(
                    Some(&table.raw),
                    MTLRenderStages::Vertex | MTLRenderStages::Mesh,
                );
                enc.setArgumentTable_atStages(Some(&ft.raw), MTLRenderStages::Fragment);
                self.retain_keep(ft.clone());
            }
            None => enc.setArgumentTable_atStages(
                Some(&table.raw),
                MTLRenderStages::Vertex | MTLRenderStages::Mesh | MTLRenderStages::Fragment,
            ),
        }
        self.retain_keep(table.clone());
        self.encode_passes += 1;
        Ok(RenderPass {
            enc,
            cb: self,
            table: table.clone(),
            fragment_table: fragment_table.cloned(),
            object_table: None,
            visibility_len: visibility.map_or(0, DataBuffer::len),
            has_pipeline: false,
            ended: false,
        })
    }

    /// Writes `desc` into the reusable descriptor `pd`. The attachments of the previous pass are emptied first.
    fn fill_pass(
        &mut self,
        pd: &mut PassDescriptor,
        desc: &RenderPassDesc,
        first: Option<&Texture>,
    ) -> Result<()> {
        pd.reset();
        let rp = &pd.raw;
        let slots = rp.colorAttachments();
        for (i, c) in desc.colors.iter().enumerate() {
            let Some(c) = c else { continue };
            check_attachment(&c.texture, c.load, c.store, c.memoryless)?;
            pd.colors = pd.colors.max(i + 1);
            // SAFETY: the index is a plain slot. Metal checks the attachment limit when the encoder starts.
            let a = unsafe { slots.objectAtIndexedSubscript(i) };
            a.setTexture(Some(c.texture.raw()));
            a.setDepthPlane(c.depth_plane as usize);
            a.setLoadAction(c.load.to_mtl());
            a.setStoreAction(c.store.to_mtl());
            a.setClearColor(MTLClearColor {
                red: c.clear[0],
                green: c.clear[1],
                blue: c.clear[2],
                alpha: c.clear[3],
            });
            self.retain_keep(c.texture.clone());
        }
        if let Some(d) = &desc.depth {
            check_attachment(&d.texture, d.load, d.store, d.memoryless)?;
            pd.depth = true;
            let a = rp.depthAttachment();
            a.setTexture(Some(d.texture.raw()));
            a.setLoadAction(d.load.to_mtl());
            a.setStoreAction(d.store.to_mtl());
            a.setClearDepth(d.clear);
            self.retain_keep(d.texture.clone());
        }
        if let Some(d) = &desc.stencil {
            check_attachment(&d.texture, d.load, d.store, d.memoryless)?;
            if !d.texture.desc().format.has_stencil() {
                return Err(MetalError::Invalid(
                    "the stencil texture has no stencil aspect",
                ));
            }
            pd.stencil = true;
            let a = rp.stencilAttachment();
            a.setTexture(Some(d.texture.raw()));
            a.setLoadAction(d.load.to_mtl());
            a.setStoreAction(d.store.to_mtl());
            a.setClearStencil(d.clear);
            self.retain_keep(d.texture.clone());
        }
        let Some(first) = first else {
            rp.setRenderTargetWidth(1);
            rp.setRenderTargetHeight(1);
            // SAFETY: 1 is a sample count that every device supports.
            unsafe { rp.setDefaultRasterSampleCount(1) };
            return Ok(());
        };
        // The render area is the smallest attachment, as in NVN.
        let td = first.desc();
        let (mut w, mut h) = (td.width, td.height);
        for t in desc
            .colors
            .iter()
            .flatten()
            .map(|c| &c.texture)
            .chain(desc.depth.as_ref().map(|d| &d.texture))
        {
            let d = t.desc();
            w = w.min(d.width);
            h = h.min(d.height);
        }
        rp.setRenderTargetWidth(w as usize);
        rp.setRenderTargetHeight(h as usize);
        Ok(())
    }
}

/// A render pass. End it with [`RenderPass::end`]. Dropping it ends it too.
pub struct RenderPass<'a> {
    enc: Retained<ProtocolObject<dyn MTL4RenderCommandEncoder>>,
    cb: &'a mut CommandBuffer,
    table: ArgumentTable,
    fragment_table: Option<ArgumentTable>,
    object_table: Option<ArgumentTable>,
    /// The length of the visibility result buffer, 0 without one.
    visibility_len: u64,
    has_pipeline: bool,
    ended: bool,
}

/// Checks that the GPU address of indirect arguments has the 4 byte alignment that Metal requires.
fn check_indirect(addr: u64) -> Result<()> {
    if addr == 0 || !addr.is_multiple_of(4) {
        return Err(MetalError::Invalid(
            "the indirect arguments are not at a 4 byte aligned address",
        ));
    }
    Ok(())
}

fn size3(v: [u32; 3]) -> MTLSize {
    MTLSize {
        width: v[0] as usize,
        height: v[1] as usize,
        depth: v[2] as usize,
    }
}

fn threads(n: u32) -> MTLSize {
    size3([n.max(1), 1, 1])
}

impl RenderPass<'_> {
    /// Binds `table` at the object stage, for the task shaders of mesh draws. The pass keeps the table until it ends.
    /// A later call replaces it.
    pub fn set_object_table(&mut self, table: &ArgumentTable) {
        self.enc
            .setArgumentTable_atStages(Some(&table.raw), MTLRenderStages::Object);
        self.cb.retain_keep(table.clone());
        self.object_table = Some(table.clone());
    }

    /// True when [`RenderPass::set_object_table`] gave the pass an object stage table.
    pub fn has_object_table(&self) -> bool {
        self.object_table.is_some()
    }

    /// Names the encoder for Instruments and the Metal debugger.
    pub fn set_label(&self, label: &str) {
        use objc2_metal::MTL4CommandEncoder as _;
        self.enc
            .setLabel(Some(&objc2_foundation::NSString::from_str(label)));
    }

    /// Encodes one command.
    pub fn encode(&mut self, cmd: &RenderCommand) -> Result<()> {
        match cmd {
            RenderCommand::SetPipeline(p) => {
                self.enc.setRenderPipelineState(&p.raw);
                self.cb.retain_keep(p.clone());
                self.has_pipeline = true;
            }
            RenderCommand::SetBuffer { index, gpu_addr } => {
                self.table.set_buffer(*index, *gpu_addr)?
            }
            RenderCommand::SetTexture { index, texture } => {
                self.table.set_texture(*index, texture)?;
                self.cb.retain_keep(texture.clone());
            }
            RenderCommand::SetSampler { index, sampler } => {
                self.table.set_sampler(*index, sampler)?;
                self.cb.retain_keep(sampler.clone());
            }
            RenderCommand::SetFragmentTexture { index, texture } => {
                self.fragment()?.set_texture(*index, texture)?;
                self.cb.retain_keep(texture.clone());
            }
            RenderCommand::SetFragmentSampler { index, sampler } => {
                self.fragment()?.set_sampler(*index, sampler)?;
                self.cb.retain_keep(sampler.clone());
            }
            RenderCommand::SetFragmentBuffer { index, gpu_addr } => self
                .fragment_table
                .as_ref()
                .ok_or(MetalError::Invalid(
                    "the pass has no separate fragment argument table",
                ))?
                .set_buffer(*index, *gpu_addr)?,
            RenderCommand::SetObjectBuffer { index, gpu_addr } => self
                .object_table
                .as_ref()
                .ok_or(MetalError::Invalid("the pass has no object argument table"))?
                .set_buffer(*index, *gpu_addr)?,
            RenderCommand::SetViewport(v) => self.enc.setViewport(MTLViewport {
                originX: v.x,
                originY: v.y,
                width: v.width,
                height: v.height,
                znear: v.z_near,
                zfar: v.z_far,
            }),
            RenderCommand::SetScissor(s) => self.enc.setScissorRect(MTLScissorRect {
                x: s.x as usize,
                y: s.y as usize,
                width: s.width as usize,
                height: s.height as usize,
            }),
            RenderCommand::SetCullMode(m) => self.enc.setCullMode(match m {
                CullMode::None => MTLCullMode::None,
                CullMode::Front => MTLCullMode::Front,
                CullMode::Back => MTLCullMode::Back,
            }),
            RenderCommand::SetDepthStencil(d) => {
                self.enc.setDepthStencilState(Some(&d.raw));
                self.cb.retain_keep(d.clone());
            }
            RenderCommand::SetWinding(w) => self.enc.setFrontFacingWinding(w.to_mtl()),
            RenderCommand::SetFillMode(f) => self.enc.setTriangleFillMode(f.to_mtl()),
            RenderCommand::SetDepthBias(b) => {
                self.enc
                    .setDepthBias_slopeScale_clamp(b.constant, b.slope_scale, b.clamp)
            }
            RenderCommand::SetDepthClip(c) => self.enc.setDepthClipMode(c.to_mtl()),
            RenderCommand::SetStencilRef { front, back } => self
                .enc
                .setStencilFrontReferenceValue_backReferenceValue(*front, *back),
            RenderCommand::SetBlendColor(c) => self
                .enc
                .setBlendColorRed_green_blue_alpha(c[0], c[1], c[2], c[3]),
            RenderCommand::SetDepthBounds { min, max } => {
                self.enc.setDepthTestMinBound_maxBound(*min, *max)
            }
            RenderCommand::Depend(d) => d.encode(
                &*self.enc,
                Stages::VERTEX | Stages::FRAGMENT | Stages::OBJECT | Stages::MESH,
            )?,
            RenderCommand::WaitFence { fence, before: s }
            | RenderCommand::UpdateFence { fence, after: s } => {
                fence.apply_render(
                    &*self.enc,
                    *s,
                    matches!(cmd, RenderCommand::WaitFence { .. }),
                )?;
                self.cb.retain_keep(fence.clone());
            }
            RenderCommand::SetVisibility { counting, offset } => {
                let mode = if *counting {
                    if !offset.is_multiple_of(8)
                        || offset
                            .checked_add(8)
                            .is_none_or(|e| e > self.visibility_len)
                    {
                        return Err(MetalError::Invalid(
                            "the visibility offset is outside the visibility result buffer",
                        ));
                    }
                    MTLVisibilityResultMode::Counting
                } else {
                    MTLVisibilityResultMode::Disabled
                };
                let offset = if *counting { *offset as usize } else { 0 };
                // SAFETY: a counting offset is 8 byte aligned and its 8 bytes lie in the buffer of the pass (checked
                // above). A disabled test writes nothing.
                unsafe { self.enc.setVisibilityResultMode_offset(mode, offset) };
            }
            RenderCommand::Timestamp { heap, index } => {
                if *index as usize >= heap.len() {
                    return Err(MetalError::Invalid("the timestamp index is out of range"));
                }
                // SAFETY: the index lies inside the heap (checked above), and the heap is retained until the GPU is
                // done with the command buffer.
                unsafe {
                    self.enc
                        .writeTimestampWithGranularity_afterStage_intoHeap_atIndex(
                            objc2_metal::MTL4TimestampGranularity::Precise,
                            objc2_metal::MTLRenderStages::Fragment,
                            &heap.raw.0,
                            *index as usize,
                        );
                }
            }
            RenderCommand::WaitForEarlierPasses => self
                .enc
                .barrierAfterQueueStages_beforeStages_visibilityOptions(
                    MTLStages::All,
                    MTLStages::Vertex | MTLStages::Object | MTLStages::Mesh | MTLStages::Fragment,
                    MTL4VisibilityOptions::Device,
                ),
            RenderCommand::ExecuteIcb { icb, first, count } => {
                if u64::from(*first) + u64::from(*count) > u64::from(icb.size()) {
                    return Err(MetalError::Invalid("the ICB range is out of range"));
                }
                // SAFETY: the range is inside the ICB (checked above). The ICB is retained until the GPU is done
                // and it is in the residency set.
                unsafe {
                    self.enc.executeCommandsInBuffer_withRange(
                        &icb.raw,
                        NSRange::new(*first as usize, *count as usize),
                    );
                }
                self.cb.retain_keep(icb.clone());
            }
            RenderCommand::ExecuteIcbIndirect {
                icb,
                range,
                range_offset,
            } => {
                check_range_buffer(range, *range_offset)?;
                // SAFETY: the range lies inside the data buffer (checked above). The GPU reads it when the command
                // executes, so the caller keeps it valid until then. Metal does not bounds check the range it
                // reads, and the caller writes one inside the ICB.
                unsafe {
                    self.enc.executeCommandsInBuffer_indirectBuffer(
                        &icb.raw,
                        range.gpu_address() + *range_offset,
                    );
                }
                self.cb.retain_keep(icb.clone());
                self.cb.retain_keep(range.clone());
            }
            RenderCommand::Draw {
                primitive,
                first_vertex,
                vertex_count,
                instance_count,
                base_instance,
            } => {
                self.need_pipeline()?;
                // SAFETY: a pipeline is bound and the argument table is set (`need_pipeline`, `begin_render_pass`).
                // The counts are plain data.
                unsafe {
                    self.enc
                        .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            primitive.to_mtl(),
                            *first_vertex as usize,
                            *vertex_count as usize,
                            *instance_count as usize,
                            *base_instance as usize,
                        );
                }
            }
            RenderCommand::DrawIndexed {
                primitive,
                index_type,
                index_addr,
                index_bytes,
                index_count,
                instance_count,
                base_vertex,
                base_instance,
            } => {
                self.need_pipeline()?;
                if u64::from(*index_count) * index_type.bytes() > *index_bytes {
                    return Err(MetalError::Invalid(
                        "the index range is longer than the index buffer",
                    ));
                }
                check_real(*index_addr)?;
                // SAFETY: a pipeline is bound (`need_pipeline`) and the index range is inside the length given
                // to Metal (checked above).
                unsafe {
                    self.enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferLength_instanceCount_baseVertex_baseInstance(
                        primitive.to_mtl(),
                        *index_count as usize,
                        index_type.to_mtl(),
                        *index_addr,
                        *index_bytes as usize,
                        *instance_count as usize,
                        *base_vertex as isize,
                        *base_instance as usize,
                    );
                }
            }
            RenderCommand::DrawIndirect {
                primitive,
                indirect_addr,
            } => {
                self.need_pipeline()?;
                check_indirect(*indirect_addr)?;
                check_real(*indirect_addr)?;
                // The GPU reads the arguments when the draw runs. A wrong address makes the GPU fault, which is not a
                // memory safety matter for the host. The alignment is checked above.
                self.enc
                    .drawPrimitives_indirectBuffer(primitive.to_mtl(), *indirect_addr);
            }
            RenderCommand::DrawIndexedIndirect {
                primitive,
                index_type,
                index_addr,
                index_bytes,
                indirect_addr,
            } => {
                self.need_pipeline()?;
                check_indirect(*indirect_addr)?;
                check_real(*indirect_addr)?;
                check_real(*index_addr)?;
                if !index_addr.is_multiple_of(index_type.bytes()) {
                    return Err(MetalError::Invalid(
                        "the index buffer is not aligned to its index width",
                    ));
                }
                // The length that Metal gets is a whole number of indices.
                let bytes = *index_bytes - *index_bytes % index_type.bytes();
                // SAFETY: a pipeline is bound (`need_pipeline`), the index buffer is aligned to its index width and its
                // length is a multiple of it (checked above). Metal reads an index past `bytes` as 0 and the GPU reads
                // the arguments at the aligned address when the draw runs.
                unsafe {
                    self.enc.drawIndexedPrimitives_indexType_indexBuffer_indexBufferLength_indirectBuffer(
                        primitive.to_mtl(),
                        index_type.to_mtl(),
                        *index_addr,
                        bytes as usize,
                        *indirect_addr,
                    );
                }
            }
            RenderCommand::DrawMeshThreadgroups {
                groups,
                object_threads,
                mesh_threads,
            } => {
                self.need_pipeline()?;
                if groups.contains(&0) {
                    return Ok(());
                }
                self.enc
                    .drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                        size3(*groups),
                        threads(*object_threads),
                        threads(*mesh_threads),
                    );
            }
            RenderCommand::DrawMeshThreadgroupsIndirect {
                indirect_addr,
                object_threads,
                mesh_threads,
            } => {
                self.need_pipeline()?;
                check_indirect(*indirect_addr)?;
                check_real(*indirect_addr)?;
                self.enc.drawMeshThreadgroupsWithIndirectBuffer_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                    *indirect_addr,
                    threads(*object_threads),
                    threads(*mesh_threads),
                );
            }
        }
        Ok(())
    }

    fn need_pipeline(&self) -> Result<()> {
        if self.has_pipeline {
            Ok(())
        } else {
            Err(MetalError::Invalid("draw before a pipeline is set"))
        }
    }

    /// The fragment argument table of a split pass.
    fn fragment(&self) -> Result<&ArgumentTable> {
        self.fragment_table.as_ref().ok_or(MetalError::Invalid(
            "the pass has no separate fragment argument table",
        ))
    }

    /// Ends the pass.
    pub fn end(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        if !self.ended {
            self.enc.endEncoding();
            self.ended = true;
        }
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}
