//! The translation of one NVN draw into the Metal objects and values that both encoding paths need.
//!
//! A draw goes into a render pass either command by command or into an indirect command buffer. Both paths call
//! [`prepare`]. It resolves the programs, builds the pipeline and the argument buffers and translates the fixed
//! function state. The caller decides where the argument buffers live: in the per-batch scratch buffer or in the
//! buffer of an indirect command buffer.

mod pull_diag;
mod trace;

use crate::bindless::{Sink, StageInputs};
use crate::detail::{DrawDetail, Stage};
use crate::drawctx::{
    PassCtx, Prep, Shared, StageCache, StreamList, blend_zero_word, cull_of, fixed,
};
use crate::skip::Skip;
use crate::translate;

/// Translates a draw. `icb` asks for a pipeline that an indirect command buffer can use.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    sh: &Shared<'_>,
    pc: &PassCtx,
    d: &DrawDetail,
    sink: &mut dyn Sink,
    stages: &mut StageCache,
    icb: bool,
    cond_indirect: Option<u64>,
    cond_mesh: bool,
) -> Result<Prep, Skip> {
    // The vertices come from a transform feedback capture the host does not run (`walk::feedback`).
    if d.feedback_input {
        return Err(Skip::Feedback);
    }
    // An ICB holds direct draws of vertex pipelines only.
    if icb && (d.args.is_mesh() || d.args.is_indirect()) {
        return Err(Skip::Encode);
    }
    if d.args.is_mesh() {
        return crate::mesh::prepare(sh, pc, d, sink, stages, cond_mesh);
    }
    let cull = cull_of(d)?;
    let (primitive, _) = translate::primitive(d.topology).ok_or(Skip::Primitive)?;
    let mut vs = stages.stage(sh.programs, &d.program.vertex, true)?;
    // An attribute that stage_in cannot feed as the console does goes through the pulling variant.
    if !vs.pull && !stage_in_fits(d, &vs) {
        vs = stages.pulled(sh.programs, &d.program.vertex)?;
    }
    // With rasterizer discard the pipeline has no fragment stage (`Pipelines::render`).
    let mut fs = match &d.program.fragment {
        Some(k) if !d.raster.discard => Some(stages.stage(sh.programs, k, false)?),
        _ => None,
    };
    let all_color_masked = pc
        .targets
        .colors
        .iter()
        .enumerate()
        .all(|(i, c)| c.is_none() || (d.write_masks[i] & 0xf == 0));
    if all_color_masked
        && !d.raster.alpha_to_coverage
        && fs.as_deref().is_some_and(|f| f.depth_only_noop)
    {
        fs = None;
    }
    let (pipeline, key) = sh
        .pipelines
        .render(d, &vs, fs.as_deref(), &pc.targets, icb)?;
    let f = fixed(sh, pc, stages, d, cull)?;
    let (geom, base_instance) = crate::geometry::geometry(sh, d, primitive, sink, cond_indirect)?;
    let mut streams = StreamList::new();
    for s in &d.streams {
        let loc = crate::geometry::stream_loc(sh.pools, s)?;
        if !vs.pull {
            streams.push(translate::stream_slot(s.index), loc.real, Some(loc));
        }
    }
    if vs.pull {
        let block = crate::pull::layout(d, |a| sh.pools.resolve_start(a).ok().map(|l| l.real));
        if crate::diag("pull") {
            let inputs: Vec<u32> = vs.inputs.iter().map(|(l, _)| *l).collect();
            pull_diag::diag_draw(sh, d, &inputs);
        }
        streams.push(crate::pull::SLOT, put_layout(sink, &block)?, None);
    } else if translate::needs_default_vertex(d, &vs.inputs) {
        streams.push(translate::DEFAULT_VERTEX_SLOT, sink.put(&[0; 16])?, None);
    }
    crate::pull::count(vs.pull);
    let inputs = |stage| StageInputs {
        stage,
        ubos: &d.ubos,
        sbufs: &d.sbufs,
        textures: &d.textures,
        samplers: &d.samplers,
        images: &d.images,
        base_instance,
        groups: None,
        push: d.push.as_deref(),
        blendz: match (&fs, stage) {
            (Some(f), Stage::Fragment) => blend_zero_word(d, f, &pc.targets),
            _ => 0,
        },
        geometry: None,
    };
    let vertex_args = crate::bindless::fill_args(&vs, &inputs(Stage::Vertex), &sh.env, sink)?;
    let fragment_args = match &fs {
        Some(f) => Some(crate::bindless::fill_args_scaled(
            f,
            &inputs(Stage::Fragment),
            &sh.env,
            pc.scale,
            sink,
        )?),
        None => None,
    };
    if sh.has_trace_fs
        && let Some(t) = &crate::settings::live().trace_fs
    {
        trace::trace_draw(sh, d, t);
    }
    Ok(Prep {
        pipeline,
        key,
        depth_stencil: f.depth_stencil,
        depth_stencil_desc: f.depth_stencil_desc,
        vertex_args,
        fragment_args,
        object_args: None,
        streams,
        pulled: vs.pull,
        pooled: vs.binds_pool || fs.as_deref().is_some_and(|f| f.binds_pool),
        cull: f.cull,
        winding: f.winding,
        fill: f.fill,
        bias: f.bias,
        clip: f.clip,
        geom,
    })
}

/// Required byte alignment of `MTLVertexAttributeDescriptor.offset` for an NVN vertex format.
/// Metal requires natural component alignment (1 B for 8-bit, 2 B for 16-bit, 4 B for 32-bit/packed).
fn vertex_offset_align(nvn_format: u32) -> u32 {
    use nxkit_metal::VertexFormat as V;
    match nxkit_pipestate::nvn::vertex_format(nvn_format) {
        Some(
            V::UChar
            | V::UChar2
            | V::UChar3
            | V::UChar4
            | V::Char
            | V::Char2
            | V::Char3
            | V::Char4
            | V::UCharNorm
            | V::UChar2Norm
            | V::UChar3Norm
            | V::UChar4Norm
            | V::CharNorm
            | V::Char2Norm
            | V::Char3Norm
            | V::Char4Norm,
        ) => 1,
        Some(
            V::Half
            | V::Half2
            | V::Half3
            | V::Half4
            | V::UShort
            | V::UShort2
            | V::UShort3
            | V::UShort4
            | V::Short
            | V::Short2
            | V::Short3
            | V::Short4
            | V::UShortNorm
            | V::UShort2Norm
            | V::UShort3Norm
            | V::UShort4Norm
            | V::ShortNorm
            | V::Short2Norm
            | V::Short3Norm
            | V::Short4Norm,
        ) => 2,
        _ => 4,
    }
}

/// Whether the stage_in layout feeds every attribute that the vertex shader `vs` reads as the console does: its format
/// fits the shader type (`nxkit_pipestate::nvn::stage_in_fits`), each attribute offset meets its natural component
/// alignment, and its stream's stride and address are multiples of 4, as Metal's vertex layouts and vertex buffers
/// require. The pulling variant reads unaligned streams or mismatched types directly.
pub(crate) fn stage_in_fits(d: &DrawDetail, vs: &crate::programs::StageProgram) -> bool {
    let fits = d.attributes.iter().all(|a| {
        let Some((_, read)) = vs.inputs.iter().find(|(l, _)| *l == a.location) else {
            return true;
        };
        let stream = d.streams.iter().find(|s| s.index == a.stream);
        nxkit_pipestate::nvn::stage_in_fits(a.format, *read)
            && a.offset.is_multiple_of(vertex_offset_align(a.format))
            && stream.is_none_or(|s| s.address % 4 == 0 && s.stride % 4 == 0)
    });
    if !fits && crate::diag("pull") {
        static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
            eprintln!(
                "DIAG pull stage_in cannot feed vs {}: attributes {:?} streams {:?} inputs {:?}",
                d.program.vertex,
                d.attributes,
                d.streams
                    .iter()
                    .map(|s| (s.index, s.address, s.stride))
                    .collect::<Vec<_>>(),
                vs.inputs
            );
        }
    }
    fits
}

/// The address of the layout block of a pulled draw. The draws of a pass that keep their vertex state share one copy
/// through the sink's memo.
fn put_layout(sink: &mut dyn Sink, block: &crate::pull::Block) -> Result<u64, Skip> {
    if let Some(a) = sink.memo().and_then(|m| m.layout(block)) {
        return Ok(a);
    }
    let a = sink.put(block)?;
    if let Some(m) = sink.memo() {
        m.store_layout(block, a);
    }
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detail::{AttributeDetail, StreamDetail};
    use crate::programs::StageProgram;
    use nxkit_metal::{Context, ShaderLibrary, VertexFormat};

    #[test]
    fn stage_in_fits_allows_natural_component_alignment() {
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let lib = ShaderLibrary::from_source(
            &ctx,
            "stage-in-align",
            "vertex void v() {}\nfragment void f() {}\n",
        )
        .unwrap();
        let vs = StageProgram {
            lib,
            entry: "v".into(),
            entry_uint: None,
            entry_mixed: None,
            entry_layer: None,
            entry_z: [None, None],
            entry_discard: None,
            capture: Default::default(),
            binds: vec![],
            arg_bytes: 0,
            inputs: vec![
                (0, VertexFormat::Float4),
                (1, VertexFormat::Float4),
                (2, VertexFormat::Float4),
                (3, VertexFormat::Float4),
            ],
            pull: false,
            gmem_flat_fc: false,
            pool_nomark_fc: false,
            no_border_fc: false,
            no_bz_fc: false,
            colors: None,
            threadgroup: [1; 3],
            fill_grid_x: 1,
            c1: vec![],
            c1_gpu: 0,
            mesh: None,
            swap: 0,
            no_discard: false,
            depth_only_noop: false,
            writes_memory: false,
            binds_pool: false,
            samples_textures: false,
            reads_drv_dispatch: false,
            bind_mask: crate::programs::BIT_UBO
                | crate::programs::BIT_TEX
                | crate::programs::BIT_IMG
                | crate::programs::BIT_SAMP
                | crate::programs::BIT_SBUF,
            pos_xy: None,
            kpass: None,
        };
        let attr = |location, format, offset| AttributeDetail {
            location,
            format,
            offset,
            stream: 0,
        };
        let stream = |address, stride| StreamDetail {
            index: 0,
            address,
            size: 1024,
            stride,
            divisor: 0,
        };
        // 8-bit formats (0x01 UCharNorm, 0x0D UChar2Norm) fit at odd/2-byte offsets; 16-bit (0x11 Half2) fits at 2-byte;
        // 32-bit (0x22 Float3, 0x69 Int1010102Norm) fit at 4-byte offsets.
        let mut draw = crate::walk::empty_draw();
        draw.streams = vec![stream(0x1000, 40)];
        draw.attributes = vec![
            attr(0, 0x22, 0),
            attr(1, 0x01, 37),
            attr(2, 0x0D, 38),
            attr(3, 0x11, 30),
        ];
        assert!(stage_in_fits(&draw, &vs));

        // 16-bit format fails at odd offset.
        draw.attributes[3] = attr(3, 0x12, 31);
        assert!(!stage_in_fits(&draw, &vs));

        // 32-bit packed/float formats fail at 2-byte offset and pass at 4-byte offset.
        draw.attributes[3] = attr(3, 0x69, 2);
        assert!(!stage_in_fits(&draw, &vs));
        draw.attributes[3] = attr(3, 0x69, 4);
        assert!(stage_in_fits(&draw, &vs));

        // Stream address and stride must remain 4-byte aligned.
        draw.streams[0].stride = 38;
        assert!(!stage_in_fits(&draw, &vs));
        draw.streams[0].stride = 40;
        draw.streams[0].address = 0x1002;
        assert!(!stage_in_fits(&draw, &vs));
    }
}
