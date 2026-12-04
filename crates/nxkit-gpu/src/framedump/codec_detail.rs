//! Binary encoder and decoder helpers for [`FrameDetail`] and its nested types.

use std::sync::Arc;

use super::codec::{Reader, Writer};
use crate::detail::{
    AttributeDetail, BlendDetail, CaptureDetail, ClearDetail, CopyDetail, CopyKind, CounterReport,
    DepthStencilDetail, DispatchDetail, DrawArgs, DrawDetail, DynamicDetail, FrameDetail,
    ProgramRef, RasterDetail, RecordingRun, SamplerBind, Stage, StencilDetail, StreamDetail,
    TextureBind, UboDetail,
};

fn write_stage(w: &mut Writer, s: Stage) {
    let code = match s {
        Stage::Vertex => 0u8,
        Stage::Fragment => 1,
        Stage::Compute => 2,
        Stage::Task => 3,
        Stage::Mesh => 4,
        Stage::Geometry => 5,
    };
    w.u8(code);
}

fn read_stage(r: &mut Reader<'_>) -> Result<Stage, String> {
    match r.u8()? {
        0 => Ok(Stage::Vertex),
        1 => Ok(Stage::Fragment),
        2 => Ok(Stage::Compute),
        3 => Ok(Stage::Task),
        4 => Ok(Stage::Mesh),
        5 => Ok(Stage::Geometry),
        x => Err(format!("invalid Stage code {x}")),
    }
}

fn write_opt_arc_str(w: &mut Writer, s: &Option<Arc<str>>) {
    w.opt(s.as_ref(), |w, v| w.str(v));
}

fn read_opt_arc_str(r: &mut Reader<'_>) -> Result<Option<Arc<str>>, String> {
    r.opt(|r| Ok(Arc::<str>::from(r.str()?)))
}

fn write_ubo(w: &mut Writer, u: &UboDetail) {
    write_stage(w, u.stage);
    w.u32(u.slot);
    w.u64(u.address);
    w.u32(u.size);
    w.opt(u.snapshot.as_ref(), |w, s| w.bytes(s));
}

fn read_ubo(r: &mut Reader<'_>) -> Result<UboDetail, String> {
    let stage = read_stage(r)?;
    let slot = r.u32()?;
    let address = r.u64()?;
    let size = r.u32()?;
    let snapshot = r.opt(|r| Ok(Arc::<[u8]>::from(r.bytes()?)))?;
    Ok(UboDetail {
        stage,
        slot,
        address,
        size,
        snapshot,
    })
}

fn write_tex_bind(w: &mut Writer, t: &TextureBind) {
    write_stage(w, t.stage);
    w.u32(t.slot);
    w.u64(t.handle);
}

fn read_tex_bind(r: &mut Reader<'_>) -> Result<TextureBind, String> {
    Ok(TextureBind {
        stage: read_stage(r)?,
        slot: r.u32()?,
        handle: r.u64()?,
    })
}

fn write_samp_bind(w: &mut Writer, s: &SamplerBind) {
    write_stage(w, s.stage);
    w.u32(s.slot);
    w.u32(s.id);
}

fn read_samp_bind(r: &mut Reader<'_>) -> Result<SamplerBind, String> {
    Ok(SamplerBind {
        stage: read_stage(r)?,
        slot: r.u32()?,
        id: r.u32()?,
    })
}

fn write_stencil(w: &mut Writer, s: &StencilDetail) {
    w.u32(s.func);
    w.u32(s.fail);
    w.u32(s.depth_fail);
    w.u32(s.pass);
    w.u8(s.read_mask);
    w.u8(s.write_mask);
}

fn read_stencil(r: &mut Reader<'_>) -> Result<StencilDetail, String> {
    Ok(StencilDetail {
        func: r.u32()?,
        fail: r.u32()?,
        depth_fail: r.u32()?,
        pass: r.u32()?,
        read_mask: r.u8()?,
        write_mask: r.u8()?,
    })
}

fn write_draw_args(w: &mut Writer, a: &DrawArgs) {
    match *a {
        DrawArgs::Arrays {
            first,
            count,
            instances,
            base_instance,
        } => {
            w.u8(0);
            w.u32(first);
            w.u32(count);
            w.u32(instances);
            w.u32(base_instance);
        }
        DrawArgs::Indexed {
            index_type,
            address,
            count,
            instances,
            base_vertex,
            base_instance,
        } => {
            w.u8(1);
            w.u32(index_type);
            w.u64(address);
            w.u32(count);
            w.u32(instances);
            w.i32(base_vertex);
            w.u32(base_instance);
        }
        DrawArgs::ArraysIndirect { indirect } => {
            w.u8(2);
            w.u64(indirect);
        }
        DrawArgs::IndexedIndirect {
            index_type,
            address,
            indirect,
        } => {
            w.u8(3);
            w.u32(index_type);
            w.u64(address);
            w.u64(indirect);
        }
        DrawArgs::MultiIndirectCount {
            index,
            indirect,
            count,
            max,
            stride,
        } => {
            w.u8(4);
            w.opt(index.as_ref(), |w, (ty, addr)| {
                w.u32(*ty);
                w.u64(*addr);
            });
            w.u64(indirect);
            w.u64(count);
            w.u32(max);
            w.u64(stride);
        }
        DrawArgs::MeshTasks { first, count } => {
            w.u8(5);
            w.u32(first);
            w.u32(count);
        }
        DrawArgs::MeshTasksIndirect { indirect } => {
            w.u8(6);
            w.u64(indirect);
        }
    }
}

fn read_draw_args(r: &mut Reader<'_>) -> Result<DrawArgs, String> {
    match r.u8()? {
        0 => Ok(DrawArgs::Arrays {
            first: r.u32()?,
            count: r.u32()?,
            instances: r.u32()?,
            base_instance: r.u32()?,
        }),
        1 => Ok(DrawArgs::Indexed {
            index_type: r.u32()?,
            address: r.u64()?,
            count: r.u32()?,
            instances: r.u32()?,
            base_vertex: r.i32()?,
            base_instance: r.u32()?,
        }),
        2 => Ok(DrawArgs::ArraysIndirect { indirect: r.u64()? }),
        3 => Ok(DrawArgs::IndexedIndirect {
            index_type: r.u32()?,
            address: r.u64()?,
            indirect: r.u64()?,
        }),
        4 => Ok(DrawArgs::MultiIndirectCount {
            index: r.opt(|r| Ok((r.u32()?, r.u64()?)))?,
            indirect: r.u64()?,
            count: r.u64()?,
            max: r.u32()?,
            stride: r.u64()?,
        }),
        5 => Ok(DrawArgs::MeshTasks {
            first: r.u32()?,
            count: r.u32()?,
        }),
        6 => Ok(DrawArgs::MeshTasksIndirect { indirect: r.u64()? }),
        x => Err(format!("invalid DrawArgs code {x}")),
    }
}

fn write_capture(w: &mut Writer, c: &CaptureDetail) {
    for &(a, s) in &c.buffers {
        w.u64(a);
        w.u64(s);
    }
    w.bool(c.begin);
    w.opt(c.load.as_ref(), |w, v| w.u64(*v));
    w.opt(c.save.as_ref(), |w, v| w.u64(*v));
    write_opt_arc_str(w, &c.geometry);
}

fn read_capture(r: &mut Reader<'_>) -> Result<CaptureDetail, String> {
    let mut buffers = [(0u64, 0u64); 4];
    for b in &mut buffers {
        *b = (r.u64()?, r.u64()?);
    }
    Ok(CaptureDetail {
        buffers,
        begin: r.bool()?,
        load: r.opt(|r| r.u64())?,
        save: r.opt(|r| r.u64())?,
        geometry: read_opt_arc_str(r)?,
    })
}

fn write_draw(w: &mut Writer, d: &DrawDetail) {
    w.str(&d.program.vertex);
    write_opt_arc_str(w, &d.program.fragment);
    write_opt_arc_str(w, &d.program.task);
    write_opt_arc_str(w, &d.program.mesh);
    write_opt_arc_str(w, &d.program.geometry);
    w.opt(d.push.as_ref(), |w, b| w.bytes(b));
    for b in &d.blend {
        w.bool(b.enable);
        w.u32(b.src_rgb);
        w.u32(b.dst_rgb);
        w.u32(b.src_alpha);
        w.u32(b.dst_alpha);
        w.u32(b.op_rgb);
        w.u32(b.op_alpha);
    }
    for &m in &d.write_masks {
        w.u8(m);
    }
    w.bool(d.depth_stencil.depth_test);
    w.bool(d.depth_stencil.depth_write);
    w.u32(d.depth_stencil.depth_func);
    w.bool(d.depth_stencil.stencil_test);
    write_stencil(w, &d.depth_stencil.front);
    write_stencil(w, &d.depth_stencil.back);
    w.u32(d.raster.cull);
    w.u32(d.raster.front_face);
    w.u32(d.raster.polygon_mode);
    w.opt(d.raster.depth_bias.as_ref(), |w, db| {
        for &v in db {
            w.f32(v);
        }
    });
    w.bool(d.raster.depth_clamp);
    w.bool(d.raster.discard);
    w.bool(d.raster.alpha_to_coverage);
    w.u32(d.topology);
    w.vec(&d.attributes, |w, a| {
        w.u32(a.location);
        w.u32(a.format);
        w.u32(a.offset);
        w.u32(a.stream);
    });
    w.vec(&d.streams, |w, s| {
        w.u32(s.index);
        w.u64(s.address);
        w.u64(s.size);
        w.u32(s.stride);
        w.u32(s.divisor);
    });
    write_draw_args(w, &d.args);
    w.vec(&d.ubos, write_ubo);
    w.vec(&d.sbufs, write_ubo);
    w.vec(&d.textures, write_tex_bind);
    w.vec(&d.samplers, write_samp_bind);
    w.vec(&d.images, write_tex_bind);
    for &v in &d.dynamic.viewport {
        w.f32(v);
    }
    for &v in &d.dynamic.depth_range {
        w.f32(v);
    }
    w.opt(d.dynamic.scissor.as_ref(), |w, s| {
        for &v in s {
            w.u32(v);
        }
    });
    for &v in &d.dynamic.blend_color {
        w.f32(v);
    }
    for &v in &d.dynamic.stencil_ref {
        w.u32(v);
    }
    w.bool(d.feedback_input);
    w.opt(d.capture.as_deref(), write_capture);
}

fn read_draw(r: &mut Reader<'_>) -> Result<DrawDetail, String> {
    let program = ProgramRef {
        vertex: Arc::<str>::from(r.str()?),
        fragment: read_opt_arc_str(r)?,
        task: read_opt_arc_str(r)?,
        mesh: read_opt_arc_str(r)?,
        geometry: read_opt_arc_str(r)?,
    };
    let push = r.opt(|r| Ok(Arc::<[u8]>::from(r.bytes()?)))?;
    let mut blend = [BlendDetail::default(); 8];
    for b in &mut blend {
        *b = BlendDetail {
            enable: r.bool()?,
            src_rgb: r.u32()?,
            dst_rgb: r.u32()?,
            src_alpha: r.u32()?,
            dst_alpha: r.u32()?,
            op_rgb: r.u32()?,
            op_alpha: r.u32()?,
        };
    }
    let mut write_masks = [0u8; 8];
    for m in &mut write_masks {
        *m = r.u8()?;
    }
    let depth_stencil = DepthStencilDetail {
        depth_test: r.bool()?,
        depth_write: r.bool()?,
        depth_func: r.u32()?,
        stencil_test: r.bool()?,
        front: read_stencil(r)?,
        back: read_stencil(r)?,
    };
    let raster = RasterDetail {
        cull: r.u32()?,
        front_face: r.u32()?,
        polygon_mode: r.u32()?,
        depth_bias: r.opt(|r| Ok([r.f32()?, r.f32()?, r.f32()?]))?,
        depth_clamp: r.bool()?,
        discard: r.bool()?,
        alpha_to_coverage: r.bool()?,
    };
    let topology = r.u32()?;
    let attributes = r.vec(|r| {
        Ok(AttributeDetail {
            location: r.u32()?,
            format: r.u32()?,
            offset: r.u32()?,
            stream: r.u32()?,
        })
    })?;
    let streams = r.vec(|r| {
        Ok(StreamDetail {
            index: r.u32()?,
            address: r.u64()?,
            size: r.u64()?,
            stride: r.u32()?,
            divisor: r.u32()?,
        })
    })?;
    let args = read_draw_args(r)?;
    let ubos = r.vec(read_ubo)?;
    let sbufs = r.vec(read_ubo)?;
    let textures = r.vec(read_tex_bind)?;
    let samplers = r.vec(read_samp_bind)?;
    let images = r.vec(read_tex_bind)?;
    let dynamic = DynamicDetail {
        viewport: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
        depth_range: [r.f32()?, r.f32()?],
        scissor: r.opt(|r| Ok([r.u32()?, r.u32()?, r.u32()?, r.u32()?]))?,
        blend_color: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
        stencil_ref: [r.u32()?, r.u32()?],
    };
    Ok(DrawDetail {
        program,
        push,
        blend,
        write_masks,
        depth_stencil,
        raster,
        topology,
        attributes,
        streams,
        args,
        has_snapshot: ubos.iter().chain(&sbufs).any(|u| u.snapshot.is_some()),
        ubos,
        sbufs,
        textures,
        samplers,
        images,
        dynamic,
        feedback_input: r.bool()?,
        capture: r.opt(|r| Ok(Box::new(read_capture(r)?)))?,
    })
}

pub(super) fn write_detail(w: &mut Writer, d: &FrameDetail) {
    w.vec(&d.draws, |w, draw| write_draw(w, draw));
    w.vec(&d.clears, |w, c| {
        for &v in &c.color {
            w.f32(v);
        }
        w.f32(c.depth);
        w.u32(c.stencil);
        w.opt(c.scissor.as_ref(), |w, s| {
            for &v in s {
                w.u32(v);
            }
        });
        w.u8(c.color_mask);
        w.bool(c.depth_write);
        w.u32(c.stencil_mask);
    });
    w.vec(&d.copies, |w, c| {
        let kind = match c.kind {
            CopyKind::TextureToTexture => 0u8,
            CopyKind::BufferToTexture => 1,
            CopyKind::TextureToBuffer => 2,
            CopyKind::Clear => 3,
            CopyKind::BufferToBuffer => 4,
            CopyKind::BufferFill => 5,
            CopyKind::Other => 6,
        };
        w.u8(kind);
        w.u32(c.src_level);
        w.u32(c.src_layer);
        for &v in &c.src_origin {
            w.u32(v);
        }
        w.u32(c.dst_level);
        w.u32(c.dst_layer);
        for &v in &c.dst_origin {
            w.u32(v);
        }
        for &v in &c.size {
            w.u32(v);
        }
        for &v in &c.dst_size {
            w.u32(v);
        }
        w.u32(c.flags);
        w.u64(c.buffer);
        w.u64(c.src_addr);
        w.u64(c.dst_addr);
        w.u64(c.bytes);
        w.u32(c.value);
        w.u64(c.row_stride);
        w.u64(c.image_stride);
        for &v in &c.clear {
            w.u32(v);
        }
        w.u32(c.clear_kind);
        w.u32(c.channel_mask);
    });
    w.vec(&d.dispatches, |w, disp| {
        w.str(&disp.program);
        w.opt(disp.push.as_ref(), |w, b| w.bytes(b));
        for &g in &disp.groups {
            w.u32(g);
        }
        w.opt(disp.indirect.as_ref(), |w, a| w.u64(*a));
        w.vec(&disp.ubos, write_ubo);
        w.vec(&disp.sbufs, write_ubo);
        w.vec(&disp.textures, write_tex_bind);
        w.vec(&disp.samplers, write_samp_bind);
        w.vec(&disp.images, write_tex_bind);
    });
    w.vec(&d.reports, |w, rep| {
        w.u32(rep.kind);
        w.u32(rep.value);
        w.u64(rep.addr);
    });
    w.vec(&d.runs, |w, run| {
        w.u64(run.handle);
        w.u32(run.first_draw);
        w.u32(run.draws);
    });
}

pub(super) fn read_detail(r: &mut Reader<'_>) -> Result<FrameDetail, String> {
    let draws = r.vec(|r| Ok(Arc::new(read_draw(r)?)))?;
    let clears = r.vec(|r| {
        Ok(ClearDetail {
            color: [r.f32()?, r.f32()?, r.f32()?, r.f32()?],
            depth: r.f32()?,
            stencil: r.u32()?,
            scissor: r.opt(|r| Ok([r.u32()?, r.u32()?, r.u32()?, r.u32()?]))?,
            color_mask: r.u8()?,
            depth_write: r.bool()?,
            stencil_mask: r.u32()?,
        })
    })?;
    let copies = r.vec(|r| {
        let kind = match r.u8()? {
            0 => CopyKind::TextureToTexture,
            1 => CopyKind::BufferToTexture,
            2 => CopyKind::TextureToBuffer,
            3 => CopyKind::Clear,
            4 => CopyKind::BufferToBuffer,
            5 => CopyKind::BufferFill,
            6 => CopyKind::Other,
            x => return Err(format!("invalid CopyKind code {x}")),
        };
        Ok(CopyDetail {
            kind,
            src_level: r.u32()?,
            src_layer: r.u32()?,
            src_origin: [r.u32()?, r.u32()?, r.u32()?],
            dst_level: r.u32()?,
            dst_layer: r.u32()?,
            dst_origin: [r.u32()?, r.u32()?, r.u32()?],
            size: [r.u32()?, r.u32()?, r.u32()?],
            dst_size: [r.u32()?, r.u32()?, r.u32()?],
            flags: r.u32()?,
            buffer: r.u64()?,
            src_addr: r.u64()?,
            dst_addr: r.u64()?,
            bytes: r.u64()?,
            value: r.u32()?,
            row_stride: r.u64()?,
            image_stride: r.u64()?,
            clear: [r.u32()?, r.u32()?, r.u32()?, r.u32()?],
            clear_kind: r.u32()?,
            channel_mask: r.u32()?,
        })
    })?;
    let dispatches = r.vec(|r| {
        Ok(DispatchDetail {
            program: r.str()?,
            push: r.opt(|r| Ok(Arc::<[u8]>::from(r.bytes()?)))?,
            groups: [r.u32()?, r.u32()?, r.u32()?],
            indirect: r.opt(|r| r.u64())?,
            ubos: r.vec(read_ubo)?,
            sbufs: r.vec(read_ubo)?,
            textures: r.vec(read_tex_bind)?,
            samplers: r.vec(read_samp_bind)?,
            images: r.vec(read_tex_bind)?,
        })
    })?;
    let reports = r.vec(|r| {
        Ok(CounterReport {
            kind: r.u32()?,
            value: r.u32()?,
            addr: r.u64()?,
        })
    })?;
    let runs = r.vec(|r| {
        Ok(RecordingRun {
            handle: r.u64()?,
            first_draw: r.u32()?,
            draws: r.u32()?,
        })
    })?;
    let has_snapshots = draws.iter().any(|d| d.has_snapshot)
        || dispatches
            .iter()
            .any(|d| d.ubos.iter().chain(&d.sbufs).any(|u| u.snapshot.is_some()));
    let draw_flags = crate::detail::draw_flags_of(&draws);
    Ok(FrameDetail {
        draws,
        clears,
        copies,
        dispatches,
        reports,
        runs,
        rename: None,
        rename_check: None,
        has_snapshots,
        draw_flags,
        tex_handles: Default::default(),
    })
}
