use super::*;
use nxkit_nvn::layout::Target;
use nxkit_nvn::resource::ResourceTable;
use nxkit_nvn::space::GpuAddr;

fn d2_desc(format: i32, w: u32, h: u32) -> nxkit_nvn::layout::TextureDesc {
    nxkit_nvn::layout::TextureDesc {
        target: Target::D2,
        format,
        flags: 0,
        samples: 0,
        width: w,
        height: h,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    }
}

#[test]
fn depth_formats_disable_views_except_depth_stencil_for_x32_stencil8() {
    let mut table = ResourceTable::new();
    let d16 = table
        .create(d2_desc(0x32, 64, 64), GpuAddr::new(0x2000).unwrap())
        .unwrap();
    let d32f = table
        .create(d2_desc(0x34, 64, 64), GpuAddr::new(0x4000).unwrap())
        .unwrap();
    let d32s8 = table
        .create(d2_desc(0x36, 64, 64), GpuAddr::new(0x8000).unwrap())
        .unwrap();
    let rt = Use {
        attachment: true,
        ..Use::default()
    };
    let (m16, _) = describe(table.get(d16).unwrap(), 1.0, rt).unwrap();
    let (m32, _) = describe(table.get(d32f).unwrap(), 1.0, rt).unwrap();
    let (m32s8, _) = describe(table.get(d32s8).unwrap(), 1.0, rt).unwrap();
    assert_eq!(m16.format, Format::Depth16Unorm);
    assert_eq!(m32.format, Format::Depth32Float);
    assert_eq!(m32s8.format, Format::Depth32FloatStencil8);
    assert!(!m16.allow_views && !m16.shader_write);
    assert!(!m32.allow_views && !m32.shader_write);
    assert!(m32s8.allow_views && !m32s8.shader_write);
}

#[test]
fn pure_color_render_targets_strip_shader_write_and_views_unless_required() {
    let mut table = ResourceTable::new();
    let id = table
        .create(d2_desc(0x25, 128, 128), GpuAddr::new(0x2000).unwrap())
        .unwrap();
    let rec = table.get(id).unwrap();

    let (pure, _) = describe(
        rec,
        1.0,
        Use {
            attachment: true,
            ..Use::default()
        },
    )
    .unwrap();
    assert!(pure.render_target);
    assert!(!pure.shader_write && !pure.allow_views);

    let (pin_only, _) = describe(
        rec,
        1.0,
        Use {
            attachment: true,
            pin_native: true,
            ..Use::default()
        },
    )
    .unwrap();
    assert!(!pin_only.shader_write && !pin_only.allow_views);

    for u in [
        Use {
            attachment: true,
            image_write: true,
            ..Use::default()
        },
        Use {
            attachment: true,
            atomic: true,
            ..Use::default()
        },
    ] {
        let (d, _) = describe(rec, 1.0, u).unwrap();
        assert!(d.shader_write && d.allow_views, "failed for {u:?}");
    }
    for u in [
        Use {
            attachment: true,
            format_view: true,
            ..Use::default()
        },
        Use {
            attachment: true,
            cpu_read: true,
            ..Use::default()
        },
    ] {
        let (d, _) = describe(rec, 1.0, u).unwrap();
        assert!(!d.shader_write && d.allow_views, "failed for {u:?}");
    }

    let rt_only = Use {
        attachment: true,
        ..Use::default()
    };
    let mut mip_desc = d2_desc(0x25, 128, 128);
    mip_desc.levels = 2;
    let mip_id = table
        .create(mip_desc, GpuAddr::new(0x4000).unwrap())
        .unwrap();
    let (mip_d, _) = describe(table.get(mip_id).unwrap(), 1.0, rt_only).unwrap();
    assert!(!mip_d.shader_write && !mip_d.allow_views);

    let mut arr_desc = d2_desc(0x25, 128, 128);
    arr_desc.target = Target::D2Array;
    arr_desc.depth = 4;
    let arr_id = table
        .create(arr_desc, GpuAddr::new(0x8000).unwrap())
        .unwrap();
    let (arr_d, _) = describe(table.get(arr_id).unwrap(), 1.0, rt_only).unwrap();
    assert!(!arr_d.shader_write && arr_d.allow_views);

    let mut cube_desc = d2_desc(0x3f, 128, 128);
    cube_desc.target = Target::Cubemap;
    cube_desc.levels = 4;
    let cube_id = table
        .create(cube_desc, GpuAddr::new(0x1_0000).unwrap())
        .unwrap();
    let (cube_d, _) = describe(table.get(cube_id).unwrap(), 1.0, rt_only).unwrap();
    assert_eq!(cube_d.format, Format::Rg11B10Float);
    assert!(!cube_d.shader_write && cube_d.allow_views);
}

#[test]
fn sampled_alias_of_lossless_render_target_shares_backing_and_barrier_id() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let mut table = ResourceTable::new();
    let addr = GpuAddr::new(0x1_0000).unwrap();
    let rt_id = table.create(d2_desc(0x25, 128, 128), addr).unwrap();
    let sampled_id = table.create(d2_desc(0x25, 128, 128), addr).unwrap();
    let mut store = TextureStore::new(&ctx);
    let mut stats = EncodeStats::default();

    let rt_use = Use {
        attachment: true,
        ..Use::default()
    };
    store.note(rt_id, rt_use);
    let rt_res = store
        .ensure(table.get(rt_id).unwrap(), 1.0, rt_use, &mut stats)
        .unwrap();
    assert!(!rt_res.desc.shader_write && !rt_res.desc.allow_views);

    let sampled_res = store
        .ensure(
            table.get(sampled_id).unwrap(),
            1.0,
            Use::default(),
            &mut stats,
        )
        .unwrap();
    assert_eq!(sampled_res.barrier_id, rt_res.barrier_id);
    assert_eq!(sampled_res.generation, rt_res.generation);
}

#[test]
fn same_format_views_and_plain_copies_preserve_lossless_render_targets() {
    use nxkit_nvn::frame::{Cmd, Frame, TargetView};
    use nxkit_nvn::passes::PassPlan;
    use nxkit_nvn::tic::{TextureView, Tic, TicLayout};

    let target_view_of = |level: u32, layer: u32, fmt: Option<i32>| {
        let mut flags = 3u32;
        let mut w1 = layer << 16;
        if let Some(f) = fmt {
            flags |= 4;
            w1 |= (f as u32) & 0x1ff;
        }
        TargetView::from_words([flags | (level << 16), w1, 0, 0])
    };

    let mut table = ResourceTable::new();
    let rt_id = table
        .create(d2_desc(0x25, 128, 128), GpuAddr::new(0x10_0000).unwrap())
        .unwrap();
    let other_id = table
        .create(d2_desc(0x25, 128, 128), GpuAddr::new(0x20_0000).unwrap())
        .unwrap();
    let rt_rec = table.get(rt_id).unwrap();

    // Same-format TargetView and identity TIC do not require PixelFormatView.
    assert!(!attachment_needs_format_view(rt_rec, None));
    assert!(!attachment_needs_format_view(rt_rec, Some(0x25)));
    assert!(attachment_needs_format_view(rt_rec, Some(0x38))); // Rgba8UnormSrgb != Rgba8Unorm

    let mut tic = Tic {
        address: GpuAddr::new(0x10_0000).unwrap(),
        format: 0x25,
        target: Target::D2,
        layout: TicLayout::BlockLinear {
            tile_h: 0,
            tile_d: 0,
        },
        samples: 1,
        width: 128,
        height: 128,
        depth: 1,
        levels: 1,
        view: TextureView {
            format: Some(0x25),
            ..TextureView::identity()
        },
        flags: 0,
    };
    assert!(!tic_needs_format_view(rt_rec, &tic));
    assert!(!image_tic_needs_format_view(rt_rec, &tic));
    tic.view.swizzle = [2, 3, 4, 1];
    assert!(!tic_needs_format_view(rt_rec, &tic));
    assert!(!image_tic_needs_format_view(rt_rec, &tic));
    tic.view.swizzle = [2, 3, 4, 5];
    tic.view.format = Some(0x38);
    assert!(tic_needs_format_view(rt_rec, &tic));
    assert!(image_tic_needs_format_view(rt_rec, &tic));

    // Plain 1:1 Cmd::Copy leaves image_write false, while scaled/mirrored Cmd::Copy sets it.
    let mut frame = Frame::new();
    frame.cmds.push(Cmd::Copy {
        src: Some(other_id),
        dst: Some(rt_id),
    });
    let plan = PassPlan::new();
    let plain_copy = crate::detail::CopyDetail {
        kind: crate::detail::CopyKind::TextureToTexture,
        size: [128, 128, 1],
        dst_size: [128, 128, 1],
        flags: 0,
        ..Default::default()
    };
    let u_plain = collect_uses(&frame, &plan, &[plain_copy]);
    assert!(!u_plain[&rt_id].image_write);

    let scaled_copy = crate::detail::CopyDetail {
        kind: crate::detail::CopyKind::TextureToTexture,
        size: [128, 128, 1],
        dst_size: [64, 64, 1],
        flags: 0,
        ..Default::default()
    };
    let u_scaled = collect_uses(&frame, &plan, &[scaled_copy]);
    assert!(u_scaled[&rt_id].image_write);

    // Same-format views succeed on a single-mip 2D pure_color_rt without PixelFormatView,
    // while mipmapped and cubemap render targets keep allow_views && shader_write.
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let single_id = table
        .create(d2_desc(0x25, 128, 128), GpuAddr::new(0x30_0000).unwrap())
        .unwrap();
    let mut store = TextureStore::new(&ctx);
    let mut stats = EncodeStats::default();
    let res = store
        .ensure(
            table.get(single_id).unwrap(),
            1.0,
            Use {
                attachment: true,
                format_view: attachment_needs_format_view(
                    table.get(single_id).unwrap(),
                    target_view_of(0, 0, Some(0x25)).format(),
                ),
                ..Use::default()
            },
            &mut stats,
        )
        .unwrap();
    assert!(!res.desc.allow_views && !res.desc.shader_write);
    assert!(
        store
            .target_view(&res, target_view_of(0, 0, Some(0x25)))
            .is_ok()
    );
    assert!(
        res.tex
            .view_swizzled(
                &nxkit_metal::ViewDesc {
                    format: res.desc.format,
                    kind: res.desc.kind,
                    first_level: 0,
                    level_count: 1,
                    first_slice: 0,
                    slice_count: 1,
                },
                [2, 3, 4, 1],
            )
            .is_ok()
    );

    let mut mip_desc = d2_desc(0x25, 128, 128);
    mip_desc.levels = 2;
    let mip_id = table
        .create(mip_desc, GpuAddr::new(0x40_0000).unwrap())
        .unwrap();
    let mip_res = store
        .ensure(
            table.get(mip_id).unwrap(),
            1.0,
            Use {
                attachment: true,
                ..Use::default()
            },
            &mut stats,
        )
        .unwrap();
    assert!(!mip_res.desc.allow_views && !mip_res.desc.shader_write);
    assert!(
        store
            .target_view(&mip_res, target_view_of(1, 0, Some(0x25)))
            .is_ok()
    );

    let mut cube_desc = d2_desc(0x3f, 128, 128);
    cube_desc.target = Target::Cubemap;
    cube_desc.levels = 4;
    let cube_id = table
        .create(cube_desc, GpuAddr::new(0x50_0000).unwrap())
        .unwrap();
    let cube_res = store
        .ensure(
            table.get(cube_id).unwrap(),
            1.0,
            Use {
                attachment: true,
                ..Use::default()
            },
            &mut stats,
        )
        .unwrap();
    assert!(cube_res.desc.allow_views && !cube_res.desc.shader_write);
    assert!(
        store
            .target_view(&cube_res, target_view_of(1, 0, Some(0x3f)))
            .is_ok()
    );
}

#[test]
fn smart_4k_cap_clamps_oversized_targets_and_squares_shadows() {
    let d1536 = d2_desc(0x3f, 1536, 864);
    assert_eq!(clamp_target_scale(&d1536, Format::Rg11B10Float, 2.5), 2.5);
    let d2048 = d2_desc(0x3f, 2048, 1152);
    assert_eq!(clamp_target_scale(&d2048, Format::Rg11B10Float, 2.5), 1.875);
    let d2560 = d2_desc(0x25, 2560, 1440);
    assert_eq!(clamp_target_scale(&d2560, Format::Rgba8Unorm, 2.5), 1.5);
    let dshadow = d2_desc(0x13, 1600, 1600);
    assert_eq!(
        clamp_target_scale(&dshadow, Format::Depth16Unorm, 2.5),
        1.28
    );
    // Downscale and 1.0 stay untouched.
    assert_eq!(clamp_target_scale(&d2560, Format::Rgba8Unorm, 1.0), 1.0);
    assert_eq!(clamp_target_scale(&d2560, Format::Rgba8Unorm, 0.75), 0.75);

    // Cropped swapchains scale against the active viewport sub-rect so 4K output stays crisp.
    assert_eq!(
        clamp_target_scale_with_crop(&d2560, Format::Rgba8Unorm, 2.5, Some((2048, 1152))),
        1.875
    );
    assert_eq!(
        clamp_target_scale_with_crop(&d2560, Format::Rgba8Unorm, 2.5, Some((1920, 1080))),
        2.0
    );

    // Small square HDR/depth envmaps (<= 256) and tiny HDR/depth bloom targets (<= 512x288) stay at 1.0x,
    // while normalized HUD targets and half-res+ 3D/depth (> 512x288, e.g. 768x432, 960x540) scale cleanly.
    let denv = d2_desc(0x3f, 128, 128);
    assert_eq!(clamp_target_scale(&denv, Format::Rg11B10Float, 2.5), 1.0);
    assert_eq!(clamp_target_scale(&denv, Format::Depth32Float, 2.5), 1.0);
    let dbloom = d2_desc(0x3f, 384, 216);
    assert_eq!(clamp_target_scale(&dbloom, Format::Rg11B10Float, 2.5), 1.0);
    assert_eq!(clamp_target_scale(&dbloom, Format::Depth32Float, 2.5), 1.0);
    let daux = d2_desc(0x3d, 768, 432);
    assert_eq!(clamp_target_scale(&daux, Format::Rgba16Float, 2.5), 2.5);
    assert_eq!(clamp_target_scale(&daux, Format::Depth32Float, 2.5), 2.5);
    let d960 = d2_desc(0x3f, 960, 540);
    assert_eq!(clamp_target_scale(&d960, Format::Rg11B10Float, 2.5), 2.5);
    let dhud = d2_desc(0x0a, 480, 480);
    assert_eq!(clamp_target_scale(&dhud, Format::R8Unorm, 2.5), 2.5);
    assert_eq!(clamp_target_scale(&d1536, Format::Depth32Float, 2.5), 2.5);
}

#[test]
fn shader_img_write_keeps_attachment_unscaled_while_image_write_allows_scaling() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let mut table = ResourceTable::new();
    let id_shader = table
        .create(d2_desc(0x3f, 2048, 1152), GpuAddr::new(0x10_0000).unwrap())
        .unwrap();
    let id_copy = table
        .create(d2_desc(0x3f, 1536, 864), GpuAddr::new(0x800_0000).unwrap())
        .unwrap();
    let mut store = TextureStore::new(&ctx);
    let mut stats = EncodeStats::default();

    let shader_res = store
        .ensure(
            table.get(id_shader).unwrap(),
            2.5,
            Use {
                attachment: true,
                image_write: true,
                shader_img_write: true,
                ..Use::default()
            },
            &mut stats,
        )
        .unwrap();
    assert!(!shader_res.scaled);
    assert_eq!(shader_res.scale, 1.0);
    assert_eq!(
        (shader_res.desc.width, shader_res.desc.height),
        (2048, 1152)
    );

    let copy_res = store
        .ensure(
            table.get(id_copy).unwrap(),
            2.5,
            Use {
                attachment: true,
                image_write: true,
                shader_img_write: false,
                ..Use::default()
            },
            &mut stats,
        )
        .unwrap();
    assert!(copy_res.scaled);
    assert_eq!(copy_res.scale, 2.5);
    assert_eq!((copy_res.desc.width, copy_res.desc.height), (3840, 2160));
}

#[test]
fn small_data_render_targets_keep_views_enabled() {
    let mut table = ResourceTable::new();
    let fog_curve = table
        .create(d2_desc(0x25, 256, 3), GpuAddr::new(0x10_0000).unwrap())
        .unwrap();
    let tiny_exposure = table
        .create(d2_desc(0x38, 30, 16), GpuAddr::new(0x20_0000).unwrap())
        .unwrap();
    let regular_rt = table
        .create(d2_desc(0x25, 128, 128), GpuAddr::new(0x30_0000).unwrap())
        .unwrap();
    let rt_use = Use {
        attachment: true,
        ..Use::default()
    };

    let (fog_desc, _) = describe(table.get(fog_curve).unwrap(), 1.0, rt_use).unwrap();
    let (tiny_desc, _) = describe(table.get(tiny_exposure).unwrap(), 1.0, rt_use).unwrap();
    let (reg_desc, _) = describe(table.get(regular_rt).unwrap(), 1.0, rt_use).unwrap();

    assert!(fog_desc.allow_views && !fog_desc.shader_write);
    assert!(tiny_desc.allow_views && !tiny_desc.shader_write);
    assert!(!reg_desc.allow_views && !reg_desc.shader_write);
}

#[test]
fn upgrading_gpu_newer_lossless_target_preserves_contents_via_same_size_carry() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let mut table = ResourceTable::new();
    let id = table
        .create(d2_desc(0x25, 128, 128), GpuAddr::new(0x10_0000).unwrap())
        .unwrap();
    let mut store = TextureStore::new(&ctx);
    let mut stats = EncodeStats::default();

    let rt_use = Use {
        attachment: true,
        ..Use::default()
    };
    store.note(id, rt_use);
    let first = store
        .ensure(table.get(id).unwrap(), 1.0, rt_use, &mut stats)
        .unwrap();
    assert!(!first.desc.allow_views && !first.desc.shader_write);
    table.gpu_wrote(id).unwrap();

    let read_use = Use {
        cpu_read: true,
        format_view: true,
        ..Use::default()
    };
    store.note(id, read_use);
    let upgraded = store
        .ensure(table.get(id).unwrap(), 1.0, read_use, &mut stats)
        .unwrap();
    assert!(upgraded.desc.allow_views && !upgraded.desc.shader_write);
    assert_ne!(upgraded.generation, first.generation);

    let carries = store.take_carries();
    assert_eq!(carries.len(), 1);
    assert_eq!(carries[0].0.desc().width, 128);
    assert_eq!(carries[0].0.desc().height, 128);
    assert_eq!(carries[0].1.generation, upgraded.generation);

    let cache =
        nxkit_metal::PipelineCache::new(&ctx, &nxkit_metal::ArchiveConfig::default()).unwrap();
    let transfer =
        crate::upload::Transfer::new(&ctx, &cache, nxkit_metal::GobOrder::Tegra).unwrap();
    let mut ring = nxkit_metal::BatchRing::new(&ctx, 1).unwrap();
    let mut batch = ring.begin(1).unwrap();
    let cb = &mut batch.buffers()[0];
    let (done, failed) = transfer.copy_carries(cb, &carries);
    assert_eq!(failed, 0);
    assert_eq!(done, vec![upgraded.barrier_id]);
    let submitted = batch.submit().unwrap();
    let _ = submitted.wait();
}
