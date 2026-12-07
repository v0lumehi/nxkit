use super::*;

#[test]
fn batched_upload_reuses_one_pass_and_wraps_staging_slab() {
    let Ok(ctx) = Context::system_default() else {
        eprintln!("skipped: no usable Metal 4 device");
        return;
    };
    let guest = Arc::new(GuestMemory::allocate(&ctx, 2 * 1024 * 1024).unwrap());
    let base = nxkit_metal::GUEST_VA_BASE;
    let pools = GuestPools::whole(base, 2 * 1024 * 1024, guest.clone());
    let mut resources = ResourceTable::new();
    let mut store = crate::textures::TextureStore::new(&ctx);

    // Two 32x32 BC1 textures (each 512 bytes aligned -> forcing a 512-byte slab to wrap between #1 and #2)
    // plus one 32x32 RGBA8 plain block-linear texture, all uploaded in one UploadBatch pass.
    let bc1_desc = nxkit_nvn::layout::TextureDesc {
        target: Target::D2,
        format: 0x41,
        flags: 0,
        samples: 0,
        width: 32,
        height: 32,
        depth: 1,
        levels: 2,
        stride: 0,
        packaged_block: None,
    };
    let rgba_desc = nxkit_nvn::layout::TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 32,
        height: 32,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };

    let make_bc1 = |guest_off: u64, color_u16: u16, res_tbl: &mut ResourceTable| {
        let id = res_tbl
            .create(bc1_desc, GpuAddr::new(base + guest_off).unwrap())
            .unwrap();
        let rec = *res_tbl.get(id).unwrap();
        let block = [color_u16 as u8, (color_u16 >> 8) as u8, 0, 0, 0, 0, 0, 0];
        let bytes: Vec<u8> = block
            .into_iter()
            .cycle()
            .take(rec.layout.size as usize)
            .collect();
        guest.write(guest_off, &bytes).unwrap();
        rec
    };

    let rec_r = make_bc1(0x1000, 31u16 << 11, &mut resources); // pure red
    let rec_g = make_bc1(0x2_0000, 63u16 << 5, &mut resources); // pure green
    let id_b = resources
        .create(rgba_desc, GpuAddr::new(base + 0x4_0000).unwrap())
        .unwrap();
    let rec_b = *resources.get(id_b).unwrap();
    let blue_bytes: Vec<u8> = [0u8, 0, 255, 255]
        .into_iter()
        .cycle()
        .take(rec_b.layout.size as usize)
        .collect();
    guest.write(0x4_0000, &blue_bytes).unwrap();

    let res_r = store
        .ensure(
            &rec_r,
            1.0,
            crate::textures::Use::default(),
            &mut Default::default(),
        )
        .unwrap();
    let res_g = store
        .ensure(
            &rec_g,
            1.0,
            crate::textures::Use::default(),
            &mut Default::default(),
        )
        .unwrap();
    let res_b = store
        .ensure(
            &rec_b,
            1.0,
            crate::textures::Use::default(),
            &mut Default::default(),
        )
        .unwrap();

    let cache = PipelineCache::new(&ctx, &ArchiveConfig::default()).unwrap();
    let transfer = Transfer::new(&ctx, &cache, GobOrder::Tegra).unwrap();
    let output = Arc::new(DataBuffer::new(&ctx, 3 * 16).unwrap());
    let lib = ShaderLibrary::from_source(
        &ctx,
        "sample_three",
        r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void sample_three(
            device float4* dst [[buffer(0)]],
            texture2d<float> t0 [[texture(0)]],
            texture2d<float> t1 [[texture(1)]],
            texture2d<float> t2 [[texture(2)]]) {
            constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
            dst[0] = t0.sample(s, float2(0.5), level(0.0));
            dst[1] = t1.sample(s, float2(0.5), level(0.0));
            dst[2] = t2.sample(s, float2(0.5), level(0.0));
        }
    "#,
    )
    .unwrap();
    let pipeline = cache.compute(456, &lib, "sample_three").unwrap();
    let table = ArgumentTable::new(&ctx, 1, 3).unwrap();
    let mut ring = FrameRing::new(&ctx).unwrap();
    let mut frame = ring.begin().unwrap();
    let scratch = frame.scratch();

    // Use a tiny 768-byte slab so uploading both 32x32 BC1 textures (~768 bytes each aligned) forces a slab wrap!
    let mut batch = transfer
        .begin_batch_with_slab(frame.commands(), 768)
        .unwrap();
    assert_eq!(
        batch
            .upload(&scratch, &pools, &rec_r, &res_r, false)
            .unwrap(),
        Stages::BLIT
    );
    assert_eq!(
        batch
            .upload(&scratch, &pools, &rec_g, &res_g, false)
            .unwrap(),
        Stages::BLIT
    );
    assert_eq!(
        batch
            .upload(&scratch, &pools, &rec_b, &res_b, false)
            .unwrap(),
        Stages::DISPATCH
    );
    batch.finish().unwrap();

    {
        let mut cp = frame.commands().begin_compute_pass(&table).unwrap();
        cp.encode(&ComputeCommand::Depend(Dependency::between(
            Use::CopyWrite,
            Use::ComputeRead,
        )))
        .unwrap();
        cp.encode(&ComputeCommand::Depend(Dependency::between(
            Use::ComputeWrite,
            Use::ComputeRead,
        )))
        .unwrap();
        cp.encode(&ComputeCommand::SetPipeline(pipeline)).unwrap();
        cp.encode(&ComputeCommand::SetBuffer {
            index: 0,
            gpu_addr: output.gpu_address(),
        })
        .unwrap();
        cp.encode(&ComputeCommand::SetTexture {
            index: 0,
            texture: res_r.tex.clone(),
        })
        .unwrap();
        cp.encode(&ComputeCommand::SetTexture {
            index: 1,
            texture: res_g.tex.clone(),
        })
        .unwrap();
        cp.encode(&ComputeCommand::SetTexture {
            index: 2,
            texture: res_b.tex.clone(),
        })
        .unwrap();
        cp.encode(&ComputeCommand::DispatchThreads {
            grid: [1, 1, 1],
            threads: [1, 1, 1],
        })
        .unwrap();
        cp.retain(output.clone());
        cp.end();
    }
    ctx.commit_residency();
    frame.submit().unwrap().wait().unwrap();

    let mut bytes = [0u8; 48];
    output.read(0, &mut bytes).unwrap();
    let px = |i: usize| -> [f32; 4] {
        let off = i * 16;
        [
            f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
            f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
            f32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap()),
            f32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap()),
        ]
    };
    let p0 = px(0);
    let p1 = px(1);
    let p2 = px(2);
    assert!(
        (p0[0] - 1.0).abs() < 0.01 && p0[1] == 0.0 && p0[2] == 0.0,
        "p0={p0:?}"
    );
    assert!(
        p1[0] == 0.0 && (p1[1] - 1.0).abs() < 0.01 && p1[2] == 0.0,
        "p1={p1:?}"
    );
    assert!(
        p2[0] == 0.0 && p2[1] == 0.0 && (p2[2] - 1.0).abs() < 0.01,
        "p2={p2:?}"
    );
}
