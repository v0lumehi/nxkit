use super::*;

#[test]
fn a_buffer_image_lies_over_the_guest_bytes_at_an_aligned_offset() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let (store, _guest) = store_over_guest(&ctx);
    let buffer = nxkit_nvn::layout::TextureDesc {
        target: Target::Buffer,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 300,
        height: 1,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let mut table = ResourceTable::new();
    let at = |off: u64| GpuAddr::new(nxkit_metal::GUEST_VA_BASE + off).unwrap();
    let id = table.create(buffer, at(0x1000)).unwrap();
    let (t, words) = store
        .buffer_image(table.get(id).unwrap(), Format::Rgba8Unorm, true)
        .unwrap();
    assert_eq!(t.desc().width, 300);
    // the texels as words for the atomics: the real address of the first texel in the pool buffer
    assert_eq!(words, _guest.real_base() + 0x1000);
    // an offset Metal refuses, and a buffer past the end of the pool
    let odd = table.create(buffer, at(0x2004)).unwrap();
    assert!(
        store
            .buffer_image(table.get(odd).unwrap(), Format::Rgba8Unorm, false)
            .is_err()
    );
    let past = table.create(buffer, at(1024 * 1024 - 0x100)).unwrap();
    assert!(
        store
            .buffer_image(table.get(past).unwrap(), Format::Rgba8Unorm, false)
            .is_err()
    );
}

#[test]
fn ensure_skips_heat_entry_for_insync_sampled_only_textures_and_promotes_mostly_cpu() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let desc = nxkit_nvn::layout::TextureDesc {
        target: Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 256,
        height: 256,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let mut table = ResourceTable::new();
    let sampled_id = table
        .create(desc, GpuAddr::new(0x10_0000).unwrap())
        .unwrap();
    table.synced(sampled_id).unwrap();
    let hot_id = table
        .create(desc, GpuAddr::new(0x20_0000).unwrap())
        .unwrap();

    let mut store = TextureStore::new(&ctx);
    let mut stats = EncodeStats::default();
    let _ = store
        .ensure(
            table.get(sampled_id).unwrap(),
            1.5,
            Use::default(),
            &mut stats,
        )
        .unwrap();
    assert!(!store.heat.contains_key(&sampled_id));

    for _ in 0..8 {
        let _ = store
            .ensure(table.get(hot_id).unwrap(), 1.5, Use::default(), &mut stats)
            .unwrap();
    }
    assert!(store.heat.contains_key(&hot_id));
    assert_eq!(stats.textures_kept_native, 1);
    assert_ne!(
        store.flags.get(&hot_id).copied().unwrap_or(0) & FLAG_NATIVE,
        0
    );
}
