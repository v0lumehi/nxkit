//! Tests of the lead chunk that streams the first part of a frame.

use super::chunks::{lead_chunk, split_chunks};
use super::*;

#[test]
fn split_chunks_caps_lead_passes_with_mega_passes_and_fits_ring() {
    // 60 tiny passes followed by 2 mega-passes: lead chunk stays <= LEAD_MAX_PASSES (36) and chunks fit `threads`.
    let mut weights = vec![24u32; 60];
    weights.extend([900, 900]);
    let threads = 6;
    let max_buffers = threads + 3;
    let (ends, stream) = split_chunks(&weights, threads, max_buffers, true);
    assert!(stream);
    assert!(ends[0] <= 36, "lead chunk was {} passes", ends[0]);
    assert!(ends.len() <= threads);
    assert!(ends.len() < max_buffers);
    assert_eq!(ends.last().copied(), Some(weights.len()));
    assert!(ends.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn split_chunks_snaps_away_from_compute_runs() {
    use super::chunks::split_chunks_with_kinds;
    use nxkit_nvn::passes::PassKind;

    // Tail cuts must not split the middle of consecutive compute runs.
    let mut kinds = Vec::new();
    let mut weights = Vec::new();
    for i in 0..28usize {
        if (8..16).contains(&i) {
            kinds.push(PassKind::Compute);
            weights.push(200);
        } else {
            kinds.push(PassKind::Render);
            weights.push(200);
        }
    }
    let (ends, stream) = split_chunks_with_kinds(&weights, &kinds, 6, 9, true);
    assert!(stream);
    assert!(ends[0] <= 36);
    assert!(ends.len() >= 4, "expected full 1-wave split: {ends:?}");
    for &e in &ends[..ends.len() - 1] {
        assert!(
            !(kinds[e - 1] == PassKind::Compute && kinds[e] == PassKind::Compute),
            "cut at {e} split compute run: {ends:?}"
        );
    }
}

#[test]
fn a_lead_chunk_takes_a_small_prefix_of_the_weight_and_the_chunks_keep_their_ends() {
    let weights = vec![10u32; 40];
    let mut ends = jobs::split(&weights, 4);
    assert_eq!(ends, vec![10, 20, 30, 40]);
    assert!(lead_chunk(&weights, &mut ends, 8));
    // total = 400 -> div_ceil(6) = 67, first 7 passes accumulate 70.
    assert_eq!(ends, vec![7, 10, 20, 30, 40]);
}

#[test]
fn mega_pass_after_min_prefix_stays_out_of_lead_chunk() {
    let weights = vec![10, 10, 500, 100, 100, 100, 100, 100];
    let mut ends = jobs::split(&weights, 2);
    assert_eq!(ends, vec![3, 8]);
    assert!(lead_chunk(&weights, &mut ends, 8));
    assert_eq!(ends, vec![2, 3, 8]);
}

#[test]
fn no_lead_chunk_for_a_short_frame_one_chunk_a_full_ring_or_a_big_first_pass() {
    let weights = vec![10u32; 40];
    let mut one = vec![40];
    assert!(!lead_chunk(&weights, &mut one, 8));
    assert_eq!(one, vec![40]);
    let mut ends = jobs::split(&weights, 4);
    assert!(
        !lead_chunk(&weights, &mut ends, 5),
        "1 + 5 command buffers do not fit 5"
    );
    assert_eq!(ends.len(), 4);
    let short = vec![10u32; 4];
    let mut e = jobs::split(&short, 2);
    assert!(!lead_chunk(&short, &mut e, 8));
    let heavy = [1000u32, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let mut e = vec![1, 6, 10];
    assert!(
        !lead_chunk(&heavy, &mut e, 8),
        "the first chunk is the lead already"
    );
    assert_eq!(e, vec![1, 6, 10]);
}

#[test]
fn lead_chunk_fits_alongside_full_worker_split_and_upload_buffer() {
    let threads = 6;
    let max_buffers = threads + 2;
    let weights = vec![10u32; 180];
    let mut ends = jobs::split(&weights, threads);
    assert_eq!(ends.len(), threads);
    assert!(lead_chunk(&weights, &mut ends, max_buffers));
    assert!(ends.len() >= threads && ends.len() <= threads + 1);
    assert!(ends.len() < max_buffers);
}

#[test]
fn already_small_first_chunk_streams_without_adding_a_split() {
    let mut weights = vec![12u32; 3];
    weights.extend(vec![100u32; 40]);
    let mut ends = vec![3, 15, 29, 43];
    let orig = ends.clone();
    assert!(lead_chunk(&weights, &mut ends, 8));
    assert_eq!(ends, orig);
}

#[test]
fn handle_cache_reuses_and_invalidates_on_epoch_and_generation_changes() {
    use std::sync::atomic::{AtomicU32, Ordering};
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("nxkit_hcache_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let g = Arc::new(nxkit_metal::GuestMemory::allocate(&ctx, 1024 * 1024).unwrap());
    let space = nxkit_metal::GuestSpace::over(&g).unwrap();
    let mut gpu = Gpu::with_config(
        &ctx,
        space,
        GpuConfig {
            shader_dir: tmp.clone(),
            ..GpuConfig::default()
        },
    )
    .unwrap();
    let desc = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 8,
        height: 8,
        depth: 1,
        levels: 1,
        stride: 0,
        packaged_block: None,
    };
    let addr = nxkit_nvn::space::GpuAddr::new(g.real_base()).unwrap();
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let id = table.create(desc, addr).unwrap();
    let rec = *table.get(id).unwrap();
    let slot = nxkit_nvn::descriptors::TextureSlot {
        texture: id,
        header: nxkit_nvn::tic::Tic::for_texture(
            &desc,
            addr,
            nxkit_nvn::tic::TextureView::identity(),
        )
        .unwrap(),
    };
    struct CountingView {
        id: TexId,
        rec: nxkit_nvn::resource::TextureRecord,
        slot: nxkit_nvn::descriptors::TextureSlot,
        desc_epoch: u64,
        sampler_epoch: u64,
        resolves: AtomicU32,
    }
    impl crate::snapshot::EncodeView for CountingView {
        fn record(
            &self,
            id: TexId,
        ) -> nxkit_nvn::error::Result<&nxkit_nvn::resource::TextureRecord> {
            if id == self.id {
                Ok(&self.rec)
            } else {
                Err(nxkit_nvn::error::NvnError::UnknownTexture(id.0))
            }
        }
        fn resolve(
            &self,
            _handle: u64,
        ) -> nxkit_nvn::error::Result<(
            &nxkit_nvn::descriptors::TextureSlot,
            Option<&nxkit_nvn::tic::Tsc>,
        )> {
            self.resolves.fetch_add(1, Ordering::Relaxed);
            Ok((&self.slot, None))
        }
        fn texture_slot(
            &self,
            _id: u32,
        ) -> nxkit_nvn::error::Result<&nxkit_nvn::descriptors::TextureSlot> {
            Err(nxkit_nvn::error::NvnError::UnknownDescriptor(0))
        }
        fn texture_limit(&self) -> Option<u32> {
            None
        }
        fn sampler_epoch(&self) -> u64 {
            self.sampler_epoch
        }
        fn desc_epoch(&self) -> u64 {
            self.desc_epoch
        }
        fn samplers(&self) -> Vec<(u32, nxkit_nvn::tic::Tsc)> {
            Vec::new()
        }
    }
    let detail = FrameDetail {
        draws: vec![Arc::new(crate::detail::DrawDetail {
            textures: vec![crate::detail::TextureBind {
                stage: crate::detail::Stage::Fragment,
                slot: 0,
                handle: 1,
            }],
            ..crate::walk::empty_draw()
        })],
        ..FrameDetail::default()
    };
    let mut view = CountingView {
        id,
        rec,
        slot,
        desc_epoch: 10,
        sampler_epoch: 1,
        resolves: AtomicU32::new(0),
    };
    let mut stats = EncodeStats::default();
    let mut run = |gpu: &mut Gpu, v: &CountingView, sc: f32| {
        let mut texs = FastMap::default();
        let mut any_up = false;
        gpu.resolve_handles(v, &detail, &[], sc, &mut texs, &mut any_up, &mut stats);
    };

    // Frame 1: miss, resolves once.
    run(&mut gpu, &view, 1.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 1);
    // Frame 2: same epochs & scale -> cache hit, 0 resolve calls.
    run(&mut gpu, &view, 1.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 1);
    // Descriptor epoch bump with unchanged slot header revalidates once via view.resolve without full rebuild.
    view.desc_epoch = 11;
    run(&mut gpu, &view, 1.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 2);
    // Next frame at same desc_epoch hits cache without calling view.resolve again.
    run(&mut gpu, &view, 1.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 2);
    // Descriptor epoch bump with mutated header forces full re-resolve.
    view.desc_epoch = 12;
    view.slot.header.flags ^= 1;
    run(&mut gpu, &view, 1.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 3);
    // Sampler epoch bump invalidates cache.
    view.sampler_epoch = 2;
    run(&mut gpu, &view, 1.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 4);
    // Scale bump invalidates cache.
    run(&mut gpu, &view, 2.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 5);
    // Texture invalidation with changed texture record bumps generation -> re-resolves without wiping whole cache.
    gpu.texture_created(id);
    view.rec.desc.height = 16;
    view.slot.header.height = 16;
    run(&mut gpu, &view, 2.0);
    assert_eq!(view.resolves.load(Ordering::Relaxed), 6);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn prune_handle_caches_releases_retired_views_for_texture_pool_recycling() {
    let Ok(ctx) = nxkit_metal::Context::system_default() else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("nxkit_hprune_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let g = Arc::new(nxkit_metal::GuestMemory::allocate(&ctx, 1024 * 1024).unwrap());
    let space = nxkit_metal::GuestSpace::over(&g).unwrap();
    let mut gpu = Gpu::with_config(
        &ctx,
        space,
        GpuConfig {
            shader_dir: tmp.clone(),
            ..GpuConfig::default()
        },
    )
    .unwrap();
    // Use a 2-mip private render target with non-identity swizzle so `store.view` returns a distinct `tex_view`
    // holding a clone of the parent `Texture` (`is_identity == false`).
    let mut desc = nxkit_nvn::layout::TextureDesc {
        target: nxkit_nvn::layout::Target::D2,
        format: 0x25,
        flags: 0,
        samples: 0,
        width: 32,
        height: 32,
        depth: 1,
        levels: 2,
        stride: 0,
        packaged_block: None,
    };
    let addr = nxkit_nvn::space::GpuAddr::new(g.real_base()).unwrap();
    let mut table = nxkit_nvn::resource::ResourceTable::new();
    let id1 = table.create(desc, addr).unwrap();
    let rec1 = *table.get(id1).unwrap();
    let mut tic =
        nxkit_nvn::tic::Tic::for_texture(&desc, addr, nxkit_nvn::tic::TextureView::identity())
            .unwrap();
    tic.view.swizzle = [3, 2, 4, 5];
    let slot = nxkit_nvn::descriptors::TextureSlot {
        texture: id1,
        header: tic,
    };
    struct PoolAndHandleView {
        id: TexId,
        rec: nxkit_nvn::resource::TextureRecord,
        slot: nxkit_nvn::descriptors::TextureSlot,
    }
    impl crate::snapshot::EncodeView for PoolAndHandleView {
        fn record(
            &self,
            id: TexId,
        ) -> nxkit_nvn::error::Result<&nxkit_nvn::resource::TextureRecord> {
            if id == self.id {
                Ok(&self.rec)
            } else {
                Err(nxkit_nvn::error::NvnError::UnknownTexture(id.0))
            }
        }
        fn resolve(
            &self,
            _handle: u64,
        ) -> nxkit_nvn::error::Result<(
            &nxkit_nvn::descriptors::TextureSlot,
            Option<&nxkit_nvn::tic::Tsc>,
        )> {
            Ok((&self.slot, None))
        }
        fn texture_slot(
            &self,
            _id: u32,
        ) -> nxkit_nvn::error::Result<&nxkit_nvn::descriptors::TextureSlot> {
            Ok(&self.slot)
        }
        fn texture_limit(&self) -> Option<u32> {
            None
        }
        fn sampler_epoch(&self) -> u64 {
            1
        }
        fn desc_epoch(&self) -> u64 {
            1
        }
        fn samplers(&self) -> Vec<(u32, nxkit_nvn::tic::Tsc)> {
            Vec::new()
        }
    }

    let view = PoolAndHandleView {
        id: id1,
        rec: rec1,
        slot,
    };
    let detail = FrameDetail {
        draws: vec![Arc::new(crate::detail::DrawDetail {
            textures: vec![crate::detail::TextureBind {
                stage: crate::detail::Stage::Fragment,
                slot: 0,
                handle: 1,
            }],
            ..crate::walk::empty_draw()
        })],
        ..FrameDetail::default()
    };
    let mut stats = EncodeStats::default();
    let u = crate::textures::Use {
        attachment: true,
        ..Default::default()
    };
    let res1 = gpu.store.ensure(&rec1, 1.0, u, &mut stats).unwrap();
    assert_eq!(stats.textures_created, 1);
    let mut texs = FastMap::default();
    texs.insert(id1, res1);
    let mut any_up = false;
    gpu.resolve_handles(
        &view,
        &detail,
        &[1],
        1.0,
        &mut texs,
        &mut any_up,
        &mut stats,
    );
    drop(texs);
    assert!(
        gpu.handle_cache
            .get(&1)
            .and_then(|c| c.tex_view.as_ref())
            .is_some()
    );
    assert!(
        gpu.pool_cache
            .get(&1)
            .and_then(|c| c.tex_view.as_ref())
            .is_some()
    );

    // Retiring `id1` leaves views in `handle_cache`, `pool_cache`, and `store.views`.
    gpu.texture_destroyed(id1);
    gpu.store.trim_views();
    // Without `prune_handle_caches()`, the stale `tex_view` clones still prevent recycling.
    gpu.store.reclaim_recycled();
    // After pruning, `reclaim_recycled()` promotes the texture to `free` and reuses it on next ensure.
    gpu.prune_handle_caches();
    gpu.store.reclaim_recycled();
    assert!(gpu.handle_cache.is_empty());
    assert!(gpu.pool_cache.is_empty());

    desc.width = 32;
    let id2 = table.create(desc, addr).unwrap();
    let rec2 = *table.get(id2).unwrap();
    let _res2 = gpu.store.ensure(&rec2, 1.0, u, &mut stats).unwrap();
    assert_eq!(
        stats.textures_created, 1,
        "retired texture should be recycled via TexturePool once stale cached views are pruned"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn rechunk_tail_covers_remaining_passes_contiguously() {
    use super::chunks::rechunk_tail;
    use nxkit_nvn::passes::{Boundary, Pass, PassKind, PassPlan, PassStats};

    let passes = (0..12)
        .map(|i| {
            Pass::from_parts(
                if i % 4 == 0 {
                    PassKind::Compute
                } else {
                    PassKind::Render
                },
                Boundary::Start,
                (i as u32 * 10)..(i as u32 * 10 + 10),
                0..0,
                0..0,
                0..0,
            )
        })
        .collect();
    let plan = PassPlan::from_parts(
        passes,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        PassStats::default(),
    );
    let pass_merge = crate::passmerge::PassMerge::identity(12);
    let is_kpass = vec![false; 12];
    let weights = vec![30u32; 12];
    let lead_end = 2usize;
    let (cw, ce) = rechunk_tail(&plan, &pass_merge, &is_kpass, &weights, lead_end, 3);
    assert_eq!(cw.len(), 10);
    assert_eq!(ce.len(), 3);
    let mut covered = Vec::new();
    let mut start = 0usize;
    for e in ce {
        assert!(e >= start && e <= 10);
        covered.extend_from_slice(&pass_merge.order[lead_end + start..lead_end + e]);
        start = e;
    }
    assert_eq!(start, 10);
    assert_eq!(covered, (2..12).collect::<Vec<_>>());
}
