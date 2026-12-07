//! Format-reinterpretation detection for `Use::format_view`.

use super::*;

fn tic_may_need_format_view(tic: &nxkit_nvn::tic::Tic) -> bool {
    tic.view.format.is_some() || tic.view.stencil
}

/// Persistent cross-frame `pool_ids` format-reinterpretation cache keyed by `(desc_epoch, pool_ids.len())`.
#[derive(Default)]
pub(super) struct FormatViewCache {
    pub(super) pool_key: (u64, usize),
    pub(super) pool_ids: Vec<TexId>,
}

/// Marks `Use::format_view` only for attachments, handles, and pool slots that reinterpret pixel format.
pub(super) fn mark_format_views(
    plan: &PassPlan,
    view: &dyn EncodeView,
    detail: &FrameDetail,
    store: &crate::textures::TextureStore,
    cache: &mut FormatViewCache,
    uses: &mut FastMap<TexId, Use>,
) {
    if uses.is_empty() {
        return;
    }
    for a in &plan.attachments {
        if a.view.format().is_some()
            && let Some(u) = uses.get_mut(&a.tex)
            && !u.format_view
            && !store.is_format_viewed(a.tex)
            && view.record(a.tex).is_ok_and(|rec| {
                crate::textures::attachment_needs_format_view(rec, a.view.format())
            })
        {
            u.format_view = true;
        }
    }
    if uses
        .iter()
        .all(|(id, u)| u.format_view || store.is_format_viewed(*id))
    {
        return;
    }
    let mark_if_needed = |uses: &mut FastMap<TexId, Use>,
                          slot: &nxkit_nvn::descriptors::TextureSlot| {
        if !tic_may_need_format_view(&slot.header) {
            return;
        }
        let Some(u) = uses.get_mut(&slot.texture) else {
            return;
        };
        if u.format_view || store.is_format_viewed(slot.texture) {
            return;
        }
        if view
            .record(slot.texture)
            .is_ok_and(|rec| crate::textures::tic_needs_format_view(rec, &slot.header))
        {
            u.format_view = true;
        }
    };
    let scanned = view.for_each_tex_handle(&mut |_, resolved| {
        if let Some((slot, _)) = resolved {
            mark_if_needed(uses, slot);
        }
    });
    if let Some(pids) = view.pool_ids() {
        let desc_epoch = view.desc_epoch();
        if desc_epoch != 0 && cache.pool_key == (desc_epoch, pids.len()) {
            for &tex_id in &cache.pool_ids {
                if let Some(u) = uses.get_mut(&tex_id) {
                    u.format_view = true;
                }
            }
        } else {
            cache.pool_ids.clear();
            for &pid in pids {
                if let Ok(slot) = view.texture_slot(pid)
                    && tic_may_need_format_view(&slot.header)
                    && view
                        .record(slot.texture)
                        .is_ok_and(|rec| crate::textures::tic_needs_format_view(rec, &slot.header))
                {
                    cache.pool_ids.push(slot.texture);
                    if let Some(u) = uses.get_mut(&slot.texture) {
                        u.format_view = true;
                    }
                }
            }
            cache.pool_ids.sort_unstable_by_key(|id| id.0);
            cache.pool_ids.dedup();
            cache.pool_key = if desc_epoch != 0 {
                (desc_epoch, pids.len())
            } else {
                (0, 0)
            };
        }
    }
    if !scanned {
        let mut quick = [0u64; 1024];
        let mut prev_ptr = 0usize;
        for d in &detail.draws {
            let ptr = Arc::as_ptr(d) as usize;
            if ptr == prev_ptr || d.textures.is_empty() {
                continue;
            }
            prev_ptr = ptr;
            for t in &d.textures {
                if t.handle == 0 {
                    continue;
                }
                let qslot = ((t.handle.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize;
                if quick[qslot] == t.handle {
                    continue;
                }
                quick[qslot] = t.handle;
                if let Ok((slot, _)) = view.resolve(t.handle) {
                    mark_if_needed(uses, slot);
                }
            }
        }
        for d in &detail.dispatches {
            for t in &d.textures {
                if t.handle == 0 {
                    continue;
                }
                let qslot = ((t.handle.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize;
                if quick[qslot] == t.handle {
                    continue;
                }
                quick[qslot] = t.handle;
                if let Ok((slot, _)) = view.resolve(t.handle) {
                    mark_if_needed(uses, slot);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use nxkit_nvn::descriptors::TextureSlot;
    use nxkit_nvn::layout::{Target, TextureDesc};
    use nxkit_nvn::resource::{ResourceTable, TextureRecord};
    use nxkit_nvn::space::GpuAddr;
    use nxkit_nvn::tic::{TextureView, Tic};

    use super::*;
    use crate::snapshot::EncodeView;

    struct PoolView {
        desc_epoch: u64,
        pool_ids: Vec<u32>,
        records: FastMap<TexId, TextureRecord>,
        slots: FastMap<u32, TextureSlot>,
        slot_lookups: AtomicUsize,
    }

    impl EncodeView for PoolView {
        fn record(&self, id: TexId) -> nxkit_nvn::error::Result<&TextureRecord> {
            self.records
                .get(&id)
                .ok_or(nxkit_nvn::error::NvnError::UnknownTexture(id.0))
        }

        fn resolve(
            &self,
            _handle: u64,
        ) -> nxkit_nvn::error::Result<(&TextureSlot, Option<&nxkit_nvn::tic::Tsc>)> {
            Err(nxkit_nvn::error::NvnError::UnknownDescriptor(0))
        }

        fn texture_slot(&self, id: u32) -> nxkit_nvn::error::Result<&TextureSlot> {
            self.slot_lookups.fetch_add(1, Ordering::Relaxed);
            self.slots
                .get(&id)
                .ok_or(nxkit_nvn::error::NvnError::UnknownDescriptor(id))
        }

        fn texture_limit(&self) -> Option<u32> {
            None
        }

        fn sampler_epoch(&self) -> u64 {
            1
        }

        fn desc_epoch(&self) -> u64 {
            self.desc_epoch
        }

        fn samplers(&self) -> Vec<(u32, nxkit_nvn::tic::Tsc)> {
            Vec::new()
        }

        fn pool_ids(&self) -> Option<&[u32]> {
            Some(&self.pool_ids)
        }
    }

    #[test]
    fn pool_format_view_cache_hits_and_invalidates_on_desc_epoch() {
        let Ok(ctx) = nxkit_metal::Context::system_default() else {
            return;
        };
        let store = crate::textures::TextureStore::new(&ctx);
        let plan = PassPlan::default();
        let detail = FrameDetail::default();

        let desc = TextureDesc {
            target: Target::D2,
            format: 0x25,
            flags: 0,
            samples: 0,
            width: 64,
            height: 64,
            depth: 1,
            levels: 1,
            stride: 0,
            packaged_block: None,
        };
        let addr1 = GpuAddr::new(0x1_0000).unwrap();
        let addr2 = GpuAddr::new(0x2_0000).unwrap();
        let mut table = ResourceTable::new();
        let id1 = table.create(desc, addr1).unwrap();
        let id2 = table.create(desc, addr2).unwrap();
        let mut records = FastMap::default();
        records.insert(id1, *table.get(id1).unwrap());
        records.insert(id2, *table.get(id2).unwrap());

        let reinterp = TextureView {
            format: Some(0x38),
            ..TextureView::identity()
        };
        let tic1 = Tic::for_texture(&desc, addr1, reinterp).unwrap();
        let tic2_plain = Tic::for_texture(&desc, addr2, TextureView::identity()).unwrap();
        let mut slots = FastMap::default();
        slots.insert(
            10,
            TextureSlot {
                texture: id1,
                header: tic1,
            },
        );
        slots.insert(
            20,
            TextureSlot {
                texture: id2,
                header: tic2_plain,
            },
        );

        let mut view = PoolView {
            desc_epoch: 100,
            pool_ids: vec![10, 20],
            records,
            slots,
            slot_lookups: AtomicUsize::new(0),
        };
        let mut cache = FormatViewCache::default();

        // Frame 1: only id2 is in uses; cache must still capture id1 from pool_ids!
        let mut uses1 = FastMap::default();
        uses1.insert(id2, Use::default());
        mark_format_views(&plan, &view, &detail, &store, &mut cache, &mut uses1);
        assert_eq!(view.slot_lookups.load(Ordering::Relaxed), 2);
        assert!(!uses1[&id2].format_view);
        assert_eq!(cache.pool_ids, vec![id1]);

        // Frame 2 (same desc_epoch): id1 newly appears in uses -> marked without rescanning pool_ids.
        view.slot_lookups.store(0, Ordering::Relaxed);
        let mut uses2 = FastMap::default();
        uses2.insert(id1, Use::default());
        uses2.insert(id2, Use::default());
        mark_format_views(&plan, &view, &detail, &store, &mut cache, &mut uses2);
        assert_eq!(view.slot_lookups.load(Ordering::Relaxed), 0);
        assert!(uses2[&id1].format_view);
        assert!(!uses2[&id2].format_view);

        // Frame 3 (desc_epoch changes and slot 20 now reinterprets format): rescans and picks up id2.
        view.slots.get_mut(&20).unwrap().header =
            Tic::for_texture(&desc, addr2, reinterp).unwrap();
        view.desc_epoch = 101;
        view.slot_lookups.store(0, Ordering::Relaxed);
        let mut uses3 = FastMap::default();
        uses3.insert(id2, Use::default());
        mark_format_views(&plan, &view, &detail, &store, &mut cache, &mut uses3);
        assert_eq!(view.slot_lookups.load(Ordering::Relaxed), 2);
        assert!(uses3[&id2].format_view);
    }
}
