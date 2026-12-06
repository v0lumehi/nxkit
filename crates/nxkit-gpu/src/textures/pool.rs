//! Bounded recycling pool for retired private Metal textures.
//!
//! Games frequently create and destroy transient render targets across frames. Without recycling, every destruction
//! invalidates an `MTLTexture`, triggers a residency commit, and forces a fresh `newTextureWithDescriptor` allocation on
//! the next frame. Retired single-sample `Storage::Private` textures wait in `pending` until their `Arc` strong count
//! drops to 1 (meaning all command buffers, cached views, and aliases have finished with them), then move into a
//! bounded free list keyed by `TextureDesc` for O(1) zero-allocation reuse under a new generation number.

use crate::fastmap::FastMap;
use nxkit_metal::{Storage, Texture, TextureDesc};

/// Maximum number of idle textures retained in the free pool.
pub(super) const MAX_FREE_TEXTURES: usize = 256;
/// Maximum total `allocatedSize` retained in the free pool (1 GiB).
pub(super) const MAX_FREE_BYTES: u64 = 1024 << 20;
/// Idle frames before an unused recycled texture is released to reclaim VRAM.
pub(super) const MAX_IDLE_FRAMES: u64 = 120;
/// Maximum frames a texture stays in `pending` before giving up and dropping it.
pub(super) const MAX_PENDING_FRAMES: u64 = 16;

/// Bounded free-list pool and generation refcounter for [`super::TextureStore`].
#[derive(Default)]
pub(super) struct TexturePool {
    /// Count of live `TextureStore::entries` referencing each generation.
    gen_refs: FastMap<u64, u32>,
    /// Retired poolable textures awaiting `is_unique()`, paired with retirement frame.
    pending: Vec<(u64, Texture)>,
    /// Ready-to-reuse unique textures by exact descriptor, paired with reclaim frame.
    free: FastMap<TextureDesc, Vec<(u64, Texture)>>,
    free_count: usize,
    free_bytes: u64,
}

impl TexturePool {
    /// Increments the live entry reference count for `generation`.
    pub(super) fn inc_ref(&mut self, generation: u64) {
        *self.gen_refs.entry(generation).or_insert(0) += 1;
    }

    /// Decrements the live entry reference count for `generation`; returns true when no entry references it.
    pub(super) fn dec_ref(&mut self, generation: u64) -> bool {
        match self.gen_refs.get_mut(&generation) {
            Some(c) if *c > 1 => {
                *c -= 1;
                false
            }
            Some(_) => {
                self.gen_refs.remove(&generation);
                true
            }
            None => true,
        }
    }

    /// Queues a poolable `Private` non-in-place single-sample texture for recycling; returns non-poolable textures for
    /// immediate retirement.
    pub(super) fn retire(&mut self, frame: u64, res: super::Res) -> Option<Texture> {
        let desc = res.desc;
        let poolable = res.in_place.is_none()
            && desc.storage == Storage::Private
            && res.tex.sample_count() == 1;
        if poolable {
            self.pending.push((frame, res.tex));
            None
        } else {
            Some(res.tex)
        }
    }

    /// True when retired textures are waiting in `pending` to become unique.
    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Pops a ready recycled texture matching `desc`, if available.
    pub(super) fn take(&mut self, desc: &TextureDesc) -> Option<Texture> {
        let list = self.free.get_mut(desc)?;
        let (_, tex) = list.pop()?;
        if list.is_empty() {
            self.free.remove(desc);
        }
        self.free_count = self.free_count.saturating_sub(1);
        self.free_bytes = self.free_bytes.saturating_sub(tex.allocated_bytes());
        Some(tex)
    }

    /// Moves unique pending textures into `free` within caps, keeping recent shared ones until they settle.
    pub(super) fn reclaim(&mut self, frame: u64) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        for (retired_frame, tex) in pending {
            if tex.is_unique() {
                let bytes = tex.allocated_bytes();
                if self.free_count < MAX_FREE_TEXTURES
                    && self.free_bytes.saturating_add(bytes) <= MAX_FREE_BYTES
                {
                    let desc = tex.desc();
                    self.free.entry(desc).or_default().push((frame, tex));
                    self.free_count += 1;
                    self.free_bytes += bytes;
                }
            } else if frame.saturating_sub(retired_frame) <= MAX_PENDING_FRAMES {
                self.pending.push((retired_frame, tex));
            }
        }
    }

    /// Drops recycled textures that stayed idle in `free` for at least [`MAX_IDLE_FRAMES`].
    pub(super) fn prune_idle(&mut self, frame: u64) {
        if self.free.is_empty() {
            return;
        }
        let (mut count, mut bytes) = (0usize, 0u64);
        self.free.retain(|_, list| {
            list.retain(|(reclaimed, tex)| {
                let keep = frame.saturating_sub(*reclaimed) < MAX_IDLE_FRAMES;
                if keep {
                    count += 1;
                    bytes += tex.allocated_bytes();
                }
                keep
            });
            !list.is_empty()
        });
        self.free_count = count;
        self.free_bytes = bytes;
    }
}

impl super::TextureStore {
    /// Reclaims any retired textures that have finished all GPU and view references into the free pool.
    pub(crate) fn reclaim_recycled(&mut self) {
        self.pool.reclaim(self.frame);
    }

    pub(super) fn retire_entry(&mut self, old: super::Res) {
        if !self.pool.dec_ref(old.generation) {
            return;
        }
        let key = super::alias_key(old.guest_address, &old.desc);
        if self
            .aliases
            .get(&key)
            .is_some_and(|a| a.generation == old.generation)
        {
            self.aliases.remove(&key);
        }
        if let Some(tex) = self.pool.retire(self.frame, old) {
            self.retired.push(tex);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::textures::{TextureStore, Use};
    use nxkit_metal::{Context, Format, TextureKind};
    use nxkit_nvn::layout::{Target, TextureDesc as NvnDesc};
    use nxkit_nvn::{resource::ResourceTable, space::GpuAddr};

    fn sample_nvn(width: u32, height: u32) -> NvnDesc {
        NvnDesc {
            target: Target::D2,
            format: 0x34,
            flags: 0,
            samples: 0,
            width,
            height,
            depth: 1,
            levels: 1,
            stride: 0,
            packaged_block: None,
        }
    }

    #[test]
    fn unique_retired_texture_is_recycled_with_new_generation() {
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let mut store = TextureStore::new(&ctx);
        let mut table = ResourceTable::new();
        let mut stats = crate::stats::EncodeStats::default();
        let u = Use {
            attachment: true,
            ..Use::default()
        };
        let id1 = table
            .create(sample_nvn(256, 256), GpuAddr::new(0x4000).unwrap())
            .unwrap();
        let r1 = store
            .ensure(table.get(id1).unwrap(), 1.0, u, &mut stats)
            .unwrap();
        let rid1 = r1.tex.gpu_resource_id();
        let gen1 = r1.generation;
        assert_eq!(stats.textures_created, 1);

        // A live clone held elsewhere blocks immediate recycling into `free`.
        let held = r1.tex.clone();
        drop(r1);
        store.invalidate(id1);
        store.reclaim_recycled();
        assert_eq!(store.pool.free_count, 0);
        assert!(store.pool.has_pending());

        // Once the external clone drops, `reclaim_recycled` promotes it to `free`.
        drop(held);
        store.reclaim_recycled();
        assert_eq!(store.pool.free_count, 1);
        assert!(!store.pool.has_pending());

        // Recreating a matching RT reuses the same MTLTexture without incrementing `textures_created`.
        let id2 = table
            .create(sample_nvn(256, 256), GpuAddr::new(0x8000).unwrap())
            .unwrap();
        let r2 = store
            .ensure(table.get(id2).unwrap(), 1.0, u, &mut stats)
            .unwrap();
        assert_eq!(r2.tex.gpu_resource_id(), rid1);
        assert_ne!(r2.generation, gen1);
        assert!(r2.fresh);
        assert_eq!(stats.textures_created, 1);
    }

    #[test]
    fn pool_enforces_idle_expiry() {
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let mut pool = TexturePool::default();
        let desc = TextureDesc {
            kind: TextureKind::D2,
            width: 128,
            height: 128,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            allow_views: false,
            format: Format::Rgba8Unorm,
            shader_read: true,
            shader_write: false,
            render_target: true,
            storage: Storage::Private,
            shader_atomic: false,
        };
        let tex = Texture::new(&ctx, desc).unwrap();
        let bytes = tex.allocated_bytes();
        pool.pending.push((10, tex));
        pool.reclaim(10);
        assert_eq!(pool.free_count, 1);
        assert_eq!(pool.free_bytes, bytes);
        pool.prune_idle(10 + MAX_IDLE_FRAMES - 1);
        assert_eq!(pool.free_count, 1);
        pool.prune_idle(10 + MAX_IDLE_FRAMES);
        assert_eq!(pool.free_count, 0);
        assert_eq!(pool.free_bytes, 0);
    }

    #[test]
    fn superseded_private_render_target_is_recycled_by_pool() {
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let mut store = TextureStore::new(&ctx);
        let mut table = ResourceTable::new();
        let mut stats = crate::stats::EncodeStats::default();
        let u = Use {
            attachment: true,
            ..Use::default()
        };
        let id1 = table
            .create(sample_nvn(256, 256), GpuAddr::new(0x1000_0000).unwrap())
            .unwrap();
        let r1 = store
            .ensure(table.get(id1).unwrap(), 1.0, u, &mut stats)
            .unwrap();
        let rid1 = r1.tex.gpu_resource_id();
        drop(r1);
        store.mark_written(id1);
        assert_eq!(stats.textures_created, 1);

        store.end_frame();
        let id2 = table
            .create(sample_nvn(128, 128), GpuAddr::new(0x1000_0000).unwrap())
            .unwrap();
        let r2 = store
            .ensure(table.get(id2).unwrap(), 1.0, u, &mut stats)
            .unwrap();
        drop(r2);
        store.mark_written(id2);
        assert_eq!(stats.textures_created, 2);

        for _ in 0..16 {
            store.end_frame();
            drop(store.take_retired());
            store.reclaim_recycled();
            if store.pool.free_count > 0 {
                break;
            }
        }
        assert_eq!(
            store.pool.free_count, 1,
            "superseded private render target should move into TexturePool free list",
        );

        let before = stats.textures_created;
        let id3 = table
            .create(sample_nvn(256, 256), GpuAddr::new(0x2000_0000).unwrap())
            .unwrap();
        let r3 = store
            .ensure(table.get(id3).unwrap(), 1.0, u, &mut stats)
            .unwrap();
        assert_eq!(r3.tex.gpu_resource_id(), rid1);
        assert_eq!(
            stats.textures_created, before,
            "recreating matching render target after supersede must reuse pooled texture",
        );
    }
}
