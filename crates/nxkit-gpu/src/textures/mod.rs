//! Metal textures of the resource table.
//!
//! The store makes one Metal texture per `TexId` and keeps it while the description stays the same. It decides the
//! render target scale (R19), the memoryless storage of tile-only attachments, and the views for descriptors.
//!
//! How a texture gets the scaled size: a texture is scaled when the scale is not 1, a render pass wrote it in this
//! frame or an earlier one (a texture that was an attachment once stays one), and no CPU read of it has been seen. The
//! game creates its output-size targets and renders into them, so they become attachments and with that scaled. A
//! texture that the game only uploads is never an attachment and keeps its size. A texture that the CPU reads back
//! stays at its size for good, because the guest memory has the unscaled bytes. So does a texture that the CPU writes
//! often and the GPU renders rarely (`Heat`): every write would need a staging upload and a scale.

mod blocks;
mod buffers;
mod describe;
mod evict;
pub mod inventory;
#[cfg(test)]
mod lossless_tests;
mod pool;
mod supersede;
#[cfg(test)]
mod tests;
mod uses;
mod views;

use crate::fastmap::{FastMap, FastSet};
use std::sync::{Mutex, PoisonError};

use nxkit_metal::{
    Context, Format, Storage, Texture, TextureDesc, TextureKind, TextureRegion, ViewDesc,
};

pub(crate) use self::blocks::BlockTarget;
use self::describe::{AliasKey, alias_key, alias_reusable, diag_contain, diag_split, kind_of};
pub(crate) use self::describe::{
    attachment_needs_format_view, describe, image_tic_needs_format_view, row_pitch, scaled_size,
    tic_needs_format_view,
};
pub(crate) use self::uses::collect_uses;
use self::views::format_key;
use nxkit_nvn::resource::{Residency, TexId, TextureRecord};
use nxkit_nvn::tic::Tic;

use crate::format_map::{Mapped, sample_swizzle, texture_format};
use crate::skip::Skip;
use crate::stats::EncodeStats;

/// A texture of the store as the encoder sees it.
#[derive(Clone)]
pub(crate) struct Res {
    /// The stable hazard key of this backing texture, including its aliases.
    pub(crate) barrier_id: TexId,
    /// The Metal texture.
    pub(crate) tex: Texture,
    /// The description it was made with.
    pub(crate) desc: TextureDesc,
    /// Grows with each new Metal texture of the id. ICBs compare it.
    pub(crate) generation: u64,
    /// The size is the NVN size times the scale.
    pub(crate) scaled: bool,
    /// The Metal texture is new since the previous frame, so it holds no data.
    pub(crate) fresh: bool,
    /// The Metal format has another layout than the NVN format (depth 24 bits).
    pub(crate) widened: bool,
    /// The GPU address of the guest storage this texture was made for (the memory report keeps it). It is 0 for a
    /// staging texture.
    pub(crate) guest_address: u64,
    /// The bytes of that storage in guest memory.
    pub(crate) guest_size: u64,
    /// The scale of the size when it was made: 1 for an unscaled texture.
    pub(crate) scale: f32,
    /// The Metal texture lies over the guest bytes (`over_guest`): the CPU's writes reach it without an upload.
    pub(crate) in_place: Option<InPlace>,
    /// A pitch-linear texture that is not in place: the CPU may write its pool at any time without telling (no
    /// `nvnMemoryPoolFlushMappedRange`, no `nvnTextureWriteTexels`), so it is uploaded in every frame that uses it,
    /// unless the GPU wrote it last.
    pub(crate) reupload: bool,
    /// Signature of inputs that produced `desc` and `in_place`, enabling O(1) steady-state `ensure` hits.
    pub(super) ensure_sig: (nxkit_nvn::layout::TextureDesc, u32, u8),
    /// Frame number and `GpuNewer` status last passed to `TextureStore::used` for this entry.
    pub(crate) last_used: (u64, bool),
}

/// Where a texture over guest memory lies: the real GPU address of its first byte (it changes when the pool gets
/// another buffer) and its row stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InPlace {
    pub(crate) real: u64,
    pub(crate) stride: u64,
}

/// How a texture is used in this frame.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Use {
    /// A render pass has it as an attachment.
    pub(crate) attachment: bool,
    /// All its attachment uses in the frame are memoryless.
    pub(crate) memoryless: bool,
    /// The CPU reads it.
    pub(crate) cpu_read: bool,
    /// Kept at native resolution without requiring CPU readback views or disabling memoryless/compression.
    pub(crate) pin_native: bool,
    /// A shader runs image atomics on it (an `img` binding with `atomic`). It stays set for the texture.
    pub(crate) atomic: bool,
    /// Written by a storage image, compute dispatch, or scaled/mirrored copy (`shader_write`).
    pub(crate) image_write: bool,
    /// Written directly by a shader (`Cmd::Dispatch` writes or storage `imageStore`). Stays unscaled so 1:1
    /// compute/storage stores match guest dimensions and native replacements (e.g. NDSR) stay eligible.
    pub(crate) shader_img_write: bool,
    /// Any attachment or descriptor requests an explicit pixel-format view (`allow_views`).
    pub(crate) format_view: bool,
    /// Active viewport dimensions for cropped window/swapchain targets (e.g. `2048x1152` inside a `2560x1440`
    /// backing), so 4K caps clamp against the presented crop instead of unused padding.
    pub(crate) crop_dims: Option<(u32, u32)>,
}

type ViewKey = (u64, [u32; 7]);

/// How often the CPU writes a texture and the GPU renders into it, in frames that use the texture.
#[derive(Clone, Copy, Debug, Default)]
struct Heat {
    /// Frames in which the guest copy was newer.
    writes: u32,
    /// Frames in which a render pass had it as an attachment.
    renders: u32,
}

/// A render target with a side shorter than this keeps its size at a render scale. Such targets hold data that shaders
/// read texel by texel: Pokopia renders its exposure into 2x1 targets and its fog colour curves into 256x3 ones, and at
/// scale 2 the title screen came out overexposed.
pub(crate) const MIN_SCALED_SIDE: u32 = 32;

/// The CPU writes a texture in at least this many frames before it can stay native.
const HEAT_MIN_WRITES: u32 = 8;
/// ... and in at least this many times as many frames as the GPU renders into it.
const HEAT_RATIO: u32 = 4;

impl Heat {
    /// True for a texture that is written much more often than it is rendered: scaling it costs an upload and a scale
    /// per write and buys little.
    fn mostly_cpu(self) -> bool {
        self.writes >= HEAT_MIN_WRITES && self.writes / HEAT_RATIO >= self.renders
    }
}

/// Persistent `TextureStore` per-`TexId` flags packed into one byte.
pub(super) const FLAG_ATT: u8 = 1 << 0;
pub(super) const FLAG_PINNED: u8 = 1 << 1;
pub(super) const FLAG_ATOMIC: u8 = 1 << 2;
pub(super) const FLAG_IMG_WRITE: u8 = 1 << 3;
pub(super) const FLAG_FMT_VIEW: u8 = 1 << 4;
const FLAG_NATIVE: u8 = 1 << 5;
pub(super) const FLAG_SHADER_IMG_WRITE: u8 = 1 << 6;

/// Clamps an upscaling factor (`scale > 1.0`) per target so 3D scenes reach native 4K (`3840x2160`) without
/// overscaling larger targets (`2048x1152`, `2560x1440` swapchain), blowing up square shadow maps past `2048x2048`,
/// or spending 4K fill-rate on low-resolution HDR auxiliary/envmap targets.
#[cfg(test)]
pub(crate) fn clamp_target_scale(
    desc: &nxkit_nvn::layout::TextureDesc,
    format: Format,
    scale: f32,
) -> f32 {
    clamp_target_scale_with_crop(desc, format, scale, None)
}

fn is_hdr_float_or_depth(format: Format) -> bool {
    format.is_depth()
        || matches!(
            format,
            Format::Rg11B10Float
                | Format::Rgba16Float
                | Format::R16Float
                | Format::Rg16Float
                | Format::R32Float
                | Format::Rg32Float
                | Format::Rgba32Float
        )
}

/// Crop-aware variant of [`clamp_target_scale`] that clamps 4K dimensions against `crop_dims` when a presented
/// target only renders into an active sub-rect of its backing texture.
pub(crate) fn clamp_target_scale_with_crop(
    desc: &nxkit_nvn::layout::TextureDesc,
    format: Format,
    scale: f32,
    crop_dims: Option<(u32, u32)>,
) -> f32 {
    if scale <= 1.0 {
        return scale;
    }
    let w = desc.width.max(1) as f32;
    if is_hdr_float_or_depth(format) {
        if desc.width == desc.height && desc.width <= 256 {
            return 1.0;
        }
        if desc.width <= 512 && desc.height <= 288 {
            return 1.0;
        }
    }
    let cap = if format.is_depth() && desc.width == desc.height && desc.width >= 1024 {
        2048.0 / w
    } else {
        let eff_w = crop_dims.map_or(desc.width, |(cw, _)| cw.min(desc.width)).max(1) as f32;
        let eff_h = crop_dims.map_or(desc.height, |(_, ch)| ch.min(desc.height)).max(1) as f32;
        (3840.0 / eff_w).min(2160.0 / eff_h)
    };
    scale.min(cap).max(1.0)
}

/// The textures by id.
pub(crate) struct TextureStore {
    ctx: Context,
    entries: FastMap<TexId, Res>,
    aliases: FastMap<(u64, AliasKey), Res>,
    /// Persistent per-texture usage flags (`FLAG_*`), consolidated into one map for O(1) steady-state lookups.
    pub(super) flags: FastMap<TexId, u8>,
    heat: FastMap<TexId, Heat>,
    next_generation: u64,
    views: Mutex<FastMap<ViewKey, Texture>>,
    /// The block shadows of compressed attachments by generation, level, layer and view format (`blocks`).
    shadows: Mutex<FastMap<(u64, u32, u32, u32), Texture>>,
    retired: Vec<Texture>,
    /// The textures whose Metal backing was replaced this frame (scaled->native transitions or same-size usage
    /// upgrades) with their previous contents, and the new texture of each (`take_carries`).
    carries: Vec<(Texture, Res)>,
    /// The storage ranges of the textures made so far, for the `contain` diagnostic.
    spans: Mutex<Vec<(u64, u64, TexId, TextureDesc)>>,
    /// The frames the store has seen end.
    frame: u64,
    /// The idle frames after which a texture goes, `None` when eviction is off (`NXKIT_TEX_EVICT`).
    evict_after: Option<u64>,
    /// The use of each Metal texture by generation.
    usage: FastMap<u64, evict::Usage>,
    /// The ids whose Metal texture was evicted and not made again yet.
    evicted_ids: FastSet<TexId>,
    /// The memory report is on, so every scan publishes the inventory.
    inventory: bool,
    /// The textures dropped because another texture overwrote their memory (`supersede.rs`).
    sup: supersede::State,
    /// The pools of the frame being encoded, which give a pitch-linear texture its guest bytes (`over_guest`). `None`
    /// outside an encode, in tests that do not set them, and with `NXKIT_PRIVATE=1`, where member pages of a frame
    /// live in a mirror that changes per frame.
    pools: Option<std::sync::Arc<crate::guestpools::GuestPools>>,
    /// The ids for which Metal refused a texture over guest memory although the layout fit. They keep the copy.
    no_place: FastSet<TexId>,
    /// Bumped whenever any entry in `entries` is replaced or removed so idle frames skip `trim_views` and `pool_release`.
    removed_epoch: u64,
    trimmed_epoch: u64,
    /// Bounded recycling pool for retired single-sample `Private` Metal textures.
    pool: pool::TexturePool,
}

/// Whether the `life` category prints the creation or the end of a Metal texture of this description: it has to pass
/// `NXKIT_DIAG_TEX`, and at most 300 lines are printed.
fn life_diag(format: Format, width: u32, height: u32, layers: u32) -> bool {
    static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    crate::diag("life")
        && crate::diag::tex_match(format, width, height, layers)
        && crate::diag::first(&SHOWN, 300)
}

impl TextureStore {
    pub(crate) fn new(ctx: &Context) -> Self {
        Self {
            ctx: ctx.clone(),
            entries: FastMap::default(),
            aliases: FastMap::default(),
            flags: FastMap::default(),
            heat: FastMap::default(),
            next_generation: 1,
            views: Mutex::new(FastMap::default()),
            shadows: Mutex::new(FastMap::default()),
            retired: Vec::new(),
            carries: Vec::new(),
            spans: Mutex::new(Vec::new()),
            frame: 0,
            evict_after: evict::frames_from_env(),
            usage: FastMap::default(),
            evicted_ids: FastSet::default(),
            inventory: inventory::wanted(),
            sup: supersede::State::from_env(),
            pools: None,
            no_place: FastSet::default(),
            removed_epoch: 0,
            trimmed_epoch: 0,
            pool: pool::TexturePool::default(),
        }
    }

    pub(crate) fn removed_epoch(&self) -> u64 {
        self.removed_epoch
    }

    /// True when `id` currently maps to `generation` in `entries`.
    pub(crate) fn is_generation_live(&self, id: TexId, generation: u64) -> bool {
        self.entries
            .get(&id)
            .is_some_and(|r| r.generation == generation)
    }

    /// True when `id` already has a live Metal texture created without `shader_write`.
    /// Upgrading such a texture in place would discard prior-frame contents on `LoadAction::Load`.
    pub(crate) fn has_non_writable(&self, id: TexId) -> bool {
        self.entries.get(&id).is_some_and(|e| !e.desc.shader_write)
    }

    /// Gives the store the pools of the frame that is encoded now. Pitch-linear textures are made over their guest
    /// bytes unless `NXKIT_TEX_INPLACE=0` is set.
    pub(crate) fn set_pools(&mut self, pools: &std::sync::Arc<crate::guestpools::GuestPools>) {
        self.pools = in_place_enabled().then(|| pools.clone());
    }

    /// Where a texture of `rec` described by `desc` lies in guest memory, when it can be a texture over those bytes:
    /// a pitch-linear 2D texture of one level, unscaled, not widened, not an attachment and without atomics, whose
    /// first byte and stride Metal can take, in a pool with a buffer.
    fn place_of(
        &self,
        rec: &TextureRecord,
        desc: &TextureDesc,
        scaled: bool,
        widened: bool,
        u: Use,
    ) -> Option<(std::sync::Arc<nxkit_metal::GuestMemory>, u64, InPlace)> {
        if !rec.layout.linear
            || scaled
            || widened
            || u.attachment
            || (u.atomic && rec.desc.target != nxkit_nvn::layout::Target::Buffer)
            || desc.storage == Storage::Memoryless
            || self.no_place.contains(&rec.id)
        {
            return None;
        }
        let pools = self.pools.as_ref()?;
        let stride = u64::from(row_pitch(rec));
        let (mem, offset) =
            crate::pools::locate(pools.as_ref(), rec.address.get(), rec.layout.size).ok()?;
        let mut d = *desc;
        d.storage = Storage::Shared;
        let align = Texture::linear_alignment(&self.ctx, d.format);
        Texture::in_place_fit(&d, offset, stride, mem.len(), align).ok()?;
        let real = mem.real_base() + offset;
        Some((mem.clone(), offset, InPlace { real, stride }))
    }

    /// The texture of an id, if the store made one.
    pub(crate) fn get(&self, id: TexId) -> Option<&Res> {
        self.entries.get(&id)
    }

    /// True when `ensure` would keep `rec` at native (`1.0x`) resolution for `scale` and `u`.
    pub(crate) fn stays_native_for_scale(&self, rec: &TextureRecord, scale: f32, u: Use) -> bool {
        if scale <= 1.0 {
            return true;
        }
        let flags = self.flags.get(&rec.id).copied().unwrap_or(0);
        let is_native = (flags & FLAG_NATIVE) != 0;
        let data = rec.desc.width < MIN_SCALED_SIDE || rec.desc.height < MIN_SCALED_SIDE;
        let mapped_format = texture_format(rec.desc.format).map(|m| m.format());
        if data
            || u.pin_native
            || !u.attachment
            || is_native
            || u.shader_img_write
            || (flags & (FLAG_PINNED | FLAG_SHADER_IMG_WRITE)) != 0
            || mapped_format.is_some_and(|f| f.is_compressed())
        {
            return true;
        }
        mapped_format.is_some_and(|f| {
            clamp_target_scale_with_crop(&rec.desc, f, scale, u.crop_dims) <= 1.0
        })
    }

    /// The texture of `id` in the shape the frame needs. A texture with another description is made again.
    pub(crate) fn ensure(
        &mut self,
        rec: &TextureRecord,
        scale: f32,
        mut u: Use,
        stats: &mut EncodeStats,
    ) -> Result<Res, Skip> {
        let id = rec.id;
        let flags = self.flags.get(&id).copied().unwrap_or(0);
        let mut is_native = scale != 1.0 && (flags & FLAG_NATIVE) != 0;
        if scale != 1.0 && !is_native && (rec.residency == Residency::GuestNewer || u.attachment) {
            let h = self.heat.entry(id).or_default();
            h.writes += u32::from(rec.residency == Residency::GuestNewer);
            h.renders += u32::from(u.attachment);
            if h.mostly_cpu() {
                *self.flags.entry(id).or_insert(0) |= FLAG_NATIVE;
                is_native = true;
                stats.textures_kept_native += 1;
            }
        }
        u.attachment |= (flags & FLAG_ATT) != 0;
        u.atomic |= (flags & FLAG_ATOMIC) != 0;
        u.image_write |= (flags & FLAG_IMG_WRITE) != 0;
        u.shader_img_write |= (flags & FLAG_SHADER_IMG_WRITE) != 0;
        u.format_view |= (flags & FLAG_FMT_VIEW) != 0;
        // A target with a side under `MIN_SCALED_SIDE` holds data, not a picture, and keeps its size.
        let data = rec.desc.width < MIN_SCALED_SIDE || rec.desc.height < MIN_SCALED_SIDE;
        let mapped_format = texture_format(rec.desc.format).map(|m| m.format());
        // A compressed texture keeps its size: its attachments render blocks, which a scale would not keep.
        let wants_scale = scale != 1.0
            && !data
            && u.attachment
            && !is_native
            && !u.shader_img_write
            && (flags & FLAG_PINNED) == 0
            && !mapped_format.is_some_and(|f| f.is_compressed());
        let effective_scale = if wants_scale {
            mapped_format.map_or(scale, |f| {
                clamp_target_scale_with_crop(&rec.desc, f, scale, u.crop_dims)
            })
        } else {
            1.0
        };
        let scaled = wants_scale && effective_scale != 1.0;
        let scaled_upload = scaled && rec.residency == Residency::GuestNewer;
        let carry = !scaled
            && rec.residency == Residency::GpuNewer
            && self.entries.get(&id).is_some_and(|old| old.scaled);
        u.image_write |= is_native || scaled_upload || carry;
        u.format_view |= is_native || u.cpu_read || scaled_upload;
        let sig_flags = u8::from(u.attachment)
            | (u8::from(u.memoryless) << 1)
            | (u8::from(u.atomic) << 2)
            | (u8::from(u.cpu_read) << 3)
            | (u8::from(scaled) << 4)
            | (u8::from(u.image_write) << 5)
            | (u8::from(u.format_view) << 6)
            | (u8::from(u.shader_img_write) << 7);
        let ensure_sig = (rec.desc, effective_scale.to_bits(), sig_flags);
        let written = rec.residency == Residency::GpuNewer;
        if !rec.layout.linear
            && let Some(r) = self.entries.get_mut(&id)
            && r.in_place.is_none()
            && r.guest_address == rec.address.get()
            && r.guest_size == rec.layout.size
            && r.ensure_sig == ensure_sig
        {
            let need_used = r.last_used.0 != self.frame || (written && !r.last_used.1);
            if need_used {
                r.last_used = (self.frame, r.last_used.1 | written);
            }
            (r.reupload, r.fresh) = (false, false);
            let (tex_gen, out) = (r.generation, r.clone());
            if need_used {
                self.used(tex_gen, written);
            }
            return Ok(out);
        }
        let (mut desc, widened) = describe(rec, effective_scale, u)?;
        let place = self.place_of(rec, &desc, scaled, widened, u);
        if place.is_some() {
            desc.storage = Storage::Shared;
        }
        let in_place = place.as_ref().map(|p| p.2);
        let reupload = rec.layout.linear && in_place.is_none() && !u.attachment;
        if let Some(r) = self.entries.get_mut(&id) {
            if r.desc == desc && r.in_place == in_place {
                r.reupload = reupload;
                r.fresh = false;
                r.ensure_sig = ensure_sig;
                let r = r.clone();
                self.used(r.generation, rec.residency == Residency::GpuNewer);
                return Ok(r);
            }
            if r.scaled != scaled {
                stats.textures_rescaled += 1;
            }
        }
        let key = alias_key(rec.address.get(), &desc);
        let existing_alias = self.aliases.get(&key).filter(|a| a.in_place == in_place);
        let (r, prev_alias) =
            if let Some(alias) = existing_alias.filter(|a| alias_reusable(&a.desc, &desc, u)) {
                (
                    Res {
                        fresh: false,
                        reupload,
                        ensure_sig,
                        last_used: (self.frame, written),
                        ..alias.clone()
                    },
                    None,
                )
            } else {
                let prev_alias = existing_alias.cloned();
                if let Some(alias) = existing_alias {
                    desc.shader_write |= alias.desc.shader_write;
                    desc.allow_views |= alias.desc.allow_views;
                    desc.shader_atomic |= alias.desc.shader_atomic;
                }
                diag_contain(&self.spans, rec, &desc);
                diag_split(&self.aliases, rec, &desc);
                if life_diag(desc.format, desc.width, desc.height, desc.array_layers) {
                    eprintln!(
                        "DIAG life new metal texture {id:?} at {:#x} {:?} {}x{} gen {} (entry had {:?})",
                        rec.address.get(),
                        desc.format,
                        desc.width,
                        desc.height,
                        self.next_generation,
                        self.entries.get(&id).map(|r| r.generation)
                    );
                }
                let mut reused = false;
                let t_create = std::time::Instant::now();
                let made = match &place {
                    Some((mem, offset, at)) => {
                        Texture::over_guest(&self.ctx, mem, *offset, at.stride, desc).map_err(
                            |why| {
                                // The layout fit, so Metal refused for a reason of its own: the texture keeps the copy from
                                // now on and is made again in the next frame.
                                self.no_place.insert(id);
                                let what = format_args!("in place {id:?} {desc:?}: {why:?}");
                                nxkit_nvn::diag::note(nxkit_nvn::diag::Reason::TextureCreate, what);
                                nxkit_metal::MetalError::Invalid("texture over guest memory refused")
                            },
                        )
                    }
                    None if desc.storage == Storage::Private => {
                        if let Some(tex) = self.pool.take(&desc) {
                            reused = true;
                            Ok(tex)
                        } else {
                            Texture::new(&self.ctx, desc)
                        }
                    }
                    None => Texture::new(&self.ctx, desc),
                };
                if place.is_some() && made.is_ok() {
                    static SHOWN: std::sync::atomic::AtomicU32 =
                        std::sync::atomic::AtomicU32::new(0);
                    if crate::diag("upload") && crate::diag::first(&SHOWN, 300) {
                        eprintln!(
                            "DIAG upload in place {id:?} {:?} {}x{} at {:#x} stride {}",
                            desc.format,
                            desc.width,
                            desc.height,
                            rec.address.get(),
                            in_place.map_or(0, |p| p.stride)
                        );
                    }
                    stats.textures_in_place += 1;
                }
                stats.texture_create_ns +=
                    u64::try_from(t_create.elapsed().as_nanos()).unwrap_or(0);
                let tex = made.map_err(|e| {
                    let what = format_args!("new {id:?} {desc:?}: {e:?}");
                    nxkit_nvn::diag::note(nxkit_nvn::diag::Reason::TextureCreate, what);
                    crate::tex_skip(what)
                })?;
                let generation = self.next_generation;
                self.next_generation += 1;
                let r = Res {
                    barrier_id: id,
                    tex,
                    desc,
                    generation,
                    scaled,
                    fresh: true,
                    widened,
                    guest_address: rec.address.get(),
                    guest_size: rec.layout.size,
                    scale: effective_scale,
                    in_place,
                    reupload,
                    ensure_sig,
                    last_used: (self.frame, written),
                };
                self.aliases.insert(key, r.clone());
                if !reused {
                    stats.textures_created += 1;
                }
                (r, prev_alias)
            };
        self.pool.inc_ref(r.generation);
        let can_carry = |old: &Res| -> bool {
            r.fresh
                && written
                && old.desc.storage != Storage::Memoryless
                && r.desc.storage != Storage::Memoryless
                && old.desc.kind == r.desc.kind
                && old.desc.format == r.desc.format
                && ((old.desc.width == r.desc.width
                    && old.desc.height == r.desc.height
                    && old.desc.depth == r.desc.depth)
                    || (old.scaled && !r.scaled))
        };
        if let Some(old) = self.entries.insert(id, r.clone()) {
            self.removed_epoch = self.removed_epoch.wrapping_add(1);
            // A texture replaced due to rescaling or usage flag upgrade keeps what the GPU rendered into it.
            if can_carry(&old) {
                self.carries.push((old.tex.clone(), r.clone()));
            }
            self.retire_entry(old);
        } else if let Some(old) = prev_alias.as_ref()
            && can_carry(old)
        {
            self.carries.push((old.tex.clone(), r.clone()));
        }
        self.used(r.generation, written);
        self.made_again(id);
        self.remade_after_supersede(id, (r.desc.format, r.desc.width, r.desc.height), written);
        Ok(r)
    }

    /// Textures whose Metal backing was replaced since the last call (scaled->native transitions or same-size usage
    /// upgrades), each paired with its new texture so the caller can preserve GPU-rendered contents before the frame
    /// uses them. Pokopia renders its fog colour curves into a 256x3 texture once and reads them back: without
    /// carrying previous contents across scaling or view-flag upgrades, the new texture held zeros and the sky turned
    /// black.
    pub(crate) fn take_carries(&mut self) -> Vec<(Texture, Res)> {
        std::mem::take(&mut self.carries)
    }

    /// Clears `fresh` on `id` after pre-frame contents have been seeded during offline replay.
    pub(crate) fn mark_seeded(&mut self, id: TexId) {
        if let Some(r) = self.entries.get_mut(&id) {
            r.fresh = false;
            let key = alias_key(r.guest_address, &r.desc);
            if let Some(a) = self.aliases.get_mut(&key) {
                a.fresh = false;
            }
        }
    }

    /// Clears cached Metal textures and per-frame tracking state between deterministic replay iterations.
    pub(crate) fn reset_for_replay(&mut self) {
        let generation = self.next_generation;
        *self = Self::new(&self.ctx);
        self.next_generation = generation;
    }

    /// Forgets the Metal texture of `id` (the game created or finalized the texture again).
    pub(crate) fn invalidate(&mut self, id: TexId) {
        if let Some(r) = self.entries.get(&id)
            && life_diag(
                r.desc.format,
                r.desc.width,
                r.desc.height,
                r.desc.array_layers,
            )
        {
            eprintln!(
                "DIAG life invalidate {id:?} gen {} {:?} {}x{}",
                r.generation, r.desc.format, r.desc.width, r.desc.height
            );
        }
        if let Some(old) = self.entries.remove(&id) {
            self.removed_epoch = self.removed_epoch.wrapping_add(1);
            self.retire_entry(old);
        }
        self.flags.remove(&id);
        self.heat.remove(&id);
        self.evicted_ids.remove(&id);
        self.sup.forget(id);
    }

    /// The textures that were replaced. The caller drops them when the GPU is done with them.
    pub(crate) fn take_retired(&mut self) -> Vec<Texture> {
        std::mem::take(&mut self.retired)
    }

    /// True when the guest bytes of a scaled texture have to go into it through a staging texture of the native size
    /// and a GPU scale. Only a CPU write counts. A texture that became scaled this frame is new and empty either way.
    pub(crate) fn needs_scaled_upload(res: &Res, rec: &TextureRecord) -> bool {
        res.in_place.is_none()
            && res.scaled
            && !res.widened
            && res.desc.storage != Storage::Memoryless
            && rec.residency == Residency::GuestNewer
    }

    /// True when the guest bytes have to go into the Metal texture before the frame uses it. A texture over guest
    /// memory never needs it. A pitch-linear texture with a copy needs it in every frame, unless the GPU wrote it last
    /// (`Res::reupload`).
    pub(crate) fn needs_upload(res: &Res, rec: &TextureRecord) -> bool {
        res.in_place.is_none()
            && !res.scaled
            && !res.widened
            && res.desc.storage != Storage::Memoryless
            && (rec.residency == Residency::GuestNewer
                || (res.fresh && rec.residency == Residency::InSync)
                || (res.reupload && rec.residency == Residency::InSync))
    }
}

/// `NXKIT_TEX_INPLACE=0` turns textures over guest memory off: pitch-linear textures get a copy, which is uploaded in
/// every frame that uses it.
fn in_place_enabled() -> bool {
    crate::settings::env().tex_inplace
}
