//! Storage images (`img` bindings): which textures the shaders of a frame read and write as images, and the views they
//! get.
//!
//! The game binds image handles with `BindImage` (the walker puts them into `DrawDetail::images` and
//! `DispatchDetail::images`, in the slots of the texture banks). A translated shader declares each `img` member with
//! its texture type, its access and, for image atomics, an `atomic` flag. This module pairs the two:
//!
//! - [`uses`] runs before the textures of the frame are made. It finds the texture of each bound image, so that a
//!   texture with image atomics is made with `shader_atomic` (a 32 bit colour format is then stored as `R32Uint`, see
//!   `nxkit_metal::TextureDesc`), and so that a render pass knows which textures its fragment shaders write. A
//!   dispatch needs no such list: the front end already puts every bound image into the `writes` of the dispatch.
//! - [`resolve`] makes the view of each (handle, declared type, atomic) and gives its resource ID to the argument
//!   buffers (`Env::images`).
//!
//! A texture a shader fetches from as a `texture_buffer` (a `tex` member) is entered here too, read only, from the
//! texture binds of the stage and under the code [`SAMPLED_BUFFER`]: like a buffer image it is a Metal texture buffer
//! over the guest bytes (`TextureStore::buffer_image`), while a sampled buffer declared as a `texture2d` reads the 2D
//! rows of `textures::describe`.

use nxkit_metal::TextureKind;
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use crate::bindless::{Handles, ImageRes};
use crate::detail::{FrameDetail, Stage, TextureBind};
use crate::fastmap::{FastMap, FastSet};
use crate::ordinal::Ordinal;
use crate::programs::{BindKind, ImgDecl, Programs};
use crate::skip::Skip;
use crate::snapshot::EncodeView;
use crate::stats::EncodeStats;
use crate::textures::{Res, TextureStore};

pub(crate) use crate::bindless::SAMPLED_BUFFER;

/// An `img` member of a shader, or a `tex` member declared as a `texture_buffer` (`sampled`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decl {
    /// The image or texture slot (`reg`).
    pub(crate) reg: u32,
    /// A sampled texture buffer: its handle is a texture bind, read only.
    pub(crate) sampled: bool,
    /// The texture type that the shader declares.
    pub(crate) dim: TextureKind,
    /// The access and the atomic flag.
    pub(crate) img: ImgDecl,
}

/// The `img` members of the shaders by key (index 1 for vertex, as in `Programs`).
pub(crate) type Decls = [FastMap<String, Vec<Decl>>; 2];

/// The `img` members of the program of `key`, cached by key.
pub(crate) fn declared<'a>(
    decls: &'a mut Decls,
    programs: &Programs,
    key: &str,
    vertex: bool,
) -> &'a [Decl] {
    let map = &mut decls[usize::from(vertex)];
    if !map.contains_key(key) {
        let v = programs
            .stage(key, vertex)
            .map(|p| {
                p.binds
                    .iter()
                    .filter(|b| {
                        b.kind == BindKind::Img
                            || (b.kind == BindKind::Tex && b.img.is_some_and(|i| i.buffer))
                    })
                    .filter_map(|b| {
                        Some(Decl {
                            reg: b.reg,
                            sampled: b.kind == BindKind::Tex,
                            dim: b.dim?,
                            img: b.img?,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        map.insert(key.to_owned(), v);
    }
    map.get(key).map_or(&[][..], Vec::as_slice)
}

/// The image binds of one stage of one draw or dispatch.
#[cfg(test)]
pub(crate) struct Site<'a> {
    pub(crate) key: &'a str,
    #[allow(dead_code)]
    pub(crate) vertex: bool,
    pub(crate) stage: Stage,
    pub(crate) binds: &'a [TextureBind],
    /// The texture binds of the stage, for the sampled texture buffers.
    pub(crate) textures: &'a [TextureBind],
    /// The ordinal of the draw, `None` for a dispatch.
    pub(crate) draw: Option<u32>,
}

#[cfg(test)]
impl Site<'_> {
    /// The handle bound to the slot of `d`: an image bind, or a texture bind for a sampled texture buffer.
    fn handle(&self, d: &Decl) -> Option<u64> {
        let binds = if d.sampled { self.textures } else { self.binds };
        binds
            .iter()
            .find(|t| t.stage == self.stage && t.slot == d.reg)
            .map(|t| t.handle)
    }
}

impl Decl {
    /// The third part of the key of its view (`ImageKey`).
    pub(crate) fn code(&self) -> u8 {
        if self.sampled {
            SAMPLED_BUFFER
        } else {
            self.img.atomic_code()
        }
    }
}

/// Every stage of the frame that has image binds or texture binds.
#[cfg(test)]
pub(crate) fn sites(detail: &FrameDetail) -> Vec<Site<'_>> {
    let mut out = Vec::new();
    for (n, d) in detail.draws.iter().enumerate() {
        if d.images.is_empty() && d.textures.is_empty() {
            continue;
        }
        let stages = [
            (
                Some(&*d.program.vertex).filter(|k| !k.is_empty()),
                true,
                Stage::Vertex,
            ),
            (d.program.fragment.as_deref(), false, Stage::Fragment),
            (d.program.task.as_deref(), false, Stage::Task),
            (d.program.mesh.as_deref(), false, Stage::Mesh),
        ];
        for (key, vertex, stage) in stages {
            if let Some(key) = key {
                out.push(Site {
                    key,
                    vertex,
                    stage,
                    binds: &d.images,
                    textures: &d.textures,
                    draw: Some(n as u32),
                });
            }
        }
    }
    for d in detail
        .dispatches
        .iter()
        .filter(|d| !(d.images.is_empty() && d.textures.is_empty()) && !d.program.is_empty())
    {
        out.push(Site {
            key: &d.program,
            vertex: false,
            stage: Stage::Compute,
            binds: &d.images,
            textures: &d.textures,
            draw: None,
        });
    }
    out
}

/// What [`uses`] found.
#[derive(Default)]
pub(crate) struct ImageUses {
    /// The textures of images on which a shader runs atomics.
    pub(crate) atomic: FastSet<TexId>,
    /// The textures of images that shaders write (excluding read-only sampled texture buffers).
    pub(crate) written: FastSet<TexId>,
    /// The textures whose storage-image handles or descriptors require an explicit pixel-format view.
    pub(crate) format_view: FastSet<TexId>,
    /// The textures of the images of draws and dispatches.
    pub(crate) all: FastSet<TexId>,
    /// For each draw, the textures it reads and writes through images.
    pub(crate) per_draw: FastMap<u32, PassImages>,
    /// For each dispatch ordinal, the textures it reads and writes through images.
    pub(crate) per_dispatch: FastMap<u32, PassImages>,
    /// Dispatch ordinals whose shader was empty or failed to load (falls back to conservative command writes).
    pub(crate) failed_dispatches: FastSet<u32>,
    /// Unique non-zero `(handle, decl)` pairs to resolve into image views.
    pub(crate) to_resolve: Vec<(u64, Decl)>,
}

/// The textures a pass reads and writes through images, beyond what its commands list.
#[derive(Clone, Debug, Default)]
pub(crate) struct PassImages {
    /// Images that are only read.
    pub(crate) reads: Vec<TexId>,
    /// Images that are written (also the read-write ones).
    pub(crate) writes: Vec<TexId>,
    /// True when compute write tracking must fall back to the frame command's conservative write list.
    pub(crate) conservative_writes: bool,
}

#[derive(Clone, Copy)]
enum SiteId {
    Draw(u32),
    Dispatch(u32),
}

/// Reusable per-frame scratch allocations for [`uses`].
pub(crate) struct ImageUseScratch {
    empty_combos: FastSet<(usize, usize, usize, usize)>,
    stage_non_empty: FastMap<(usize, bool), bool>,
    seen_keys: FastSet<(u64, TextureKind, u8)>,
    seen_empty_draws: Box<[(usize, u32); 1024]>,
    epoch: u32,
}

impl Default for ImageUseScratch {
    fn default() -> Self {
        Self {
            empty_combos: Default::default(),
            stage_non_empty: FastMap::with_capacity_and_hasher(128, Default::default()),
            seen_keys: Default::default(),
            seen_empty_draws: Box::new([(0, 0); 1024]),
            epoch: 0,
        }
    }
}

fn find_bind(binds: &[TextureBind], stage: Stage, slot: u32) -> Option<u64> {
    binds
        .iter()
        .find(|t| t.stage == stage && t.slot == slot)
        .map(|t| t.handle)
}

fn for_each_declared(
    decls: &mut Decls,
    programs: &Programs,
    detail: &FrameDetail,
    scratch: &mut ImageUseScratch,
    failed_dispatches: &mut FastSet<u32>,
    mut f: impl FnMut(SiteId, &Decl, u64),
) {
    scratch.empty_combos.clear();
    scratch.stage_non_empty.clear();
    scratch.epoch = scratch.epoch.wrapping_add(1);
    if scratch.epoch == 0 {
        scratch.seen_empty_draws.fill((0, 0));
        scratch.epoch = 1;
    }
    let epoch = scratch.epoch;
    let empty_combos = &mut scratch.empty_combos;
    let stage_non_empty = &mut scratch.stage_non_empty;
    let seen_empty_draws = &mut *scratch.seen_empty_draws;
    let mut last_empty_combo: (usize, usize, usize, usize) = (usize::MAX, 0, 0, 0);
    let mut last = [(0usize, false); 4];
    let mut last_empty_draw = 0usize;
    for (n, d) in detail.draws.iter().enumerate() {
        if d.images.is_empty() && d.textures.is_empty() {
            continue;
        }
        let ptr = std::sync::Arc::as_ptr(d) as usize;
        let dslot = ((ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize;
        if ptr == last_empty_draw || seen_empty_draws[dslot] == (ptr, epoch) {
            continue;
        }
        let vs = Some(&*d.program.vertex).filter(|k| !k.is_empty());
        let fs = p_fragment(d);
        let ts = d.program.task.as_deref();
        let ms = d.program.mesh.as_deref();
        let kp = |k: Option<&str>| k.map_or(0, |s| s.as_ptr() as usize);
        let combo = (kp(vs), kp(fs), kp(ts), kp(ms));
        if combo == last_empty_combo || empty_combos.contains(&combo) {
            last_empty_combo = combo;
            last_empty_draw = ptr;
            seen_empty_draws[dslot] = (ptr, epoch);
            continue;
        }
        let stages = [
            (vs, true, Stage::Vertex),
            (fs, false, Stage::Fragment),
            (ts, false, Stage::Task),
            (ms, false, Stage::Mesh),
        ];
        let mut any_decl = false;
        for (si, (key, vertex, stage)) in stages.into_iter().enumerate() {
            let Some(key) = key else { continue };
            let kptr = key.as_ptr() as usize;
            let non_empty = if last[si].0 == kptr {
                last[si].1
            } else {
                let v = *stage_non_empty
                    .entry((kptr, vertex))
                    .or_insert_with(|| !declared(decls, programs, key, vertex).is_empty());
                last[si] = (kptr, v);
                v
            };
            if !non_empty {
                continue;
            }
            let list = declared(decls, programs, key, vertex);
            any_decl = true;
            for decl in list {
                let binds = if decl.sampled { &d.textures } else { &d.images };
                if let Some(h) = find_bind(binds, stage, decl.reg) {
                    f(SiteId::Draw(n as u32), decl, h);
                }
            }
        }
        if !any_decl {
            empty_combos.insert(combo);
            last_empty_combo = combo;
            last_empty_draw = ptr;
            seen_empty_draws[dslot] = (ptr, epoch);
        }
    }
    for (di, d) in detail.dispatches.iter().enumerate() {
        if d.program.is_empty() || programs.stage(&d.program, false).is_err() {
            failed_dispatches.insert(di as u32);
            continue;
        }
        if d.images.is_empty() && d.textures.is_empty() {
            continue;
        }
        for decl in declared(decls, programs, &d.program, false) {
            let binds = if decl.sampled { &d.textures } else { &d.images };
            if let Some(h) = find_bind(binds, Stage::Compute, decl.reg) {
                f(SiteId::Dispatch(di as u32), decl, h);
            }
        }
    }
}

fn p_fragment(d: &crate::detail::DrawDetail) -> Option<&str> {
    d.program.fragment.as_deref()
}

/// Pairs the image binds of the frame with the `img` members of their shaders.
pub(crate) fn uses(
    decls: &mut Decls,
    scratch: &mut ImageUseScratch,
    programs: &Programs,
    view: &dyn EncodeView,
    detail: &FrameDetail,
) -> ImageUses {
    let mut out = ImageUses::default();
    scratch.seen_keys.clear();
    let seen_keys = &mut std::mem::take(&mut scratch.seen_keys);
    let mut failed = FastSet::default();
    for_each_declared(
        decls,
        programs,
        detail,
        scratch,
        &mut failed,
        |site, d, h| {
            if h != 0 && seen_keys.insert((h, d.dim, d.code())) {
                out.to_resolve.push((h, *d));
            }
            let Some(slot) = (h != 0)
                .then(|| view.resolve(h).ok())
                .flatten()
                .map(|(s, _)| s)
            else {
                return;
            };
            let id = slot.texture;
            out.all.insert(id);
            if d.img.atomic {
                out.atomic.insert(id);
                out.format_view.insert(id);
            }
            if !d.sampled && d.img.writes() {
                out.written.insert(id);
            }
            if slot.header.view.format.is_some()
                && view.record(id).is_ok_and(|rec| {
                    crate::textures::image_tic_needs_format_view(rec, &slot.header)
                })
            {
                out.format_view.insert(id);
            }
            let entry = match site {
                SiteId::Draw(n) => out.per_draw.entry(n).or_default(),
                SiteId::Dispatch(n) => out.per_dispatch.entry(n).or_default(),
            };
            let list = if !d.sampled && d.img.writes() {
                &mut entry.writes
            } else {
                &mut entry.reads
            };
            if !list.contains(&id) {
                list.push(id);
            }
        },
    );
    out.failed_dispatches = failed;
    scratch.seen_keys = std::mem::take(seen_keys);
    out
}

/// For each pass, the textures its draws or dispatches read and write through images.
pub(crate) fn pass_images(
    frame: &Frame,
    plan: &PassPlan,
    ords: &[Ordinal],
    uses: &ImageUses,
    is_native: impl Fn(u32) -> bool,
) -> Vec<PassImages> {
    let merge = |u: &PassImages, out: &mut PassImages| {
        for (from, to) in [(&u.reads, &mut out.reads), (&u.writes, &mut out.writes)] {
            for id in from {
                if !to.contains(id) {
                    to.push(*id);
                }
            }
        }
    };
    plan.passes
        .iter()
        .map(|p| {
            let mut out = PassImages::default();
            match p.kind {
                PassKind::Render if !uses.per_draw.is_empty() => {
                    for i in p.cmds.clone() {
                        if !matches!(frame.cmds.get(i as usize), Some(Cmd::Draw { .. })) {
                            continue;
                        }
                        if let Some(u) = ords
                            .get(i as usize)
                            .and_then(|o| uses.per_draw.get(&o.draw))
                        {
                            merge(u, &mut out);
                        }
                    }
                }
                PassKind::Compute => {
                    for i in p.cmds.clone() {
                        if !matches!(frame.cmds.get(i as usize), Some(Cmd::Dispatch { .. })) {
                            continue;
                        }
                        let Some(ord) = ords.get(i as usize).map(|o| o.dispatch) else {
                            out.conservative_writes = true;
                            continue;
                        };
                        if uses.failed_dispatches.contains(&ord) || is_native(ord) {
                            out.conservative_writes = true;
                            continue;
                        }
                        if let Some(u) = uses.per_dispatch.get(&ord) {
                            merge(u, &mut out);
                        }
                    }
                }
                _ => {}
            }
            out
        })
        .collect()
}

/// Makes the view of every image the frame binds. A view that cannot be made (nothing bound, a texture a shader cannot
/// write, atomics on a texture that was not made for them) is entered with the resource ID 0, and the binding then
/// reads and writes nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve(
    store: &mut TextureStore,
    to_resolve: &[(u64, Decl)],
    view: &dyn EncodeView,
    scale: f32,
    textures: &mut FastMap<TexId, Res>,
    any_upload: &mut bool,
    handles: &mut Handles,
    stats: &mut EncodeStats,
) {
    for &(h, d) in to_resolve {
        let key = (h, d.dim, d.code());
        if h == 0 || handles.images.contains_key(&key) {
            continue;
        }
        let r = one(
            store, view, h, &d, scale, textures, any_upload, handles, stats,
        )
        .unwrap_or_else(|why| {
            stats.skip(why);
            ImageRes::default()
        });
        handles.images.insert(key, r);
    }
}

#[allow(clippy::too_many_arguments)]
fn one(
    store: &mut TextureStore,
    view: &dyn EncodeView,
    handle: u64,
    d: &Decl,
    scale: f32,
    textures: &mut FastMap<TexId, Res>,
    any_upload: &mut bool,
    handles: &mut Handles,
    stats: &mut EncodeStats,
) -> Result<ImageRes, Skip> {
    let (slot, _) = view.resolve(handle).map_err(|e| {
        let what = format_args!("image handle {handle:#x}: {e:?}");
        nxkit_nvn::diag::note(nxkit_nvn::diag::Reason::HandleUnresolved, what);
        crate::tex_skip(what)
    })?;
    let id = slot.texture;
    if crate::diag::tracks_handles() {
        crate::diag::note_handle(handle, id);
    }
    if let std::collections::hash_map::Entry::Vacant(e) = textures.entry(id) {
        let rec = view
            .record(id)
            .map_err(|e| crate::tex_skip(format_args!("image {id:?}: {e:?}")))?;
        let res = store.ensure(rec, scale, crate::textures::Use::default(), stats)?;
        *any_upload |= TextureStore::might_upload(&res, rec);
        e.insert(res);
    }
    let res = textures.get(&id).ok_or(Skip::Texture)?;
    if !res.desc.shader_write && d.img.writes() {
        return Err(crate::tex_skip(format_args!(
            "image {id:?} {:?} cannot be written by a shader",
            res.desc.format
        )));
    }
    let tex = if d.img.buffer {
        let rec = view
            .record(id)
            .map_err(|e| crate::tex_skip(format_args!("image {id:?}: {e:?}")))?;
        // The texel type the shader declares: the bits of the texture's format in a float format for a float
        // declaration (`describe`), the integer format itself for an integer one (its atomics, `img_words`).
        let format = match crate::format_map::texture_format(rec.desc.format) {
            Some(m) if !d.img.float => m.format(),
            _ => res.desc.format,
        };
        let (tex, words) = store.buffer_image(rec, format, d.img.writes())?;
        (tex, words)
    } else {
        let tex = store.image_view(id, res, &slot.header, d.dim, d.img.atomic_code(), stats)?;
        (tex, 0)
    };
    let (tex, words) = tex;
    let r = ImageRes {
        id: tex.gpu_resource_id(),
        scaled: res.scaled,
        scale_bits: res.scale.to_bits(),
        words,
    };
    handles.keep.push(tex);
    Ok(r)
}

#[cfg(test)]
#[path = "images_tests.rs"]
mod tests;
