//! Bindless textures whose handle a shader reads from a uniform buffer (`tex_ubo` and `samp_ubo` of `_b.json`).
//!
//! Such a shader reads a 32-bit texture handle from uniform slot `reg` at byte `off` (the bindless `TEX` of the console,
//! with the handle in a constant buffer) and samples the texture it names. The member of the argument buffer holds the
//! resource ID of that texture, so the host reads the same word for each draw and dispatch before the frame resolves its
//! handles ([`augment`]). Each distinct source of a stage gets a texture slot of its own above the real slots
//! ([`SLOT_BASE`] plus its index): `programs` reads the member as a `tex` or `samp_tex` member of that slot, and the frame
//! gets one [`TextureBind`] per source with the handle read. From there on the handle goes the way of a bound texture:
//! it is resolved once a frame, fitted to the declared view and scaled, and the `samp_ubo` members take its sampler.
//!
//! A split handle (texture and sampler index in two words, the separate sampler handles of NVN) takes the texture index
//! from the texture word and the sampler index from the sampler word. A sampler word in the driver bank c2 (`sreg` 255)
//! is not read: such a member is refused, as before.
//!
//! The frame's analysis (`nxkit-nvn`) does not see these textures: a texture that an earlier pass of the frame renders
//! and a later draw reads only through a uniform buffer gets no barrier of its own, as with the texture pool.

use std::sync::Arc;

use crate::detail::{FrameDetail, Stage, TextureBind, UboDetail};
use crate::json::Json;

/// The first texture slot of the sources. The real texture slots of a stage are 0 to 31.
pub(crate) const SLOT_BASE: u32 = 0x1000;

/// The `sreg` of a sampler word in the driver bank c2 (`nxb_xlate::msl::abi::SREG_C2`).
const SREG_C2: i64 = 255;

/// The bits of the texture index in a handle. The sampler index is in the bits above.
const TEXTURE_BITS: u32 = 0x000F_FFFF;

/// Where the two words of a bindless handle are: (uniform slot, byte offset) of the texture index and of the sampler
/// index. They are the same word for a combined handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Source {
    pub(crate) tex: (u32, u32),
    pub(crate) samp: (u32, u32),
}

/// The source of a `tex_ubo` member (`sampler` false) or a `samp_ubo` member. `None` when `reg` or `off` is missing, or
/// when the other word is in c2.
pub(crate) fn source(b: &Json, sampler: bool) -> Option<Source> {
    let int = |k: &str| {
        b.get(k)
            .and_then(Json::as_i64)
            .and_then(|v| u32::try_from(v).ok())
    };
    let own = (int("reg")?, int("off")?);
    let other = match (b.get("sreg").and_then(Json::as_i64), int("soff")) {
        (Some(SREG_C2), _) => return None,
        (Some(r), Some(o)) => (u32::try_from(r).ok()?, o),
        _ => own,
    };
    // A `samp_ubo` member names the sampler word first and the texture word as its other half.
    Some(if sampler {
        Source {
            tex: other,
            samp: own,
        }
    } else {
        Source {
            tex: own,
            samp: other,
        }
    })
}

/// The handle of a texture word and a sampler word, in the form of [`TextureBind::handle`].
pub(crate) fn combine(tex: u32, samp: u32) -> u64 {
    u64::from((tex & TEXTURE_BITS) | (samp & !TEXTURE_BITS))
}

/// Reads the 32-bit word at byte `off` of uniform slot `slot` of `stage`: from the snapshot of the draw when it has one,
/// else from guest memory through `read`.
fn word(
    ubos: &[UboDetail],
    stage: Stage,
    (slot, off): (u32, u32),
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
) -> Option<u32> {
    let u = ubos.iter().find(|u| u.stage == stage && u.slot == slot)?;
    if off.checked_add(4)? > u.size {
        return None;
    }
    let mut w = [0u8; 4];
    match &u.snapshot {
        Some(bytes) => w.copy_from_slice(bytes.get(off as usize..off as usize + 4)?),
        None => {
            if !read(u.address.checked_add(u64::from(off))?, &mut w) {
                return None;
            }
        }
    }
    Some(u32::from_le_bytes(w))
}

/// The `tex_ubo` and `samp_ubo` members of one stage program as (texture slot, source), several members per source.
pub(crate) type Members = Vec<(u32, Source)>;

/// Cached `tex_ubo` / `samp_ubo` declarations per shader key (index 1 for vertex, as in `Programs`).
pub(crate) type Decls = [crate::fastmap::FastMap<String, Members>; 2];

/// Reusable per-frame scratch state for [`augment_cached`].
pub(crate) struct UboTexScratch {
    extra: Vec<TextureBind>,
    added_handles: Vec<u64>,
    empty_combos: crate::fastmap::FastSet<(usize, usize, usize, usize)>,
    empty_stages: crate::fastmap::FastMap<(usize, bool), bool>,
    seen_empty_draws: Box<[(usize, u32); 1024]>,
    epoch: u32,
}

impl UboTexScratch {
    /// Non-zero texture handles added by the most recent [`augment_cached`] call.
    pub(crate) fn added_handles(&self) -> &[u64] {
        &self.added_handles
    }
}

impl Default for UboTexScratch {
    fn default() -> Self {
        Self {
            extra: Vec::new(),
            added_handles: Vec::new(),
            empty_combos: Default::default(),
            empty_stages: crate::fastmap::FastMap::with_capacity_and_hasher(
                128,
                Default::default(),
            ),
            seen_empty_draws: Box::new([(0, 0); 1024]),
            epoch: 0,
        }
    }
}

fn decls_for<'a>(
    decls: &'a mut Decls,
    load: &mut dyn FnMut(&str, bool, &mut Members),
    key: &str,
    vertex: bool,
) -> &'a [(u32, Source)] {
    let map = &mut decls[usize::from(vertex)];
    if !map.contains_key(key) {
        let mut v = Members::new();
        load(key, vertex, &mut v);
        map.insert(key.to_owned(), v);
    }
    map.get(key).map_or(&[], Vec::as_slice)
}

/// Cached stage lookup backed by `decls` and `load`, skipping draws whose shader combo has no `tex_ubo`/`samp_ubo`
/// members. Reuses heap allocations from `scratch` across frames.
pub(crate) fn augment_cached(
    detail: &FrameDetail,
    decls: &mut Decls,
    scratch: &mut UboTexScratch,
    load: &mut dyn FnMut(&str, bool, &mut Members),
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
) -> Option<FrameDetail> {
    let mut out: Option<FrameDetail> = None;
    scratch.extra.clear();
    scratch.added_handles.clear();
    scratch.empty_combos.clear();
    scratch.empty_stages.clear();
    scratch.epoch = scratch.epoch.wrapping_add(1);
    if scratch.epoch == 0 {
        scratch.seen_empty_draws.fill((0, 0));
        scratch.epoch = 1;
    }
    let epoch = scratch.epoch;
    let extra = &mut scratch.extra;
    let empty_combos = &mut scratch.empty_combos;
    let empty_stages = &mut scratch.empty_stages;
    let seen_empty_draws = &mut *scratch.seen_empty_draws;
    let mut last_empty_combo: (usize, usize, usize, usize) = (usize::MAX, 0, 0, 0);
    let mut last_empty_draw = 0usize;
    let mut last = [(0usize, false); 4];
    for (i, d) in detail.draws.iter().enumerate() {
        let ptr = Arc::as_ptr(d) as usize;
        let dslot = ((ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize;
        if ptr == last_empty_draw || seen_empty_draws[dslot] == (ptr, epoch) {
            continue;
        }
        let p = &d.program;
        let vs = (!p.vertex.is_empty()).then_some(p.vertex.as_ref());
        let fs = p.fragment.as_deref();
        let ts = p.task.as_deref();
        let ms = p.mesh.as_deref();
        let kp = |k: Option<&str>| k.map_or(0, |s| s.as_ptr() as usize);
        let combo = (kp(vs), kp(fs), kp(ts), kp(ms));
        if combo == last_empty_combo || empty_combos.contains(&combo) {
            last_empty_combo = combo;
            last_empty_draw = ptr;
            seen_empty_draws[dslot] = (ptr, epoch);
            continue;
        }
        extra.clear();
        let stages = [
            (vs, true, Stage::Vertex),
            (fs, false, Stage::Fragment),
            (ts, false, Stage::Task),
            (ms, false, Stage::Mesh),
        ];
        let mut any_members = false;
        for (si, (key, vertex, stage)) in stages.into_iter().enumerate() {
            let Some(key) = key else { continue };
            let kptr = key.as_ptr() as usize;
            let has_members = if last[si].0 == kptr {
                last[si].1
            } else {
                let non_empty = *empty_stages
                    .entry((kptr, vertex))
                    .or_insert_with(|| !decls_for(decls, load, key, vertex).is_empty());
                last[si] = (kptr, non_empty);
                non_empty
            };
            if has_members {
                any_members = true;
                let m = decls_for(decls, load, key, vertex);
                binds_of(m, stage, &d.ubos, read, extra);
            }
        }
        if !any_members {
            empty_combos.insert(combo);
            last_empty_combo = combo;
            last_empty_draw = ptr;
            seen_empty_draws[dslot] = (ptr, epoch);
            continue;
        }
        if extra.is_empty() {
            last_empty_draw = ptr;
            seen_empty_draws[dslot] = (ptr, epoch);
            continue;
        }
        let f = out.get_or_insert_with(|| detail.clone());
        f.tex_handles_broken();
        for bind in extra.iter() {
            if bind.handle != 0 {
                scratch.added_handles.push(bind.handle);
            }
        }
        if let Some(dd) = f.draws.get_mut(i) {
            let d = Arc::make_mut(dd);
            d.textures.extend_from_slice(extra);
            d.tex_gen = 0;
            d.frag_tex_start = 0;
        }
    }
    for (i, d) in detail.dispatches.iter().enumerate() {
        if d.program.is_empty() {
            continue;
        }
        let m = decls_for(decls, load, &d.program, false);
        if m.is_empty() {
            continue;
        }
        extra.clear();
        binds_of(m, Stage::Compute, &d.ubos, read, extra);
        if extra.is_empty() {
            continue;
        }
        let f = out.get_or_insert_with(|| detail.clone());
        f.tex_handles_broken();
        for bind in extra.iter() {
            if bind.handle != 0 {
                scratch.added_handles.push(bind.handle);
            }
        }
        if let Some(dd) = f.dispatches.get_mut(i) {
            dd.textures.extend_from_slice(extra);
        }
    }
    out
}

/// Adds to `out` one bind for each source of the members of a stage that `out` does not have yet.
fn binds_of(
    members: &[(u32, Source)],
    stage: Stage,
    ubos: &[UboDetail],
    read: &mut dyn FnMut(u64, &mut [u8]) -> bool,
    out: &mut Vec<TextureBind>,
) {
    for &(slot, src) in members {
        if out.iter().any(|t| t.stage == stage && t.slot == slot) {
            continue;
        }
        let tex = word(ubos, stage, src.tex, read);
        let samp = if src.samp == src.tex {
            tex
        } else {
            word(ubos, stage, src.samp, read)
        };
        let handle = match (tex, samp) {
            (Some(t), Some(s)) => combine(t, s),
            _ => {
                nxkit_nvn::diag::note(
                    nxkit_nvn::diag::Reason::UboHandleUnread,
                    format_args!("{stage:?} slot {} at {}", src.tex.0, src.tex.1),
                );
                0
            }
        };
        out.push(TextureBind {
            stage,
            slot,
            handle,
        });
    }
}

#[cfg(test)]
#[path = "ubotex_tests.rs"]
mod tests;
