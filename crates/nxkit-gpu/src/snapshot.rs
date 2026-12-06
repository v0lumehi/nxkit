//! What the encoder reads from the front end: the texture records and the texture descriptors.
//!
//! [`Gpu::encode_frame`](crate::Gpu::encode_frame) reads them through [`EncodeView`]. The synchronous path lends the
//! live tables of the front end ([`Live`]). The encoder thread cannot hold them, because the front end changes them
//! while the encode runs. It encodes from a [`Snapshot`] that holds only the records and descriptors that one frame
//! names.

use nxkit_nvn::descriptors::{Descriptors, MAX_TEXTURE_ID, TextureSlot};
use nxkit_nvn::error::{NvnError, Result};
use nxkit_nvn::frame::Frame;
use nxkit_nvn::passes::PassPlan;
use nxkit_nvn::resource::{ResourceTable, TexId, TextureRecord};
use nxkit_nvn::tic::Tsc;

use crate::detail::FrameDetail;
use crate::textures::collect_uses;

/// The reads of the encoder: a texture record by id and a texture handle by value.
pub trait EncodeView: Sync {
    /// The record of a live texture.
    fn record(&self, id: TexId) -> Result<&TextureRecord>;

    /// The texture slot of a handle, and its sampler when one is registered.
    fn resolve(&self, handle: u64) -> Result<(&TextureSlot, Option<&Tsc>)>;

    /// The texture slot of descriptor id `id`: what a shader reads through the texture pool table.
    fn texture_slot(&self, id: u32) -> Result<&TextureSlot>;

    /// The highest id of the texture pools, or `None` when the game made none.
    fn texture_limit(&self) -> Option<u32>;

    /// The sampler counter of the descriptors ([`Descriptors::sampler_epoch`]).
    fn sampler_epoch(&self) -> u64;

    /// The descriptor counter ([`Descriptors::epoch`]) when live or captured from live tables, or `0` when unknown.
    fn desc_epoch(&self) -> u64 {
        0
    }

    /// The registered samplers by id. A [`Snapshot`] lists them only when the sampler table did not hold them yet at
    /// the flush. The encoder asks when [`EncodeView::sampler_epoch`] is newer than the table.
    fn samplers(&self) -> Vec<(u32, Tsc)>;

    /// The texture ids that the encoder resolves for the pool table. A snapshot lists the ids it carries slots for.
    /// `None` (the live tables) lets the encoder use the ids it read from the bitmap in this frame.
    fn pool_ids(&self) -> Option<&[u32]> {
        None
    }

    /// Visits every captured texture-bind handle (`Some((slot, tsc))`) and unresolved texture-bind handle (`None`).
    /// Returns `false` when the view does not carry a pre-collected handle index (e.g. `Live` or dump snapshots).
    fn for_each_tex_handle<'a>(
        &'a self,
        _f: &mut dyn FnMut(u64, Option<(&'a TextureSlot, Option<&'a Tsc>)>),
    ) -> bool {
        false
    }

    /// True only when replaying a serialized offline frame dump (`Snapshot::from_parts`).
    /// Live async-encoder snapshots return `false` so shaders keep marking `seen` for future frames.
    fn is_replay(&self) -> bool {
        false
    }
}

/// The live tables of the front end, for the synchronous encode.
pub struct Live<'a> {
    /// The textures.
    pub table: &'a ResourceTable,
    /// The descriptor pools.
    pub descriptors: &'a Descriptors,
}

impl EncodeView for Live<'_> {
    fn record(&self, id: TexId) -> Result<&TextureRecord> {
        self.table.get(id)
    }

    fn resolve(&self, handle: u64) -> Result<(&TextureSlot, Option<&Tsc>)> {
        self.descriptors.resolve(handle)
    }

    fn texture_slot(&self, id: u32) -> Result<&TextureSlot> {
        self.descriptors.texture(id)
    }

    fn texture_limit(&self) -> Option<u32> {
        self.descriptors.texture_limit()
    }

    fn sampler_epoch(&self) -> u64 {
        self.descriptors.sampler_epoch()
    }

    fn desc_epoch(&self) -> u64 {
        self.descriptors.epoch()
    }

    fn samplers(&self) -> Vec<(u32, Tsc)> {
        self.descriptors.samplers().map(|(i, t)| (i, *t)).collect()
    }
}

/// Reusable per-frame direct-mapped scratch filters for [`Snapshot::capture_into`].
struct SnapshotScratch {
    seen_tex: Box<[(u32, u32); 2048]>,
    quick: Box<[(u64, u32); 4096]>,
    seen_draws: Box<[(usize, u32); 1024]>,
    seen_unresolved: crate::fastmap::FastSet<u64>,
    epoch: u32,
}

impl Default for SnapshotScratch {
    fn default() -> Self {
        Self {
            seen_tex: Box::new([(0, 0); 2048]),
            quick: Box::new([(0, 0); 4096]),
            seen_draws: Box::new([(0, 0); 1024]),
            seen_unresolved: Default::default(),
            epoch: 0,
        }
    }
}

impl std::fmt::Debug for SnapshotScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SnapshotScratch")
            .field("epoch", &self.epoch)
            .finish()
    }
}

/// A copy of the records and handles that one frame uses.
#[derive(Debug, Default)]
pub struct Snapshot {
    records: crate::fastmap::FastMap<TexId, TextureRecord>,
    handles: crate::fastmap::FastMap<u64, (TextureSlot, Option<Tsc>)>,
    /// True when captured live via [`Snapshot::capture`] so `handles` holds a complete texture-bind index.
    has_tex_index: bool,
    /// Handles in `handles` bound exclusively as dispatch images (`d.images`), never as texture binds (`d.textures`).
    image_only: crate::fastmap::FastSet<u64>,
    /// Unique non-zero texture-bind handles that failed `descriptors.resolve` during [`Snapshot::capture`].
    unresolved_tex_handles: Vec<u64>,
    /// The ids that the pool table needs, and the slots of those that name a texture.
    pool_ids: Vec<u32>,
    pool_slots: crate::fastmap::FastMap<u32, TextureSlot>,
    texture_limit: Option<u32>,
    desc_epoch: u64,
    sampler_epoch: u64,
    /// The registered samplers, when the sampler table did not hold them at the flush.
    samplers: Vec<(u32, Tsc)>,
    /// True only for offline dump snapshots built by [`Snapshot::from_parts`].
    offline_replay: bool,
    scratch: SnapshotScratch,
}

impl Snapshot {
    /// Clears every map and list while retaining allocated heap capacity across frames.
    pub fn clear(&mut self) {
        self.records.clear();
        self.handles.clear();
        self.has_tex_index = false;
        self.image_only.clear();
        self.unresolved_tex_handles.clear();
        self.pool_ids.clear();
        self.pool_slots.clear();
        self.texture_limit = None;
        self.desc_epoch = 0;
        self.sampler_epoch = 0;
        self.samplers.clear();
        self.offline_replay = false;
    }

    /// Copies what the encode of `frame` reads into a new [`Snapshot`].
    pub fn capture(
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        table: &ResourceTable,
        descriptors: &Descriptors,
        pool_ids: &[u32],
        samplers_done: u64,
    ) -> Self {
        let mut s = Self::default();
        s.capture_into(
            frame,
            plan,
            detail,
            table,
            descriptors,
            pool_ids,
            samplers_done,
        );
        s
    }

    /// Clears `self` and populates it with what the encode of `frame` reads, reusing existing map/vec capacities.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_into(
        &mut self,
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        table: &ResourceTable,
        descriptors: &Descriptors,
        pool_ids: &[u32],
        samplers_done: u64,
    ) {
        self.clear();
        let scratch = &mut self.scratch;
        scratch.seen_unresolved.clear();
        scratch.epoch = scratch.epoch.wrapping_add(1);
        if scratch.epoch == 0 {
            scratch.seen_tex.fill((0, 0));
            scratch.quick.fill((0, 0));
            scratch.seen_draws.fill((0, 0));
            scratch.epoch = 1;
        }
        let epoch = scratch.epoch;
        let seen_tex = &mut *scratch.seen_tex;
        let quick = &mut *scratch.quick;
        let seen_draws = &mut *scratch.seen_draws;
        let seen_unresolved = &mut scratch.seen_unresolved;

        let records = &mut self.records;
        records.reserve(512usize.saturating_sub(records.len()));
        let mut keep = |records: &mut crate::fastmap::FastMap<TexId, TextureRecord>, id: TexId| {
            let slot = ((id.0.wrapping_mul(0x9e37_79b9)) >> 21) as usize;
            if seen_tex[slot] == (id.0, epoch) {
                return;
            }
            seen_tex[slot] = (id.0, epoch);
            if let std::collections::hash_map::Entry::Vacant(e) = records.entry(id)
                && let Ok(r) = table.get(id)
            {
                e.insert(*r);
            }
        };
        for a in &plan.attachments {
            keep(records, a.tex);
        }
        let has_plan = !plan.passes.is_empty();
        if has_plan {
            for &id in plan.all_reads().iter().chain(plan.all_writes()) {
                keep(records, id);
            }
        }
        let mut last_reads: Option<nxkit_nvn::frame::Span> = None;
        for c in &frame.cmds {
            match *c {
                nxkit_nvn::frame::Cmd::Draw { reads, .. } if !has_plan && reads.len > 0 => {
                    if Some(reads) != last_reads {
                        last_reads = Some(reads);
                        for &id in frame.list(reads) {
                            keep(records, id);
                        }
                    }
                }
                nxkit_nvn::frame::Cmd::Dispatch { reads, writes } if !has_plan => {
                    for &id in frame.list(reads).iter().chain(frame.list(writes)) {
                        keep(records, id);
                    }
                }
                nxkit_nvn::frame::Cmd::Copy { src, dst } => {
                    for id in src.into_iter().chain(dst) {
                        keep(records, id);
                    }
                }
                nxkit_nvn::frame::Cmd::Downsample { src, dst } => {
                    keep(records, src);
                    keep(records, dst);
                }
                nxkit_nvn::frame::Cmd::Present(id) | nxkit_nvn::frame::Cmd::CpuRead(id) => {
                    keep(records, id);
                }
                _ => {}
            }
        }
        let handles = &mut self.handles;
        handles.reserve(512usize.saturating_sub(handles.len()));
        let image_only = &mut self.image_only;
        let unresolved_tex_handles = &mut self.unresolved_tex_handles;
        let mut note_tex_handle = |handle: u64| {
            if handle == 0 {
                return;
            }
            let slot = ((handle.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 52) as usize;
            if quick[slot] == (handle, epoch) {
                return;
            }
            quick[slot] = (handle, epoch);
            match handles.entry(handle) {
                std::collections::hash_map::Entry::Occupied(_) => {}
                std::collections::hash_map::Entry::Vacant(e) => {
                    if let Ok((slot, sampler)) = descriptors.resolve(handle) {
                        keep(records, slot.texture);
                        e.insert((*slot, sampler.copied()));
                    } else if seen_unresolved.insert(handle) {
                        unresolved_tex_handles.push(handle);
                    }
                }
            }
        };
        if let Some((of_draws, of_dispatches)) = detail.tex_handles() {
            // The walker collected the handles of the draws and of the dispatches in the order of first use. The order
            // is that of the scan below, so the maps get the same entries in the same order.
            for &handle in of_draws.iter().chain(of_dispatches) {
                note_tex_handle(handle);
            }
        } else {
            let mut prev_ptr = 0usize;
            for d in &detail.draws {
                let ptr = std::sync::Arc::as_ptr(d) as usize;
                if ptr == prev_ptr || d.textures.is_empty() {
                    continue;
                }
                prev_ptr = ptr;
                let dslot = ((ptr as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize;
                if seen_draws[dslot] == (ptr, epoch) {
                    continue;
                }
                seen_draws[dslot] = (ptr, epoch);
                for t in &d.textures {
                    note_tex_handle(t.handle);
                }
            }
            for d in &detail.dispatches {
                for t in &d.textures {
                    note_tex_handle(t.handle);
                }
            }
        }
        for d in &detail.dispatches {
            for t in &d.images {
                let handle = t.handle;
                if handle == 0 {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(e) = handles.entry(handle)
                    && let Ok((slot, sampler)) = descriptors.resolve(handle)
                {
                    keep(records, slot.texture);
                    e.insert((*slot, sampler.copied()));
                    image_only.insert(handle);
                }
            }
        }
        self.pool_slots
            .reserve(pool_ids.len().saturating_sub(self.pool_slots.len()));
        for &id in pool_ids {
            if let Ok(slot) = descriptors.texture(id) {
                keep(records, slot.texture);
                self.pool_slots.insert(id, *slot);
            }
        }
        self.has_tex_index = true;
        self.pool_ids.extend_from_slice(pool_ids);
        self.texture_limit = descriptors.texture_limit();
        self.desc_epoch = descriptors.epoch();
        self.sampler_epoch = descriptors.sampler_epoch();
        if samplers_done == u64::MAX || self.sampler_epoch > samplers_done {
            self.samplers
                .extend(descriptors.samplers().map(|(i, t)| (i, *t)));
        }
    }

    /// Reconstructs a [`Snapshot`] from serialized frame-dump parts.
    pub(crate) fn from_parts(
        records: crate::fastmap::FastMap<TexId, TextureRecord>,
        handles: crate::fastmap::FastMap<u64, (TextureSlot, Option<Tsc>)>,
        pool_ids: Vec<u32>,
        pool_slots: crate::fastmap::FastMap<u32, TextureSlot>,
        texture_limit: Option<u32>,
        sampler_epoch: u64,
        samplers: Vec<(u32, Tsc)>,
    ) -> Self {
        Self {
            records,
            handles,
            has_tex_index: false,
            image_only: Default::default(),
            unresolved_tex_handles: Vec::new(),
            pool_ids,
            pool_slots,
            texture_limit,
            desc_epoch: 0,
            sampler_epoch,
            samplers,
            offline_replay: true,
            scratch: SnapshotScratch::default(),
        }
    }

    /// Captures a standalone [`Snapshot`] from any [`EncodeView`] (live table or another snapshot) for dumping.
    pub(crate) fn from_encode_view(
        frame: &Frame,
        plan: &PassPlan,
        detail: &FrameDetail,
        view: &dyn EncodeView,
        pool_ids: &[u32],
        samplers: Vec<(u32, Tsc)>,
    ) -> Self {
        let mut records = crate::fastmap::FastMap::default();
        let mut keep = |id: TexId| {
            if let Ok(r) = view.record(id) {
                records.insert(id, *r);
            }
        };
        for id in collect_uses(frame, plan, &detail.copies).into_keys() {
            keep(id);
        }
        let mut handles = crate::fastmap::FastMap::default();
        let wanted = detail
            .draws
            .iter()
            .flat_map(|d| d.textures.iter().chain(d.images.iter()))
            .chain(
                detail
                    .dispatches
                    .iter()
                    .flat_map(|d| d.textures.iter().chain(d.images.iter())),
            )
            .map(|t| t.handle)
            .filter(|&h| h != 0);
        for handle in wanted {
            if handles.contains_key(&handle) {
                continue;
            }
            if let Ok((slot, sampler)) = view.resolve(handle) {
                keep(slot.texture);
                handles.insert(handle, (*slot, sampler.copied()));
            }
        }
        let mut pool_slots = crate::fastmap::FastMap::default();
        for &id in pool_ids {
            if let Ok(slot) = view.texture_slot(id) {
                keep(slot.texture);
                pool_slots.insert(id, *slot);
            }
        }
        let samplers_out = if samplers.is_empty() {
            view.samplers()
        } else {
            samplers
        };
        Self {
            records,
            handles,
            has_tex_index: false,
            image_only: Default::default(),
            unresolved_tex_handles: Vec::new(),
            pool_ids: pool_ids.to_vec(),
            pool_slots,
            texture_limit: view.texture_limit(),
            desc_epoch: view.desc_epoch(),
            sampler_epoch: view.sampler_epoch(),
            samplers: samplers_out,
            offline_replay: false,
            scratch: SnapshotScratch::default(),
        }
    }

    pub(crate) fn records(&self) -> &crate::fastmap::FastMap<TexId, TextureRecord> {
        &self.records
    }

    /// Indexes texture-bind vs image-only handles and assigns a non-zero immutable `desc_epoch` for decoded snapshots.
    pub(crate) fn index_tex_handles(&mut self, detail: &FrameDetail) {
        let mut h = ((self.handles.len() as u64) << 32)
            ^ ((self.records.len() as u64) << 16)
            ^ ((self.pool_slots.len() as u64) << 8)
            ^ (detail.draws.len() as u64);
        for (&handle, (slot, _)) in &self.handles {
            let x = (handle ^ u64::from(slot.texture.0).rotate_left(17))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= x ^ (x >> 30);
        }
        self.desc_epoch = h | 1;
        let mut tex_handles: crate::fastmap::FastSet<u64> = Default::default();
        let mut img_handles: crate::fastmap::FastSet<u64> = Default::default();
        for d in &detail.draws {
            for t in &d.textures {
                if t.handle != 0 {
                    tex_handles.insert(t.handle);
                }
            }
            for t in &d.images {
                if t.handle != 0 {
                    img_handles.insert(t.handle);
                }
            }
        }
        for d in &detail.dispatches {
            for t in &d.textures {
                if t.handle != 0 {
                    tex_handles.insert(t.handle);
                }
            }
            for t in &d.images {
                if t.handle != 0 {
                    img_handles.insert(t.handle);
                }
            }
        }
        self.image_only.clear();
        for &h in self.handles.keys() {
            if img_handles.contains(&h) && !tex_handles.contains(&h) {
                self.image_only.insert(h);
            }
        }
        self.unresolved_tex_handles.clear();
        for &h in &tex_handles {
            if !self.handles.contains_key(&h) {
                self.unresolved_tex_handles.push(h);
            }
        }
        self.has_tex_index = true;
    }

    pub(crate) fn handles(&self) -> &crate::fastmap::FastMap<u64, (TextureSlot, Option<Tsc>)> {
        &self.handles
    }

    pub(crate) fn pool_slots(&self) -> &crate::fastmap::FastMap<u32, TextureSlot> {
        &self.pool_slots
    }

    pub(crate) fn samplers_slice(&self) -> &[(u32, Tsc)] {
        &self.samplers
    }
}

impl EncodeView for Snapshot {
    fn record(&self, id: TexId) -> Result<&TextureRecord> {
        self.records.get(&id).ok_or(NvnError::UnknownTexture(id.0))
    }

    fn resolve(&self, handle: u64) -> Result<(&TextureSlot, Option<&Tsc>)> {
        self.handles
            .get(&handle)
            .map(|(slot, sampler)| (slot, sampler.as_ref()))
            .ok_or(NvnError::UnknownDescriptor(
                (handle & u64::from(MAX_TEXTURE_ID)) as u32,
            ))
    }

    fn texture_slot(&self, id: u32) -> Result<&TextureSlot> {
        self.pool_slots
            .get(&id)
            .ok_or(NvnError::UnknownDescriptor(id))
    }

    fn texture_limit(&self) -> Option<u32> {
        self.texture_limit
    }

    fn sampler_epoch(&self) -> u64 {
        self.sampler_epoch
    }

    fn desc_epoch(&self) -> u64 {
        self.desc_epoch
    }

    fn samplers(&self) -> Vec<(u32, Tsc)> {
        self.samplers.clone()
    }

    fn pool_ids(&self) -> Option<&[u32]> {
        Some(&self.pool_ids)
    }

    fn for_each_tex_handle<'a>(
        &'a self,
        f: &mut dyn FnMut(u64, Option<(&'a TextureSlot, Option<&'a Tsc>)>),
    ) -> bool {
        if !self.has_tex_index {
            return false;
        }
        for (&h, (slot, tsc)) in &self.handles {
            if self.image_only.is_empty() || !self.image_only.contains(&h) {
                f(h, Some((slot, tsc.as_ref())));
            }
        }
        for &h in &self.unresolved_tex_handles {
            f(h, None);
        }
        true
    }

    fn is_replay(&self) -> bool {
        self.offline_replay
    }
}

#[cfg(test)]
#[path = "snapshot_tests.rs"]
mod tests;
