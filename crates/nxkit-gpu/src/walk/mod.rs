//! The walk of the recordings that a game submits, for the detail that the frame does not carry.
//!
//! The front end of NVN reads a recording into a `Frame`, which holds only what the pass analysis needs. The encoder
//! also needs what each draw binds. The walker reads the same recordings a second time and follows the bind records
//! (programs, buffers, vertex layout, state objects, viewport) to fill a [`FrameDetail`].
//!
//! The ordinals agree with the decoder of the front end. Each `Draw`, each `Dispatch`, each clear of a colour slot
//! below 8 and each depth stencil clear gives one entry, in submit order. Each command that the decoder turns into
//! `Cmd::Copy` or `Cmd::Downsample` gives one copy entry, whatever it copies (see `copy_detail`). A call record plays its recording with the
//! state of the caller, and what the callee sets stays set. The state of a queue stays across submits.
//!
//! A walk runs when the queue submits, because the game may write the command memory again after the submit.
//!
//! A game replays the recordings of its models in every frame, so a call to a recording that the walker saw before can
//! play a template of its earlier walk (see `cache`). The templates are off by default: in Breath of the Wild the
//! recordings with draws never repeat a state within a frame, and the walk was 5.4 ms a frame without templates against
//! 9 ms with them. `NXKIT_WALK_CACHE=1` turns them on and `NXKIT_VERIFY_CACHE=1` walks every recording a second time
//! without them and compares.

mod banks;
mod cache;
mod empty;
mod ext;
mod feedback;
mod objects;
mod origin;
mod prewalk;
mod prof;
mod programs;

use std::path::PathBuf;
use std::sync::Arc;

use nxkit_metal::AddressMap;
use nxkit_nvn::backend::StageKey;
use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::mem::GuestMem;
use nxkit_nvn::record::{NO_HANDLE, Record, deferred_handle};

use crate::detail::{
    ClearDetail, CopyDetail, DispatchDetail, FrameDetail, SEPARATE_TEXTURE_SLOT0, SamplerBind,
    Stage, TextureBind, UboDetail,
};
use crate::fastmap::FastMap;
use objects::{Blends, Raster, StencilValues};
use programs::Programs;

use banks::{
    images, images_into, samplers, samplers_into, sbufs, sbufs_into, texture_count, textures,
    textures_into,
};
pub(crate) use cache::Invalidations;
pub(crate) use empty::empty_draw;

const MAX_CALL_DEPTH: u32 = 8;
const MAX_RECORDS: u32 = 1 << 20;
const MAX_COLOR: u8 = 8;
const TEXTURE_SLOTS: usize = 128;
/// The separate texture and sampler slots of the four banks.
const SEPARATE_SLOTS: usize = 4 * nxkit_nvn::ext::SEPARATE_SLOTS as usize;
const STREAMS: usize = 16;
const ATTRIBUTES: usize = 32;
const UBOS: usize = 16;
/// The buffer banks: vertex, fragment, compute, task, mesh and geometry.
const BANKS: usize = 6;
/// The buffer bank of the geometry stage: a geometry shader that the host runs as a kernel for a transform feedback
/// capture reads its uniform buffers from there.
const GEOMETRY_BANK: usize = 5;
/// The stage index of `NVNshaderStage` for compute.
const COMPUTE: usize = 5;
/// The program slots and buffer banks of the NVN2 task and mesh stages. The recorder puts the task and mesh stages
/// (6 and 7) into the slots of the tessellation stages (3 and 4).
const TASK: usize = 3;
const MESH: usize = 4;
/// The texture bank that the task and mesh stages share with the other stages that are not vertex, fragment or
/// compute.
const MESH_TEXTURES: usize = 3;

static NEXT_TEX_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub(super) fn next_tex_gen() -> u64 {
    let mut g = NEXT_TEX_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if g == 0 {
        g = NEXT_TEX_GEN
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .max(1);
    }
    g
}

/// Generation stamp for vertex/fragment texture bindings on a queue state, ignored in state equality checks.
#[derive(Clone, Copy, Debug)]
pub(super) struct TexGen(pub(super) u64);

impl Default for TexGen {
    fn default() -> Self {
        Self(next_tex_gen())
    }
}

impl PartialEq for TexGen {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The state of one queue between its draws.
#[derive(Clone, PartialEq)]
pub(super) struct State {
    tex_gen: TexGen,
    program: [u64; 6],
    vertex_buffer: [(u64, u64); STREAMS],
    ubo: [[(u64, u32); UBOS]; BANKS],
    sbuf: [[(u64, u32); UBOS]; BANKS],
    attribute: [Option<(u32, u32, u32)>; ATTRIBUTES],
    stream: [(u32, u32); STREAMS],
    blends: Blends,
    masks: [u8; 8],
    depth_stencil: [u32; 2],
    stencil: StencilValues,
    raster: Raster,
    viewport: [f32; 4],
    viewport_swizzle: [u32; 4],
    /// The device origin at submit and the queue origin captured at queue creation.
    origins: [bool; 2],
    depth_range: [f32; 2],
    scissor: Option<[u32; 4]>,
    blend_color: [f32; 4],
    texture: [u64; TEXTURE_SLOTS],
    /// The separate texture handles by slot, `bank * 128 + index` (`nxkit_nvn::ext::SEPARATE_SLOTS`).
    separate_texture: [u64; SEPARATE_SLOTS],
    /// The separate sampler ids by slot, in the layout of `separate_texture`. 0 is none.
    separate_sampler: [u32; SEPARATE_SLOTS],
    /// The image handles by slot, in the bank layout of `texture`.
    image: [u64; TEXTURE_SLOTS],
    /// `SetCopyRowStride` and `SetCopyImageStride` of the command buffer. 0 is tightly packed.
    copy_strides: [u64; 2],
    /// The push constants of the graphics and the compute stages (bank 24, 0x100 bytes each), shared until changed.
    push: [Option<std::sync::Arc<[u8]>>; 2],
    occ: banks::Occ,
}

impl Default for State {
    fn default() -> Self {
        Self {
            tex_gen: TexGen::default(),
            program: [0; 6],
            vertex_buffer: [(0, 0); STREAMS],
            ubo: [[(0, 0); UBOS]; BANKS],
            sbuf: [[(0, 0); UBOS]; BANKS],
            attribute: [None; ATTRIBUTES],
            stream: [(0, 0); STREAMS],
            blends: Blends::default(),
            masks: [0xf; 8],
            depth_stencil: [0b10, 0],
            stencil: StencilValues::default(),
            raster: Raster::default(),
            viewport: [0.0; 4],
            viewport_swizzle: origin::IDENTITY,
            origins: [true; 2],
            depth_range: [0.0, 1.0],
            scissor: None,
            blend_color: [0.0; 4],
            texture: [NO_HANDLE; TEXTURE_SLOTS],
            separate_texture: [NO_HANDLE; SEPARATE_SLOTS],
            separate_sampler: [0; SEPARATE_SLOTS],
            image: [NO_HANDLE; TEXTURE_SLOTS],
            copy_strides: [0; 2],
            push: [None, None],
            occ: banks::Occ::default(),
        }
    }
}

/// Queue state paired with a monotonic generation stamp incremented on every mutation.
#[derive(Clone, PartialEq)]
pub(super) struct QueueState {
    pub(super) state: Box<State>,
    pub(super) state_gen: u64,
}

impl QueueState {
    fn boxed_default() -> Self {
        Self {
            state: Box::new(State::default()),
            state_gen: 0,
        }
    }
}

/// What the walker did since the last [`Walker::take_counters`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WalkCounters {
    /// `submit` calls.
    pub(crate) submits: u32,
    /// Recordings handed to `submit`.
    pub(crate) recordings: u32,
    /// Records read, calls included.
    pub(crate) records: u64,
    /// Draws and dispatches that the walk produced.
    pub(crate) draws: u32,
    pub(crate) dispatches: u32,
    /// Nanoseconds that `submit` took.
    pub(crate) ns: u64,
    /// Nested recordings that a template played instead of a walk.
    pub(crate) walk_hits: u32,
    /// Nested recordings that were walked, and gave a template unless they were cut by a limit.
    pub(crate) walk_misses: u32,
    /// Draws that came from a template, without a walk.
    pub(crate) draws_from_template: u32,
    /// Handles whose templates were dropped because the game wrote their memory.
    pub(crate) invalidations: u32,
    /// Templates dropped because a handle had too many.
    pub(crate) evictions: u32,
    /// Nested recordings walked without a template because their handle is cold (see `Cache::cold`).
    pub(crate) cold_walks: u32,
    /// Walks whose template result differed from the uncached walk (only with the verification on).
    pub(crate) verify_mismatches: u32,
}

/// A uniform buffer range: its GPU address and size.
type SnapKey = (u64, u32);

/// Speculative prewalk outcomes since the last frame flush, reported under `NXKIT_DIAG=hitch`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PreWalkStats {
    pub(super) hits: u32,
    pub(super) misses: u32,
    pub(super) miss_empty: u32,
    pub(super) miss_key: u32,
    pub(super) miss_state: u32,
    pub(super) aborts: u32,
    pub(super) invalidations: u32,
    pub(super) apply_ns: u64,
}

/// Reads recordings into the detail of the frame that is being built.
pub(crate) struct Walker {
    counters: WalkCounters,
    programs: Programs,
    queues: FastMap<u64, QueueState>,
    /// Strictly monotonic counter (`0` reserved for untouched `State::default()`).
    next_state_gen: u64,
    /// The device origin that the submit being walked captured when the game made it. Its draws take it.
    origin_lower_left: bool,
    out: FrameDetail,
    map: AddressMap,
    /// The GPU ranges that `UpdateUniformBuffer` wrote. A draw that binds an overlapping range gets a snapshot.
    updated: Vec<(u64, u64)>,
    /// The last snapshot of each uniform buffer range. An update that overlaps a range drops its snapshot.
    snaps: std::cell::RefCell<FastMap<SnapKey, Option<Arc<[u8]>>>>,
    /// The buffers of snapshots by size, oldest first, kept for reuse (`Walker::snap_buffer`).
    snap_pool: std::cell::RefCell<FastMap<u32, std::collections::VecDeque<Arc<[u8]>>>>,
    /// The newest snapshot of each range in the frame. A range with the same bytes again shares its buffer.
    frame_snaps: std::cell::RefCell<FastMap<SnapKey, Arc<[u8]>>>,
    /// The bytes of a range that is compared with an earlier copy. It keeps its capacity.
    snap_tmp: std::cell::RefCell<Vec<u8>>,
    prof: prof::Prof,
    /// The bytes of the uniform update that is being written. It keeps its capacity between updates.
    update_bytes: Vec<u8>,
    cache: cache::Cache,
    track: cache::Track,
    invalidations: Arc<Invalidations>,
    scratch_ranges: Vec<(u64, u64)>,
    /// Whether nested recordings play from templates. `NXKIT_WALK_CACHE=1` turns it on.
    cache_on: bool,
    /// Walks each recording again without the cache and compares (`NXKIT_VERIFY_CACHE=1`, and always in tests).
    verify: bool,
    /// Set during the uncached walk of the verification.
    bypass: bool,
    /// The old bytes of the guest memory that `write_update` replaced, while the verification runs.
    undo: Option<Vec<(u64, Vec<u8>)>>,
    /// The place at which the walk stops (`Walker::submit_range`): the call records from the top level inwards, then
    /// the record.
    stop: Option<Vec<u64>>,
    /// The place of the record that the walk reads, while `stop` is set.
    at: Vec<u64>,
    /// The walk reached `stop`: every level returns.
    stopped: bool,
    /// The ranges that transform feedback writes (`feedback`).
    feedback: feedback::FeedbackRanges,
    /// Monotonic counter incremented on program bind/release (`updated_epoch` for guest writes via [`Self::write_update`]).
    prog_epoch: u64,
    updated_epoch: u64,
    prewalking: bool,
    prewalk_aborted: bool,
    /// Set during [`Walker::prewalk`] when a bound UBO overlaps `self.updated` and needs snapshot refresh on apply.
    prewalk_needs_snaps: std::cell::Cell<bool>,
    /// Merged recording address ranges `(start, end)` read during the current [`Walker::prewalk`].
    prewalk_spans: Vec<(u64, u64)>,
    /// Deferred `UpdateUniform` records captured during the current [`Walker::prewalk`] without writing guest memory.
    prewalk_updates: Vec<prewalk::PreUpdate>,
    /// Distinct non-overlapping UBO `(address, size)` pairs seen during the current [`Walker::prewalk`].
    prewalk_ubos: std::cell::RefCell<Vec<SnapKey>>,
    /// Cached speculative walk per held queue, consumed by [`Walker::submit`] if all preconditions match.
    prewalked: FastMap<u64, prewalk::PreWalked>,
    /// Cached speculative piece walks per held queue, consumed by [`Walker::submit_range`] in order.
    prewalked_pieces: FastMap<u64, std::collections::VecDeque<prewalk::PrePiece>>,
    /// Cached speculative sequence of mixed submit/piece ops per held queue (`Walker::prewalk_ops`).
    prewalked_ops: FastMap<u64, std::collections::VecDeque<prewalk::PreOpEntry>>,
    /// Consumed prewalk allocations retired off `rt-release` and freed on background `prewalk` calls.
    retired_prewalks: Vec<prewalk::RetiredPrewalk>,
    pw_stats: PreWalkStats,
    has_snapshots: std::cell::Cell<bool>,
}

impl Walker {
    pub(crate) fn new(shader_dir: PathBuf, map: AddressMap) -> Self {
        Self {
            counters: WalkCounters::default(),
            programs: Programs::new(shader_dir),
            queues: FastMap::default(),
            next_state_gen: 1,
            origin_lower_left: true,
            out: FrameDetail::default(),
            map,
            updated: Vec::new(),
            snaps: std::cell::RefCell::new(FastMap::default()),
            snap_pool: std::cell::RefCell::new(FastMap::default()),
            frame_snaps: std::cell::RefCell::new(FastMap::default()),
            snap_tmp: std::cell::RefCell::new(Vec::new()),
            prof: prof::Prof::new(),
            update_bytes: Vec::new(),
            cache: cache::Cache::default(),
            track: cache::Track::new(),
            invalidations: Arc::new(Invalidations::default()),
            scratch_ranges: Vec::new(),
            cache_on: cfg!(test) || crate::settings::env().walk_cache,
            verify: cfg!(test) || crate::settings::env().verify_cache,
            bypass: false,
            undo: None,
            stop: None,
            at: Vec::new(),
            stopped: false,
            feedback: feedback::FeedbackRanges::default(),
            prog_epoch: 0,
            updated_epoch: 0,
            prewalking: false,
            prewalk_aborted: false,
            prewalk_needs_snaps: std::cell::Cell::new(false),
            prewalk_spans: Vec::new(),
            prewalk_updates: Vec::new(),
            prewalk_ubos: std::cell::RefCell::new(Vec::new()),
            prewalked: FastMap::default(),
            prewalked_pieces: FastMap::default(),
            prewalked_ops: FastMap::default(),
            retired_prewalks: Vec::new(),
            pw_stats: PreWalkStats::default(),
            has_snapshots: std::cell::Cell::new(false),
        }
    }

    /// True when `queue` currently holds at least one non-empty speculative prewalk entry.
    pub(crate) fn has_prewalk(&self, queue: u64) -> bool {
        self.prewalked_ops.get(&queue).is_some_and(|q| !q.is_empty())
            || self.prewalked.contains_key(&queue)
            || self.prewalked_pieces.get(&queue).is_some_and(|q| !q.is_empty())
    }

    #[cfg(test)]
    pub(crate) fn has_prewalked(&self, queue: u64) -> bool {
        self.prewalked.contains_key(&queue)
            || self.prewalked_pieces.contains_key(&queue)
            || self.prewalked_ops.contains_key(&queue)
    }

    pub(crate) fn program_set(&mut self, program: u64, keys: &[StageKey]) {
        self.prog_epoch = self.prog_epoch.wrapping_add(1);
        self.prewalked.clear();
        self.prewalked_pieces.clear();
        self.prewalked_ops.clear();
        self.programs.set(program, keys);
    }

    pub(crate) fn program_released(&mut self, program: u64) {
        self.prog_epoch = self.prog_epoch.wrapping_add(1);
        self.prewalked.clear();
        self.prewalked_pieces.clear();
        self.prewalked_ops.clear();
        self.programs.release(program);
    }

    /// Sets the device origin for the next walks without changing the origin captured by a queue. The backend sets
    /// the one its submit captured.
    pub(crate) fn device_origin(&mut self, lower_left: bool) {
        self.origin_lower_left = lower_left;
    }

    fn alloc_state_gen(&mut self) -> u64 {
        let g = self.next_state_gen;
        self.next_state_gen = self.next_state_gen.wrapping_add(1).max(1);
        if g == u64::MAX {
            self.next_state_gen = 2;
            1
        } else {
            g
        }
    }

    /// The device and queue origins that the last walk of `queue` used.
    #[cfg(test)]
    pub(crate) fn origins(&self, queue: u64) -> Option<[bool; 2]> {
        self.queues.get(&queue).map(|qs| qs.state.origins)
    }

    /// Sets the origin captured when this queue was initialized.
    pub(crate) fn queue_origin(&mut self, queue: u64, lower_left: bool) {
        if let Some(cur) = self.queues.get(&queue) {
            if cur.state.origins[1] != lower_left {
                let state_gen = self.alloc_state_gen();
                let qs = self.queues.get_mut(&queue).expect("checked");
                qs.state.origins[1] = lower_left;
                qs.state_gen = state_gen;
            }
        } else {
            let state_gen = if lower_left {
                0
            } else {
                self.alloc_state_gen()
            };
            let mut state = Box::new(State::default());
            state.origins[1] = lower_left;
            self.queues.insert(queue, QueueState { state, state_gen });
        }
    }

    /// Walks `handles` on `queue`.
    pub(crate) fn submit<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        handles: &[CommandHandle],
    ) {
        let started = std::time::Instant::now();
        self.drain_invalidations();
        self.feedback.tick();
        if self.apply_prewalked(mem, queue, handles, started) {
            return;
        }
        let records = self.counters.records;
        let (draws, dispatches) = (self.out.draws.len(), self.out.dispatches.len());
        // CPU writes between submits do not have UpdateUniform records to invalidate cached snapshots.
        self.snaps.get_mut().clear();
        let mut qs = self
            .queues
            .remove(&queue)
            .unwrap_or_else(QueueState::boxed_default);
        qs.state.origins[0] = self.origin_lower_left;
        for h in handles {
            // The copy strides belong to one command buffer and start again at zero in each recording.
            qs.state.copy_strides = [0; 2];
            self.walk_top(mem, &mut qs.state, h.0);
        }
        qs.state_gen = self.alloc_state_gen();
        self.queues.insert(queue, qs);
        let c = &mut self.counters;
        c.submits += 1;
        c.recordings += handles.len() as u32;
        c.draws += (self.out.draws.len() - draws) as u32;
        c.dispatches += (self.out.dispatches.len() - dispatches) as u32;
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        c.ns += ns;
        if self.prof.on() {
            let (records, draws, dispatches) = (
                c.records - records,
                self.out.draws.len() - draws,
                self.out.dispatches.len() - dispatches,
            );
            self.prof.report(records, draws, dispatches, ns);
        }
    }

    /// Walks the records of the recording at `handle` on `queue` from the place `start` up to the place `stop` (the
    /// end when None). A place is the call records that lead to a record, from the top level inwards, and last the
    /// record (`nxkit_nvn::decode::queue_marks_at`). The queue gate runs a submit in such parts when a wait inside it
    /// holds the rest: the state of the queue goes on from part to part. Nested calls that do not contain `stop` use
    /// the template cache.
    pub(crate) fn submit_range<M: GuestMem>(
        &mut self,
        mem: &mut M,
        queue: u64,
        handle: u64,
        start: &[u64],
        stop: Option<Vec<u64>>,
    ) {
        let started = std::time::Instant::now();
        self.drain_invalidations();
        if self.apply_prewalked_piece(mem, queue, handle, start, stop.as_deref(), started) {
            return;
        }
        let (draws, dispatches) = (self.out.draws.len(), self.out.dispatches.len());
        self.snaps.get_mut().clear();
        let mut qs = self
            .queues
            .remove(&queue)
            .unwrap_or_else(QueueState::boxed_default);
        qs.state.origins[0] = self.origin_lower_left;
        let whole = start == [handle];
        if whole {
            qs.state.copy_strides = [0; 2];
        }
        self.stop = stop;
        self.at.clear();
        self.stopped = false;
        self.track.reset();
        self.resume(mem, &mut qs.state, start, 0);
        self.stop = None;
        self.stopped = false;
        qs.state_gen = self.alloc_state_gen();
        self.queues.insert(queue, qs);
        let c = &mut self.counters;
        c.submits += 1;
        c.recordings += u32::from(whole);
        c.draws += (self.out.draws.len() - draws) as u32;
        c.dispatches += (self.out.dispatches.len() - dispatches) as u32;
    }

    /// Walks from the place `path` at `depth`: into the call that `path[depth]` names, then on behind it.
    fn resume<M: GuestMem>(&mut self, mem: &mut M, st: &mut State, path: &[u64], depth: u32) {
        let d = depth as usize;
        let Some(&pos) = path.get(d) else {
            return;
        };
        if d + 1 == path.len() {
            self.walk_records(mem, st, pos, depth);
            return;
        }
        let Ok((Record::Call(_), size)) = Record::read(&*mem, pos) else {
            return;
        };
        self.at.truncate(d);
        self.at.push(pos);
        self.resume(mem, st, path, depth + 1);
        if self.stopped {
            return;
        }
        self.walk_records(mem, st, pos + u64::from(size), depth);
    }

    /// The counters since the last call.
    pub(crate) fn take_counters(&mut self) -> WalkCounters {
        let mut c = std::mem::take(&mut self.counters);
        c.invalidations = std::mem::take(&mut self.cache.invalidations);
        c.evictions = std::mem::take(&mut self.cache.evictions);
        c
    }

    /// The detail of the commands since the last call. The walker starts the next frame empty.
    pub(crate) fn take(&mut self) -> FrameDetail {
        self.frame_snaps.get_mut().clear();
        self.prewalked.clear();
        self.prewalked_pieces.clear();
        self.prewalked_ops.clear();
        let s = std::mem::take(&mut self.pw_stats);
        if crate::diag("hitch") && (s.hits + s.misses + s.aborts + s.invalidations) > 0 {
            eprintln!(
                "DIAG hitch prewalk: hits {} misses {} (empty {}, key {}, state {}) aborts {} inval {} apply {:.2} ms",
                s.hits,
                s.misses,
                s.miss_empty,
                s.miss_key,
                s.miss_state,
                s.aborts,
                s.invalidations,
                s.apply_ns as f64 / 1e6,
            );
        }
        if self.retired_prewalks.len() >= 64 {
            self.retired_prewalks.clear();
        }
        let mut out = std::mem::take(&mut self.out);
        out.has_snapshots = self.has_snapshots.replace(false);
        out.mark_known_if_empty();
        out
    }

    /// Walks the recording at `handle`. A call record plays the recording of its callee, from a template when one fits.
    fn run<M: GuestMem>(&mut self, mem: &mut M, st: &mut State, handle: u64, depth: u32) {
        if depth > MAX_CALL_DEPTH {
            self.track.truncated();
        } else if depth == 0 {
            self.walk_records(mem, st, handle, depth);
        } else {
            self.run_nested(mem, st, handle, depth);
        }
    }

    /// Reads the records from `handle` to the end, and follows jumps and calls.
    fn walk_records<M: GuestMem>(&mut self, mem: &mut M, st: &mut State, handle: u64, depth: u32) {
        let mut reader = nxkit_nvn::record::RecordChunk::new();
        let mut pos = handle;
        for _ in 0..MAX_RECORDS {
            if self.prewalking && self.prewalk_aborted {
                return;
            }
            if let Some(stop) = &self.stop {
                let d = depth as usize;
                self.at.truncate(d);
                self.at.push(pos);
                if *stop == self.at {
                    self.stopped = true;
                    return;
                }
            }
            let t = self.prof.start();
            let read = reader.read(&*mem, pos);
            self.prof.lap(&self.prof.read_ns, t);
            let Ok((rec, size)) = read else {
                self.track.span(pos, pos + 8);
                self.note_prewalk_span(pos, pos + 8);
                return;
            };
            let end = pos + u64::from(size);
            self.track.span(pos, end);
            self.note_prewalk_span(pos, end);
            self.counters.records += 1;
            match rec {
                Record::End => return,
                Record::Jump(to) => {
                    pos = to;
                    continue;
                }
                Record::Call(h) => {
                    self.run(mem, st, h, depth + 1);
                    reader.invalidate();
                    if self.stopped || (self.prewalking && self.prewalk_aborted) {
                        return;
                    }
                }
                Record::Ext(x) => {
                    let t = self.prof.start();
                    self.ext(mem, st, &x);
                    self.prof.lap(&self.prof.apply_ns, t);
                    if x.code == nxkit_nvn::ext::ExtCode::UpdateUniform {
                        reader.invalidate();
                    }
                    if self.prewalking && self.prewalk_aborted {
                        return;
                    }
                }
                other => {
                    let t = self.prof.start();
                    self.apply(mem, st, other);
                    self.prof.lap(&self.prof.apply_ns, t);
                }
            }
            pos += u64::from(size);
        }
        self.track.truncated();
    }

    fn apply<M: GuestMem>(&mut self, mem: &mut M, st: &mut State, rec: Record) {
        match rec {
            Record::ClearColor { slot } if slot < MAX_COLOR => {
                self.out.clears.push(ClearDetail::default())
            }
            Record::ClearDepthStencil { .. } => self.out.clears.push(ClearDetail {
                depth: 1.0,
                ..ClearDetail::default()
            }),
            Record::BindTexture { slot, handle } => {
                if usize::from(slot) < TEXTURE_SLOTS {
                    st.set_texture(usize::from(slot), handle);
                    self.track.texture_set(usize::from(slot));
                }
            }
            Record::BindImage { slot, handle } => {
                if usize::from(slot) < TEXTURE_SLOTS {
                    st.set_image(usize::from(slot), handle);
                }
                // The template cache does not follow image binds, so a recording that binds one is not a template.
                self.track.truncated();
            }
            Record::BindTexturesDeferred {
                first,
                count,
                src,
                tex_base,
                samp_base,
            } => {
                for k in 0..count {
                    let handle = deferred_handle(&*mem, src, k, tex_base, samp_base)
                        .map_or(0, |(_, _, h)| h);
                    let slot = usize::from(first) + usize::from(k);
                    if slot < TEXTURE_SLOTS {
                        st.set_texture(slot, handle);
                        let source = cache::Track::source(src, k, tex_base, samp_base, handle);
                        self.track.texture_deferred(slot, source);
                    }
                }
            }
            Record::Copy { .. } | Record::Downsample { .. } => {
                self.out.copies.push(CopyDetail::default())
            }
            Record::Draw => self.out.push_draw(Arc::new(empty_draw())),
            Record::Dispatch => {
                let d = self.dispatch(&*mem, st, ([0; 3], None));
                self.track
                    .patches_of(&d.textures, self.out.dispatches.len(), true);
                self.out.push_dispatch(d);
            }
            Record::Ext(x) => self.ext(mem, st, &x),
            _ => {}
        }
    }

    fn dispatch<M: GuestMem>(
        &mut self,
        mem: &M,
        st: &State,
        (groups, indirect): ([u32; 3], Option<u64>),
    ) -> DispatchDetail {
        self.track.program(COMPUTE, st.program[COMPUTE]);
        self.track.read(&cache::DISPATCH_READS);
        let program = self
            .programs
            .find(st.program[COMPUTE], programs::Kind::Compute)
            .map_or_else(String::new, |k| k.to_string());
        let images = images(st, 2, Stage::Compute);
        if !images.is_empty() {
            // Inherited images are not a template key.
            self.track.truncated();
        }
        DispatchDetail {
            program,
            push: st.push[1].clone(),
            groups,
            indirect,
            ubos: self.ubos(mem, st, 2, Stage::Compute),
            sbufs: sbufs(st, 2, Stage::Compute),
            textures: textures(st, 2, Stage::Compute),
            samplers: samplers(st, 2, Stage::Compute),
            images,
        }
    }
}
