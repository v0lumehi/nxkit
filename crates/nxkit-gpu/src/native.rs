//! Native replacement of a run of compute dispatches.
//!
//! Some games run a whole network as a chain of compute dispatches. A [`Replacement`] knows one such chain. It finds
//! the chain by the program keys of the frame's dispatches, says which bound weight buffers prove that it is the
//! network it knows, and builds a [`Plan`] of native passes. The plan holds buffers, kernels, grids and bindings. This
//! module checks the run, caches the verdict and the built plan, and encodes the plan in place of the run. If anything
//! does not match, the game's own dispatches run as they do without this module. The interface names no network.
//! `ndve` is the first user.
//!
//! The steps of a frame:
//!
//! 1. [`Native::prepare`] runs once per frame, before the passes are encoded. It looks for a run, reads the weight bytes
//!    from guest memory through the storage buffer bindings of the run's dispatches, and looks the verdict up. The cache
//!    key is the addresses and a hash of the bytes. Guest memory has no write counter, so every frame reads the bytes
//!    and hashes them. That costs a few dozen microseconds, and a changed weight blob never meets a stale plan. A new key
//!    builds the plan once: the buffers (with their packed weights), the pipelines and the barrier flags.
//! 2. `prepare` then resolves the game's textures from the bindings of the run, so nothing can fail later. The result is
//!    a [`Prepared`] that the passes read.
//! 3. The pass loop skips the dispatches of the run and calls [`encode`] at the last one. [`encode`] makes one compute
//!    pass with the plan's steps and a barrier between steps that depend on each other.
//!
//! `NXKIT_<NAME>=0` turns a network off (`NXKIT_NDVE`, `NXKIT_NDSR`). `NXKIT_DIAG=<name>` prints the capture list once per
//! distinct run. `NXKIT_<NAME>_COMPARE=1` runs the game's chain and the plan on a sampled frame and prints the difference.

mod ane;
mod ane_trace;
mod book;
mod build;
mod capture;
mod conv;
mod feed;
mod iface;
mod matching;
pub(crate) mod ndsr;
mod ndve;
mod offload;
mod print;
mod prof;
mod run;
mod slots;
mod trace;
mod util;

pub(crate) use book::book_writes;
use book::intermediates_read_later;
#[cfg(test)]
use build::{barrier_flags, written_resources};
use build::{build, used_resources, uses_resource};
use capture::capture;
pub(crate) use iface::{
    BlobSpec, Bound, ModelPackage, Offload, PictureSpec, Place, Replacement, ResourceSpec, Run,
    RunInfo, Shape,
};
use run::{Compare, PendingCompare, count_fallback, count_native, make_compare};
pub(crate) use run::{encode, health_lines};
#[cfg(test)]
use util::hash_blobs;
use util::{
    ane_on, bind_of, blob_start, compare_on, enabled, locate_and_hash_blobs, read_guest_blobs,
    run_commands, sbuf_of,
};

use crate::lru::Lru;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex, PoisonError};

use nxkit_metal::{
    ArgumentTable, CommandBuffer, ComputeCommand, ComputePipeline, Context, DataBuffer, Dependency,
    GuestSpace, Scratch, Storage, Texture, TextureDesc,
};
use nxkit_native_plan::{Binding, GameResource, Plan, Source, Step};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::resource::TexId;

use crate::detail::{DispatchDetail, FrameDetail, Stage, TextureBind, UboDetail};
use crate::drawctx::Shared;
use crate::fastmap::FastMap;
use crate::pipelines::Pipelines;
use crate::skip::Skip;
use crate::snapshot::EncodeView;
use crate::stats::EncodeStats;
use crate::textures::Res;

// ---------------------------------------------------------------------------------------------------------------------
// The cache
// ---------------------------------------------------------------------------------------------------------------------

/// A plan made ready: the buffers are in Metal, the pipelines are built.
struct Entry {
    plan: Plan,
    buffers: Vec<Arc<DataBuffer>>,
    pipelines: Vec<ComputePipeline>,
    /// For each step, whether a barrier goes before it.
    barrier_before: Vec<bool>,
    /// The game resources that the plan writes, in the order of the plan.
    written: Vec<GameResource>,
    /// The epilogue of the Neural Engine path, when it is on and the network has one.
    epilogue: Option<Arc<Entry>>,
}

/// What the cache knows about a set of weights.
#[derive(Clone)]
enum Verdict {
    Ready(Arc<Entry>),
    Refused(&'static str, String),
}

/// The addresses where the blobs start, a hash of all their bytes and the shape's tag (the picture sizes of a network
/// whose plan follows them).
type Key = (Vec<u64>, u64, Vec<u32>);

/// Why a frame keeps the game's dispatches: a counted reason and a sentence for the diagnostics.
struct Refusal(&'static str, String);

fn refuse<T>(reason: &'static str, what: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal(reason, what.into()))
}

/// The state of the native path, owned by the encoder.
pub(crate) struct Native {
    nets: Vec<Box<dyn Replacement>>,
    /// For each net: whether it is on (`NXKIT_<NAME>`) and whether it compares (`NXKIT_<NAME>_COMPARE`).
    switches: Vec<(bool, bool)>,
    /// For each net: whether the Neural Engine path is on (`NXKIT_<NAME>_ANE=1`).
    ane_switch: Vec<bool>,
    /// The models of the Neural Engine path by net and weight hash.
    ane: HashMap<(usize, u64), offload::AneNet>,
    /// The copies the game recorded, to follow its NDVE planes back to the decoder's planes.
    copies: trace::Copies,
    cache: Lru<(usize, Key), Verdict>,
    /// The runs the capture has printed: net, weight hash, tag.
    captured: HashSet<(usize, u64, Vec<u32>)>,
    blobs: Vec<Vec<u8>>,
    /// The frames the plan ran in, for the sample of the compare.
    ready_frames: u64,
    frames: u64,
    pending: Vec<PendingCompare>,
}

impl Native {
    pub(crate) fn new() -> Self {
        Self::with(vec![
            Box::new(ndve::Ndve),
            Box::new(ndsr::NdsrScaled),
            Box::new(ndsr::Ndsr),
        ])
    }

    fn with(nets: Vec<Box<dyn Replacement>>) -> Self {
        if nets.iter().any(|n| ane_on(n.name())) {
            feed::install();
        }
        Self {
            switches: nets
                .iter()
                .map(|n| (enabled(n.name()), compare_on(n.name())))
                .collect(),
            ane_switch: nets.iter().map(|n| ane_on(n.name())).collect(),
            ane: HashMap::new(),
            copies: trace::Copies::default(),
            nets,
            cache: Lru::new(util::cache_max()),
            captured: HashSet::new(),
            blobs: Vec::new(),
            ready_frames: 0,
            frames: 0,
            pending: Vec::new(),
        }
    }

    /// Called once at the start of every frame: prints the compare results that are due.
    pub(crate) fn begin_frame(&mut self) {
        self.frames += 1;
        let now = self.frames;
        let mut due = Vec::new();
        self.pending.retain_mut(|p| {
            if p.frame + COMPARE_DELAY <= now {
                due.push(std::mem::take(p));
                false
            } else {
                true
            }
        });
        for p in due {
            p.report();
        }
    }

    /// Looks for a run in the frame and prepares it. `None` means that the game's dispatches run: either no run was
    /// found, or it was refused (counted with the reason).
    pub(crate) fn prepare(
        &mut self,
        cx: &PrepareCx<'_>,
        stats: &mut EncodeStats,
    ) -> Option<Prepared> {
        if self.ane_switch.contains(&true) {
            ane_trace::frame(&mut self.copies, cx);
        }
        if cx.detail.dispatches.len() < 2 {
            return None;
        }
        let keys: Vec<&str> = cx
            .detail
            .dispatches
            .iter()
            .map(|d| d.program.as_str())
            .collect();
        let mut last_refusal = None;
        for net in 0..self.nets.len() {
            if !self.switches[net].0 {
                continue;
            }
            let Some(run) = self.nets[net].find_in(&keys, cx.scale) else {
                continue;
            };
            match self.attempt(net, run, cx, stats) {
                Ok(p) => {
                    count_native(self.nets[net].name());
                    return Some(p);
                }
                Err(refusal) => last_refusal = Some((self.nets[net].name(), refusal)),
            }
        }
        if let Some((name, Refusal(reason, what))) = last_refusal {
            count_fallback(name, reason, &what);
        }
        None
    }

    fn attempt(
        &mut self,
        net: usize,
        run: Run,
        cx: &PrepareCx<'_>,
        stats: &mut EncodeStats,
    ) -> Result<Prepared, Refusal> {
        let name = self.nets[net].name();
        let dispatches = &cx.detail.dispatches;
        if run.len == 0
            || run
                .start
                .checked_add(run.len)
                .is_none_or(|e| e > dispatches.len())
        {
            return refuse(
                "run",
                format!(
                    "{name}: run {run:?} lies outside {} dispatches",
                    dispatches.len()
                ),
            );
        }
        let allow_copy = self.nets[net].allow_buffer_copy();
        let (_, anchor_cmd) = run_commands(&cx.frame.cmds, run, allow_copy).ok_or_else(|| {
            Refusal(
                "interleaved",
                format!("{name}: other commands lie between the dispatches of {run:?}"),
            )
        })?;
        let info = RunInfo::new(&*self.nets[net], run, cx);
        let shape = self.nets[net].shape(&info);
        let (starts, ranges, hash) = if shape.refusal.is_none() {
            locate_and_hash_blobs(name, shape.blobs, dispatches, run, cx)?
        } else {
            (Vec::new(), Vec::new(), 0)
        };
        let first_time = crate::diag(name) && self.captured.insert((net, hash, shape.tag.clone()));
        if let Some(why) = shape.refusal.clone() {
            if first_time {
                self.blobs.clear();
                capture(&*self.nets[net], &shape, run, cx, hash, anchor_cmd);
                eprintln!("DIAG {name} {name}: refused (shape): {why}");
            }
            return refuse("shape", why);
        }
        let key: (usize, Key) = (net, (starts, hash, shape.tag.clone()));
        let cached = self.cache.get(&key).cloned();
        if first_time || cached.is_none() {
            read_guest_blobs(name, &ranges, cx, &mut self.blobs)?;
        }
        let verdict = match cached {
            Some(v) => v,
            None => {
                let blobs: Vec<&[u8]> = self.blobs.iter().map(Vec::as_slice).collect();
                let built = match build(
                    &*self.nets[net],
                    &blobs,
                    &shape,
                    &info,
                    cx,
                    self.ane_switch[net],
                ) {
                    Ok(e) => Verdict::Ready(Arc::new(e)),
                    Err(Refusal(reason, what)) => Verdict::Refused(reason, what),
                };
                self.cache.insert(key, built.clone());
                built
            }
        };
        if first_time {
            capture(&*self.nets[net], &shape, run, cx, hash, anchor_cmd);
            match &verdict {
                Verdict::Ready(e) => eprintln!(
                    "DIAG {name} {name}: plan ready, {} steps, {} buffers",
                    e.plan.steps.len(),
                    e.buffers.len()
                ),
                Verdict::Refused(reason, what) => {
                    eprintln!("DIAG {name} {name}: refused ({reason}): {what}")
                }
            }
        }
        let entry = match verdict {
            Verdict::Ready(e) => e,
            Verdict::Refused(reason, what) => return refuse(reason, what),
        };
        let mut prepared = self.bind(net, &entry, run, cx, anchor_cmd, stats)?;
        if self.ane_switch[net] {
            self.attach_ane(net, hash, &entry, &mut prepared, cx);
        }
        if first_time {
            eprintln!(
                "DIAG {name} {name}: intermediates the frame reads later {:?}",
                prepared.reads_later
            );
        }
        self.ready_frames += 1;
        if self.switches[net].1
            && self.ready_frames % COMPARE_EVERY == COMPARE_FIRST
            && let Some(c) = make_compare(&entry, &prepared, cx)
        {
            self.pending.push(c.pending(self.frames, name));
            prepared.compare = Some(c);
        }
        Ok(prepared)
    }

    /// Resolves the game resources of the plan from the bindings of the run.
    fn bind(
        &self,
        net: usize,
        entry: &Arc<Entry>,
        run: Run,
        cx: &PrepareCx<'_>,
        anchor_cmd: usize,
        stats: &mut EncodeStats,
    ) -> Result<Prepared, Refusal> {
        let name = self.nets[net].name();
        let mut textures = Vec::new();
        let mut pushes = Vec::new();
        let mut addrs = Vec::new();
        for spec in self.nets[net].resources() {
            if !uses_resource(&entry.plan, spec.resource) {
                continue;
            }
            let writes = entry.written.contains(&spec.resource);
            let dd = |dispatch: usize| {
                cx.detail
                    .dispatches
                    .get(run.start + dispatch)
                    .filter(|_| dispatch < run.len)
                    .ok_or_else(|| {
                        Refusal(
                            "binding",
                            format!(
                                "{name}: {:?} names dispatch {dispatch}, outside the run",
                                spec.resource
                            ),
                        )
                    })
            };
            match spec.place {
                Place::Push { dispatch } => {
                    let bytes = dd(dispatch)?.push.clone().ok_or_else(|| {
                        Refusal(
                            "push",
                            format!(
                                "{name}: dispatch {dispatch} pushed no constants for {:?}",
                                spec.resource
                            ),
                        )
                    })?;
                    pushes.push((spec.resource, bytes));
                }
                Place::Texture { dispatch, slot } | Place::Image { dispatch, slot } => {
                    let d = dd(dispatch)?;
                    let list = if matches!(spec.place, Place::Image { .. }) {
                        &d.images
                    } else {
                        &d.textures
                    };
                    let bind = bind_of(list, slot).ok_or_else(|| {
                        Refusal(
                            "resource",
                            format!(
                                "{name}: dispatch {dispatch} binds nothing at slot {slot} for {:?}",
                                spec.resource
                            ),
                        )
                    })?;
                    let (id, res, header) = cx.resolve(bind.handle).ok_or_else(|| {
                        Refusal(
                            "resource",
                            format!(
                                "{name}: handle {:#x} of {:?} does not resolve",
                                bind.handle, spec.resource
                            ),
                        )
                    })?;
                    if res.scaled && !self.nets[net].allow_scaled() {
                        return refuse(
                            "resource",
                            format!("{name}: {:?} is stored at the render scale", spec.resource),
                        );
                    }
                    if writes && !res.desc.shader_write {
                        return refuse(
                            "resource",
                            format!(
                                "{name}: {:?} cannot be written by a shader ({:?})",
                                spec.resource, res.desc.format
                            ),
                        );
                    }
                    // The same view the game's own dispatch binds: its format may differ from the backing's (an
                    // sRGB texture written as plain 8-bit), and a kernel write to the backing would encode.
                    let view = if matches!(spec.place, Place::Image { .. }) {
                        cx.store
                            .image_view(id, res, header, nxkit_metal::TextureKind::D2, 0, stats)
                    } else {
                        cx.store.view(id, res, header, stats)
                    }
                    .map_err(|_| {
                        Refusal(
                            "resource",
                            format!(
                                "{name}: no view of {:?} ({:?})",
                                spec.resource, res.desc.format
                            ),
                        )
                    })?;
                    let desc = view.desc();
                    addrs.push(offload::Placed::of(spec.resource, header));
                    textures.push((spec.resource, view, desc, id));
                }
            }
        }
        for used in used_resources(&entry.plan) {
            let have = textures.iter().any(|(r, _, _, _)| *r == used)
                || pushes.iter().any(|(r, _)| *r == used);
            if !have {
                return refuse(
                    "spec",
                    format!(
                        "{name}: the plan names {used:?}, the replacement does not say where it is bound"
                    ),
                );
            }
        }
        let reads_later = intermediates_read_later(cx.frame, anchor_cmd, cx, &textures);
        Ok(Prepared {
            entry: entry.clone(),
            name,
            first: (run.start) as u32,
            anchor: (run.start + run.len - 1) as u32,
            textures,
            pushes,
            reads_later,
            compare: None,
            ane: None,
            addrs,
        })
    }
}

/// The frames between two compared frames, and the position of the first one in that period.
const COMPARE_EVERY: u64 = 120;
const COMPARE_FIRST: u64 = 10;
/// The frames after which the compare reads its pictures. The GPU is done with them by then.
const COMPARE_DELAY: u64 = 4;

// ---------------------------------------------------------------------------------------------------------------------
// What the frame needs
// ---------------------------------------------------------------------------------------------------------------------

/// What [`Native::prepare`] reads from the encoder.
pub(crate) struct PrepareCx<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) guest: &'a GuestSpace,
    pub(crate) pipelines: &'a Pipelines,
    pub(crate) frame: &'a Frame,
    pub(crate) detail: &'a FrameDetail,
    pub(crate) view: &'a dyn EncodeView,
    pub(crate) textures: &'a FastMap<TexId, Res>,
    pub(crate) store: &'a crate::textures::TextureStore,
    pub(crate) pools: (&'a crate::copyback::CopyBack, &'a [(u64, u64)]),
    pub(crate) scale: f32,
}

impl PrepareCx<'_> {
    /// The offset of a guest GPU address in guest memory, or `None` when the range lies outside.
    fn guest_offset(&self, addr: u64, len: u64) -> Option<u64> {
        let map = self.guest.address_map();
        let off = addr.checked_sub(map.gpu_base())?;
        (off.checked_add(len)? <= map.len()).then_some(off)
    }

    /// The texture of a handle (a texture handle or the texture id of an image descriptor).
    fn resolve(&self, handle: u64) -> Option<(TexId, &Res, &nxkit_nvn::tic::Tic)> {
        let (slot, _) = self.view.resolve(handle).ok()?;
        Some((
            slot.texture,
            self.textures.get(&slot.texture)?,
            &slot.header,
        ))
    }
}

/// A run that is ready to be encoded in this frame.
pub(crate) struct Prepared {
    entry: Arc<Entry>,
    name: &'static str,
    /// The index of the first dispatch of the run.
    first: u32,
    /// The index of the last dispatch of the run. The plan is encoded in its place.
    anchor: u32,
    /// The game textures and images of the plan, with the description they were made with.
    textures: Vec<(GameResource, Texture, TextureDesc, TexId)>,
    pushes: Vec<(GameResource, Arc<[u8]>)>,
    /// For each [`GameResource::Intermediate`] the plan writes: whether a later command of the frame reads it.
    reads_later: Vec<(GameResource, bool)>,
    compare: Option<Compare>,
    /// The Neural Engine path of this picture, when it is on and the picture's result is ready.
    ane: Option<offload::AnePrepared>,
    /// The GPU address of the storage of each texture and image of the run, by resource.
    addrs: Vec<offload::Placed>,
}

impl Prepared {
    /// True when the dispatch with this index is replaced and must not be encoded. A compare frame keeps the game's
    /// dispatches.
    pub(crate) fn skips(&self, dispatch: u32) -> bool {
        self.compare.is_none() && (self.first..=self.anchor).contains(&dispatch)
    }

    /// The textures of the game that the plan writes. The frame books them as written by the GPU in the pass of the
    /// anchor dispatch, as it books the images of the dispatches the plan replaces.
    pub(crate) fn writes(&self) -> Vec<TexId> {
        let mut out: Vec<TexId> = Vec::new();
        for (r, _, _, id) in &self.textures {
            if self.entry.written.contains(r) && !out.contains(id) {
                out.push(*id);
            }
        }
        out
    }

    /// True for the dispatch where the plan is encoded.
    pub(crate) fn is_anchor(&self, dispatch: u32) -> bool {
        dispatch == self.anchor
    }

    /// Inclusive dispatch range skipped or anchored in `reads::collect`.
    pub(crate) fn skip_or_anchor_range(&self) -> (u32, u32) {
        if self.compare.is_none() {
            (self.first, self.anchor)
        } else {
            (self.anchor, self.anchor)
        }
    }
}

#[cfg(test)]
mod tests;
