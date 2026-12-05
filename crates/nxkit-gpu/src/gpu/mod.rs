//! The public entry of the crate: [`Gpu`] turns a held NVN frame into Metal 4 work.
//!
//! One call of [`Gpu::encode_frame`] does these steps in order.
//!
//! 1. It finds out how each texture is used (attachment, memoryless, CPU read) and makes the Metal textures at the
//!    frame scale.
//! 2. It resolves the texture handles of all draws and dispatches into resource IDs and fills the pool tables.
//! 3. It encodes the uploads of the textures that the guest wrote into the first command buffer.
//! 4. It plans the barriers over the whole frame.
//! 5. It cuts the passes into runs and encodes each run into its own command buffer on its own thread.
//! 6. It commits the command buffers in order.

use crate::fastmap::{FastMap, FastSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use nxkit_metal::{
    ArchiveConfig, BatchRing, CommandBuffer, CommandBufferStats, Context, DataBuffer, GobOrder,
    GuestSpace, MetalError, Metrics, Result, Scratch, Stages, SubmittedBatch, Texture,
};
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::{PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use crate::barriers::BarrierState;
use crate::bindless::{Bindless, Env, Handles, Resolved};
use crate::copyback::CopyBack;
use crate::detail::{DrawArgs, FrameDetail, RecordingRun};
use crate::drawctx::Shared;
use crate::encode::{Tables, render_pass};
use crate::guestpools::GuestPools;
use crate::icbs::Icbs;
use crate::jobs;
use crate::ordinal::ordinals;
use crate::passes::{compute_pass, cpu_read};
use crate::pipelines::Pipelines;
use crate::programs::Programs;
use crate::report::EncodeReport;
use crate::skip::Skip;
use crate::snapshot::EncodeView;
use crate::stats::EncodeStats;
use crate::textures::{Res, TextureStore, Use};
use crate::upload::{Dirty, Transfer};

mod diag;
mod format_views;
mod fragmem;
mod frame;
mod freshzero;
mod handles;
mod preload;
pub(crate) mod seed;
mod timing;
mod uses;

use diag::*;
use timing::*;
use uses::*;

pub(crate) use crate::textures::collect_uses;

/// The analyses that the encode path reports to (W29): `nanscan` and `inspect` before each pass, `lum` for the stored colour targets
/// of the focused pass. Each one checks its own `NXKIT_DIAG` switch.
pub(crate) const PROBES: crate::probe::Probes = crate::probe::Probes {
    render: |sh, cb, index, pass, draws, desc| {
        let scan = crate::nanscan::before(sh, cb, index, pass, draws.clone(), desc)
            .map(|s| Box::new(s) as Box<dyn crate::probe::PassWatch>);
        crate::probe::join(
            scan,
            crate::inspect::before(sh, cb, index, pass, draws, desc),
        )
    },
    compute: |sh, cb, index, pass| {
        crate::nanscan::compute_before(sh, cb, index, pass)
            .map(|s| Box::new(s) as Box<dyn crate::probe::PassWatch>)
    },
    stored_on: crate::lum::active,
    stored: crate::lum::capture,
};

/// The chunks of passes that the encoder makes for each thread (see `jobs::run_all`).
const CHUNKS_PER_THREAD: usize = 1;

/// What the caller chooses when it makes a [`Gpu`].
#[derive(Clone, Debug)]
pub struct GpuConfig {
    /// The directory with the Metal libraries and the `_b.json` files that the shader step wrote.
    pub shader_dir: PathBuf,
    /// The number of threads that encode passes. One means the calling thread alone.
    pub threads: usize,
    /// Where the pipeline cache loads an archive from, and whether it collects pipelines for one.
    pub archive: ArchiveConfig,
    /// The order of the 16 byte pieces in a GOB of the guest textures.
    pub gob_order: GobOrder,
    /// A writable folder of the title for the runtime pipeline cache, or none for no cache.
    pub runtime_cache: Option<PathBuf>,
    /// A number that changes with the app build, so a cache of another build is dropped.
    pub build_id: u64,
    /// The pipeline list that the build shipped in the app. Its pipelines are made at every start, before the first
    /// frame, beside those of the runtime cache's list.
    pub shipped_list: Option<PathBuf>,
    /// What the start shows while it makes the pipelines of the runtime cache.
    pub prewarm_screen: crate::ScreenHook,
    /// The hooks of the host's diagnostics for each batch.
    pub batch_hooks: Option<nxkit_metal::BatchHooks>,
    /// The draws that the temporal upscale replaces (`temporal_upscale` of `game.json`, R72), or none.
    pub temporal_upscale: Option<crate::TemporalUpscale>,
    /// The meeting point with the control socket for the shader hot swap (W37).
    pub shader_hub: Option<crate::ShaderHub>,
    /// The CPU runs one frame ahead of the GPU (`game.json` key `overlap`).
    pub overlap: bool,
    /// Compile missing render and mesh pipelines synchronously instead of skipping draws as `Skip::Pending`.
    pub sync_pipelines: bool,
    /// Specialize shaders with `dm_gmem_flat` (`Whole` guest buffer without `overlap`, so entry 1 holds the entire flat range).
    pub gmem_flat: bool,
}

impl crate::GpuSettings {
    pub(crate) fn config(&self) -> GpuConfig {
        let defaults = GpuConfig::default();
        let env = crate::settings::env();
        let overlap = env.overlap.unwrap_or(self.overlap);
        GpuConfig {
            shader_dir: self.shader_dir.clone(),
            threads: if self.threads > 0 {
                self.threads
            } else {
                defaults.threads
            },
            archive: nxkit_metal::ArchiveConfig {
                load: self.archive.clone(),
                shards: self.archive_shards.clone(),
                open_shards: self.open_shards,
                collect: self.collect_archive,
                compile_bases: self.compile_bases,
                exact_only: !self.specialize,
                runtime: Vec::new(),
                max_entries: env.pipeline_cache_cap,
            },
            gob_order: self.gob_order,
            runtime_cache: self.runtime_cache.clone(),
            build_id: self.build_id,
            shipped_list: self.shipped_list.clone(),
            prewarm_screen: self.prewarm_screen.clone(),
            temporal_upscale: self.temporal_upscale.clone(),
            shader_hub: self.shader_hub.clone(),
            overlap,
            sync_pipelines: false,
            gmem_flat: !overlap && !env.gpu_buffer_pools,
            batch_hooks: self.batch_hooks.map(|h| nxkit_metal::BatchHooks {
                done: h.done,
                committed: h.committed,
            }),
        }
    }
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            shader_dir: PathBuf::from("shaders"),
            threads: std::thread::available_parallelism()
                .map_or(2, |n| n.get())
                .min(8),
            archive: ArchiveConfig::default(),
            gob_order: GobOrder::default(),
            runtime_cache: None,
            build_id: 0,
            shipped_list: None,
            prewarm_screen: crate::ScreenHook::default(),
            batch_hooks: None,
            temporal_upscale: None,
            shader_hub: None,
            overlap: false,
            sync_pipelines: false,
            gmem_flat: false,
        }
    }
}

/// Cached resolved handle state valid while sampler epoch, scale, per-handle slot header, and texture generation match.
pub(super) struct CachedHandle {
    pub(super) id: TexId,
    pub(super) generation: u64,
    pub(super) desc_epoch: u64,
    pub(super) header: nxkit_nvn::tic::Tic,
    pub(super) resolved: Resolved,
    /// Non-identity view retained only when distinct from the base texture (`is_identity == false`).
    pub(super) tex_view: Option<Texture>,
}

/// Cached resolved texture-pool slot valid while scale, slot header, and texture generation match.
pub(super) struct CachedPoolTex {
    pub(super) id: TexId,
    pub(super) generation: u64,
    pub(super) desc_epoch: u64,
    pub(super) header: nxkit_nvn::tic::Tic,
    pub(super) resource_id: u64,
    /// Non-identity view retained only when distinct from the base texture (`is_identity == false`).
    pub(super) tex_view: Option<Texture>,
}

/// The objects that every command buffer of a frame keeps alive until the GPU is done with it.
type Keep = (
    Vec<Texture>,
    Vec<Arc<DataBuffer>>,
    Option<Arc<DataBuffer>>,
    Arc<GuestPools>,
);

/// The frame encoder.
pub struct Gpu {
    ctx: Context,
    guest: GuestSpace,
    programs: Programs,
    /// Follows the shader hot swap of the control socket (W37). None without a hub.
    swaps: Option<crate::hotswap::Follower>,
    /// The texture types that each shader declares for its texture bindings, by program key (fragment and compute
    /// first, vertex second), for [`Gpu::fit_handles`].
    fit_decl: [FastMap<String, DeclViews>; 2],
    /// Whether the shader of a key has a pool binding (`tex_pool`), by key (fragment and compute first, vertex second),
    /// for [`Gpu::frame_reads_pool`].
    pool_decl: [FastMap<String, bool>; 2],
    /// The wanted pool ids and the sampler epoch, which the front end reads to build the snapshot of a frame.
    pool_hint: Arc<crate::bindless::marks::PoolHint>,
    /// The `img` members of the shaders by key, for [`crate::images`].
    img_decl: crate::images::Decls,
    /// Reusable per-frame scratch allocations for [`crate::images::uses`].
    img_scratch: crate::images::ImageUseScratch,
    /// Cached `tex_ubo` / `samp_ubo` declarations per shader key, for [`crate::ubotex::augment_cached`].
    ubo_tex_decl: crate::ubotex::Decls,
    /// Cached `BindKind::Tex` slot masks per shader key, for [`crate::barriers::reads::collect`].
    reads_decl: crate::barriers::reads::TexDecls,
    /// Reusable per-frame scratch buffers for [`crate::barriers::reads::collect`].
    reads_scratch: crate::barriers::reads::ReadsScratch,
    /// Reusable per-frame scratch allocations for [`crate::ubotex::augment_cached`].
    ubo_tex_scratch: crate::ubotex::UboTexScratch,
    /// The memory pools and the raw global memory table (`gmem.rs`).
    gmem: crate::gmem::Gmem,
    /// `NXKIT_DIAG=imgdump`: the textures that dispatches read and write in a sampled frame, read back a few frames
    /// later, when the GPU is done with them.
    imgdump: std::collections::VecDeque<(u64, Vec<ImgDumpEntry>)>,
    frames_encoded: u64,
    pipelines: Pipelines,
    bindless: Bindless,
    store: TextureStore,
    transfer: Transfer,
    icbs: Mutex<Icbs>,
    barriers: BarrierState,
    ring: BatchRing,
    threads: usize,
    overlap: bool,
    last: Option<SubmittedBatch>,
    in_flight: std::collections::VecDeque<(u64, SubmittedBatch)>,
    barrier_epoch: u64,
    completed_epoch: u64,
    /// The registered pools, one entry per registration that was not finalized yet.
    pools: Vec<(u64, u64)>,
    copyback: CopyBack,
    native: crate::native::Native,
    /// The visibility result buffers of the GPU counters (`queries`).
    vis_pool: Arc<crate::queries::VisPool>,
    /// The learner and the per-slot copies of storage ranges that overlap renames (`rename`).
    rename: Arc<crate::rename::Renamer>,
    /// The temporal upscale of `game.json`, when it is on (`tupscale`).
    tupscale: Option<crate::tupscale::Tupscale>,
    /// Descriptor epoch on the last pool prepare (`dm_pool_nomark` resets to marking for 4 frames when it changes).
    last_pool_desc_epoch: u64,
    /// Remaining frames in which live shaders mark `p->seen` (`dm_pool_nomark == false`) before relaxing.
    pool_mark_frames: u32,
    /// Cached sampler descriptors from the latest flush that sent them (`enc_thread = true` omits unchanged tables).
    samplers_cache: Vec<(u32, nxkit_nvn::tic::Tsc)>,
    /// Per-batch-slot reusable argument table for merge pre/post compute passes.
    merge_tables: Vec<Option<nxkit_metal::ArgumentTable>>,
    /// Per-batch-slot reusable GPU fence pool for pass-exact cross-encoder synchronization.
    fence_pools: Vec<Vec<nxkit_metal::Fence>>,
    /// Per-chunk reusable argument tables (`Tables`) across frames.
    chunk_tables: Vec<crate::encode::Tables>,
    /// Per-chunk reusable encode scratch (`ArgsMemo` + `StageCache`) across frames.
    chunk_scratches: Vec<crate::encode::ChunkScratch>,
    /// Reusable per-slice encode scratch (`ArgsMemo` + `StageCache`) for parallel `prepare_mega_passes`.
    preprep_scratches: Vec<crate::encode::ChunkScratch>,
    /// The thread that copies the uniform snapshots of a frame into the scratch memory.
    preload: preload::PreloadThread,
    /// Last `store.removed_epoch()` seen by [`Gpu::pool_release`].
    pool_released_epoch: u64,
    /// Persistent per-handle resolution cache keyed by `(sampler_epoch, scale)`.
    handle_cache: FastMap<u64, CachedHandle>,
    handle_cache_stamp: (u64, u32),
    /// Persistent per-pool-id resolution cache keyed by `scale`.
    pool_cache: FastMap<u32, CachedPoolTex>,
    pool_cache_scale: u32,
    /// True once any frame has bound `tex_pool` so [`pool_prepare`] begins maintaining pool marks and releases.
    ever_read_pool: bool,
    /// Reusable scratch collections for [`Gpu::fit_handles`].
    fit_scratch: handles::fit::FitScratch,
}

impl Gpu {
    /// Makes the encoder with the default configuration. The shader directory is `shaders` in the working directory.
    pub fn new(ctx: &Context, guest: GuestSpace) -> Result<Self> {
        Self::with_config(ctx, guest, GpuConfig::default())
    }

    /// Makes the encoder.
    pub fn with_config(ctx: &Context, guest: GuestSpace, config: GpuConfig) -> Result<Self> {
        let threads = config.threads.max(1);
        let mut archive = config.archive.clone();
        let cache_plan = crate::pipelines::runtime_plan(
            ctx,
            config.runtime_cache.as_deref(),
            config.build_id,
            config.shipped_list.as_deref(),
            &mut archive,
        );
        let pipelines = Pipelines::new(ctx, &archive)?;
        pipelines.set_sync_only(config.sync_pipelines);
        pipelines.set_gmem_flat(config.gmem_flat);
        if let Some(plan) = cache_plan {
            pipelines.runtime_start(plan, &config.shader_dir, &config.prewarm_screen);
        }
        let transfer = Transfer::new(ctx, pipelines.cache(), config.gob_order)?;
        let rename = Arc::new(crate::rename::Renamer::new(ctx, guest.clone()));
        Ok(Self {
            ctx: ctx.clone(),
            guest,
            swaps: config.shader_hub.clone().map(|h| {
                crate::hotswap::Follower::new(h, ctx, &config.shader_dir, crate::pull::on())
            }),
            programs: Programs::new(ctx, config.shader_dir),
            fit_decl: [FastMap::default(), FastMap::default()],
            pool_decl: [FastMap::default(), FastMap::default()],
            pool_hint: Arc::default(),
            img_decl: [FastMap::default(), FastMap::default()],
            img_scratch: crate::images::ImageUseScratch::default(),
            ubo_tex_decl: [FastMap::default(), FastMap::default()],
            reads_decl: crate::barriers::reads::TexDecls::default(),
            reads_scratch: crate::barriers::reads::ReadsScratch::default(),
            ubo_tex_scratch: crate::ubotex::UboTexScratch::default(),
            gmem: crate::gmem::Gmem::new(ctx, !config.overlap)?,
            imgdump: std::collections::VecDeque::new(),
            frames_encoded: 0,
            pipelines,
            bindless: Bindless::new(ctx)?,
            store: TextureStore::new(ctx),
            transfer,
            icbs: Mutex::new(Icbs::default()),
            barriers: BarrierState::default(),
            ring: {
                let mut ring = BatchRing::new(ctx, threads * CHUNKS_PER_THREAD + 4)?;
                ring.set_hooks(config.batch_hooks);
                ring
            },
            threads,
            overlap: config.overlap,
            last: None,
            in_flight: std::collections::VecDeque::new(),
            barrier_epoch: 0,
            completed_epoch: 0,
            pools: Vec::new(),
            copyback: CopyBack::default(),
            native: crate::native::Native::new(),
            vis_pool: Arc::default(),
            rename,
            tupscale: crate::tupscale::Tupscale::new(ctx, config.temporal_upscale),
            last_pool_desc_epoch: u64::MAX,
            pool_mark_frames: 4,
            samplers_cache: Vec::new(),
            merge_tables: vec![None; nxkit_metal::BATCHES_IN_FLIGHT],
            fence_pools: vec![Vec::new(); nxkit_metal::BATCHES_IN_FLIGHT],
            chunk_tables: Vec::new(),
            chunk_scratches: Vec::new(),
            preprep_scratches: Vec::new(),
            preload: Default::default(),
            pool_released_epoch: 0,
            handle_cache: FastMap::with_capacity_and_hasher(512, Default::default()),
            handle_cache_stamp: (0, 0),
            pool_cache: FastMap::with_capacity_and_hasher(256, Default::default()),
            pool_cache_scale: 0,
            ever_read_pool: false,
            fit_scratch: Default::default(),
        })
    }

    /// The learner and copies of renamed storage ranges; backend captures at flush and writes back in waits.
    pub(crate) fn renamer(&self) -> Arc<crate::rename::Renamer> {
        self.rename.clone()
    }

    /// The texture ids that shaders read through the pool table and the sampler epoch of the table. The front end reads
    /// it to copy the slots of those ids into a snapshot without the lock of the encoder.
    pub(crate) fn pool_hint(&self) -> Arc<crate::bindless::marks::PoolHint> {
        self.pool_hint.clone()
    }

    /// Tells the encoder about a texture or sampler pool that the game made. The pool memory is part of the guest
    /// memory, so nothing is copied. The call checks that the range is inside it. Each call adds one entry to
    /// [`Gpu::pools`]. [`Gpu::unregister_memory_pool`] takes the oldest entry with its address out again.
    pub fn register_pool(&mut self, gpu_addr: u64, len: u64) -> Result<()> {
        self.guest.address_map().host_address(gpu_addr, len)?;
        self.pools.push((gpu_addr, len));
        Ok(())
    }

    /// Tells the encoder about a memory pool of the game and its `NVNmemoryPoolFlags`, like
    /// [`Gpu::register_pool`]. A texture that a frame writes and whose storage lies in a pool the CPU can access is
    /// copied back into guest memory at the end of the frame (see `copyback`).
    pub fn register_memory_pool(&mut self, gpu_addr: u64, len: u64, flags: u32) -> Result<()> {
        self.register_pool(gpu_addr, len)?;
        self.gmem.add_pool(gpu_addr, len);
        self.copyback.add_pool(gpu_addr, len, flags);
        Ok(())
    }

    /// The game finalised the memory pool at `gpu_addr`. Its textures are no longer copied back, and the oldest entry
    /// of [`Gpu::pools`] with that address goes (a game that makes and finalizes pools every frame made the list grow
    /// without end).
    pub fn unregister_memory_pool(&mut self, gpu_addr: u64) {
        if let Some(i) = self.pools.iter().position(|&(a, _)| a == gpu_addr) {
            self.pools.remove(i);
        }
        self.copyback.remove_pool(gpu_addr);
        self.gmem.remove_pool(gpu_addr);
    }

    /// A virtual pool maps `[gpu_addr, gpu_addr + len)` of a physical pool. Only the copy-back hears of it: the
    /// window has the flags of the virtual pool, and for these addresses it is newer than the physical pool, so a
    /// texture there is judged by what the game may do through the virtual pool (see `copyback`).
    pub fn map_pool_window(&mut self, gpu_addr: u64, len: u64, flags: u32) {
        self.copyback.add_window(gpu_addr, len, flags);
    }

    /// The game unmapped part of a virtual pool, or finalised it: the windows inside the range are dropped.
    pub fn unmap_pool_window(&mut self, gpu_addr: u64, len: u64) {
        self.copyback.remove_windows(gpu_addr, len);
    }

    /// The pools that shaders wrote through raw global memory pointers, as the write logs of finished batches showed
    /// (guest GPU address ranges, a whole pool each). The host does not mark textures from it: a pool is far larger
    /// than any texture in it, and the logs do not say where in the pool the stores landed.
    pub fn gmem_written_pools(&self) -> &[(u64, u64)] {
        self.gmem.learned()
    }

    /// The pools that are registered, as (GPU address, length), oldest first.
    pub fn pools(&self) -> &[(u64, u64)] {
        &self.pools
    }

    /// The game created or finalized a texture. The Metal texture of the id, if any, is stale and made again at the
    /// next use.
    pub fn texture_created(&mut self, id: TexId) {
        self.store.invalidate(id);
        self.barriers.forget(id);
        drop(self.store.take_retired());
    }

    /// The game destroyed a texture.
    pub fn texture_destroyed(&mut self, id: TexId) {
        self.texture_created(id);
    }

    /// Names the recordings that `RecCache::icb_candidates` found. Only runs of these recordings get an ICB.
    pub fn set_icb_candidates(&self, handles: impl IntoIterator<Item = u64>) {
        self.icbs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .set_candidates(handles);
    }

    /// The cache dropped the summary of a recording, so its ICB is built again at the next use.
    pub fn recording_dropped(&self, handle: u64) {
        self.icbs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drop_recording(handle);
    }

    /// The number of ICBs that are alive.
    pub fn icb_count(&self) -> usize {
        self.icbs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Forgets the programs and the ICBs, for example after the shader directory changed. The pipelines stay.
    pub fn reload_shaders(&self) {
        self.programs.clear();
        self.icbs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Sets the depth mode of the device (`nvnDeviceSetDepthMode`): `true` for 0 to 1, where the vertex functions keep
    /// the clip depth. The ICBs hold pipelines of the old mode, so a change drops them.
    pub fn set_depth_zero_to_one(&self, on: bool) {
        if self.pipelines.depth_zero_to_one() != on {
            eprintln!(
                "nxkit-gpu: device depth mode {}: vertex functions {}",
                if on { "0 to 1" } else { "-1 to 1" },
                if on {
                    "keep the clip depth (main0_z; an archive whose pipeline list has none compiles them at the draw)"
                } else {
                    "convert the GL depth"
                }
            );
            self.pipelines.set_depth_zero_to_one(on);
            self.icbs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clear();
        }
    }

    /// Returns whether live pool-reading shaders should bypass `dm_pool_mark` (`dm_pool_nomark == true`) on this frame.
    pub(super) fn next_pool_nomark(&mut self, reads_pool: bool, desc_epoch: u64) -> bool {
        if desc_epoch != self.last_pool_desc_epoch || !reads_pool {
            self.last_pool_desc_epoch = desc_epoch;
            self.pool_mark_frames = 4;
        }
        if self.bindless.approaching_sweep() {
            self.pool_mark_frames = self.pool_mark_frames.max(3);
        }
        if self.pool_mark_frames > 0 {
            self.pool_mark_frames -= 1;
            false
        } else {
            true
        }
    }

    /// The depth mode of the device is 0 to 1 ([`Gpu::set_depth_zero_to_one`]).
    #[cfg(test)]
    pub(crate) fn depth_zero_to_one(&self) -> bool {
        self.pipelines.depth_zero_to_one()
    }

    /// The counters of the command buffers: CPU encode time and GPU time (R16).
    pub fn metrics(&self) -> Arc<Metrics> {
        self.ring.metrics()
    }

    /// The Metal texture that holds a texture of the game, as the last frame left it. None when no frame used it.
    pub fn texture(&self, id: TexId) -> Option<Texture> {
        self.store.get(id).map(|r| r.tex.clone())
    }

    /// Like [`Gpu::texture`], and whether its size is the NVN size times the render scale.
    /// The Metal texture of the id and its effective render scale (`1.0` when unscaled).
    pub fn texture_scaled(&self, id: TexId) -> Option<(Texture, f32)> {
        self.store
            .get(id)
            .map(|r| (r.tex.clone(), if r.scaled { r.scale } else { 1.0 }))
    }

    /// The newest batch that went to the GPU, to wait for it without this lock.
    pub fn last_submitted(&self) -> Option<SubmittedBatch> {
        self.last.clone()
    }

    /// Advances the barrier epoch for the next frame after retiring any completed batches.
    pub(super) fn begin_barrier_epoch(&mut self) -> (u64, u64) {
        while let Some((_, b)) = self.in_flight.front() {
            if b.is_done() {
                if let Some((ep, _)) = self.in_flight.pop_front() {
                    self.completed_epoch = self.completed_epoch.max(ep);
                }
            } else {
                break;
            }
        }
        if self.last.as_ref().is_none_or(|b| b.is_done()) {
            self.completed_epoch = self.completed_epoch.max(self.barrier_epoch);
            self.in_flight.clear();
        }
        self.barrier_epoch += 1;
        (self.barrier_epoch, self.completed_epoch)
    }

    /// Waits until the GPU finished the last submitted frame. The result is `None` when nothing was submitted.
    pub fn wait(&mut self) -> Result<Option<CommandBufferStats>> {
        let r = self.last.take().map(|b| b.wait()).transpose();
        if r.is_ok() {
            self.completed_epoch = self.completed_epoch.max(self.barrier_epoch);
            self.in_flight.clear();
            self.copyback.idle();
        }
        r
    }
}
