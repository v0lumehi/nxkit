//! The NVN backend: the front end hands it whole frames, it encodes them with [`Gpu`] and shows them.
//!
//! The flow of a frame:
//!
//! 1. `submit` walks the recordings of each queue submit and builds the [`FrameDetail`] (`walk`).
//! 2. `flush_frame` encodes the frame and applies the report to the texture table. With the encoder thread (`enc_thread`)
//!    it hands a copy of the frame and a [`Snapshot`] of the textures to the thread and returns. The report goes into
//!    the table at the next `flush_frame` or `settle`, and every wait for a fence waits for the thread first.
//! 3. `present` keeps the Metal texture of the game and tells the [`Pacer`] that a frame is ready.
//! 4. A display tick reaches [`TickSink::tick`] on the main thread. The tick draws the texture into its drawable and
//!    presents it at the target time of the tick (`blit`).
//!
//! At most [`MAX_PENDING`] presented frames wait for a tick. `acquire` blocks the game while that many wait.

mod api;
mod events;
mod gputs;
mod landing;
mod poolops;
mod presdiag;
mod present;
#[cfg(test)]
mod tests;
mod tick;
mod util;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::time::Duration;

use nxkit_metal::{
    Context, DisplayTick, GuestMemory, GuestSpace, Pacer, Shown, Texture, TickAction, TickSink,
};
use nxkit_nvn::backend::{
    Backend, BackendError, BackendResult, Deferred, Fence, FlushCx, PoolInfo, Present, StageKey,
    WaitResult,
};
use nxkit_nvn::cmdbuf::CommandHandle;
use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::front::FlushReason;
use nxkit_nvn::passes::PassPlan;
use nxkit_nvn::resource::{ResourceTable, TexId, TextureRecord};
use nxkit_nvn::tic::Tsc;

use crate::Gpu;
use crate::blit::Blit;
use crate::detail::FrameDetail;
use crate::encthread::{Encoder, Job, Msg, Reply, TableUpdate};
use crate::guest::GuestView;
use crate::guestpools::{GuestPoolSet, GuestPools};
use crate::report::EncodeReport;
use crate::settings::GpuSettings;
use crate::snapshot::{EncodeView, Live, Snapshot};
use crate::walk::{Invalidations, Walker};
use util::{fail, matches, report_refused, take_due};

/// The presented frames that may wait for a display tick.
pub const MAX_PENDING: usize = 3;

const ACQUIRE_WAIT: Duration = Duration::from_millis(100);
const COPYBACK_SPAN: u64 = 3;

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Pending {
    number: u64,
    texture: Texture,
    /// The part of the texture the game shows (`nvnWindowSetCrop`, or the vi layer crop). A zero size is all of it.
    crop: nxkit_nvn::backend::Rect,
    /// The device origin when this image was presented, not the current mode at the display tick.
    origin_lower_left: bool,
}

/// How the GPU reaches guest memory.
#[derive(Clone)]
pub enum GuestBuffer {
    /// One no-copy buffer over the whole guest range (`NXKIT_GPU_BUFFER=whole`). The driver wires all of it.
    Whole(Arc<GuestMemory>),
    /// One buffer per NVN memory pool (`NXKIT_GPU_BUFFER=pools`, the default). `space` is the CPU view of the guest range, and `pins`
    /// tells the kernel which pages lie under a buffer.
    Pools {
        /// The guest range, with no buffer.
        space: GuestSpace,
        /// The kernel's pinned set.
        pins: Arc<dyn crate::pools::PagePins>,
    },
}

/// The backend of the front end and the sink of the display ticks.
pub struct GpuBackend {
    ctx: Context,
    guest: GuestSpace,
    /// The NVN memory pools. It has a lock of its own, so a registration never waits for an encode. `flush_frame`
    /// takes the snapshot of a frame from it.
    pools: GuestPoolSet,
    /// The encoder state. Take it with [`GpuBackend::lock_gpu`], which applies the queued pool ops first.
    gpu: Mutex<Gpu>,
    /// The pool calls that found `gpu` taken (`poolops`). A pool call never waits for an encode.
    pool_ops: poolops::PoolOps,
    /// The texture ids that shaders read through the pool table, and the samplers the table holds. The encoder writes
    /// it, `flush_frame` reads it without the lock of `gpu`.
    pool_hint: Arc<crate::bindless::marks::PoolHint>,
    walker: Arc<Mutex<Walker>>,
    /// Sequence counter bumped on every `submit`, `submit_range`, and `flush_frame` to cancel stale background prewalks.
    prewalk_seq: Arc<AtomicU64>,
    /// The memory writes that the walker has not seen yet. It has a lock of its own, so a write never waits for a walk.
    invalidations: Arc<Invalidations>,
    /// Frees the detail of a frame off the game's render thread.
    dropper: util::Dropper,
    /// Recycles one cleared [`Snapshot`] across frames so `Snapshot::capture_into` retains map capacities.
    snap_pool: Mutex<Option<Snapshot>>,
    /// Recycles one cleared `(Frame, PassPlan)` pair across frames so front-end/analyse Vec capacities are retained.
    frame_pool: Mutex<Option<(Frame, PassPlan)>>,
    /// The diagnostics of the present path.
    diag: presdiag::PresentDiag,
    /// What the screen showed of the presents, shared with the NVN present (W26).
    screen: Arc<nxkit_nvn::screen::Screen>,
    scale: f32,
    /// The last fence whose frame was encoded.
    encoded: AtomicU64,
    /// The last fence whose frame the GPU finished.
    done: AtomicU64,
    presented: AtomicU64,
    pending: Mutex<Vec<Pending>>,
    freed: Condvar,
    blit: Mutex<Option<Blit>>,
    /// How the blit scales a picture that is smaller than the drawable.
    present_upscale: nxkit_metal::PresentUpscale,
    /// The minimum stay of the presents, which the host's refresh plan sets.
    timed: Arc<nxkit_metal::TimedPresent>,
    pacer: OnceLock<Arc<Pacer>>,
    reports: AtomicU64,
    /// The timestamp reports of encoded frames that the GPU has not been seen to finish, with the fence of their
    /// frame. [`GpuBackend::drain`] writes them.
    counters: Mutex<Vec<(u64, crate::detail::CounterReport)>>,
    /// The GPU counters of encoded frames (`queries`) that the GPU has not been seen to finish, with the fence of their
    /// frame.
    queries: Mutex<Vec<(u64, Arc<crate::queries::FrameQueries>)>>,
    /// The last time written into a report (`gputs`). Its lock also orders the waits that write reports.
    ts: Mutex<gputs::Clock>,
    /// The hook of the `frame` and `gateseq` traces for a batch kept for a fence.
    batch_kept: Option<fn(u64, u64)>,
    blit_failed: AtomicBool,
    /// The current device origin (`device_modes`). A submit and a present capture it when the game makes them, since
    /// their walk or display runs later.
    device_lower_left: AtomicBool,
    /// The encoder thread, when `enc_thread` is on.
    enc: Option<Encoder>,
    /// Allow CPU frame N+1 to run while GPU executes frame N (`overlap`).
    overlap: bool,
    /// Newest fence whose encode produced a CPU copyback (subsequent waits stay synchronous for `COPYBACK_SPAN`).
    copied_fence: AtomicU64,
    /// The newest fence that was flushed.
    flushed: AtomicU64,
    /// The presents of the game, counted when it presents, and the newest present number a tick showed.
    asked: AtomicU64,
    shown_upto: AtomicU64,
    /// The GPU batches on the fly with the fence of their frame, until their reports are written (`gputs`). With the
    /// encoder thread a wait for the GPU needs no lock that the encoder holds.
    inflight: Mutex<std::collections::VecDeque<(u64, nxkit_metal::SubmittedBatch)>>,
    /// The GPU event signals of the frames that the GPU has not finished (`events`).
    events: Arc<events::EventSignals>,
    /// Writes the reports of a frame when its batch completes (`landing`).
    lander: Arc<landing::Lander>,
    /// Renamer and snapshot manager for storage buffers and indirect args under `overlap`.
    rename: Arc<crate::rename::Renamer>,
    /// The backend itself, for the completion callbacks of `landing`.
    this: Weak<Self>,
    /// Tracks pool generation quiescence for background slab compaction.
    last_pool_gen: AtomicU64,
    compacted_pool_gen: AtomicU64,
    compact_waits: AtomicU32,
}

impl GpuBackend {
    /// Makes the backend over the mapped guest memory.
    pub fn new(
        ctx: &Context,
        guest: Arc<GuestMemory>,
        settings: &GpuSettings,
    ) -> nxkit_metal::Result<Arc<Self>> {
        Self::with_guest(ctx, GuestBuffer::Whole(guest), settings)
    }

    /// Makes the backend over the guest memory in the given mode.
    pub fn with_guest(
        ctx: &Context,
        guest: GuestBuffer,
        settings: &GpuSettings,
    ) -> nxkit_metal::Result<Arc<Self>> {
        let is_whole = matches!(&guest, GuestBuffer::Whole(_));
        let (space, pools) = match guest {
            GuestBuffer::Whole(guest) => {
                (GuestSpace::over(&guest)?, crate::guestpools::whole(&guest))
            }
            GuestBuffer::Pools { space, pins } => {
                let pools = crate::guestpools::per_pool(ctx, &space, pins);
                eprintln!(
                    "nxkit-gpu: one GPU buffer per memory pool (NXKIT_GPU_BUFFER=pools) over {} MiB of guest range",
                    space.len() >> 20
                );
                (space, pools)
            }
        };
        let events = events::EventSignals::new(space.clone());
        let mut gpu_cfg = settings.config();
        if !is_whole {
            gpu_cfg.gmem_flat = false;
        }
        let gpu = Gpu::with_config(ctx, space.clone(), gpu_cfg)?;
        let pool_hint = gpu.pool_hint();
        let rename = gpu.renamer();
        let overlap = crate::settings::env().overlap.unwrap_or(settings.overlap);
        let mut walker = Walker::new(settings.shader_dir.clone(), space.address_map());
        walker.set_overlap(overlap);
        let invalidations = walker.invalidations();
        let threaded = settings.enc_thread || crate::settings::env().enc_thread;
        Ok(Arc::new_cyclic(|weak: &Weak<Self>| {
            let enc = threaded
                .then(|| {
                    let weak = weak.clone();
                    Encoder::spawn(move |msg| match weak.upgrade() {
                        Some(backend) => backend.serve(msg),
                        None => Reply::Stop,
                    })
                    .inspect_err(|e| {
                        eprintln!("nxkit-gpu: no encoder thread, encoding on the game thread: {e}")
                    })
                    .ok()
                })
                .flatten();
            Self {
                ctx: ctx.clone(),
                guest: space,
                pools,
                gpu: Mutex::new(gpu),
                pool_ops: poolops::PoolOps::default(),
                pool_hint,
                walker: Arc::new(Mutex::new(walker)),
                prewalk_seq: Arc::new(AtomicU64::new(0)),
                invalidations,
                dropper: util::Dropper::default(),
                snap_pool: Mutex::new(None),
                frame_pool: Mutex::new(None),
                diag: presdiag::PresentDiag::default(),
                screen: settings.screen.clone(),
                scale: settings.scale,
                encoded: AtomicU64::new(0),
                done: AtomicU64::new(0),
                presented: AtomicU64::new(0),
                pending: Mutex::new(Vec::new()),
                freed: Condvar::new(),
                blit: Mutex::new(None),
                present_upscale: settings.present_upscale,
                timed: settings.timed_present.clone(),
                pacer: OnceLock::new(),
                reports: AtomicU64::new(0),
                counters: Mutex::new(Vec::new()),
                queries: Mutex::new(Vec::new()),
                ts: Mutex::new(gputs::Clock::default()),
                batch_kept: settings.batch_hooks.map(|h| h.kept),
                blit_failed: AtomicBool::new(false),
                device_lower_left: AtomicBool::new(true),
                enc,
                overlap,
                copied_fence: AtomicU64::new(0),
                flushed: AtomicU64::new(0),
                asked: AtomicU64::new(0),
                shown_upto: AtomicU64::new(0),
                inflight: Mutex::new(std::collections::VecDeque::new()),
                events,
                lander: Arc::default(),
                rename,
                this: weak.clone(),
                last_pool_gen: AtomicU64::new(0),
                compacted_pool_gen: AtomicU64::new(0),
                compact_waits: AtomicU32::new(0),
            }
        }))
    }

    /// Locks the encoder state. The pool ops that were queued while someone else held it are applied first, in order, so
    /// the state never lacks a pool that the game registered before it flushed a frame.
    fn lock_gpu(&self) -> MutexGuard<'_, Gpu> {
        self.pool_ops.lock(&self.gpu)
    }

    /// Sets the pacer that learns about each presented frame. It is set once.
    pub fn set_pacer(&self, pacer: Arc<Pacer>) {
        let _ = self.pacer.set(pacer);
    }

    /// Waits for every encoded frame and updates counters.
    fn drain(&self) -> bool {
        let mut gpu = self.lock_gpu();
        let upto = self.encoded.load(Ordering::Acquire);
        let result = gpu.wait();
        drop(gpu);
        if let Ok(Some(stats)) = &result {
            self.screen
                .set_gpu_ms((stats.gpu_end_s - stats.gpu_start_s) * 1e3);
        }
        let (finished, _ok) = self.finish_batches(upto);
        self.write_counters(upto, &finished);
        self.done.fetch_max(upto, Ordering::AcqRel);
        result.is_ok()
    }

    pub(super) fn renamed_wait(&self, waited: u64, who: std::fmt::Arguments<'_>) {
        if !self.overlap {
            return;
        }
        self.rename.after_wait(
            waited,
            self.done.load(Ordering::Acquire),
            self.flushed.load(Ordering::Acquire),
            who,
        );
    }

    /// Keeps the timestamp reports and the GPU counters of a frame until the GPU is seen to finish it. The event
    /// signals among the reports went to [`events::EventSignals::hold`].
    fn hold_counters<E>(
        &self,
        fence: Fence,
        detail: &FrameDetail,
        result: &Result<EncodeReport, E>,
    ) {
        let counted = detail.reports.iter().any(|r| !r.is_event());
        let queried = result.as_ref().is_ok_and(|r| r.queries.is_some());
        if counted {
            locked(&self.counters).extend(
                detail
                    .reports
                    .iter()
                    .filter(|r| !r.is_event())
                    .map(|r| (fence.0, *r)),
            );
        }
        if let Some(q) = result.as_ref().ok().and_then(|r| r.queries.clone()) {
            locked(&self.queries).push((fence.0, q));
        }
        crate::gatediag::hold(fence.0);
        self.land_when_done(fence.0, counted || queried);
    }
}

impl GpuBackend {
    /// Serves one message on the encoder thread.
    fn serve(&self, msg: Msg) -> Reply {
        match msg {
            Msg::Job(mut job) => {
                let r = self.encode_job(&job);
                job.frame.clear();
                job.plan.clear();
                job.snapshot.clear();
                *locked(&self.frame_pool) = Some((
                    std::mem::replace(&mut job.frame, Frame::new()),
                    std::mem::take(&mut job.plan),
                ));
                *locked(&self.snap_pool) = Some(std::mem::take(&mut job.snapshot));
                self.dropper.drop_later(job);
                Reply::Job(r)
            }
            Msg::Present {
                present,
                origin_lower_left,
            } => {
                if let Err(e) = self.present_now(present, origin_lower_left) {
                    eprintln!("nxkit-gpu: the present failed on the encoder thread: {e}");
                }
                Reply::Done
            }
            Msg::Retire(id) => {
                self.lock_gpu().texture_destroyed(id);
                Reply::Done
            }
        }
    }

    /// Compacts adjacent and near-adjacent pool backings into contiguous arenas once registrations settle or 30 frames elapse.
    fn maybe_compact_pools(&self) {
        const COMPACT_GAP: u64 = 2u64 << 20;
        const COMPACT_MAX_BUF: u64 = 1024u64 << 20;
        const COMPACT_BUDGET: u64 = 512u64 << 20;
        let cur_gen = self.pools.current().generation();
        if cur_gen == 0 || cur_gen == self.compacted_pool_gen.load(Ordering::Relaxed) {
            return;
        }
        let prev = self.last_pool_gen.swap(cur_gen, Ordering::Relaxed);
        if prev != cur_gen && self.compact_waits.fetch_add(1, Ordering::Relaxed) < 30 {
            return;
        }
        self.compact_waits.store(0, Ordering::Relaxed);
        if !self.pools.has_compact_work(COMPACT_GAP, COMPACT_MAX_BUF) {
            self.compacted_pool_gen.store(cur_gen, Ordering::Relaxed);
            return;
        }
        self.drain();
        self.pools.drain_graveyard();
        if self
            .pools
            .compact(COMPACT_GAP, COMPACT_MAX_BUF, COMPACT_BUDGET)
            > 0
        {
            let next_gen = self.pools.current().generation();
            self.last_pool_gen.store(next_gen, Ordering::Relaxed);
            self.compact_waits.store(30, Ordering::Relaxed);
        } else {
            self.compacted_pool_gen.store(cur_gen, Ordering::Relaxed);
        }
    }

    /// Encodes a job and waits for the copy-back that its report asks for. The result tells the front end what to change
    /// in its table.
    fn encode_job(&self, job: &Job) -> Result<TableUpdate, String> {
        self.pools.drain_graveyard();
        self.maybe_compact_pools();
        let (result, submitted) = {
            let mut gpu = self.lock_gpu();
            let r = gpu.encode_frame(
                &job.frame,
                &job.plan,
                &job.snapshot,
                &job.pools,
                &job.detail,
                self.scale,
            );
            (r, gpu.last_submitted())
        };
        self.events
            .hold(job.fence.0, &job.detail.reports, submitted.as_ref());
        if let Some(b) = submitted {
            self.keep_batch(job.fence.0, b);
        }
        if let Ok(r) = &result
            && crate::diag("frame")
            && job.fence.0.is_multiple_of(60)
        {
            eprintln!(
                "DIAG frame copyback fence {} copied_back {}",
                job.fence.0,
                r.copied_back.len()
            );
        }
        self.hold_counters(job.fence, &job.detail, &result);
        self.encoded.fetch_max(job.fence.0, Ordering::AcqRel);
        let report = result.map_err(|e| e.to_string())?;
        let epoch = |id: &TexId| job.snapshot.record(*id).ok().map(|r| (*id, r.write_epoch));
        let wrote = report
            .deswizzled
            .iter()
            .chain(&report.gpu_wrote)
            .filter_map(&epoch)
            .collect();
        let synced = report.synced().iter().filter_map(&epoch).collect();
        if !report.copied_back.is_empty() {
            self.copied_fence.fetch_max(job.fence.0, Ordering::AcqRel);
            self.drain();
        }
        self.note_report(&report);
        Ok(TableUpdate { wrote, synced })
    }

    /// Encodes a frame on the calling thread and applies the report to the live table.
    fn flush_sync(
        &self,
        frame: &Frame,
        plan: &PassPlan,
        pools: &Arc<GuestPools>,
        fence: Fence,
        detail: &FrameDetail,
        cx: FlushCx<'_>,
    ) -> BackendResult<()> {
        let view = Live {
            table: &*cx.table,
            descriptors: cx.descriptors,
        };
        self.pools.drain_graveyard();
        self.maybe_compact_pools();
        let (result, submitted) = {
            let mut gpu = self.lock_gpu();
            let r = gpu.encode_frame(frame, plan, &view, pools, detail, self.scale);
            (r, gpu.last_submitted())
        };
        self.events
            .hold(fence.0, &detail.reports, submitted.as_ref());
        if let Some(b) = submitted {
            self.keep_batch(fence.0, b);
        }
        self.hold_counters(fence, detail, &result);
        self.encoded.fetch_max(fence.0, Ordering::AcqRel);
        let report = result.map_err(fail)?;
        // Only the state at the end of the frame is set: a texture that is synced in this frame is not first marked
        // as written. Nothing reads the state in between, and setting both every frame made every texture that is
        // copied back flip twice a frame, which defeated the alias cache of the table.
        if crate::diag("frame") && fence.0.is_multiple_of(60) {
            eprintln!(
                "DIAG frame copyback fence {} copied_back {} (sync)",
                fence.0,
                report.copied_back.len()
            );
        }
        if !report.copied_back.is_empty() {
            self.copied_fence.fetch_max(fence.0, Ordering::AcqRel);
            self.drain();
        }
        let synced = report.synced();
        let in_sync: crate::fastmap::FastSet<TexId> = synced.iter().copied().collect();
        for id in report.gpu_wrote.iter().filter(|id| !in_sync.contains(id)) {
            let _ = cx.table.gpu_wrote(*id);
        }
        for id in &synced {
            let _ = cx.table.synced(*id);
        }
        self.note_report(&report);
        Ok(())
    }

    /// Prints the diagnostics of a finished encode.
    fn note_report(&self, report: &EncodeReport) {
        let n = self.reports.fetch_add(1, Ordering::Relaxed);
        crate::pipelines::frame_done(n);
        if crate::diag("memory") && n.is_multiple_of(120) {
            // The device total counts the no-copy guest buffer at its whole length, touched or not, so it is shown
            // apart (`NXKIT_MEM_REPORT` of the host has the full split).
            let m = nxkit_metal::mem_stats();
            let mib = |v: u64| v / (1024 * 1024);
            eprintln!(
                "DIAG memory frame {n}: Metal {} MiB of which guest buffer {} MiB, textures {} MiB ({}), buffers {} MiB ({}), \
                 libraries {}, pipelines {}, resident allocations {}",
                mib(self.ctx.allocated_bytes()),
                mib(m.guest_bytes),
                mib(m.texture_bytes),
                m.textures,
                mib(m.buffer_bytes),
                m.buffers,
                m.libraries,
                m.pipelines,
                self.ctx.resident_count()
            );
        }
        if crate::diag("pools") && n.is_multiple_of(300) {
            let (direct, deferred) = self.pool_ops.counts();
            eprintln!(
                "DIAG pools frame {n}: pool ops applied at once {direct}, queued behind an encode {deferred}"
            );
        }
        let diag = self.diag.stats();
        if crate::diag("pixelall") && n.is_multiple_of(10) {
            let st = &report.stats;
            eprintln!(
                "DIAG pixelall frame {n} bar {:?} draws {} passes {}/{} created {} rescaled {} uploads {} copybacks {} skipped {} {:?}",
                crate::nobar_range(),
                st.draws,
                st.render_passes,
                st.compute_passes,
                st.textures_created,
                st.textures_rescaled,
                st.uploads,
                st.copybacks,
                st.skipped_total(),
                st.skipped
            );
        }
        if (report.stats.skipped_total() > 0 && n < 16) || (diag && n.is_multiple_of(30)) {
            eprintln!("nxkit-gpu: frame {n}: {:?}", report.stats);
        }
        if diag && n.is_multiple_of(30) {
            eprintln!("nxkit-gpu: {}", crate::pipelines::coverage::describe());
        }
        // The mesh and indirect draws: every 30 frames under `stats` or `mesh`, and the first frame that has any.
        let kinds = &report.stats.kinds;
        if !kinds.is_empty() {
            static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
            let first = FIRST.swap(false, Ordering::Relaxed);
            if first || ((diag || crate::diag("mesh")) && n.is_multiple_of(30)) {
                eprintln!(
                    "nxkit-gpu: frame {n}: mesh and indirect draws: {}",
                    kinds.describe()
                );
            }
        }
    }

    /// Drops the Metal texture of `id`, in the order of the frames: on the encoder thread when there is one.
    fn retire(&self, id: TexId) {
        match &self.enc {
            Some(enc) if enc.send(Msg::Retire(id)) => {}
            _ => self.lock_gpu().texture_destroyed(id),
        }
    }
}
