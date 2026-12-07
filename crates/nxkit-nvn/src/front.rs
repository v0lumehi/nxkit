//! The front end: the one object that the NVN entry points of the host call.
//!
//! The front end owns the resource table, the descriptor pools, the command buffers, the cache of recordings and the frame.
//! It turns guest addresses into GPU addresses through a [`GpuSpace`] and rejects addresses outside the mapping.
//! A command buffer writes its records into the command memory of the game, through [`GuestMem`].
//! A submit gives the summary of the recording under the state of the queue and appends its effects to the frame.
//! The frame is held until a present or until the CPU waits for the GPU. [`FrontEnd::end_frame`] counts the reason,
//! runs the pass analysis and keeps the frame for the backend. The next [`FrontEnd::begin_frame`] drops the frame
//! and keeps its memory.

mod predecode;
pub mod texlife;
use std::collections::HashMap;

use crate::analyse::Analyser;
use crate::cache::{CacheStats, RecCache};
use crate::cmdbuf::{CommandBuffer, CommandHandle};
use crate::decode::{Ctx, State, summary, summary_in_place};
use crate::descriptors::Descriptors;
use crate::error::{NvnError, Result};
use crate::frame::{Cmd, CmdStream, Frame};
use crate::layout::TextureDesc;
use crate::marks::MarkOp;
use crate::mem::GuestMem;
use crate::passes::PassPlan;
use crate::record::Record;
use crate::rendercond::RenderConds;
use crate::resource::{ResourceTable, TexId};
use crate::space::{GpuAddr, GpuSpace};
use crate::texlife::{Life, SCAN_EVERY};
use crate::tic::Tsc;

pub use crate::backend::FlushReason;

/// How often each reason ended a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlushStats {
    /// Frames that ended at a present.
    pub present: u64,
    /// Frames that a CPU wait ended early.
    pub cpu_wait: u64,
    /// Frames that the release of held submits by a CPU event signal ended early.
    pub release: u64,
    /// Frames that went to the GPU because an `nvnQueueFlush` found no other flush in time.
    pub queue: u64,
}

/// The memory callback of a game (`nvnCommandBufferSetMemoryCallback`). The host implements it
/// and keeps the callback data of the game inside.
pub trait MemoryCallback: std::fmt::Debug + Send {
    /// The command buffer `cb` needs `needed` more bytes. The result is a block as host address and length.
    /// None means that the game gives no memory.
    fn command_memory(&mut self, cb: usize, needed: u32) -> Option<(u64, u64)>;
}

/// How often the front end asks the callback for one record.
pub const MAX_CALLBACK_TRIES: u32 = 4;

#[derive(Debug)]
struct Callback {
    hook: Box<dyn MemoryCallback>,
    enabled: bool,
}

/// The NVN front end.
#[derive(Debug)]
pub struct FrontEnd<S: GpuSpace, M: GuestMem> {
    pub(crate) space: S,
    mem: M,
    pub(crate) table: ResourceTable,
    pub(crate) descriptors: Descriptors,
    buffers: Vec<CommandBuffer>,
    callbacks: HashMap<usize, Callback>,
    pub(crate) queues: HashMap<usize, State>,
    /// The render condition of each queue and the reports it reads.
    render: RenderConds,
    cache: RecCache,
    frame: Frame,
    plan: PassPlan,
    analyser: Analyser,
    flushes: FlushStats,
    hit: Vec<TexId>,
    /// The textures the game finalized while a pool slot still holds them, and their counts (`texlife.rs`).
    pub(crate) life: Life,
    pub(crate) dropped: Vec<TexId>,
}

impl<S: GpuSpace, M: GuestMem> FrontEnd<S, M> {
    /// A front end over a guest memory mapping.
    pub fn new(space: S, mem: M) -> Self {
        Self {
            space,
            mem,
            table: ResourceTable::new(),
            descriptors: Descriptors::new(),
            buffers: Vec::new(),
            callbacks: HashMap::new(),
            queues: HashMap::new(),
            render: RenderConds::new(),
            cache: RecCache::new(),
            frame: Frame::new(),
            plan: PassPlan::new(),
            analyser: Analyser::new(),
            life: Life::default(),
            dropped: Vec::new(),
            flushes: FlushStats::default(),
            hit: Vec::new(),
        }
    }

    /// The address space.
    pub fn space(&self) -> &S {
        &self.space
    }

    /// The guest memory.
    pub fn mem(&self) -> &M {
        &self.mem
    }

    /// The textures.
    pub fn resources(&self) -> &ResourceTable {
        &self.table
    }

    /// The textures, for the host to set flags.
    pub fn resources_mut(&mut self) -> &mut ResourceTable {
        &mut self.table
    }

    /// The descriptor pools.
    pub fn descriptors(&self) -> &Descriptors {
        &self.descriptors
    }

    /// The cache of recordings.
    pub fn cache(&self) -> &RecCache {
        &self.cache
    }

    /// The counters of the frame flushes.
    pub fn flushes(&self) -> FlushStats {
        self.flushes
    }

    /// The counters of the recording cache.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats
    }

    /// The GPU address of guest memory. This is `nvnMemoryPoolGetBufferAddress` and its relatives.
    pub fn gpu_address(&self, host: u64, len: u64) -> Result<GpuAddr> {
        self.space.gpu_address(host, len)
    }

    /// The record word of a texture: its GPU address tagged with its id (see [`crate::decode::tag_address`]).
    pub fn texture_address(&self, id: TexId) -> Result<u64> {
        Ok(crate::decode::tag_address(
            self.table.get(id)?.address.get(),
            id,
        ))
    }

    /// Creates a texture in guest memory. This is `nvnTextureInitialize`.
    pub fn create_texture(&mut self, desc: TextureDesc, host_address: u64) -> Result<TexId> {
        Ok(self.create_texture_shared(desc, host_address)?.0)
    }

    /// Creates a texture pool. This is `nvnTexturePoolInitialize`.
    pub fn add_texture_pool(&mut self, base: u32, count: u32, host_memory: u64) -> Result<()> {
        let bytes = u64::from(count) * crate::tic::HEADER_BYTES as u64;
        let memory = self.space.gpu_address(host_memory, bytes)?;
        self.descriptors.add_texture_pool(base, count, memory)
    }

    /// Creates a sampler pool. This is `nvnSamplerPoolInitialize`.
    pub fn add_sampler_pool(&mut self, base: u32, count: u32, host_memory: u64) -> Result<()> {
        let bytes = u64::from(count) * crate::tic::HEADER_BYTES as u64;
        let memory = self.space.gpu_address(host_memory, bytes)?;
        self.descriptors.add_sampler_pool(base, count, memory)
    }

    /// Registers a sampler. This is `nvnSamplerPoolRegisterSampler`.
    pub fn register_sampler(&mut self, id: u32, sampler: Tsc) -> Result<()> {
        self.descriptors.register_sampler(id, sampler)
    }

    fn buffer(&mut self, cb: usize) -> &mut CommandBuffer {
        if self.buffers.len() <= cb {
            self.buffers.resize_with(cb + 1, CommandBuffer::new);
        }
        &mut self.buffers[cb]
    }

    /// `nvnCommandBufferAddCommandMemory`. The block is at a host address.
    pub fn add_command_memory(&mut self, cb: usize, host: u64, len: u64) -> Result<()> {
        self.space.gpu_address(host, len)?;
        self.buffer(cb).add_command_memory(host, len)
    }

    /// `nvnCommandBufferFinalize`. The command buffer `cb` loses its memory blocks, its recording state and its
    /// callback, so the number can name another command buffer later.
    pub fn release_command_buffer(&mut self, cb: usize) {
        if let Some(b) = self.buffers.get_mut(cb) {
            *b = CommandBuffer::new();
        }
        self.callbacks.remove(&cb);
    }

    /// `nvnCommandBufferBeginRecording`.
    pub fn begin_recording(&mut self, cb: usize) -> Result<()> {
        self.buffer(cb).begin_recording()
    }

    /// `nvnCommandBufferSetMemoryCallback`. None removes the callback. A new callback is enabled.
    pub fn set_memory_callback(&mut self, cb: usize, hook: Option<Box<dyn MemoryCallback>>) {
        match hook {
            Some(hook) => {
                self.callbacks.insert(
                    cb,
                    Callback {
                        hook,
                        enabled: true,
                    },
                );
            }
            None => {
                self.callbacks.remove(&cb);
            }
        }
    }

    /// `nvnCommandBufferSetCommandMemoryCallbackEnabled`.
    pub fn set_memory_callback_enabled(&mut self, cb: usize, enabled: bool) {
        if let Some(c) = self.callbacks.get_mut(&cb) {
            c.enabled = enabled;
        }
    }

    /// Writes a record. When the command memory is full, the front end calls the memory callback of the game,
    /// adds the block that it gives and writes the record again, up to [`MAX_CALLBACK_TRIES`] times.
    /// Without an enabled callback, or when it gives no usable block, the error is [`NvnError::OutOfCommandMemory`].
    pub fn write(&mut self, cb: usize, rec: Record) -> Result<()> {
        self.buffer(cb);
        for _ in 0..MAX_CALLBACK_TRIES {
            let need = match self.buffers[cb].write(&mut self.mem, rec) {
                Err(NvnError::OutOfCommandMemory { need }) => need,
                other => return other,
            };
            let block = match self.callbacks.get_mut(&cb) {
                Some(c) if c.enabled => c.hook.command_memory(cb, need),
                _ => None,
            };
            let Some((host, len)) = block else {
                return Err(NvnError::OutOfCommandMemory { need });
            };
            self.add_command_memory(cb, host, len)?;
        }
        self.buffers[cb].write(&mut self.mem, rec)
    }

    /// `nvnCommandBufferEndRecording`. The summaries of the recordings that lived in this memory are dropped.
    pub fn end_recording(&mut self, cb: usize) -> Result<CommandHandle> {
        self.buffer(cb);
        let r = self.buffers[cb].end_recording(&mut self.mem)?;
        self.recorded(&r.spans);
        Ok(r.handle)
    }

    /// Drops the summaries of recordings that lived in these memory ranges. A recorder that owns its command buffer
    /// (the C ABI of `nxkit-rt`) calls this when it ends a recording, as [`FrontEnd::end_recording`] does.
    pub fn recorded(&mut self, spans: &[std::ops::Range<u64>]) {
        for s in spans {
            self.cache.invalidate(s.start, s.end);
        }
    }

    /// `nvnCommandBufferGetCommandMemoryUsed`.
    pub fn command_memory_used(&mut self, cb: usize) -> u64 {
        self.buffer(cb).used()
    }

    /// `nvnCommandBufferGetCommandMemoryFree`.
    pub fn command_memory_free(&mut self, cb: usize) -> u64 {
        self.buffer(cb).free()
    }

    /// `nvnQueueSubmitCommands` for one recording on queue 0. See [`FrontEnd::submit_on`].
    pub fn submit(&mut self, handle: CommandHandle) -> Result<()> {
        self.submit_on(0, handle)
    }

    /// `nvnQueueSubmitCommands` for one recording. `queue` numbers the queue. A queue that was not seen before starts
    /// with the default state. The summary comes from the cache when it holds. The effects go to the frame.
    ///
    /// The state that the recording leaves stays with the queue and is the inherited state of its next submit, as on
    /// the GPU. A recording that fails to decode leaves the state of the queue as it was.
    pub fn submit_on(&mut self, queue: usize, handle: CommandHandle) -> Result<()> {
        self.cache.scratch.invalidate_readers();
        let cx = Ctx {
            mem: &self.mem,
            table: &self.table,
            desc: &self.descriptors,
        };
        let inherited = self.queues.entry(queue).or_default();
        let t0 = std::time::Instant::now();
        let i = summary_in_place(&mut self.cache, &cx, handle.0, inherited, 0)?;
        decode_diag(
            t0.elapsed().as_nanos() as u64,
            self.cache.stats,
            self.table.counts(),
        );
        let s = self
            .cache
            .entry(handle.0, i)
            .ok_or(NvnError::BadRecord("summary is missing"))?;
        if verify_decode() {
            verify(&cx, handle.0, inherited, s)?;
        }
        let clock = crate::prof::Clock::start();
        inherited.apply(&s.delta);
        let base = self.frame.cmds.len() as u32;
        self.frame.append(&s.stream);
        let (space, mem) = (&self.space, &self.mem);
        self.render
            .apply(queue, base, &s.stream.marks, &mut self.frame, |addr| {
                crate::rendercond::read_gpu_u64(space, mem, addr)
            });
        if crate::prof::on() {
            let n = s.stream.cmds.len() as u64;
            let p = &mut self.cache.prof;
            p.cmds += n;
            p.ns_append += clock.ns();
            p.submits += 1;
            if p.submits >= crate::prof::REPORT_EVERY {
                eprintln!("nxkit-nvn: {}", p.describe());
                *p = Default::default();
            }
        }
        Ok(())
    }

    /// Decodes the recording at `handle` on `queue` as [`FrontEnd::submit_on`] does, but puts nothing into the frame: it
    /// returns the commands in pieces. A piece starts at each mark that orders queues whose index (among those marks,
    /// in the order of [`crate::decode::queue_marks`]) is in `cuts`, ascending. The state of the queue moves to the end
    /// of the recording at once: no other work of the queue comes between the pieces. [`FrontEnd::append_piece`] puts
    /// a piece into the frame.
    pub fn decode_pieces(
        &mut self,
        queue: usize,
        handle: CommandHandle,
        cuts: &[usize],
    ) -> Result<Vec<CmdStream>> {
        let cx = Ctx {
            mem: &self.mem,
            table: &self.table,
            desc: &self.descriptors,
        };
        let inherited = self.queues.entry(queue).or_default();
        let i = summary_in_place(&mut self.cache, &cx, handle.0, inherited, 0)?;
        let s = self
            .cache
            .entry(handle.0, i)
            .ok_or(NvnError::BadRecord("summary is missing"))?;
        inherited.apply(&s.delta);
        let stream = &s.stream;
        // The mark index and the command index where each piece starts.
        let mut starts = vec![(0usize, 0usize)];
        let mut nth = 0;
        for (k, m) in stream.marks.iter().enumerate() {
            if !m.op.orders_queues() {
                continue;
            }
            if cuts.contains(&nth) {
                starts.push((k, m.at as usize));
            }
            nth += 1;
        }
        starts.push((stream.marks.len(), stream.cmds.len()));
        Ok(starts
            .windows(2)
            .map(|w| stream.piece(w[0].1..w[1].1, w[0].0..w[1].0))
            .collect())
    }

    /// The marks of [`FrontEnd::queue_marks`] of one recording, with the place of each ([`crate::decode::queue_marks_at`]).
    pub fn queue_marks_at(
        &self,
        handle: CommandHandle,
        out: &mut Vec<(MarkOp, Vec<u64>)>,
    ) -> Result<()> {
        crate::decode::queue_marks_at(&self.mem, handle.0, out)
    }

    /// Puts a piece of [`FrontEnd::decode_pieces`] into the frame, with its render conditions.
    pub fn append_piece(&mut self, queue: usize, piece: &CmdStream) {
        let base = self.frame.cmds.len() as u32;
        self.frame.append(piece);
        let (space, mem) = (&self.space, &self.mem);
        self.render
            .apply(queue, base, &piece.marks, &mut self.frame, |addr| {
                crate::rendercond::read_gpu_u64(space, mem, addr)
            });
    }

    /// Adds the waits and signals between queues of `handles`, submitted in order on `queue`, to `out`, without
    /// submitting them: the host decides with them whether the submit waits for another queue. The marks come from a
    /// scan of the records ([`crate::decode::queue_marks`]), not from the summaries: the submit makes those later, beside
    /// the walk. The marks do not depend on the state of the queue.
    pub fn queue_marks(
        &mut self,
        _queue: usize,
        handles: &[CommandHandle],
        out: &mut Vec<MarkOp>,
    ) -> Result<()> {
        for h in handles {
            crate::decode::queue_marks_cached(&mut self.cache, &self.mem, h.0, out)?;
        }
        Ok(())
    }

    /// The counters and first evaluations of the render conditions.
    pub fn render_conds(&mut self) -> &mut RenderConds {
        &mut self.render
    }

    /// The state that the last submit of a queue left.
    pub fn queue_state(&self, queue: usize) -> Option<&State> {
        self.queues.get(&queue)
    }

    /// Forgets the state of a queue, for `nvnQueueFinalize`. The queue starts again with the default state.
    pub fn drop_queue(&mut self, queue: usize) {
        self.queues.remove(&queue);
        self.render.drop_queue(queue);
    }

    /// The game presents a texture with `nvnQueuePresentTexture`. This puts the present into the frame,
    /// behind the commands that were submitted before it.
    pub fn present(&mut self, texture: TexId) {
        self.frame.cmds.push(Cmd::Present(texture));
    }

    /// Puts a CPU read of `texture` into the frame (`nvnTextureReadTexels` of a texture that the GPU wrote last): the
    /// backend copies the texture back into guest memory after the work that the frame holds before it.
    pub fn cpu_read(&mut self, texture: TexId) {
        self.frame.cmds.push(Cmd::CpuRead(texture));
    }

    /// True when no command was submitted since the frame began.
    pub fn frame_is_empty(&self) -> bool {
        self.frame.cmds.is_empty()
    }

    /// The draws, dispatches and copies in the open frame, which is the work since the last flush.
    pub fn frame_work(&self) -> usize {
        self.frame_work_since(0)
    }

    /// The draws, dispatches and copies of the open frame from command `from` on: the work that the submits since the
    /// frame had `from` commands added.
    pub fn frame_work_since(&self, from: usize) -> usize {
        self.frame
            .cmds
            .iter()
            .skip(from)
            .filter(|c| {
                matches!(
                    c,
                    Cmd::Draw { .. } | Cmd::Dispatch { .. } | Cmd::Copy { .. } | Cmd::BufferCopy
                )
            })
            .count()
    }

    /// The open frame, to put commands into it without a recording. For the tests of the layers above.
    #[doc(hidden)]
    pub fn frame_mut(&mut self) -> &mut Frame {
        &mut self.frame
    }

    /// The frame ends. This runs the pass analysis and returns its result.
    pub fn end_frame(&mut self, reason: FlushReason) -> Result<&PassPlan> {
        match reason {
            FlushReason::Present => self.flushes.present += 1,
            FlushReason::CpuWait => self.flushes.cpu_wait += 1,
            FlushReason::Release => self.flushes.release += 1,
            FlushReason::Queue => self.flushes.queue += 1,
        }
        self.analyser
            .analyse(&self.frame, &self.table, &mut self.plan)?;
        crate::rendercond::frame_diag(&mut self.render, &self.frame);
        self.render.flushed();
        let f = self.flushes;
        let flushed = f.present + f.cpu_wait + f.release + f.queue;
        if flushed.is_multiple_of(SCAN_EVERY) {
            self.scan_outside_pools();
        }
        Ok(&self.plan)
    }

    /// The frame that the last `end_frame` analysed.
    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    /// The result of the last `end_frame`.
    pub fn plan(&self) -> &PassPlan {
        &self.plan
    }

    /// The parts that a flush hands to the backend: the frame, its plan, the textures and the descriptors.
    pub fn flush_parts(&mut self) -> (&Frame, &PassPlan, &mut ResourceTable, &Descriptors) {
        (&self.frame, &self.plan, &mut self.table, &self.descriptors)
    }

    /// Starts the next frame.
    pub fn begin_frame(&mut self) {
        self.frame.clear();
    }

    /// Tells that the guest wrote texels into host memory (`nvnTextureWriteTexels`). Every texture that overlaps is
    /// marked `GuestNewer`, also one that the GPU wrote last, and returned. The recordings in that memory lose their
    /// summaries.
    pub fn texels_written(&mut self, host: u64, len: u64) -> Result<&[TexId]> {
        let start = self.space.gpu_address(host, len)?;
        self.cache.invalidate(host, host.saturating_add(len));
        self.hit.clear();
        self.table.texels_written(start, len, &mut self.hit);
        Ok(&self.hit)
    }

    /// The game wrote `[host, host + len)` of guest memory (a flush of a mapped range). See
    /// [`ResourceTable::guest_wrote`].
    pub fn guest_wrote(&mut self, host: u64, len: u64) -> Result<&[TexId]> {
        let start = self.space.gpu_address(host, len)?;
        self.cache.invalidate(host, host.saturating_add(len));
        self.hit.clear();
        self.table.guest_wrote(start, len, &mut self.hit);
        Ok(&self.hit)
    }
}

/// `NXKIT_DIAG=stats`: the time of the decode of the submits and the counters of its cache, every 300 submits.
fn decode_diag(ns: u64, c: crate::cache::CacheStats, textures: (usize, usize)) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    static NS: AtomicU64 = AtomicU64::new(0);
    if !crate::diag::on("stats") {
        return;
    }
    let total = NS.fetch_add(ns, Ordering::Relaxed) + ns;
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(300) {
        NS.store(0, Ordering::Relaxed);
        eprintln!(
            "nxkit-nvn: decode {:.2} ms per submit (mean of 300), texture records {} ({} live), cache {c:?}",
            total as f64 / 300.0 / 1e6,
            textures.0,
            textures.1
        );
    }
}

/// `NXKIT_VERIFY_CACHE=1`: decodes every submitted recording again with an empty cache and
/// compares it with the summary that the cache gave. This is slow.
fn verify_decode() -> bool {
    crate::settings::settings().verify_cache
}

/// Fails when the cached summary differs from a fresh decode under the same inherited state.
fn verify<M: GuestMem>(
    cx: &Ctx<M>,
    handle: u64,
    inherited: &State,
    cached: &crate::decode::Summary,
) -> Result<()> {
    let mut fresh = RecCache::new();
    let i = summary(&mut fresh, cx, handle, inherited, 0)?;
    let Some(f) = fresh.entry(handle, i) else {
        return Ok(());
    };
    let same = f.stream.cmds == cached.stream.cmds
        && f.stream.lists == cached.stream.lists
        && f.stream.rt_sets == cached.stream.rt_sets
        && f.needs == cached.needs
        && f.delta == cached.delta
        && f.draws == cached.draws
        && f.blockers == cached.blockers;
    if !same {
        eprintln!(
            "nxkit-nvn: NXKIT_VERIFY_CACHE: the cached summary of recording {handle:#x} differs from a fresh decode"
        );
        return Err(NvnError::BadRecord(
            "cached summary differs from a fresh decode",
        ));
    }
    Ok(())
}
