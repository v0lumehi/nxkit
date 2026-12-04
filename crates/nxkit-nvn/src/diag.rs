//! Opt-in diagnostics that the crates of the GPU path share, and the render health report.
//!
//! `NXKIT_DIAG` is a comma separated list of categories (`all` turns every one on). It is live (W35): [`on`] reads the
//! value now, and a change of any live setting gives every rate limit of [`first`] its budget again. Every category,
//! knob and `NXKIT_*` variable is listed in `docs/diagnostics.md`.
//!
//! The health report (category `health`) answers "does everything render". Every place that drops, refuses or
//! degrades work counts it under a [`Reason`] with [`note`] or [`note_n`], always, at the cost of one relaxed atomic
//! add. With the category on, [`note`] keeps the first examples of each reason, and [`frame_end`] prints one block
//! every [`REPORT_EVERY`] frames, and one line the frame a reason shows up for the first time.

use std::fmt::{self, Write as _};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Whether `NXKIT_DIAG` names `cat` or `all`.
#[inline]
pub fn on(cat: &str) -> bool {
    // `None` for `all`, else the categories, parsed once by the settings (the call comes once per draw on some paths).
    match &crate::settings::live().diag {
        None => true,
        Some(list) => !list.is_empty() && list.iter().any(|c| c == cat),
    }
}

/// True for the first `max` calls with `counter` (at most 65535): the rate limit of a print that can come once per
/// draw or frame. The high 16 bits of the counter hold the live generation (W35), so a change of a live setting gives
/// the limit its budget again.
pub fn first(counter: &AtomicU32, max: u32) -> bool {
    let tag = ((nxkit_abi::live::generation() & 0xffff) as u32) << 16;
    let max = max.min(0xffff);
    let mut v = counter.load(Ordering::Relaxed);
    loop {
        let n = if v & 0xffff_0000 == tag {
            v & 0xffff
        } else {
            0
        };
        if n >= max {
            return false;
        }
        match counter.compare_exchange_weak(v, tag | (n + 1), Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => return true,
            Err(now) => v = now,
        }
    }
}

/// True when [`first`] with `counter` and `max` would still give true, without a use of the budget. Code reads the
/// counter of a rate limit only through these two functions, because its high bits hold the generation.
pub fn left(counter: &AtomicU32, max: u32) -> bool {
    let tag = ((nxkit_abi::live::generation() & 0xffff) as u32) << 16;
    let v = counter.load(Ordering::Relaxed);
    v & 0xffff_0000 != tag || v & 0xffff < max.min(0xffff)
}

/// True every `every`th call with `counter`, starting with the first.
pub fn every(counter: &AtomicU32, every: u32) -> bool {
    counter
        .fetch_add(1, Ordering::Relaxed)
        .is_multiple_of(every.max(1))
}

/// Whether the health report is on (`NXKIT_DIAG=health`).
pub fn health_on() -> bool {
    static ON: nxkit_abi::live::Memo = nxkit_abi::live::Memo::new();
    ON.flag(|| on("health"))
}

/// The frames between two health reports.
pub const REPORT_EVERY: u64 = 300;

/// The examples that the report keeps for each reason.
const EXAMPLES: usize = 3;

/// The longest example that the report keeps, in bytes.
const EXAMPLE_BYTES: usize = 160;

macro_rules! reasons {
    ($($(#[doc = $doc:literal])* $v:ident => $name:literal,)*) => {
        /// A kind of work that was dropped, refused or degraded. The name says where: `skip.*` are the draws, copies
        /// and dispatches that the encoder left out (`nxkit_gpu::Skip`), the others are the causes found on the way.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Reason { $($(#[doc = $doc])* $v,)* }

        impl Reason {
            /// Every reason, in report order.
            pub const ALL: &[Reason] = &[$(Reason::$v,)*];

            /// The short name of the report.
            pub fn name(self) -> &'static str {
                match self { $(Reason::$v => $name,)* }
            }
        }
    };
}

reasons! {
    /// Encoder: the frame has no detail for a command (`Skip::Detail`).
    SkipDetail => "skip.detail",
    /// Encoder: the shader library or the reflection is missing (`Skip::Program`).
    SkipProgram => "skip.program",
    /// Encoder: a binding kind that the encoder does not fill (`Skip::Binding`).
    SkipBinding => "skip.binding",
    /// Encoder: a primitive type without a Metal equivalent (`Skip::Primitive`).
    SkipPrimitive => "skip.primitive",
    /// Encoder: an index type without a Metal equivalent (`Skip::Index`).
    SkipIndex => "skip.index",
    /// Encoder: a vertex, texture or attachment format without a Metal equivalent (`Skip::Format`).
    SkipFormat => "skip.format",
    /// Encoder: the render targets cannot form a pass (`Skip::Target`).
    SkipTarget => "skip.target",
    /// Encoder: front and back faces are culled (`Skip::Cull`). The hardware draws nothing either, so it does not
    /// make the report unclean.
    SkipCull => "skip.cull",
    /// Encoder: a texture could not be created or resolved (`Skip::Texture`).
    SkipTexture => "skip.texture",
    /// Encoder: the pipeline did not compile (`Skip::Pipeline`).
    SkipPipeline => "skip.pipeline",
    /// Encoder: a buffer outside guest memory, or the scratch buffer is full (`Skip::Buffer`).
    SkipBuffer => "skip.buffer",
    /// Encoder: a copy, clear or buffer copy that cannot run: textures that do not match, or a buffer range outside one pool (`Skip::Copy`).
    SkipCopy => "skip.copy",
    /// Encoder: a texture upload or copy-back failed (`Skip::Transfer`).
    SkipTransfer => "skip.transfer",
    /// Encoder: Metal refused an encoded command (`Skip::Encode`).
    SkipEncode => "skip.encode",
    /// Encoder: the pipeline still compiles on a background thread, the draw waits for it (`Skip::Pending`). It is
    /// a draw that shows a frame or two late, not a loss.
    SkipPending => "skip.pending",
    /// Encoder: a draw whose vertex, task, mesh or fragment program key is listed in `NXKIT_SKIP_PROGRAMS` or
    /// `NXKIT_SKIP_FILE` (`Skip::Listed`). A debugging aid: the frame does not render correctly.
    SkipListed => "skip.listed",
    /// Encoder: a draw that reads its vertices from a transform feedback range whose capture the host does not run
    /// (`Skip::Feedback`): Xenoblade Chronicles 3's cloth and hair, simulated by a geometry shader with feedback.
    SkipFeedback => "skip.feedback",
    /// Walker: a draw record without draw arguments (an indirect or unknown draw kind), so the draw has no detail.
    DrawNoArgs => "walk.draw-no-args",
    /// Walker: a draw without a vertex stage in the bound program.
    DrawNoVertex => "walk.draw-no-vertex",
    /// Walker: a program stage that the encoder ignores (geometry, tessellation).
    StageIgnored => "walk.stage-ignored",
    /// Encoder: the device is in the depth mode 0 to 1 (`nvnDeviceSetDepthMode`), but the vertex or mesh function of a
    /// draw has no entry that keeps the clip depth (a pulling `_bp` library, or a library from before `main0_z`). The
    /// draw converts the depth as for -1 to 1 and its depth values are wrong.
    DepthModeIgnored => "pipe.depth-mode-ignored",
    /// Decoder: a texture handle or address of a recording names no texture.
    DecodeUnresolved => "decode.unresolved",
    /// Decoder: a record could not be read, the rest of the recording is lost.
    DecodeBadRecord => "decode.bad-record",
    /// Encoder: a texture handle has no descriptor or no texture record.
    HandleUnresolved => "tex.handle-unresolved",
    /// Encoder: the word of a bindless handle that a shader reads from a uniform buffer (`tex_ubo`, `samp_ubo`) is
    /// not readable: the slot is not bound, the offset lies past its end, or the guest memory cannot be read. The
    /// member reads the null texture and the default sampler.
    UboHandleUnread => "tex.ubo-handle-unread",
    /// Encoder: a texture format has no Metal equivalent.
    FormatUnsupported => "tex.format-unsupported",
    /// Encoder: Metal did not create a texture.
    TextureCreate => "tex.create-failed",
    /// Encoder: Metal did not create a texture view (a view between a compressed and an uncompressed format, a
    /// type that the texture cannot be seen as).
    ViewCreate => "tex.view-failed",
    /// Upload: the deswizzle of a block-linear texture failed or was refused.
    UploadFailed => "upload.failed",
    /// Upload: a pitch-linear texture was refused (layers, levels or a stride that the copy does not take).
    UploadLinearRefused => "upload.linear-refused",
    /// Upload: guest data that does not reach a scaled texture.
    UploadScaledLost => "upload.scaled-lost",
    /// Upload: guest data that reached a scaled texture through a staging texture and a GPU scale. This is not a
    /// loss. It shows how often the CPU writes a texture that the GPU renders at the scaled size.
    UploadScaled => "upload.scaled",
    /// Copy-back: a GPU-written texture in CPU-visible memory that is not copied back.
    CopybackRefused => "copyback.refused",
    /// Copy-back: a texture left out because the frame went over `NXKIT_COPYBACK_MAX_MB`.
    CopybackOverBudget => "copyback.over-budget",
    /// Shaders: a program that did not translate or load.
    ProgramFailed => "program.failed",
    /// Pipelines: a pipeline that the build's archive lacked (or there is none) and Metal compiled. The draw waits as
    /// `skip.pending`. It is a hitch, not a loss. `NXKIT_DIAG=stats` says why the archive missed.
    PipelineMiss => "pipeline.archive-miss",
    /// Pipelines: a render, compute or depth-stencil state that Metal did not build.
    PipelineFailed => "pipeline.failed",
    /// Shaders: a program refused for a binding kind the encoder does not fill. The example names the kind.
    BindingRefused => "binding.refused",
    /// Bindings: a storage image (`img`) written into an argument buffer. A count, not a loss.
    BindImg => "bind.img",
    /// Bindings: an `img` member with no usable image (nothing bound, or a texture a shader cannot write). It reads
    /// and writes nothing.
    ImgUnbound => "bind.img-unbound",
    /// Bindings: a uniform or storage buffer whose guest address lies in no memory pool. The shader reads the zero
    /// buffer instead.
    BindNoPool => "bind.no-pool",
    /// Bindings: the raw global memory table (`gmem_map`) bound. A count, not a loss.
    BindGmemMap => "bind.gmem-map",
    /// Bindings: a raw global memory write log (`gmem_log`) bound. A count, not a loss.
    BindGmemLog => "bind.gmem-log",
    /// Bindings: a texture pool table (`tex_pool`) written into an argument buffer. A count, not a loss.
    BindTexPool => "bind.tex-pool",
    /// Bindings: a sampler pool table (`samp_pool`) written into an argument buffer. A count, not a loss.
    BindSampPool => "bind.samp-pool",
    /// Raw global memory: memory pools that do not fit the 8191 entries of the table. Addresses in them are not
    /// reached.
    GmemPoolsOver => "gmem.pools-over",
    /// Raw global memory: a registered memory pool that the pool snapshot does not resolve. It is left out of the
    /// table, so raw loads into it read 0. The example gives the range.
    GmemPoolUnresolved => "gmem.pool-unresolved",
    /// Raw global memory: more draws and dispatches with a write log than the batch has logs. They share the last one.
    GmemLogsShared => "gmem.logs-shared",
    /// Raw global memory: pools that shaders wrote through raw pointers, learned from the logs. Not a loss.
    GmemPoolWritten => "gmem.pool-written",
    /// Texture pool: the IDs that shaders read through the pool table and that the host has to fill (the IDs marked in
    /// the bitmap in the last two sweeps), counted for each frame that has a pool binding. A count, not a loss.
    PoolWanted => "pool.wanted",
    /// Texture pool: elements of the table written because a shader marked their ID. A count, not a loss.
    PoolFilled => "pool.filled",
    /// Texture pool: a marked ID with no live texture (no slot in the pool, or a texture that is gone). Its element is 0
    /// and the shader reads the null texture. The example names an ID.
    PoolUnresolved => "pool.unresolved",
    /// Texture pool: elements set to 0 because the Metal texture behind them was dropped or replaced. A count, not a
    /// loss: the next frame fills a wanted ID again.
    PoolCleared => "pool.cleared",
    /// Buffer copies and fills (`CopyBufferToBuffer`, `ClearBuffer`) that the GPU ran. A count, not a loss.
    BufferOps => "copy.buffer-ops",
    /// Buffer copies whose ranges overlap. One GPU thread runs them in order, which is slow for a large range. A
    /// count, not a loss.
    BufferOpsSerial => "copy.buffer-serial",
    /// Texture copies with a destination region of another size than the source region that the GPU ran as a
    /// stretch, counted per layer. A count, not a loss.
    CopyScaled => "copy.scaled",
    /// The stretched copies among them that filtered linearly (`NVN_COPY_FLAGS_LINEAR_FILTER_BIT`). A count, not a
    /// loss.
    CopyScaledLinear => "copy.scaled-linear",
    /// Texture copies with `MIRROR_X` or `MIRROR_Y` that the mirroring kernel cannot take (depth, stencil, compressed
    /// or 3D textures, or textures a shader cannot read or write). A copy of an equal size runs as a blit without the
    /// mirror. The example names the textures and the reason.
    CopyMirrorLost => "copy.mirror-lost",
    /// Overlap: ranges of storage buffers that the GPU read and wrote from a copy of their own in this frame's batch
    /// slot (`nxkit-gpu` `rename`), counted per range and frame. A count, not a loss.
    OverlapRenamed => "overlap.renamed",
    /// Overlap: 32-bit words of a renamed range that the GPU changed and that went back into guest memory when the CPU
    /// waited for the frame. A count, not a loss.
    OverlapWritebackWords => "overlap.writeback-words",
    /// Overlap: words of a renamed range that the GPU changed and that did not go back, because the CPU had written
    /// the word since the frame was flushed. A count, not a loss.
    OverlapWritebackSkipped => "overlap.writeback-skipped",
    /// Overlap: a learned range that this frame did not rename (another binding, a copy, a buffer of another kind or a
    /// raw global write meets it). It is bound as before. A count, not a loss.
    OverlapRenameExcluded => "overlap.rename-excluded",
    /// Overlap: bytes of snapshots (read-only ranges that the CPU writes while a frame runs) copied at the flush of a
    /// frame. A count, not a loss.
    OverlapSnapshotBytes => "overlap.snapshot-bytes",
    /// Overlap: snapshots that a frame did not copy because the bytes of its snapshots went over the budget of a frame
    /// (8 MiB). They are bound to guest memory as before.
    OverlapSnapshotOverBudget => "overlap.snapshot-over-budget",
    /// Overlap: merge ranges (written by the GPU and, in other words, by the CPU while a frame runs) that a frame bound
    /// to a copy that the GPU fills and merges back, counted per range and frame. A count, not a loss.
    OverlapMergeRanges => "overlap.merge-ranges",
    /// Overlap: ranges whose words that the CPU writes in flight and words that the GPU writes overlap. The wait for a
    /// frame that binds one is a full wait. Counted once per range.
    OverlapMergeConflict => "overlap.merge-conflict",
    /// Overlap: a range that two bindings (programs or slots) need in ways that cannot be combined (a merge and a
    /// renamed range). The wait for a frame that binds it is a full one. A count, not a loss.
    OverlapKeyDisagree => "overlap.key-disagree",
}

impl Reason {
    /// False for a reason that counts work that the hardware does not do either.
    pub fn is_loss(self) -> bool {
        self != Reason::SkipCull
            && self != Reason::SkipPending
            && self != Reason::UploadScaled
            && self != Reason::PipelineMiss
            && self != Reason::BindImg
            && self != Reason::BindGmemMap
            && self != Reason::BindGmemLog
            && self != Reason::BindTexPool
            && self != Reason::BindSampPool
            && self != Reason::PoolWanted
            && self != Reason::PoolFilled
            && self != Reason::PoolCleared
            && self != Reason::GmemPoolWritten
            && self != Reason::BufferOps
            && self != Reason::BufferOpsSerial
            && self != Reason::CopyScaled
            && self != Reason::CopyScaledLinear
            && self != Reason::OverlapRenamed
            && self != Reason::OverlapWritebackWords
            && self != Reason::OverlapWritebackSkipped
            && self != Reason::OverlapRenameExcluded
            && self != Reason::OverlapSnapshotBytes
            && self != Reason::OverlapMergeRanges
            && self != Reason::OverlapKeyDisagree
    }
}

const N: usize = Reason::ALL.len();

/// The counters since the start, and their values at the last report.
struct Counters {
    total: [AtomicU64; N],
    reported: [AtomicU64; N],
}

static COUNTERS: Counters = Counters {
    total: [const { AtomicU64::new(0) }; N],
    reported: [const { AtomicU64::new(0) }; N],
};

/// The first examples of each reason.
static SAMPLES: Mutex<Vec<Vec<String>>> = Mutex::new(Vec::new());

/// Counts one dropped piece of work. With the report on, `example` (format, size, shader key) is kept for the first
/// few of each reason. It is only formatted then.
pub fn note(why: Reason, example: fmt::Arguments<'_>) {
    note_n(why, 1);
    if health_on() {
        keep(why, example);
    }
}

/// Keeps `example` for `why` without counting: for a reason that is counted elsewhere, as the skips are from the
/// counters of the encoder.
pub fn example(why: Reason, example: fmt::Arguments<'_>) {
    if health_on() {
        keep(why, example);
    }
}

/// Counts `n` dropped pieces of work without an example.
pub fn note_n(why: Reason, n: u64) {
    if n != 0 {
        COUNTERS.total[why as usize].fetch_add(n, Ordering::Relaxed);
    }
}

fn keep(why: Reason, example: fmt::Arguments<'_>) {
    let Ok(mut s) = SAMPLES.lock() else { return };
    if s.len() < N {
        s.resize_with(N, Vec::new);
    }
    let list = &mut s[why as usize];
    if list.len() < EXAMPLES {
        let mut text = example.to_string();
        if text.len() > EXAMPLE_BYTES {
            let end = (0..=EXAMPLE_BYTES)
                .rev()
                .find(|i| text.is_char_boundary(*i))
                .unwrap_or(0);
            text.truncate(end);
            text.push_str("...");
        }
        if !text.is_empty() && !list.contains(&text) {
            list.push(text);
        }
    }
}

/// The count of `why` since the start.
pub fn total(why: Reason) -> u64 {
    COUNTERS.total[why as usize].load(Ordering::Relaxed)
}

/// Ends frame `frame` for the report. It prints the full report every [`REPORT_EVERY`] frames and a short one when a
/// reason counts for the first time. Without `NXKIT_DIAG=health` it does nothing.
pub fn frame_end(frame: u64) {
    if !health_on() {
        return;
    }
    let fresh = Reason::ALL
        .iter()
        .any(|r| COUNTERS.reported[*r as usize].load(Ordering::Relaxed) == 0 && total(*r) != 0);
    if fresh || frame.is_multiple_of(REPORT_EVERY) {
        eprint!("{}", report(frame));
    }
}

/// The report of frame `frame`, and the counters move on to the next report. See `docs/diagnostics.md`.
pub fn report(frame: u64) -> String {
    let samples = SAMPLES.lock().map(|s| s.clone()).unwrap_or_default();
    let mut out = String::new();
    let mut lines = 0;
    for r in Reason::ALL {
        let total = total(*r);
        let before = COUNTERS.reported[*r as usize].swap(total, Ordering::Relaxed);
        if total == 0 {
            continue;
        }
        lines += 1;
        let new = if before == 0 { " NEW" } else { "" };
        let _ = write!(
            out,
            "health:   {:<24} {:>10} {:>10}{new}",
            r.name(),
            total - before,
            total
        );
        if let Some(ex) = samples.get(*r as usize).filter(|e| !e.is_empty()) {
            let _ = write!(out, "  e.g. {}", ex.join(" | "));
        }
        out.push('\n');
    }
    if lines == 0 {
        return format!("health: clean (frame {frame})\n");
    }
    let losses = Reason::ALL.iter().any(|r| r.is_loss() && total(*r) != 0);
    let head = if losses {
        "work was dropped"
    } else {
        "clean apart from culled draws"
    };
    format!(
        "health: frame {frame}: {head}\nhealth:   {:<24} {:>10} {:>10}\n{out}",
        "reason", "since last", "total"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reason_has_a_distinct_name() {
        let mut names: Vec<_> = Reason::ALL.iter().map(|r| r.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Reason::ALL.len());
    }

    #[test]
    fn the_report_lists_the_counted_reasons_with_the_change_since_the_last_report() {
        note_n(Reason::UploadLinearRefused, 3);
        let text = report(300);
        assert!(text.contains("upload.linear-refused"), "{text}");
        assert!(text.contains("NEW"), "{text}");
        let again = report(600);
        assert!(again.contains("upload.linear-refused"), "{again}");
        assert!(
            !again
                .lines()
                .any(|l| l.contains("upload.linear-refused") && l.contains("NEW")),
            "{again}"
        );
    }
}

/// Hooks that the encoder's backend calls for the traces `frame` and `gateseq`: a batch was kept for a fence, a batch was
/// committed and a batch completed on the GPU. The host passes them to the backend when it makes it (W26).
#[derive(Clone, Copy, Debug)]
pub struct BatchHooks {
    /// `(fence, batch number)`: the batch of a flush was committed.
    pub kept: fn(u64, u64),
    /// `(batch number, command buffers, GPU start, GPU end)` with the times in seconds of the host clock
    /// (`CACurrentMediaTime`).
    pub done: fn(u64, usize, f64, f64),
    /// `(batch number, host clock in ns)`: a command buffer group of a batch was committed (`CLOCK_UPTIME_RAW`). The first
    /// call for a batch is its first commit, the last call is its last commit.
    pub committed: fn(u64, u64),
}
