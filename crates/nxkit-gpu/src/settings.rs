//! What the host tells the encoder: [`GpuSettings`] from the settings of the title, and [`GpuEnv`] from the `NXKIT_*`
//! snapshot of the host (W27).

use std::path::PathBuf;

use nxkit_abi::env::{Env, Slot, SlotError};

use nxkit_metal::GobOrder;

/// The settings the encoder and the present path use.
#[derive(Clone, Debug)]
pub struct GpuSettings {
    /// The folder with the translated shaders (`<run>/shaders`).
    pub shader_dir: PathBuf,
    /// The Metal 4 pipeline archive to load, when the title uses one.
    pub archive: Option<PathBuf>,
    /// The folder of the archive shards (`<run>/pipelines`). Its index wins over `archive`, which Metal reads whole
    /// into memory.
    pub archive_shards: Option<PathBuf>,
    /// How many shards stay open at once. Zero picks the default of the Metal backend (32).
    pub open_shards: usize,
    /// Collect the pipelines that get built, so an archive can be written.
    pub collect_archive: bool,
    /// The threads that encode passes. Zero picks a number from the cores.
    pub threads: usize,
    /// The factor of the render size over the size the game asks for. 2.0 renders a 1080p game at 4K.
    pub scale: f32,
    /// Encode the frames on a thread of their own (`game.json` key `enc_thread`, on by default). The environment
    /// variable `NXKIT_ENC_THREAD=0` turns it off.
    pub enc_thread: bool,
    /// The order inside a GOB of the guest textures: [`GobOrder::Switch2`] for a game of the Switch 2.
    pub gob_order: GobOrder,
    /// A writable folder of the title for the runtime pipeline cache (see `pipelines/runtime.rs`), or none.
    pub runtime_cache: Option<PathBuf>,
    /// A number that changes with the app build: a runtime cache of another one is dropped.
    pub build_id: u64,
    /// The pipeline list that the build shipped in the app (`nxkit_pipestate::list::SHIPPED_LIST`), or none.
    pub shipped_list: Option<PathBuf>,
    /// The pipeline cache compiles the unspecialized pipeline of a base that the archive lacks and specializes it per
    /// colour state (`ArchiveConfig::compile_bases`): off unless `NXKIT_PIPELINE_BASES=1`. In Ocarina of Time every
    /// base was as rare as its pipelines (the vertex layout is part of it), an unspecialized compile took 0.1 to 10 s
    /// where the full compile took 1 to 6 ms, and text of the title screen went missing.
    pub compile_bases: bool,
    /// The pipeline cache specializes the unspecialized pipelines of the archive (`ArchiveConfig::exact_only` off):
    /// on unless `NXKIT_PIPELINE_SPECIALIZE=0`, which looks up and compiles exact pipelines only.
    pub specialize: bool,
    /// What the start shows while it makes the pipelines of the runtime cache (the host's loading screen).
    pub prewarm_screen: crate::prewarm_screen::ScreenHook,
    /// The hooks of the `frame` and `gateseq` traces for the batches, when one of them is on.
    pub batch_hooks: Option<nxkit_nvn::diag::BatchHooks>,
    /// The minimum stay of the presents that the host's refresh plan sets (timed presents).
    pub timed_present: std::sync::Arc<nxkit_metal::TimedPresent>,
    /// What the screen showed of the presents. The backend writes it, the NVN present reads it (W26).
    pub screen: std::sync::Arc<nxkit_nvn::screen::Screen>,
    /// How the present scales a picture that is smaller than the drawable (R70).
    pub present_upscale: nxkit_metal::PresentUpscale,
    /// The draws that the temporal upscale replaces (`temporal_upscale` of `game.json`, R72), or none.
    /// `NXKIT_TEMPORAL_UPSCALE=0` turns it off.
    pub temporal_upscale: Option<TemporalUpscale>,
    /// The meeting point with the control socket for the shader hot swap (W37), or none.
    pub shader_hub: Option<crate::ShaderHub>,
}

/// The draws of a game that the temporal upscale replaces and how it reads their inputs (R72, `tupscale`). The
/// fragment programs are named by their shader keys and the textures by their fragment texture slots.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalUpscale {
    /// The upscale draw: the first draw of its render pass. `slot` is the jittered picture of the input size. The
    /// scaler's picture goes to colour attachment 0 of its pass instead.
    pub upscale: DrawTexture,
    /// The draw whose bindings give the depth, the velocity and the view uniform buffer: the last one before the
    /// upscale draw.
    pub source: TemporalSource,
    /// The draws that are replaced by a copy of the texture at `slot` into colour attachment 0 of their pass. Each is
    /// the first draw of its pass.
    pub passthrough: Vec<DrawTexture>,
    /// Where the view uniform buffer keeps its values.
    pub view: ViewLayout,
    /// How a texel of the velocity texture turns into a velocity.
    pub velocity: VelocityCode,
    /// True when the depth is 1 at the near plane.
    pub depth_reversed: bool,
}

/// A draw by its fragment program and one of its fragment texture slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawTexture {
    /// The shader key of the fragment program.
    pub fragment: String,
    /// The fragment texture slot.
    pub slot: u32,
}

/// The draw that gives the inputs of the scaler besides the picture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalSource {
    /// The shader key of the fragment program.
    pub fragment: String,
    /// The fragment texture slot of the scene depth.
    pub depth_slot: u32,
    /// The fragment texture slot of the velocity.
    pub velocity_slot: u32,
    /// The uniform buffer that holds the view values.
    pub view: UboSlot,
}

/// A uniform buffer slot of one stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UboSlot {
    /// The stage.
    pub stage: crate::detail::Stage,
    /// The slot.
    pub slot: u32,
}

/// The byte offsets of the view values in their uniform buffer. The floats are little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewLayout {
    /// The matrix from this frame's clip space to the previous frame's, 16 floats by rows, for a row vector.
    pub clip_to_prev_clip: u32,
    /// The jitter of this frame in clip units (x, y), followed by the previous one.
    pub jitter: u32,
    /// The view size in pixels (x, y), followed by its inverse.
    pub view_size: u32,
}

/// The velocity `V = raw * scale + bias` of a texel `raw` of the velocity texture, in clip units, current minus
/// previous position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityCode {
    /// The factor per channel.
    pub scale: [f32; 2],
    /// The offset per channel.
    pub bias: [f32; 2],
    /// True when `V.y` points up, as clip space does.
    pub y_up: bool,
    /// True when a texel of exactly 0 in both channels has no velocity written, and the camera motion from the
    /// depth and the matrix stands in.
    pub zero_means_camera: bool,
}

/// [`GpuSettings::compile_bases`] from the settings of the host (`NXKIT_PIPELINE_BASES`).
pub fn pipeline_bases(env: &nxkit_abi::env::Env) -> bool {
    env.var("NXKIT_PIPELINE_BASES").is_ok_and(|v| v == "1")
}

/// [`GpuSettings::specialize`] from the settings of the host (`NXKIT_PIPELINE_SPECIALIZE`).
pub fn pipeline_specialize(env: &nxkit_abi::env::Env) -> bool {
    env.var("NXKIT_PIPELINE_SPECIALIZE")
        .map_or(true, |v| v != "0")
}

impl Default for GpuSettings {
    fn default() -> Self {
        Self {
            shader_dir: PathBuf::from("shaders"),
            archive: None,
            archive_shards: None,
            open_shards: 0,
            collect_archive: false,
            threads: 0,
            scale: 2.0,
            enc_thread: true,
            gob_order: GobOrder::Tegra,
            runtime_cache: None,
            build_id: 0,
            shipped_list: None,
            compile_bases: pipeline_bases(&Env::default()),
            specialize: pipeline_specialize(&Env::default()),
            prewarm_screen: crate::prewarm_screen::ScreenHook::default(),
            batch_hooks: None,
            timed_present: std::sync::Arc::default(),
            screen: std::sync::Arc::default(),
            present_upscale: nxkit_metal::PresentUpscale::MetalFx,
            temporal_upscale: None,
            shader_hub: None,
        }
    }
}

/// One native network's switches (`NXKIT_<NAME>`, `_COMPARE`, `_ANE`, `_ANE_CACHE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeNet {
    /// `NXKIT_<NAME>` (on unless `0`): the network runs natively.
    pub enabled: bool,
    /// `NXKIT_<NAME>_COMPARE=1`: the game's chain runs next to the plan on a sampled frame.
    pub compare: bool,
    /// `NXKIT_<NAME>_ANE` (on unless `0`): a network that can run on the Neural Engine does.
    pub ane: bool,
    /// `NXKIT_<NAME>_ANE_CACHE`: the folder of the compiled Core ML model.
    pub ane_cache: Option<String>,
}

impl Default for NativeNet {
    fn default() -> Self {
        NativeNet::from_env(&Env::default(), "")
    }
}

impl NativeNet {
    /// The names of the networks that have switches.
    pub const NAMES: [&'static str; 3] = ["ndve", "ndsr_scaled", "ndsr"];

    fn from_env(env: &Env, net: &str) -> Self {
        let name = |suffix: &str| format!("NXKIT_{}{suffix}", net.to_ascii_uppercase());
        NativeNet {
            enabled: env.var(name("")).map_or(true, |v| v != "0"),
            compare: env.var(name("_COMPARE")).is_ok_and(|v| v == "1"),
            ane: env.var(name("_ANE")).map_or(true, |v| v != "0"),
            ane_cache: env.var(name("_ANE_CACHE")).ok(),
        }
    }
}

/// The settings of the encoder from the `NXKIT_*` environment (W27): every key that the crate reads besides
/// [`GpuSettings`], its default and its parsing. The host builds them once ([`GpuEnv::from_env`]) and installs them
/// ([`install`]) before it builds the backend. The code of the crate reads them through `env()`.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuEnv {
    /// `NXKIT_COPYBACK` (on unless `0`): GPU-written textures in CPU pools are copied back.
    pub copyback: bool,
    /// `NXKIT_COPYBACK_MAX_MB` (128): the storage MiB that one frame may copy back.
    pub copyback_max_mb: u64,
    /// `NXKIT_GPU_BUFFER`: one no-copy Metal buffer per NVN memory pool (`pools`, the default) or one buffer over the whole
    /// guest range (`whole`). Only the pool pages are wired (`docs/design/gpu-buffer-per-pool.md`).
    pub gpu_buffer_pools: bool,
    /// `NXKIT_DIAG_DIR` (`/tmp/fmap`): where the diagnostics write files.
    pub diag_dir: PathBuf,
    /// `NXKIT_KNOB_FILE`: a file with more knobs, read every frame.
    pub knob_file: Option<PathBuf>,
    /// `NXKIT_SKIP_FILE`: a file with more programs to leave out.
    pub skip_file: Option<PathBuf>,
    /// `NXKIT_MEM_REPORT` is a number above 0: the memory report.
    pub mem_report: bool,
    /// `NXKIT_WALK_CACHE=1`: the walk caches its summaries.
    pub walk_cache: bool,
    /// `NXKIT_VERIFY_CACHE=1`: the walk checks each cached summary.
    pub verify_cache: bool,
    /// `NXKIT_TEX_EVICT` as given: the frames after which an unused texture is dropped.
    pub tex_evict: Option<String>,
    /// `NXKIT_TEX_SUPERSEDE` (on unless `0`).
    pub tex_supersede: bool,
    /// `NXKIT_TEX_INPLACE` (on unless `0`): textures over guest memory.
    pub tex_inplace: bool,
    /// The switches of the native networks, by name.
    pub native: Vec<(&'static str, NativeNet)>,
    /// `NXKIT_NATIVE_CACHE` (4): the plans that the native cache keeps.
    pub native_cache: usize,
    /// `NXKIT_STREAM_COMMIT` (on unless `0`): the first command buffers of a frame commit early.
    pub stream_commit: bool,
    /// `NXKIT_PIPELINE_THREADS` (above 0): the threads that compile pipelines, else from the cores.
    pub pipeline_threads: Option<usize>,
    /// `NXKIT_PIPELINE_QOS=initiated`: run background compile threads at user-initiated QoS instead of utility (E-cores).
    pub pipeline_qos_utility: bool,
    /// `NXKIT_PIPELINE_ASYNC` (on unless `0`): pipelines compile in the background.
    pub pipeline_async: bool,
    /// `NXKIT_PULL=1`: vertex pulling.
    pub pull: bool,
    /// `NXKIT_PIPELINE_CACHE` (on unless `0`): the runtime pipeline cache.
    pub pipeline_cache: bool,
    /// `NXKIT_PIPELINE_CACHE_MB` (512).
    pub pipeline_cache_mb: u64,
    /// `NXKIT_PIPELINE_CACHE_CAP` (8192; `0` = unbounded): maximum resident pipelines in memory per `PipelineCache`.
    pub pipeline_cache_cap: usize,
    /// `NXKIT_PIPELINE_CACHE_FLUSH` (30 s).
    pub pipeline_cache_flush: u64,
    /// `NXKIT_PIPELINE_CACHE_ROTATE` (1000).
    pub pipeline_cache_rotate: u64,
    /// `NXKIT_PIPELINE_PREWARM` (on unless `0`).
    pub pipeline_prewarm: bool,
    /// `NXKIT_PIPELINE_PREWARM_WAIT` (20 s).
    pub pipeline_prewarm_wait: u64,
    /// `NXKIT_SHARD_TRIM` (on unless `0`): the open shards close after the start.
    pub shard_trim: bool,
    /// `NXKIT_PIPELINE_RECORD` (on unless `0`): the runtime cache records the pipelines.
    pub pipeline_record: bool,
    /// `NXKIT_ENC_THREAD` (on unless `0`): encodes frames on a thread of their own.
    pub enc_thread: bool,
    /// `NXKIT_TEMPORAL_UPSCALE` (on unless `0`): the temporal upscale of `game.json` replaces the game's draws (R72).
    pub temporal_upscale: bool,
    /// `NXKIT_KPASS` (on unless `0`): runs eligible 1-draw `<= 512x512` render passes through `_bk` compute kernels.
    pub kpass: bool,
}

impl Default for GpuEnv {
    fn default() -> Self {
        GpuEnv::from_env(&Env::default())
    }
}

impl GpuEnv {
    /// The settings from the snapshot of the host.
    pub fn from_env(env: &Env) -> Self {
        let on = |k: &str| env.var(k).map_or(true, |v| v != "0");
        let one = |k: &str| env.var(k).is_ok_and(|v| v == "1");
        let not_zero = |k: &str| !env.var(k).is_ok_and(|v| v.trim() == "0");
        let num = |k: &str, d: u64| {
            env.var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(d)
        };
        GpuEnv {
            copyback: env.var("NXKIT_COPYBACK").map_or(true, |v| v.trim() != "0"),
            copyback_max_mb: env
                .var("NXKIT_COPYBACK_MAX_MB")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(128),
            gpu_buffer_pools: !env
                .var("NXKIT_GPU_BUFFER")
                .is_ok_and(|v| v.trim() == "whole"),
            diag_dir: env
                .var_os("NXKIT_DIAG_DIR")
                .map_or_else(|| PathBuf::from("/tmp/fmap"), PathBuf::from),
            knob_file: env.var_os("NXKIT_KNOB_FILE").map(PathBuf::from),
            skip_file: env.var_os("NXKIT_SKIP_FILE").map(Into::into),
            mem_report: env
                .var("NXKIT_MEM_REPORT")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .is_some_and(|s| s > 0.0),
            walk_cache: one("NXKIT_WALK_CACHE"),
            verify_cache: one("NXKIT_VERIFY_CACHE"),
            tex_evict: env.var("NXKIT_TEX_EVICT").ok(),
            tex_supersede: not_zero("NXKIT_TEX_SUPERSEDE"),
            tex_inplace: on("NXKIT_TEX_INPLACE"),
            native: NativeNet::NAMES
                .iter()
                .map(|n| (*n, NativeNet::from_env(env, n)))
                .collect(),
            native_cache: env
                .var("NXKIT_NATIVE_CACHE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4),
            stream_commit: !matches!(env.var("NXKIT_STREAM_COMMIT").as_deref(), Ok("0")),
            pipeline_threads: env
                .var("NXKIT_PIPELINE_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|n| *n > 0),
            pipeline_qos_utility: !env
                .var("NXKIT_PIPELINE_QOS")
                .is_ok_and(|v| v == "initiated"),
            pipeline_async: on("NXKIT_PIPELINE_ASYNC"),
            pull: env.var("NXKIT_PULL").ok().as_deref() == Some("1"),
            pipeline_cache: on("NXKIT_PIPELINE_CACHE"),
            pipeline_cache_mb: num("NXKIT_PIPELINE_CACHE_MB", 512),
            pipeline_cache_cap: env
                .var("NXKIT_PIPELINE_CACHE_CAP")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(8192),
            pipeline_cache_flush: num("NXKIT_PIPELINE_CACHE_FLUSH", 30),
            pipeline_cache_rotate: num("NXKIT_PIPELINE_CACHE_ROTATE", 1000),
            pipeline_prewarm: on("NXKIT_PIPELINE_PREWARM"),
            pipeline_prewarm_wait: num("NXKIT_PIPELINE_PREWARM_WAIT", 20),
            shard_trim: on("NXKIT_SHARD_TRIM"),
            pipeline_record: on("NXKIT_PIPELINE_RECORD"),
            enc_thread: not_zero("NXKIT_ENC_THREAD"),
            temporal_upscale: on("NXKIT_TEMPORAL_UPSCALE"),
            kpass: on("NXKIT_KPASS"),
        }
    }

    /// The switches of the native network `net` (the defaults for a network without switches).
    pub fn native(&self, net: &str) -> NativeNet {
        self.native
            .iter()
            .find(|(n, _)| *n == net)
            .map_or_else(NativeNet::default, |(_, s)| s.clone())
    }
}

pub(crate) use crate::gpulive::settings::{FsTrace, TexFilter};
pub use crate::gpulive::settings::{GpuLive, LIVE};
pub(crate) use crate::gpulive::settings::{live, skip_keys};

// Process-wide (W26): the switches deep in the encoder (the copy-back, the mirror, the diagnostics) have no context to
// carry the settings. The host installs them once at start.
static ENV: Slot<GpuEnv> = Slot::new("nxkit-gpu");

/// Installs the settings. The host calls it once, before it builds the backend.
pub fn install(env: GpuEnv) -> Result<(), SlotError> {
    ENV.install(env)
}

/// The installed settings (the defaults in a unit test).
pub(crate) fn env() -> &'static GpuEnv {
    ENV.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enc_thread_and_metalfx_are_on_by_default_with_opt_out() {
        let s = GpuSettings::default();
        assert!(s.enc_thread);
        assert_eq!(s.present_upscale, nxkit_metal::PresentUpscale::MetalFx);

        let d = GpuEnv::default();
        assert!(d.enc_thread);
        assert!(GpuEnv::from_env(&Env::from_pairs([("NXKIT_ENC_THREAD", "1")])).enc_thread);
        assert!(!GpuEnv::from_env(&Env::from_pairs([("NXKIT_ENC_THREAD", "0")])).enc_thread);
        assert!(!GpuEnv::from_env(&Env::from_pairs([("NXKIT_ENC_THREAD", " 0 ")])).enc_thread);
    }
}
