//! Pipelines keyed by their translated state (R1, R17).
//!
//! The key is a hash of everything that goes into the Metal pipeline descriptor: the two shader keys, the colour
//! targets with their blend state and write mask, the vertex layout (none when the vertex function pulls its inputs,
//! `crate::pull`), the topology class, the sample count and the alpha-to-coverage flag. Two draws with the same
//! translated state share one pipeline, however different their NVN state was. The depth and stencil state is a
//! separate object that Metal binds per draw and not per pipeline.

mod builds;
mod carry;
pub(crate) mod coverage;
mod keys;
mod memo;
mod prewarm;
mod record;
mod render;
mod runtime;
mod stats;
#[cfg(test)]
mod tests;

pub(crate) use crate::prewarm_screen::{PrewarmScreen, ScreenHook};
pub(crate) use keys::KEY_SCHEME;
pub(crate) use render::layered;
pub use runtime::flush_runtime_cache;
pub(crate) use runtime::lookup_archives as runtime_lookup_archives;
pub(crate) use runtime::plan as runtime_plan;
pub(crate) use stats::frame_done;

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use nxkit_metal::{
    ArchiveConfig, ComputePipeline, Context, DepthStencilDesc, DepthStencilState, Format,
    MeshPipelineDesc, PipelineCache, RenderPipeline, RenderPipelineDesc, ShaderLibrary, Source,
    TopologyClass,
};

use crate::detail::{AttributeDetail, BlendDetail, DrawDetail, ProgramRef};
use crate::programs::StageProgram;
use crate::skip::Skip;
use crate::translate;

use builds::{Builds, Job, JobKind, MeshJob, RenderJob, async_on};
use keys::{MeshKey, RenderKey, compute_key_with, mesh_key, point_size_key, render_key};
use memo::{LAST_DEPTH, LAST_MESH_PIPELINE, LAST_PIPELINE};

/// Counts a pipeline that Metal did not build for the health report and prints it under the `pipe` category (at most
/// 300 lines). Gives back `Skip::Pipeline`.
fn pipe_failed(what: std::fmt::Arguments<'_>) -> Skip {
    static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    nxkit_nvn::diag::note(nxkit_nvn::diag::Reason::PipelineFailed, what);
    if crate::diag("pipe") && crate::diag::first(&SHOWN, 300) {
        eprintln!("DIAG pipe {what}");
    }
    Skip::Pipeline
}

/// The formats of the colour attachments of a pass by slot, and its sample count.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Targets {
    /// The format of each colour slot. A slot without attachment is `None`.
    pub(crate) colors: Vec<Option<Format>>,
    /// The sample count of the attachments.
    pub(crate) samples: u32,
}

/// A map with the fast hasher. The keys of these maps are not attacker controlled.
type FastMap<K, V> = HashMap<K, V, foldhash::fast::RandomState>;
type FastSet<K> = HashSet<K, foldhash::fast::RandomState>;

/// The numbers of the [`Pipelines`] made so far, which tell the thread memos apart.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// The pipeline cache and the depth and stencil states.
pub(crate) struct Pipelines {
    id: u64,
    ctx: Context,
    cache: Arc<PipelineCache>,
    depth: Mutex<FastMap<DepthStencilDesc, DepthStencilState>>,
    flat: Mutex<Option<ShaderLibrary>>,
    /// The shader of the `paint` knobs.
    paint: Mutex<Option<ShaderLibrary>>,
    /// The libraries of the host's own kernels, by name.
    host: Mutex<FastMap<&'static str, ShaderLibrary>>,
    topology_fallbacks: Arc<Mutex<FastSet<u64>>>,
    has_topology_fallbacks: Arc<AtomicBool>,
    /// Render pipelines that compile on the background threads, and those that failed there.
    builds: Arc<Builds>,
    /// The device's depth mode is 0 to 1 (`NVN_DEPTH_MODE_NEAR_IS_ZERO`): the vertex and mesh functions keep the clip
    /// depth (`main0_z`) instead of converting the -1 to 1 depth of the default mode.
    depth_zero_to_one: AtomicBool,
    /// When true (offline replay), always compile missing pipelines synchronously instead of queueing async jobs.
    sync_only: AtomicBool,
    /// When true (`Whole` buffer without `overlap`), specialize `dm_gmem_flat` functions to `true`.
    gmem_flat: AtomicBool,
    /// When true (replay or steady-state frame), specialize `dm_pool_nomark` functions to `true`.
    pool_nomark: AtomicBool,
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        self.builds.close();
    }
}

/// The key of a pipeline whose vertex or fragment library was swapped at run time (W37): the key of the shipped state
/// mixed with the numbers of the swaps. A new swap is a new key, so the pipeline is built again.
pub(super) fn swapped_key(key: u64, vertex: u32, fragment: u32) -> u64 {
    let mut h = DefaultHasher::new();
    (key, "swap", vertex, fragment).hash(&mut h);
    h.finish()
}

/// The point size fallback of [`build_render`] has this key.
const FALLBACK_KEY: u64 = 0x9e37_79b9_7f4a_7c15;

/// Whether the pipeline `key` of the vertex function `vertex` (its [`point_size_key`]) is built without a class.
fn falls_back(
    has_fallbacks: &AtomicBool,
    fallbacks: &Mutex<FastSet<u64>>,
    key: u64,
    vertex: u64,
) -> bool {
    if !has_fallbacks.load(Ordering::Acquire) {
        return false;
    }
    let set = fallbacks.lock().unwrap_or_else(PoisonError::into_inner);
    set.contains(&key) || set.contains(&vertex)
}

/// Builds a render pipeline. NVN writes the point size of every draw; Metal refuses a point size write for a line or
/// triangle class, so such a pipeline is built again without a class. The key and the vertex function (`vertex`, its
/// [`point_size_key`]) are remembered in `fallbacks`: each refused compile costs as much as a good one, and a vertex
/// function used with many states paid one per state before.
fn build_render(
    cache: &PipelineCache,
    has_fallbacks: &AtomicBool,
    fallbacks: &Mutex<FastSet<u64>>,
    key: u64,
    vertex: u64,
    desc: &mut RenderPipelineDesc<'_>,
) -> Result<(RenderPipeline, Source), nxkit_metal::MetalError> {
    let built = build_render_uncounted(cache, has_fallbacks, fallbacks, key, vertex, desc);
    if let Ok((_, source)) = &built
        && record::armed()
    {
        let fb = desc.topology != TopologyClass::Point
            && falls_back(has_fallbacks, fallbacks, key, vertex);
        record::render(key, vertex, fb, desc, *source);
    }
    built
}

fn build_render_uncounted(
    cache: &PipelineCache,
    has_fallbacks: &AtomicBool,
    fallbacks: &Mutex<FastSet<u64>>,
    key: u64,
    vertex: u64,
    desc: &mut RenderPipelineDesc<'_>,
) -> Result<(RenderPipeline, Source), nxkit_metal::MetalError> {
    if desc.topology != TopologyClass::Point && falls_back(has_fallbacks, fallbacks, key, vertex) {
        desc.topology = TopologyClass::Unspecified;
        return cache.render_traced(key ^ FALLBACK_KEY, desc);
    }
    cache.render_traced(key, desc).or_else(|e| {
        if desc.topology == TopologyClass::Point || !e.to_string().contains("point size") {
            return Err(e);
        }
        desc.topology = TopologyClass::Unspecified;
        let pipeline = cache.render_traced(key ^ FALLBACK_KEY, desc)?;
        // Remember the successful variant. Retrying the rejected descriptor for every draw invokes the Metal compiler
        // thousands of times per frame even though the fallback itself is cached.
        let mut set = fallbacks.lock().unwrap_or_else(PoisonError::into_inner);
        set.insert(key);
        set.insert(vertex);
        has_fallbacks.store(true, Ordering::Release);
        Ok(pipeline)
    })
}

impl Pipelines {
    pub(crate) fn new(
        ctx: &Context,
        archive: &ArchiveConfig,
    ) -> Result<Self, nxkit_metal::MetalError> {
        let cache = Arc::new(PipelineCache::new(ctx, archive)?);
        stats::watch(&cache);
        Ok(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            ctx: ctx.clone(),
            cache,
            depth: Mutex::new(FastMap::default()),
            flat: Mutex::new(None),
            paint: Mutex::new(None),
            host: Mutex::new(FastMap::default()),
            topology_fallbacks: Arc::new(Mutex::new(FastSet::default())),
            has_topology_fallbacks: Arc::new(AtomicBool::new(false)),
            builds: Arc::new(Builds::default()),
            depth_zero_to_one: AtomicBool::new(false),
            sync_only: AtomicBool::new(false),
            gmem_flat: AtomicBool::new(false),
            pool_nomark: AtomicBool::new(false),
        })
    }

    /// Forces synchronous compilation for missing pipelines when `on` is true (used by offline replay).
    pub(crate) fn set_sync_only(&self, on: bool) {
        self.sync_only.store(on, Ordering::Relaxed);
    }

    /// Sets `dm_gmem_flat` specialization for shaders with `"gmem_flat_fc": true` (`Whole` buffer without `overlap`).
    pub(crate) fn set_gmem_flat(&self, on: bool) {
        self.gmem_flat.store(on, Ordering::Relaxed);
    }

    /// Sets `dm_pool_nomark` specialization for shaders with `"pool_nomark_fc": true`.
    pub(crate) fn set_pool_nomark(&self, on: bool) {
        self.pool_nomark.store(on, Ordering::Relaxed);
    }

    /// Specialization value of `dm_gmem_flat` for `p`: `Some(flag)` when `p` declares it, else `None`.
    pub(super) fn stage_gmem_flat(&self, p: &StageProgram) -> Option<bool> {
        p.gmem_flat_fc
            .then(|| self.gmem_flat.load(Ordering::Relaxed))
    }

    /// Specialization value of `dm_pool_nomark` for `p`: `Some(flag)` when `p` declares it, else `None`.
    pub(super) fn stage_pool_nomark(&self, p: &StageProgram) -> Option<bool> {
        p.pool_nomark_fc
            .then(|| self.pool_nomark.load(Ordering::Relaxed))
    }

    /// Specialization value of `dm_no_border` for `p`: `Some(true)` when `p` declares it, else `None`.
    pub(super) fn stage_no_border(&self, p: &StageProgram) -> Option<bool> {
        p.no_border_fc.then_some(true)
    }

    /// Sets the depth mode of the device (`nvnDeviceSetDepthMode`): `true` for 0 to 1. The draws after it take the
    /// vertex and mesh functions of that mode.
    pub(crate) fn set_depth_zero_to_one(&self, on: bool) {
        self.depth_zero_to_one.store(on, Ordering::Relaxed);
    }

    /// The depth mode of the device is 0 to 1.
    pub(crate) fn depth_zero_to_one(&self) -> bool {
        self.depth_zero_to_one.load(Ordering::Relaxed)
    }

    /// The cache that the deswizzle kernels and compute pipelines share.
    pub(crate) fn cache(&self) -> &PipelineCache {
        &self.cache
    }

    /// The number of pipelines made and found so far.
    pub(crate) fn counts(&self) -> (u64, u64) {
        (self.cache.builds(), self.cache.hits())
    }

    /// The compute pipeline of one of the host's own kernels: `entry` of the MSL `source`, compiled once under `name`.
    pub(crate) fn host_compute(
        &self,
        name: &'static str,
        source: &str,
        entry: &str,
    ) -> Result<ComputePipeline, Skip> {
        let lib = {
            let mut libs = self.host.lock().unwrap_or_else(PoisonError::into_inner);
            match libs.get(name) {
                Some(l) => l.clone(),
                None => {
                    let l = ShaderLibrary::from_source(&self.ctx, name, source)
                        .map_err(|e| pipe_failed(format_args!("host kernel {name}: {e}")))?;
                    libs.insert(name, l.clone());
                    l
                }
            }
        };
        let mut h = DefaultHasher::new();
        ("host", name, entry).hash(&mut h);
        self.cache
            .compute(h.finish(), &lib, entry)
            .map_err(|e| pipe_failed(format_args!("host kernel {name}: {e}")))
    }

    /// A render pipeline of the host's own shaders: `vertex` and `fragment` of the MSL `source`, compiled once under
    /// `name`, for the colour targets `colors` and `samples` samples. `key` tells the pipelines of one library apart.
    pub(crate) fn host_render(
        &self,
        name: &'static str,
        source: &str,
        (vertex, fragment): (&str, Option<&str>),
        colors: Vec<Option<nxkit_metal::ColorTarget>>,
        samples: u32,
        key: u64,
    ) -> Result<RenderPipeline, Skip> {
        let lib = {
            let mut libs = self.host.lock().unwrap_or_else(PoisonError::into_inner);
            match libs.get(name) {
                Some(l) => l.clone(),
                None => {
                    let l = ShaderLibrary::from_source(&self.ctx, name, source)
                        .map_err(|e| pipe_failed(format_args!("host shaders {name}: {e}")))?;
                    libs.insert(name, l.clone());
                    l
                }
            }
        };
        let mut desc = RenderPipelineDesc::new((&lib, vertex), fragment.map(|f| (&lib, f)), &[]);
        desc.colors = colors;
        desc.sample_count = samples;
        let mut h = DefaultHasher::new();
        ("host render", name, key).hash(&mut h);
        self.cache
            .render(h.finish(), &desc)
            .map_err(|e| pipe_failed(format_args!("host render {name}: {e}")))
    }

    /// The compute pipeline of a `_bk` kpass variant.
    pub(crate) fn kpass_compute(
        &self,
        key: &str,
        p: &StageProgram,
        kp: &crate::programs::KpassProgram,
    ) -> Result<ComputePipeline, Skip> {
        let consts = nxkit_metal::StageConsts {
            gmem_flat: self.stage_gmem_flat(p),
            pool_nomark: self.stage_pool_nomark(p),
            no_border: self.stage_no_border(p),
            no_bz: None,
        };
        let mut h = DefaultHasher::new();
        (
            "kpass",
            key,
            &kp.entry,
            consts.gmem_flat == Some(true),
            consts.pool_nomark == Some(true),
            consts.no_border == Some(true),
        )
            .hash(&mut h);
        let pipe_key = h.finish();
        let made = self
            .cache
            .compute_specialized(pipe_key, &kp.lib, &kp.entry, consts);
        made.map_err(|e| pipe_failed(format_args!("kpass {key} {}: {e}", kp.entry)))
    }

    /// The compute pipeline of a program.
    pub(crate) fn compute(&self, key: &str, p: &StageProgram) -> Result<ComputePipeline, Skip> {
        let consts = nxkit_metal::StageConsts {
            gmem_flat: self.stage_gmem_flat(p),
            pool_nomark: self.stage_pool_nomark(p),
            no_border: self.stage_no_border(p),
            no_bz: None,
        };
        let pipe_key = compute_key_with(
            key,
            consts.gmem_flat == Some(true),
            consts.pool_nomark == Some(true),
            consts.no_border == Some(true),
        );
        if p.swap != 0 {
            // A swapped library: a pipeline of its own, never kept (W37).
            let pipe_key = swapped_key(pipe_key, p.swap, 0);
            return self
                .cache
                .compute_scratch_specialized(pipe_key, &p.lib, &p.entry, consts)
                .map_err(|e| pipe_failed(format_args!("compute {} (swapped): {e}", p.entry)));
        }
        let made = self
            .cache
            .compute_specialized(pipe_key, &p.lib, &p.entry, consts);
        if made.is_ok() {
            record::compute(pipe_key, &p.lib, &p.entry);
        }
        made.map_err(|e| pipe_failed(format_args!("compute {}: {e}", p.entry)))
    }

    /// The depth and stencil state object of a description, made once.
    pub(crate) fn depth_stencil(&self, d: &DepthStencilDesc) -> Result<DepthStencilState, Skip> {
        if let Some(s) = LAST_DEPTH.with(|l| l.borrow_mut().get(self.id, d)) {
            return Ok(s);
        }
        let state = self.depth_stencil_uncached(d)?;
        LAST_DEPTH.with(|l| l.borrow_mut().put(self.id, *d, state.clone()));
        Ok(state)
    }

    fn depth_stencil_uncached(&self, d: &DepthStencilDesc) -> Result<DepthStencilState, Skip> {
        let mut map = self.depth.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = map.get(d) {
            return Ok(s.clone());
        }
        let s = DepthStencilState::new(&self.ctx, d)
            .map_err(|e| pipe_failed(format_args!("depth-stencil {d:?}: {e}")))?;
        map.insert(*d, s.clone());
        Ok(s)
    }
}

/// The colour targets of a pipeline: the formats of the pass with the blend state and write mask of the draw. A target
/// that the fragment shader does not write, or every target without a fragment shader, keeps its contents.
fn color_targets(
    d: &DrawDetail,
    fs: Option<&StageProgram>,
    targets: &Targets,
) -> Vec<Option<nxkit_metal::ColorTarget>> {
    nxkit_pipestate::draw::color_targets(
        &d.blend,
        &d.write_masks,
        fs.map(|f| f.colors.as_deref()),
        &targets.colors,
    )
}

fn fragment_entry<'a>(fs: &'a StageProgram, targets: &Targets) -> &'a str {
    nxkit_pipestate::draw::fragment_entry(
        &fs.entry,
        fs.entry_uint.as_deref(),
        fs.entry_mixed.as_ref().map(|(e, m)| (e.as_str(), *m)),
        fs.colors.as_deref(),
        &targets.colors,
    )
}
