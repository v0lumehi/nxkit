//! What the planning of a draw reads and gives: the frame context [`Shared`], the pass of a draw ([`PassCtx`]), a
//! draw in Metal terms ([`Geom`], [`Fixed`], [`Prep`]) and the fixed function state. `draws`, `mesh`, `geometry`,
//! `indirect` and the native replacements build on it, so it sits below them (W29).

use std::sync::Mutex;

use nxkit_metal::{
    CompareFn, Context, CullMode, DepthBias, DepthClip, DepthStencilDesc, DepthStencilState,
    FillMode, GuestSpace, IndexType, Primitive, RenderPipeline, Winding,
};
use nxkit_nvn::frame::Frame;
use nxkit_nvn::passes::PassPlan;
use nxkit_nvn::resource::TexId;

use crate::barriers::BarrierPlan;
use crate::bindless::Env;
use crate::detail::{DrawDetail, FrameDetail, RecordingRun};
use crate::fastmap::FastMap;
use crate::ordinal::Ordinal;
use crate::pipelines::{Pipelines, Targets};
use crate::pools::{Backing, Loc, Miss, PoolSnapshot};
use crate::programs::{Programs, StageProgram};
use crate::skip::Skip;
use crate::snapshot::EncodeView;
use crate::textures::Res;
use crate::translate;
use crate::upload::Transfer;

/// What the encoding tasks of one frame read. Nothing in it changes while the tasks run.
#[derive(Clone, Copy)]
pub(crate) struct Shared<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) frame: &'a Frame,
    pub(crate) plan: &'a PassPlan,
    pub(crate) detail: &'a FrameDetail,
    pub(crate) table: &'a dyn EncodeView,
    pub(crate) textures: &'a FastMap<TexId, Res>,
    pub(crate) texture_store: &'a crate::textures::TextureStore,
    pub(crate) programs: &'a Programs,
    pub(crate) pipelines: &'a Pipelines,
    pub(crate) env: Env<'a>,
    pub(crate) guest: &'a GuestSpace,
    /// The pools at the flush of the frame. The batch keeps them alive.
    pub(crate) pools: &'a crate::guestpools::GuestPools,
    pub(crate) ordinals: &'a [Ordinal],
    /// The recording runs by the ordinal of their first draw.
    pub(crate) run_at: &'a FastMap<u32, RecordingRun>,
    pub(crate) barriers: &'a BarrierPlan,
    pub(crate) fences: &'a [nxkit_metal::Fence],
    pub(crate) transfer: Option<&'a Transfer>,
    /// The index of the first pass of the frame that writes a texture.
    pub(crate) first_write: &'a FastMap<TexId, usize>,
    /// The scratch address of each uniform snapshot that the batch already uploaded, by the address of its bytes.
    pub(crate) uploaded: &'a Mutex<FastMap<usize, u64>>,
    /// The snapshots that were uploaded before the chunks started. A lookup needs no lock.
    pub(crate) preloaded: &'a FastMap<usize, u64>,
    /// Real GPU addresses of CPU-written indirect argument snapshots, keyed by `(guest_addr, bytes)`.
    pub(crate) indirect_snaps: &'a FastMap<(u64, u32), u64>,
    /// True when at least one draw in `detail.draws` has transform-feedback capture.
    pub(crate) has_captures: bool,
    /// Per-pass flags marking whether an earlier pass wrote fragment memory overlapping this pass's accesses.
    pub(crate) frag_mem_barrier: &'a [bool],
    /// Deferred standalone full-clear passes absorbed into later render passes.
    pub(crate) clear_fold: &'a crate::clearfold::ClearFold,
    /// Shader-accurate render-pass execution order and merged tail passes.
    pub(crate) pass_merge: &'a crate::passmerge::PassMerge,
    /// Per-pass flags marking render passes executed via `kpass` compute kernels.
    pub(crate) is_kpass: &'a [bool],
    /// Per-pass flags marking render passes whose `Slot::Depth` attachment is strictly read-only.
    pub(crate) depth_ro: &'a [bool],
    /// True when any per-draw diagnostic (`draw`, `ubo`, `ubodump`, `tex`, `pixel`, skip/patch draw) is active this frame.
    pub(crate) draw_diag_any: bool,
    /// True when `NXKIT_TRACE_FS` is active this frame.
    pub(crate) has_trace_fs: bool,
}

impl Shared<'_> {
    /// True when an earlier pass of this frame (or prior frame when overlapped) had an overlapping fragment memory write.
    pub(crate) fn fragment_wrote_before(&self, pass_index: usize) -> bool {
        self.frag_mem_barrier
            .get(pass_index)
            .copied()
            .unwrap_or(false)
    }

    /// Resolves `bytes` of indirect arguments at guest address `addr`: prefers a renamed copy or an indirect snapshot
    /// taken at flush time so large CPU-written indirect buffers cannot race, falling back to [`indirect_args`].
    pub(crate) fn indirect_real(&self, addr: u64, bytes: u64) -> Result<u64, Skip> {
        if let Ok(len) = u32::try_from(bytes) {
            if let Some(real) = self.env.rename.resolve(addr, len) {
                return Ok(real);
            }
            if let Some(&real) = self.indirect_snaps.get(&(addr, len)) {
                return Ok(real);
            }
        }
        indirect_args(self.pools, addr, bytes).map(|l| l.real)
    }

    /// Reads guest memory as the frame sees it: a member page comes from the bytes that the flush staged or from the
    /// mirror, the rest from guest memory. A page that the GPU wrote is stale in guest memory, so a CPU read that feeds the
    /// frame (the indices that are widened, the data that is scanned) goes through here. False when a part is unreadable.
    pub(crate) fn read_guest(&self, addr: u64, out: &mut [u8]) -> bool {
        self.guest_offset(addr, out.len() as u64)
            .is_some_and(|off| self.guest.read(off, out).is_ok())
    }

    /// The offset of a guest GPU address in guest memory, or `None` when it lies outside.
    pub(crate) fn guest_offset(&self, addr: u64, len: u64) -> Option<u64> {
        let map = self.guest.address_map();
        let off = addr.checked_sub(map.gpu_base())?;
        (off.checked_add(len)? <= map.len()).then_some(off)
    }
}

/// Why a range did not resolve, for the line of a skip.
pub(crate) fn pool_miss(miss: Miss) -> String {
    match miss {
        Miss::NoPool => "in no pool".into(),
        Miss::CrossesEdge { pool_end } => format!("crosses the end of its pool at {pool_end:#x}"),
        Miss::NoBuffer => "its pool has no buffer".into(),
    }
}

/// Where `bytes` at `addr` lie when the GPU reads them as words: a 4 byte aligned guest address and real address in
/// one pool. The error is the reason.
pub(crate) fn word_loc<B: Backing>(
    pools: &PoolSnapshot<B>,
    addr: u64,
    bytes: u64,
) -> Result<Loc, String> {
    if !addr.is_multiple_of(4) {
        return Err("not 4 byte aligned".into());
    }
    let loc = pools.resolve(addr, bytes).map_err(pool_miss)?;
    if !loc.real.is_multiple_of(4) {
        return Err(format!("real address {:#x} not 4 byte aligned", loc.real));
    }
    Ok(loc)
}

/// Checks that `bytes` of indirect arguments at `addr` lie in one pool at a 4 byte aligned address.
pub(crate) fn indirect_args<B: Backing>(
    pools: &PoolSnapshot<B>,
    addr: u64,
    bytes: u64,
) -> Result<Loc, Skip> {
    word_loc(pools, addr, bytes).map_err(|w| {
        crate::buf_skip(format_args!(
            "indirect arguments addr {addr:#x} bytes {bytes}: {w}"
        ))
    })
}

/// What a render pass looks like to its draws.
#[derive(Clone, Debug)]
pub(crate) struct PassCtx {
    /// The colour formats and the sample count.
    pub(crate) targets: Targets,
    /// The size of the attachments in texels, after scaling.
    pub(crate) size: [u32; 2],
    /// The factor that the NVN viewport and scissor get. 1 when the attachments are not scaled.
    pub(crate) scale: f32,
    /// True when the pass has a depth attachment.
    pub(crate) has_depth: bool,
    /// True when the depth attachment has a stencil aspect.
    pub(crate) has_stencil: bool,
    /// True when this pass writes only a non-square `Depth32Float` attachment used in a single pass
    /// (later sampled as a texture), where a tiny ULP bias prevents Apple Silicon 1-ULP self-discards.
    pub(crate) sampled_depth_only: bool,
}

/// The geometry of a draw in Metal terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Geom {
    Arrays {
        primitive: Primitive,
        first: u32,
        count: u32,
        instances: u32,
        base_instance: u32,
    },
    Indexed {
        primitive: Primitive,
        index_type: IndexType,
        /// The real address of the index 0, or an address in the sink for widened 8-bit indices.
        address: u64,
        /// Where the indices lie in the pools, `None` for indices in the sink.
        loc: Option<crate::pools::Loc>,
        count: u32,
        instances: u32,
        base_vertex: i32,
        base_instance: u32,
    },
    /// An indirect draw: the GPU reads the arguments at the real address `indirect`.
    Indirect { primitive: Primitive, indirect: u64 },
    /// An indexed indirect draw. `address` and `indirect` are real addresses. `index_bytes` is the room from `address`
    /// to the end of its pool.
    IndexedIndirect {
        primitive: Primitive,
        index_type: IndexType,
        address: u64,
        index_bytes: u64,
        indirect: u64,
    },
    /// The `draws` indirect draws of a multi-draw. The compute pre-pass of the render pass (`indirect`) copies their
    /// arguments, with zeros past the count, [`crate::indirect::RECORD`] bytes apart.
    MultiIndirect {
        primitive: Primitive,
        /// The index type, the real address of index 0 and the bytes to the end of its pool of an elements draw.
        index: Option<(IndexType, u64, u64)>,
        draws: u32,
    },
    /// A task and mesh draw of `count` workgroups. `first` is the GPU address of the first workgroup of each grid of
    /// at most [`crate::mesh::MAX_GRID`] workgroups, 16 bytes apart. A draw with a task shader is one grid.
    Mesh {
        first: u64,
        count: u32,
        object_threads: u32,
        mesh_threads: u32,
        task: bool,
        grid_2d: bool,
    },
    /// An indirect task and mesh draw. The pre-pass of the render pass turns `{count, first}` into `splits` grids.
    MeshIndirect {
        splits: u32,
        object_threads: u32,
        mesh_threads: u32,
        task: bool,
    },
}

/// Chunk-local program lookup cache keyed by `(Arc::as_ptr(key), kind)` to avoid repeated `RwLock` reads.
#[derive(Default)]
pub(crate) struct StageCache {
    map: FastMap<(usize, u8), std::result::Result<std::sync::Arc<StageProgram>, Skip>>,
    depth_stencils: FastMap<DepthStencilDesc, DepthStencilState>,
    last_ds: Option<(DepthStencilDesc, DepthStencilState)>,
}

impl StageCache {
    /// Looks up `(key, vertex)` in this chunk's cache, falling back to [`Programs::stage`] once per pointer.
    pub(crate) fn stage(
        &mut self,
        programs: &Programs,
        key: &std::sync::Arc<str>,
        vertex: bool,
    ) -> std::result::Result<std::sync::Arc<StageProgram>, Skip> {
        let ptr = std::sync::Arc::as_ptr(key).cast::<u8>() as usize;
        let kind = u8::from(vertex);
        if let Some(hit) = self.map.get(&(ptr, kind)) {
            return hit.clone();
        }
        let res = programs.stage(key, vertex);
        self.map.insert((ptr, kind), res.clone());
        res
    }

    /// Looks up the pulling `_bp` variant of `key` in this chunk's cache, falling back to [`Programs::pulled`].
    pub(crate) fn pulled(
        &mut self,
        programs: &Programs,
        key: &std::sync::Arc<str>,
    ) -> std::result::Result<std::sync::Arc<StageProgram>, Skip> {
        let ptr = std::sync::Arc::as_ptr(key).cast::<u8>() as usize;
        if let Some(hit) = self.map.get(&(ptr, 2)) {
            return hit.clone();
        }
        let res = programs.pulled(key);
        self.map.insert((ptr, 2), res.clone());
        res
    }

    /// Returns a cached [`DepthStencilState`] for `desc`, avoiding shared-mutex lookups on repeats.
    pub(crate) fn depth_stencil(
        &mut self,
        pipelines: &Pipelines,
        desc: &DepthStencilDesc,
    ) -> std::result::Result<DepthStencilState, Skip> {
        if let Some((last_desc, state)) = &self.last_ds
            && last_desc == desc
        {
            return Ok(state.clone());
        }
        let state = match self.depth_stencils.get(desc) {
            Some(s) => s.clone(),
            None => {
                let s = pipelines.depth_stencil(desc)?;
                self.depth_stencils.insert(*desc, s.clone());
                s
            }
        };
        self.last_ds = Some((*desc, state.clone()));
        Ok(state)
    }

    /// Clears cached stage pointers between frames.
    pub(crate) fn clear(&mut self) {
        self.map.clear();
    }
}

/// Fixed-capacity inline vertex stream list for a prepared draw (16 NVN streams + optional pull/default slot).
#[derive(Clone, Debug)]
pub(crate) struct StreamList {
    items: [(u32, u64); 18],
    locs: [Option<crate::pools::Loc>; 18],
    len: u8,
}

impl StreamList {
    pub(crate) fn new() -> Self {
        Self {
            items: [(0, 0); 18],
            locs: [None; 18],
            len: 0,
        }
    }

    pub(crate) fn push(&mut self, slot: u32, addr: u64, loc: Option<crate::pools::Loc>) {
        let idx = usize::from(self.len);
        if idx < self.items.len() {
            self.items[idx] = (slot, addr);
            self.locs[idx] = loc;
            self.len += 1;
        }
    }

    pub(crate) fn entries(&self) -> &[(u32, u64)] {
        &self.items[..usize::from(self.len)]
    }

    pub(crate) fn locs(&self) -> &[Option<crate::pools::Loc>] {
        &self.locs[..usize::from(self.len)]
    }
}

/// A draw that is ready to encode.
pub(crate) struct Prep {
    pub(crate) pipeline: RenderPipeline,
    pub(crate) key: u64,
    pub(crate) depth_stencil: DepthStencilState,
    pub(crate) depth_stencil_desc: DepthStencilDesc,
    /// The argument buffer of the vertex stage, or of the mesh stage of a mesh draw.
    pub(crate) vertex_args: u64,
    pub(crate) fragment_args: Option<u64>,
    /// The argument buffer of the task shader of a mesh draw.
    pub(crate) object_args: Option<u64>,
    /// The buffer slot, address, and pool location of each vertex stream without heap allocation.
    pub(crate) streams: StreamList,
    /// The vertex function pulls its inputs (`crate::pull`).
    pub(crate) pulled: bool,
    /// A stage of the draw has a `tex_pool` or `samp_pool` binding: its argument buffer holds the address of the pool
    /// table of the batch slot of the frame.
    pub(crate) pooled: bool,
    pub(crate) cull: CullMode,
    pub(crate) winding: Winding,
    pub(crate) fill: FillMode,
    pub(crate) bias: DepthBias,
    pub(crate) clip: DepthClip,
    pub(crate) geom: Geom,
}

/// The fixed function state of a draw in Metal terms.
pub(crate) struct Fixed {
    pub(crate) cull: CullMode,
    pub(crate) depth_stencil: DepthStencilState,
    pub(crate) depth_stencil_desc: DepthStencilDesc,
    pub(crate) winding: Winding,
    pub(crate) fill: FillMode,
    pub(crate) bias: DepthBias,
    pub(crate) clip: DepthClip,
}

/// Whether `NXKIT_DIAG` asks for the depth diagnostic. A memo keeps the answer, because [`prepare`] runs for every draw.
fn diag_depth() -> bool {
    static ON: nxkit_abi::live::Memo = nxkit_abi::live::Memo::new();
    ON.flag(|| crate::diag("depth"))
}

/// The cull mode of a draw. NVN culls both faces with `FRONT_AND_BACK`, which Metal cannot.
pub(crate) fn cull_of(d: &DrawDetail) -> Result<CullMode, Skip> {
    // With rasterizer discard nothing reaches the culling, and the stores of the vertex stage still run.
    if d.raster.discard {
        return Ok(CullMode::None);
    }
    let k = crate::diag::knob_bits();
    translate::cull(if k & crate::diag::KnobBits::NO_CULL != 0 {
        0
    } else {
        d.raster.cull
    })
    .ok_or(Skip::Cull)
}

/// The depth, stencil and raster state of a draw in a pass, with the depth and stencil state object.
pub(crate) fn fixed(
    sh: &Shared<'_>,
    pc: &PassCtx,
    stages: &mut StageCache,
    d: &DrawDetail,
    cull: CullMode,
) -> Result<Fixed, Skip> {
    let mut ds = d.depth_stencil;
    ds.depth_test &= pc.has_depth;
    ds.depth_write &= pc.has_depth;
    ds.stencil_test &= pc.has_stencil;
    if diag_depth() {
        static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
        let key = format!(
            "{ds:?} range {:?} depth {} stencil {}",
            d.dynamic.depth_range, pc.has_depth, pc.has_stencil
        );
        if let Ok(mut s) = SEEN.lock()
            && s.len() < 40
            && !s.contains(&key)
        {
            eprintln!("DIAG depth draw {key}");
            s.push(key);
        }
    }
    let k = crate::diag::knob_bits();
    if k & crate::diag::KnobBits::NO_DEPTH != 0 {
        ds.depth_test = false;
        ds.stencil_test = false;
    }
    if k & crate::diag::KnobBits::NO_STENCIL != 0 {
        ds.stencil_test = false;
    }
    let depth_stencil_desc = translate::depth_stencil(&ds);
    let depth_stencil = stages.depth_stencil(sh.pipelines, &depth_stencil_desc)?;
    let [factor, units, clamp] = if k & crate::diag::KnobBits::NO_OFFSET != 0 {
        [0.0; 3]
    } else if pc.sampled_depth_only
        && d.raster.depth_bias.is_none()
        && ds.depth_write
        && ds.depth_test
    {
        let u = match depth_stencil_desc.depth_compare {
            CompareFn::Less | CompareFn::LessEqual => 6.0,
            CompareFn::Greater | CompareFn::GreaterEqual => -6.0,
            _ => 0.0,
        };
        [0.0, u, 0.0]
    } else {
        d.raster.depth_bias.unwrap_or([0.0; 3])
    };
    Ok(Fixed {
        cull,
        depth_stencil,
        depth_stencil_desc,
        winding: translate::winding(d.raster.front_face),
        fill: translate::fill(d.raster.polygon_mode),
        bias: DepthBias {
            constant: units,
            slope_scale: factor,
            clamp,
        },
        clip: if d.raster.depth_clamp {
            DepthClip::Clamp
        } else {
            DepthClip::Clip
        },
    })
}

/// The blend word of a draw for the pixel shader `fs`: 3 bits per colour target, the kind of its source RGB factor
/// (see `translate::blend_zero_kind`). The shader writes RGB 0 for a pixel whose factor is exactly 0, because the console's
/// blender gives 0 for `0 x NaN` and Metal's gives NaN. The word is 0 for the knob `nobz`.
pub(crate) fn blend_zero_word(
    d: &DrawDetail,
    fs: &crate::programs::StageProgram,
    targets: &crate::pipelines::Targets,
) -> u32 {
    translate::blend_zero_bits(
        &d.blend,
        &targets.colors,
        fs.colors.as_deref(),
        crate::diag::knob_on(crate::diag::KnobBits::NO_BZ),
    )
}

/// Returns the channel write-mask bits stored by `format` so `first_draw_covers` treats RGB-only formats (`0x7`)
/// as full-coverage writes.
pub(crate) fn target_write_mask(format: nxkit_metal::Format) -> u8 {
    use nxkit_metal::Format as F;
    match format {
        F::R8Unorm
        | F::R8Snorm
        | F::R8Uint
        | F::R8Sint
        | F::R16Float
        | F::R16Unorm
        | F::R16Snorm
        | F::R16Uint
        | F::R16Sint
        | F::R32Float
        | F::R32Uint
        | F::R32Sint => 0x1,
        F::Rg8Unorm
        | F::Rg8Snorm
        | F::Rg8Uint
        | F::Rg8Sint
        | F::Rg16Float
        | F::Rg16Unorm
        | F::Rg16Snorm
        | F::Rg16Uint
        | F::Rg16Sint
        | F::Rg32Float
        | F::Rg32Uint
        | F::Rg32Sint => 0x3,
        F::Rg11B10Float | F::Rgb9E5Float => 0x7,
        _ => 0xf,
    }
}
