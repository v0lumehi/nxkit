//! The compute pre-pass of the GPU driven draws of a render pass.
//!
//! Two kinds of draw need their arguments changed on the GPU before Metal can draw them:
//!
//! - `MultiDraw{Arrays,Elements}IndirectCount` runs draw `i` only while `i` is below a count that the GPU wrote
//!   earlier in the frame (culling). Metal cannot skip draws by a count in memory. The pre-pass copies the arguments of
//!   every draw up to the maximum and writes zeros past the count, and the render pass issues one indirect draw for
//!   each copy. A draw of zero vertices or instances draws nothing.
//! - `DrawMeshTasksIndirect` reads `{count, first}`, where Metal's indirect mesh draw reads three threadgroup counts.
//!   The pre-pass writes `{count, 1, 1}` and the first workgroup after it. Without a task shader it writes
//!   [`mesh::INDIRECT_SPLITS`](crate::mesh::INDIRECT_SPLITS) grids of at most 1024 workgroups, each with its first
//!   workgroup, and the grids past the count are empty.
//!
//! The choice is a compute pre-pass and not an indirect command buffer: an ICB would need the same kernel to encode
//! the draws, plus GPU encoding of the whole pipeline and argument state, while the copies leave the draw on the normal
//! path of the render pass. The CPU never waits for the GPU. The pre-pass runs once for each render pass that has such
//! draws, before the pass, in the same command buffer: a compute pass cannot run inside a render pass. It waits for
//! all earlier work, and the render pass waits for it. The arguments must be final when the render pass starts, which
//! holds when a dispatch or copy wrote them. The pre-pass does not see a draw of the same pass that writes them through
//! a storage buffer.

use nxkit_metal::{
    ArgumentTable, CommandBuffer, ComputeCommand, Dependency, Scope, Scratch, Stages, Visibility,
};

use crate::detail::DrawArgs;
use crate::drawctx::Shared;
use crate::fastmap::{FastMap, FastSet};
use crate::mesh::{INDIRECT_SPLITS, MAX_GRID};
use crate::skip::Skip;
use crate::stats::EncodeStats;

/// The bytes from one copied record to the next. A record has at most five words and the first workgroup of a mesh
/// grid is at word 4.
pub(crate) const RECORD: u64 = 32;
pub(crate) use crate::geometry::MAX_MULTI;
/// The threads of a threadgroup of the kernel.
const GROUP: usize = 64;
/// The bytes of one job of the kernel: three addresses and four words.
const JOB_BYTES: usize = 40;

/// The kernel. A job copies `words` words of draw `i` from `rec` to `out`, or zeros when `i` is not below `*cnt`. A
/// job with no words is a mesh grid: `out` gets the count of `rec[0]` from `base` on, at most `limit`, as `{n, 1, 1}`,
/// and word 4 gets the first workgroup `rec[1] + base`. A job with no output is padding.
const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct job { device const uint *rec; device const uint *cnt; device uint *out; uint i, words, base, limit; };
kernel void nxkit_indirect(device const job *j [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    job m = j[t];
    if (!m.out) return;
    if (m.words == 0) {
        uint c = m.rec[0];
        if (m.limit == 0u) {
            uint cap = min(c, 65536u);
            m.out[0] = min(cap, 1024u);
            m.out[1] = max((cap + 1023u) >> 10, 1u);
            m.out[2] = 1u;
            m.out[4] = m.rec[1];
            m.out[5] = cap;
            return;
        }
        m.out[0] = min(c > m.base ? c - m.base : 0u, m.limit);
        m.out[1] = 1u;
        m.out[2] = 1u;
        m.out[4] = m.rec[1] + m.base;
        return;
    }
    bool live = m.i < m.cnt[0];
    for (uint k = 0; k < m.words; k++) m.out[k] = live ? m.rec[k] : 0u;
}
"#;

mod cond;
#[cfg(test)]
use cond::{COND_MSL, encode_cond_jobs};
use cond::{CondJob, run_cond};

/// One job of the kernel. `rec` and `cnt` are real addresses.
pub(crate) struct Job {
    rec: u64,
    cnt: u64,
    i: u32,
    words: u32,
    base: u32,
    limit: u32,
}

/// The copies of the GPU driven draws of one render pass, by draw ordinal: the address of the first record, or why the
/// draw has none.
#[derive(Default)]
pub(crate) struct Prepass {
    pub(crate) copies: FastMap<u32, Result<u64, Skip>>,
    /// Synthesised indirect argument records for draws gated by same-frame `GpuCond`, by draw ordinal.
    pub(crate) cond_indirect: FastMap<u32, u64>,
    /// Direct `MeshTasks` draws whose indirect arguments were written by `nxkit_cond_draw`.
    pub(crate) cond_mesh: FastSet<u32>,
    /// True when a draw of the pass reads arguments or data that earlier GPU work wrote, so the pass waits for it.
    pub(crate) gpu_driven: bool,
    /// Pre-fragment render stages actually used by `gpu_driven` draws in this pass.
    pub(crate) gpu_driven_stages: Option<Stages>,
    /// Render stages that read records produced by `nxkit_cond_draw` (without waiting on `FRAGMENT` when not `gpu_driven`).
    pub(crate) cond_stages: Option<Stages>,
}

pub(crate) fn add_cond_stage(slot: &mut Option<Stages>, s: Stages) {
    *slot = Some(match *slot {
        Some(cur) => cur | s,
        None => s,
    });
}

/// The jobs of draw `d`, or why it gets none. `None` for a draw that needs no copy. The jobs hold real addresses: the
/// kernel loads through them.
pub(crate) fn jobs_of(
    at: &dyn Fn(u64, u64) -> Result<u64, Skip>,
    args: &DrawArgs,
    task: bool,
    grid_2d: bool,
    out: &mut Vec<Job>,
) -> Option<Result<(), Skip>> {
    match *args {
        DrawArgs::MultiIndirectCount {
            index,
            indirect,
            count,
            max,
            stride,
        } => {
            let words = if index.is_some() { 5 } else { 4 };
            let n = max.min(MAX_MULTI);
            let Ok(cnt) = (if stride.is_multiple_of(4) {
                at(count, 4)
            } else {
                Err(Skip::Buffer)
            }) else {
                return Some(Err(crate::buf_skip(format_args!(
                    "multi-draw count {count:#x} stride {stride}"
                ))));
            };
            let first = out.len();
            for i in 0..n {
                let rec = indirect.wrapping_add(u64::from(i).wrapping_mul(stride));
                let Ok(real) = at(rec, 4 * u64::from(words)) else {
                    out.truncate(first);
                    return Some(Err(crate::buf_skip(format_args!(
                        "multi-draw record {i} at {rec:#x}"
                    ))));
                };
                out.push(Job {
                    rec: real,
                    cnt,
                    i,
                    words,
                    base: 0,
                    limit: 0,
                });
            }
            Some(Ok(()))
        }
        DrawArgs::MeshTasksIndirect { indirect } => {
            let Ok(real) = at(indirect, 8) else {
                return Some(Err(crate::buf_skip(format_args!(
                    "mesh draw arguments at {indirect:#x}"
                ))));
            };
            let (splits, limit) = if task {
                (1, u32::MAX)
            } else if grid_2d {
                (1, 0)
            } else {
                (INDIRECT_SPLITS, MAX_GRID)
            };
            for k in 0..splits {
                out.push(Job {
                    rec: real,
                    cnt: real,
                    i: 0,
                    words: 0,
                    base: k * MAX_GRID,
                    limit,
                });
            }
            Some(Ok(()))
        }
        _ => None,
    }
}

/// Runs the pre-pass for the draws `range` of render pass `pass_index`, when one of them needs it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepass(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    queries: Option<&crate::queries::FrameQueries>,
    pass_index: usize,
    range: std::ops::Range<u32>,
    stats: &mut EncodeStats,
) -> Prepass {
    prepass_ranges(sh, cb, table, scratch, queries, pass_index, &[range], stats)
}

/// Runs one combined pre-pass across one or more draw ranges (for merged render passes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepass_ranges(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    queries: Option<&crate::queries::FrameQueries>,
    pass_index: usize,
    ranges: &[std::ops::Range<u32>],
    stats: &mut EncodeStats,
) -> Prepass {
    if !sh.detail.has_indirect_or_mesh()
        && !queries.is_some_and(crate::queries::FrameQueries::has_gpu_conds)
    {
        return Prepass::default();
    }
    let mut out = Prepass::default();
    let mut jobs = Vec::new();
    // The draw ordinal and first job of each draw that gets copies.
    let mut firsts: Vec<(u32, usize)> = Vec::new();
    let mut cond_jobs: Vec<CondJob> = Vec::new();
    let mut cond_draw_ords: Vec<(u32, usize)> = Vec::new();
    let mut cond_mesh_ords: Vec<(u32, usize)> = Vec::new();
    let vis_addr = queries.and_then(|q| q.buffer()).map(|b| b.gpu_address());
    let mut last_mesh: Option<(usize, bool)> = None;
    let mut mesh_grid_2d = |d: &crate::detail::DrawDetail| -> bool {
        if d.program.task.is_some() {
            return false;
        }
        let Some(k) = d.program.mesh.as_ref() else {
            return false;
        };
        let ptr = std::sync::Arc::as_ptr(k).cast::<u8>() as usize;
        if let Some((prev, cached)) = last_mesh
            && prev == ptr
        {
            return cached;
        }
        let g = sh
            .programs
            .stage(k, false)
            .is_ok_and(|s| s.mesh.is_some_and(|m| m.grid_2d));
        last_mesh = Some((ptr, g));
        g
    };
    for range in ranges {
        for n in range.clone() {
            let Some(d) = sh.detail.draws.get(n as usize) else {
                continue;
            };
            // A task or mesh shader reads what the culling of the frame wrote, through its storage buffers.
            if d.args.is_mesh() {
                out.gpu_driven = true;
                add_cond_stage(&mut out.gpu_driven_stages, Stages::OBJECT | Stages::MESH);
            } else if d.args.is_indirect() {
                out.gpu_driven = true;
                add_cond_stage(&mut out.gpu_driven_stages, Stages::VERTEX);
            }
            let cond = vis_addr
                .zip(queries.and_then(|q| q.gpu_cond(n)))
                .filter(|_| d.topology != crate::translate::QUADS);
            let mut handled_mesh_indirect = false;
            if let Some((vis, cond)) = cond {
                match d.args {
                    DrawArgs::Arrays {
                        first,
                        count,
                        instances,
                        base_instance,
                    } => {
                        let at = cond_jobs.len();
                        cond_jobs.push(CondJob {
                            vis,
                            src: 0,
                            cond,
                            words: [count, instances, first, base_instance, 0],
                            kind: 0,
                        });
                        cond_draw_ords.push((n, at));
                        add_cond_stage(&mut out.cond_stages, Stages::VERTEX);
                    }
                    DrawArgs::Indexed {
                        index_type,
                        count,
                        instances,
                        base_vertex,
                        base_instance,
                        ..
                    } if index_type != 0 => {
                        let at = cond_jobs.len();
                        cond_jobs.push(CondJob {
                            vis,
                            src: 0,
                            cond,
                            words: [count, instances, 0, base_vertex as u32, base_instance],
                            kind: 1,
                        });
                        cond_draw_ords.push((n, at));
                        add_cond_stage(&mut out.cond_stages, Stages::VERTEX);
                    }
                    DrawArgs::ArraysIndirect { indirect } => {
                        if let Ok(src) = sh.indirect_real(indirect, 16) {
                            let at = cond_jobs.len();
                            cond_jobs.push(CondJob {
                                vis,
                                src,
                                cond,
                                words: [0; 5],
                                kind: 0,
                            });
                            cond_draw_ords.push((n, at));
                            add_cond_stage(&mut out.cond_stages, Stages::VERTEX);
                        }
                    }
                    DrawArgs::IndexedIndirect {
                        index_type,
                        indirect,
                        ..
                    } if index_type != 0 => {
                        if let Ok(src) = sh.indirect_real(indirect, 20) {
                            let at = cond_jobs.len();
                            cond_jobs.push(CondJob {
                                vis,
                                src,
                                cond,
                                words: [0; 5],
                                kind: 1,
                            });
                            cond_draw_ords.push((n, at));
                            add_cond_stage(&mut out.cond_stages, Stages::VERTEX);
                        }
                    }
                    DrawArgs::MeshTasks { first, count } => {
                        let task = d.program.task.is_some();
                        let grid_2d = mesh_grid_2d(d);
                        let splits = if grid_2d {
                            1
                        } else {
                            crate::mesh::splits(count, task).max(1)
                        };
                        let limit = if task {
                            u32::MAX
                        } else if grid_2d {
                            0
                        } else {
                            MAX_GRID
                        };
                        let at = cond_jobs.len();
                        for k in 0..splits {
                            cond_jobs.push(CondJob {
                                vis,
                                src: 0,
                                cond,
                                words: [count, first, k * MAX_GRID, limit, 0],
                                kind: 2,
                            });
                        }
                        cond_mesh_ords.push((n, at));
                        add_cond_stage(&mut out.cond_stages, Stages::OBJECT | Stages::MESH);
                    }
                    DrawArgs::MeshTasksIndirect { indirect } => {
                        handled_mesh_indirect = true;
                        match sh.indirect_real(indirect, 8) {
                            Ok(src) => {
                                let task = d.program.task.is_some();
                                let grid_2d = mesh_grid_2d(d);
                                let splits = if task || grid_2d { 1 } else { INDIRECT_SPLITS };
                                let limit = if task {
                                    u32::MAX
                                } else if grid_2d {
                                    0
                                } else {
                                    MAX_GRID
                                };
                                let at = cond_jobs.len();
                                for k in 0..splits {
                                    cond_jobs.push(CondJob {
                                        vis,
                                        src,
                                        cond,
                                        words: [0, 0, k * MAX_GRID, limit, 0],
                                        kind: 2,
                                    });
                                }
                                cond_mesh_ords.push((n, at));
                                add_cond_stage(&mut out.cond_stages, Stages::OBJECT | Stages::MESH);
                            }
                            Err(_) => {
                                out.copies.insert(
                                    n,
                                    Err(crate::buf_skip(format_args!(
                                        "mesh draw arguments at {indirect:#x}"
                                    ))),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !handled_mesh_indirect {
                let at = jobs.len();
                let grid_2d =
                    matches!(d.args, DrawArgs::MeshTasksIndirect { .. }) && mesh_grid_2d(d);
                match jobs_of(
                    &|a, b| sh.indirect_real(a, b),
                    &d.args,
                    d.program.task.is_some(),
                    grid_2d,
                    &mut jobs,
                ) {
                    Some(Ok(())) => firsts.push((n, at)),
                    Some(Err(why)) => {
                        out.copies.insert(n, Err(why));
                    }
                    None => {}
                }
                if let DrawArgs::MultiIndirectCount { max, .. } = d.args {
                    stats.kinds.clamped += max.saturating_sub(MAX_MULTI);
                }
            }
        }
    }
    if !cond_jobs.is_empty()
        && let Ok(base) = run_cond(sh, cb, table, scratch, &cond_jobs)
    {
        for (n, k) in cond_draw_ords {
            out.cond_indirect.insert(n, base + RECORD * k as u64);
        }
        for (n, k) in cond_mesh_ords {
            out.copies.insert(n, Ok(base + RECORD * k as u64));
            out.cond_mesh.insert(n);
        }
        stats.compute_passes += 1;
        stats.kinds.prepasses += 1;
        stats.kinds.prepass_records += cond_jobs.len() as u32;
    }
    if firsts.is_empty() {
        return out;
    }
    if jobs.is_empty() {
        // Multi-draws with a maximum of 0: they draw nothing and need no kernel.
        out.copies
            .extend(firsts.into_iter().map(|(n, _)| (n, Ok(0))));
        return out;
    }
    let r = run(
        sh,
        cb,
        table,
        scratch,
        &jobs,
        sh.fragment_wrote_before(pass_index),
    );
    for (n, at) in firsts {
        out.copies
            .insert(n, r.map(|base| base + RECORD * at as u64));
    }
    if r.is_ok() {
        stats.compute_passes += 1;
        stats.kinds.prepasses += 1;
        stats.kinds.prepass_records += jobs.len() as u32;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_prepass(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    kernel: (&'static str, &'static str, &'static str),
    tag: &str,
    count: usize,
    stride: usize,
    wait: ComputeCommand,
    encode: impl FnOnce(u64, &mut [u8]),
) -> Result<u64, Skip> {
    let pipeline = sh.pipelines.host_compute(kernel.0, kernel.1, kernel.2)?;
    let push = |b: &[u8]| {
        scratch
            .push(b)
            .map_err(|e| crate::buf_skip(format_args!("{tag} {} bytes: {e:?}", b.len())))
    };
    let outputs = push(&vec![0u8; count * RECORD as usize])?;
    let padded = count.next_multiple_of(GROUP);
    let mut bytes = vec![0u8; padded * stride];
    encode(outputs, &mut bytes);
    let list = push(&bytes)?;
    let mut cp = cb.begin_compute_pass(table).map_err(|_| Skip::Encode)?;
    for c in [
        wait,
        ComputeCommand::SetPipeline(pipeline),
        ComputeCommand::SetBuffer {
            index: 0,
            gpu_addr: list,
        },
        ComputeCommand::DispatchThreadgroups {
            groups: [(padded / GROUP) as u32, 1, 1],
            threads: [GROUP as u32, 1, 1],
        },
    ] {
        cp.encode(&c).map_err(|_| Skip::Encode)?;
    }
    cp.end();
    Ok(outputs)
}

fn write_le4(dst: &mut [u8], src: &[u32]) {
    for (w, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
        w.copy_from_slice(&v.to_le_bytes());
    }
}

fn write_le8(dst: &mut [u8], src: &[u64]) {
    for (w, v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src) {
        w.copy_from_slice(&v.to_le_bytes());
    }
}

/// Writes the jobs and their outputs into the scratch buffer and encodes the kernel. Gives the address of the output of
/// job 0. Job `k` writes at `RECORD * k` from there.
pub(crate) fn run(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    jobs: &[Job],
    frag_barrier: bool,
) -> Result<u64, Skip> {
    let wait = if frag_barrier {
        ComputeCommand::WaitForEarlierPasses
    } else {
        ComputeCommand::Depend(Dependency {
            scope: Scope::FromEarlierPasses,
            after: Stages::DISPATCH | Stages::BLIT,
            before: Stages::DISPATCH,
            visibility: Visibility::Device,
        })
    };
    run_prepass(
        sh,
        cb,
        table,
        scratch,
        ("nxkit-indirect", MSL, "nxkit_indirect"),
        "pre-pass",
        jobs.len(),
        JOB_BYTES,
        wait,
        |outputs, bytes| {
            for (k, (j, b)) in jobs
                .iter()
                .zip(bytes.as_chunks_mut::<JOB_BYTES>().0)
                .enumerate()
            {
                write_le8(&mut b[0..24], &[j.rec, j.cnt, outputs + RECORD * k as u64]);
                write_le4(&mut b[24..40], &[j.i, j.words, j.base, j.limit]);
            }
        },
    )
}

#[cfg(test)]
mod tests;
