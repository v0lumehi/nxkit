//! Same-frame GPU conditional rendering kernel (`nxkit_cond_draw`).

use nxkit_metal::{
    ArgumentTable, CommandBuffer, ComputeCommand, Dependency, Scope, Scratch, Stages, Visibility,
};

use super::{GROUP, RECORD, run_prepass, write_le4, write_le8};
use crate::drawctx::Shared;
use crate::skip::Skip;

/// Same-frame GPU conditional rendering kernel (`nxkit_cond_draw`). Evaluates two operands summing vis-buffer slots
/// plus CPU-known constants, then writes indirect draw or mesh grid arguments (`kind`: 0 arrays, 1 indexed, 2 mesh),
/// zeroing `instanceCount` or threadgroup count when false.
pub(super) const COND_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct cond_job {
    device const ulong *vis;
    device const uint *src;
    device uint *out;
    ulong const_a;
    ulong const_b;
    uint offsets_a[4];
    uint offsets_b[4];
    uint count_a;
    uint count_b;
    uint mode;
    uint w0;
    uint w1;
    uint w2;
    uint w3;
    uint w4;
    uint kind;
    uint _pad;
};
kernel void nxkit_cond_draw(device const cond_job *j [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    cond_job m = j[t];
    if (!m.out) return;
    ulong a = m.const_a;
    for (uint k = 0; k < m.count_a; k++) a += m.vis[m.offsets_a[k]];
    ulong b = m.const_b;
    for (uint k = 0; k < m.count_b; k++) b += m.vis[m.offsets_b[k]];
    bool live = (m.mode == 0u) ? (a == b) : (a != b);
    if (m.kind == 2u) {
        uint c = live ? (m.src ? m.src[0] : m.w0) : 0u;
        uint first = m.src ? m.src[1] : m.w1;
        if (m.w3 == 0u) {
            uint cap = min(c, 65536u);
            m.out[0] = min(cap, 1024u);
            m.out[1] = max((cap + 1023u) >> 10, 1u);
            m.out[2] = 1u;
            m.out[4] = first;
            m.out[5] = cap;
            return;
        }
        m.out[0] = min(c > m.w2 ? c - m.w2 : 0u, m.w3);
        m.out[1] = 1u;
        m.out[2] = 1u;
        m.out[4] = first + m.w2;
        return;
    }
    uint w0 = m.src ? m.src[0] : m.w0;
    uint w1 = m.src ? m.src[1] : m.w1;
    uint w2 = m.src ? m.src[2] : m.w2;
    uint w3 = m.src ? m.src[3] : m.w3;
    uint w4 = m.src ? (m.kind == 1u ? m.src[4] : 0u) : m.w4;
    m.out[0] = w0;
    m.out[1] = live ? w1 : 0u;
    m.out[2] = w2;
    m.out[3] = w3;
    if (m.kind == 1u) m.out[4] = w4;
}
"#;

pub(super) const COND_JOB_BYTES: usize = 112;

pub(super) struct CondJob {
    pub(super) vis: u64,
    pub(super) src: u64,
    pub(super) cond: crate::queries::ResolvedGpuCond,
    pub(super) words: [u32; 5],
    pub(super) kind: u32,
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn encode_cond_jobs(jobs: &[CondJob], outputs: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; jobs.len().next_multiple_of(GROUP) * COND_JOB_BYTES];
    encode_cond_jobs_into(jobs, outputs, &mut bytes);
    bytes
}

fn encode_cond_jobs_into(jobs: &[CondJob], outputs: u64, bytes: &mut [u8]) {
    for (k, (j, b)) in jobs
        .iter()
        .zip(bytes.as_chunks_mut::<COND_JOB_BYTES>().0)
        .enumerate()
    {
        let head = [
            j.vis,
            j.src,
            outputs + RECORD * k as u64,
            j.cond.const_a,
            j.cond.const_b,
        ];
        write_le8(&mut b[0..40], &head);
        write_le4(&mut b[40..56], &j.cond.offsets_a);
        write_le4(&mut b[56..72], &j.cond.offsets_b);
        let cnts = [
            u32::from(j.cond.count_a),
            u32::from(j.cond.count_b),
            j.cond.mode,
        ];
        write_le4(&mut b[72..84], &cnts);
        write_le4(&mut b[84..104], &j.words);
        write_le4(&mut b[104..112], &[j.kind, 0]);
    }
}

/// Evaluates same-frame `GpuCond` occlusion jobs on the GPU into `scratch` indirect draw records.
pub(super) fn run_cond(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    jobs: &[CondJob],
) -> Result<u64, Skip> {
    let after = if jobs.iter().any(|j| j.src != 0) {
        Stages::FRAGMENT | Stages::DISPATCH | Stages::BLIT
    } else {
        Stages::FRAGMENT
    };
    let wait = ComputeCommand::Depend(Dependency {
        scope: Scope::FromEarlierPasses,
        after,
        before: Stages::DISPATCH,
        visibility: Visibility::Device,
    });
    run_prepass(
        sh,
        cb,
        table,
        scratch,
        ("nxkit-cond-draw", COND_MSL, "nxkit_cond_draw"),
        "cond-draw",
        jobs.len(),
        COND_JOB_BYTES,
        &[wait],
        None,
        |outputs, bytes| encode_cond_jobs_into(jobs, outputs, bytes),
    )
}
