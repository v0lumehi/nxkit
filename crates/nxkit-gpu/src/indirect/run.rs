//! Metal encoder execution helpers for `nxkit_indirect` and `nxkit_cond_draw` compute pre-passes.

use nxkit_metal::{
    ArgumentTable, CommandBuffer, ComputeCommand, Dependency, Scope, Scratch, Stages, Visibility,
};

use super::{GROUP, JOB_BYTES, Job, MSL, RECORD};
use crate::drawctx::Shared;
use crate::skip::Skip;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_prepass(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    kernel: (&'static str, &'static str, &'static str),
    tag: &str,
    count: usize,
    stride: usize,
    waits: &[ComputeCommand],
    signal_fence: Option<nxkit_metal::Fence>,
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
    for w in waits {
        cp.encode(w).map_err(|_| Skip::Encode)?;
    }
    for c in [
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
    if let Some(fence) = signal_fence {
        let flush = Dependency {
            scope: Scope::WithinPass,
            after: Stages::DISPATCH,
            before: Stages::DISPATCH,
            visibility: Visibility::Device,
        };
        cp.encode(&ComputeCommand::Depend(flush))
            .map_err(|_| Skip::Encode)?;
        cp.encode(&ComputeCommand::UpdateFence {
            fence,
            after: Stages::DISPATCH,
        })
        .map_err(|_| Skip::Encode)?;
    }
    cp.end();
    Ok(outputs)
}

pub(super) fn write_le4(dst: &mut [u8], src: &[u32]) {
    for (w, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
        w.copy_from_slice(&v.to_le_bytes());
    }
}

pub(super) fn write_le8(dst: &mut [u8], src: &[u64]) {
    for (w, v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src) {
        w.copy_from_slice(&v.to_le_bytes());
    }
}

/// Writes the jobs and their outputs into the scratch buffer and encodes the kernel. Gives the address of the output of
/// job 0 and an optional fence signaled upon completion. Job `k` writes at `RECORD * k` from there.
pub(crate) fn run(
    sh: &Shared<'_>,
    cb: &mut CommandBuffer,
    table: &ArgumentTable,
    scratch: &Scratch,
    jobs: &[Job],
    wait_passes: &[usize],
    frag_barrier: bool,
) -> Result<(u64, Option<nxkit_metal::Fence>), Skip> {
    let sig_fence = wait_passes
        .iter()
        .find_map(|&pi| sh.barriers.indirect_signal_fence.get(pi).copied().flatten())
        .and_then(|id| sh.fences.get(id as usize).cloned());
    let mut waits: Vec<ComputeCommand> = Vec::new();
    let k = crate::diag::knob_bits();
    if frag_barrier
        || (k & crate::diag::KnobBits::ALL_BAR != 0)
        || wait_passes.iter().any(|&pi| crate::nobar(pi))
    {
        waits.push(ComputeCommand::WaitForEarlierPasses);
    } else if k & crate::diag::KnobBits::NO_BARRIER == 0 {
        let mut pre_after: Option<Stages> = None;
        for &pi in wait_passes {
            if let Some(Some(d)) = sh.barriers.indirect_pre_dep.get(pi) {
                pre_after = Some(pre_after.map_or(d.after, |a| a | d.after));
            }
        }
        if let Some(after) = pre_after {
            waits.push(ComputeCommand::Depend(Dependency {
                scope: Scope::FromEarlierPasses,
                after,
                before: Stages::DISPATCH,
                visibility: Visibility::Device,
            }));
        }
        let mut seen: Vec<(u32, Stages)> = Vec::new();
        for &pi in wait_passes {
            for w in sh
                .barriers
                .indirect_wait_fences
                .get(pi)
                .into_iter()
                .flatten()
            {
                if !seen.contains(&(w.fence, w.before))
                    && let Some(fence) = sh.fences.get(w.fence as usize)
                {
                    seen.push((w.fence, w.before));
                    waits.push(ComputeCommand::WaitFence {
                        fence: fence.clone(),
                        before: w.before,
                    });
                }
            }
        }
    }
    let out = run_prepass(
        sh,
        cb,
        table,
        scratch,
        ("nxkit-indirect", MSL, "nxkit_indirect"),
        "pre-pass",
        jobs.len(),
        JOB_BYTES,
        &waits,
        sig_fence.clone(),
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
    )?;
    Ok((out, sig_fence))
}
