//! Small helpers of [`super`]: the switches, the bindings of a dispatch, the hash of the weights, the run in the commands.

use super::*;

/// `NXKIT_<NAME>=0` turns a network off.
pub(super) fn enabled(net: &str) -> bool {
    crate::settings::env().native(net).enabled
}

/// `NXKIT_<NAME>_COMPARE=1` runs the game's chain next to the plan on a sampled frame.
pub(super) fn compare_on(net: &str) -> bool {
    crate::settings::env().native(net).compare
}

/// Whether a network that can run on the Neural Engine does, with the plan as the fallback. On unless
/// `NXKIT_<NAME>_ANE=0`. Only networks with an offload (NDVE) use it.
pub(super) fn ane_on(net: &str) -> bool {
    crate::settings::env().native(net).ane
}

/// The storage buffer binding of a compute dispatch at `slot`.
pub(super) fn sbuf_of(dd: &DispatchDetail, slot: u32) -> Option<&UboDetail> {
    dd.sbufs
        .iter()
        .find(|s| s.stage == Stage::Compute && s.slot == slot)
}

pub(super) fn bind_of(list: &[TextureBind], slot: u32) -> Option<&TextureBind> {
    list.iter()
        .find(|t| t.stage == Stage::Compute && t.slot == slot)
}

/// The address where a blob starts, when a binding at `offset` into it has the address `address`.
pub(super) fn blob_start(address: u64, offset: u64) -> Option<u64> {
    address.checked_sub(offset)
}

#[cfg(test)]
pub(super) fn hash_blobs(blobs: &[Vec<u8>]) -> u64 {
    let mut h = foldhash::fast::FixedState::with_seed(0).build_hasher();
    for b in blobs {
        h.write_usize(b.len());
        h.write(b);
    }
    h.finish()
}

/// Start addresses, `(guest_offset, len)` ranges, and combined content hash of a native run's weight blobs.
pub(super) type LocatedBlobs = (Vec<u64>, Vec<(u64, usize)>, u64);

/// Validates and locates all weight blobs of a native run and hashes them directly in guest memory without copying.
pub(super) fn locate_and_hash_blobs(
    name: &str,
    specs: &[BlobSpec],
    dispatches: &[DispatchDetail],
    run: Run,
    cx: &PrepareCx<'_>,
) -> Result<LocatedBlobs, Refusal> {
    let mut starts = Vec::with_capacity(specs.len());
    let mut ranges = Vec::with_capacity(specs.len());
    let mut h = foldhash::fast::FixedState::with_seed(0).build_hasher();
    for spec in specs {
        let dd = dispatches
            .get(run.start + spec.dispatch)
            .filter(|_| spec.dispatch < run.len)
            .ok_or_else(|| {
                Refusal(
                    "binding",
                    format!("{name}: no dispatch {} in the run", spec.dispatch),
                )
            })?;
        let sbuf = sbuf_of(dd, spec.slot).ok_or_else(|| {
            Refusal(
                "binding",
                format!(
                    "{name}: dispatch {} binds no storage buffer {}",
                    spec.dispatch, spec.slot
                ),
            )
        })?;
        let start = blob_start(sbuf.address, spec.offset).ok_or_else(|| {
            Refusal(
                "binding",
                format!(
                    "{name}: address {:#x} is below offset {:#x}",
                    sbuf.address, spec.offset
                ),
            )
        })?;
        let at = cx.guest_offset(start, spec.len).ok_or_else(|| {
            Refusal(
                "memory",
                format!(
                    "{name}: blob {start:#x} + {:#x} is outside guest memory",
                    spec.len
                ),
            )
        })?;
        let len = spec.len as usize;
        cx.guest
            .with_bytes(at, len, |bytes| {
                h.write_usize(bytes.len());
                h.write(bytes);
            })
            .map_err(|e| Refusal("memory", format!("{name}: blob read: {e}")))?;
        starts.push(start);
        ranges.push((at, len));
    }
    Ok((starts, ranges, h.finish()))
}

/// Copies the located weight blobs out of guest memory (used only on cache miss or diagnostic capture).
pub(super) fn read_guest_blobs(
    name: &str,
    ranges: &[(u64, usize)],
    cx: &PrepareCx<'_>,
    out: &mut Vec<Vec<u8>>,
) -> Result<(), Refusal> {
    if out.len() != ranges.len() {
        out.resize_with(ranges.len(), Vec::new);
    }
    for (&(at, len), bytes) in ranges.iter().zip(out.iter_mut()) {
        bytes.resize(len, 0);
        cx.guest
            .read(at, bytes)
            .map_err(|e| Refusal("memory", format!("{name}: blob read: {e}")))?;
    }
    Ok(())
}

/// The command indices of the first and the last dispatch of the run, when only dispatches, barriers and fences lie
/// between them (plus `Cmd::BufferCopy` when `allow_buffer_copy` is set). A texture copy or a draw inside the run
/// would mean that the game does more than the chain.
pub(super) fn run_commands(
    cmds: &[Cmd],
    run: Run,
    allow_buffer_copy: bool,
) -> Option<(usize, usize)> {
    let mut seen = 0usize;
    let mut inside = 0usize;
    let (mut first, mut last) = (None, None);
    for (i, c) in cmds.iter().enumerate() {
        match c {
            Cmd::Dispatch { .. } => {
                if seen >= run.start && seen < run.start + run.len {
                    first.get_or_insert(i);
                    last = Some(i);
                    inside += 1;
                }
                seen += 1;
            }
            Cmd::Barrier(_) | Cmd::Sync => {}
            Cmd::BufferCopy if allow_buffer_copy => {}
            _ if first.is_some() && seen < run.start + run.len => return None,
            _ => {}
        }
    }
    if inside != run.len {
        return None;
    }
    first.zip(last)
}

/// The plans the cache keeps. A plan of a network holds tens of MB of scratch, and the game uses one or two at a time
/// (dynamic resolution makes a new size now and then), so the cache is small and drops the least recently used.
/// `NXKIT_NATIVE_CACHE=<n>` changes it.
pub(super) fn cache_max() -> usize {
    crate::settings::env().native_cache
}
