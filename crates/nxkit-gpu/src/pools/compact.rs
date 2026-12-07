//! Arena compaction with bisect-on-failure across Horizon VM boundaries (`PoolSet::compact`).

use super::set::{FastSet, MIN_SLAB, SlabCfg, is_slab_buf};
use super::*;

type Block = (usize, usize, u64, u64, usize, bool);

fn flush_run<B: Backing>(
    old: &[PoolEntry<B>],
    runs: &mut Vec<(usize, usize, u64, u64)>,
    run: Option<(usize, u64, u64, usize, bool)>,
    ehi: usize,
    unpromotable: &FastSet<u64>,
) {
    if let Some((elo, rstart, rend, distinct, non_slab)) = run
        && (distinct >= 2 || (non_slab && !unpromotable.contains(&rstart)))
        && (elo == 0 || old[elo - 1].end <= rstart)
        && (ehi == old.len() || old[ehi].start >= rend)
    {
        runs.push((elo, ehi, rstart, rend));
    }
}

fn find_compact_runs<B: Backing>(
    old: &[PoolEntry<B>],
    cfg: SlabCfg,
    max_gap: u64,
    max_buf: u64,
    vm_splits: &FastSet<u64>,
    unpromotable: &FastSet<u64>,
) -> Vec<(usize, usize, u64, u64)> {
    let mut runs = Vec::new();
    let mut active: Option<(usize, u64, u64, usize, bool)> = None;
    for (idx, e) in old.iter().enumerate() {
        if e.buf.mem().is_none() {
            flush_run(old, &mut runs, active.take(), idx, unpromotable);
            continue;
        }
        let s_lo = e.buf.va_start() & !(MIN_SLAB - 1);
        let Some(s_hi) = e
            .buf
            .va_start()
            .saturating_add(e.buf.len())
            .checked_add(MIN_SLAB - 1)
            .map(|v| v & !(MIN_SLAB - 1))
        else {
            flush_run(old, &mut runs, active.take(), idx, unpromotable);
            continue;
        };
        if s_lo < cfg.va_start || s_hi > cfg.va_end {
            flush_run(old, &mut runs, active.take(), idx, unpromotable);
            continue;
        }
        let non_slab = !is_slab_buf(&e.buf);
        if let Some((_, rstart, ref mut rend, ref mut distinct, ref mut has_non_slab)) = active {
            if Arc::ptr_eq(&e.buf, &old[idx - 1].buf) {
                continue;
            }
            let next_end = (*rend).max(s_hi);
            let split_between = if s_lo == *rend {
                vm_splits.contains(rend)
            } else if s_lo > *rend {
                vm_splits.iter().any(|&s| (*rend..=s_lo).contains(&s))
            } else {
                false
            };
            if !split_between
                && s_lo <= rend.saturating_add(max_gap)
                && next_end.saturating_sub(rstart) <= max_buf
            {
                *rend = next_end;
                *distinct += 1;
                *has_non_slab |= non_slab;
                continue;
            }
            flush_run(old, &mut runs, active.take(), idx, unpromotable);
        }
        if idx == 0 || old[idx - 1].end <= s_lo {
            active = Some((idx, s_lo, s_hi, 1, non_slab));
        }
    }
    flush_run(old, &mut runs, active.take(), old.len(), unpromotable);
    runs
}

fn split_run_blocks<B: Backing>(entries: &[PoolEntry<B>], elo: usize, ehi: usize) -> Vec<Block> {
    let mut blocks: Vec<Block> = Vec::new();
    for (idx, e) in entries.iter().enumerate().take(ehi).skip(elo) {
        let s_lo = e.buf.va_start() & !(MIN_SLAB - 1);
        let s_hi = e
            .buf
            .va_start()
            .saturating_add(e.buf.len())
            .saturating_add(MIN_SLAB - 1)
            & !(MIN_SLAB - 1);
        let non_slab = !is_slab_buf(&e.buf);
        let same_as_prev = idx > elo && Arc::ptr_eq(&e.buf, &entries[idx - 1].buf);
        if let Some(last) = blocks.last_mut()
            && s_lo < last.3
        {
            last.1 = idx + 1;
            last.3 = last.3.max(s_hi);
            if !same_as_prev {
                last.4 += 1;
            }
            last.5 |= non_slab;
        } else {
            blocks.push((idx, idx + 1, s_lo, s_hi, 1, non_slab));
        }
    }
    blocks
}

fn push_slice(
    stack: &mut Vec<(usize, usize, u64, u64)>,
    slice: &[Block],
    unpromotable: &FastSet<u64>,
) {
    let (Some(first), Some(last)) = (slice.first(), slice.last()) else {
        return;
    };
    let multi = slice.len() >= 2 || first.4 >= 2 || slice.iter().any(|b| b.5);
    if !multi {
        return;
    }
    let only_single_non_slab = slice.len() == 1 && first.4 == 1 && first.5;
    if only_single_non_slab && unpromotable.contains(&first.2) {
        return;
    }
    stack.push((first.0, last.1, first.2, last.3));
}

impl<B: Backing> PoolSet<B> {
    /// Returns whether any pool runs can currently be merged within `max_gap` and `max_buf`.
    pub fn has_compact_work(&self, max_gap: u64, max_buf: u64) -> bool {
        let st = self.lock();
        let Some(cfg) = self.slab else {
            return false;
        };
        if self.maker.is_none() {
            return false;
        }
        !find_compact_runs(
            &st.current.entries,
            cfg,
            max_gap,
            max_buf,
            &st.vm_splits,
            &st.unpromotable,
        )
        .is_empty()
    }

    /// Merges runs of adjacent or near-adjacent pools separated by at most `max_gap` bytes into contiguous arena
    /// buffers of at most `max_buf` bytes each, bisecting around VM region splits until `max_bytes` is reached.
    pub fn compact(&self, max_gap: u64, max_buf: u64, max_bytes: u64) -> usize {
        let mut st = self.lock();
        let Some(cfg) = self.slab else {
            return 0;
        };
        if self.maker.is_none() {
            return 0;
        }
        let runs = find_compact_runs(
            &st.current.entries,
            cfg,
            max_gap,
            max_buf,
            &st.vm_splits,
            &st.unpromotable,
        );
        if runs.is_empty() {
            return 0;
        }
        let mut entries = st.current.entries.clone();
        let mut stack: Vec<(usize, usize, u64, u64)> = runs.into_iter().rev().collect();
        let mut suspects: Vec<(u64, u64, u64, u64)> = Vec::new();
        let mut budget = 0u64;
        let mut merged = 0usize;
        while let Some((elo, ehi, rstart, rend)) = stack.pop() {
            let rlen = rend - rstart;
            if merged > 0 && budget.saturating_add(rlen) > max_bytes {
                break;
            }
            if let Ok(made) = self.try_make_backing(rstart, rlen, 0, false)
                && made.mem().is_some()
            {
                for e in &mut entries[elo..ehi] {
                    e.buf = Arc::clone(&made);
                    e.id = st.next_id;
                    st.next_id += 1;
                }
                budget = budget.saturating_add(rlen);
                merged += 1;
                continue;
            }
            let blocks = split_run_blocks(&entries, elo, ehi);
            if blocks.len() < 2 {
                st.unpromotable.insert(rstart);
                continue;
            }
            let half = blocks.len() / 2;
            let mid_l = blocks[half - 1].3;
            let mid_r = blocks[half].2;
            if blocks.len() == 2 {
                st.vm_splits.insert(mid_l);
                if mid_r != mid_l {
                    st.vm_splits.insert(mid_r);
                }
            } else {
                suspects.push((rstart, mid_l, mid_r, rend));
            }
            push_slice(&mut stack, &blocks[half..], &st.unpromotable);
            push_slice(&mut stack, &blocks[..half], &st.unpromotable);
        }
        for (lo, mid_l, mid_r, hi) in suspects {
            let covers = |a: u64, b: u64| {
                let i = entries.partition_point(|e| e.end <= a);
                entries.get(i).filter(|e| {
                    let bs = e.buf.va_start();
                    bs <= a && bs.saturating_add(e.buf.len()) >= b
                })
            };
            if let (Some(l), Some(r)) = (covers(lo, mid_l), covers(mid_r, hi))
                && !Arc::ptr_eq(&l.buf, &r.buf)
            {
                st.vm_splits.insert(mid_l);
                if mid_r != mid_l {
                    st.vm_splits.insert(mid_r);
                }
            }
        }
        if merged > 0 {
            self.publish(&mut st, entries);
        }
        merged
    }
}
