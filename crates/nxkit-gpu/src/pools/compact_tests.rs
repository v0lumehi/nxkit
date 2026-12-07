//! Unit tests for `PoolSet::compact` and `PoolSnapshot` 2 MiB `ChunkIndex`.

use super::*;

struct TestPins;

impl PagePins for TestPins {
    fn pin(&self, _start: u64, _end: u64) {}
    fn unpin(&self, _start: u64, _end: u64) {}
}

fn host(va: u64) -> u64 {
    va - VA + HOST
}

const K16: u64 = PAGE;
const SLAB: u64 = 2 << 20;
const VA: u64 = 0x10_0000_0000;
const HOST: u64 = 0x7000_0000_0000;

struct Dummy;

impl Backing for Dummy {
    fn real_base(&self) -> u64 {
        0x1000
    }
}

#[test]
fn compact_merges_adjacent_and_near_slabs_within_limits() {
    let set =
        PoolSet::new(VA, HOST, |_, _| Ok(Dummy), Arc::new(TestPins)).with_slabs(128 << 20, SLAB);

    // Adjacent slabs 0 and 1, plus a 4 MiB gap to slab 4 (all should merge when max_gap = 4 MiB).
    let a = set.register(VA + K16, K16, 0).unwrap();
    let b = set.register(VA + SLAB + K16, K16, 0).unwrap();
    let c = set.register(VA + 4 * SLAB + K16, K16, 0).unwrap();
    // Slab separated by > 4 MiB stays separate.
    let d = set.register(VA + 8 * SLAB + K16, K16, 0).unwrap();
    // Reject any multi-page backing spanning host(VA + SLAB) so compact skips the unmapped edge safely.
    let set_gap = PoolSet::new(
        VA,
        HOST,
        |s, l| {
            if l > K16 && s <= host(VA + SLAB) && s + l > host(VA + SLAB) {
                Err("edge".into())
            } else {
                Ok(Dummy)
            }
        },
        Arc::new(TestPins),
    )
    .with_slabs(128 << 20, SLAB);
    set_gap.register(VA + K16, K16, 0).unwrap();
    set_gap.register(VA + SLAB + K16, K16, 0).unwrap();
    set_gap.register(VA + 2 * SLAB + K16, K16, 0).unwrap();
    assert_eq!(set_gap.compact(4 << 20, 512 << 20, 512 << 20), 0);

    // Respect max_buf: 5 slabs = 10 MiB > 6 MiB, so only first 2 slabs (4 MiB) merge if capped at 6 MiB.
    assert_eq!(set.compact(4 << 20, 6 << 20, 512 << 20), 1);
    let snap = set.current();
    assert!(Arc::ptr_eq(&snap.entries()[0].buf, &snap.entries()[1].buf));
    assert!(!Arc::ptr_eq(&snap.entries()[1].buf, &snap.entries()[2].buf));
    assert_ne!(snap.entries()[0].id, a);
    assert_ne!(snap.entries()[1].id, b);
    assert_eq!(snap.entries()[2].id, c);
    assert_eq!(snap.entries()[3].id, d);

    // Now allow full 512 MiB buffer: merges slabs (0+1) with slab 4, while slab 8 (gap 6 MiB > 4 MiB) stays separate.
    assert_eq!(set.compact(4 << 20, 512 << 20, 512 << 20), 1);
    let snap = set.current();
    assert!(Arc::ptr_eq(&snap.entries()[0].buf, &snap.entries()[2].buf));
    assert_eq!(snap.entries()[0].buf.va_start(), VA);
    assert_eq!(snap.entries()[0].buf.len(), 5 * SLAB);
    assert!(!Arc::ptr_eq(&snap.entries()[2].buf, &snap.entries()[3].buf));
    assert_eq!(set.compact(4 << 20, 512 << 20, 512 << 20), 0);
    set.drain_graveyard();
}

#[test]
fn compact_respects_max_bytes_budget() {
    let set =
        PoolSet::new(VA, HOST, |_, _| Ok(Dummy), Arc::new(TestPins)).with_slabs(128 << 20, SLAB);
    // Run 1: slabs 0, 1 (4 MiB). Run 2: slabs 10, 11 (4 MiB).
    set.register(VA + K16, K16, 0).unwrap();
    set.register(VA + SLAB + K16, K16, 0).unwrap();
    set.register(VA + 10 * SLAB + K16, K16, 0).unwrap();
    set.register(VA + 11 * SLAB + K16, K16, 0).unwrap();
    // Budget allows 1 run (4 MiB), leaves second run for next pass.
    assert_eq!(set.compact(0, 512 << 20, 4 << 20), 1);
    assert_eq!(set.compact(0, 512 << 20, 4 << 20), 1);
    assert_eq!(set.compact(0, 512 << 20, 4 << 20), 0);
}

#[test]
fn compact_absorbs_16k_fallback_entries_and_reports_work() {
    let set =
        PoolSet::new(VA, HOST, |_, _| Ok(Dummy), Arc::new(TestPins)).with_slabs(128 << 20, SLAB);
    for i in 0..9u64 {
        set.register(VA + (i + 1) * SLAB - K16, 2 * K16, 0).unwrap();
    }
    assert!(set.has_compact_work(8 << 20, 1024 << 20));
    assert_eq!(set.compact(8 << 20, 1024 << 20, 1024 << 20), 1);
    let snap = set.current();
    assert_eq!(snap.entries().len(), 9);
    for e in snap.entries().iter().skip(1) {
        assert!(Arc::ptr_eq(&snap.entries()[0].buf, &e.buf));
    }
    assert!(!set.has_compact_work(8 << 20, 1024 << 20));
}

#[test]
fn compact_bisects_across_vm_boundary_and_learns_split() {
    let split = host(VA + 3 * SLAB);
    let set = PoolSet::new(
        VA,
        HOST,
        move |s, l| {
            if s < split && s + l > split {
                Err("vm region split".into())
            } else {
                Ok(Dummy)
            }
        },
        Arc::new(TestPins),
    )
    .with_slabs(128 << 20, SLAB);
    for i in 0..6u64 {
        set.register(VA + i * SLAB + K16, K16, 0).unwrap();
    }
    assert!(set.has_compact_work(0, 1024 << 20));
    assert_eq!(set.compact(0, 1024 << 20, 1024 << 20), 2);
    let snap = set.current();
    assert_eq!(snap.entries()[0].buf.len(), 3 * SLAB);
    assert!(Arc::ptr_eq(&snap.entries()[0].buf, &snap.entries()[2].buf));
    assert!(!Arc::ptr_eq(&snap.entries()[2].buf, &snap.entries()[3].buf));
    assert_eq!(snap.entries()[3].buf.len(), 3 * SLAB);
    assert!(Arc::ptr_eq(&snap.entries()[3].buf, &snap.entries()[5].buf));
    assert!(!set.has_compact_work(0, 1024 << 20));
}

#[test]
fn chunk_index_matches_linear_scan_across_boundaries() {
    let set =
        PoolSet::new(VA, HOST, |_, _| Ok(Dummy), Arc::new(TestPins)).with_slabs(512 << 20, SLAB);
    // >= 64 pools: tiny pools inside chunks, exact-boundary pools, multi-slab pools, and gaps.
    for i in 0..40u64 {
        let base = VA + i * SLAB;
        set.register(base, K16, 0).unwrap();
        set.register(base + 4 * K16, 2 * K16, 0).unwrap();
    }
    set.register(VA + 42 * SLAB + SLAB - K16, SLAB + 2 * K16, 0)
        .unwrap();
    set.register(VA + 50 * SLAB, SLAB, 0).unwrap();

    let snap = set.current();
    assert!(snap.entries().len() >= 82);
    let linear_find = |va: u64| -> Option<u32> {
        snap.entries()
            .iter()
            .position(|e| e.start <= va && va < e.end)
            .map(|i| i as u32)
    };

    let mut probes = vec![VA - K16, VA, VA + 100 * SLAB];
    for e in snap.entries() {
        probes.push(e.start - 1);
        probes.push(e.start);
        probes.push(e.start + (e.end - e.start) / 2);
        probes.push(e.end - 1);
        probes.push(e.end);
    }
    for i in 0..55u64 {
        let b = VA + i * SLAB;
        probes.push(b - 1);
        probes.push(b);
        probes.push(b + 1);
    }
    for va in probes {
        let expected = linear_find(va);
        let got = snap.resolve_start(va).ok().map(|l| l.pool);
        assert_eq!(got, expected, "mismatch at va={va:#x}");
    }
}

#[test]
fn with_slabs_range_keeps_lower_pools_page_rounded_and_uncompacted() {
    let set = PoolSet::new(VA, HOST, |_, _| Ok(Dummy), Arc::new(TestPins)).with_slabs_range(
        VA + 2 * SLAB,
        VA + 16 * SLAB,
        SLAB,
    );
    // Below slab_start (e.g. module writable .data/.bss): exact 16 KiB buffer, never 2 MiB slab.
    set.register(VA + K16, K16, 0).unwrap();
    set.register(VA + SLAB + K16, K16, 0).unwrap();
    // Above slab_start: uses 2 MiB slabs and compacts into a single 4 MiB arena.
    set.register(VA + 2 * SLAB + K16, K16, 0).unwrap();
    set.register(VA + 3 * SLAB + K16, K16, 0).unwrap();
    assert_eq!(set.compact(0, 1024 << 20, 1024 << 20), 1);
    let snap = set.current();
    assert_eq!(snap.entries()[0].buf.va_start(), VA + K16);
    assert_eq!(snap.entries()[0].buf.len(), K16);
    assert_eq!(snap.entries()[1].buf.va_start(), VA + SLAB + K16);
    assert_eq!(snap.entries()[1].buf.len(), K16);
    assert!(!Arc::ptr_eq(&snap.entries()[0].buf, &snap.entries()[1].buf));
    assert_eq!(snap.entries()[2].buf.va_start(), VA + 2 * SLAB);
    assert_eq!(snap.entries()[2].buf.len(), 2 * SLAB);
    assert!(Arc::ptr_eq(&snap.entries()[2].buf, &snap.entries()[3].buf));
}
