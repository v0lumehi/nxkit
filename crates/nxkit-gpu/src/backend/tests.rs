//! Tests for the guest address space of the backend.

use super::*;
use nxkit_metal::{GUEST_VA_BASE, GUEST_VA_MAX, is_guest_va};

fn backend(len: u64) -> Option<(Arc<GuestMemory>, Arc<GpuBackend>)> {
    let ctx = match Context::system_default() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipped: no usable Metal 4 device ({e})");
            return None;
        }
    };
    let guest = Arc::new(GuestMemory::allocate(&ctx, len).unwrap());
    let backend = GpuBackend::new(&ctx, guest.clone(), &GpuSettings::default()).unwrap();
    Some((guest, backend))
}

#[test]
fn the_gpu_base_is_the_virtual_base() {
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    assert_eq!(Backend::gpu_base(&*backend), GUEST_VA_BASE);
    // The buffer has a real address of its own, and the game never sees it.
    assert_ne!(guest.real_base(), GUEST_VA_BASE);
    assert!(!is_guest_va(guest.real_base()));
    assert_eq!(
        Backend::host_range(&*backend),
        Some((guest.host_base(), guest.len()))
    );
}

#[test]
fn a_pool_resolves_from_its_virtual_address_to_the_real_one() {
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    let pool = PoolInfo {
        host: guest.host_base() + 0x4000,
        len: 0x8000,
        flags: 0,
    };
    backend.register_pool(pool).unwrap();
    let snap = backend.pools.current();
    let guest_addr = GUEST_VA_BASE + 0x4000 + 0x123;
    let loc = snap.resolve(guest_addr, 4).unwrap();
    assert_eq!(loc.real, guest.real_base() + 0x4000 + 0x123);
    assert!(!is_guest_va(loc.real));
    // The real address is not a guest address: it resolves to nothing.
    assert!(snap.resolve(loc.real, 4).is_err());
    // The window ends where the guest range does not reach.
    assert!(guest_addr + guest.len() < GUEST_VA_MAX);
}

#[test]
fn the_space_of_the_backend_maps_host_addresses_to_virtual_ones() {
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    let map = backend.guest.address_map();
    assert_eq!(map.gpu_base(), GUEST_VA_BASE);
    assert_eq!(
        map.gpu_address(guest.host_base() + 0x40, 1),
        Ok(GUEST_VA_BASE + 0x40)
    );
}

#[test]
fn fence_wait_scopes_to_requested_fence_without_blocking_when_already_done() {
    let Some((_guest, backend)) = backend(64 << 20) else {
        return;
    };
    backend.done.store(3, Ordering::Release);
    assert_eq!(
        Backend::wait_fence(&*backend, Fence(0), u64::MAX),
        WaitResult::AlreadyDone
    );
    assert_eq!(
        Backend::wait_fence(&*backend, Fence(2), u64::MAX),
        WaitResult::AlreadyDone
    );
    backend.encoded.store(4, Ordering::Release);
    assert_eq!(
        Backend::wait_fence(&*backend, Fence(4), u64::MAX),
        WaitResult::Done
    );
    assert_eq!(backend.done.load(Ordering::Acquire), 4);
}

#[test]
fn a_pool_call_with_the_encoder_lock_free_reaches_the_encoder_at_once() {
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    let host = guest.host_base() + 0x4000;
    backend
        .register_pool(PoolInfo {
            host,
            len: 0x8000,
            flags: 0,
        })
        .unwrap();
    // Read without draining the queue: the op was applied by the call itself.
    assert_eq!(
        locked(&backend.gpu).pools(),
        [(GUEST_VA_BASE + 0x4000, 0x8000)]
    );
    backend.unregister_pool(host);
    assert!(locked(&backend.gpu).pools().is_empty());
    assert_eq!(backend.pool_ops.counts(), (2, 0));
}

#[test]
fn pool_calls_during_an_encode_are_applied_in_order_at_the_next_lock() {
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    let host = guest.host_base() + 0x4000;
    let pool = PoolInfo {
        host,
        len: 0x8000,
        flags: 0,
    };
    {
        // An encode holds the lock: the calls return without it.
        let held = locked(&backend.gpu);
        backend.register_pool(pool).unwrap();
        backend.unregister_pool(host);
        backend.register_pool(pool).unwrap();
        assert!(held.pools().is_empty());
        // The snapshot of the next flush has the pool at once.
        assert!(
            backend
                .pools
                .current()
                .resolve(GUEST_VA_BASE + 0x4000, 4)
                .is_ok()
        );
    }
    assert_eq!(backend.pool_ops.counts(), (0, 3));
    // Register, unregister, register: one pool is left, not none.
    assert_eq!(
        backend.lock_gpu().pools(),
        [(GUEST_VA_BASE + 0x4000, 0x8000)]
    );
}

#[test]
fn a_pool_outside_guest_memory_fails_at_the_call_even_while_an_encode_runs() {
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    let bad = PoolInfo {
        host: guest.host_base() + guest.len() - 0x1000,
        len: 0x8000,
        flags: 0,
    };
    {
        let _held = locked(&backend.gpu);
        assert!(backend.register_pool(bad).is_err());
    }
    assert!(backend.register_pool(bad).is_err());
    assert_eq!(backend.pool_ops.counts(), (0, 0));
    assert!(backend.lock_gpu().pools().is_empty());
}

#[test]
fn the_event_signals_of_a_frame_reach_the_counter_word_and_not_the_counter_reports() {
    use crate::detail::{CounterReport, REPORT_EVENT_ADD, REPORT_EVENT_WRITE};
    let Some((guest, backend)) = backend(1 << 20) else {
        return;
    };
    let word = guest.host_base() + 0x40;
    let counter = |off: u64| {
        let mut b = [0u8; 4];
        guest.read(off, &mut b).unwrap();
        u32::from_le_bytes(b)
    };
    let detail = FrameDetail {
        reports: vec![
            CounterReport {
                kind: REPORT_EVENT_WRITE,
                value: 5,
                addr: word,
            },
            CounterReport {
                kind: REPORT_EVENT_ADD,
                value: 3,
                addr: word,
            },
            CounterReport {
                kind: crate::detail::REPORT_VALUE,
                value: 1,
                addr: GUEST_VA_BASE + 0x100,
            },
        ],
        ..FrameDetail::default()
    };
    // A frame without a batch is complete at once.
    backend.events.hold(1, &detail.reports, None);
    backend.hold_counters(
        Fence(1),
        &detail,
        &Ok::<EncodeReport, ()>(EncodeReport::default()),
    );
    assert_eq!(counter(0x40), 8);
    let held = locked(&backend.counters).clone();
    assert_eq!(held.len(), 1, "only the value report waits for the GPU");
    assert_eq!(held[0].1.kind, crate::detail::REPORT_VALUE);
}

#[test]
fn a_deferred_submit_walks_with_the_device_origin_captured_before_a_device_mode_change() {
    let Some((_guest, backend)) = backend(1 << 20) else {
        return;
    };
    backend.device_modes(true, false);
    let first = backend.submit(1, &[], false).unwrap();
    backend.device_modes(false, false);
    let second = backend.submit(2, &[], true).unwrap();
    backend.device_modes(true, false);
    // Neither walk runs until after the mode changed, as with a held submit or the helper thread.
    second();
    first();
    let walker = locked(&*backend.walker);
    assert_eq!(walker.origins(1), Some([true, false]));
    assert_eq!(walker.origins(2), Some([false, true]));
}

#[test]
fn stale_owned_prewalk_is_skipped_after_submit_bumps_sequence() {
    let Some((_guest, backend)) = backend(1 << 20) else {
        return;
    };
    backend.device_modes(false, false);
    let stale = backend.prewalk_owned(1, Vec::new(), true).unwrap();
    backend.device_modes(true, false);
    if let Some(d) = backend.submit(1, &[], false) {
        d();
    }
    stale();
    let walker = locked(&*backend.walker);
    assert_eq!(walker.origins(1), Some([true, false]));
}

#[test]
fn other_queue_submit_preserves_prewalk_while_flush_cancels_it() {
    let Some((_guest, backend)) = backend(1 << 20) else {
        return;
    };
    backend.device_modes(true, false);
    let q1_prewalk = backend.prewalk_owned(1, Vec::new(), false).unwrap();
    // Submitting on queue 2 must not cancel queue 1's queued prewalk.
    if let Some(d) = backend.submit(2, &[], true) {
        d();
    }
    q1_prewalk();
    {
        let walker = locked(&*backend.walker);
        assert!(walker.has_prewalked(1));
    }
    // Flushing the frame cancels queued prewalks on all queues.
    let q2_prewalk = backend.prewalk_owned(2, Vec::new(), true).unwrap();
    let mut table = nxkit_nvn::resource::ResourceTable::default();
    let descriptors = nxkit_nvn::descriptors::Descriptors::new();
    backend
        .flush_frame_owned(
            Frame::default(),
            PassPlan::default(),
            FlushReason::Present,
            Fence(1),
            FlushCx {
                table: &mut table,
                descriptors: &descriptors,
                vpools: None,
            },
        )
        .unwrap();
    q2_prewalk();
    let walker = locked(&*backend.walker);
    assert!(!walker.has_prewalked(2));
}

#[test]
fn the_depth_mode_of_the_device_reaches_the_pipelines() {
    let Some((_guest, backend)) = backend(1 << 20) else {
        return;
    };
    assert!(!backend.lock_gpu().depth_zero_to_one());
    backend.device_modes(true, true);
    assert!(backend.lock_gpu().depth_zero_to_one());
    backend.device_modes(false, false);
    assert!(!backend.lock_gpu().depth_zero_to_one());
}

#[test]
fn pools_mode_allows_module_data_below_slab_start_and_rejects_exec_overlap() {
    let Ok(ctx) = Context::system_default() else {
        return;
    };
    let space = GuestSpace::sparse(8 << 20).unwrap();
    let base = space.host_base();
    let exec_range = (base, base + 0x10_0000);
    let data_pool = base + 0x10_4000;
    let slab_start = base + 0x20_0000;
    let backend = GpuBackend::with_guest(
        &ctx,
        GuestBuffer::Pools {
            space,
            slab_start,
            no_gpu_ranges: vec![exec_range],
            pins: Arc::new(crate::guestpools::NoPins),
        },
        &GpuSettings::default(),
    )
    .unwrap();
    // Module .data/.bss below `slab_start` registers with an exact 16 KiB buffer.
    backend
        .register_pool(PoolInfo {
            host: data_pool,
            len: 0x4000,
            flags: 0,
        })
        .unwrap();
    let snap = backend.pools.current();
    let loc = snap.resolve(GUEST_VA_BASE + (data_pool - base), 4).unwrap();
    assert_eq!(snap.entries()[loc.pool as usize].buf.len(), 0x4000);
    // File-mapped `Prot::Exec` module code is rejected.
    let err = backend.register_pool(PoolInfo {
        host: base + 0x4000,
        len: 0x4000,
        flags: 0,
    });
    assert!(err.is_err());
}
