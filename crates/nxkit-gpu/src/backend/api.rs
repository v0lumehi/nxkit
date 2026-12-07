//! The `Backend` trait of [`GpuBackend`]: what the front end calls for queues, fences, memory and presents.

use super::poolops::PoolOp;
use super::*;

impl Backend for GpuBackend {
    fn gpu_base(&self) -> u64 {
        self.guest.address_map().gpu_base()
    }

    fn host_range(&self) -> Option<(u64, u64)> {
        Some((self.guest.host_base(), self.guest.len()))
    }

    fn virtual_window(&self) -> Option<(u64, u64)> {
        crate::upload::virtual_window(self.guest.address_map().gpu_base(), self.guest.len())
    }

    fn register_pool(&self, pool: PoolInfo) -> BackendResult<()> {
        let map = self.guest.address_map();
        let gpu_addr = map.gpu_address(pool.host, pool.len).map_err(fail)?;
        // The check of `Gpu::register_pool`, made here so the error comes back now and the queued op cannot fail.
        map.host_address(gpu_addr, pool.len).map_err(fail)?;
        // A pool of no bytes holds no address. The encoder still hears of it, as before.
        if pool.len > 0 {
            let page_mask = nxkit_metal::PAGE_SIZE - 1;
            let p_start = pool.host & !page_mask;
            let p_end = pool
                .host
                .checked_add(pool.len)
                .and_then(|e| e.checked_add(page_mask))
                .map(|e| e & !page_mask)
                .ok_or_else(|| {
                    fail(format_args!(
                        "bad pool range {:#x}+{:#x}",
                        pool.host, pool.len
                    ))
                })?;
            if self
                .no_gpu_ranges
                .iter()
                .any(|&(s, e)| p_start < e && p_end > s)
            {
                return Err(fail(format_args!(
                    "range {:#x}+{:#x} overlaps file-mapped module code",
                    pool.host, pool.len
                )));
            }
            self.pools
                .register(gpu_addr, pool.len, pool.flags)
                .map_err(|e| fail(format_args!("bad pool range {:#x}+{:#x}", e.start, e.len)))?;
        }
        self.pool_ops.run(
            &self.gpu,
            PoolOp::Register {
                addr: gpu_addr,
                len: pool.len,
                flags: pool.flags,
            },
        );
        Ok(())
    }

    fn unregister_pool(&self, host: u64) {
        if let Ok(gpu_addr) = self.guest.address_map().gpu_address(host, 1) {
            self.pools.unregister(gpu_addr);
            self.pool_ops
                .run(&self.gpu, PoolOp::Unregister { addr: gpu_addr });
        }
    }

    fn map_pool_window(&self, window: PoolInfo) {
        if let Ok(gpu_addr) = self
            .guest
            .address_map()
            .gpu_address(window.host, window.len)
        {
            self.pool_ops.run(
                &self.gpu,
                PoolOp::Map {
                    addr: gpu_addr,
                    len: window.len,
                    flags: window.flags,
                },
            );
        }
    }

    fn unmap_pool_window(&self, host: u64, len: u64) {
        if let Ok(gpu_addr) = self.guest.address_map().gpu_address(host, len) {
            self.pool_ops.run(
                &self.gpu,
                PoolOp::Unmap {
                    addr: gpu_addr,
                    len,
                },
            );
        }
    }

    fn device_modes(&self, origin_lower_left: bool, depth_zero_to_one: bool) {
        self.device_lower_left
            .store(origin_lower_left, Ordering::Release);
        self.lock_gpu().set_depth_zero_to_one(depth_zero_to_one);
    }

    fn submit<'a>(
        &'a self,
        queue: u64,
        handles: &'a [CommandHandle],
        origin_lower_left: bool,
    ) -> Option<Deferred<'a>> {
        self.prewalk_epoch.bump_queue(queue);
        let ready = &self.prewalk_ready;
        self.walk_later(queue, origin_lower_left, move |w, mem| {
            w.submit(mem, queue, handles);
            if !w.has_prewalk(queue) {
                ready.clear(queue);
            }
        })
    }

    fn submit_owned(
        &self,
        queue: u64,
        handles: Vec<CommandHandle>,
        origin_lower_left: bool,
    ) -> Option<Box<dyn FnOnce() + Send + 'static>> {
        self.prewalk_epoch.bump_queue(queue);
        let device = self.device_lower_left.load(Ordering::Acquire);
        let walker = Arc::clone(&self.walker);
        let guest = self.guest.clone();
        let ready = Arc::clone(&self.prewalk_ready);
        Some(Box::new(move || {
            let mut w = locked(&*walker);
            w.device_origin(device);
            w.queue_origin(queue, origin_lower_left);
            w.submit(&mut GuestView(guest), queue, &handles);
            if !w.has_prewalk(queue) {
                ready.clear(queue);
            }
        }))
    }

    fn prewalk<'a>(
        &'a self,
        queue: u64,
        handles: &'a [CommandHandle],
        origin_lower_left: bool,
    ) -> Option<Deferred<'a>> {
        let ready = &self.prewalk_ready;
        self.walk_later(queue, origin_lower_left, move |w, mem| {
            w.prewalk(mem, queue, handles, origin_lower_left);
            if w.has_prewalk(queue) {
                ready.mark(queue);
            } else {
                ready.clear(queue);
            }
        })
    }

    fn prewalk_owned(
        &self,
        queue: u64,
        handles: Vec<CommandHandle>,
        origin_lower_left: bool,
    ) -> Option<Box<dyn FnOnce() + Send + 'static>> {
        let device = self.device_lower_left.load(Ordering::Acquire);
        let epoch = self.prewalk_epoch.snapshot(queue);
        let walker = Arc::clone(&self.walker);
        let guest = self.guest.clone();
        let prewalk_epoch = Arc::clone(&self.prewalk_epoch);
        let ready = Arc::clone(&self.prewalk_ready);
        Some(Box::new(move || {
            if !prewalk_epoch.matches(queue, epoch) {
                return;
            }
            let mut w = locked(&*walker);
            if !prewalk_epoch.matches(queue, epoch) {
                return;
            }
            w.device_origin(device);
            w.queue_origin(queue, origin_lower_left);
            w.prewalk(&mut GuestView(guest), queue, &handles, origin_lower_left);
            if w.has_prewalk(queue) {
                ready.mark(queue);
            } else {
                ready.clear(queue);
            }
        }))
    }

    fn splits(&self) -> bool {
        true
    }

    fn submit_range(
        &self,
        queue: u64,
        handle: CommandHandle,
        start: Vec<u64>,
        stop: Option<Vec<u64>>,
        origin_lower_left: bool,
    ) -> Option<Deferred<'_>> {
        self.prewalk_epoch.bump_queue(queue);
        let ready = &self.prewalk_ready;
        self.walk_later(queue, origin_lower_left, move |w, mem| {
            w.submit_range(mem, queue, handle.0, &start, stop);
            if !w.has_prewalk(queue) {
                ready.clear(queue);
            }
        })
    }

    fn submit_range_owned(
        &self,
        queue: u64,
        handle: CommandHandle,
        start: Vec<u64>,
        stop: Option<Vec<u64>>,
        origin_lower_left: bool,
    ) -> Option<Box<dyn FnOnce() + Send + 'static>> {
        self.prewalk_epoch.bump_queue(queue);
        let device = self.device_lower_left.load(Ordering::Acquire);
        let walker = Arc::clone(&self.walker);
        let guest = self.guest.clone();
        let ready = Arc::clone(&self.prewalk_ready);
        Some(Box::new(move || {
            let mut w = locked(&*walker);
            w.device_origin(device);
            w.queue_origin(queue, origin_lower_left);
            w.submit_range(&mut GuestView(guest), queue, handle.0, &start, stop);
            if !w.has_prewalk(queue) {
                ready.clear(queue);
            }
        }))
    }

    fn wants_present_flush(&self) -> bool {
        crate::inspect::wants_present_flush()
    }

    fn prewalk_pieces_owned(
        &self,
        queue: u64,
        pieces: Vec<(CommandHandle, Vec<u64>, Option<Vec<u64>>)>,
        origin_lower_left: bool,
    ) -> Option<Box<dyn FnOnce() + Send + 'static>> {
        let device = self.device_lower_left.load(Ordering::Acquire);
        let epoch = self.prewalk_epoch.snapshot(queue);
        let walker = Arc::clone(&self.walker);
        let guest = self.guest.clone();
        let prewalk_epoch = Arc::clone(&self.prewalk_epoch);
        let ready = Arc::clone(&self.prewalk_ready);
        Some(Box::new(move || {
            if !prewalk_epoch.matches(queue, epoch) {
                return;
            }
            let mut w = locked(&*walker);
            if !prewalk_epoch.matches(queue, epoch) {
                return;
            }
            w.device_origin(device);
            w.queue_origin(queue, origin_lower_left);
            w.prewalk_pieces(&mut GuestView(guest), queue, &pieces, origin_lower_left);
            if w.has_prewalk(queue) {
                ready.mark(queue);
            } else {
                ready.clear(queue);
            }
        }))
    }

    fn prewalk_ops_owned(
        &self,
        queue: u64,
        ops: Vec<nxkit_nvn::backend::PrewalkOp>,
    ) -> Option<Box<dyn FnOnce() + Send + 'static>> {
        let device = self.device_lower_left.load(Ordering::Acquire);
        let epoch = self.prewalk_epoch.snapshot(queue);
        let walker = Arc::clone(&self.walker);
        let guest = self.guest.clone();
        let prewalk_epoch = Arc::clone(&self.prewalk_epoch);
        let ready = Arc::clone(&self.prewalk_ready);
        Some(Box::new(move || {
            if !prewalk_epoch.matches(queue, epoch) {
                return;
            }
            let mut w = locked(&*walker);
            if !prewalk_epoch.matches(queue, epoch) {
                return;
            }
            w.device_origin(device);
            w.prewalk_ops(&mut GuestView(guest), queue, &ops);
            if w.has_prewalk(queue) {
                ready.mark(queue);
            } else {
                ready.clear(queue);
            }
        }))
    }

    fn has_prewalk(&self, queue: u64) -> bool {
        self.prewalk_ready.contains(queue)
    }

    fn flush_frame(
        &self,
        frame: &Frame,
        plan: &PassPlan,
        reason: FlushReason,
        fence: Fence,
        cx: FlushCx<'_>,
    ) -> BackendResult<()> {
        self.flush_frame_owned(frame.clone(), plan.clone(), reason, fence, cx)
    }

    fn take_recycled_frame(&self) -> Option<(Frame, PassPlan)> {
        locked(&self.frame_pool).take()
    }

    fn flush_frame_owned(
        &self,
        frame: Frame,
        plan: PassPlan,
        _reason: FlushReason,
        fence: Fence,
        cx: FlushCx<'_>,
    ) -> BackendResult<()> {
        self.prewalk_epoch.bump_flush();
        self.prewalk_ready.clear_all();
        let mut detail = {
            let mut walker = locked(&*self.walker);
            let counters = walker.take_counters();
            if self.diag.stats() && self.reports.load(Ordering::Relaxed).is_multiple_of(30) {
                eprintln!("nxkit-gpu: walk: {counters:?}");
            }
            walker.take()
        };
        if !matches(&frame, &detail) {
            eprintln!(
                "nxkit-gpu: the walked detail does not match the frame, its draws are skipped"
            );
            // The event signals stay: a game that polls a counter would wait for ever without them.
            let reports = std::mem::take(&mut detail.reports);
            detail = FrameDetail {
                reports: reports.into_iter().filter(|r| r.is_event()).collect(),
                ..FrameDetail::default()
            };
        }
        // The snapshot of the flush: a pool the game finalizes after this point still serves the frame.
        let pools = self.pools.current();
        let pools = match cx.vpools.clone() {
            Some(t) => Arc::new(pools.with_vpools(t)),
            None => pools,
        };
        if let Some(enc) = &self.enc {
            let settled = enc.settle();
            if let Some(update) = &settled.update {
                update.apply(cx.table);
            }
            if !enc.is_dead() {
                let mut snapshot = locked(&self.snap_pool).take().unwrap_or_default();
                snapshot.capture_into(
                    &frame,
                    &plan,
                    &detail,
                    cx.table,
                    cx.descriptors,
                    &self.pool_hint.ids(),
                    self.pool_hint.sampler_epoch(),
                );
                let job = Box::new(Job {
                    frame,
                    plan,
                    detail,
                    snapshot,
                    pools,
                    fence,
                });
                if !enc.submit(job) {
                    return Err(BackendError("the encoder thread is gone".into()));
                }
                return settled.error.map_or(Ok(()), |e| Err(BackendError(e)));
            }
        }
        let r = self.flush_sync(&frame, &plan, &pools, fence, &detail, cx);
        self.dropper.drop_later((frame, plan, detail));
        r
    }

    fn forced_waits(&self, _fence: Fence, _waits: &[nxkit_nvn::backend::ForcedWait]) {}

    fn cpu_event_signalled(&self, word: u64) {
        self.events.cpu_signalled(word);
    }

    fn settle(&self, table: &mut ResourceTable) {
        if let Some(update) = self.enc.as_ref().and_then(|enc| enc.settle().update) {
            update.apply(table);
        }
    }

    fn present(&self, present: Present) -> BackendResult<()> {
        self.diag.asked();
        self.asked.fetch_add(1, Ordering::AcqRel);
        let origin_lower_left = self.device_lower_left.load(Ordering::Acquire);
        match &self.enc {
            Some(enc)
                if enc.send(Msg::Present {
                    present,
                    origin_lower_left,
                }) =>
            {
                Ok(())
            }
            _ => self.present_now(present, origin_lower_left),
        }
    }

    fn wait_fence(&self, fence: Fence, _timeout_ns: u64) -> WaitResult {
        let r = self.wait_fence_now(fence);
        if matches!(r, WaitResult::Done | WaitResult::AlreadyDone) {
            self.events.waited(fence.0);
        }
        r
    }

    fn wait_idle(&self) {
        if let Some(enc) = &self.enc {
            enc.wait_idle();
        }
        self.drain();
    }

    fn program_set(&self, program: u64, stages: &[StageKey]) {
        self.prewalk_ready.clear_all();
        locked(&*self.walker).program_set(program, stages);
    }

    fn program_released(&self, program: u64) {
        self.prewalk_ready.clear_all();
        locked(&*self.walker).program_released(program);
    }

    fn recording_invalidated(&self, start: u64, end: u64) {
        self.invalidations.push(start, end);
    }

    fn acquire(&self, _window: u64, _index: u32) {
        let mut pending = locked(&self.pending);
        if self.enc.is_some() {
            // With the encoder thread a frame reaches the queue only after its encode, so the queue does not see the
            // frames that wait for the encoder. Counted from the game's presents, at most MAX_PENDING frames are on
            // their way to the screen. Without this limit, the game ran frames ahead and each frame showed 80 ms after
            // it. Also, the textures that the game wrote for later frames reached the encodes of earlier frames.
            let in_flight = |_: &Vec<Pending>| {
                self.asked
                    .load(Ordering::Acquire)
                    .saturating_sub(self.shown_upto.load(Ordering::Acquire))
            };
            while in_flight(&pending) >= MAX_PENDING as u64 {
                let (guard, timeout) = self
                    .freed
                    .wait_timeout(pending, ACQUIRE_WAIT)
                    .unwrap_or_else(PoisonError::into_inner);
                pending = guard;
                if timeout.timed_out() {
                    break;
                }
            }
            return;
        }
        while pending.len() >= MAX_PENDING {
            let (guard, timeout) = self
                .freed
                .wait_timeout(pending, ACQUIRE_WAIT)
                .unwrap_or_else(PoisonError::into_inner);
            pending = guard;
            if timeout.timed_out() {
                pending.remove(0);
            }
        }
    }

    fn texture_created(&self, record: &TextureRecord) {
        self.retire(record.id);
    }

    fn texture_finalized(&self, id: TexId) {
        self.retire(id);
    }

    fn sampler_registered(&self, _id: u32, _sampler: &Tsc) {}

    fn sampler_released(&self, _id: u32) {}
}

impl GpuBackend {
    /// Fence-scoped wait: waits until `fence` completes.
    fn wait_fence_now(&self, fence: Fence) -> WaitResult {
        if fence.0 == 0 || fence.0 <= self.done.load(Ordering::Acquire) {
            return WaitResult::AlreadyDone;
        }
        if crate::diag::knob_on(crate::diag::KnobBits::NO_WAIT) {
            return WaitResult::AlreadyDone;
        }
        if self.wait_done(fence.0) {
            WaitResult::Done
        } else {
            WaitResult::Failed
        }
    }

    /// Waits until the GPU is done with `older` and every frame before it, and writes the reports of those frames.
    fn wait_done(&self, older: u64) -> bool {
        if let Some(enc) = &self.enc {
            let reached = || self.encoded.load(Ordering::Acquire) >= older;
            if !enc.wait_for(reached) || enc.has_error() {
                return false;
            }
        }
        let (finished, ok) = self.finish_batches(older);
        if !ok {
            return false;
        }
        if let Some((_, stats)) = finished.last() {
            self.screen
                .set_gpu_ms((stats.gpu_end_s - stats.gpu_start_s) * 1e3);
        }
        self.write_counters(older, &finished);
        self.done.fetch_max(older, Ordering::AcqRel);
        true
    }
}
