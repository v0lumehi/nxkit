//! The device, the Metal 4 command queue, the compiler and the residency set.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4CommandQueue, MTL4Compiler, MTL4CompilerDescriptor, MTLAllocation,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
};

use crate::error::{MetalError, Result, create};
use crate::fence::Fence;

pub(crate) type RawDevice = Retained<ProtocolObject<dyn MTLDevice>>;
pub(crate) type RawQueue = Retained<ProtocolObject<dyn MTL4CommandQueue>>;
pub(crate) type RawCompiler = Retained<ProtocolObject<dyn MTL4Compiler>>;
pub(crate) type RawResidency = Retained<ProtocolObject<dyn MTLResidencySet>>;

/// Maximum allocations per dynamic residency shard before overflowing or opening a new shard.
const RESIDENCY_SHARD_CAP: usize = 256;
/// Hard cap on dynamic shards so total queue residency sets (`guest` + dynamic + drawable layer) stay well under Metal 4's limit of 32.
const MAX_DYNAMIC_SHARDS: usize = 16;

struct ResidencyShard {
    raw: RawResidency,
    count: usize,
    dirty: bool,
    requested: bool,
}

impl ResidencyShard {
    fn commit_if_dirty(&mut self) {
        if self.dirty {
            self.dirty = false;
            self.raw.commit();
            if !self.requested {
                self.raw.requestResidency();
                self.requested = true;
            }
        }
    }
}

struct ResidencySets {
    guest: ResidencyShard,
    shards: Vec<ResidencyShard>,
    index: HashMap<usize, usize>,
}

fn alloc_key(allocation: &ProtocolObject<dyn MTLAllocation>) -> usize {
    std::ptr::from_ref(allocation).cast::<()>() as usize
}

fn new_shard(device: &RawDevice, queue: &RawQueue, capacity: usize) -> Result<ResidencyShard> {
    let desc = MTLResidencySetDescriptor::new();
    // SAFETY: `capacity` is a small bounded hint (`RESIDENCY_SHARD_CAP`).
    unsafe { desc.setInitialCapacity(capacity as _) };
    let raw = device
        .newResidencySetWithDescriptor_error(&desc)
        .map_err(|e| create("residency set", e.localizedDescription()))?;
    queue.addResidencySet(&raw);
    Ok(ResidencyShard {
        raw,
        count: 0,
        dirty: false,
        requested: false,
    })
}

struct Inner {
    device: RawDevice,
    queue: RawQueue,
    compiler: RawCompiler,
    // The residency sets are not safe for concurrent changes, and resources can drop on a Metal thread.
    residency: Mutex<ResidencySets>,
    residency_dirty: AtomicBool,
}

// SAFETY: the device, queue and compiler are documented as thread safe. All changes of the residency set
// take `residency_lock`.
unsafe impl Send for Inner {}
// SAFETY: see `Send`.
unsafe impl Sync for Inner {}

/// The device and everything that belongs to it for the whole run.
///
/// A `Context` is cheap to clone. All clones share the same device, queue and residency set.
#[derive(Clone)]
pub struct Context {
    inner: Arc<Inner>,
}

impl Context {
    /// Opens the system default device and makes the Metal 4 queue, the compiler and the residency set.
    pub fn system_default() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice(
            "MTLCreateSystemDefaultDevice returned nil",
        ))?;
        Self::with_device(device)
    }

    pub(crate) fn with_device(device: RawDevice) -> Result<Self> {
        let queue = device.newMTL4CommandQueue().ok_or(MetalError::NoDevice(
            "the device has no Metal 4 command queue",
        ))?;
        let compiler = device
            .newCompilerWithDescriptor_error(&MTL4CompilerDescriptor::new())
            .map_err(|e| create("MTL4Compiler", e.localizedDescription()))?;
        let guest = new_shard(&device, &queue, RESIDENCY_SHARD_CAP)?;
        let initial = new_shard(&device, &queue, RESIDENCY_SHARD_CAP)?;
        Ok(Self {
            inner: Arc::new(Inner {
                device,
                queue,
                compiler,
                residency: Mutex::new(ResidencySets {
                    guest,
                    shards: vec![initial],
                    index: HashMap::new(),
                }),
                residency_dirty: AtomicBool::new(false),
            }),
        })
    }

    pub(crate) fn device(&self) -> &RawDevice {
        &self.inner.device
    }

    pub(crate) fn queue(&self) -> &RawQueue {
        &self.inner.queue
    }

    pub(crate) fn compiler(&self) -> &RawCompiler {
        &self.inner.compiler
    }

    /// The name of the GPU.
    pub fn name(&self) -> String {
        self.inner.device.name().to_string()
    }

    /// The largest buffer the device can make, in bytes.
    pub fn max_buffer_length(&self) -> u64 {
        self.inner.device.maxBufferLength() as u64
    }

    /// The recommended working set of the device, in bytes.
    pub fn recommended_working_set(&self) -> u64 {
        self.inner.device.recommendedMaxWorkingSetSize()
    }

    /// The bytes currently allocated by Metal for this device in the process.
    pub fn allocated_bytes(&self) -> u64 {
        self.inner.device.currentAllocatedSize() as u64
    }

    /// Puts a long-lived guest memory buffer into the separate guest residency set. Takes effect at the next `commit_residency`.
    pub(crate) fn add_guest_allocation(&self, allocation: &ProtocolObject<dyn MTLAllocation>) {
        let mut state = self
            .inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.guest.raw.addAllocation(allocation);
        state.guest.count += 1;
        state.guest.dirty = true;
        self.inner.residency_dirty.store(true, Ordering::Release);
    }

    /// Removes a guest memory buffer from the separate guest residency set.
    pub(crate) fn remove_guest_allocation(&self, allocation: &ProtocolObject<dyn MTLAllocation>) {
        let mut state = self
            .inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.guest.raw.removeAllocation(allocation);
        state.guest.count = state.guest.count.saturating_sub(1);
        state.guest.dirty = true;
        self.inner.residency_dirty.store(true, Ordering::Release);
    }

    /// Puts an allocation into a bounded dynamic residency shard. The change takes effect at the next `commit_residency`.
    pub(crate) fn add_allocation(&self, allocation: &ProtocolObject<dyn MTLAllocation>) {
        let mut state = self
            .inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = alloc_key(allocation);
        if state.index.contains_key(&key) {
            return;
        }
        let idx = match state
            .shards
            .iter()
            .rposition(|s| s.count < RESIDENCY_SHARD_CAP)
        {
            Some(i) => i,
            None if state.shards.len() < MAX_DYNAMIC_SHARDS => {
                match new_shard(&self.inner.device, &self.inner.queue, RESIDENCY_SHARD_CAP) {
                    Ok(shard) => {
                        state.shards.push(shard);
                        state.shards.len() - 1
                    }
                    Err(_) => state.shards.len() - 1,
                }
            }
            None => state
                .shards
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.count)
                .map_or(0, |(i, _)| i),
        };
        let shard = &mut state.shards[idx];
        shard.raw.addAllocation(allocation);
        shard.count += 1;
        shard.dirty = true;
        state.index.insert(key, idx);
        self.inner.residency_dirty.store(true, Ordering::Release);
    }

    /// Removes an allocation from its dynamic residency shard.
    pub(crate) fn remove_allocation(&self, allocation: &ProtocolObject<dyn MTLAllocation>) {
        let mut state = self
            .inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = alloc_key(allocation);
        if let Some(idx) = state.index.remove(&key)
            && let Some(shard) = state.shards.get_mut(idx)
        {
            shard.raw.removeAllocation(allocation);
            shard.count = shard.count.saturating_sub(1);
            shard.dirty = true;
            self.inner.residency_dirty.store(true, Ordering::Release);
        }
    }

    /// Applies the pending residency changes across dirty shards only. Call it before a frame that uses a new resource.
    pub fn commit_residency(&self) {
        if !self.inner.residency_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut state = self
            .inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.guest.commit_if_dirty();
        for shard in &mut state.shards {
            shard.commit_if_dirty();
        }
    }

    /// The number of allocations across the guest and dynamic residency sets.
    pub fn resident_count(&self) -> usize {
        let state = self
            .inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dynamic: usize = state.shards.iter().map(|s| s.raw.allocationCount()).sum();
        state.guest.raw.allocationCount() + dynamic
    }

    /// Number of dynamic residency shards, for tests.
    #[cfg(test)]
    pub(crate) fn residency_shard_count(&self) -> usize {
        self.inner
            .residency
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shards
            .len()
    }

    /// Adds the residency set of a `CAMetalLayer` to the queue.
    pub(crate) fn add_layer_residency(&self, set: &ProtocolObject<dyn MTLResidencySet>) {
        self.inner.queue.addResidencySet(set);
    }

    /// Creates a new GPU fence for pass-exact cross-encoder synchronization.
    pub fn new_fence(&self) -> Result<Fence> {
        self.inner
            .device
            .newFence()
            .map(Fence::new)
            .ok_or(MetalError::NoDevice("MTLDevice::newFence returned nil"))
    }
}

pub(crate) fn ns(s: &str) -> Retained<NSString> {
    NSString::from_str(s)
}

/// Drains temporary Objective-C objects at the end of one encoding task. Worker and guest threads do not have
/// AppKit's event-loop pools. Returned Metal objects own retained references and may safely outlive this scope.
pub fn autorelease_pool<T>(f: impl FnOnce() -> T) -> T {
    objc2::rc::autoreleasepool(|_| f())
}
