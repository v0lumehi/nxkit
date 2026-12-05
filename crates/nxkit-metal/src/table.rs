//! The argument table and the keep-alive value that the encoder uses.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTLDevice, MTLIndirectCommandBuffer, MTLTexture,
};

use crate::address::{GUEST_VA_BASE, GUEST_VA_MAX, is_guest_va};
use crate::databuf::DataBuffer;
use crate::device::Context;
use crate::error::{MetalError, Result, create};
use crate::fence::Fence;
use crate::guest::GuestMemory;
use crate::pipeline::{ComputePipeline, RenderPipeline};
use crate::residency::ResidentGuard;
use crate::sampler::Sampler;
use crate::scratch::Scratch;
use crate::state::DepthStencilState;
use crate::texture::Texture;
use crate::timestamp::TimestampHeap;

/// How many addresses from the window of virtual guest addresses reached Metal.
static GUEST_VA_HITS: AtomicU64 = AtomicU64::new(0);

/// The hits that print a line. Later hits are counted only, so a draw loop cannot flood the log.
const GUEST_VA_LOGGED: u64 = 16;

/// The tripwire: refuses an address in the window of virtual guest addresses. Such an address was not turned into a
/// real one, and Metal would fault on it. Address 0 and every real address pass. A hit is counted, the first hits
/// print the address, and the call returns an error, so the caller skips the command.
pub(crate) fn check_real(addr: u64) -> Result<()> {
    if !is_guest_va(addr) {
        return Ok(());
    }
    let n = GUEST_VA_HITS.fetch_add(1, Ordering::Relaxed);
    if n < GUEST_VA_LOGGED {
        eprintln!(
            "nxkit-metal: a guest address reached Metal: {addr:#x} is in the window {GUEST_VA_BASE:#x}..{GUEST_VA_MAX:#x} (hit {})",
            n + 1
        );
    }
    Err(MetalError::Invalid("a guest address reached Metal"))
}

type IcbKeep = (
    Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    Arc<std::sync::Mutex<Vec<Keep>>>,
    Arc<ResidentGuard>,
);

/// A value kept alive for the GPU without heap boxing for common Metal handles.
#[allow(dead_code)]
pub(crate) enum Keep {
    Texture(Texture),
    Sampler(Sampler),
    ArgTable(Retained<ProtocolObject<dyn MTL4ArgumentTable>>),
    RenderPipeline(RenderPipeline),
    ComputePipeline(ComputePipeline),
    DepthStencil(DepthStencilState),
    DataBuffer(Box<DataBuffer>),
    ArcDataBuffer(Arc<DataBuffer>),
    GuestMemory(Arc<GuestMemory>),
    Icb(Box<IcbKeep>),
    TimestampHeap(Box<TimestampHeap>),
    Scratch(Arc<Scratch>),
    Fence(Fence),
    Any(Arc<dyn Any>),
}

const _: () = assert!(std::mem::size_of::<Keep>() <= 24);

impl Keep {
    pub(crate) fn new(v: impl Any) -> Self {
        Keep::Any(Arc::new(v))
    }
}

macro_rules! impl_keep_from {
    ($($variant:ident($ty:ty)),* $(,)?) => {
        $(
            impl From<$ty> for Keep {
                fn from(v: $ty) -> Self {
                    Keep::$variant(v)
                }
            }
        )*
    };
}

impl_keep_from!(
    Texture(Texture),
    Sampler(Sampler),
    RenderPipeline(RenderPipeline),
    ComputePipeline(ComputePipeline),
    DepthStencil(DepthStencilState),
    ArcDataBuffer(Arc<DataBuffer>),
    GuestMemory(Arc<GuestMemory>),
    Scratch(Arc<Scratch>),
    Fence(Fence),
);

impl From<ArgumentTable> for Keep {
    fn from(v: ArgumentTable) -> Self {
        Keep::ArgTable(v.raw)
    }
}

impl From<DataBuffer> for Keep {
    fn from(v: DataBuffer) -> Self {
        Keep::DataBuffer(Box::new(v))
    }
}

impl From<TimestampHeap> for Keep {
    fn from(v: TimestampHeap) -> Self {
        Keep::TimestampHeap(Box::new(v))
    }
}

// SAFETY: a `Keep` is never read, it only holds a reference count that is dropped on another
// thread. Metal objects are thread-safe reference-counted objects, so dropping them anywhere is fine.
unsafe impl Send for Keep {}
// SAFETY: see `Send`. Nothing can be done with a shared `Keep`.
unsafe impl Sync for Keep {}

/// A table that binds buffer addresses and textures to the slots of a shader.
#[derive(Clone)]
pub struct ArgumentTable {
    pub(crate) raw: Retained<ProtocolObject<dyn MTL4ArgumentTable>>,
    max_buffers: u32,
    max_textures: u32,
    max_samplers: u32,
}

// SAFETY: the table is a Metal object that one thread fills while it encodes. A table is moved to the thread that
// encodes a pass and is not filled from two threads at once. It owns no texture, so nothing else moves with it.
unsafe impl Send for ArgumentTable {}
// SAFETY: see `Send`. Shared access only reads the slot counts.
unsafe impl Sync for ArgumentTable {}

impl ArgumentTable {
    /// Makes a table with `max_buffers` address slots and `max_textures` texture slots.
    pub fn new(ctx: &Context, max_buffers: u32, max_textures: u32) -> Result<Self> {
        Self::with_samplers(ctx, max_buffers, max_textures, 0)
    }

    /// Makes a table with `max_buffers` address slots, `max_textures` texture slots and `max_samplers` sampler slots,
    /// for shaders that take their samplers at `[[sampler(n)]]` and not from an argument buffer.
    pub fn with_samplers(
        ctx: &Context,
        max_buffers: u32,
        max_textures: u32,
        max_samplers: u32,
    ) -> Result<Self> {
        let d = MTL4ArgumentTableDescriptor::new();
        d.setMaxBufferBindCount(max_buffers as usize);
        d.setMaxTextureBindCount(max_textures as usize);
        d.setMaxSamplerStateBindCount(max_samplers as usize);
        let raw = ctx
            .device()
            .newArgumentTableWithDescriptor_error(&d)
            .map_err(|e| create("argument table", e.localizedDescription()))?;
        Ok(Self {
            raw,
            max_buffers,
            max_textures,
            max_samplers,
        })
    }

    /// Binds a GPU address to a buffer slot. The address is the one a shader reads through a pointer.
    pub fn set_buffer(&self, index: u32, gpu_addr: u64) -> Result<()> {
        if index >= self.max_buffers {
            return Err(MetalError::Invalid("buffer slot above the table size"));
        }
        check_real(gpu_addr)?;
        // SAFETY: the index is below the table's buffer count (checked above). The address is data: a wrong one
        // makes the GPU fault on use, which is not a memory-safety matter for the host.
        unsafe { self.raw.setAddress_atIndex(gpu_addr, index as usize) };
        Ok(())
    }

    /// Binds a texture to a texture slot. The table does not keep the texture alive: the slot holds a resource id
    /// only. The caller must retain the texture on the command buffer that uses the binding, as the passes do. The
    /// method is crate private so that no caller can bind a texture without an owner.
    pub(crate) fn set_texture(&self, index: u32, texture: &Texture) -> Result<()> {
        if index >= self.max_textures {
            return Err(MetalError::Invalid("texture slot above the table size"));
        }
        // SAFETY: the index is below the table's texture count (checked above) and the resource id comes from a
        // texture that the caller keeps alive until the GPU is done.
        unsafe {
            self.raw
                .setTexture_atIndex(texture.raw().gpuResourceID(), index as usize)
        };
        Ok(())
    }

    /// Binds a sampler to a sampler slot. As for a texture, the slot holds a resource id only, and the caller retains
    /// the sampler on the command buffer that uses the binding.
    pub(crate) fn set_sampler(&self, index: u32, sampler: &Sampler) -> Result<()> {
        if index >= self.max_samplers {
            return Err(MetalError::Invalid("sampler slot above the table size"));
        }
        // SAFETY: the index is below the table's sampler count (checked above) and the resource id comes from a
        // sampler that the caller keeps alive until the GPU is done.
        unsafe {
            self.raw
                .setSamplerState_atIndex(sampler.resource_id(), index as usize)
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_real_refuses_the_window_only() {
        assert!(check_real(0).is_ok());
        assert!(check_real(0x15_0000_0000).is_ok());
        assert!(check_real(GUEST_VA_BASE - 1).is_ok());
        assert!(check_real(GUEST_VA_MAX).is_ok());
        assert_eq!(
            check_real(GUEST_VA_BASE),
            Err(MetalError::Invalid("a guest address reached Metal"))
        );
        assert!(check_real(GUEST_VA_MAX - 1).is_err());
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn a_table_rejects_slots_above_its_size() {
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let t = ArgumentTable::new(&ctx, 1, 0).unwrap();
        assert!(t.set_buffer(0, 0).is_ok());
        assert!(t.set_buffer(1, 0).is_err());
    }
}
