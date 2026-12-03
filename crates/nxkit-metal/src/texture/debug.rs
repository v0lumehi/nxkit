//! Diagnostic image readback and replay seeding helpers for [`Texture`].

use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLDevice, MTLOrigin, MTLResourceOptions, MTLSize,
};

use super::{Storage, Texture, TextureKind};
use crate::device::Context;

fn check_rw_bounds(
    tex: &Texture,
    level: u32,
    slice: u32,
) -> Option<(usize, usize, usize, usize, bool)> {
    let d = tex.inner.desc;
    let bpp = d.format.bytes_per_pixel() as usize;
    let volume = d.kind == TextureKind::D3;
    let slices = match d.kind {
        TextureKind::D3 => d.depth,
        TextureKind::Cube => 6,
        TextureKind::CubeArray => 6 * d.array_layers,
        _ => d.array_layers,
    };
    if d.format.is_compressed()
        || d.format.has_stencil()
        || bpp == 0
        || bpp > 16
        || tex.inner.samples > 1
        || d.storage == Storage::Memoryless
        || d.width == 0
        || d.height == 0
        || level >= d.mip_levels
        || slice >= slices.max(1)
    {
        return None;
    }
    let width = (d.width >> level).max(1) as usize;
    let height = (d.height >> level).max(1) as usize;
    let row = bpp * width;
    Some((width, height, row, row * height, volume))
}

impl Texture {
    /// Debugging only: all texels of mip `level` and of `slice` (the array layer, cube face or depth plane) of a
    /// texture, row by row with no padding, read back with a blit and a wait.
    pub fn debug_read_image(&self, ctx: &Context, level: u32, slice: u32) -> Option<Vec<u8>> {
        let (width, height, row, len, volume) = check_rw_bounds(self, level, slice)?;
        let dev = ctx.device();
        let queue = dev.newCommandQueue()?;
        let buf = dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)?;
        let cb = queue.commandBuffer()?;
        let enc = cb.blitCommandEncoder()?;
        // SAFETY: `check_rw_bounds` checked the level/slice bounds and `buf` holds `len` bytes.
        unsafe {
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &self.inner.raw,
                if volume { 0 } else { slice as usize },
                level as usize,
                MTLOrigin { x: 0, y: 0, z: if volume { slice as usize } else { 0 } },
                MTLSize { width, height, depth: 1 },
                &buf,
                0,
                row,
                len,
            );
        }
        enc.endEncoding();
        #[cfg(target_os = "ios")]
        let _submission = ctx.begin_submission();
        cb.commit();
        cb.waitUntilCompleted();
        // SAFETY: the GPU is done with `buf` (waited above) and it holds `len` shared bytes.
        let bytes = unsafe { std::slice::from_raw_parts(buf.contents().cast::<u8>(), len) };
        Some(bytes.to_vec())
    }

    /// Debugging/replay only: uploads packed texels into mip `level` and `slice` using a staging blit and waits for completion.
    pub fn debug_write_image(
        &self,
        ctx: &Context,
        level: u32,
        slice: u32,
        data: &[u8],
    ) -> Option<()> {
        let (width, height, row, len, volume) = check_rw_bounds(self, level, slice)?;
        if data.len() != len {
            return None;
        }
        let dev = ctx.device();
        let queue = dev.newCommandQueue()?;
        let buf = dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)?;
        // SAFETY: `buf` is freshly allocated with `len == data.len()` shared bytes and no GPU work references it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents().cast::<u8>(), len);
        }
        let cb = queue.commandBuffer()?;
        let enc = cb.blitCommandEncoder()?;
        // SAFETY: `check_rw_bounds` checked the level/slice bounds and `buf` holds `len` bytes.
        unsafe {
            enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &buf,
                0,
                row,
                len,
                MTLSize { width, height, depth: 1 },
                &self.inner.raw,
                if volume { 0 } else { slice as usize },
                level as usize,
                MTLOrigin { x: 0, y: 0, z: if volume { slice as usize } else { 0 } },
            );
        }
        enc.endEncoding();
        #[cfg(target_os = "ios")]
        let _submission = ctx.begin_submission();
        cb.commit();
        cb.waitUntilCompleted();
        Some(())
    }

    /// Debugging/replay only: uploads multiple packed `(texture, level, slice, bytes)` items in one command buffer.
    pub fn debug_write_images(ctx: &Context, uploads: &[(&Texture, u32, u32, &[u8])]) -> usize {
        if uploads.is_empty() {
            return 0;
        }
        let dev = ctx.device();
        let Some(queue) = dev.newCommandQueue() else {
            return 0;
        };
        let Some(cb) = queue.commandBuffer() else {
            return 0;
        };
        let Some(enc) = cb.blitCommandEncoder() else {
            return 0;
        };
        let mut staging = Vec::with_capacity(uploads.len());
        for &(tex, level, slice, data) in uploads {
            let Some((width, height, row, len, volume)) = check_rw_bounds(tex, level, slice) else {
                continue;
            };
            if data.len() != len {
                continue;
            }
            let Some(buf) =
                dev.newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            else {
                continue;
            };
            // SAFETY: `buf` is freshly allocated with `len == data.len()` shared bytes and no GPU work references it yet.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents().cast::<u8>(), len);
            }
            // SAFETY: `check_rw_bounds` checked the level/slice bounds and `buf` holds `len` bytes.
            unsafe {
                enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &buf,
                    0,
                    row,
                    len,
                    MTLSize { width, height, depth: 1 },
                    &tex.inner.raw,
                    if volume { 0 } else { slice as usize },
                    level as usize,
                    MTLOrigin { x: 0, y: 0, z: if volume { slice as usize } else { 0 } },
                );
            }
            staging.push(buf);
        }
        let count = staging.len();
        enc.endEncoding();
        #[cfg(target_os = "ios")]
        let _submission = ctx.begin_submission();
        cb.commit();
        cb.waitUntilCompleted();
        drop(staging);
        count
    }
}
