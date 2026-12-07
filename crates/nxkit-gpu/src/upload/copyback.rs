use std::sync::PoisonError;

use nxkit_metal::{
    CommandBuffer, ComputeCommand, ComputePass, Format, Scratch, TextureKind, TextureRegion,
};
use nxkit_nvn::resource::TextureRecord;

use super::{Dirty, Res, Transfer, extent, guest_offset, linear_parts, row_pitch, surface};
use crate::guestpools::GuestPools;
use crate::skip::Skip;

impl Transfer {
    /// Encodes the copy of the whole texture back into guest memory, in its block-linear layout. `end` encodes the
    /// last command of the compute pass (the pass profile's timestamp).
    pub(crate) fn copy_back(
        &self,
        cb: &mut CommandBuffer,
        scratch: &Scratch,
        pools: &GuestPools,
        rec: &TextureRecord,
        res: &Res,
        end: Option<&dyn Fn(&mut ComputePass<'_>)>,
    ) -> Result<(), Skip> {
        let d = res.desc;
        if res.widened || res.scaled || matches!(d.format, Format::Bc(_) | Format::Astc { .. }) {
            return Err(Skip::Transfer);
        }
        let _gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        let surf = surface(rec, res, self.order)?;
        let (guest, base) = guest_offset(rec, pools)?;
        let mut pass = cb
            .begin_compute_pass(self.swizzler.table())
            .map_err(|_| Skip::Transfer)?;
        let mut r = pass
            .encode(&ComputeCommand::WaitForEarlierPasses)
            .map_err(|_| Skip::Transfer);
        let slices = if d.kind == TextureKind::D3 {
            1
        } else {
            d.slice_count()
        };
        'all: for slice in 0..slices {
            for level in 0..d.mip_levels {
                if r.is_err() {
                    break 'all;
                }
                let region = TextureRegion::whole(level, slice, extent(&d, level));
                r = self
                    .swizzler
                    .encode_region(&mut pass, scratch, guest, base, &surf, &res.tex, &region)
                    .map_err(|_| Skip::Transfer);
            }
        }
        if let Some(end) = end {
            end(&mut pass);
        }
        pass.end();
        r
    }

    /// Encodes the copy-back of the parts of `items` that the frame wrote into guest memory, all in one compute pass
    /// that waits for the earlier work of the queue (the passes of this frame and of the frames before). A
    /// block-linear texture goes through the swizzle kernel, a pitch-linear one is a plain copy of its rows. The
    /// result of each item is the number of texel bytes it copied, or why it was refused. A refused item may have
    /// written part of its storage.
    #[cfg(test)]
    pub(crate) fn copy_back_many(
        &self,
        cb: &mut CommandBuffer,
        scratch: &Scratch,
        pools: &GuestPools,
        items: &[(&TextureRecord, &Res, &Dirty)],
    ) -> Vec<Result<u64, Skip>> {
        self.copy_back_many_with(cb, scratch, pools, items, None, None)
    }

    /// [`Transfer::copy_back_many`], where `end` encodes the last command of the compute pass.
    pub(crate) fn copy_back_many_with(
        &self,
        cb: &mut CommandBuffer,
        scratch: &Scratch,
        pools: &GuestPools,
        items: &[(&TextureRecord, &Res, &Dirty)],
        store: Option<&crate::textures::TextureStore>,
        end: Option<&dyn Fn(&mut ComputePass<'_>)>,
    ) -> Vec<Result<u64, Skip>> {
        if items.is_empty() {
            return Vec::new();
        }
        let _gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        let Ok(mut pass) = cb.begin_compute_pass(self.swizzler.table()) else {
            return vec![Err(Skip::Transfer); items.len()];
        };
        if pass.encode(&ComputeCommand::WaitForEarlierPasses).is_err() {
            pass.end();
            return vec![Err(Skip::Transfer); items.len()];
        }
        let out = items
            .iter()
            .map(|(rec, res, dirty)| {
                self.copy_back_one(&mut pass, scratch, pools, rec, res, dirty, store)
            })
            .collect();
        if let Some(end) = end {
            end(&mut pass);
        }
        pass.end();
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_back_one(
        &self,
        pass: &mut ComputePass<'_>,
        scratch: &Scratch,
        pools: &GuestPools,
        rec: &TextureRecord,
        res: &Res,
        dirty: &Dirty,
        store: Option<&crate::textures::TextureStore>,
    ) -> Result<u64, Skip> {
        let d = res.desc;
        if res.widened
            || res.scaled
            || d.format.is_compressed()
            || d.format.is_depth()
            || d.format.has_stencil()
        {
            return Err(Skip::Transfer);
        }
        let (guest, base) = guest_offset(rec, pools)?;
        let bpp = u64::from(d.format.block_bytes());
        let bytes = |level: u32| {
            let [w, h, z] = extent(&d, level);
            u64::from(w) * u64::from(h) * u64::from(z) * bpp
        };
        if rec.layout.linear {
            // NVN linear textures have one level and one layer (see `upload_linear`).
            if d.kind == TextureKind::D3
                || d.mip_levels != 1
                || d.array_layers != 1
                || row_pitch(rec) == 0
            {
                return Err(Skip::Transfer);
            }
            for (region, off) in linear_parts(rec, &d) {
                pass.encode(&ComputeCommand::CopyTextureRegionToGuest {
                    texture: res.tex.clone(),
                    region,
                    guest: guest.clone(),
                    offset: base + off,
                    bytes_per_row: row_pitch(rec),
                    bytes_per_image: 0,
                })
                .map_err(|_| Skip::Transfer)?;
            }
            return Ok(rec.layout.size.min(bytes(0)));
        }
        let surf = surface(rec, res, self.order)?;
        let slices = if d.kind == TextureKind::D3 {
            1
        } else {
            d.slice_count()
        };
        let mut total = 0;
        for (level, slice) in dirty.parts(d.mip_levels, slices) {
            let region = TextureRegion::whole(level, slice, extent(&d, level));
            self.swizzler
                .encode_region_with(pass, scratch, guest, base, &surf, &res.tex, &region, |v| {
                    match store {
                        Some(s) => s.raw_view(res, v),
                        None => res.tex.view(v),
                    }
                })
                .map_err(|_| Skip::Transfer)?;
            total += bytes(level);
        }
        Ok(total)
    }
}
