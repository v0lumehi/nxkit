//! How a frame uses each texture: the input of the texture store and of the encode view (`crate::snapshot`).

use nxkit_nvn::frame::{Cmd, Frame};
use nxkit_nvn::passes::PassPlan;
use nxkit_nvn::resource::TexId;

use super::{
    FLAG_ATOMIC, FLAG_ATT, FLAG_FMT_VIEW, FLAG_IMG_WRITE, FLAG_PINNED, FLAG_SHADER_IMG_WRITE,
    TextureStore, Use,
};
use crate::detail::{CopyDetail, CopyKind};
use crate::fastmap::FastMap;

impl TextureStore {
    /// True when `id` has already been marked `allow_views` (`format_viewed`).
    #[inline]
    pub(crate) fn is_format_viewed(&self, id: TexId) -> bool {
        (self.flags.get(&id).copied().unwrap_or(0) & FLAG_FMT_VIEW) != 0
    }

    #[inline]
    pub(super) fn is_attachment(&self, id: TexId) -> bool {
        (self.flags.get(&id).copied().unwrap_or(0) & FLAG_ATT) != 0
    }

    #[inline]
    pub(super) fn is_pinned(&self, id: TexId) -> bool {
        (self.flags.get(&id).copied().unwrap_or(0) & FLAG_PINNED) != 0
    }

    #[inline]
    pub(super) fn is_atomic(&self, id: TexId) -> bool {
        (self.flags.get(&id).copied().unwrap_or(0) & FLAG_ATOMIC) != 0
    }

    /// Notes how the frame uses a texture. Call it for every texture before `ensure`.
    pub(crate) fn note(&mut self, id: TexId, u: Use) {
        let mut bits = 0u8;
        if u.attachment {
            bits |= FLAG_ATT;
        }
        if u.cpu_read || u.pin_native {
            bits |= FLAG_PINNED;
        }
        if u.cpu_read {
            bits |= FLAG_FMT_VIEW;
        }
        if u.atomic {
            bits |= FLAG_ATOMIC | FLAG_FMT_VIEW;
        }
        if u.image_write {
            bits |= FLAG_IMG_WRITE;
        }
        if u.shader_img_write {
            bits |= FLAG_SHADER_IMG_WRITE;
        }
        if u.format_view {
            bits |= FLAG_FMT_VIEW;
        }
        if bits != 0 {
            *self.flags.entry(id).or_insert(0) |= bits;
        }
    }

    /// Clears `FLAG_SHADER_IMG_WRITE` when a native replacement bypasses the shader write on `id`.
    pub(crate) fn clear_shader_img_write(&mut self, id: TexId) {
        if let Some(f) = self.flags.get_mut(&id) {
            *f &= !FLAG_SHADER_IMG_WRITE;
        }
    }
}

const MIRROR_BITS: u32 = 4 | 8;

fn copy_needs_shader_write(copies: &[CopyDetail], idx: usize) -> bool {
    copies.get(idx).is_some_and(|c| {
        c.kind == CopyKind::TextureToTexture
            && (c.size != c.dst_size || (c.flags & MIRROR_BITS) != 0)
    })
}

/// How each texture of the frame is used. A texture is memoryless only when every attachment use says so and no
/// command samples, copies, presents or reads it.
pub(crate) fn collect_uses(
    frame: &Frame,
    plan: &PassPlan,
    copies: &[CopyDetail],
) -> FastMap<TexId, Use> {
    let mut uses: FastMap<TexId, Use> = FastMap::with_capacity_and_hasher(256, Default::default());
    for a in &plan.attachments {
        let u = uses.entry(a.tex).or_insert(Use {
            attachment: true,
            memoryless: true,
            ..Use::default()
        });
        u.memoryless &= a.memoryless;
    }
    let mut seen_other = [u32::MAX; 2048];
    let mut note_other = |id: TexId, image_write: bool, shader_img_write: bool, cpu_read: bool| {
        let slot = ((id.0.wrapping_mul(0x9e37_79b9)) >> 21) as usize;
        if image_write || shader_img_write || cpu_read || seen_other[slot] != id.0 {
            seen_other[slot] = id.0;
            let u = uses.entry(id).or_default();
            u.memoryless = false;
            u.image_write |= image_write;
            u.shader_img_write |= shader_img_write;
            if cpu_read {
                u.cpu_read = true;
                u.format_view = true;
            }
        }
    };
    let mut last_reads: Option<nxkit_nvn::frame::Span> = None;
    let mut copy_idx = 0usize;
    for c in &frame.cmds {
        match *c {
            Cmd::Draw { reads, .. } if reads.len > 0 => {
                if Some(reads) != last_reads {
                    last_reads = Some(reads);
                    for &id in frame.list(reads) {
                        note_other(id, false, false, false);
                    }
                }
            }
            Cmd::Draw { .. } => {}
            Cmd::Dispatch { reads, writes } => {
                for &id in frame.list(reads) {
                    note_other(id, false, false, false);
                }
                for &id in frame.list(writes) {
                    note_other(id, true, true, false);
                }
            }
            Cmd::Copy { src, dst } => {
                if let Some(id) = src {
                    note_other(id, false, false, false);
                }
                if let Some(id) = dst {
                    note_other(id, copy_needs_shader_write(copies, copy_idx), false, false);
                }
                copy_idx += 1;
            }
            Cmd::BufferCopy => copy_idx += 1,
            Cmd::Downsample { src, dst } => {
                note_other(src, false, false, false);
                note_other(dst, copy_needs_shader_write(copies, copy_idx), false, false);
                copy_idx += 1;
            }
            Cmd::Present(id) => note_other(id, false, false, false),
            Cmd::CpuRead(id) => note_other(id, false, false, true),
            _ => {}
        }
    }
    uses
}
