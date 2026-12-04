//! Decode-time deduplication and nested field codecs for [`FrameDetail`].

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use super::codec::{Reader, Writer};
use crate::detail::{SamplerBind, Stage, StencilDetail, TextureBind};
use crate::fastmap::FastMap;

/// Interns repeated `Arc<str>` and `Arc<[u8]>` allocations while decoding a dumped frame so replay matches live
/// `walk` sharing instead of creating tens of thousands of duplicate snapshot buffers.
#[derive(Default)]
pub(super) struct DetailIntern {
    strings: FastMap<String, Arc<str>>,
    blobs: FastMap<(u64, usize), Vec<Arc<[u8]>>>,
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

impl DetailIntern {
    pub(super) fn str(&mut self, s: String) -> Arc<str> {
        if let Some(existing) = self.strings.get(s.as_str()) {
            return Arc::clone(existing);
        }
        let arc = Arc::<str>::from(s.as_str());
        self.strings.insert(s, Arc::clone(&arc));
        arc
    }

    pub(super) fn bytes(&mut self, data: Vec<u8>) -> Arc<[u8]> {
        let key = (hash_bytes(&data), data.len());
        let bucket = self.blobs.entry(key).or_default();
        if let Some(existing) = bucket.iter().find(|b| b.as_ref() == data.as_slice()) {
            return Arc::clone(existing);
        }
        let arc = Arc::<[u8]>::from(data);
        bucket.push(Arc::clone(&arc));
        arc
    }
}

pub(super) fn write_stage(w: &mut Writer, s: Stage) {
    let code = match s {
        Stage::Vertex => 0u8,
        Stage::Fragment => 1,
        Stage::Compute => 2,
        Stage::Task => 3,
        Stage::Mesh => 4,
        Stage::Geometry => 5,
    };
    w.u8(code);
}

pub(super) fn read_stage(r: &mut Reader<'_>) -> Result<Stage, String> {
    match r.u8()? {
        0 => Ok(Stage::Vertex),
        1 => Ok(Stage::Fragment),
        2 => Ok(Stage::Compute),
        3 => Ok(Stage::Task),
        4 => Ok(Stage::Mesh),
        5 => Ok(Stage::Geometry),
        x => Err(format!("invalid Stage code {x}")),
    }
}

pub(super) fn write_tex_bind(w: &mut Writer, t: &TextureBind) {
    write_stage(w, t.stage);
    w.u32(t.slot);
    w.u64(t.handle);
}

pub(super) fn read_tex_bind(r: &mut Reader<'_>) -> Result<TextureBind, String> {
    Ok(TextureBind {
        stage: read_stage(r)?,
        slot: r.u32()?,
        handle: r.u64()?,
    })
}

pub(super) fn write_samp_bind(w: &mut Writer, s: &SamplerBind) {
    write_stage(w, s.stage);
    w.u32(s.slot);
    w.u32(s.id);
}

pub(super) fn read_samp_bind(r: &mut Reader<'_>) -> Result<SamplerBind, String> {
    Ok(SamplerBind {
        stage: read_stage(r)?,
        slot: r.u32()?,
        id: r.u32()?,
    })
}

pub(super) fn write_stencil(w: &mut Writer, s: &StencilDetail) {
    w.u32(s.func);
    w.u32(s.fail);
    w.u32(s.depth_fail);
    w.u32(s.pass);
    w.u8(s.read_mask);
    w.u8(s.write_mask);
}

pub(super) fn read_stencil(r: &mut Reader<'_>) -> Result<StencilDetail, String> {
    Ok(StencilDetail {
        func: r.u32()?,
        fail: r.u32()?,
        depth_fail: r.u32()?,
        pass: r.u32()?,
        read_mask: r.u8()?,
        write_mask: r.u8()?,
    })
}
