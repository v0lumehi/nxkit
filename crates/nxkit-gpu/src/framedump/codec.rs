//! Pure-Rust little-endian binary codec for [`FrameDump`].

use nxkit_nvn::resource::TexId;

use super::codec_detail::{read_detail, write_detail};
use super::codec_frame::{read_frame, read_plan, write_frame, write_plan};
use super::codec_snap::{read_snapshot, write_snapshot};
use super::data::{FrameDump, GpuTexDump, MAGIC};

pub(super) struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        let mut buf = Vec::with_capacity(64 * 1024);
        buf.extend_from_slice(MAGIC);
        Self { buf }
    }

    pub(super) fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub(super) fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    pub(super) fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(super) fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }

    pub(super) fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    pub(super) fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    pub(super) fn opt<T: ?Sized>(&mut self, v: Option<&T>, f: impl FnOnce(&mut Self, &T)) {
        match v {
            Some(x) => {
                self.u8(1);
                f(self, x);
            }
            None => self.u8(0),
        }
    }

    pub(super) fn vec<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.u32(items.len() as u32);
        for item in items {
            f(self, item);
        }
    }
}

pub(super) struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Result<Self, String> {
        if data.get(..8) != Some(MAGIC.as_slice()) {
            return Err("invalid frame dump magic".to_owned());
        }
        Ok(Self { data, at: 8 })
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).ok_or("frame dump offset overflow")?;
        let slice = self
            .data
            .get(self.at..end)
            .ok_or("unexpected EOF in frame dump")?;
        self.at = end;
        Ok(slice)
    }

    pub(super) fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }

    pub(super) fn u32(&mut self) -> Result<u32, String> {
        let b: [u8; 4] = self.take(4)?.try_into().map_err(|_| "short u32")?;
        Ok(u32::from_le_bytes(b))
    }

    pub(super) fn i32(&mut self) -> Result<i32, String> {
        let b: [u8; 4] = self.take(4)?.try_into().map_err(|_| "short i32")?;
        Ok(i32::from_le_bytes(b))
    }

    pub(super) fn u64(&mut self) -> Result<u64, String> {
        let b: [u8; 8] = self.take(8)?.try_into().map_err(|_| "short u64")?;
        Ok(u64::from_le_bytes(b))
    }

    pub(super) fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub(super) fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }

    pub(super) fn str(&mut self) -> Result<String, String> {
        let b = self.bytes()?;
        String::from_utf8(b).map_err(|e| format!("invalid utf8 in frame dump: {e}"))
    }

    pub(super) fn opt<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            x => Err(format!("invalid option tag {x}")),
        }
    }

    pub(super) fn vec<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }
}

/// Encodes a [`FrameDump`] into the `NXFDUMP1` binary format.
pub fn encode(dump: &FrameDump) -> Vec<u8> {
    let mut w = Writer::new();
    w.u64(dump.guest_len);
    w.f32(dump.scale);
    w.bool(dump.depth_zero_to_one);
    write_frame(&mut w, &dump.frame);
    write_plan(&mut w, &dump.plan);
    write_detail(&mut w, &dump.detail);
    write_snapshot(&mut w, &dump.snapshot);
    w.vec(&dump.pools, |w, &(a, l, f)| {
        w.u64(a);
        w.u64(l);
        w.u32(f);
    });
    w.vec(&dump.chunks, |w, (a, b)| {
        w.u64(*a);
        w.bytes(b);
    });
    w.vec(&dump.gpu_textures, |w, gt| {
        w.u32(gt.id.0);
        w.bool(gt.scaled);
        w.u32(gt.width);
        w.u32(gt.height);
        w.vec(&gt.slices, |w, (lv, sl, data)| {
            w.u32(*lv);
            w.u32(*sl);
            w.bytes(data);
        });
    });
    w.buf
}

/// Decodes a `NXFDUMP1` binary slice back into a [`FrameDump`].
pub fn decode(data: &[u8]) -> Result<FrameDump, String> {
    let mut r = Reader::new(data)?;
    let guest_len = r.u64()?;
    let scale = r.f32()?;
    let depth_zero_to_one = r.bool()?;
    let frame = read_frame(&mut r)?;
    let plan = read_plan(&mut r)?;
    let detail = read_detail(&mut r)?;
    let mut snapshot = read_snapshot(&mut r)?;
    snapshot.index_tex_handles(&detail);
    let pools = r.vec(|r| Ok((r.u64()?, r.u64()?, r.u32()?)))?;
    let chunks = r.vec(|r| Ok((r.u64()?, r.bytes()?)))?;
    let gpu_textures = r.vec(|r| {
        Ok(GpuTexDump {
            id: TexId(r.u32()?),
            scaled: r.bool()?,
            width: r.u32()?,
            height: r.u32()?,
            slices: r.vec(|r| Ok((r.u32()?, r.u32()?, r.bytes()?)))?,
        })
    })?;
    Ok(FrameDump {
        guest_len,
        scale,
        depth_zero_to_one,
        frame,
        plan,
        detail,
        snapshot,
        pools,
        chunks,
        gpu_textures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detail::{FrameDetail, Stage, TextureBind, UboDetail};
    use crate::snapshot::Snapshot;
    use nxkit_nvn::frame::{Cmd, Frame};
    use nxkit_nvn::passes::{Boundary, Pass, PassKind, PassPlan, PassStats};

    #[test]
    fn frame_dump_round_trips() {
        let mut frame = Frame::new();
        frame.cmds.push(Cmd::Present(TexId(7)));
        frame.disabled.push(0..1);
        let plan = PassPlan::from_parts(
            vec![Pass::from_parts(
                PassKind::Present,
                Boundary::Start,
                0..1,
                0..0,
                0..0,
                0..0,
            )],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            PassStats::default(),
        );
        let mut d = crate::walk::empty_draw();
        d.textures.push(TextureBind {
            stage: Stage::Fragment,
            slot: 2,
            handle: 0x1234,
        });
        d.ubos.push(UboDetail {
            stage: Stage::Vertex,
            slot: 1,
            address: 0xC0_0001_0000,
            size: 64,
            snapshot: Some(std::sync::Arc::from(vec![7u8; 8])),
        });
        let detail = FrameDetail {
            draws: vec![std::sync::Arc::new(d)],
            ..FrameDetail::default()
        };
        let dump = FrameDump {
            guest_len: 0x10_0000,
            scale: 2.0,
            depth_zero_to_one: true,
            frame,
            plan,
            detail,
            snapshot: Snapshot::default(),
            pools: vec![(0xC0_0000_0000, 0x10000, 0x4)],
            chunks: vec![(0xC0_0001_0000, vec![0xAA; 64])],
            gpu_textures: vec![GpuTexDump {
                id: TexId(7),
                scaled: true,
                width: 128,
                height: 64,
                slices: vec![(0, 0, vec![1, 2, 3, 4])],
            }],
        };
        let bytes = encode(&dump);
        let decoded = decode(&bytes).expect("decode");
        assert_eq!(decoded.guest_len, dump.guest_len);
        assert_eq!(decoded.scale, dump.scale);
        assert_eq!(decoded.depth_zero_to_one, dump.depth_zero_to_one);
        assert_eq!(decoded.frame.cmds, dump.frame.cmds);
        assert_eq!(decoded.frame.disabled, dump.frame.disabled);
        assert_eq!(decoded.plan.passes.len(), 1);
        assert_eq!(decoded.detail.draws.len(), 1);
        assert_eq!(
            decoded.detail.draws[0].ubos[0].snapshot.as_deref(),
            Some(&[7u8; 8][..])
        );
        assert_eq!(decoded.pools, dump.pools);
        assert_eq!(decoded.chunks, dump.chunks);
        assert_eq!(decoded.gpu_textures.len(), 1);
        assert_eq!(decoded.gpu_textures[0].slices[0].2, vec![1, 2, 3, 4]);
    }
}
