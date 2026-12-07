//! The byte sinks of the argument buffers (`Sink`): the per-batch scratch buffer, the arena and the draw to draw memo.

use super::*;

/// A place that takes bytes and returns the GPU address of the copy.
pub(crate) trait Sink {
    fn put(&mut self, data: &[u8]) -> Result<u64, Skip>;

    /// Puts bytes that many draws share. A sink may put them once and return the same address again.
    fn put_shared(&mut self, data: &Arc<[u8]>) -> Result<u64, Skip> {
        self.put(data)
    }

    /// The memo of the argument buffers that this sink's draws share, when it keeps one.
    fn memo(&mut self) -> Option<&mut ArgsMemo> {
        None
    }
}

/// The argument buffers that the previous draws of one render pass wrote. A draw that binds what the draw before it
/// bound per stage reuses that buffer instead of writing a new one. The addresses point into the scratch buffer of
/// the batch, so a memo must not outlive the pass.
#[derive(Default)]
pub(crate) struct ArgsMemo {
    stages: [StageMemo; 4],
    /// The layout block of the last pulled draw and its address (`crate::pull`).
    layout: Option<(crate::pull::Block, u64)>,
    /// True when input slice pointers belong to an immutable batch (`FrameDetail`).
    immutable: bool,
}

/// The last argument buffer of one stage, with the words that describe what it was built from.
#[derive(Default)]
struct StageMemo {
    last: Vec<u64>,
    next: Vec<u64>,
    fast_key: [u64; 16],
    addr: u64,
    valid: bool,
}

impl ArgsMemo {
    /// Marks whether input slice backing pointers remain immutable for the lifetime of this batch (`FrameDetail`).
    pub(crate) fn set_immutable(&mut self, immutable: bool) {
        self.immutable = immutable;
    }

    /// The address of the argument buffer for `inp`, when the previous draw of the stage built it from the same
    /// inputs. A miss prepares [`ArgsMemo::store`].
    pub(super) fn lookup(
        &mut self,
        p: &StageProgram,
        inp: &StageInputs<'_>,
        pass_scale: f32,
    ) -> Option<u64> {
        let m = match inp.stage {
            Stage::Vertex => &mut self.stages[0],
            Stage::Fragment => &mut self.stages[1],
            Stage::Task => &mut self.stages[2],
            Stage::Mesh => &mut self.stages[3],
            Stage::Compute | Stage::Geometry => return None,
        };
        let push_hdr = inp
            .push
            .map_or((0, 0), |b| (b.as_ptr() as u64, b.len() as u64));
        let cur_fast = [
            p as *const StageProgram as u64,
            u64::from(inp.base_instance),
            u64::from(pass_scale.to_bits()),
            u64::from(inp.blendz),
            push_hdr.0,
            push_hdr.1,
            inp.ubos.as_ptr() as u64,
            inp.ubos.len() as u64,
            inp.sbufs.as_ptr() as u64,
            inp.sbufs.len() as u64,
            inp.textures.as_ptr() as u64,
            inp.textures.len() as u64,
            inp.images.as_ptr() as u64,
            inp.images.len() as u64,
            inp.samplers.as_ptr() as u64,
            inp.samplers.len() as u64,
        ];
        if self.immutable && m.valid && m.fast_key == cur_fast {
            return Some(m.addr);
        }
        let mask = p.bind_mask;
        m.next.clear();
        m.next.push(cur_fast[0]);
        m.next.push(cur_fast[1]);
        m.next.push(cur_fast[2]);
        m.next.push(cur_fast[3]);
        // The push constants are shared until the game pushes again, so their address names their content.
        m.next.push(push_hdr.0);
        if mask & crate::programs::BIT_UBO != 0 {
            for u in inp.ubos.iter().filter(|u| u.stage == inp.stage) {
                let snapshot = u.snapshot.as_ref().map_or(0, |b| b.as_ptr() as u64);
                m.next
                    .extend([u64::from(u.slot), snapshot, u.address, u64::from(u.size)]);
            }
        }
        m.next.push(u64::MAX);
        if mask & crate::programs::BIT_SBUF != 0 {
            for s in inp.sbufs.iter().filter(|s| s.stage == inp.stage) {
                let snapshot = s.snapshot.as_ref().map_or(0, |b| b.as_ptr() as u64);
                m.next
                    .extend([u64::from(s.slot), s.address, u64::from(s.size), snapshot]);
            }
        }
        m.next.push(u64::MAX);
        if mask & crate::programs::BIT_TEX != 0 {
            for t in inp.textures.iter().filter(|t| t.stage == inp.stage) {
                m.next.extend([u64::from(t.slot), t.handle]);
            }
        }
        m.next.push(u64::MAX);
        if mask & crate::programs::BIT_IMG != 0 {
            for t in inp.images.iter().filter(|t| t.stage == inp.stage) {
                m.next.extend([u64::from(t.slot), t.handle]);
            }
        }
        m.next.push(u64::MAX);
        if mask & crate::programs::BIT_SAMP != 0 {
            for s in inp.samplers.iter().filter(|s| s.stage == inp.stage) {
                m.next.extend([u64::from(s.slot), u64::from(s.id)]);
            }
        }
        m.fast_key = cur_fast;
        if m.valid && m.next == m.last {
            return Some(m.addr);
        }
        std::mem::swap(&mut m.last, &mut m.next);
        m.valid = false;
        None
    }

    /// The address of `block` when the last pulled draw put the same block.
    pub(crate) fn layout(&self, block: &crate::pull::Block) -> Option<u64> {
        self.layout
            .as_ref()
            .filter(|(b, _)| b == block)
            .map(|(_, a)| *a)
    }

    /// Records the address of the layout block that a pulled draw put.
    pub(crate) fn store_layout(&mut self, block: &crate::pull::Block, addr: u64) {
        self.layout = Some((*block, addr));
    }

    /// Records the buffer that was built after a miss of [`ArgsMemo::lookup`].
    pub(super) fn store(&mut self, stage: Stage, addr: u64) {
        let m = match stage {
            Stage::Vertex => &mut self.stages[0],
            Stage::Fragment => &mut self.stages[1],
            Stage::Task => &mut self.stages[2],
            Stage::Mesh => &mut self.stages[3],
            Stage::Compute | Stage::Geometry => return,
        };
        m.addr = addr;
        m.valid = true;
    }

    /// Resets per-pass memo validity while preserving buffer capacity for reuse across passes in a chunk.
    pub(crate) fn reset(&mut self) {
        for s in &mut self.stages {
            s.valid = false;
        }
        self.layout = None;
    }
}

/// The per-batch scratch buffer as a sink.
pub(crate) struct ScratchSink<'a> {
    scratch: &'a Scratch,
    uploaded: &'a Mutex<crate::fastmap::FastMap<usize, u64>>,
    preloaded: Option<&'a crate::fastmap::FastMap<usize, u64>>,
    memo: Option<&'a mut ArgsMemo>,
}

impl<'a> ScratchSink<'a> {
    /// A sink that writes into `scratch`. `uploaded` remembers the shared snapshots of the batch. A `memo` lets
    /// draws of one pass share argument buffers.
    pub(crate) fn new(
        scratch: &'a Scratch,
        uploaded: &'a Mutex<crate::fastmap::FastMap<usize, u64>>,
        memo: Option<&'a mut ArgsMemo>,
    ) -> Self {
        Self {
            scratch,
            uploaded,
            preloaded: None,
            memo,
        }
    }

    /// Looks shared snapshots up in `preloaded` first, without a lock.
    pub(crate) fn with_preloaded(
        mut self,
        preloaded: &'a crate::fastmap::FastMap<usize, u64>,
    ) -> Self {
        self.preloaded = Some(preloaded);
        self
    }
}

impl Sink for ScratchSink<'_> {
    fn put_shared(&mut self, data: &Arc<[u8]>) -> Result<u64, Skip> {
        let key = data.as_ptr() as usize;
        if let Some(a) = self.preloaded.and_then(|m| m.get(&key).copied()) {
            return Ok(a);
        }
        if let Some(a) = self.uploaded.lock().ok().and_then(|m| m.get(&key).copied()) {
            return Ok(a);
        }
        let a = self.put(data)?;
        if let Ok(mut m) = self.uploaded.lock() {
            m.insert(key, a);
        }
        Ok(a)
    }

    fn put(&mut self, data: &[u8]) -> Result<u64, Skip> {
        self.scratch
            .push(data)
            .map_err(|e| crate::buf_skip(format_args!("scratch push {} bytes: {e:?}", data.len())))
    }

    fn memo(&mut self) -> Option<&mut ArgsMemo> {
        self.memo.as_deref_mut()
    }
}

/// A persistent buffer that fills from the front. An ICB keeps its argument buffers here.
pub(crate) struct Arena {
    pub(crate) buffer: Arc<DataBuffer>,
    cursor: u64,
}

impl Arena {
    pub(crate) fn new(ctx: &Context, len: u64) -> Result<Self, Skip> {
        Ok(Self {
            buffer: Arc::new(DataBuffer::new(ctx, len.max(256)).map_err(|_| Skip::Buffer)?),
            cursor: 0,
        })
    }

    /// The offset of a GPU address inside the buffer.
    pub(crate) fn offset_of(&self, addr: u64) -> u64 {
        addr - self.buffer.gpu_address()
    }
}

impl Sink for Arena {
    fn put(&mut self, data: &[u8]) -> Result<u64, Skip> {
        let at = self.cursor.next_multiple_of(16);
        self.buffer.write(at, data).map_err(|_| Skip::Buffer)?;
        self.cursor = at + data.len() as u64;
        Ok(self.buffer.gpu_address() + at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detail::{SamplerBind, Stage, UboDetail};
    use crate::programs::StageProgram;
    use nxkit_metal::{Context, ShaderLibrary};

    fn stub_program(ctx: &Context) -> StageProgram {
        let lib = ShaderLibrary::from_source(
            ctx,
            "args-memo-test",
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void k() {}\n",
        )
        .unwrap();
        StageProgram {
            lib,
            entry: "k".into(),
            entry_uint: None,
            entry_mixed: None,
            entry_layer: None,
            entry_z: [None, None],
            entry_discard: None,
            binds: vec![],
            arg_bytes: 0,
            inputs: vec![],
            pull: false,
            gmem_flat_fc: false,
            pool_nomark_fc: false,
            no_border_fc: false,
            no_bz_fc: false,
            colors: None,
            threadgroup: [1; 3],
            fill_grid_x: 1,
            c1: vec![],
            c1_gpu: 0,
            mesh: None,
            capture: Default::default(),
            swap: 0,
            no_discard: false,
            depth_only_noop: false,
            writes_memory: false,
            binds_pool: false,
            samples_textures: false,
            reads_drv_dispatch: false,
            bind_mask: crate::programs::BIT_UBO
                | crate::programs::BIT_TEX
                | crate::programs::BIT_IMG
                | crate::programs::BIT_SAMP
                | crate::programs::BIT_SBUF,
            pos_xy: None,
            kpass: None,
        }
    }

    #[test]
    fn args_memo_caches_task_and_mesh_and_checks_sbuf_size_and_samplers() {
        let Ok(ctx) = Context::system_default() else {
            return;
        };
        let p = stub_program(&ctx);
        let mut memo = ArgsMemo::default();
        let mut sbuf = vec![UboDetail {
            stage: Stage::Mesh,
            slot: 0,
            address: 0x1000,
            size: 64,
            snapshot: None,
        }];
        let mut samplers = vec![SamplerBind {
            stage: Stage::Task,
            slot: 0,
            id: 7,
        }];
        fn make_inp<'a>(
            stage: Stage,
            sbufs: &'a [UboDetail],
            samplers: &'a [SamplerBind],
        ) -> StageInputs<'a> {
            StageInputs {
                stage,
                push: None,
                ubos: &[],
                sbufs,
                textures: &[],
                samplers,
                images: &[],
                base_instance: 0,
                groups: None,
                blendz: 0,
                geometry: None,
            }
        }
        assert_eq!(
            memo.lookup(&p, &make_inp(Stage::Mesh, &sbuf, &samplers), 1.0),
            None
        );
        memo.store(Stage::Mesh, 0xaaaa);
        assert_eq!(
            memo.lookup(&p, &make_inp(Stage::Mesh, &sbuf, &samplers), 1.0),
            Some(0xaaaa)
        );
        // Changing sbuf size invalidates the memo even if address and slot stay unchanged.
        sbuf[0].size = 128;
        assert_eq!(
            memo.lookup(&p, &make_inp(Stage::Mesh, &sbuf, &samplers), 1.0),
            None
        );
        memo.store(Stage::Mesh, 0xbbbb);
        assert_eq!(
            memo.lookup(&p, &make_inp(Stage::Task, &sbuf, &samplers), 1.0),
            None
        );
        memo.store(Stage::Task, 0xcccc);
        assert_eq!(
            memo.lookup(&p, &make_inp(Stage::Task, &sbuf, &samplers), 1.0),
            Some(0xcccc)
        );
        // Changing sampler id invalidates the Task memo.
        samplers[0].id = 8;
        assert_eq!(
            memo.lookup(&p, &make_inp(Stage::Task, &sbuf, &samplers), 1.0),
            None
        );
    }
}
