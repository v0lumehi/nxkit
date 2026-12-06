//! Pass-exact GPU fence planning and transitive edge reduction.

use nxkit_metal::{Dependency, Stages, Visibility};
use nxkit_nvn::passes::PassKind;

use crate::fastmap::FastMap;

/// A consumer pass wait on a producer pass's [`nxkit_metal::Fence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FenceWait {
    /// Index into `Gpu::fence_pools[slot]` (0..`BarrierPlan::fence_count`).
    pub(crate) fence: u32,
    /// Execution-order position of the producer pass that signals `fence`.
    pub(crate) prod_exec: usize,
    /// Consumer encoder stages that must wait before starting.
    pub(crate) before: Stages,
}

/// A producer pass signal of a [`nxkit_metal::Fence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FenceSignal {
    /// Index into `Gpu::fence_pools[slot]` (0..`BarrierPlan::fence_count`).
    pub(crate) fence: u32,
    /// Producer encoder stages that must finish before signaling `fence`.
    pub(crate) after: Stages,
}

#[derive(Clone, Copy)]
struct PassMeta {
    pass_index: usize,
    /// Primary completion stages for this pass (`FRAGMENT` / `DISPATCH` / `DISPATCH|BLIT`).
    primary: Stages,
    /// Valid stages on this pass's encoder.
    allowed_enc: Stages,
    /// All stages that a queue barrier must cover to wait for the full pass (including trailing block stores).
    full_wait_stages: Stages,
    /// Execution-order anchor of the contiguous `kpass` run this pass belongs to (`None` for non-`kpass`).
    kpass_group: Option<usize>,
}

/// Plans pass-exact fence waits/signals and transitively prunes redundant edges.
pub(crate) struct FencePlanner {
    pass_count: usize,
    exec_meta: Vec<PassMeta>,
    /// Current contiguous `kpass` run anchor execution position (persists across `Sync` passes).
    kpass_run_anchor: Option<usize>,
    /// Transitive closure of prior `exec_pos` passes guaranteed finished before each `exec_pos`'s `primary` stage.
    sync: Vec<Vec<u64>>,
    word_count: usize,
    fence_ids: FastMap<(usize, Stages), u32>,
    next_fence: u32,
    pub(crate) wait_fences: Vec<Vec<FenceWait>>,
    pub(crate) signal_fences: Vec<Vec<FenceSignal>>,
    pub(crate) fences_waited: u32,
}

impl FencePlanner {
    pub(crate) fn new(pass_count: usize, exec_cap: usize) -> Self {
        let word_count = exec_cap.div_ceil(64).max(1);
        Self {
            pass_count,
            exec_meta: Vec::with_capacity(exec_cap),
            kpass_run_anchor: None,
            sync: Vec::with_capacity(exec_cap),
            word_count,
            fence_ids: FastMap::default(),
            next_fence: 0,
            wait_fences: vec![Vec::new(); pass_count],
            signal_fences: vec![Vec::new(); pass_count],
            fences_waited: 0,
        }
    }

    pub(crate) fn fence_count(&self) -> u32 {
        self.next_fence
    }

    pub(crate) fn alloc_anon_fence(&mut self) -> u32 {
        let id = self.next_fence;
        self.next_fence += 1;
        id
    }

    pub(crate) fn register_pass(
        &mut self,
        pass_index: usize,
        kind: PassKind,
        kp: bool,
        has_blit_store: bool,
    ) -> usize {
        let exec_pos = self.exec_meta.len();
        let (primary, allowed_enc) = match kind {
            PassKind::Render if !kp => (
                Stages::FRAGMENT,
                Stages::VERTEX | Stages::FRAGMENT | Stages::OBJECT | Stages::MESH,
            ),
            PassKind::Copy => (
                Stages::DISPATCH | Stages::BLIT,
                Stages::DISPATCH | Stages::BLIT,
            ),
            _ => (Stages::DISPATCH, Stages::DISPATCH | Stages::BLIT),
        };
        let full_wait_stages = if has_blit_store {
            primary | Stages::BLIT
        } else {
            primary
        };
        let kpass_group = if kp {
            let anchor = self.kpass_run_anchor.get_or_insert(exec_pos);
            Some(*anchor)
        } else {
            if kind != PassKind::Sync {
                self.kpass_run_anchor = None;
            }
            None
        };
        let words = (exec_pos + 1).div_ceil(64).max(self.word_count);
        if words > self.word_count {
            self.word_count = words;
            for row in &mut self.sync {
                row.resize(words, 0);
            }
        }
        self.exec_meta.push(PassMeta {
            pass_index,
            primary,
            allowed_enc,
            full_wait_stages,
            kpass_group,
        });
        self.sync.push(vec![0u64; self.word_count]);
        exec_pos
    }

    fn bit_set(bits: &mut [u64], pos: usize) {
        let w = pos / 64;
        if let Some(word) = bits.get_mut(w) {
            *word |= 1u64 << (pos % 64);
        }
    }

    fn has_bit(bits: &[u64], pos: usize) -> bool {
        bits.get(pos / 64)
            .is_some_and(|w| (w & (1u64 << (pos % 64))) != 0)
    }

    fn or_into(dst: &mut [u64], src: &[u64]) {
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d |= *s;
        }
    }

    fn signal_stages(meta: PassMeta, raw_after: Stages) -> Stages {
        if meta.primary == (Stages::DISPATCH | Stages::BLIT) {
            // Copy passes may execute blit copies or compute downsample kernels inside one encoder.
            Stages::DISPATCH | Stages::BLIT
        } else {
            let clamped = intersect_stages(raw_after, meta.allowed_enc);
            if stages_empty(clamped) {
                meta.primary
            } else {
                clamped
            }
        }
    }

    pub(crate) fn kpass_group(&self, exec_pos: usize) -> Option<usize> {
        self.exec_meta.get(exec_pos).and_then(|m| m.kpass_group)
    }

    pub(crate) fn sync_covers(&self, consumer_exec: usize, prod_exec: usize) -> bool {
        self.sync
            .get(consumer_exec)
            .is_some_and(|s| Self::has_bit(s, prod_exec))
    }

    pub(crate) fn alloc_wait(
        &mut self,
        prod_exec: usize,
        prod_stages: Stages,
        before: Stages,
    ) -> FenceWait {
        let fence = self.get_or_alloc_fence(prod_exec, prod_stages);
        self.fences_waited += 1;
        FenceWait {
            fence,
            prod_exec,
            before,
        }
    }

    fn get_or_alloc_fence(&mut self, prod_exec: usize, raw_after: Stages) -> u32 {
        let meta = self.exec_meta[prod_exec];
        let after = Self::signal_stages(meta, raw_after);
        let key_exec = meta.kpass_group.unwrap_or(prod_exec);
        if let Some(&id) = self.fence_ids.get(&(key_exec, after)) {
            return id;
        }
        let id = self.alloc_anon_fence();
        self.fence_ids.insert((key_exec, after), id);
        if let Some(sig) = self.signal_fences.get_mut(self.exec_meta[key_exec].pass_index) {
            sig.push(FenceSignal { fence: id, after });
        }
        id
    }

    /// Resolves `raw_edges` `(prod_exec, prod_stages, cons_before)` against queue barriers and prior fences.
    pub(crate) fn finish_pass(
        &mut self,
        cons_exec: usize,
        pre_dep: Option<Dependency>,
        main_dep: Option<Dependency>,
        raw_edges: &[(usize, Stages, Stages)],
    ) {
        let cons_meta = self.exec_meta[cons_exec];
        let mut cons_sync = vec![0u64; self.word_count];

        let mut apply_queue_dep = |dep: Dependency| {
            if dep.before.contains(cons_meta.primary) && dep.visibility != Visibility::None {
                for p in 0..cons_exec {
                    let pm = self.exec_meta[p];
                    if dep.after.contains(pm.full_wait_stages) {
                        Self::bit_set(&mut cons_sync, p);
                        Self::or_into(&mut cons_sync, &self.sync[p]);
                    }
                }
            }
        };
        if let Some(d) = pre_dep {
            apply_queue_dep(d);
        }
        if let Some(d) = main_dep {
            apply_queue_dep(d);
        }

        let covered_by_queue =
            |dep: Option<Dependency>, prod_after: Stages, cons_before: Stages| {
                dep.is_some_and(|d| {
                    d.after.contains(prod_after)
                        && d.before.contains(cons_before)
                        && d.visibility != Visibility::None
                })
            };

        // Merge edges sharing `(prod_exec, cons_before)`, dropping those covered by own queue barriers.
        let mut merged: Vec<(usize, Stages, Stages)> = Vec::new();
        for &(prod_exec, prod_stages, cons_before) in raw_edges {
            if prod_exec >= cons_exec {
                continue;
            }
            if covered_by_queue(pre_dep, prod_stages, cons_before)
                || covered_by_queue(main_dep, prod_stages, cons_before)
            {
                continue;
            }
            if let Some(existing) = merged
                .iter_mut()
                .find(|e| e.0 == prod_exec && e.2 == cons_before)
            {
                existing.1 = existing.1 | prod_stages;
            } else {
                merged.push((prod_exec, prod_stages, cons_before));
            }
        }

        // Distinct consumer stage masks in stable order; run transitive reduction per consumer mask.
        let mut masks: Vec<Stages> = Vec::new();
        for &(_, _, cb) in &merged {
            if !masks.contains(&cb) {
                masks.push(cb);
            }
        }

        let mut emitted: Vec<(u32, usize, Stages)> = Vec::new();
        for cons_mask in masks {
            let mut bucket: Vec<(usize, Stages)> = merged
                .iter()
                .filter(|e| e.2 == cons_mask)
                .map(|e| (e.0, e.1))
                .collect();
            bucket.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

            let mut local_covered = vec![0u64; self.word_count];
            let mut seed_queue = |dep: Option<Dependency>| {
                if let Some(d) = dep
                    && d.before.contains(cons_mask)
                    && d.visibility != Visibility::None
                {
                    for p in 0..cons_exec {
                        let pm = self.exec_meta[p];
                        if d.after.contains(pm.full_wait_stages) {
                            Self::bit_set(&mut local_covered, p);
                            Self::or_into(&mut local_covered, &self.sync[p]);
                        }
                    }
                }
            };
            seed_queue(pre_dep);
            seed_queue(main_dep);

            for (prod_exec, prod_stages) in bucket {
                let prod_meta = self.exec_meta[prod_exec];
                let actual_after = Self::signal_stages(prod_meta, prod_stages);
                // Consecutive `kpass` passes in the same run synchronize inside one compute encoder (`WaveHazards`).
                if cons_meta.kpass_group.is_some()
                    && cons_meta.kpass_group == prod_meta.kpass_group
                {
                    if actual_after.contains(prod_meta.primary) {
                        Self::bit_set(&mut local_covered, prod_exec);
                        Self::or_into(&mut local_covered, &self.sync[prod_exec]);
                        if cons_mask.contains(cons_meta.primary) {
                            Self::bit_set(&mut cons_sync, prod_exec);
                            Self::or_into(&mut cons_sync, &self.sync[prod_exec]);
                        }
                    }
                    continue;
                }
                if Self::has_bit(&local_covered, prod_exec)
                    && prod_meta.primary.contains(prod_stages)
                    && (prod_stages == prod_meta.primary
                        || prod_meta.primary == (Stages::DISPATCH | Stages::BLIT))
                {
                    continue;
                }
                let fid = self.get_or_alloc_fence(prod_exec, prod_stages);
                if let Some(existing) = emitted.iter_mut().find(|e| e.0 == fid) {
                    existing.2 = existing.2 | cons_mask;
                } else {
                    emitted.push((fid, prod_exec, cons_mask));
                }
                if actual_after.contains(prod_meta.primary) {
                    Self::bit_set(&mut local_covered, prod_exec);
                    Self::or_into(&mut local_covered, &self.sync[prod_exec]);
                    if cons_mask.contains(cons_meta.primary) {
                        Self::bit_set(&mut cons_sync, prod_exec);
                        Self::or_into(&mut cons_sync, &self.sync[prod_exec]);
                    }
                }
            }
        }

        if let Some(slot) = self.wait_fences.get_mut(cons_meta.pass_index)
            && cons_meta.pass_index < self.pass_count
        {
            for (fence, prod_exec, before) in emitted {
                slot.push(FenceWait {
                    fence,
                    prod_exec,
                    before,
                });
                self.fences_waited += 1;
            }
        }
        self.sync[cons_exec] = cons_sync;
    }
}

const ALL_STAGES: [Stages; 6] = [
    Stages::VERTEX,
    Stages::FRAGMENT,
    Stages::DISPATCH,
    Stages::BLIT,
    Stages::OBJECT,
    Stages::MESH,
];

#[inline]
fn intersect_stages(a: Stages, b: Stages) -> Stages {
    let mut out = Stages::default();
    for s in ALL_STAGES {
        if a.contains(s) && b.contains(s) {
            out = out | s;
        }
    }
    out
}

#[inline]
fn stages_empty(s: Stages) -> bool {
    !ALL_STAGES.iter().any(|&x| s.contains(x))
}

#[cfg(test)]
mod tests {
    use super::super::BarrierState;
    use crate::fastmap::{FastMap, FastSet};
    use nxkit_metal::{Stages, Visibility};
    use nxkit_nvn::frame::{ClearKeeps, Frame, TargetView};
    use nxkit_nvn::passes::{
        AttachmentPlan, Boundary, LoadAction, Pass, PassKind, PassPlan, PassStats, Slot,
        StoreAction,
    };
    use nxkit_nvn::resource::TexId;

    fn make_plan(passes: Vec<Pass>, atts: Vec<AttachmentPlan>, reads: Vec<TexId>) -> PassPlan {
        PassPlan::from_parts(passes, atts, reads, Vec::new(), PassStats::default())
    }

    fn color_att(tex: TexId) -> AttachmentPlan {
        AttachmentPlan::from_parts(
            tex,
            Slot::Color(0),
            TargetView::from_words([0, 0, 0, 0]),
            0,
            LoadAction::Clear,
            StoreAction::Store,
            false,
            false,
            ClearKeeps::Nothing,
            32,
        )
    }

    fn frag_images(reads: Vec<TexId>) -> crate::images::PassImages {
        crate::images::PassImages {
            reads,
            writes: Vec::new(),
            conservative_writes: false,
        }
    }

    fn run_plan(
        plan: &PassPlan,
        imgs: &[crate::images::PassImages],
        kpass: &[bool],
    ) -> super::super::BarrierPlan {
        let order: Vec<usize> = (0..plan.passes.len()).collect();
        let ro = vec![false; order.len()];
        BarrierState::default().plan_ordered(
            &Frame::default(),
            plan,
            &FastMap::default(),
            None,
            imgs,
            &FastSet::default(),
            &crate::clearfold::ClearFold::empty(),
            &order,
            &FastMap::default(),
            kpass,
            &ro,
            &FastSet::default(),
        )
    }

    #[test]
    fn fences_enable_independent_pass_overlap() {
        let atts = vec![
            color_att(TexId(0)),
            color_att(TexId(1)),
            color_att(TexId(2)),
        ];
        let plan = make_plan(
            vec![
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..1, 0..0),
            ],
            atts,
            vec![TexId(0)],
        );
        let b = run_plan(&plan, &[], &[false; 3]);
        assert!(b.before[2].is_none() && b.before_pre[2].is_none());
        assert_eq!(b.wait_fences[2].len(), 1);
        assert_eq!(b.wait_fences[2][0].prod_exec, 0);
        assert!(b.wait_fences[1].is_empty() && b.signal_fences[1].is_empty());
    }

    #[test]
    fn fences_prune_transitive_edges() {
        let atts = vec![
            color_att(TexId(0)),
            color_att(TexId(1)),
            color_att(TexId(2)),
        ];
        let plan = make_plan(
            vec![
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..0, 0..0),
            ],
            atts,
            Vec::new(),
        );
        let imgs = [
            frag_images(Vec::new()),
            frag_images(vec![TexId(0)]),
            frag_images(vec![TexId(0), TexId(1)]),
        ];
        let b = run_plan(&plan, &imgs, &[false; 3]);
        assert!(b.before[2].is_none());
        assert_eq!(b.wait_fences[2].len(), 1);
        assert_eq!(b.wait_fences[2][0].prod_exec, 1);
    }

    #[test]
    fn alias_write_stays_queue_barrier_while_non_alias_uses_fence() {
        let frame = Frame::default();
        let atts = vec![
            color_att(TexId(0)),
            color_att(TexId(1)),
            color_att(TexId(2)),
        ];
        let plan = make_plan(
            vec![
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..2, 0..0),
            ],
            atts,
            vec![TexId(0), TexId(1)],
        );
        let b = BarrierState::default().plan_ordered(
            &frame,
            &plan,
            &FastMap::default(),
            None,
            &[],
            &FastSet::default(),
            &crate::clearfold::ClearFold::empty(),
            &[0, 1, 2],
            &FastMap::default(),
            &[true, false, false],
            &[false; 3],
            &FastSet::default(),
        );
        let dep = b.before[2].expect("kpass alias write uses queue barrier");
        assert_eq!(dep.after, Stages::DISPATCH);
        assert_eq!(dep.visibility, Visibility::DeviceAlias);
        assert_eq!(b.wait_fences[2].len(), 1);
        assert_eq!(b.wait_fences[2][0].prod_exec, 1);
    }

    #[test]
    fn fences_war_handles_concurrent_readers_and_overflow_falls_back() {
        let frame = Frame::default();
        // Case A: Pass 0 writes TexId(0), Passes 1..=2 read it, Pass 3 writes it -> 2 WAR fences.
        let atts_a = vec![
            color_att(TexId(0)),
            color_att(TexId(1)),
            color_att(TexId(2)),
            color_att(TexId(0)),
        ];
        let plan_a = make_plan(
            vec![
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 0..1, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 1..2, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 2..3, 0..0, 0..0),
                Pass::from_parts(PassKind::Render, Boundary::Targets, 0..0, 3..4, 0..0, 0..0),
            ],
            atts_a,
            Vec::new(),
        );
        let imgs_a = [
            frag_images(Vec::new()),
            frag_images(vec![TexId(0)]),
            frag_images(vec![TexId(0)]),
            frag_images(Vec::new()),
        ];
        let ba = BarrierState::default().plan_ordered(
            &frame,
            &plan_a,
            &FastMap::default(),
            None,
            &imgs_a,
            &FastSet::default(),
            &crate::clearfold::ClearFold::empty(),
            &[0, 1, 2, 3],
            &FastMap::default(),
            &[false; 4],
            &[false; 4],
            &FastSet::default(),
        );
        assert!(ba.before[3].is_none());
        let mut prods: Vec<usize> = ba.wait_fences[3].iter().map(|w| w.prod_exec).collect();
        prods.sort_unstable();
        assert_eq!(prods, vec![1, 2]);

        // Case B: 17 concurrent readers overflow the 16 inline slots and fall back cleanly to queue barrier.
        let mut atts_b = vec![color_att(TexId(0))];
        let mut passes_b = vec![Pass::from_parts(
            PassKind::Render,
            Boundary::Targets,
            0..0,
            0..1,
            0..0,
            0..0,
        )];
        let mut imgs_b = vec![frag_images(Vec::new())];
        for i in 1..=17usize {
            atts_b.push(color_att(TexId(i as u32)));
            passes_b.push(Pass::from_parts(
                PassKind::Render,
                Boundary::Targets,
                0..0,
                i..i + 1,
                0..0,
                0..0,
            ));
            imgs_b.push(frag_images(vec![TexId(0)]));
        }
        atts_b.push(color_att(TexId(0)));
        passes_b.push(Pass::from_parts(
            PassKind::Render,
            Boundary::Targets,
            0..0,
            18..19,
            0..0,
            0..0,
        ));
        imgs_b.push(frag_images(Vec::new()));
        let plan_b = make_plan(passes_b, atts_b, Vec::new());
        let bb = run_plan(&plan_b, &imgs_b, &[false; 19]);
        assert!(bb.before[18].is_some());
        assert_eq!(bb.before[18].unwrap().after, Stages::FRAGMENT);
    }
}
