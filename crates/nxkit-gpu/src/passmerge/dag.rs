//! Hazard-safe DAG list scheduler over active passes between serialization anchors.

use nxkit_nvn::passes::{PassKind, PassPlan};
use nxkit_nvn::resource::TexId;

use super::{PassFacts, can_merge, merge_into, same_touched_attachments};
use crate::fastmap::FastMap;

#[inline]
fn pairs_intersect(a: &[(TexId, (u16, u16))], b: &[(TexId, (u16, u16))]) -> bool {
    a.iter().any(|x| b.contains(x))
}

#[inline]
fn bids_intersect_pairs(ids: &[TexId], pairs: &[(TexId, (u16, u16))]) -> bool {
    pairs.iter().any(|&(b, _)| ids.binary_search(&b).is_ok())
}

/// True when pass `u` and pass `v` (`u < v`) have a subresource-aware RAW, WAR, or WAW texture hazard.
pub(super) fn conflicts(u: &PassFacts, v: &PassFacts) -> bool {
    // Whole writes vs whole/attachment accesses (WAW, RAW, WAR).
    if super::intersects(&u.whole_writes, &v.whole_writes)
        || bids_intersect_pairs(&u.whole_writes, &v.att_writes)
        || super::intersects(&u.whole_writes, &v.whole_reads)
        || bids_intersect_pairs(&u.whole_writes, &v.att_loads)
        || super::intersects(&u.whole_reads, &v.whole_writes)
        || bids_intersect_pairs(&v.whole_writes, &u.att_loads)
    {
        return true;
    }
    // Attachment writes vs whole reads/writes (RAW, WAR, WAW).
    if bids_intersect_pairs(&v.whole_reads, &u.att_writes)
        || bids_intersect_pairs(&u.whole_reads, &v.att_writes)
        || bids_intersect_pairs(&v.whole_writes, &u.att_writes)
    {
        return true;
    }
    // Attachment subresource vs attachment subresource (WAW, RAW, WAR).
    pairs_intersect(&u.att_writes, &v.att_writes)
        || pairs_intersect(&u.att_writes, &v.att_loads)
        || pairs_intersect(&u.att_loads, &v.att_writes)
}

fn can_defer_for_merge(
    plan: &PassPlan,
    facts: &[PassFacts],
    span: &[usize],
    adj: &[Vec<usize>],
    scheduled: &[bool],
    ready: &[usize],
    cand_local: usize,
) -> bool {
    let p_cand = span[cand_local];
    let fc = &facts[p_cand];
    if !fc.eligible || fc.kind != PassKind::Render || fc.writes_memory {
        return false;
    }
    let atts_c = plan.attachments_of(&plan.passes[p_cand]);
    let mut max_partner_orig = None;
    for (j, &p_j) in span.iter().enumerate() {
        if j == cand_local || scheduled[j] {
            continue;
        }
        let fj = &facts[p_j];
        if fj.eligible
            && !fj.has_clear_or_discard
            && fj.kind == PassKind::Render
            && same_touched_attachments(atts_c, plan.attachments_of(&plan.passes[p_j]))
        {
            max_partner_orig = Some(max_partner_orig.map_or(p_j, |m: usize| m.max(p_j)));
        }
    }
    let Some(limit_orig) = max_partner_orig else {
        return false;
    };
    ready.iter().any(|&w| {
        if w == cand_local {
            return false;
        }
        let pw = span[w];
        if same_touched_attachments(atts_c, plan.attachments_of(&plan.passes[pw])) {
            return false;
        }
        // Defer when another independent ready pass precedes the merge group's tail or unblocks a merge partner.
        pw < limit_orig
            || adj[w].iter().any(|&succ| {
                !scheduled[succ] && span[succ] <= limit_orig && facts[span[succ]].eligible
            })
    })
}

pub(super) fn span_has_merge_pair(plan: &PassPlan, facts: &[PassFacts], span: &[usize]) -> bool {
    for (i, &a) in span.iter().enumerate() {
        let fa = &facts[a];
        if fa.kind != PassKind::Render || !fa.eligible || fa.writes_memory {
            continue;
        }
        for &b in &span[(i + 1)..] {
            let fb = &facts[b];
            if fb.kind != PassKind::Render || !fb.eligible || fb.has_clear_or_discard {
                continue;
            }
            if super::can_merge(plan, fa, a, fb, b) {
                return true;
            }
        }
    }
    false
}

/// Schedules one contiguous span of reorderable non-anchor active passes `span`, returning
/// `(ordered_heads, hoisted_count, merged_count)`.
pub(super) fn schedule_span(
    plan: &PassPlan,
    facts: &mut [PassFacts],
    tails: &mut FastMap<usize, Vec<usize>>,
    span: &[usize],
) -> (Vec<usize>, u32, u32) {
    let m = span.len();
    if m < 2 || !span_has_merge_pair(plan, facts, span) {
        return (span.to_vec(), 0, 0);
    }
    let mut adj = vec![Vec::new(); m];
    let mut in_deg = vec![0usize; m];
    for i in 0..m {
        for j in (i + 1)..m {
            if conflicts(&facts[span[i]], &facts[span[j]]) {
                adj[i].push(j);
                in_deg[j] += 1;
            }
        }
    }
    let mut ready: Vec<usize> = (0..m).filter(|&i| in_deg[i] == 0).collect();
    let mut scheduled = vec![false; m];
    let mut out_heads: Vec<usize> = Vec::with_capacity(m);
    let mut open_head: Option<usize> = None;
    let mut hoisted = 0u32;
    let mut merged = 0u32;
    let mut earliest_unscheduled = 0usize;

    while !ready.is_empty() {
        // 1. If a mergeable head is open at the tail of `out_heads`, immediately merge any ready partner.
        let chosen_ready_idx = open_head.and_then(|head| {
            ready
                .iter()
                .position(|&li| {
                    let b = span[li];
                    facts[b].kind == PassKind::Render
                        && can_merge(plan, &facts[head], head, &facts[b], b)
                })
                .map(|rpos| (head, rpos))
        });

        if let Some((head, rpos)) = chosen_ready_idx {
            let li = ready.swap_remove(rpos);
            let b = span[li];
            merge_into(facts, tails, head, b);
            scheduled[li] = true;
            merged += 1;
            for &succ in &adj[li] {
                in_deg[succ] -= 1;
                if in_deg[succ] == 0 {
                    ready.push(succ);
                }
            }
            while earliest_unscheduled < m && scheduled[earliest_unscheduled] {
                earliest_unscheduled += 1;
            }
            continue;
        }

        // 2. Preserve original order (`li`) unless deferring a merge head unlocks a larger merge group.
        let mut best_rpos = 0usize;
        let mut best_key = (true, usize::MAX);
        for (rpos, &li) in ready.iter().enumerate() {
            let defer = can_defer_for_merge(plan, facts, span, &adj, &scheduled, &ready, li);
            let key = (defer, li);
            if key < best_key {
                best_key = key;
                best_rpos = rpos;
            }
        }
        let li = ready.swap_remove(best_rpos);
        let pass_idx = span[li];
        if li > earliest_unscheduled {
            hoisted += 1;
        }
        scheduled[li] = true;
        while earliest_unscheduled < m && scheduled[earliest_unscheduled] {
            earliest_unscheduled += 1;
        }
        out_heads.push(pass_idx);
        open_head = (facts[pass_idx].kind == PassKind::Render
            && facts[pass_idx].eligible
            && !facts[pass_idx].writes_memory)
            .then_some(pass_idx);
        for &succ in &adj[li] {
            in_deg[succ] -= 1;
            if in_deg[succ] == 0 {
                ready.push(succ);
            }
        }
    }

    (out_heads, hoisted, merged)
}
