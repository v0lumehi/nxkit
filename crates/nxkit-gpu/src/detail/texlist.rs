//! The texture handles that the draws and dispatches of a [`FrameDetail`] name, collected while the walker builds them.
//!
//! The flush reads every texture handle of the frame once (`Snapshot::capture_into`). A draw holds the handles of all
//! bound slots, so a frame of 2500 draws has more than 100000 binds for about 1000 different handles, and the flush read
//! them all on the thread of the game. The walker has the binds in its hands when it builds a draw. It keeps the handles
//! here, and the flush reads the lists.
//!
//! The lists are exact only while every draw and dispatch came through [`FrameDetail::push_draw`] and
//! [`FrameDetail::push_dispatch`]. [`TexHandles::exact`] gives them only then. Anything else (a draw of a walker
//! template, a truncation, a detail built from its parts) makes the lists not exact, and the reader scans the draws.

use super::{DispatchDetail, DrawDetail, FrameDetail, TextureBind};

/// The slots of the filter of a list.
const FILTER: usize = 1024;

/// One list: the handles, and a filter that holds some of the handles that are in the list.
#[derive(Clone, Debug, Default)]
struct List {
    handles: Vec<u64>,
    /// Empty, or `FILTER` slots. A slot holds a handle that is in `handles`, or 0.
    filter: Vec<u64>,
}

impl List {
    /// Adds the handles of `binds` that are not 0. A handle that the filter holds is in the list already.
    fn note(&mut self, binds: &[TextureBind]) {
        if binds.is_empty() {
            return;
        }
        if self.filter.is_empty() {
            self.filter.resize(FILTER, 0);
        }
        for b in binds {
            let h = b.handle;
            let slot = (h.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize;
            if h != 0 && self.filter[slot] != h {
                self.filter[slot] = h;
                self.handles.push(h);
            }
        }
    }
}

/// The handles of the `textures` of the draws and of the dispatches of a detail, each list in the order of first use.
/// A list can hold a handle more than once. It holds no 0.
#[derive(Clone, Debug, Default)]
pub(crate) struct TexHandles {
    draws: List,
    dispatches: List,
    /// The number of draws and dispatches whose handles are in the lists.
    noted: (usize, usize),
    /// Something changed the draws or dispatches without the lists.
    broken: bool,
}

impl TexHandles {
    /// Allocates empty handle lists pre-sized for `draws` draw handles and `dispatches` dispatch handles.
    pub(crate) fn with_capacity(draws: usize, dispatches: usize) -> Self {
        Self {
            draws: List {
                handles: Vec::with_capacity(draws),
                filter: Vec::new(),
            },
            dispatches: List {
                handles: Vec::with_capacity(dispatches),
                filter: Vec::new(),
            },
            noted: (0, 0),
            broken: false,
        }
    }

    /// Returns the recorded `(draw_handles, dispatch_handles)` lengths.
    pub(crate) fn handle_counts(&self) -> (usize, usize) {
        (self.draws.handles.len(), self.dispatches.handles.len())
    }

    /// The lists (draws, dispatches) when they hold the handles of exactly `draws` draws and `dispatches` dispatches.
    pub(crate) fn exact(&self, draws: usize, dispatches: usize) -> Option<(&[u64], &[u64])> {
        (!self.broken && self.noted == (draws, dispatches))
            .then_some((&self.draws.handles[..], &self.dispatches.handles[..]))
    }

    /// The lists do not follow the draws and dispatches from now on.
    pub(crate) fn set_broken(&mut self) {
        self.broken = true;
    }

    /// Adds the lists of a detail that is appended to a detail with `draws` draws and `dispatches` dispatches.
    /// `other_counts` are the draws and dispatches of the appended detail.
    fn append(&mut self, counts: (usize, usize), other: Self, other_counts: (usize, usize)) {
        if self.exact(counts.0, counts.1).is_none()
            || other.exact(other_counts.0, other_counts.1).is_none()
        {
            self.broken = true;
            return;
        }
        if counts == (0, 0) {
            let mut d_buf = std::mem::take(&mut self.draws.handles);
            let mut c_buf = std::mem::take(&mut self.dispatches.handles);
            *self = other;
            if d_buf.capacity() > self.draws.handles.capacity() {
                d_buf.clear();
                d_buf.extend_from_slice(&self.draws.handles);
                self.draws.handles = d_buf;
            }
            if c_buf.capacity() > self.dispatches.handles.capacity() {
                c_buf.clear();
                c_buf.extend_from_slice(&self.dispatches.handles);
                self.dispatches.handles = c_buf;
            }
            return;
        }
        // The filters keep what they hold: a handle of `other` that is in this list already is added once more.
        self.draws.handles.extend_from_slice(&other.draws.handles);
        self.dispatches
            .handles
            .extend_from_slice(&other.dispatches.handles);
        self.noted.0 += other_counts.0;
        self.noted.1 += other_counts.1;
    }
}

impl FrameDetail {
    /// The texture handles of the draws and of the dispatches from the walker, or none when the lists are not exact.
    pub(crate) fn tex_handles(&self) -> Option<(&[u64], &[u64])> {
        self.tex_handles
            .exact(self.draws.len(), self.dispatches.len())
    }

    /// Notes the textures of the draw that is pushed next.
    pub(super) fn note_draw_textures(&mut self, d: &DrawDetail) {
        let t = &mut self.tex_handles;
        if t.noted.0 != self.draws.len() {
            t.broken = true;
            return;
        }
        t.noted.0 += 1;
        t.draws.note(&d.textures);
    }

    /// Adds a dispatch and notes its textures.
    pub(crate) fn push_dispatch(&mut self, d: DispatchDetail) {
        let t = &mut self.tex_handles;
        if t.noted.1 == self.dispatches.len() {
            t.noted.1 += 1;
            t.dispatches.note(&d.textures);
        } else {
            t.broken = true;
        }
        self.dispatches.push(d);
    }

    /// The draws or dispatches change in a way that the texture handle lists do not follow.
    pub(crate) fn tex_handles_broken(&mut self) {
        self.tex_handles.set_broken();
    }

    /// Appends the texture handle lists of `other`. Call it before the draws and dispatches of `other` are appended.
    pub(super) fn append_tex_handles(&mut self, other: &mut Self) {
        let counts = (self.draws.len(), self.dispatches.len());
        let other_counts = (other.draws.len(), other.dispatches.len());
        self.tex_handles
            .append(counts, std::mem::take(&mut other.tex_handles), other_counts);
    }

    /// The handles of the `textures` of the draws and of the dispatches, each once, in the order of first use: what a
    /// scan of the detail gives. The tests compare the lists with it.
    #[cfg(test)]
    pub(crate) fn scanned_tex_handles(&self) -> (Vec<u64>, Vec<u64>) {
        let unique = |binds: &mut dyn Iterator<Item = &TextureBind>| {
            let mut out: Vec<u64> = Vec::new();
            for b in binds {
                if b.handle != 0 && !out.contains(&b.handle) {
                    out.push(b.handle);
                }
            }
            out
        };
        (
            unique(&mut self.draws.iter().flat_map(|d| d.textures.iter())),
            unique(&mut self.dispatches.iter().flat_map(|d| d.textures.iter())),
        )
    }

    /// Checks the lists against a scan when they are exact. Returns false when they are not exact.
    #[cfg(test)]
    pub(crate) fn check_tex_handles(&self) -> bool {
        let Some((draws, dispatches)) = self.tex_handles() else {
            return false;
        };
        let unique = |list: &[u64]| {
            let mut out: Vec<u64> = Vec::new();
            for &h in list {
                assert_ne!(h, 0, "a list holds no 0");
                if !out.contains(&h) {
                    out.push(h);
                }
            }
            out
        };
        let scanned = self.scanned_tex_handles();
        assert_eq!(unique(draws), scanned.0, "the handles of the draws");
        assert_eq!(
            unique(dispatches),
            scanned.1,
            "the handles of the dispatches"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::detail::Stage;

    fn bind(handle: u64) -> TextureBind {
        TextureBind {
            stage: Stage::Fragment,
            slot: 0,
            handle,
        }
    }

    fn draw(handles: &[u64]) -> Arc<DrawDetail> {
        let mut d = crate::walk::empty_draw();
        d.textures = handles.iter().map(|h| bind(*h)).collect();
        Arc::new(d)
    }

    fn dispatch(handles: &[u64]) -> DispatchDetail {
        DispatchDetail {
            program: String::new(),
            push: None,
            groups: [1, 1, 1],
            indirect: None,
            ubos: Vec::new(),
            sbufs: Vec::new(),
            textures: handles.iter().map(|h| bind(*h)).collect(),
            samplers: Vec::new(),
            images: Vec::new(),
        }
    }

    #[test]
    fn the_lists_hold_the_handles_in_the_order_of_first_use() {
        let mut d = FrameDetail::default();
        assert_eq!(d.tex_handles(), Some((&[][..], &[][..])), "an empty detail");
        d.push_dispatch(dispatch(&[9, 3]));
        d.push_draw(draw(&[5, 0, 7, 5]));
        d.push_draw(draw(&[]));
        d.push_draw(draw(&[7, 3, 5]));
        d.push_dispatch(dispatch(&[3, 0, 11]));
        assert!(d.check_tex_handles());
        let (draws, dispatches) = d.tex_handles().unwrap();
        // A handle that a dispatch named first is still in the list of the draws, at its first draw.
        assert_eq!(draws, [5, 7, 3]);
        assert_eq!(dispatches, [9, 3, 11]);
    }

    #[test]
    fn handles_that_share_a_filter_slot_are_all_in_the_list() {
        // More handles than filter slots: some share a slot and push each other out.
        let many: Vec<u64> = (1..=3 * FILTER as u64).collect();
        let mut d = FrameDetail::default();
        for round in 0..3 {
            for chunk in many.chunks(61) {
                d.push_draw(draw(chunk));
            }
            assert!(d.check_tex_handles(), "round {round}");
        }
    }

    #[test]
    fn a_change_without_the_lists_makes_them_not_exact() {
        let filled = || {
            let mut d = FrameDetail::default();
            d.push_draw(draw(&[1, 2]));
            d.push_dispatch(dispatch(&[3]));
            assert!(d.check_tex_handles());
            d
        };
        let mut d = filled();
        d.draws.push(draw(&[4]));
        assert_eq!(d.tex_handles(), None, "a draw without the lists");
        let mut d = filled();
        d.dispatches.push(dispatch(&[4]));
        assert_eq!(d.tex_handles(), None, "a dispatch without the lists");
        let mut d = filled();
        d.draws.pop();
        assert_eq!(d.tex_handles(), None, "a truncation");
        d.push_draw(draw(&[1]));
        assert_eq!(d.tex_handles(), None, "the same count after a truncation");
        let mut d = filled();
        d.extend_draws_with_flags(&[draw(&[8])], 0);
        assert_eq!(d.tex_handles(), None, "the draws of a template");
        let mut d = filled();
        d.tex_handles_broken();
        assert_eq!(d.tex_handles(), None);
        let raw = FrameDetail {
            draws: vec![draw(&[1])],
            ..FrameDetail::default()
        };
        assert_eq!(raw.tex_handles(), None, "a detail built from its parts");
    }

    #[test]
    fn an_append_joins_exact_lists_and_keeps_the_order() {
        let mut a = FrameDetail::default();
        a.push_draw(draw(&[1, 2]));
        a.push_dispatch(dispatch(&[7]));
        let mut b = FrameDetail::default();
        b.push_draw(draw(&[2, 3]));
        b.push_dispatch(dispatch(&[1, 7]));
        a.append(b);
        assert!(a.check_tex_handles());
        // The lists stay exact for what the walker adds after the append.
        a.push_draw(draw(&[4, 1]));
        assert!(a.check_tex_handles());

        let mut empty = FrameDetail::default();
        let mut c = FrameDetail::default();
        c.push_draw(draw(&[5]));
        empty.append(c);
        assert!(empty.check_tex_handles());
        empty.append(FrameDetail::default());
        assert!(empty.check_tex_handles());

        let mut exact = FrameDetail::default();
        exact.push_draw(draw(&[1]));
        let raw = FrameDetail {
            draws: vec![draw(&[2])],
            ..FrameDetail::default()
        };
        exact.append(raw);
        assert_eq!(exact.tex_handles(), None, "one part is not exact");
        exact.push_draw(draw(&[3]));
        assert_eq!(exact.tex_handles(), None, "and it stays so");
    }
}
