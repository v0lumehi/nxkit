//! Draw-summary bitflags on [`super::FrameDetail`] for O(1) pass/frame queries.

use std::sync::Arc;

use super::{DrawDetail, FrameDetail};

pub(crate) const DRAW_FLAG_MESH: u8 = 1 << 0;
pub(crate) const DRAW_FLAG_CAPTURE: u8 = 1 << 1;
pub(crate) const DRAW_FLAG_DISCARD: u8 = 1 << 2;
pub(crate) const DRAW_FLAG_INDIRECT: u8 = 1 << 3;
pub(crate) const DRAW_FLAG_KNOWN: u8 = 1 << 4;
pub(crate) const DRAW_FLAG_GEOMETRY: u8 = 1 << 5;

#[inline]
pub(crate) fn draw_flags_of_one(d: &DrawDetail) -> u8 {
    DRAW_FLAG_KNOWN
        | u8::from(d.args.is_mesh())
        | (u8::from(d.capture.is_some()) << 1)
        | (u8::from(d.raster.discard) << 2)
        | (u8::from(d.args.is_indirect()) << 3)
        | (u8::from(d.program.geometry.is_some()) << 5)
}

pub(crate) fn draw_flags_of(draws: &[Arc<DrawDetail>]) -> u8 {
    draws
        .iter()
        .fold(DRAW_FLAG_KNOWN, |f, d| f | draw_flags_of_one(d))
}

impl FrameDetail {
    fn has_flag(&self, bit: u8, scan: impl Fn(&DrawDetail) -> bool) -> bool {
        if self.draw_flags & DRAW_FLAG_KNOWN != 0 {
            self.draw_flags & bit != 0
        } else {
            self.draws.iter().any(|d| scan(d))
        }
    }

    pub(crate) fn has_mesh_draws(&self) -> bool {
        self.has_flag(DRAW_FLAG_MESH, |d| d.args.is_mesh())
    }

    pub(crate) fn has_captures(&self) -> bool {
        self.has_flag(DRAW_FLAG_CAPTURE, |d| d.capture.is_some())
    }

    pub(crate) fn has_discard_draws(&self) -> bool {
        self.has_flag(DRAW_FLAG_DISCARD, |d| d.raster.discard)
    }

    pub(crate) fn has_indirect_or_mesh(&self) -> bool {
        self.has_flag(DRAW_FLAG_INDIRECT | DRAW_FLAG_MESH, |d| {
            d.args.is_indirect() || d.args.is_mesh()
        })
    }

    pub(crate) fn has_geometry_draws(&self) -> bool {
        self.has_flag(DRAW_FLAG_GEOMETRY, |d| d.program.geometry.is_some())
    }

    #[inline]
    fn note_frag_key(&mut self, d: &DrawDetail) {
        if let Some(k) = d.program.fragment.as_ref().filter(|k| !k.is_empty())
            && self.frag_keys.last().is_none_or(|prev| !Arc::ptr_eq(prev, k))
        {
            self.frag_keys.push(Arc::clone(k));
        }
    }

    pub(crate) fn push_draw(&mut self, d: Arc<DrawDetail>) {
        let f = draw_flags_of_one(&d);
        if self.draws.is_empty() || self.draw_flags & DRAW_FLAG_KNOWN != 0 {
            self.draw_flags |= f;
        }
        self.note_frag_key(&d);
        self.note_draw_textures(&d);
        self.draws.push(d);
    }

    pub(crate) fn extend_draws_with_flags(&mut self, draws: &[Arc<DrawDetail>], flags: u8) {
        if self.draws.is_empty() || self.draw_flags & DRAW_FLAG_KNOWN != 0 {
            self.draw_flags |= flags | DRAW_FLAG_KNOWN;
        }
        for d in draws {
            self.note_frag_key(d);
        }
        // The texture handles of the draws of a template are not in the lists.
        self.tex_handles_broken();
        self.draws.extend(draws.iter().cloned());
    }

    pub(crate) fn mark_known_if_empty(&mut self) {
        if self.draws.is_empty() {
            self.draw_flags |= DRAW_FLAG_KNOWN;
        }
        // The walker calls this when it gives a detail away: the tests compare the texture handle lists with a scan.
        #[cfg(test)]
        self.check_tex_handles();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detail::DrawArgs;

    #[test]
    fn draw_flags_survive_empty_append_and_fallback_without_known() {
        let mut mesh_draw = crate::walk::empty_draw();
        mesh_draw.args = DrawArgs::MeshTasks { first: 0, count: 1 };
        let mesh_arc = Arc::new(mesh_draw);

        let mut d = FrameDetail::default();
        d.push_draw(mesh_arc.clone());
        assert!(d.has_mesh_draws());
        assert!(!d.has_geometry_draws());

        let mut geo_draw = crate::walk::empty_draw();
        geo_draw.program.geometry = Some(Arc::from("g"));
        d.push_draw(Arc::new(geo_draw));
        assert!(d.has_geometry_draws());

        // Appending an empty detail (e.g. an empty prewalk or tail chunk) must keep flags intact.
        d.append(FrameDetail::default());
        assert!(d.has_mesh_draws());

        // Raw struct literal without DRAW_FLAG_KNOWN falls back to scanning draws.
        let raw = FrameDetail {
            draws: vec![mesh_arc],
            ..FrameDetail::default()
        };
        assert_eq!(raw.draw_flags & DRAW_FLAG_KNOWN, 0);
        assert!(raw.has_mesh_draws());
    }
}
