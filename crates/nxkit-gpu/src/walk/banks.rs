//! Readers and bitmask-indexed mutators of the bound state of one bank.

use super::*;

/// Occupancy bitmasks tracking which slots in [`State`] are currently non-empty.
#[derive(Clone, Default, PartialEq)]
pub(super) struct Occ {
    pub(super) ubo: [u16; BANKS],
    pub(super) sbuf: [u16; BANKS],
    pub(super) attr: u32,
    pub(super) tex: [u32; 4],
    pub(super) sep_tex: [u128; 4],
    pub(super) sep_samp: [u128; 4],
    pub(super) img: [u32; 4],
}

impl State {
    #[inline]
    pub(super) fn set_ubo(&mut self, stage: usize, slot: usize, val: (u64, u32)) {
        if let Some(entry) = self.ubo.get_mut(stage).and_then(|b| b.get_mut(slot)) {
            *entry = val;
            let bit = 1u16 << slot;
            if val.0 != 0 && val.1 != 0 {
                self.occ.ubo[stage] |= bit;
            } else {
                self.occ.ubo[stage] &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_sbuf(&mut self, stage: usize, slot: usize, val: (u64, u32)) {
        if let Some(entry) = self.sbuf.get_mut(stage).and_then(|b| b.get_mut(slot)) {
            *entry = val;
            let bit = 1u16 << slot;
            if val.0 != 0 && val.1 != 0 {
                self.occ.sbuf[stage] |= bit;
            } else {
                self.occ.sbuf[stage] &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_attribute(&mut self, at: usize, val: Option<(u32, u32, u32)>) {
        if let Some(slot) = self.attribute.get_mut(at) {
            *slot = val;
            let bit = 1u32 << at;
            if val.is_some() {
                self.occ.attr |= bit;
            } else {
                self.occ.attr &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_texture(&mut self, slot: usize, handle: u64) {
        if let Some(t) = self.texture.get_mut(slot) {
            if *t != handle && slot < 64 {
                self.tex_gen.0 = next_tex_gen();
            }
            *t = handle;
            let bit = 1u32 << (slot & 31);
            let word = &mut self.occ.tex[slot >> 5];
            if handle != NO_HANDLE {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_image(&mut self, slot: usize, handle: u64) {
        if let Some(t) = self.image.get_mut(slot) {
            *t = handle;
            let bit = 1u32 << (slot & 31);
            let word = &mut self.occ.img[slot >> 5];
            if handle != NO_HANDLE {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_separate_texture(&mut self, slot: usize, handle: u64) {
        if let Some(t) = self.separate_texture.get_mut(slot) {
            if *t != handle && slot < SEPARATE_SLOTS / 2 {
                self.tex_gen.0 = next_tex_gen();
            }
            *t = handle;
            let bit = 1u128 << (slot & 127);
            let word = &mut self.occ.sep_tex[slot >> 7];
            if handle != NO_HANDLE {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }

    #[inline]
    pub(super) fn set_separate_sampler(&mut self, slot: usize, id: u32) {
        if let Some(t) = self.separate_sampler.get_mut(slot) {
            *t = id;
            let bit = 1u128 << (slot & 127);
            let word = &mut self.occ.sep_samp[slot >> 7];
            if id != 0 {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
    }
}

/// Adds the storage buffers of the bank (0 vertex, 1 fragment, 2 compute, 3 task, 4 mesh) that are bound to `out`. The
/// shader reads and writes them in place, so they carry no snapshot.
pub(super) fn sbufs_into(st: &State, bank: usize, stage: Stage, out: &mut Vec<UboDetail>) {
    let mut m = st.occ.sbuf[bank];
    while m != 0 {
        let i = m.trailing_zeros() as usize;
        m &= m - 1;
        let (a, s) = st.sbuf[bank][i];
        out.push(UboDetail {
            stage,
            slot: i as u32,
            address: a,
            size: s,
            snapshot: None,
        });
    }
}

/// The storage buffers of the bank (0 vertex, 1 fragment, 2 compute, 3 task, 4 mesh) that are bound.
pub(super) fn sbufs(st: &State, bank: usize, stage: Stage) -> Vec<UboDetail> {
    let mut out = Vec::with_capacity(st.occ.sbuf[bank].count_ones() as usize);
    sbufs_into(st, bank, stage, &mut out);
    out
}

/// The number of texture handles of the bank that are bound, separate textures included.
pub(super) fn texture_count(st: &State, bank_index: usize) -> usize {
    (st.occ.tex[bank_index].count_ones() + st.occ.sep_tex[bank_index].count_ones()) as usize
}

/// Adds the texture handles of the bank (0 vertex, 1 fragment, 2 compute, 3 the other stages) that are bound to `out`,
/// the separate textures from [`SEPARATE_TEXTURE_SLOT0`].
pub(super) fn textures_into(
    st: &State,
    bank_index: usize,
    stage: Stage,
    out: &mut Vec<TextureBind>,
) {
    let mut tm = st.occ.tex[bank_index];
    let base = bank_index * 32;
    while tm != 0 {
        let i = tm.trailing_zeros() as usize;
        tm &= tm - 1;
        out.push(TextureBind {
            stage,
            slot: i as u32,
            handle: st.texture[base + i],
        });
    }
    let mut sm = st.occ.sep_tex[bank_index];
    let sbase = bank_index * (SEPARATE_SLOTS / 4);
    while sm != 0 {
        let i = sm.trailing_zeros() as usize;
        sm &= sm - 1;
        out.push(TextureBind {
            stage,
            slot: SEPARATE_TEXTURE_SLOT0 + i as u32,
            handle: st.separate_texture[sbase + i],
        });
    }
}

/// Adds the separate samplers of the bank that are bound to `out`.
pub(super) fn samplers_into(
    st: &State,
    bank_index: usize,
    stage: Stage,
    out: &mut Vec<SamplerBind>,
) {
    let mut sm = st.occ.sep_samp[bank_index];
    let sbase = bank_index * (SEPARATE_SLOTS / 4);
    while sm != 0 {
        let i = sm.trailing_zeros() as usize;
        sm &= sm - 1;
        out.push(SamplerBind {
            stage,
            slot: i as u32,
            id: st.separate_sampler[sbase + i],
        });
    }
}

/// The separate samplers of the bank that are bound.
pub(super) fn samplers(st: &State, bank_index: usize, stage: Stage) -> Vec<SamplerBind> {
    let mut out = Vec::with_capacity(st.occ.sep_samp[bank_index].count_ones() as usize);
    samplers_into(st, bank_index, stage, &mut out);
    out
}

/// Adds the image handles of the bank (same layout as the textures) that are bound to `out`.
pub(super) fn images_into(st: &State, bank_index: usize, stage: Stage, out: &mut Vec<TextureBind>) {
    let mut im = st.occ.img[bank_index];
    let base = bank_index * 32;
    while im != 0 {
        let i = im.trailing_zeros() as usize;
        im &= im - 1;
        out.push(TextureBind {
            stage,
            slot: i as u32,
            handle: st.image[base + i],
        });
    }
}

/// The image handles of the bank that are bound.
pub(super) fn images(st: &State, bank_index: usize, stage: Stage) -> Vec<TextureBind> {
    let mut out = Vec::with_capacity(st.occ.img[bank_index].count_ones() as usize);
    images_into(st, bank_index, stage, &mut out);
    out
}

/// The texture handles of the bank (0 vertex, 1 fragment, 2 compute, 3 the other stages) that are bound.
pub(super) fn textures(st: &State, bank_index: usize, stage: Stage) -> Vec<TextureBind> {
    let mut out = Vec::with_capacity(texture_count(st, bank_index));
    textures_into(st, bank_index, stage, &mut out);
    out
}
