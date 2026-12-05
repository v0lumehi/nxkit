//! Proof that a pass's first draw provably covers every texel of a color target (`LoadAction::DontCare`).

use nxkit_metal::VertexFormat;
use nxkit_nvn::frame::Cmd;
use nxkit_nvn::passes::Pass;
use nxkit_pipestate::nvn::vertex_format;

use super::EncodeCtx;
use super::range_draws;
use crate::detail::{DrawArgs, DrawDetail, Stage};
use crate::drawctx::Shared;
use crate::programs::{PosXy, PosZ};

/// True when the rectangle `[x, y, w, h]` holds a target of `size`. A lower-left flipped viewport has negative height.
pub(super) fn holds_target([x, y, w, h]: [f32; 4], size: [u32; 2]) -> bool {
    let (y, h) = if h < 0.0 { (y + h, -h) } else { (y, h) };
    x <= 0.5 && y <= 0.5 && x + w >= size[0] as f32 - 0.5 && y + h >= size[1] as f32 - 0.5
}

fn raster_and_targets_ok(
    d: &DrawDetail,
    slot: u8,
    size: [u32; 2],
    scale: f32,
    required_mask: u8,
) -> bool {
    let holds = |r: [f32; 4]| holds_target(r, size);
    let scissor_ok = d
        .dynamic
        .scissor
        .is_none_or(|r| holds(r.map(|v| v as f32 * scale)));
    let i = usize::from(slot).min(7);
    !d.feedback_input
        && d.capture.is_none()
        && d.program.geometry.is_none()
        && d.program.task.is_none()
        && d.program.mesh.is_none()
        && holds(d.dynamic.viewport.map(|v| v * scale))
        && scissor_ok
        && d.write_masks[i] & required_mask == required_mask
        && !d.blend[i].enable
        && (!d.depth_stencil.depth_test || d.depth_stencil.depth_func == 7)
        && !d.depth_stencil.stencil_test
        && !d.raster.alpha_to_coverage
        && !d.raster.discard
        && d.raster.cull != 3
        && d.raster.polygon_mode == 2
}

#[cfg(test)]
pub(super) fn draw_covers_target(d: &DrawDetail, slot: u8, size: [u32; 2], scale: f32) -> bool {
    draw_covers_target_mask(d, slot, size, scale, 0xf)
}

pub(super) fn draw_covers_target_mask(
    d: &DrawDetail,
    slot: u8,
    size: [u32; 2],
    scale: f32,
    required_mask: u8,
) -> bool {
    let vertices_ok = matches!(
        (d.topology, d.args),
        (
            4,
            DrawArgs::Arrays {
                count: 3 | 6,
                instances: 1,
                ..
            }
        ) | (
            5,
            DrawArgs::Arrays {
                count: 4,
                instances: 1,
                ..
            }
        )
    );
    vertices_ok
        && d.attributes.is_empty()
        && d.streams.is_empty()
        && raster_and_targets_ok(d, slot, size, scale, required_mask)
}

/// True when `pass`'s first draw provably overwrites every texel of colour slot `slot` (`size` after `scale`).
pub(super) fn first_draw_covers(
    sh: &EncodeCtx<'_>,
    pass: &Pass,
    slot: u8,
    size: [u32; 2],
    scale: f32,
    required_mask: u8,
) -> bool {
    if !sh.frame.disabled.is_empty()
        && pass
            .cmds
            .clone()
            .find(|&c| matches!(sh.frame.cmds.get(c as usize), Some(Cmd::Draw { .. })))
            .is_some_and(|c| sh.frame.skips(c))
    {
        return false;
    }
    let Some(d) = range_draws(sh.ordinals, pass)
        .next()
        .and_then(|n| sh.detail.draws.get(n as usize))
    else {
        return false;
    };
    if !raster_and_targets_ok(d, slot, size, scale, required_mask) {
        return false;
    }
    let Some(fs_key) = d.program.fragment.as_deref() else {
        return false;
    };
    let Ok(fs) = sh.programs.stage(fs_key, false) else {
        return false;
    };
    if !fs.no_discard || !fs.colors.as_ref().is_some_and(|c| c.contains(&slot)) {
        return false;
    }
    let Ok(vs) = sh.programs.stage(&d.program.vertex, true) else {
        return false;
    };
    if vs.inputs.is_empty() {
        return draw_covers_target_mask(d, slot, size, scale, required_mask);
    }
    vs.pos_xy
        .is_some_and(|pxy| pos_xy_covers_draw(&sh.sh, d, pxy))
}

fn read_guest_checked(sh: &Shared<'_>, addr: u64, out: &mut [u8]) -> bool {
    let Ok(sz) = u32::try_from(out.len()) else {
        return false;
    };
    if sz == 0
        || sh.env.rename.is_gpu_written(addr, sz)
        || sh.env.rename.resolve(addr, sz).is_some()
    {
        return false;
    }
    sh.read_guest(addr, out)
}

pub(super) fn f16_to_f32(h: u16) -> Option<f32> {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp == 0x1f {
        return None;
    } else if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let norm_frac = (frac << shift) & 0x03ff;
            let norm_exp = 127 - 14 - shift;
            sign | (norm_exp << 23) | (norm_frac << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    Some(f32::from_bits(bits))
}

fn format_info(fmt: VertexFormat) -> Option<(usize, usize, bool)> {
    Some(match fmt {
        VertexFormat::Half => (1, 2, true),
        VertexFormat::Half2 => (2, 2, true),
        VertexFormat::Half3 => (3, 2, true),
        VertexFormat::Half4 => (4, 2, true),
        VertexFormat::Float => (1, 4, false),
        VertexFormat::Float2 => (2, 4, false),
        VertexFormat::Float3 => (3, 4, false),
        VertexFormat::Float4 => (4, 4, false),
        _ => return None,
    })
}

fn decode_vec4(raw: &[u8], comps: usize, half: bool) -> Option<[f32; 4]> {
    let mut out = [0.0, 0.0, 0.0, 1.0];
    for (i, dst) in out[..comps].iter_mut().enumerate() {
        let v = if half {
            let off = i * 2;
            f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]))?
        } else {
            let off = i * 4;
            let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            v.is_finite().then_some(v)?
        };
        *dst = v;
    }
    Some(out)
}

fn read_attr_vec4(sh: &Shared<'_>, d: &DrawDetail, loc: u32, v_idx: u64) -> Option<[f32; 4]> {
    let attr = d.attributes.iter().find(|a| a.location == loc)?;
    let stream = d
        .streams
        .iter()
        .find(|s| s.index == attr.stream && s.divisor == 0 && s.address != 0)?;
    let fmt = vertex_format(attr.format)?;
    let (comps, comp_bytes, half) = format_info(fmt)?;
    let byte_width = comps * comp_bytes;
    let rel = v_idx
        .checked_mul(u64::from(stream.stride))?
        .checked_add(u64::from(attr.offset))?;
    if stream.size != 0 && rel.checked_add(byte_width as u64)? > stream.size {
        return None;
    }
    let addr = stream.address.checked_add(rel)?;
    let mut buf = [0u8; 16];
    if !read_guest_checked(sh, addr, &mut buf[..byte_width]) {
        return None;
    }
    decode_vec4(&buf, comps, half)
}

fn read_indices(sh: &Shared<'_>, d: &DrawDetail) -> Option<Vec<u64>> {
    match (d.topology, d.args) {
        (
            4,
            DrawArgs::Arrays {
                first,
                count: c @ (3 | 6),
                instances: 1,
                ..
            },
        )
        | (
            5,
            DrawArgs::Arrays {
                first,
                count: c @ 4,
                instances: 1,
                ..
            },
        ) => Some((0..c).map(|i| u64::from(first) + u64::from(i)).collect()),
        (
            4,
            DrawArgs::Indexed {
                index_type,
                address,
                count: c @ (3 | 6),
                instances: 1,
                base_vertex,
                ..
            },
        )
        | (
            5,
            DrawArgs::Indexed {
                index_type,
                address,
                count: c @ 4,
                instances: 1,
                base_vertex,
                ..
            },
        ) => {
            let (elem, restart) = match index_type {
                0 => (1usize, u32::from(u8::MAX)),
                1 => (2, u32::from(u16::MAX)),
                2 => (4, u32::MAX),
                _ => return None,
            };
            let total = (c as usize) * elem;
            let mut raw = [0u8; 24];
            if !read_guest_checked(sh, address, &mut raw[..total]) {
                return None;
            }
            let mut out = Vec::with_capacity(c as usize);
            for chunk in raw[..total].chunks_exact(elem) {
                let idx = match elem {
                    1 => u32::from(chunk[0]),
                    2 => u32::from(u16::from_le_bytes([chunk[0], chunk[1]])),
                    _ => u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                };
                if idx == restart {
                    return None;
                }
                let v = i64::from(base_vertex).checked_add(i64::from(idx))?;
                out.push(u64::try_from(v).ok()?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn uniform_f32(sh: &Shared<'_>, d: &DrawDetail, [slot, vec, comp]: [u32; 3]) -> Option<f32> {
    let ubo = d
        .ubos
        .iter()
        .find(|u| u.stage == Stage::Vertex && u.slot == slot)?;
    let off = u64::from(vec)
        .checked_mul(16)?
        .checked_add(u64::from(comp) * 4)?;
    if off.checked_add(4)? > u64::from(ubo.size) {
        return None;
    }
    let bytes: [u8; 4] = if let Some(snap) = &ubo.snapshot {
        snap.get(off as usize..off as usize + 4)?.try_into().ok()?
    } else {
        let mut buf = [0u8; 4];
        if !read_guest_checked(sh, ubo.address.checked_add(off)?, &mut buf) {
            return None;
        }
        buf
    };
    let v = f32::from_le_bytes(bytes);
    v.is_finite().then_some(v)
}

fn pos_xy_covers_draw(sh: &Shared<'_>, d: &DrawDetail, pxy: PosXy) -> bool {
    let Some(indices) = read_indices(sh, d) else {
        return false;
    };
    let z_const = match pxy.z {
        PosZ::Const(z) => Some(z),
        PosZ::Uni(u) => {
            let Some(z) = uniform_f32(sh, d, u) else {
                return false;
            };
            Some(z)
        }
        PosZ::Attr(_, _) => None,
    };
    let z_min = if sh.pipelines.depth_zero_to_one() {
        0.0f32
    } else {
        -1.0f32
    };
    let check_z = |z: f32| d.raster.depth_clamp || (z.is_finite() && z >= z_min && z <= 1.0);
    if let Some(z) = z_const
        && !check_z(z)
    {
        return false;
    }
    let mut verts = Vec::with_capacity(indices.len());
    for &vi in &indices {
        let Some(pos) = read_attr_vec4(sh, d, pxy.attr, vi) else {
            return false;
        };
        let x = pos[0] * pxy.sx + pxy.ox;
        let y = pos[1] * pxy.sy + pxy.oy;
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        if let PosZ::Attr(loc, comp) = pxy.z {
            let z = if loc == pxy.attr {
                *pos.get(comp as usize).unwrap_or(&0.0)
            } else {
                let Some(zv) = read_attr_vec4(sh, d, loc, vi) else {
                    return false;
                };
                *zv.get(comp as usize).unwrap_or(&0.0)
            };
            if !check_z(z) {
                return false;
            }
        }
        verts.push([x, y]);
    }
    ndc_verts_cover_quad(
        &verts,
        d.topology,
        d.dynamic.viewport,
        d.raster.cull,
        d.raster.front_face,
    )
}

fn edge_cross(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn tri_covers_all_corners(a: [f32; 2], b: [f32; 2], c: [f32; 2], ndc_cross: f32) -> bool {
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    corners.iter().all(|&p| {
        edge_cross(a, b, p) * ndc_cross >= 0.0
            && edge_cross(b, c, p) * ndc_cross >= 0.0
            && edge_cross(c, a, p) * ndc_cross >= 0.0
    })
}

fn poly4_covers_all_corners(q: [[f32; 2]; 4]) -> bool {
    let s0 = edge_cross(q[0], q[1], q[2]);
    if !s0.is_finite() || s0 == 0.0 {
        return false;
    }
    for i in 1..4 {
        let s = edge_cross(q[i], q[(i + 1) % 4], q[(i + 2) % 4]);
        if !s.is_finite() || s * s0 <= 0.0 {
            return false;
        }
    }
    let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    corners
        .iter()
        .all(|&p| (0..4).all(|i| edge_cross(q[i], q[(i + 1) % 4], p) * s0 >= 0.0))
}

fn same_pt(a: [f32; 2], b: [f32; 2]) -> bool {
    a[0] == b[0] && a[1] == b[1]
}

pub(super) fn ndc_verts_cover_quad(
    verts: &[[f32; 2]],
    topology: u32,
    viewport: [f32; 4],
    cull: u32,
    front_face: u32,
) -> bool {
    let tri_indices: &[[usize; 3]] = match (topology, verts.len()) {
        (4, 3) => &[[0, 1, 2]],
        (4, 6) => &[[0, 1, 2], [3, 4, 5]],
        (5, 4) => &[[0, 1, 2], [2, 1, 3]],
        _ => return false,
    };
    let vp_area = viewport[2] * viewport[3];
    if !vp_area.is_finite() || vp_area == 0.0 {
        return false;
    }
    let mut visible = Vec::with_capacity(tri_indices.len());
    for &[i0, i1, i2] in tri_indices {
        let (a, b, c) = (verts[i0], verts[i1], verts[i2]);
        let ndc_cross = edge_cross(a, b, c);
        if !ndc_cross.is_finite() || ndc_cross == 0.0 {
            continue;
        }
        // Metal window coordinates increase right (+X) and down (-NDC Y when viewport.height > 0).
        let win_cross = -vp_area * ndc_cross;
        let is_cw = win_cross > 0.0;
        let is_front = if front_face == 0 { is_cw } else { !is_cw };
        let culled = (cull == 1 && is_front) || (cull == 2 && !is_front) || cull == 3;
        if culled {
            continue;
        }
        if tri_covers_all_corners(a, b, c, ndc_cross) {
            return true;
        }
        visible.push([a, b, c]);
    }
    if visible.len() != 2 {
        return false;
    }
    let (t0, t1) = (visible[0], visible[1]);
    let shared: Vec<usize> = (0..3)
        .filter(|&i| t1.iter().any(|&v| same_pt(t0[i], v)))
        .collect();
    if shared.len() != 2 {
        return false;
    }
    let Some(opp0) = (0..3).find(|i| !shared.contains(i)) else {
        return false;
    };
    let Some(opp1) = (0..3).find(|&i| !t0.iter().any(|&v| same_pt(t1[i], v))) else {
        return false;
    };
    let u = t0[shared[0]];
    let v = t0[shared[1]];
    let quad = [u, t0[opp0], v, t1[opp1]];
    poly4_covers_all_corners(quad)
}
