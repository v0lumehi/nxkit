//! agl's NDSR upscaler as a [`Replacement`].
//!
//! The network table, the fingerprint, the plan and the kernels live in `nxkit-ndsr`. This file says where the game
//! binds the weights and the pictures, and what makes one plan different from another: the network (its key), the input
//! and output sizes and the push words the kernel reads. The dynamic resolution changes the sizes every few frames, so
//! each size gets its own plan in the cache of [`crate::native`] and a size that comes back costs nothing.
//!
//! The run is one dispatch, the network. The three SMAA dispatches before it stay the game's own. The capture
//! (`NXKIT_DIAG=ndsr`) lists them so that `docs/design/ndsr-native.md` section 10 can be filled from one log. The numbers
//! come from `docs/design/ndsr-native.md` sections 4, 6 and 7.9. A wrong guess makes the run fall back to the game's
//! dispatch (`ndsr.fallback`), never a wrong picture. `NXKIT_NDSR=0` turns the network off, `NXKIT_NDSR_COMPARE=1` runs
//! both on a sampled frame and prints the largest difference per channel.

use std::hash::{BuildHasher, Hasher};

use nxkit_metal::Format;
use nxkit_ndsr::plan::{Binding, Buffer, GameResource, Plan, Source, Step};

use crate::detail::{FrameDetail, Stage};
use crate::fastmap::FastMap;
use crate::images::ImageUses;
use crate::native::{BlobSpec, Bound, Place, Replacement, ResourceSpec, Run, RunInfo, Shape};
use crate::snapshot::EncodeView;
use crate::textures::Use;
use nxkit_nvn::resource::TexId;

/// The upscaler of the SDK's NDSR library.
pub(crate) struct Ndsr;

/// Native-resolution SMAA+NDSR passthrough used when render scaling already produces full-resolution output.
pub(crate) struct NdsrScaled;

/// The network's colour input: `tex0`, sampled with the game's sampler.
const INPUT: GameResource = GameResource::Texture(0);
/// The push constants of the network (bank 24).
const PUSH: GameResource = GameResource::Push(0);
/// The upscaled picture: `img1`.
const OUTPUT: GameResource = GameResource::Output;

static SCALED_RESOURCES: [ResourceSpec; 3] = [
    ResourceSpec {
        resource: INPUT,
        place: Place::Texture {
            dispatch: SMAA_LEAD - 1,
            slot: 3,
        },
    },
    ResourceSpec {
        resource: OUTPUT,
        place: Place::Image {
            dispatch: SMAA_LEAD,
            slot: 1,
        },
    },
    ResourceSpec {
        resource: PUSH,
        place: Place::Push {
            dispatch: SMAA_LEAD,
        },
    },
];

static SCALED_SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;

struct ScaledCopyParams {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
};

kernel void ndsr_scaled_copy(
    constant ScaledCopyParams& p [[buffer(0)]],
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) {
        return;
    }
    dst.write(src.read(gid), gid);
}

kernel void ndsr_scaled_bilinear(
    constant ScaledCopyParams& p [[buffer(0)]],
    texture2d<float, access::sample> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_w || gid.y >= p.dst_h) {
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 full = float2(max(src.get_width(), 1u), max(src.get_height(), 1u));
    float2 active = float2(max(p.src_w, 1u), max(p.src_h, 1u));
    float2 lo = float2(0.5f);
    float2 hi = max(active - 0.5f, lo);
    float2 pos = ((float2(gid) + 0.5f) / float2(max(p.dst_w, 1u), max(p.dst_h, 1u))) * active;
    float2 tc1 = floor(pos - 0.5f) + 0.5f;
    float2 f = pos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5f));

    float2 tc0 = clamp(tc1 - 1.0f, lo, hi) / full;
    float2 tc3 = clamp(tc1 + 2.0f, lo, hi) / full;
    float2 tc12 = clamp(tc1 + offset12, lo, hi) / full;

    float w_t = w12.x * w0.y;
    float w_l = w0.x * w12.y;
    float w_c = w12.x * w12.y;
    float w_r = w3.x * w12.y;
    float w_b = w12.x * w3.y;
    float4 color = src.sample(s, float2(tc12.x, tc0.y), level(0.0f)) * w_t
                 + src.sample(s, float2(tc0.x, tc12.y), level(0.0f)) * w_l
                 + src.sample(s, float2(tc12.x, tc12.y), level(0.0f)) * w_c
                 + src.sample(s, float2(tc3.x, tc12.y), level(0.0f)) * w_r
                 + src.sample(s, float2(tc12.x, tc3.y), level(0.0f)) * w_b;
    color /= (w_t + w_l + w_c + w_r + w_b);
    color.rgb = max(color.rgb, 0.0f);
    color.a = clamp(color.a, 0.0f, 1.0f);
    dst.write(color, gid);
}
"#;

/// True when the scaled SMAA+NDSR 4K passthrough is allowed (`NXKIT_NDSR!=0` and `NXKIT_NDSR_SCALED!=0`).
pub(crate) fn scaled_enabled() -> bool {
    crate::native::enabled("ndsr") && crate::native::enabled("ndsr_scaled")
}

/// Identifies the NDSR output target (`t629`) so `prepare_textures_and_handles` can lift `FLAG_SHADER_IMG_WRITE`
/// and let it scale to 4K when `NdsrScaled` bypasses SMAA+NDSR.
pub(crate) fn scaled_bypass_output(
    view: &dyn EncodeView,
    detail: &FrameDetail,
    image_uses: &ImageUses,
    uses: &FastMap<TexId, Use>,
    scale: f32,
) -> Option<TexId> {
    if scale <= 1.0 || !scaled_enabled() || detail.dispatches.len() <= SMAA_LEAD {
        return None;
    }
    let keys: Vec<&str> = detail
        .dispatches
        .iter()
        .map(|d| d.program.as_str())
        .collect();
    let (ndsr_idx, net) = api::find(&keys)?;
    if ndsr_idx < SMAA_LEAD
        || !api::is_light(net)
        || !matches!(api::variant(net), Variant::B | Variant::C)
    {
        return None;
    }
    let in_bind = detail.dispatches[ndsr_idx - 1]
        .textures
        .iter()
        .find(|t| t.stage == Stage::Compute && t.slot == 3 && t.handle != 0)?;
    let (in_slot, _) = view.resolve(in_bind.handle).ok()?;
    let in_rec = view.record(in_slot.texture).ok()?;
    if in_rec.desc.width < 1024 || in_rec.desc.height < 576 {
        return None;
    }
    let pi = image_uses.per_dispatch.get(&(ndsr_idx as u32))?;
    if pi.conservative_writes || pi.writes.len() != 1 {
        return None;
    }
    let out_id = pi.writes[0];
    if image_uses
        .per_dispatch
        .iter()
        .any(|(&ord, p)| ord != ndsr_idx as u32 && p.writes.contains(&out_id))
    {
        return None;
    }
    if uses
        .get(&out_id)
        .is_some_and(|u| u.cpu_read || u.pin_native)
    {
        return None;
    }
    let out_rec = view.record(out_id).ok()?;
    if out_rec.desc.width < 1024 || out_rec.desc.height < 576 {
        return None;
    }
    Some(out_id)
}

fn scaled_dim(push: &[u8], w_word: usize, h_word: usize, b: &Bound) -> [u32; 2] {
    let gw = b.guest_width.max(1);
    let gh = b.guest_height.max(1);
    let (aw, ah) = match (
        word(push, w_word).and_then(|v| v.checked_add(1)),
        word(push, h_word).and_then(|v| v.checked_add(1)),
    ) {
        (Some(w), Some(h)) if w > 0 && h > 0 && w <= gw && h <= gh => (w, h),
        _ => (gw, gh),
    };
    let sw = if aw >= gw {
        b.width
    } else {
        ((aw as f32 / gw as f32) * b.width as f32)
            .round()
            .clamp(1.0, b.width as f32) as u32
    };
    let sh = if ah >= gh {
        b.height
    } else {
        ((ah as f32 / gh as f32) * b.height as f32)
            .round()
            .clamp(1.0, b.height as f32) as u32
    };
    [sw.max(1), sh.max(1)]
}

fn scaled_dims_of(info: &RunInfo<'_>) -> Result<([u32; 2], [u32; 2]), String> {
    if info.scale <= 1.0 {
        return Err("render scale is not > 1.0".into());
    }
    let Some(ndsr_key) = info.keys.get(SMAA_LEAD).copied() else {
        return Err("missing NDSR anchor dispatch".into());
    };
    let Some((_, net)) = api::find(&[ndsr_key]) else {
        return Err(format!("key {ndsr_key:?} is not an NDSR network"));
    };
    if !api::is_light(net) || !matches!(api::variant(net), Variant::B | Variant::C) {
        return Err(format!("{} is not a supported vr_light B/C network", api::key(net)));
    }
    let (input, output) = pictures(info).ok_or("SMAA input or NDSR output is not bound")?;
    if !input.scaled || !output.scaled {
        return Err(format!(
            "textures must both be scaled (input={}, output={})",
            input.scaled, output.scaled
        ));
    }
    if !LIGHT_INPUT_FORMATS.contains(&input.format) && input.format != Format::Rgba8Unorm {
        return Err(format!("unsupported SMAA input format {:?}", input.format));
    }
    let variant = api::variant(net);
    if !variant.output_formats(true).contains(&output.format) {
        return Err(format!(
            "{}: output format {:?} is not supported by variant {variant:?}",
            api::key(net),
            output.format
        ));
    }
    let push = info
        .pushes
        .get(SMAA_LEAD)
        .copied()
        .flatten()
        .unwrap_or(&[]);
    Ok((
        scaled_dim(push, 2, 3, input),
        scaled_dim(push, 6, 7, output),
    ))
}

impl Replacement for NdsrScaled {
    fn name(&self) -> &'static str {
        "ndsr_scaled"
    }

    fn find(&self, keys: &[&str]) -> Option<Run> {
        let (idx, _) = api::find(keys)?;
        (idx >= SMAA_LEAD).then_some(Run {
            start: idx - SMAA_LEAD,
            len: SMAA_LEAD + 1,
        })
    }

    fn find_in(&self, keys: &[&str], scale: f32) -> Option<Run> {
        (scale > 1.0 && scaled_enabled()).then(|| self.find(keys)).flatten()
    }

    fn allow_scaled(&self) -> bool {
        true
    }

    fn allow_buffer_copy(&self) -> bool {
        true
    }

    fn blobs(&self) -> &'static [BlobSpec] {
        &[]
    }

    fn accepts(&self, blobs: &[&[u8]]) -> bool {
        blobs.is_empty()
    }

    fn plan(&self, _blobs: &[&[u8]]) -> Result<Plan, String> {
        Err("ndsr_scaled follows texture dimensions: plan_in".into())
    }

    fn source(&self) -> &'static str {
        SCALED_SOURCE
    }

    fn resources(&self) -> &'static [ResourceSpec] {
        &SCALED_RESOURCES
    }

    fn shape(&self, info: &RunInfo<'_>) -> Shape {
        match scaled_dims_of(info) {
            Ok((src, dst)) => {
                let (input, output) = pictures(info).expect("validated above");
                Shape {
                    blobs: &[],
                    tag: vec![
                        src[0],
                        src[1],
                        dst[0],
                        dst[1],
                        input.width,
                        input.height,
                        output.width,
                        output.height,
                    ],
                    refusal: None,
                }
            }
            Err(why) => Shape {
                blobs: &[],
                tag: Vec::new(),
                refusal: Some(why),
            },
        }
    }

    fn accepts_in(&self, blobs: &[&[u8]], shape: &Shape, _info: &RunInfo<'_>) -> bool {
        blobs.is_empty() && shape.refusal.is_none()
    }

    fn plan_in(&self, blobs: &[&[u8]], _shape: &Shape, info: &RunInfo<'_>) -> Result<Plan, String> {
        if !blobs.is_empty() {
            return Err("ndsr_scaled expects no weight blobs".into());
        }
        let ([src_w, src_h], [dst_w, dst_h]) = scaled_dims_of(info)?;
        let kernel = if src_w == dst_w && src_h == dst_h {
            "ndsr_scaled_copy"
        } else {
            "ndsr_scaled_bilinear"
        };
        let params: Vec<u8> = [src_w, src_h, dst_w, dst_h]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        Ok(Plan {
            buffers: vec![Buffer {
                name: "params",
                bytes: 16,
                init: Some(params),
            }],
            steps: vec![Step {
                kernel,
                groups: [dst_w.div_ceil(16), dst_h.div_ceil(16), 1],
                threads: [16, 16, 1],
                threadgroup_bytes: 0,
                buffers: vec![Binding {
                    index: 0,
                    source: Source::Buffer(0),
                    writes: false,
                }],
                textures: vec![
                    Binding {
                        index: 0,
                        source: Source::Game(INPUT),
                        writes: false,
                    },
                    Binding {
                        index: 1,
                        source: Source::Game(OUTPUT),
                        writes: true,
                    },
                ],
            }],
        })
    }
}

/// The SMAA dispatches in front of the network that the capture lists: edges, blending weights, neighbourhood blending.
const SMAA_LEAD: usize = 3;

/// The weights are ssbo 2 of the network dispatch. Five layers' worth of blocks is 0x3000 bytes, the 4/3 networks have
/// three blocks (0x1800).
const FULL_BLOB: u64 = 0x3000;
const SMALL_BLOB: u64 = 0x1800;

static BLOBS_FULL: [BlobSpec; 1] = [BlobSpec {
    dispatch: 0,
    slot: 2,
    offset: 0,
    len: FULL_BLOB,
}];
static BLOBS_SMALL: [BlobSpec; 1] = [BlobSpec {
    dispatch: 0,
    slot: 2,
    offset: 0,
    len: SMALL_BLOB,
}];

static RESOURCES: [ResourceSpec; 3] = [
    ResourceSpec {
        resource: INPUT,
        place: Place::Texture {
            dispatch: 0,
            slot: 0,
        },
    },
    ResourceSpec {
        resource: OUTPUT,
        place: Place::Image {
            dispatch: 0,
            slot: 1,
        },
    },
    ResourceSpec {
        resource: PUSH,
        place: Place::Push { dispatch: 0 },
    },
];

/// The output encodings of `ndsr-native.md` section 7.7.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    /// sRGB-encoded 8-bit.
    A,
    /// Linear 10-bit.
    B,
    /// Linear R11G11B10F.
    C,
}

impl Variant {
    /// The formats of `img1` that this variant writes. The backing may be the sRGB twin of the plain format. The
    /// vr_light programs B and C write linear values without a dither (section 15.4), so any float or 10-bit image.
    fn output_formats(self, light: bool) -> &'static [Format] {
        match self {
            Self::B | Self::C if light => &[
                Format::Rg11B10Float,
                Format::Rgb10A2Unorm,
                Format::Rgba16Float,
            ],
            Self::A => &[
                Format::Rgba8Unorm,
                Format::Rgba8UnormSrgb,
                Format::Bgra8Unorm,
                Format::Bgra8UnormSrgb,
            ],
            Self::B => &[Format::Rgb10A2Unorm],
            Self::C => &[Format::Rg11B10Float],
        }
    }
}

/// The formats of `tex0`: the float4 that neighbourhood blending `92918e9b` writes.
const INPUT_FORMATS: [Format; 2] = [Format::Rgba16Float, Format::Rgba32Float];
/// The formats of `tex0` for the vr_light networks: the sqrt RGB of `a335c1db` (RGB9E5, as Ocarina of Time binds it) or
/// of `1fdc8517` (a float4).
const LIGHT_INPUT_FORMATS: [Format; 4] = [
    Format::Rgb9E5Float,
    Format::Rg11B10Float,
    Format::Rgba16Float,
    Format::Rgba32Float,
];

impl Replacement for Ndsr {
    fn name(&self) -> &'static str {
        "ndsr"
    }

    fn find(&self, keys: &[&str]) -> Option<Run> {
        api::find(keys).map(|(start, _)| Run { start, len: 1 })
    }

    fn blobs(&self) -> &'static [BlobSpec] {
        &BLOBS_FULL
    }

    fn accepts(&self, _blobs: &[&[u8]]) -> bool {
        false
    }

    fn plan(&self, _blobs: &[&[u8]]) -> Result<Plan, String> {
        Err("the plan follows the picture sizes: plan_in".into())
    }

    fn source(&self) -> &'static str {
        api::source()
    }

    fn resources(&self) -> &'static [ResourceSpec] {
        &RESOURCES
    }

    fn lead(&self) -> usize {
        SMAA_LEAD
    }

    fn shape(&self, info: &RunInfo<'_>) -> Shape {
        shape_of(info)
    }

    fn accepts_in(&self, blobs: &[&[u8]], _shape: &Shape, info: &RunInfo<'_>) -> bool {
        match (api::find(&info.keys), blobs) {
            (Some((_, net)), [blob]) => api::weights_ok(net, blob),
            _ => false,
        }
    }

    fn plan_in(&self, blobs: &[&[u8]], _shape: &Shape, info: &RunInfo<'_>) -> Result<Plan, String> {
        let (_, net) = api::find(&info.keys).ok_or("the key is no network of the table")?;
        let [blob] = blobs else {
            return Err("the network needs one weight blob".into());
        };
        let (input, output) = pictures(info).ok_or("tex0 or img1 is not bound")?;
        let push = info
            .pushes
            .first()
            .copied()
            .flatten()
            .ok_or("the network dispatch pushed no constants")?;
        let (size_in, size_out) = plan_sizes(push, input, output);
        api::plan(net, blob, size_in, size_out, push)
    }
}

/// `tex0` and `img1` of the run.
fn pictures<'a>(info: &'a RunInfo<'_>) -> Option<(&'a Bound, &'a Bound)> {
    Some((info.bound(INPUT)?, info.bound(OUTPUT)?))
}

/// The word `i` of the push constants.
fn word(push: &[u8], i: usize) -> Option<u32> {
    let b: [u8; 4] = push.get(i * 4..i * 4 + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(b))
}

/// The input and output sizes the plan is made for. The push words say them (`ndsr-native.md` section 7.9: words 2 and 3
/// are `W_in - 1` and `H_in - 1`, words 6 and 7 are `W_out - 1` and `H_out - 1`), because the game may render into a
/// part of a larger target. When the words are missing or do not fit inside the pictures, the pictures' sizes stand.
fn plan_sizes(push: &[u8], input: &Bound, output: &Bound) -> ([u32; 2], [u32; 2]) {
    let from_push = |a: usize, b: usize, max: [u32; 2]| {
        let (w, h) = (
            word(push, a)?.checked_add(1)?,
            word(push, b)?.checked_add(1)?,
        );
        (w <= max[0] && h <= max[1]).then_some([w, h])
    };
    let (pi, po) = ([input.width, input.height], [output.width, output.height]);
    (
        from_push(2, 3, pi).unwrap_or(pi),
        from_push(6, 7, po).unwrap_or(po),
    )
}

/// The push words that change the kernel's result: the sizes, offsets and reciprocals (2 to 9), the unsharp strength
/// and the dither switch (18, 19). For vr_light, they are the tile, its mapping, the output size and the strength (18
/// to 28, section 15.4). The others are not read (section 7.9). A word that moves every frame would make a plan every
/// frame.
fn push_tag(push: &[u8], light: bool) -> u64 {
    let mut h = foldhash::fast::FixedState::with_seed(0).build_hasher();
    for i in (2..10).chain(18..if light { 29 } else { 20 }) {
        h.write_u32(word(push, i).unwrap_or(u32::MAX));
    }
    h.finish()
}

fn hash_str(s: &str) -> u64 {
    let mut h = foldhash::fast::FixedState::with_seed(0).build_hasher();
    h.write(s.as_bytes());
    h.finish()
}

fn halves(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

/// What the run is: its weights, its tag and a reason to refuse it.
fn shape_of(info: &RunInfo<'_>) -> Shape {
    let refused = |blobs, tag, why: String| Shape {
        blobs,
        tag,
        refusal: Some(why),
    };
    let Some((_, net)) = api::find(&info.keys) else {
        return refused(
            &BLOBS_FULL,
            Vec::new(),
            format!("the key {:?} is no network of the table", info.keys),
        );
    };
    let blobs: &'static [BlobSpec] = match api::blob_len(net) as u64 {
        FULL_BLOB => &BLOBS_FULL,
        SMALL_BLOB => &BLOBS_SMALL,
        n => {
            return refused(
                &BLOBS_FULL,
                Vec::new(),
                format!("{}: weights of {n:#x} bytes", api::key(net)),
            );
        }
    };
    let mut tag = halves(hash_str(api::key(net))).to_vec();
    let Some((input, output)) = pictures(info) else {
        return refused(blobs, tag, "tex0 or img1 is not bound".into());
    };
    let Some(push) = info.pushes.first().copied().flatten() else {
        return refused(
            blobs,
            tag,
            "the network dispatch pushed no constants".into(),
        );
    };
    let (size_in, size_out) = plan_sizes(push, input, output);
    tag.extend([size_in[0], size_in[1], size_out[0], size_out[1]]);
    let light = api::is_light(net);
    tag.extend(halves(push_tag(push, light)));
    let variant = api::variant(net);
    let inputs: &[Format] = if light {
        &LIGHT_INPUT_FORMATS
    } else {
        &INPUT_FORMATS
    };
    let refusal = if let Some(why) = api::unsupported(net) {
        Some(why)
    } else if !inputs.contains(&input.format) {
        Some(format!(
            "tex0 has format {:?}, not one of {inputs:?}",
            input.format
        ))
    } else if !variant.output_formats(light).contains(&output.format) {
        Some(format!(
            "{}: img1 has format {:?}, variant {variant:?} writes {:?}",
            api::key(net),
            output.format,
            variant.output_formats(light)
        ))
    } else {
        None
    };
    Shape {
        blobs,
        tag,
        refusal,
    }
}

/// The surface of `nxkit-ndsr` this file codes against. A rename there changes this module and nothing else.
mod api {
    use super::Variant;
    use nxkit_ndsr::net::{Net, Pack};
    use nxkit_ndsr::plan::Plan;
    use nxkit_ndsr::{fingerprint, kernels, msl, net};

    pub(super) fn find(keys: &[&str]) -> Option<(usize, &'static Net)> {
        fingerprint::find(keys)
    }

    pub(super) fn weights_ok(net: &Net, blob: &[u8]) -> bool {
        fingerprint::weights_ok(net, blob)
    }

    pub(super) fn plan(
        net: &Net,
        blob: &[u8],
        size_in: [u32; 2],
        size_out: [u32; 2],
        push: &[u8],
    ) -> Result<Plan, String> {
        kernels::plan(net, blob, size_in, size_out, push)
    }

    pub(super) fn source() -> &'static str {
        msl::SOURCE
    }

    pub(super) fn key(net: &Net) -> &'static str {
        net.key
    }

    pub(super) fn blob_len(net: &Net) -> usize {
        net.blob().len as usize
    }

    /// Why the network is not run natively, if it is not: the vr programs and the vr_light programs that have a
    /// kernel run, agl_ndsr does not.
    pub(super) fn unsupported(net: &Net) -> Option<String> {
        let runs = match net.pack {
            Pack::Vr => true,
            Pack::VrLight => kernels::light::find(net).is_some(),
            Pack::Agl => false,
        };
        (!runs).then(|| {
            format!(
                "{}: the {} pack is not run natively yet",
                net.key,
                net.pack.name()
            )
        })
    }

    /// The program is of the vr_light pack.
    pub(super) fn is_light(net: &Net) -> bool {
        net.pack == Pack::VrLight
    }

    pub(super) fn variant(net: &Net) -> Variant {
        match net.variant {
            net::Variant::A => Variant::A,
            net::Variant::B => Variant::B,
            net::Variant::C => Variant::C,
        }
    }
}

#[cfg(test)]
mod tests;
