use std::hash::{BuildHasher, Hasher};

use super::{
    BLOBS_FULL, BLOBS_SMALL, FULL_BLOB, INPUT_FORMATS, LIGHT_INPUT_FORMATS, SMALL_BLOB, pictures,
    word,
};
use crate::native::RunInfo;
use crate::native::{BlobSpec, Bound, Shape};

/// The input and output sizes the plan is made for. The push words say them (`ndsr-native.md` section 7.9: words 2 and 3
/// are `W_in - 1` and `H_in - 1`, words 6 and 7 are `W_out - 1` and `H_out - 1`), because the game may render into a
/// part of a larger target. When the words are missing or do not fit inside the pictures, the pictures' sizes stand.
pub(super) fn plan_sizes(push: &[u8], input: &Bound, output: &Bound) -> ([u32; 2], [u32; 2]) {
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
pub(super) fn push_tag(push: &[u8], light: bool) -> u64 {
    let mut h = foldhash::fast::FixedState::with_seed(0).build_hasher();
    for i in (2..10).chain(18..if light { 29 } else { 20 }) {
        h.write_u32(word(push, i).unwrap_or(u32::MAX));
    }
    h.finish()
}

pub(super) fn hash_str(s: &str) -> u64 {
    let mut h = foldhash::fast::FixedState::with_seed(0).build_hasher();
    h.write(s.as_bytes());
    h.finish()
}

pub(super) fn halves(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

/// What the run is: its weights, its tag and a reason to refuse it.
pub(super) fn shape_of(info: &RunInfo<'_>) -> Shape {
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
    let inputs: &[nxkit_metal::Format] = if light {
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
pub(super) mod api {
    use super::super::Variant;
    use nxkit_ndsr::net::{Net, Pack};
    use nxkit_ndsr::plan::Plan;
    use nxkit_ndsr::{fingerprint, kernels, msl, net};

    pub(in super::super) fn find(keys: &[&str]) -> Option<(usize, &'static Net)> {
        fingerprint::find(keys)
    }

    pub(in super::super) fn weights_ok(net: &Net, blob: &[u8]) -> bool {
        fingerprint::weights_ok(net, blob)
    }

    pub(in super::super) fn plan(
        net: &Net,
        blob: &[u8],
        size_in: [u32; 2],
        size_out: [u32; 2],
        push: &[u8],
    ) -> Result<Plan, String> {
        kernels::plan(net, blob, size_in, size_out, push)
    }

    pub(in super::super) fn source() -> &'static str {
        msl::SOURCE
    }

    pub(in super::super) fn key(net: &Net) -> &'static str {
        net.key
    }

    pub(in super::super) fn blob_len(net: &Net) -> usize {
        net.blob().len as usize
    }

    /// Why the network is not run natively, if it is not: the vr programs and the vr_light programs that have a
    /// kernel run, agl_ndsr does not.
    pub(in super::super) fn unsupported(net: &Net) -> Option<String> {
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
    pub(in super::super) fn is_light(net: &Net) -> bool {
        net.pack == Pack::VrLight
    }

    pub(in super::super) fn variant(net: &Net) -> Variant {
        match net.variant {
            net::Variant::A => Variant::A,
            net::Variant::B => Variant::B,
            net::Variant::C => Variant::C,
        }
    }
}
