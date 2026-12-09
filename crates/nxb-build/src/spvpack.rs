//! Binary `shaders.spvpack` v1 encoder for Switch 2 (`--platform switch2`).
//!
//! Layout (little-endian, 4/8-byte aligned):
//! - 64-byte header (`SPVPACK\0`, version 1)
//! - Sorted 32-byte index table keyed by 8-byte Maxwell `ShaderKey` hash (stage byte at +8: 0 vertex, 1 fragment,
//!   2 compute, 3 geometry; the SPIR-V execution model says the same)
//! - 4-byte-aligned reflection records (32B header + padded entry point + bindings + push constants + stage I/O)
//!   A binding is 24 bytes: set (u32), binding (u32), kind (u8), writable (u8), separate sampler slot plus one
//!   (u16, 0 for none), count (u32), slot (i32, -1 for none; a separate texture is 128 + its index), byte size (u32)
//! - 4-byte-aligned SPIR-V word blobs (`0x07230203` magic)

use nxb_xlate::spirv::{DescriptorKind, Options, Reflection, ScalarType, Stage, Translated};

/// File magic for `shaders.spvpack`.
pub const MAGIC: &[u8; 8] = b"SPVPACK\0";
/// Binary format version.
pub const VERSION: u32 = 1;
/// Fixed file header size in bytes.
pub const HEADER_SIZE: usize = 64;
/// Fixed index entry size in bytes.
pub const INDEX_ENTRY_SIZE: usize = 32;
/// Fixed reflection header size in bytes.
pub const REFL_HEADER_SIZE: usize = 32;
/// SPIR-V magic word.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Encoded `shaders.spvpack` binary plus entry count after deduplication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedPack {
    /// Complete binary file contents.
    pub bytes: Vec<u8>,
    /// Number of unique shader entries written.
    pub entry_count: u32,
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn pad4(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

fn u16_len(n: usize, what: &str) -> Result<u16, String> {
    u16::try_from(n).map_err(|_| format!("spvpack: {what} count/length {n} exceeds u16"))
}

/// The stage byte of an index entry: 0 vertex, 1 fragment, 2 compute, 3 geometry.
fn stage_code(s: Stage) -> u8 {
    match s {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
        Stage::Geometry => 3,
    }
}

fn descriptor_kind_code(k: DescriptorKind) -> u8 {
    match k {
        DescriptorKind::UniformBuffer => 0,
        DescriptorKind::StorageBuffer => 1,
        DescriptorKind::SampledImage => 2,
        DescriptorKind::Sampler => 3,
        DescriptorKind::CombinedImageSampler => 4,
        DescriptorKind::StorageImage => 5,
    }
}

fn scalar_code(s: ScalarType) -> u8 {
    match s {
        ScalarType::Float32 => 0,
        ScalarType::Int32 => 1,
        ScalarType::Uint32 => 2,
        ScalarType::Bool => 3,
    }
}

fn normalize_builtin(name: &str) -> String {
    let trimmed = name
        .strip_prefix("gl_")
        .or_else(|| name.strip_prefix("GL_"))
        .unwrap_or(name);
    trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Bitmask for `builtin_in_mask` matching the OunceVK loader layout.
pub fn builtin_in_mask(names: &[String]) -> u32 {
    let mut mask = 0u32;
    for name in names {
        let bit = match normalize_builtin(name).as_str() {
            "vertexindex" | "vertexid" => Some(0),
            "instanceindex" | "instanceid" => Some(1),
            "position" | "fragcoord" => Some(2),
            "frontfacing" => Some(3),
            "pointcoord" => Some(4),
            "sampleid" => Some(5),
            "sampleposition" => Some(6),
            "localinvocationid" => Some(7),
            "globalinvocationid" => Some(8),
            "workgroupid" => Some(9),
            "numworkgroups" => Some(10),
            "localinvocationindex" => Some(11),
            "primitiveid" => Some(12),
            "layer" => Some(13),
            "subgroupinvocationid" | "subgrouplocalinvocationid" => Some(14),
            "subgroupsize" => Some(15),
            _ => None,
        };
        if let Some(b) = bit {
            mask |= 1u32 << b;
        }
    }
    mask
}

/// Bitmask for `builtin_out_mask` matching the OunceVK loader layout.
pub fn builtin_out_mask(names: &[String]) -> u32 {
    let mut mask = 0u32;
    for name in names {
        let bit = match normalize_builtin(name).as_str() {
            "position" => Some(0),
            "pointsize" => Some(1),
            "clipdistance" => Some(2),
            "culldistance" => Some(3),
            "fragdepth" => Some(4),
            "samplemask" => Some(5),
            "layer" => Some(6),
            "viewportindex" => Some(7),
            _ => None,
        };
        if let Some(b) = bit {
            mask |= 1u32 << b;
        }
    }
    mask
}

fn encode_reflection(entry_point: &str, r: &Reflection) -> Result<Vec<u8>, String> {
    let entry_bytes = entry_point.as_bytes();
    let entry_len = u16_len(entry_bytes.len(), "entry_point")?;
    let binding_count = u16_len(r.bindings.len(), "binding")?;
    let push_count = u16_len(r.push_constants.len(), "push_constant")?;
    let input_count = u16_len(r.inputs.len(), "input")?;
    let output_count = u16_len(r.outputs.len(), "output")?;
    let refl_flags: u16 = u16::from(r.uses_discard) | (u16::from(r.early_fragment_tests) << 1);
    let local = r.local_size.unwrap_or([0, 0, 0]);

    let mut out = Vec::with_capacity(
        REFL_HEADER_SIZE
            + entry_bytes.len()
            + 4
            + r.bindings.len() * 24
            + r.push_constants.len() * 8
            + (r.inputs.len() + r.outputs.len()) * 12,
    );
    for dim in local {
        push_u32(&mut out, dim);
    }
    push_u16(&mut out, entry_len);
    push_u16(&mut out, binding_count);
    push_u16(&mut out, push_count);
    push_u16(&mut out, input_count);
    push_u16(&mut out, output_count);
    push_u16(&mut out, refl_flags);
    push_u32(&mut out, builtin_in_mask(&r.builtin_inputs));
    push_u32(&mut out, builtin_out_mask(&r.builtin_outputs));
    debug_assert_eq!(out.len(), REFL_HEADER_SIZE);

    out.extend_from_slice(entry_bytes);
    pad4(&mut out);

    for b in &r.bindings {
        push_u32(&mut out, b.set);
        push_u32(&mut out, b.binding);
        out.push(descriptor_kind_code(b.kind));
        out.push(u8::from(b.writable));
        // The separate sampler's slot plus one; 0: the binding names none (every pack before the field).
        let sampler = b
            .sampler_slot
            .and_then(|s| u16::try_from(s + 1).ok())
            .unwrap_or(0);
        push_u16(&mut out, sampler);
        push_u32(&mut out, b.count);
        push_i32(&mut out, b.nvn_slot.unwrap_or(-1));
        push_u32(&mut out, b.size_bytes);
    }
    for pc in &r.push_constants {
        push_u32(&mut out, pc.offset);
        push_u32(&mut out, pc.size);
    }
    for io in r.inputs.iter().chain(&r.outputs) {
        push_u32(&mut out, io.location);
        push_u32(&mut out, io.component);
        out.push(scalar_code(io.ty.scalar));
        out.push(io.ty.components);
        push_u16(&mut out, 0);
    }
    pad4(&mut out);
    Ok(out)
}

/// Encodes translated SPIR-V shaders into a sorted, deduplicated `shaders.spvpack` v1 binary.
pub fn encode(shaders: &[Translated], opts: &Options) -> Result<EncodedPack, String> {
    let mut sorted: Vec<&Translated> = shaders.iter().collect();
    sorted.sort_by_key(|a| a.hash);
    sorted.dedup_by(|a, b| a.hash == b.hash);

    let entry_count = u32::try_from(sorted.len())
        .map_err(|_| format!("spvpack: entry count {} exceeds u32", sorted.len()))?;
    let index_offset = HEADER_SIZE as u64;
    let index_bytes_len = sorted.len() * INDEX_ENTRY_SIZE;
    let refl_offset = index_offset + index_bytes_len as u64;

    let mut index_blob = Vec::with_capacity(index_bytes_len);
    let mut refl_blob = Vec::new();
    let mut spv_blob = Vec::new();

    for t in &sorted {
        if t.words.is_empty() || t.words[0] != SPIRV_MAGIC {
            return Err(format!(
                "spvpack: shader {} does not start with SPIR-V magic 0x{SPIRV_MAGIC:08x}",
                t.key
            ));
        }
        let refl_rel = u32::try_from(refl_blob.len())
            .map_err(|_| "spvpack: reflection blob exceeds 4 GiB".to_string())?;
        let refl_rec = encode_reflection(&t.entry_point, &t.reflection)?;
        let refl_len = u32::try_from(refl_rec.len())
            .map_err(|_| "spvpack: reflection record exceeds u32".to_string())?;
        refl_blob.extend_from_slice(&refl_rec);

        let spv_rel = spv_blob.len() as u64;
        let spv_words = u32::try_from(t.words.len())
            .map_err(|_| format!("spvpack: shader {} word count exceeds u32", t.key))?;
        for w in &t.words {
            push_u32(&mut spv_blob, *w);
        }

        let entry_flags: u8 = u8::from(opts.flip_y)
            | (u8::from(opts.remap_ndc_z) << 1)
            | (u8::from(t.reflection.uses_discard) << 2)
            | (u8::from(t.reflection.early_fragment_tests) << 3);

        index_blob.extend_from_slice(&t.hash);
        index_blob.push(stage_code(t.stage));
        index_blob.push(entry_flags);
        push_u16(&mut index_blob, 0);
        push_u32(&mut index_blob, spv_words);
        push_u64(&mut index_blob, spv_rel);
        push_u32(&mut index_blob, refl_rel);
        push_u32(&mut index_blob, refl_len);
    }

    pad4(&mut refl_blob);
    let spv_offset = refl_offset + refl_blob.len() as u64;
    let total_size = spv_offset + spv_blob.len() as u64;

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(MAGIC);
    push_u32(&mut out, VERSION);
    push_u32(&mut out, 0); // flags
    push_u32(&mut out, entry_count);
    push_u32(&mut out, HEADER_SIZE as u32);
    push_u64(&mut out, index_offset);
    push_u64(&mut out, refl_offset);
    push_u64(&mut out, spv_offset);
    push_u64(&mut out, total_size);
    push_u64(&mut out, 0); // reserved
    debug_assert_eq!(out.len(), HEADER_SIZE);

    out.extend_from_slice(&index_blob);
    out.extend_from_slice(&refl_blob);
    out.extend_from_slice(&spv_blob);
    debug_assert_eq!(out.len() as u64, total_size);

    Ok(EncodedPack {
        bytes: out,
        entry_count,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use nxb_xlate::spirv::{DescriptorBinding, IoType, PushConstantRange, StageIo};

    fn r_u32(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }

    fn r_u64(b: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
    }

    fn r_u16(b: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
    }

    fn r_i32(b: &[u8], off: usize) -> i32 {
        i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }

    fn shader(hash: [u8; 8], stage: Stage, entry_point: &str, refl: Reflection) -> Translated {
        Translated {
            key: hash.iter().map(|b| format!("{b:02x}")).collect(),
            hash,
            stage,
            entry_point: entry_point.to_string(),
            words: vec![SPIRV_MAGIC, 0x0001_0200, 0, 1, 0],
            reflection: refl,
        }
    }

    #[test]
    fn encodes_sorted_deduped_aligned_spvpack_v1() {
        let s1 = shader(
            [0xff, 0, 0, 0, 0, 0, 0, 1],
            Stage::Fragment,
            "main",
            Reflection {
                bindings: vec![DescriptorBinding {
                    set: 0,
                    binding: 2,
                    kind: DescriptorKind::CombinedImageSampler,
                    count: 1,
                    nvn_slot: Some(131),
                    sampler_slot: Some(4),
                    writable: false,
                    size_bytes: 0,
                    name: "tex0".into(),
                }],
                push_constants: vec![PushConstantRange {
                    offset: 0,
                    size: 16,
                    name: "pc".into(),
                }],
                inputs: vec![StageIo {
                    location: 0,
                    component: 0,
                    ty: IoType {
                        scalar: ScalarType::Float32,
                        components: 4,
                    },
                    name: "v_uv".into(),
                }],
                outputs: vec![StageIo {
                    location: 0,
                    component: 0,
                    ty: IoType {
                        scalar: ScalarType::Float32,
                        components: 4,
                    },
                    name: "o_color".into(),
                }],
                local_size: None,
                uses_discard: true,
                early_fragment_tests: true,
                builtin_inputs: vec!["FragCoord".into(), "FrontFacing".into()],
                builtin_outputs: vec!["FragDepth".into()],
            },
        );
        let s0 = shader(
            [0x01, 0, 0, 0, 0, 0, 0, 2],
            Stage::Compute,
            "cs_main",
            Reflection {
                local_size: Some([8, 8, 1]),
                builtin_inputs: vec![
                    "GlobalInvocationId".into(),
                    "SubgroupLocalInvocationId".into(),
                ],
                bindings: vec![DescriptorBinding {
                    set: 0,
                    binding: 0,
                    kind: DescriptorKind::StorageBuffer,
                    count: 1,
                    nvn_slot: None,
                    sampler_slot: None,
                    writable: true,
                    size_bytes: 256,
                    name: "ssbo".into(),
                }],
                ..Default::default()
            },
        );
        let dup = shader(
            [0x01, 0, 0, 0, 0, 0, 0, 2],
            Stage::Compute,
            "cs_main",
            Reflection::default(),
        );

        let opts = Options::default();
        let pack = encode(&[s1, s0, dup], &opts).unwrap();
        assert_eq!(pack.entry_count, 2);
        let d = &pack.bytes;
        assert_eq!(&d[0..8], b"SPVPACK\0");
        assert_eq!(r_u32(d, 0x08), 1);
        assert_eq!(r_u32(d, 0x0c), 0);
        assert_eq!(r_u32(d, 0x10), 2);
        assert_eq!(r_u32(d, 0x14), 64);
        assert_eq!(r_u64(d, 0x18), 64);
        let refl_off = r_u64(d, 0x20) as usize;
        let spv_off = r_u64(d, 0x28) as usize;
        let total = r_u64(d, 0x30) as usize;
        assert_eq!(refl_off, 64 + 2 * 32);
        assert_eq!(spv_off % 4, 0);
        assert_eq!(total, d.len());
        assert_eq!(r_u64(d, 0x38), 0);

        // Index entry 0 is [0x01, ...] (sorted ascending)
        let e0 = &d[64..96];
        assert_eq!(&e0[0..8], &[0x01, 0, 0, 0, 0, 0, 0, 2]);
        assert_eq!(e0[8], 2); // Compute
        assert_eq!(e0[9], 0); // no flags
        assert_eq!(r_u32(e0, 0x0c), 5);
        let e0_spv = spv_off + r_u64(e0, 0x10) as usize;
        assert_eq!(r_u32(d, e0_spv), SPIRV_MAGIC);
        let e0_refl = refl_off + r_u32(e0, 0x18) as usize;
        assert_eq!(e0_refl % 4, 0);
        assert_eq!(r_u32(d, e0_refl), 8);
        assert_eq!(r_u32(d, e0_refl + 4), 8);
        assert_eq!(r_u32(d, e0_refl + 8), 1);
        assert_eq!(r_u16(d, e0_refl + 0x0c), 7); // "cs_main"
        assert_eq!(r_u16(d, e0_refl + 0x0e), 1); // 1 binding
        assert_eq!(r_u32(d, e0_refl + 0x18), (1 << 8) | (1 << 14));
        // "cs_main" + 1 pad byte = 8 bytes, then 1 binding
        let b0 = e0_refl + 32 + 8;
        assert_eq!(d[b0 + 8], 1); // StorageBuffer
        assert_eq!(d[b0 + 9], 1); // writable
        assert_eq!(r_u16(d, b0 + 0x0a), 0); // no separate sampler
        assert_eq!(r_i32(d, b0 + 0x10), -1); // nvn_slot None
        assert_eq!(r_u32(d, b0 + 0x14), 256);

        // Index entry 1 is [0xff, ...] (Fragment with discard + early_fragment_tests)
        let e1 = &d[96..128];
        assert_eq!(&e1[0..8], &[0xff, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(e1[8], 1); // Fragment
        assert_eq!(e1[9], (1 << 2) | (1 << 3));
        let e1_refl = refl_off + r_u32(e1, 0x18) as usize;
        assert_eq!(e1_refl % 4, 0);
        assert_eq!(r_u16(d, e1_refl + 0x16), 0b11); // uses_discard | early_fragment_tests
        assert_eq!(r_u32(d, e1_refl + 0x18), (1 << 2) | (1 << 3)); // FragCoord | FrontFacing
        assert_eq!(r_u32(d, e1_refl + 0x1c), 1 << 4); // FragDepth
        // "main" is 4 bytes, then 1 binding
        let b1 = e1_refl + 32 + 4;
        assert_eq!(d[b1 + 8], 4); // CombinedImageSampler
        assert_eq!(r_u16(d, b1 + 0x0a), 5); // separate sampler 4, plus one
        assert_eq!(r_i32(d, b1 + 0x10), 131); // separate texture 3
    }

    #[test]
    fn encodes_empty_pack_validly() {
        let pack = encode(&[], &Options::default()).unwrap();
        assert_eq!(pack.entry_count, 0);
        assert_eq!(pack.bytes.len(), 64);
        assert_eq!(&pack.bytes[0..8], b"SPVPACK\0");
        assert_eq!(r_u32(&pack.bytes, 0x10), 0);
        assert_eq!(r_u64(&pack.bytes, 0x30), 64);
    }

    #[test]
    fn rejects_invalid_spirv_magic() {
        let mut bad = shader([1; 8], Stage::Vertex, "main", Reflection::default());
        bad.words[0] = 0x1234_5678;
        assert!(encode(&[bad], &Options::default()).is_err());
    }

    #[test]
    fn binary_search_finds_entries_by_hash() {
        let hashes = [
            [0xaa, 0, 0, 0, 0, 0, 0, 1],
            [0x11, 0, 0, 0, 0, 0, 0, 2],
            [0x55, 0, 0, 0, 0, 0, 0, 3],
        ];
        let shaders: Vec<_> = hashes
            .into_iter()
            .map(|h| shader(h, Stage::Vertex, "main", Reflection::default()))
            .collect();
        let pack = encode(&shaders, &Options::default()).unwrap();
        let d = &pack.bytes;
        let count = r_u32(d, 0x10) as usize;
        let idx_off = r_u64(d, 0x18) as usize;
        let lookup = |needle: [u8; 8]| -> Option<usize> {
            let mut lo = 0;
            let mut hi = count;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let off = idx_off + mid * INDEX_ENTRY_SIZE;
                let h: [u8; 8] = d[off..off + 8].try_into().unwrap();
                match h.cmp(&needle) {
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                    std::cmp::Ordering::Equal => return Some(mid),
                }
            }
            None
        };
        assert_eq!(lookup([0x11, 0, 0, 0, 0, 0, 0, 2]), Some(0));
        assert_eq!(lookup([0x55, 0, 0, 0, 0, 0, 0, 3]), Some(1));
        assert_eq!(lookup([0xaa, 0, 0, 0, 0, 0, 0, 1]), Some(2));
        assert_eq!(lookup([0x77, 0, 0, 0, 0, 0, 0, 0]), None);
    }

    #[test]
    fn geometry_has_its_own_stage_code() {
        let codes: Vec<u8> = [
            Stage::Vertex,
            Stage::Fragment,
            Stage::Compute,
            Stage::Geometry,
        ]
        .into_iter()
        .map(stage_code)
        .collect();
        assert_eq!(codes, [0, 1, 2, 3]);
        let g = shader([7; 8], Stage::Geometry, "main", Reflection::default());
        let enc = encode(&[g], &Options::default()).unwrap();
        let index = r_u64(&enc.bytes, 24) as usize;
        assert_eq!(enc.bytes[index + 8], 3);
    }
}
