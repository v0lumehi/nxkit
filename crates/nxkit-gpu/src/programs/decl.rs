//! What a translated shader declares for a texture or image member: its texture type and its image access.

use std::path::Path;

use super::{Bind, BindKind, ImgAccess, ImgDecl};
use crate::json::Json;

/// Stage binding bitmask constants for [`super::StageProgram::bind_mask`].
pub(crate) const BIT_UBO: u8 = 1 << 0;
pub(crate) const BIT_TEX: u8 = 1 << 1;
pub(crate) const BIT_IMG: u8 = 1 << 2;
pub(crate) const BIT_SAMP: u8 = 1 << 3;
pub(crate) const BIT_SBUF: u8 = 1 << 4;
pub(crate) const BIT_DRVCB: u8 = 1 << 5;

/// Computes which stage binding families `binds` actually declares.
pub(super) fn bind_mask(binds: &[Bind]) -> u8 {
    let mut m = 0u8;
    for b in binds {
        match b.kind {
            BindKind::Cbuf | BindKind::UboPtr => m |= BIT_UBO,
            BindKind::Tex => {
                m |= BIT_TEX
                    | if b.img.is_some_and(|i| i.buffer) {
                        BIT_IMG
                    } else {
                        0
                    }
            }
            BindKind::Samp => m |= BIT_SAMP | BIT_TEX,
            BindKind::SampTex => m |= BIT_TEX,
            BindKind::Img | BindKind::ImgWords => m |= BIT_IMG,
            BindKind::Sbuf => m |= BIT_SBUF,
            BindKind::DrvCb => m |= BIT_DRVCB | BIT_UBO | BIT_TEX | BIT_SBUF,
            _ => {}
        }
    }
    m
}

/// Reads the access and the texel type from an MSL type such as `texture2d<uint, access::read_write>`.
pub(super) fn declared_img(msl_type: &str, atomic: bool) -> ImgDecl {
    let args = msl_type.split_once('<').map_or("", |(_, r)| r);
    let access = if args.contains("access::read_write") {
        ImgAccess::ReadWrite
    } else if args.contains("access::write") {
        ImgAccess::Write
    } else {
        ImgAccess::Read
    };
    let signed = args.trim_start().starts_with("int") || args.trim_start().starts_with("short");
    let buffer = msl_type.starts_with("texture_buffer");
    let float = ["float", "half"]
        .iter()
        .any(|t| args.trim_start().starts_with(t));
    ImgDecl {
        access,
        atomic,
        signed,
        buffer,
        float,
    }
}

/// The texture type of an MSL argument type such as `texture2d_array<float>`.
pub(super) fn declared_dim(msl_type: &str) -> Option<nxkit_metal::TextureKind> {
    use nxkit_metal::TextureKind as K;
    let base = msl_type.split('<').next()?.trim();
    Some(match base {
        "texture2d" | "depth2d" | "texture1d" | "texture2d_ms" => K::D2,
        "texture2d_array" | "depth2d_array" | "texture1d_array" | "texture2d_ms_array" => {
            K::D2Array
        }
        "texturecube" | "depthcube" => K::Cube,
        "texturecube_array" | "depthcube_array" => K::CubeArray,
        "texture3d" => K::D3,
        // An image only: a texture buffer over the guest bytes (`ImgDecl::buffer`).
        "texture_buffer" => K::D2,
        _ => return None,
    })
}

/// True when a shader has any binding that can write buffer, raw-gmem, or geometry memory (non-buffer storage
/// image writes are tracked per-texture by `barriers.rs` + `pass_images`).
pub(super) fn writes_memory(binds: &[Bind]) -> bool {
    binds.iter().any(|b| match b.kind {
        BindKind::Sbuf => b.rw,
        BindKind::GmemLog | BindKind::Geometry => true,
        BindKind::Img => b.img.is_some_and(|i| i.buffer && i.writes()),
        _ => false,
    })
}

/// Encodes an ASCII byte slice into an LLVM bitcode VBR6 LSB-first bit pattern (for bytes in `32..127`).
const fn encode_vbr6(s: &[u8]) -> (u128, u32) {
    let mut pattern = 0u128;
    let mut bit = 0u32;
    let mut i = 0;
    while i < s.len() {
        let mut v = s[i];
        while v >= 32 {
            pattern |= (((v & 31) | 32) as u128) << bit;
            bit += 6;
            v >>= 5;
        }
        pattern |= (v as u128) << bit;
        bit += 6;
        i += 1;
    }
    (pattern, bit)
}

const AIR_DEPTH_VBR6: (u128, u32) = encode_vbr6(b"air.depth");

/// True when a `.metallib` file is missing/invalid or references `air.depth` (either raw ASCII in legacy
/// `STRTAB_BLOCK` or VBR6-encoded inside compressed LLVM bitcode metadata).
fn metallib_writes_depth(bytes: &[u8]) -> bool {
    if !bytes.starts_with(b"MTLB") {
        return true;
    }
    if bytes.windows(9).any(|w| w == b"air.depth") {
        return true;
    }
    let (pattern, bits) = AIR_DEPTH_VBR6;
    let min_bytes = (bits as usize).div_ceil(8);
    if bytes.len() < min_bytes {
        return false;
    }
    let mask = (1u128 << bits) - 1;
    for i in 0..=bytes.len() - min_bytes {
        let mut buf = [0u8; 16];
        let end = (i + 16).min(bytes.len());
        buf[..end - i].copy_from_slice(&bytes[i..end]);
        let word = u128::from_le_bytes(buf);
        let mut shift = 0u32;
        while shift < 8 {
            if ((word >> shift) & mask) == pattern {
                return true;
            }
            shift += 1;
        }
    }
    false
}

/// Byte offset of the indirect compute dispatch size words (`DRV_DISPATCH`) in the driver constant block.
pub(crate) const DRV_DISPATCH: usize = 0x200;

/// True when the shader JSON reads `DRV_DISPATCH` (`0x200` on driver banks 0 or 2), or cannot prove it safe to skip
/// (`drv_reads` missing, malformed, missing an entry for a bound bank 0/2, or dynamic on bank 0/2).
pub(super) fn reads_drv_dispatch(json: &Json, binds: &[Bind]) -> bool {
    let mut bound = [false; 2];
    for b in binds {
        if b.kind == BindKind::DrvCb {
            match b.bank {
                0 => bound[0] = true,
                2 => bound[1] = true,
                _ => {}
            }
        }
    }
    if !bound[0] && !bound[1] {
        return false;
    }
    let Some(drv_reads @ Json::Obj(_)) = json.get("drv_reads") else {
        return true;
    };
    let offset = DRV_DISPATCH as i64;
    for (idx, bank) in ["0", "2"].into_iter().enumerate() {
        if !bound[idx] {
            continue;
        }
        let Some(entry) = drv_reads.get(bank) else {
            return true;
        };
        if entry.get("dynamic").and_then(Json::as_bool) != Some(false) {
            return true;
        }
        let offsets = entry.get("vec4_offsets").map(Json::as_arr).unwrap_or(&[]);
        if offsets.iter().any(|v| v.as_i64() == Some(offset)) {
            return true;
        }
    }
    false
}

/// True when a fragment shader JSON proves it never discards fragments and never writes a sample mask.
pub(super) fn no_discard_or_mask(json: &Json) -> bool {
    if json.get("stage").and_then(Json::as_str) != Some("ps") {
        return false;
    }
    let Some(raster) = json.get("raster") else {
        return false;
    };
    raster.get("discard").and_then(Json::as_i64) == Some(0)
        && raster.get("sample_mask").and_then(Json::as_i64) == Some(0)
}

/// True when a fragment shader has no discard, no sample mask, no depth output, and no memory/resource side effects,
/// so draws into a depth/stencil-only pass (zero color targets) can strip the fragment stage cleanly.
pub(super) fn is_depth_only_noop(dir: &Path, key: &str, json: &Json, binds: &[Bind]) -> bool {
    if !no_discard_or_mask(json) {
        return false;
    }
    let Some(raster) = json.get("raster") else {
        return false;
    };
    let has_side_effects = binds.iter().any(|b| match b.kind {
        BindKind::Sbuf => b.rw,
        BindKind::Img => b.img.is_some_and(|i| i.writes()),
        BindKind::GmemLog | BindKind::TexPool | BindKind::Geometry => true,
        _ => false,
    });
    if has_side_effects {
        return false;
    }
    if let Some(depth) = raster.get("depth").and_then(Json::as_i64) {
        return depth == 0;
    }
    if let Ok(metal) = std::fs::read_to_string(dir.join(format!("{key}_b.metal"))) {
        return !metal.contains("[[depth(");
    }
    std::fs::read(dir.join(format!("{key}_b.metallib")))
        .is_ok_and(|bytes| !metallib_writes_depth(&bytes))
}

/// Pre-compiled `_bk.metallib` compute variant of a vertex or fragment shader for `kpass`.
#[derive(Clone)]
pub(crate) struct KpassProgram {
    /// The `_bk` Metal library.
    pub(crate) lib: nxkit_metal::ShaderLibrary,
    /// Compute kernel entry point (`main0_kp`).
    pub(crate) entry: String,
    /// For VS: bitmask of written `loc0..31`. For FS: number of colour targets (`1..=4`).
    pub(crate) info: u32,
    /// For VS: true when the kernel reads vertex attributes via `dm_vlayout` at `pull::SLOT`.
    pub(crate) pull: bool,
}

/// True when `_b.json` marks the shader as specializing `dm_gmem_flat` (`function_constant(240)`).
pub(super) fn gmem_flat_fc(json: &Json) -> bool {
    json.get("gmem_flat_fc")
        .and_then(Json::as_bool)
        .unwrap_or(false)
}

/// True when `_b.json` marks the shader as specializing `dm_pool_nomark` (`function_constant(241)`).
pub(super) fn pool_nomark_fc(json: &Json) -> bool {
    json.get("pool_nomark_fc")
        .and_then(Json::as_bool)
        .unwrap_or(false)
}

/// True when `_b.json` marks the shader as specializing `dm_no_border` (`function_constant(242)`).
pub(super) fn no_border_fc(json: &Json) -> bool {
    json.get("no_border_fc")
        .and_then(Json::as_bool)
        .unwrap_or(false)
}

/// True when `_b.json` marks the shader as specializing `dm_no_bz` (`function_constant(243)`).
pub(super) fn no_bz_fc(json: &Json) -> bool {
    json.get("no_bz_fc")
        .and_then(Json::as_bool)
        .unwrap_or(false)
}

/// Parses `"threadgroup_size"` from `_b.json`, clamping each axis to at least 1.
pub(super) fn threadgroup_size(json: &Json) -> [u32; 3] {
    let mut out = [1u32; 3];
    for (i, v) in json
        .get("threadgroup_size")
        .map(Json::as_arr)
        .unwrap_or(&[])
        .iter()
        .take(3)
        .enumerate()
    {
        out[i] = v
            .as_i64()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(1)
            .max(1);
    }
    out
}

/// Parses `"fill_grid_x"` from `_b.json`, defaulting to `1`.
pub(super) fn fill_grid_x(json: &Json) -> u32 {
    json.get("fill_grid_x")
        .and_then(Json::as_i64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(1)
        .max(1)
}

/// Loads `<key>_bk.metallib` when the reflection JSON carries a `"kpass"` object.
pub(super) fn load_kpass(
    ctx: &nxkit_metal::Context,
    dir: &Path,
    key: &str,
    json: &Json,
    vertex: bool,
) -> Option<KpassProgram> {
    let obj = json.get("kpass")?;
    let entry = obj.get("entry").and_then(Json::as_str)?.to_owned();
    let info = if vertex {
        obj.get("written_mask").and_then(Json::as_i64).unwrap_or(0) as u32
    } else {
        obj.get("targets").and_then(Json::as_i64).unwrap_or(0) as u32
    };
    let pull = vertex && obj.get("pull").and_then(Json::as_bool).unwrap_or(false);
    let lib =
        nxkit_metal::ShaderLibrary::from_path(ctx, &dir.join(format!("{key}_bk.metallib"))).ok()?;
    Some(KpassProgram {
        lib,
        entry,
        info,
        pull,
    })
}

#[cfg(test)]
mod depth_noop_tests {
    use super::*;
    use crate::json::parse;

    fn bind(kind: BindKind, rw: bool, img: Option<ImgDecl>) -> Bind {
        Bind {
            arg_id: 0,
            kind,
            reg: 0,
            dim: None,
            rw,
            bank: 0,
            rscale: None,
            img,
            ubo: None,
        }
    }

    #[test]
    fn pure_color_shader_with_depth_zero_is_depth_only_noop() {
        let j =
            parse(r#"{"stage":"ps","raster":{"discard":0,"sample_mask":0,"depth":0}}"#).unwrap();
        assert!(is_depth_only_noop(Path::new("/nonexistent"), "k", &j, &[]));
    }

    #[test]
    fn shader_with_depth_output_or_discard_or_side_effects_is_not_noop() {
        let j_depth =
            parse(r#"{"stage":"ps","raster":{"discard":0,"sample_mask":0,"depth":1}}"#).unwrap();
        assert!(!is_depth_only_noop(
            Path::new("/nonexistent"),
            "k",
            &j_depth,
            &[]
        ));
        let j_disc =
            parse(r#"{"stage":"ps","raster":{"discard":1,"sample_mask":0,"depth":0}}"#).unwrap();
        assert!(!is_depth_only_noop(
            Path::new("/nonexistent"),
            "k",
            &j_disc,
            &[]
        ));
        let j_ok =
            parse(r#"{"stage":"ps","raster":{"discard":0,"sample_mask":0,"depth":0}}"#).unwrap();
        assert!(!is_depth_only_noop(
            Path::new("/nonexistent"),
            "k",
            &j_ok,
            &[bind(BindKind::Sbuf, true, None)]
        ));
        assert!(is_depth_only_noop(
            Path::new("/nonexistent"),
            "k",
            &j_ok,
            &[bind(BindKind::Sbuf, false, None)]
        ));
        assert!(!is_depth_only_noop(
            Path::new("/nonexistent"),
            "k",
            &j_ok,
            &[bind(BindKind::GmemLog, false, None)]
        ));
        assert!(!is_depth_only_noop(
            Path::new("/nonexistent"),
            "k",
            &j_ok,
            &[bind(BindKind::TexPool, false, None)]
        ));
    }

    #[test]
    fn missing_raster_depth_falls_back_to_metal_source() {
        let dir = std::env::temp_dir().join(format!("nxkit_decl_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let j = parse(r#"{"stage":"ps","raster":{"discard":0,"sample_mask":0}}"#).unwrap();
        assert!(!is_depth_only_noop(&dir, "missing", &j, &[]));
        std::fs::write(
            dir.join("clean_b.metal"),
            "fragment float4 main0() { return 1; }\n",
        )
        .unwrap();
        assert!(is_depth_only_noop(&dir, "clean", &j, &[]));
        std::fs::write(
            dir.join("writes_z_b.metal"),
            "struct O { float z [[depth(any)]]; };\n",
        )
        .unwrap();
        assert!(!is_depth_only_noop(&dir, "writes_z", &j, &[]));
        std::fs::write(
            dir.join("cleanlib_b.metallib"),
            b"MTLB\x00\x00air.render_target",
        )
        .unwrap();
        assert!(is_depth_only_noop(&dir, "cleanlib", &j, &[]));
        std::fs::write(
            dir.join("depthlib_b.metallib"),
            b"MTLB\x00\x00air.depth\x00",
        )
        .unwrap();
        assert!(!is_depth_only_noop(&dir, "depthlib", &j, &[]));
        // VBR6 bit-encoded "air.depth" inside LLVM bitcode metadata (non-byte-aligned bit shifts too).
        let (pattern, bits) = encode_vbr6(b"air.depth");
        for shift in [0u32, 3, 7] {
            let mut vbr = vec![0u8; 24];
            vbr[..4].copy_from_slice(b"MTLB");
            let shifted = (pattern << shift).to_le_bytes();
            for (dst, src) in vbr[6..6 + shifted.len()].iter_mut().zip(&shifted) {
                *dst |= *src;
            }
            assert!(bits == 108);
            let name = format!("vbr6_s{shift}");
            std::fs::write(dir.join(format!("{name}_b.metallib")), &vbr).unwrap();
            assert!(!is_depth_only_noop(&dir, &name, &j, &[]));
        }
        std::fs::write(dir.join("badlib_b.metallib"), b"NOPE\x00\x00").unwrap();
        assert!(!is_depth_only_noop(&dir, "badlib", &j, &[]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writes_memory_detects_only_writable_bindings() {
        assert!(!writes_memory(&[
            bind(BindKind::Sbuf, false, None),
            bind(BindKind::TexPool, false, None),
            bind(
                BindKind::Img,
                false,
                Some(declared_img("texture2d<float, access::read>", false))
            ),
            bind(
                BindKind::Img,
                false,
                Some(declared_img("texture2d<float, access::write>", false))
            ),
        ]));
        assert!(writes_memory(&[bind(BindKind::Sbuf, true, None)]));
        assert!(writes_memory(&[bind(BindKind::GmemLog, false, None)]));
        assert!(writes_memory(&[bind(BindKind::Geometry, false, None)]));
        assert!(writes_memory(&[bind(
            BindKind::Img,
            false,
            Some(declared_img("texture_buffer<float, access::write>", false))
        )]));
    }

    #[test]
    fn an_img_member_gives_its_access_and_texel_type() {
        let d = declared_img("texture2d<float, access::write>", false);
        assert_eq!(
            (d.access, d.atomic, d.signed),
            (ImgAccess::Write, false, false)
        );
        assert!(d.writes());
        let d = declared_img("texture2d_array<float, access::read>", false);
        assert_eq!(d.access, ImgAccess::Read);
        assert!(!d.writes());
        let d = declared_img("texture2d<uint, access::read_write>", true);
        assert_eq!(
            (d.access, d.atomic, d.signed, d.atomic_code()),
            (ImgAccess::ReadWrite, true, false, 1)
        );
        assert_eq!(
            declared_img("texture3d<int, access::read_write>", true).atomic_code(),
            2
        );
    }

    #[test]
    fn no_discard_or_mask_requires_ps_with_zero_discard_and_mask() {
        assert!(no_discard_or_mask(
            &parse(r#"{"stage":"ps","raster":{"discard":0,"sample_mask":0}}"#).unwrap()
        ));
        assert!(!no_discard_or_mask(
            &parse(r#"{"stage":"vs","raster":{"discard":0,"sample_mask":0}}"#).unwrap()
        ));
        assert!(!no_discard_or_mask(
            &parse(r#"{"stage":"ps","raster":{"discard":1,"sample_mask":0}}"#).unwrap()
        ));
        assert!(!no_discard_or_mask(
            &parse(r#"{"stage":"ps","raster":{"discard":0,"sample_mask":1}}"#).unwrap()
        ));
        assert!(!no_discard_or_mask(&parse(r#"{"stage":"ps"}"#).unwrap()));
    }

    #[test]
    fn the_image_types_of_the_shaders_map_to_texture_kinds() {
        use nxkit_metal::TextureKind as K;
        assert_eq!(declared_dim("texture2d<float, access::write>"), Some(K::D2));
        assert_eq!(
            declared_dim("texture2d_array<float, access::read>"),
            Some(K::D2Array)
        );
        assert_eq!(declared_dim("texture3d<float, access::write>"), Some(K::D3));
    }

    #[test]
    fn reads_drv_dispatch_checks_banks_zero_and_two() {
        let drv = |bank| Bind {
            bank,
            ..bind(BindKind::DrvCb, false, None)
        };
        let b0 = [drv(0)];
        let b2 = [drv(2)];
        let b24 = [drv(24)];
        // Without a bank 0/2 DrvCb binding, dispatch words are never read.
        assert!(!reads_drv_dispatch(
            &parse(r#"{"stage":"cs"}"#).unwrap(),
            &[]
        ));
        assert!(!reads_drv_dispatch(
            &parse(r#"{"stage":"cs","drv_reads":{}}"#).unwrap(),
            &b24
        ));
        // Bound bank 0/2 requires an explicit drv_reads entry proving 0x200 is unread.
        assert!(reads_drv_dispatch(
            &parse(r#"{"stage":"cs"}"#).unwrap(),
            &b0
        ));
        assert!(reads_drv_dispatch(
            &parse(r#"{"stage":"cs","drv_reads":{}}"#).unwrap(),
            &b0
        ));
        assert!(!reads_drv_dispatch(
            &parse(r#"{"stage":"cs","drv_reads":{"0":{"vec4_offsets":[1296],"dynamic":false}}}"#)
                .unwrap(),
            &b0
        ));
        assert!(reads_drv_dispatch(
            &parse(r#"{"stage":"cs","drv_reads":{"0":{"vec4_offsets":[512],"dynamic":false}}}"#)
                .unwrap(),
            &b0
        ));
        assert!(reads_drv_dispatch(
            &parse(r#"{"stage":"cs","drv_reads":{"0":{"vec4_offsets":[],"dynamic":true}}}"#)
                .unwrap(),
            &b0
        ));
        assert!(reads_drv_dispatch(
            &parse(r#"{"stage":"cs","drv_reads":{"2":{"vec4_offsets":[512],"dynamic":false}}}"#)
                .unwrap(),
            &b2
        ));
    }

    #[test]
    fn fill_grid_x_defaults_to_one_and_reads_override() {
        assert_eq!(fill_grid_x(&parse(r#"{"stage":"cs"}"#).unwrap()), 1);
        assert_eq!(
            fill_grid_x(&parse(r#"{"stage":"cs","fill_grid_x":0}"#).unwrap()),
            1
        );
        assert_eq!(
            fill_grid_x(&parse(r#"{"stage":"cs","fill_grid_x":64}"#).unwrap()),
            64
        );
    }
}
