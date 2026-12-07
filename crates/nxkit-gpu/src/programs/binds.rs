use crate::json::Json;
use crate::skip::Skip;

use super::{Bind, BindKind, SUPPORT_SCALES, declared_dim, declared_img};

pub(super) fn parse_bindings(json: &Json, pass_scale: bool) -> Result<(Vec<Bind>, u32), Skip> {
    let mut binds = Vec::new();
    let mut arg_bytes = 0u32;
    // The distinct sources of the `tex_ubo` and `samp_ubo` members. The index gives the texture slot.
    let mut sources: Vec<crate::ubotex::Source> = Vec::new();
    for b in json.get("bindings").map(Json::as_arr).unwrap_or(&[]) {
        let kind_str = b.get("kind").and_then(Json::as_str).ok_or(Skip::Program)?;
        let ubo = match kind_str {
            "tex_ubo" => crate::ubotex::source(b, false),
            "samp_ubo" => crate::ubotex::source(b, true),
            _ => None,
        };
        let kind = match kind_str {
            "tex_ubo" if ubo.is_some() => BindKind::Tex,
            "samp_ubo" if ubo.is_some() => BindKind::SampTex,
            "cbuf" => BindKind::Cbuf,
            // `tbuf` is a texture buffer in a texture slot, which the translator declares as a `texture_buffer`: the
            // `tex` path below binds it as a sampled texture buffer.
            "tex" | "tbuf" => BindKind::Tex,
            "samp" => BindKind::Samp,
            "samp_tex" => BindKind::SampTex,
            "tex_pool" => BindKind::TexPool,
            "samp_pool" => BindKind::SampPool,
            "drvcb" => BindKind::DrvCb,
            "ubo_ptr" => BindKind::UboPtr,
            "support" => BindKind::Support,
            "border" => BindKind::Border,
            "blendz" => BindKind::BlendZ,
            "sbuf" => BindKind::Sbuf,
            "c1" => BindKind::C1,
            "img" => BindKind::Img,
            "gmem_map" => BindKind::GmemMap,
            "gmem_log" => BindKind::GmemLog,
            "img_words" => BindKind::ImgWords,
            "geometry" => BindKind::Geometry,
            other => {
                // The reason names the kind, so the health report says which one is missing.
                nxkit_nvn::diag::example(
                    nxkit_nvn::diag::Reason::SkipBinding,
                    format_args!(
                        "binding kind {other} (arg {})",
                        b.get("arg_id").and_then(Json::as_i64).unwrap_or(-1)
                    ),
                );
                nxkit_nvn::diag::note(
                    nxkit_nvn::diag::Reason::BindingRefused,
                    format_args!("kind {other}"),
                );
                if crate::diag("prog") {
                    eprintln!("DIAG prog binding kind {other}");
                }
                return Err(Skip::Binding);
            }
        };
        let arg_id = b
            .get("arg_id")
            .and_then(Json::as_i64)
            .ok_or(Skip::Program)?;
        let arg_id = u32::try_from(arg_id).map_err(|_| Skip::Program)?;
        let reg = match ubo {
            Some(src) => {
                let i = sources.iter().position(|s| *s == src).unwrap_or_else(|| {
                    sources.push(src);
                    sources.len() - 1
                });
                crate::ubotex::SLOT_BASE + i as u32
            }
            None => {
                let reg = b.get("reg").and_then(Json::as_i64).unwrap_or(0);
                u32::try_from(reg).map_err(|_| Skip::Program)?
            }
        };
        arg_bytes = arg_bytes.max(
            arg_id
                .checked_add(1)
                .ok_or(Skip::Program)?
                .saturating_mul(8),
        );
        let dim = match kind {
            BindKind::Tex | BindKind::Img => b
                .get("msl_type")
                .and_then(Json::as_str)
                .and_then(declared_dim),
            BindKind::TexPool => b.get("elem").and_then(Json::as_str).and_then(declared_dim),
            _ => None,
        };
        let rw = b.get("rw").and_then(Json::as_bool).unwrap_or(true);
        let rscale = match kind {
            BindKind::Tex | BindKind::Img => b
                .get("rscale")
                .and_then(Json::as_i64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v < SUPPORT_SCALES),
            BindKind::Support => pass_scale.then_some(0),
            _ => None,
        };
        // An image, or a sampled texture buffer: both bind a Metal texture buffer (`images.rs`).
        let msl = b.get("msl_type").and_then(Json::as_str).unwrap_or("");
        let img = (kind == BindKind::Img
            || (kind == BindKind::Tex && msl.starts_with("texture_buffer")))
        .then(|| {
            let atomic = b.get("atomic").and_then(Json::as_bool).unwrap_or(false);
            declared_img(msl, atomic)
        });
        let bank = b
            .get("bank")
            .and_then(Json::as_i64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        binds.push(Bind {
            arg_id,
            kind,
            reg,
            dim,
            rw,
            rscale,
            img,
            bank,
            ubo,
        });
    }
    Ok((binds, arg_bytes))
}
