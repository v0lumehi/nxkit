use nxkit_metal::Format;

/// Clamps an upscaling factor (`scale > 1.0`) per target so 3D scenes reach native 4K (`3840x2160`) without
/// overscaling larger targets (`2048x1152`, `2560x1440` swapchain), blowing up square shadow maps past `2048x2048`,
/// or spending 4K fill-rate on low-resolution HDR auxiliary/envmap targets.
#[cfg(test)]
pub(crate) fn clamp_target_scale(
    desc: &nxkit_nvn::layout::TextureDesc,
    format: Format,
    scale: f32,
) -> f32 {
    clamp_target_scale_with_crop(desc, format, scale, None)
}

fn is_hdr_float_or_depth(format: Format) -> bool {
    format.is_depth()
        || matches!(
            format,
            Format::Rg11B10Float
                | Format::Rgba16Float
                | Format::R16Float
                | Format::Rg16Float
                | Format::R32Float
                | Format::Rg32Float
                | Format::Rgba32Float
        )
}

/// Crop-aware variant of [`clamp_target_scale`] that clamps 4K dimensions against `crop_dims` when a presented
/// target only renders into an active sub-rect of its backing texture.
pub(crate) fn clamp_target_scale_with_crop(
    desc: &nxkit_nvn::layout::TextureDesc,
    format: Format,
    scale: f32,
    crop_dims: Option<(u32, u32)>,
) -> f32 {
    if scale <= 1.0 {
        return scale;
    }
    let w = desc.width.max(1) as f32;
    if is_hdr_float_or_depth(format) {
        if desc.width == desc.height && desc.width <= 256 {
            return 1.0;
        }
        if desc.width <= 512 && desc.height <= 288 {
            return 1.0;
        }
    }
    let cap = if format.is_depth() && desc.width == desc.height && desc.width >= 1024 {
        2048.0 / w
    } else {
        let eff_w = crop_dims
            .map_or(desc.width, |(cw, _)| cw.min(desc.width))
            .max(1) as f32;
        let eff_h = crop_dims
            .map_or(desc.height, |(_, ch)| ch.min(desc.height))
            .max(1) as f32;
        (3840.0 / eff_w).min(2160.0 / eff_h)
    };
    scale.min(cap).max(1.0)
}
