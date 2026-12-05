//! Parsed vertex-position affine transform (`raster.pos_xy`) from `_b.json`.

use crate::json::Json;

/// Clip-space `z` expression traced for [`PosXy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PosZ {
    /// Finite constant float.
    Const(f32),
    /// Vertex uniform load (`slot, vec, comp`).
    Uni([u32; 3]),
    /// Vertex attribute component (`loc, comp`).
    Attr(u32, u32),
}

/// Affine vertex-position transform (`gl_Position.xy = attr * s + o`, `w = 1`) from `_b.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PosXy {
    pub(crate) attr: u32,
    pub(crate) sx: f32,
    pub(crate) ox: f32,
    pub(crate) sy: f32,
    pub(crate) oy: f32,
    pub(crate) z: PosZ,
}

/// Parses `raster.pos_xy` from a vertex shader's `_b.json` reflection.
pub(super) fn parse_pos_xy(json: &Json) -> Option<PosXy> {
    let p = json.get("raster")?.get("pos_xy")?;
    let attr = u32::try_from(p.get("attr")?.as_i64()?).ok()?;
    let f = |k: &str| {
        p.get(k)?
            .as_f64()
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
    };
    let (sx, ox, sy, oy) = (f("sx")?, f("ox")?, f("sy")?, f("oy")?);
    if sx == 0.0 || sy == 0.0 {
        return None;
    }
    let zv = p.get("z")?;
    let z = if let Some(c) = zv.as_f64() {
        let c = c as f32;
        if !c.is_finite() {
            return None;
        }
        PosZ::Const(c)
    } else {
        let arr = zv.as_arr();
        match arr.first()?.as_str()? {
            "u" if arr.len() == 4 => PosZ::Uni([
                u32::try_from(arr[1].as_i64()?).ok()?,
                u32::try_from(arr[2].as_i64()?).ok()?,
                u32::try_from(arr[3].as_i64()?).ok()?,
            ]),
            "a" if arr.len() == 3 => PosZ::Attr(
                u32::try_from(arr[1].as_i64()?).ok()?,
                u32::try_from(arr[2].as_i64()?).ok()?,
            ),
            _ => return None,
        }
    };
    Some(PosXy {
        attr,
        sx,
        ox,
        sy,
        oy,
        z,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse;

    #[test]
    fn parse_pos_xy_reads_affine_and_z_variants() {
        let j = parse(
            r#"{"raster":{"pos_xy":{"attr":0,"sx":2.0,"ox":0.0,"sy":2.0,"oy":0.0,"z":["u",0,7,0]}}}"#,
        )
        .unwrap();
        let p = parse_pos_xy(&j).unwrap();
        assert_eq!(p.attr, 0);
        assert_eq!((p.sx, p.ox, p.sy, p.oy), (2.0, 0.0, 2.0, 0.0));
        assert_eq!(p.z, PosZ::Uni([0, 7, 0]));

        let jc = parse(
            r#"{"raster":{"pos_xy":{"attr":1,"sx":1.0,"ox":-1.0,"sy":-1.0,"oy":1.0,"z":0.5}}}"#,
        )
        .unwrap();
        assert_eq!(parse_pos_xy(&jc).unwrap().z, PosZ::Const(0.5));
    }
}
