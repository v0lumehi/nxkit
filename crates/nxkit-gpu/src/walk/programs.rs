//! The programs that the game gave to the backend, and what each of their stages is.
//!
//! `Backend::program_set` gives the keys of the stages of a program. The type of a stage (vertex, fragment, compute,
//! task, mesh) is in the `stage` field of the `_b.json` of the shader step. The walker reads it once for each key.

use std::path::PathBuf;
use std::sync::Arc;

use nxkit_nvn::backend::StageKey;

use crate::fastmap::FastMap;
use crate::json::{Json, parse};

/// The kind of a shader stage, as the shader step writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Vertex,
    Fragment,
    Compute,
    /// An NVN2 task shader: the object function of a mesh pipeline.
    Task,
    /// An NVN2 mesh shader.
    Mesh,
    /// A geometry shader that may only pick the layer of a triangle: triangles in, at most 3 vertices out, one
    /// invocation. The encoder folds it into the layer entry of the vertex shader (`pipelines::render`).
    Geometry,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Stage {
    key: Arc<str>,
    kind: Kind,
}

/// The stages of each program.
pub(super) struct Programs {
    dir: PathBuf,
    kinds: FastMap<String, Kind>,
    by_program: FastMap<u64, Vec<Stage>>,
}

impl Programs {
    pub(super) fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            kinds: FastMap::default(),
            by_program: FastMap::default(),
        }
    }

    /// Replaces the stages of `program`. A stage without a key is left out. The same stages again change nothing.
    pub(super) fn set(&mut self, program: u64, keys: &[StageKey]) {
        let stages = keys
            .iter()
            .filter_map(|s| {
                let key: Arc<str> = s.key?.to_hex().into();
                let kind = self.kind(&key, s.index);
                Some(Stage { key, kind })
            })
            .collect::<Vec<Stage>>();
        if self.by_program.get(&program) == Some(&stages) {
            return;
        }
        self.by_program.insert(program, stages);
    }

    pub(super) fn release(&mut self, program: u64) {
        self.by_program.remove(&program);
    }

    /// The stages of `program` as text, for diagnostics.
    pub(super) fn describe(&self, program: u64) -> String {
        match self.by_program.get(&program) {
            None => format!("unknown ({} programs known)", self.by_program.len()),
            Some(v) => format!(
                "{:?}",
                v.iter().map(|s| (&*s.key, s.kind)).collect::<Vec<_>>()
            ),
        }
    }

    /// The key of the stage of `kind` in `program`.
    pub(super) fn find(&self, program: u64, kind: Kind) -> Option<&Arc<str>> {
        self.by_program
            .get(&program)?
            .iter()
            .find(|s| s.kind == kind)
            .map(|s| &s.key)
    }

    fn kind(&mut self, key: &str, index: u8) -> Kind {
        if let Some(k) = self.kinds.get(key) {
            return *k;
        }
        let kind = self.read_kind(key).unwrap_or(match index {
            0 => Kind::Vertex,
            1 => Kind::Fragment,
            _ => Kind::Other,
        });
        if kind == Kind::Other {
            // A geometry or tessellation stage. The encoder runs the vertex and fragment stages only.
            nxkit_nvn::diag::note(
                nxkit_nvn::diag::Reason::StageIgnored,
                format_args!("program stage {key} (slot {index})"),
            );
        }
        self.kinds.insert(key.to_owned(), kind);
        kind
    }

    fn read_kind(&self, key: &str) -> Option<Kind> {
        let text = std::fs::read_to_string(self.dir.join(format!("{key}_b.json"))).ok()?;
        let json = parse(&text)?;
        // A task or mesh shader is translated as a compute job with a `mesh_stage`. Its kind names the stage.
        let mesh = json
            .get("mesh_stage")
            .and_then(|m| m.get("kind"))
            .and_then(Json::as_str);
        Some(match mesh.or(json.get("stage").and_then(Json::as_str))? {
            "vs" => Kind::Vertex,
            "ps" => Kind::Fragment,
            "cs" => Kind::Compute,
            "ts" => Kind::Task,
            "ms" => Kind::Mesh,
            "gs" if slice_geometry(&json) => Kind::Geometry,
            _ => Kind::Other,
        })
    }
}

/// Whether the `geometry` of a geometry shader's reflection allows a shader that only picks the layer: at most 3
/// vertices out of one invocation. The translator does not say what the shader does. A geometry shader that emits other
/// triangles is not drawn either way (the encoder has no geometry stage).
fn slice_geometry(json: &Json) -> bool {
    let g = json.get("geometry");
    let n = |k: &str| g.and_then(|g| g.get(k)).and_then(Json::as_i64);
    matches!(n("vertices"), Some(1..=3)) && n("invocations") == Some(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxkit_nvn::backend::ShaderKey;

    fn stage(index: u8, key: u8) -> StageKey {
        StageKey {
            index,
            key: Some(ShaderKey([key; 8])),
            code: 0,
            code_len: 0,
        }
    }

    #[test]
    fn a_stage_without_a_json_takes_its_kind_from_its_index() {
        let mut p = Programs::new(PathBuf::from("/nonexistent"));
        p.set(
            7,
            &[
                stage(0, 1),
                stage(1, 2),
                StageKey {
                    index: 2,
                    key: None,
                    code: 0,
                    code_len: 0,
                },
            ],
        );
        assert_eq!(
            p.find(7, Kind::Vertex).map(|k| &**k),
            Some("0101010101010101")
        );
        assert_eq!(
            p.find(7, Kind::Fragment).map(|k| &**k),
            Some("0202020202020202")
        );
        assert_eq!(p.find(7, Kind::Compute), None);
        p.release(7);
        assert_eq!(p.find(7, Kind::Vertex).map(|k| &**k), None);
    }

    #[test]
    fn a_geometry_shader_of_one_triangle_may_only_pick_the_layer() {
        let gs = |g: &str| parse(&format!("{{\"stage\": \"gs\", \"geometry\": {g}}}")).unwrap();
        assert!(slice_geometry(&gs("{\"vertices\": 3, \"invocations\": 1}")));
        assert!(!slice_geometry(&gs(
            "{\"vertices\": 18, \"invocations\": 1}"
        )));
        assert!(!slice_geometry(&gs(
            "{\"vertices\": 3, \"invocations\": 6}"
        )));
        assert!(!slice_geometry(&parse("{\"stage\": \"gs\"}").unwrap()));
    }
}
