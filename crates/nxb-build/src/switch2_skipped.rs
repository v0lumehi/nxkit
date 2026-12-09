//! The list of shaders that did not reach the Switch 2 pack: the record of one refused shader and the
//! `skipped.json` file that lists them.

use nxb_pyjson::{Value, dumps_indent};

/// Output file name for the shaders that did not reach the pack (written next to it, also when empty).
pub const SKIPPED_FILE: &str = "skipped.json";

/// A shader that is not in the pack: refused by the SPIR-V backend (`skipped`) or failed in translation (`failed`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    /// The shader key (16 hex digits).
    pub key: String,
    /// The job stage (`vs`, `ps`, `cs`, `gs`, ...).
    pub stage: String,
    /// `skipped` (not ported) or `failed`.
    pub kind: &'static str,
    /// The short reason of the backend.
    pub reason: String,
    /// The detail of the backend.
    pub detail: String,
}

/// Formats `skipped.json`: the shaders missing from the pack, sorted by key.
pub fn format_skipped_json(refused: &[Refused]) -> String {
    let mut list: Vec<&Refused> = refused.iter().collect();
    list.sort_by(|a, b| a.key.cmp(&b.key));
    let s = |v: &str| Value::Str(v.to_string());
    let entries = list
        .into_iter()
        .map(|r| {
            Value::Object(vec![
                ("key".into(), s(&r.key)),
                ("stage".into(), s(&r.stage)),
                ("kind".into(), s(r.kind)),
                ("reason".into(), s(&r.reason)),
                ("detail".into(), s(&r.detail)),
            ])
        })
        .collect();
    let doc = Value::Object(vec![
        ("schema_version".into(), Value::Int(1)),
        ("shaders".into(), Value::List(entries)),
    ]);
    let mut text = dumps_indent(&doc, 1);
    text.push('\n');
    text
}
