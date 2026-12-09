#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Geometry shader tests of the SPIR-V backend: synthetic Maxwell programs through the native geometry front end,
//! checked with `spirv-val` when it is installed (naga reads no geometry shaders).

use super::*;
use crate::front::emit_test_util::{PRED7, RET};
use crate::job::parse_jobs;

/// `MOV R0, RZ`.
const MOV_R0_RZ: u64 = 0x5C98_0780_0FF7_0000;
/// `ALD R1, a[0x70], R0`: x of the position of the input vertex in R0.
const ALD_POS_X: u64 = 0xEFD8_0200_0707_FF01;
/// `AST a[0x70], R1`: x of the output position.
const AST_POS_X: u64 = 0xEFF0_0000_0707_FF01;
/// `AST a[0x64], R1`: the output layer.
const AST_LAYER: u64 = 0xEFF0_0000_0647_FF01;

/// `OUT` with the type in the two bits at 39: 1 emit, 2 cut, 3 emit then cut.
fn out_i(ty: u64) -> u64 {
    0x3DB8u64 << 50 | 0xff | 0xff << 8 | PRED7 | ty << 39
}

/// A Maxwell geometry program: the 0x50 byte header (`invocations` threads per primitive, `topology` output,
/// `max_vertices` vertices) and the ops.
fn gs_code(ops: &[u64], topology: u32, max_vertices: u32, invocations: u32) -> Vec<u8> {
    let mut h = [0u32; 20];
    h[0] = 4 << 10;
    h[2] = invocations << 24;
    h[3] = topology << 24;
    h[4] = max_vertices;
    let mut words: Vec<u64> = vec![0];
    for (i, w) in ops.iter().chain([RET].iter()).enumerate() {
        words.push(*w);
        if i % 3 == 2 {
            words.push(0);
        }
    }
    let mut code: Vec<u8> = h.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    code
}

fn gs_job(topology: Option<i32>) -> crate::job::Job {
    let json = match topology {
        Some(t) => {
            format!(r#"[{{"key": "0123456789abcdef", "stage": "gs", "geometry_topology": {t}}}]"#)
        }
        None => r#"[{"key": "0123456789abcdef", "stage": "gs"}]"#.to_string(),
    };
    parse_jobs(&json).expect("job").remove(0)
}

/// `spirv-val --target-env vulkan1.2` on the words, when the tool is on the path.
pub(super) fn spirv_val(words: &[u32]) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let Ok(mut child) = child else {
        eprintln!("spirv-val not found: SPIR-V validation skipped");
        return;
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "spirv-val: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The operands of the first instruction with opcode `op` (after the word count/opcode word), per occurrence.
fn insts(words: &[u32], op: u16) -> Vec<Vec<u32>> {
    let mut found = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if words[i] & 0xffff == u32::from(op) {
            found.push(words[i + 1..i + n].to_vec());
        }
        i += n.max(1);
    }
    found
}

fn modes(words: &[u32]) -> Vec<Vec<u32>> {
    insts(words, 16)
        .into_iter()
        .map(|m| m[1..].to_vec())
        .collect()
}

#[test]
fn geometry_shader_translates_to_a_geometry_module() {
    let code = gs_code(&[MOV_R0_RZ, ALD_POS_X, AST_POS_X, out_i(3)], 7, 3, 1);
    let t = translate(&gs_job(None), &code, &Options::default()).expect("translate");
    assert_eq!(t.stage, Stage::Geometry);
    // OpEntryPoint Geometry
    assert_eq!(insts(&t.words, 15)[0][0], 3);
    let m = modes(&t.words);
    // Triangles (the default input), Invocations 1, OutputTriangleStrip, OutputVertices 3
    assert!(m.contains(&vec![22]), "{m:?}");
    assert!(m.contains(&vec![0, 1]), "{m:?}");
    assert!(m.contains(&vec![29]), "{m:?}");
    assert!(m.contains(&vec![26, 3]), "{m:?}");
    assert_eq!(insts(&t.words, 218).len(), 1, "OpEmitVertex");
    assert_eq!(insts(&t.words, 219).len(), 1, "OpEndPrimitive");
    assert!(t.reflection.builtin_inputs.iter().any(|b| b == "Position"));
    assert!(t.reflection.builtin_outputs.iter().any(|b| b == "Position"));
    spirv_val(&t.words);
}

#[test]
fn geometry_shader_input_follows_the_job_topology() {
    let code = gs_code(&[MOV_R0_RZ, ALD_POS_X, AST_POS_X, out_i(1)], 1, 4, 2);
    for (topology, mode) in [(0, 19), (1, 20), (2, 21), (3, 22), (4, 23)] {
        let t = translate(&gs_job(Some(topology)), &code, &Options::default()).expect("translate");
        let m = modes(&t.words);
        assert!(m.contains(&vec![mode]), "topology {topology}: {m:?}");
        // OutputPoints, Invocations 2, OutputVertices 4
        assert!(m.contains(&vec![27]), "{m:?}");
        assert!(m.contains(&vec![0, 2]), "{m:?}");
        assert!(m.contains(&vec![26, 4]), "{m:?}");
        spirv_val(&t.words);
    }
}

#[test]
fn geometry_shader_writes_the_layer() {
    let code = gs_code(
        &[MOV_R0_RZ, ALD_POS_X, AST_POS_X, AST_LAYER, out_i(3)],
        7,
        3,
        1,
    );
    let t = translate(&gs_job(Some(3)), &code, &Options::default()).expect("translate");
    assert!(t.reflection.builtin_outputs.iter().any(|b| b == "Layer"));
    // Geometry (2) without ShaderLayer (69)
    let caps: Vec<u32> = insts(&t.words, 17).into_iter().map(|c| c[0]).collect();
    assert!(caps.contains(&2), "{caps:?}");
    assert!(!caps.contains(&69), "{caps:?}");
    spirv_val(&t.words);
}

#[test]
fn geometry_shader_refuses_flip_y() {
    let code = gs_code(&[out_i(3)], 7, 3, 1);
    let opts = Options {
        flip_y: true,
        ..Options::default()
    };
    let e = translate(&gs_job(None), &code, &opts).expect_err("flip_y");
    assert_eq!(e.reason, "not ported");
}
