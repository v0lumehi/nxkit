//! Tests for direct mesh output transformation (`mesh_direct`).
#![cfg(test)]

use super::mesh_direct::try_direct_mesh;
use crate::job::MeshStage;

fn mesh_stage() -> MeshStage {
    MeshStage {
        kind: "ms".into(),
        threads: 32,
        max_v: 64,
        max_p: 32,
        ..MeshStage::default()
    }
}

fn sample_msl(split_vertex: bool, extra_sm0_read: bool, incomplete: bool) -> String {
    let split_block = if split_vertex {
        "        v100 = (as_type<int>(v11) * 256);\n\
         \x20       v101 = (124 & v13);\n\
         \x20       v102 = (v100 + v101);\n\
         \x20       v103 = (v102 + 36);\n\
         \x20       v104 = as_type<uint>(as_type<int>(as_type<uint>(v103) >> 2u));\n\
         \x20       sm0[as_type<int>(v104)] = as_type<uint>(v20);\n\
         \x20       v105 = (v102 + 164);\n\
         \x20       v106 = as_type<uint>(as_type<int>(as_type<uint>(v105) >> 2u));\n\
         \x20       sm0[as_type<int>(v106)] = as_type<uint>(v21);\n"
    } else {
        "        v103 = (v15 + 36);\n\
         \x20       v104 = as_type<uint>(as_type<int>(as_type<uint>(v103) >> 2u));\n\
         \x20       sm0[as_type<int>(v104)] = as_type<uint>(v20);\n\
         \x20       v105 = (v15 + 164);\n\
         \x20       v106 = as_type<uint>(as_type<int>(as_type<uint>(v105) >> 2u));\n\
         \x20       sm0[as_type<int>(v106)] = as_type<uint>(v21);\n"
    };
    let extra_read = if extra_sm0_read {
        "        v99 = sm0[5];\n"
    } else {
        ""
    };
    let a0_write = if incomplete {
        ""
    } else {
        "        v200 = (v15 + 548);\n\
         \x20       v201 = as_type<uint>(as_type<int>(as_type<uint>(v200) >> 2u));\n\
         \x20       sm0[as_type<int>(v201)] = as_type<uint>(v24);\n"
    };
    let tail_fn = |name: &str, remap: &str| {
        format!(
            "[[mesh]] void {name}(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], \
             uint dm_lid [[thread_position_in_threadgroup]], uint3 dm_tg [[threadgroup_position_in_grid]], \
             dm_mesh_t dm_out, constant uint* dm_first [[buffer(29)]])\n{{\n\
             \x20   uint dm_gid = dm_tg.y * 1024u + dm_tg.x;\n\
             \x20   if (dm_gid >= dm_first[1]) {{ if (dm_lid == 0u) dm_out.set_primitive_count(0u); return; }}\n\
             \x20   threadgroup uint dm_mem[200];\n\
             \x20   if (dm_lid == 0u) {{ dm_mem[0] = dm_first[0] + dm_gid; dm_mem[100] = 0u; }}\n\
             \x20   simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   dm_body_main0(spvDescriptorSet0, dm_mem);\n\
             \x20   simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   uint np = min(dm_mem[100] >> 24, 32u);\n\
             \x20   if (dm_lid == 0u) dm_out.set_primitive_count(np);\n\
             \x20   if (np == 0u) return;\n\
             \x20   for (uint n = dm_lid; n < 64u; n += 32u)\n    {{\n\
             \x20       uint b = 9u + (n / 32u) * 64u + n % 32u;\n\
             \x20       dm_vertex_t v;\n\
             \x20       v.position = float4(as_type<float>(dm_mem[b + 0u]), as_type<float>(dm_mem[b + 32u]), \
             as_type<float>(dm_mem[b + 64u]), as_type<float>(dm_mem[b + 96u]));\n\
             \x20       v.a0 = float4(as_type<float>(dm_mem[b + 128u]), 0.0, 0.0, 1.0);\n\
             {remap}        dm_out.set_vertex(n, v);\n    }}\n\
             \x20   for (uint n = dm_lid; n < np * 3u; n += 32u)\n    {{\n\
             \x20       uint at = 404u + n;\n\
             \x20       dm_out.set_index(n, (dm_mem[at >> 2] >> ((at & 3u) * 8u)) & 0xffu);\n    }}\n}}\n"
        )
    };
    let remap = "        v.position.z = fma(v.position.z, 0.5, v.position.w * 0.5);\n";
    let t0 = tail_fn("main0", remap);
    let t1 = tail_fn("main0_z", "");
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct spvDescriptorSetBuffer0 {{ constant uint* p [[id(0)]]; }};\n\
         void fn6(thread int& a0, thread int& a1, constant spvDescriptorSetBuffer0& spvDescriptorSet0, threadgroup uint (&sm0)[200])\n\
         {{\n    ((threadgroup uchar*)&sm0[0])[uint(a0)] = uchar(uint(a1));\n}}\n\
         static inline __attribute__((always_inline)) void dm_body_main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0, threadgroup uint (&sm0)[200])\n{{\n\
         \x20   uint v1 = as_type<uint>(sm0[0]);\n{extra_read}\
         \x20   if (v2) {{\n\
         \x20       v10 = v1;\n\
         \x20       v11 = as_type<uint>(as_type<int>(as_type<uint>(v10) >> 5u));\n\
         \x20       v12 = (as_type<int>(v11) * 256);\n\
         \x20       v13 = (v10 << 2);\n\
         \x20       v14 = (124 & v13);\n\
         \x20       v15 = (v12 + v14);\n\
         {split_block}\
         \x20       v107 = (v15 + 292);\n\
         \x20       v108 = as_type<uint>(as_type<int>(as_type<uint>(v107) >> 2u));\n\
         \x20       sm0[as_type<int>(v108)] = as_type<uint>(v22);\n\
         \x20       v109 = (v15 + 420);\n\
         \x20       v110 = as_type<uint>(as_type<int>(as_type<uint>(v109) >> 2u));\n\
         \x20       sm0[as_type<int>(v110)] = as_type<uint>(v23);\n\
         {a0_write}\
         \x20       v300 = 800; v301 = 0;\n\
         \x20       fn6(v300, v301, spvDescriptorSet0, sm0);\n\
         \x20   }}\n}}\n\
         struct dm_payload_t {{ uint w[1]; }};\n\
         struct dm_vertex_t {{\n\
         \x20   float4 position [[position, invariant]];\n\
         \x20   float4 a0 [[user(locn0)]];\n\
         }};\n\
         using dm_mesh_t = metal::mesh<dm_vertex_t, void, 64, 32, metal::topology::triangle>;\n\n{t0}{t1}"
    )
}

#[test]
fn rewrites_single_base_and_narrows_vertex_fields() {
    let msl = sample_msl(false, false, false);
    let out = try_direct_mesh(&msl, &mesh_stage(), true).expect("rewritten");
    assert!(!out.contains("dm_mem["), "{out}");
    assert!(out.contains("threadgroup uint dm_np;"), "{out}");
    assert!(out.contains("    float a0 [[user(locn0)]];"), "{out}");
    assert!(
        out.contains("dm_out.set_vertex(uint(v10), dv_v10);"),
        "{out}"
    );
    assert!(out.contains("dm_out.set_index(dm_u - 404u"), "{out}");
    assert!(out.contains("else if (dm_u == 403u) dm_np = "), "{out}");
    assert!(
        out.contains(
            "dm_body_main0<true>(spvDescriptorSet0, dm_out, dm_np, dm_first[0] + dm_gid);"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "dm_body_main0<false>(spvDescriptorSet0, dm_out, dm_np, dm_first[0] + dm_gid);"
        ),
        "{out}"
    );
}

#[test]
fn merges_split_vertex_bases_sharing_ssa_index() {
    let msl = sample_msl(true, false, false);
    let out = try_direct_mesh(&msl, &mesh_stage(), false).expect("rewritten");
    assert_eq!(out.matches("dm_out.set_vertex(").count(), 1, "{out}");
    assert!(out.contains("    float4 a0 [[user(locn0)]];"), "{out}");
}

#[test]
fn rejects_extra_sm0_read_or_incomplete_coverage() {
    assert!(try_direct_mesh(&sample_msl(false, true, false), &mesh_stage(), true).is_none());
    assert!(try_direct_mesh(&sample_msl(false, false, true), &mesh_stage(), true).is_none());
}

#[test]
fn matches_static_always_inline_uchar_helper_from_078a3947() {
    let msl = sample_msl(false, false, false).replace(
        "void fn6(thread int& a0",
        "static inline __attribute__((always_inline)) void fn6(thread int& a0",
    );
    let out = try_direct_mesh(&msl, &mesh_stage(), true).expect("rewritten");
    assert!(!out.contains("dm_mem["), "{out}");
    assert!(!out.contains("fn6("), "{out}");
}

#[test]
fn rewrites_task_driven_mesh_shader_and_payload_reads() {
    let stage = MeshStage {
        kind: "ms".into(),
        task: true,
        threads: 32,
        payload: 256,
        max_v: 64,
        max_p: 32,
        ..MeshStage::default()
    };
    let task_tail = |name: &str, remap: &str| {
        format!(
            "[[mesh]] void {name}(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], \
             uint dm_lid [[thread_position_in_threadgroup]], uint dm_tg [[threadgroup_position_in_grid]], \
             dm_mesh_t dm_out, const object_data dm_payload_t& dm_payload [[payload]])\n{{\n\
             \x20   threadgroup uint dm_mem[200];\n\
             \x20   for (uint i = dm_lid; i < 64u; i += 32u) dm_mem[4u + i] = dm_payload.w[i];\n\
             \x20   if (dm_lid == 0u) {{ dm_mem[0] = dm_tg; dm_mem[4] = dm_tg; dm_mem[100] = 0u; }}\n\
             \x20   simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   dm_body_main0(spvDescriptorSet0, dm_mem);\n\
             \x20   simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   uint np = min(dm_mem[100] >> 24, 32u);\n\
             \x20   if (dm_lid == 0u) dm_out.set_primitive_count(np);\n\
             \x20   if (np == 0u) return;\n\
             \x20   for (uint n = dm_lid; n < 64u; n += 32u)\n    {{\n\
             \x20       uint b = 9u + (n / 32u) * 64u + n % 32u;\n\
             \x20       dm_vertex_t v;\n\
             \x20       v.position = float4(as_type<float>(dm_mem[b + 0u]), as_type<float>(dm_mem[b + 32u]), \
             as_type<float>(dm_mem[b + 64u]), as_type<float>(dm_mem[b + 96u]));\n\
             \x20       v.a0 = float4(as_type<float>(dm_mem[b + 128u]), 0.0, 0.0, 1.0);\n\
             {remap}        dm_out.set_vertex(n, v);\n    }}\n\
             \x20   for (uint n = dm_lid; n < np * 3u; n += 32u)\n    {{\n\
             \x20       uint at = 404u + n;\n\
             \x20       dm_out.set_index(n, (dm_mem[at >> 2] >> ((at & 3u) * 8u)) & 0xffu);\n    }}\n}}\n"
        )
    };
    let remap = "        v.position.z = fma(v.position.z, 0.5, v.position.w * 0.5);\n";
    let t0 = task_tail("main0", remap);
    let t1 = task_tail("main0_z", "");
    let msl = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct spvDescriptorSetBuffer0 {{ constant uint* p [[id(0)]]; }};\n\
         static inline __attribute__((always_inline)) void fn6(thread int& a0, thread int& a1, constant spvDescriptorSetBuffer0& spvDescriptorSet0, threadgroup uint (&sm0)[200])\n\
         {{\n    ((threadgroup uchar*)&sm0[0])[uint(a0)] = uchar(uint(a1));\n}}\n\
         static inline __attribute__((always_inline)) void dm_body_main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0, threadgroup uint (&sm0)[200])\n{{\n\
         \x20   uint v1 = as_type<uint>(sm0[4]);\n\
         \x20   uint v2 = as_type<uint>(sm0[8]);\n\
         \x20   uint v3 = as_type<uint>(sm0[as_type<int>(v2)]);\n\
         \x20   if (v3) {{\n\
         \x20       v10 = v1;\n\
         \x20       v11 = as_type<uint>(as_type<int>(as_type<uint>(v10) >> 5u));\n\
         \x20       v12 = (as_type<int>(v11) * 256);\n\
         \x20       v13 = (v10 << 2);\n\
         \x20       v14 = (124 & v13);\n\
         \x20       v15 = (v12 + v14);\n\
         \x20       v103 = (v15 + 36);\n\
         \x20       v104 = as_type<uint>(as_type<int>(as_type<uint>(v103) >> 2u));\n\
         \x20       sm0[as_type<int>(v104)] = as_type<uint>(v20);\n\
         \x20       v105 = (v15 + 164);\n\
         \x20       v106 = as_type<uint>(as_type<int>(as_type<uint>(v105) >> 2u));\n\
         \x20       sm0[as_type<int>(v106)] = as_type<uint>(v21);\n\
         \x20       v107 = (v15 + 292);\n\
         \x20       v108 = as_type<uint>(as_type<int>(as_type<uint>(v107) >> 2u));\n\
         \x20       sm0[as_type<int>(v108)] = as_type<uint>(v22);\n\
         \x20       v109 = (v15 + 420);\n\
         \x20       v110 = as_type<uint>(as_type<int>(as_type<uint>(v109) >> 2u));\n\
         \x20       sm0[as_type<int>(v110)] = as_type<uint>(v23);\n\
         \x20       v200 = (v15 + 548);\n\
         \x20       v201 = as_type<uint>(as_type<int>(as_type<uint>(v200) >> 2u));\n\
         \x20       sm0[as_type<int>(v201)] = as_type<uint>(v24);\n\
         \x20       v300 = 800; v301 = 0;\n\
         \x20       fn6(v300, v301, spvDescriptorSet0, sm0);\n\
         \x20   }}\n}}\n\
         struct dm_payload_t {{ uint w[64]; }};\n\
         struct dm_vertex_t {{\n\
         \x20   float4 position [[position, invariant]];\n\
         \x20   float4 a0 [[user(locn0)]];\n\
         }};\n\
         using dm_mesh_t = metal::mesh<dm_vertex_t, void, 64, 32, metal::topology::triangle>;\n\n{t0}{t1}"
    );
    let out = try_direct_mesh(&msl, &stage, true).expect("task direct mesh");
    assert!(!out.contains("dm_mem["), "{out}");
    assert!(!out.contains("sm0"), "{out}");
    assert!(out.contains("uint v1 = as_type<uint>(dm_wg);"), "{out}");
    assert!(
        out.contains("uint v2 = as_type<uint>(dm_payload.w[4u]);"),
        "{out}"
    );
    assert!(
        out.contains("const object_data dm_payload_t& dm_payload)"),
        "{out}"
    );
    assert!(
        out.contains("dm_body_main0<true>(spvDescriptorSet0, dm_out, dm_np, dm_tg, dm_payload);"),
        "{out}"
    );

    // Must reject when an sm0 read occurs inside a loop or after a write.
    let bad_after_write = msl.replace(
        "fn6(v300, v301, spvDescriptorSet0, sm0);",
        "fn6(v300, v301, spvDescriptorSet0, sm0);\n        v302 = sm0[8];",
    );
    assert!(try_direct_mesh(&bad_after_write, &stage, true).is_none());

    let bad_in_loop = msl.replace(
        "uint v2 = as_type<uint>(sm0[8]);",
        "do\n    {\n        uint v2 = as_type<uint>(sm0[8]);\n    } while (false);",
    );
    assert!(try_direct_mesh(&bad_in_loop, &stage, true).is_none());

    // Unsigned vertex index form (`v >> 5u` + `(as_type<int>(v) * 4)`) also rewrites to direct output.
    let unsigned_msl = msl
        .replace(
            "v11 = as_type<uint>(as_type<int>(as_type<uint>(v10) >> 5u));",
            "v11 = as_type<uint>(as_type<int>(v10 >> 5u));",
        )
        .replace("v13 = (v10 << 2);", "v13 = (as_type<int>(v10) * 4);");
    let unsigned_out = try_direct_mesh(&unsigned_msl, &stage, true).expect("unsigned v_idx direct");
    assert!(
        !unsigned_out.contains("dm_mem[") && !unsigned_out.contains("sm0"),
        "{unsigned_out}"
    );

    // Cast shift `(as_type<int>(v) << 2)` and helper out-param initialized `v_idx` also rewrite.
    let outparam_msl = msl
        .replace(
            "        v10 = v1;\n",
            "        fn0(v10, spvDescriptorSet0);\n",
        )
        .replace("v13 = (v10 << 2);", "v13 = (as_type<int>(v10) << 2);");
    let outparam_out =
        try_direct_mesh(&outparam_msl, &stage, true).expect("out-param v_idx direct");
    assert!(
        !outparam_out.contains("dm_mem[") && !outparam_out.contains("sm0"),
        "{outparam_out}"
    );
}

#[test]
fn handles_disjoint_complete_groups_sharing_vidx_and_rejects_overlap() {
    let branch_base = sample_msl(false, false, false).replace(
        "        fn6(v300, v301, spvDescriptorSet0, sm0);",
        "        v401 = as_type<uint>(as_type<int>(as_type<uint>(v10) >> 5u));\n\
         \x20       v402 = (as_type<int>(v401) * 256);\n\
         \x20       v403 = (v10 << 2);\n\
         \x20       v404 = (124 & v403);\n\
         \x20       v405 = (v402 + v404);\n\
         \x20       v406 = (v405 + 36);\n\
         \x20       v407 = as_type<uint>(as_type<int>(as_type<uint>(v406) >> 2u));\n\
         \x20       sm0[as_type<int>(v407)] = as_type<uint>(v20);\n\
         \x20       v408 = (v405 + 164);\n\
         \x20       v409 = as_type<uint>(as_type<int>(as_type<uint>(v408) >> 2u));\n\
         \x20       sm0[as_type<int>(v409)] = as_type<uint>(v21);\n\
         \x20       v410 = (v405 + 292);\n\
         \x20       v411 = as_type<uint>(as_type<int>(as_type<uint>(v410) >> 2u));\n\
         \x20       sm0[as_type<int>(v411)] = as_type<uint>(v22);\n\
         \x20       v412 = (v405 + 420);\n\
         \x20       v413 = as_type<uint>(as_type<int>(as_type<uint>(v412) >> 2u));\n\
         \x20       sm0[as_type<int>(v413)] = as_type<uint>(v23);\n\
         \x20       v414 = (v405 + 548);\n\
         \x20       v415 = as_type<uint>(as_type<int>(as_type<uint>(v414) >> 2u));\n\
         \x20       sm0[as_type<int>(v415)] = as_type<uint>(v24);\n\
         \x20       fn6(v300, v301, spvDescriptorSet0, sm0);",
    );
    let out = try_direct_mesh(&branch_base, &mesh_stage(), true).expect("disjoint multi-group");
    assert!(!out.contains("dm_mem["), "{out}");
    assert_eq!(
        out.matches("dm_out.set_vertex(uint(v10), ").count(),
        2,
        "{out}"
    );
    assert!(
        out.contains("dm_out.set_vertex(uint(v10), dv_v10);"),
        "{out}"
    );
    assert!(
        out.contains("dm_out.set_vertex(uint(v10), dv_v405);"),
        "{out}"
    );

    // Overlapping complete groups for the same `v_idx` must be rejected.
    let overlap = sample_msl(false, false, false).replace(
        "        v107 = (v15 + 292);",
        "        v401 = as_type<uint>(as_type<int>(as_type<uint>(v10) >> 5u));\n\
         \x20       v402 = (as_type<int>(v401) * 256);\n\
         \x20       v403 = (v10 << 2);\n\
         \x20       v404 = (124 & v403);\n\
         \x20       v405 = (v402 + v404);\n\
         \x20       v406 = (v405 + 36);\n\
         \x20       v407 = as_type<uint>(as_type<int>(as_type<uint>(v406) >> 2u));\n\
         \x20       sm0[as_type<int>(v407)] = as_type<uint>(v20);\n\
         \x20       v408 = (v405 + 164);\n\
         \x20       v409 = as_type<uint>(as_type<int>(as_type<uint>(v408) >> 2u));\n\
         \x20       sm0[as_type<int>(v409)] = as_type<uint>(v21);\n\
         \x20       v410 = (v405 + 292);\n\
         \x20       v411 = as_type<uint>(as_type<int>(as_type<uint>(v410) >> 2u));\n\
         \x20       sm0[as_type<int>(v411)] = as_type<uint>(v22);\n\
         \x20       v412 = (v405 + 420);\n\
         \x20       v413 = as_type<uint>(as_type<int>(as_type<uint>(v412) >> 2u));\n\
         \x20       sm0[as_type<int>(v413)] = as_type<uint>(v23);\n\
         \x20       v414 = (v405 + 548);\n\
         \x20       v415 = as_type<uint>(as_type<int>(as_type<uint>(v414) >> 2u));\n\
         \x20       sm0[as_type<int>(v415)] = as_type<uint>(v24);\n\
         \x20       v107 = (v15 + 292);",
    );
    assert!(try_direct_mesh(&overlap, &mesh_stage(), true).is_none());
}
