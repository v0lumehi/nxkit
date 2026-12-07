//! Unit tests for [`super::comp_fill`].

use super::comp_fill::try_parallel_zero_fill;

const SAMPLE_FILL: &str = "\
#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;
struct cp_c3_block {
    float4 _m0[4096];
};
struct cp_s0_block {
    uint _m0[1];
};
struct spvDescriptorSetBuffer0
{
    constant cp_c3_block* cp_c3 [[id(0)]];
    device cp_s0_block* cp_s0 [[id(1)]];
};
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]])
{
    int v10, v26, v30, v56, v63, v67, v72, v77, v82, v87, v92, v98, v104;
    bool v15, v35, v39, v155, v315, v319, v449;
    v10 = (as_type<int>((*spvDescriptorSet0.cp_c3)._m0[8][0]) << 1);
    v15 = (0 < v10);
    if ((!v15))
    {
        return;
    }
    v26 = ((-1) + v10);
    v30 = (v26 + 1);
    v35 = (v30 > 3);
    v39 = (!v35);
    v43 = 0;
    v46 = 0;
    if ((!v39))
    {
        v56 = (v10 + (-3));
        do
        {
            v63 = v43;
            v104 = (v63 + 4);
            (*spvDescriptorSet0.cp_s0)._m0[0] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[1] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[2] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[3] = 0u;
            v155 = (v104 >= v56);
            v118 = (v82 + 4);
            (*spvDescriptorSet0.cp_s0)._m0[4] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[5] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[6] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[7] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[8] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[9] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[10] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[11] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[12] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[13] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[14] = 0u;
            (*spvDescriptorSet0.cp_s0)._m0[15] = 0u;
            v61 = (!v155);
            v43 = v104;
            v46 = v104;
        } while (v61);
    }
    v319 = (!v315);
    if ((!v319))
    {
        (*spvDescriptorSet0.cp_s0)._m0[0] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[1] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[2] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[3] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[4] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[5] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[6] = 0u;
        (*spvDescriptorSet0.cp_s0)._m0[7] = 0u;
    }
    if ((!(v452 != 0)))
    {
        return;
    }
    (*spvDescriptorSet0.cp_s0)._m0[0] = 0u;
    (*spvDescriptorSet0.cp_s0)._m0[1] = 0u;
    (*spvDescriptorSet0.cp_s0)._m0[2] = 0u;
    (*spvDescriptorSet0.cp_s0)._m0[3] = 0u;
    return;
}
";

#[test]
fn parallelizes_serial_1x1x1_zero_fill_kernel() {
    let (out, tg) = try_parallel_zero_fill(SAMPLE_FILL, [1, 1, 1]).expect("should parallelize");
    assert_eq!(tg, [256, 1, 1]);
    assert!(out.contains("uint3 gl_GlobalInvocationID [[thread_position_in_grid]]"));
    assert!(out.contains("uint3 gl_NumWorkGroups [[threadgroups_per_grid]]"));
    assert!(out.contains("int dm_n = (as_type<int>((*spvDescriptorSet0.cp_c3)._m0[8][0]) << 1);"));
    assert!(out.contains("int dm_stride = int(gl_NumWorkGroups.x * 256u);"));
    assert!(out.contains(
        "device packed_uint4* dm_dst = (device packed_uint4*)(*spvDescriptorSet0.cp_s0)._m0;"
    ));
    assert!(
        out.contains(
            "for (int dm_i = int(gl_GlobalInvocationID.x); dm_i < dm_n; dm_i += dm_stride)"
        )
    );
    assert!(out.contains("dm_dst[dm_i] = packed_uint4(0u);"));
}

#[test]
fn rejects_non_1x1x1_reads_nonzero_tid_or_side_effects() {
    assert!(try_parallel_zero_fill(SAMPLE_FILL, [64, 1, 1]).is_none());

    let non_zero = SAMPLE_FILL.replacen("_m0[3] = 0u;", "_m0[3] = 1u;", 1);
    assert!(try_parallel_zero_fill(&non_zero, [1, 1, 1]).is_none());

    let reads_buf = SAMPLE_FILL.replacen(
        "int v10, v26",
        "int x = int((*spvDescriptorSet0.cp_s0)._m0[0]);\n    int v10, v26",
        1,
    );
    assert!(try_parallel_zero_fill(&reads_buf, [1, 1, 1]).is_none());

    let uses_tid = SAMPLE_FILL.replacen(
        "[[buffer(0)]])",
        "[[buffer(0)]], uint3 tid [[thread_position_in_threadgroup]])",
        1,
    );
    assert!(try_parallel_zero_fill(&uses_tid, [1, 1, 1]).is_none());
}
