use super::half_tex::try_narrow_half_textures;

const SAMPLE_HEADER: &str = "\
#include <metal_stdlib>
using namespace metal;
struct dm_border_t { uint mask; float4 k[32]; };
constant bool dm_no_border [[function_constant(242)]];
static inline __attribute__((always_inline)) float4 dm_bmix(float4 r, float4 w, float4 k) { return r + (w - r) * k; }
static inline __attribute__((always_inline)) float dm_bmix(float r, float w, float4 k) { return r + (w - r) * k.x; }
template<typename V, typename T, typename... A> static inline __attribute__((always_inline)) V dm_bs(V r, constant dm_border_t* b, uint i, T t, sampler w, A... a) { return r; }
struct spvDescriptorSetBuffer0
{
    texture2d<float> fp_t_tcb_8 [[id(0)]];
    sampler fp_t_tcb_8Smplr [[id(1)]];
    texture2d<float> fp_t_tcb_10 [[id(2)]];
    sampler fp_t_tcb_10Smplr [[id(3)]];
    texture2d<float> fp_t_tcb_12 [[id(4)]];
    sampler fp_t_tcb_12Smplr [[id(5)]];
    texture2d<float> fp_t_tcb_80 [[id(6)]];
    sampler fp_t_tcb_80Smplr [[id(7)]];
    depth2d<float> fp_t_tcb_D [[id(8)]];
    sampler fp_t_tcb_DSmplr [[id(9)]];
    constant dm_border_t* dm_border [[id(10)]];
};";

#[test]
fn narrows_direct_half_and_exclusive_vec_unpacked_to_half_while_preserving_others() {
    let msl = format!(
        "{SAMPLE_HEADER}
static void dm_body_main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0)
{{
    half v1;
    half3 v2;
    half v3, v4, v5;
    float v6;
    float4 v10, v11;
    float2 t0 = float2(0.5f, 0.5f);
    v1 = half(dm_bs(spvDescriptorSet0.fp_t_tcb_8.sample(spvDescriptorSet0.fp_t_tcb_8Smplr, t0), spvDescriptorSet0.dm_border, 0u, spvDescriptorSet0.fp_t_tcb_8, spvDescriptorSet0.fp_t_tcb_8Smplr, t0).x);
    v10 = spvDescriptorSet0.fp_t_tcb_10.sample(spvDescriptorSet0.fp_t_tcb_10Smplr, t0);
    v3 = half(v10[0]);
    v4 = half(v10[1]);
    v11 = spvDescriptorSet0.fp_t_tcb_12.sample(spvDescriptorSet0.fp_t_tcb_12Smplr, t0);
    v5 = half(v11[0]);
    v6 = v11[3];
    v2 = half3(spvDescriptorSet0.fp_t_tcb_80.read(uint2(0u, 0u)).xyz);
    v6 += spvDescriptorSet0.fp_t_tcb_D.sample(spvDescriptorSet0.fp_t_tcb_DSmplr, t0).x;
}}
"
    );

    let out = try_narrow_half_textures(&msl).expect("should narrow fp_t_tcb_8 and fp_t_tcb_10");
    assert!(out.contains("texture2d<half> fp_t_tcb_8 [[id(0)]];"));
    assert!(out.contains("texture2d<half> fp_t_tcb_10 [[id(2)]];"));
    // fp_t_tcb_12 feeds float v6, fp_t_tcb_80 uses .read(), fp_t_tcb_D is depth2d.
    assert!(out.contains("texture2d<float> fp_t_tcb_12 [[id(4)]];"));
    assert!(out.contains("texture2d<float> fp_t_tcb_80 [[id(6)]];"));
    assert!(out.contains("depth2d<float> fp_t_tcb_D [[id(8)]];"));
    // v10 narrowed to half4 while v11 remains float4.
    assert!(out.contains("float4 v11;"));
    assert!(out.contains("half4 v10;"));
    // Half dm_bmix overloads injected.
    assert!(out.contains("dm_bmix(half4 r, half4 w, float4 k)"));
    assert!(out.contains("dm_bmix(half r, half w, float4 k)"));
}

#[test]
fn skips_when_no_texture_qualifies_or_identifier_prefix_differs() {
    let msl = "\
#include <metal_stdlib>
using namespace metal;
struct spvDescriptorSetBuffer0
{
    texture2d<float> fp_t_tcb_8 [[id(0)]];
    sampler fp_t_tcb_8Smplr [[id(1)]];
    texture2d<float> fp_t_tcb_80 [[id(2)]];
    sampler fp_t_tcb_80Smplr [[id(3)]];
};
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]])
{
    half v1;
    float4 v2;
    v2 = spvDescriptorSet0.fp_t_tcb_8.sample(spvDescriptorSet0.fp_t_tcb_8Smplr, float2(0.0f));
    v1 = half(spvDescriptorSet0.fp_t_tcb_80.gather(spvDescriptorSet0.fp_t_tcb_80Smplr, float2(0.0f)).x);
}
";
    assert!(try_narrow_half_textures(msl).is_none());
}

#[test]
fn preserves_float_for_fetch_variant_fb_ternary_while_narrowing_plain_textures() {
    let msl = format!(
        "{SAMPLE_HEADER}
static void dm_body_main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0, float4 fb0)
{{
    half v1, v2;
    float2 t0 = float2(0.5f, 0.5f);
    v1 = half((FX_0 == 0 ? fb0 : spvDescriptorSet0.fp_t_tcb_8.sample(spvDescriptorSet0.fp_t_tcb_8Smplr, t0)).x);
    v2 = half(spvDescriptorSet0.fp_t_tcb_10.sample(spvDescriptorSet0.fp_t_tcb_10Smplr, t0).x);
}}
"
    );

    let out = try_narrow_half_textures(&msl).expect("should narrow non-fetched fp_t_tcb_10");
    assert!(out.contains("texture2d<float> fp_t_tcb_8 [[id(0)]];"));
    assert!(out.contains("texture2d<half> fp_t_tcb_10 [[id(2)]];"));
}
