//! Unit tests for fragment shader FP16 lowering ([`super::frag_fp16`]).

use std::fmt::Write as _;

use super::frag_fp16::try_lower_frag_fp16;

fn make_shader(extra_decls: &str, body_stmts: &str, tail_stmts: &str, count: usize) -> String {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct main0_in { float4 locn0 [[user(locn0)]]; float4 position [[position]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in, texture2d<float> t0_tex, sampler s0, float4 fb0) {\n",
    );
    for i in 0..count {
        let _ = writeln!(s, "    float v{i};");
    }
    s.push_str(extra_decls);
    for i in 0..count {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str("    for (int i = 0; i < 4; i++) {\n");
    s.push_str(body_stmts);
    s.push_str("    }\n");
    s.push_str(tail_stmts);
    s.push_str(
        "}\nfragment main0_out main0_f(main0_in in [[stage_in]]) { main0_out o; return o; }\n",
    );
    s
}

#[test]
fn skips_body_gmem_and_small_shaders_allows_helper_gmem_and_loop_free() {
    let gmem_in_body = make_shader(
        "",
        "        v10 = dm_gmem_load();\n",
        "    v1 = v10;\n",
        300,
    );
    assert!(try_lower_frag_fp16(&gmem_in_body).is_none());

    let small = make_shader("", "        v10 = v0 * 0.5f;\n", "    v1 = v10;\n", 100);
    assert!(try_lower_frag_fp16(&small).is_none());

    // Helper dm_gmem outside dm_body_main0 + lm0 float load lowers safely, pinning helper args & out.*.
    let mut helper_gmem = String::from(
        "static int fn1(int a, thread uint (&lm0)[7]) { return a + int(dm_gmem_addr); }\n\
         void dm_body_main0(thread main0_out& out) {\n\
         uint lm0[7] = {};\n",
    );
    for i in 0..260 {
        let _ = writeln!(helper_gmem, "    float v{i};");
    }
    let _ = writeln!(helper_gmem, "    int v900;");
    let _ = writeln!(helper_gmem, "    v900 = fn1(1, lm0);");
    let _ = writeln!(helper_gmem, "    v10 = as_type<float>(lm0[5]);");
    let _ = writeln!(helper_gmem, "    v11 = v10 * 0.5f;");
    let _ = writeln!(helper_gmem, "    out.out0.x = v11;");
    helper_gmem.push_str("}\n");
    let out = try_lower_frag_fp16(&helper_gmem).expect("helper dm_gmem & loop-free must lower");
    assert!(out.contains("half v10;"), "{out}");
    assert!(out.contains("out.out0.x = v11;"), "{out}");
}

#[test]
fn lowers_loop_body_while_pinning_coords_and_post_loop_epilogue() {
    // v600=vpos, v601=vc0, v602=vc1, v603=vr, v604=floor_arg, v605=out_var
    let extra = "    float v600, v601, v602, v604, v605;\n    float4 v603;\n";
    let body = concat!(
        "        v600 = in.position.x;\n",
        "        v601 = v600 * 0.5f;\n",
        "        v602 = dfdx(v601);\n",
        "        float2 t0 = float2(v601, v602);\n",
        "        v603 = t0_tex.sample(s0, t0);\n",
        "        v200 = v603.x * in.locn0.x + (*spvDescriptorSet0.u0)._m0[0];\n",
        "        v201 = v200 * 1e-6f + -2e-6f;\n",
        "        v202 = float(floor(v604));\n",
        "        v206 = fb0.x * 0.5f;\n",
    );
    let tail = "    v204 = v201 + 1.0f;\n    v605 = v204 * 0.5f;\n    out.out0.x = v605;\n";
    let src = make_shader(extra, body, tail, 300);
    let out = try_lower_frag_fp16(&src).expect("should lower eligible shader");

    // Loop shading ALU lower to half, clamping tiny literals.
    assert!(out.contains("half v200;"), "{out}");
    assert!(out.contains("half v201;"), "{out}");
    assert!(out.contains("6.1035e-5h"), "{out}");
    assert!(out.contains("-6.1035e-5h"), "{out}");
    assert!(out.contains("half(in.locn0.x)"), "{out}");
    assert!(
        out.contains("half((*spvDescriptorSet0.u0)._m0[0])"),
        "{out}"
    );
    assert!(out.contains("half4(fb0).x"), "{out}");

    // Sample coord chain, floor() arg, and post-loop epilogue stay float.
    assert!(out.contains("float v600, v601, v602, v604, v605;"), "{out}");
    assert!(out.contains("float v204;"), "{out}");
    assert!(out.contains("v204 = float(v201) + 1.0f;"), "{out}");
    assert!(out.contains("v605 = v204 * 0.5f;"), "{out}");
    assert!(out.contains("out.out0.x = v605;"), "{out}");
}

#[test]
fn handles_bitcasts_subscripts_and_huge_literals() {
    // v600=vec, v601=dw, v602=bitcast, v603=huge, v604=huge_res, v610..v612=ints
    let extra = "    float4 v600;\n    float v601, v602, v603, v604;\n    int v610, v611, v612;\n";
    let body = concat!(
        "        v601 = as_type<float>(dw0.x);\n",
        "        v200 = v601 * 0.25f + v600[1];\n",
        "        v602 = as_type<float>(dw1.y);\n",
        "        v610 = as_type<int>(v602);\n",
        "        v611 = v610;\n",
        "        v612 = v611 & 255;\n",
        "        v603 = v0 * 75000.0f;\n",
        "        v604 = v603 + 1.0f;\n",
        "        v600[0] = v200;\n",
    );
    let tail = "    v205 = v604;\n";
    let src = make_shader(extra, body, tail, 520);
    let out = try_lower_frag_fp16(&src).expect("should lower");

    // Non-bitwise dw load lowers to half and wraps as_type<float> in half(...).
    assert!(out.contains("half v601;"), "{out}");
    assert!(out.contains("v601 = half(as_type<float>(dw0.x));"), "{out}");
    // Vector stays half4 and subscript writes stay half cleanly.
    assert!(out.contains("half4 v600;"), "{out}");
    assert!(out.contains("v600[0] = v200;"), "{out}");
    // True bitcast feeding bitwise op stays float.
    assert!(out.contains("v602 = as_type<float>(dw1.y);"), "{out}");
    // Huge literal seeds fwd taint -> v603 & v604 stay float.
    assert!(out.contains("v603 = float(v0) * 75000.0f;"), "{out}");
    assert!(out.contains("v604 = v603 + 1.0f;"), "{out}");
}

#[test]
fn wraps_subscript_inside_half_cast_when_vec_is_fp32() {
    let extra = "    float4 v600;\n";
    let body = concat!(
        "        v600 = float4(0.5f, 0.25f, 0.1f, 1.0f);\n",
        "        v200 = v600[2] * 0.5f;\n",
        "        float2 t0 = float2(v600.x, v600.y);\n",
        "        v202 = t0_tex.sample(s0, t0).x;\n",
    );
    let src = make_shader(extra, body, "    v201 = v200;\n", 520);
    let out = try_lower_frag_fp16(&src).expect("should lower");
    assert!(out.contains("float4 v600;"), "{out}");
    assert!(out.contains("v200 = half(v600[2]) * 0.5h;"), "{out}");
}

#[test]
fn pins_coord_selectors_across_bool_comparisons() {
    let extra = "    float v600, v601, v602;\n    bool v610;\n";
    let body = concat!(
        "        v600 = v10 * 0.25f;\n",
        "        v601 = v600 + 0.001f;\n",
        "        v610 = (v601 >= 0.5f);\n",
        "        v602 = (v610 ? v11 : 0.0f);\n",
        "        float2 t0 = float2(v602, v12);\n",
        "        v200 = t0_tex.sample(s0, t0).x;\n",
    );
    let src = make_shader(extra, body, "    v201 = v200;\n", 300);
    let out = try_lower_frag_fp16(&src).expect("should lower");
    assert!(out.contains("float v600, v601, v602;"), "{out}");
    assert!(out.contains("float v10;"), "{out}");
    assert!(out.contains("v600 = v10 * 0.25f;"), "{out}");
    assert!(out.contains("v601 = v600 + 0.001f;"), "{out}");
}

#[test]
fn pins_loop_free_divisions_and_1hop_consumers_to_fp32() {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct main0_in { float4 position [[position]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in) {\n",
    );
    for i in 0..270 {
        let _ = writeln!(s, "    float v{i};");
    }
    for i in 0..270 {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str(
        "    v260 = abs(v10);\n\
         v261 = abs(v11);\n\
         v262 = max(v260, v261);\n\
         v263 = min(v260, v261);\n\
         v264 = (1.0f / v262);\n\
         v265 = (v263 * v264);\n\
         v266 = (v20 * 0.5f);\n\
         v268 = log2(v12);\n\
         v269 = exp2(v268 * 2.0f);\n\
         out.out0 = float4(v265, v267, v269, 1.0f);\n\
         }\nfragment main0_out main0_f(main0_in in [[stage_in]]) { main0_out o; return o; }\n",
    );
    let out = try_lower_frag_fp16(&s).expect("loop-free shader with unrelated ALU should lower");
    assert!(out.contains("half v20;"), "{out}");
    assert!(out.contains("half v266;"), "{out}");
    assert!(out.contains("float v262;"), "{out}");
    assert!(out.contains("float v263;"), "{out}");
    assert!(out.contains("float v264;"), "{out}");
    assert!(out.contains("float v265;"), "{out}");
    assert!(out.contains("v12 = 12.0f;"), "{out}");
    assert!(out.contains("v268 = 268.0f;"), "{out}");
    assert!(out.contains("v264 = (1.0f / v262);"), "{out}");
    assert!(out.contains("v268 = log2(v12);"), "{out}");
}

#[test]
fn wraps_cbuf_load_with_trailing_component_swizzle() {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct support_buffer_block { float4 _m5[4]; };\n\
         struct spvDescriptorSetBuffer0 { constant support_buffer_block* support_buffer [[id(0)]]; };\n\
         struct main0_in { float4 position [[position]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in, constant spvDescriptorSetBuffer0& spvDescriptorSet0) {\n",
    );
    for i in 0..270 {
        let _ = writeln!(s, "    float v{i};");
    }
    for i in 0..270 {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str(
        "    v260 = (*spvDescriptorSet0.support_buffer)._m5[0].x;\n\
         v261 = (v260 * 0.5f);\n\
         out.out0 = float4(v261, 0.0f, 0.0f, 1.0f);\n\
         }\nfragment main0_out main0_f(main0_in in [[stage_in]], constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]]) { main0_out o; return o; }\n",
    );
    let out = try_lower_frag_fp16(&s).expect("should lower with swizzled cbuf load");
    assert!(
        out.contains("half((*spvDescriptorSet0.support_buffer)._m5[0].x)"),
        "{out}"
    );
    assert!(
        !out.contains("half((*spvDescriptorSet0.support_buffer)._m5[0]).x"),
        "{out}"
    );
}

#[test]
fn lowers_loop_free_fma_chain_and_keeps_gather_and_div_fp32() {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct main0_in { float4 position [[position]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in, texture2d<float> t0_tex, sampler s0) {\n",
    );
    for i in 0..260 {
        let _ = writeln!(s, "    float v{i};");
    }
    for i in 0..260 {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str(
        "    float2 t0 = float2(in.position.x, in.position.y);\n\
         v250 = t0_tex.gather(s0, t0, int2(0, 0), component::x).x;\n\
         v251 = v250 * 2.0f;\n\
         v252 = fma(v10, v11, v12);\n\
         v253 = fma(v20, 0.5f, v13);\n\
         v254 = (v253 / v14);\n\
         v255 = exp2(v254);\n\
         v256 = v252 * 0.5f;\n\
         out.out0 = float4(v251, v255, v256, 1.0f);\n\
         }\nfragment main0_out main0_f(main0_in in [[stage_in]]) { main0_out o; return o; }\n",
    );
    let out = try_lower_frag_fp16(&s).expect("loop-free shader with unrelated ALU must lower");
    assert!(out.contains("float v250;"), "{out}");
    assert!(out.contains("float v251;"), "{out}");
    assert!(out.contains("half v10;"), "{out}");
    assert!(out.contains("half v252;"), "{out}");
    assert!(out.contains("float v20;"), "{out}");
    assert!(out.contains("float v253;"), "{out}");
    assert!(out.contains("float v14;"), "{out}");
    assert!(out.contains("float v254;"), "{out}");
    assert!(out.contains("float v255;"), "{out}");
}

#[test]
fn loop_free_protects_4hop_dot_rsqrt_and_unclamped_exp2_while_lowering_unrelated_fma() {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct main0_in { float4 position [[position]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in) {\n",
    );
    for i in 0..270 {
        let _ = writeln!(s, "    float v{i};");
    }
    for i in 0..270 {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str(
        "    v240 = (-v10);\n\
         v241 = (v11 + v240);\n\
         v242 = (v241 * v241);\n\
         v243 = fma(v12, v12, v242);\n\
         v244 = fma(v13, v13, v243);\n\
         v245 = rsqrt(v244);\n\
         v250 = exp2(v14);\n\
         v251 = (v250 * 100.0f);\n\
         v252 = clamp(v251, 0.0f, 1.0f);\n\
         v253 = (v252 * 0.5f);\n\
         v254 = fma(v30, 0.25f, 0.1f);\n\
         v255 = v253;\n\
         v256 = v254;\n\
         out.out0 = float4(v251, v255, v256, v245);\n\
         }\nfragment main0_out main0_f(main0_in in [[stage_in]]) { main0_out o; return o; }\n",
    );
    let out = try_lower_frag_fp16(&s).expect("loop-free bounded guards shader should lower");
    // 4-hop backward chain into rsqrt keeps hop-4 v11/v240..v245 FP32, while hop-5 input v10 is untouched.
    assert!(out.contains("v240 = (-float(v10));"), "{out}");
    assert!(out.contains("v241 = (v11 + v240);"), "{out}");
    assert!(out.contains("v245 = rsqrt(v244);"), "{out}");
    // Unclamped exp2 stays FP32 until clamp stops forward propagation.
    assert!(out.contains("v250 = exp2(v14);"), "{out}");
    assert!(out.contains("v251 = (v250 * 100.0f);"), "{out}");
    assert!(out.contains("v252 = clamp(v251, 0.0f, 1.0f);"), "{out}");
    assert!(out.contains("v253 = (half(v252) * 0.5h);"), "{out}");
    assert!(out.contains("half v30;"), "{out}");
    assert!(out.contains("half v254;"), "{out}");
}

#[test]
fn texturecube_coord_and_lod_pin_1hop_without_tainting_normal_and_roughness_textures() {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct spvDescriptorSetBuffer0 {\n\
             texture2d<float> fp_t_norm [[id(0)]];\n\
             sampler fp_t_normSmplr [[id(1)]];\n\
             texture2d<float> fp_t_rough [[id(2)]];\n\
             sampler fp_t_roughSmplr [[id(3)]];\n\
             texturecube<float> fp_t_cube [[id(4)]];\n\
             sampler fp_t_cubeSmplr [[id(5)]];\n\
             sampler fp_t_cubeSmplr_w [[id(6)]];\n\
             constant void* dm_border [[id(7)]];\n\
         };\n\
         struct main0_in { float4 position [[position]]; float2 uv0 [[user(locn0)]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in, constant spvDescriptorSetBuffer0& spvDescriptorSet0) {\n",
    );
    for i in 0..270 {
        let _ = writeln!(s, "    float v{i};");
    }
    s.push_str("    float2 v270;\n");
    for i in 0..270 {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str(
        "    float2 t0 = in.uv0;\n\
         v270 = spvDescriptorSet0.fp_t_norm.sample(spvDescriptorSet0.fp_t_normSmplr, t0).xy;\n\
         v200 = v270[0];\n\
         v201 = v270[1];\n\
         v202 = fma(v200, 2.0f, -1.0f);\n\
         v203 = fma(v201, 2.0f, -1.0f);\n\
         v210 = spvDescriptorSet0.fp_t_rough.sample(spvDescriptorSet0.fp_t_roughSmplr, t0).x;\n\
         v211 = max(v210, 0.04f);\n\
         v212 = fma(v211, 6.0f, 0.5f);\n\
         float3 t1 = float3(v202, v203, 0.5f);\n\
         v220 = dm_bs(spvDescriptorSet0.fp_t_cube.sample(spvDescriptorSet0.fp_t_cubeSmplr, t1, level(v212)), spvDescriptorSet0.dm_border, 0u, spvDescriptorSet0.fp_t_cube, spvDescriptorSet0.fp_t_cubeSmplr_w, t1, level(v212)).x;\n\
         out.out0 = float4(v220, 0.0f, 0.0f, 1.0f);\n\
         }\nfragment main0_out main0_f(main0_in in [[stage_in]], constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]]) { main0_out o; return o; }\n",
    );
    let out = try_lower_frag_fp16(&s).expect("cubemap + lod shader should lower");
    // Immediate cubemap dir (v202, v203) and level arg (v212) stay FP32 (1-hop pin)...
    assert!(out.contains("float v202;"), "{out}");
    assert!(out.contains("float v203;"), "{out}");
    assert!(out.contains("float v212;"), "{out}");
    // ...while upstream normal/roughness chains drop to half without being transitively tainted.
    assert!(out.contains("half2 v270;"), "{out}");
    assert!(out.contains("half v200;"), "{out}");
    assert!(out.contains("half v201;"), "{out}");
    assert!(out.contains("half v210;"), "{out}");
    assert!(out.contains("half v211;"), "{out}");
}

#[test]
fn texture2d_uv_and_gradient_still_taint_transitively() {
    let mut s = String::from(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         struct spvDescriptorSetBuffer0 {\n\
             texture2d<float> fp_t_2d [[id(0)]];\n\
             sampler fp_t_2dSmplr [[id(1)]];\n\
         };\n\
         struct main0_in { float4 position [[position]]; };\n\
         struct main0_out { float4 out0 [[color(0)]]; };\n\
         void dm_body_main0(thread main0_out& out, main0_in in, constant spvDescriptorSetBuffer0& spvDescriptorSet0) {\n",
    );
    for i in 0..270 {
        let _ = writeln!(s, "    float v{i};");
    }
    for i in 0..270 {
        let _ = writeln!(s, "    v{i} = {i}.0f;");
    }
    s.push_str(
        "    v250 = (v10 * 0.5f);\n\
         v251 = (v250 + 0.1f);\n\
         v252 = (v20 * 0.25f);\n\
         float2 t0 = float2(v251, 0.5f);\n\
         v260 = spvDescriptorSet0.fp_t_2d.sample(spvDescriptorSet0.fp_t_2dSmplr, t0, gradient2d(float2(v252, 0.0f), float2(0.0f, 0.1f))).x;\n\
         out.out0 = float4(v260, 0.0f, 0.0f, 1.0f);\n\
         }\nfragment main0_out main0_f(main0_in in [[stage_in]], constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]]) { main0_out o; return o; }\n",
    );
    let out = try_lower_frag_fp16(&s).expect("2d uv + gradient shader should lower");
    for v in [
        "float v10;",
        "float v20;",
        "float v250;",
        "float v251;",
        "float v252;",
    ] {
        assert!(out.contains(v), "expected {v} in FP32\n{out}");
    }
}
