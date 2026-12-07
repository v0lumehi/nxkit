use super::atomic_float::try_lower_atomic_float;

#[test]
fn lowers_const_index_cas_to_simd_sum_atomic_float() {
    let src = "\
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]])
{
    do
    {
        v1851 = as_type<float>((*spvDescriptorSet0.cp_s0)._m0[32]);
        v1854 = (v1851 + v763);
        device atomic_uint* t65 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s0)._m0[32]);
        uint t66 = as_type<uint>(v1851); uint t66c = t66;
        while (!atomic_compare_exchange_weak_explicit(t65, &t66, as_type<uint>(v1854), memory_order_relaxed, memory_order_relaxed) && t66 == t66c) {}
        v1860 = t66;
        v1846 = (as_type<int>(v1860) != as_type<int>(v1851));
    } while (v1846);
    return;
}
";
    let out = try_lower_atomic_float(src).expect("should lower const-index float-add CAS");
    assert!(!out.contains("atomic_compare_exchange_weak_explicit"));
    assert!(out.contains("simd_sum(v763)"));
    assert!(out.contains("simd_is_first()"));
    assert!(out.contains("atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&(*spvDescriptorSet0.cp_s0)._m0[32]), dm_af_sum_0, memory_order_relaxed);"));
}

#[test]
fn lowers_dynamic_index_cas_with_repeated_setup() {
    let src = "\
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]])
{
    if ((!v1307))
    {
        do
        {
            v1358 = (as_type<int>((*spvDescriptorSet0.cp_c1)._m0[0][0]) + 4);
            v1362 = as_type<uint>(as_type<int>(as_type<uint>(v1358) >> 2u));
            v1367 = as_type<float>((*spvDescriptorSet0.cp_s0)._m0[as_type<int>(v1362)]);
            v1370 = (v1367 + v1284);
            v1379 = (as_type<int>((*spvDescriptorSet0.cp_c1)._m0[0][0]) + 4);
            v1383 = as_type<uint>(as_type<int>(as_type<uint>(v1379) >> 2u));
            device atomic_uint* t41 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s0)._m0[as_type<int>(v1383)]);
            uint t42 = as_type<uint>(v1367); uint t42c = t42;
            while (!atomic_compare_exchange_weak_explicit(t41, &t42, as_type<uint>(v1370), memory_order_relaxed, memory_order_relaxed) && t42 == t42c) {}
            v1388 = t42;
            v1350 = (as_type<int>(v1388) != as_type<int>(v1367));
        } while (v1350);
    }
}
";
    let out = try_lower_atomic_float(src).expect("should lower dynamic-index float-add CAS");
    assert!(!out.contains("atomic_compare_exchange_weak_explicit"));
    assert!(out.contains("int dm_af_idx_0 = as_type<int>(v1362);"));
    assert!(out.contains("float dm_af_val_0 = v1284;"));
    assert!(out.contains("simd_all(dm_af_idx_0 == simd_broadcast_first(dm_af_idx_0))"));
    assert!(out.contains("atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&(*spvDescriptorSet0.cp_s0)._m0[dm_af_idx_0]), dm_af_sum_0, memory_order_relaxed);"));
    assert!(out.contains("atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&(*spvDescriptorSet0.cp_s0)._m0[dm_af_idx_0]), dm_af_val_0, memory_order_relaxed);"));
}

#[test]
fn preserves_live_after_old_value_with_per_lane_atomic_float() {
    let src = "\
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]])
{
    do
    {
        v10 = as_type<float>((*spvDescriptorSet0.cp_s0)._m0[0]);
        v11 = (v15 + v10);
        device atomic_uint* t1 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s0)._m0[0]);
        uint t2 = as_type<uint>(v10); uint t2c = t2;
        while (!atomic_compare_exchange_weak_explicit(t1, &t2, as_type<uint>(v11), memory_order_relaxed, memory_order_relaxed) && t2 == t2c) {}
        v12 = t2;
        v13 = (as_type<int>(v12) != as_type<int>(v10));
    } while (v13);
    v20 = v10;
}
";
    let out = try_lower_atomic_float(src).expect("should lower live-after CAS");
    assert!(!out.contains("simd_sum"));
    assert!(out.contains("float dm_af_old_0 = atomic_fetch_add_explicit(reinterpret_cast<device atomic_float*>(&(*spvDescriptorSet0.cp_s0)._m0[0]), v15, memory_order_relaxed);"));
    assert!(out.contains("v10 = dm_af_old_0;"));
    assert!(out.contains("v12 = as_type<uint>(dm_af_old_0);"));
    assert!(out.contains("v13 = false;"));
}

#[test]
fn ignores_integer_cas_and_mismatched_buffer_or_index() {
    let int_claim = "\
    if ((!v18610))
    {
        v18617 = (v18587 + 1);
        v18623 = as_type<uint>(as_type<int>(as_type<uint>(v18486) >> 2u));
        device atomic_uint* t23 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s5)._m0[as_type<int>(v18623)]);
        uint t24 = 0u; uint t24c = t24;
        while (!atomic_compare_exchange_weak_explicit(t23, &t24, as_type<uint>(v18617), memory_order_relaxed, memory_order_relaxed) && t24 == t24c) {}
    }
";
    assert!(try_lower_atomic_float(int_claim).is_none());

    let non_add = "\
    do
    {
        v10 = as_type<float>((*spvDescriptorSet0.cp_s0)._m0[0]);
        v11 = (v10 * v15);
        device atomic_uint* t1 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s0)._m0[0]);
        uint t2 = as_type<uint>(v10); uint t2c = t2;
        while (!atomic_compare_exchange_weak_explicit(t1, &t2, as_type<uint>(v11), memory_order_relaxed, memory_order_relaxed) && t2 == t2c) {}
        v12 = t2;
        v13 = (as_type<int>(v12) != as_type<int>(v10));
    } while (v13);
";
    assert!(try_lower_atomic_float(non_add).is_none());

    let mismatch_buf = "\
    do
    {
        v10 = as_type<float>((*spvDescriptorSet0.cp_s0)._m0[0]);
        v11 = (v10 + v15);
        device atomic_uint* t1 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s1)._m0[0]);
        uint t2 = as_type<uint>(v10); uint t2c = t2;
        while (!atomic_compare_exchange_weak_explicit(t1, &t2, as_type<uint>(v11), memory_order_relaxed, memory_order_relaxed) && t2 == t2c) {}
        v12 = t2;
        v13 = (as_type<int>(v12) != as_type<int>(v10));
    } while (v13);
";
    assert!(try_lower_atomic_float(mismatch_buf).is_none());

    let mismatch_idx = "\
    do
    {
        v10 = as_type<float>((*spvDescriptorSet0.cp_s0)._m0[0]);
        v11 = (v10 + v15);
        device atomic_uint* t1 = reinterpret_cast<device atomic_uint*>(&(*spvDescriptorSet0.cp_s0)._m0[1]);
        uint t2 = as_type<uint>(v10); uint t2c = t2;
        while (!atomic_compare_exchange_weak_explicit(t1, &t2, as_type<uint>(v11), memory_order_relaxed, memory_order_relaxed) && t2 == t2c) {}
        v12 = t2;
        v13 = (as_type<int>(v12) != as_type<int>(v10));
    } while (v13);
";
    assert!(try_lower_atomic_float(mismatch_idx).is_none());
}
