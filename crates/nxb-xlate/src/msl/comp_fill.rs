//! Post-translation compute pass that parallelizes `[1, 1, 1]` serial 16-byte-block zero-fill loops.
//!
//! Some console compute dispatches launch a single thread (`[1, 1, 1]`) with a 4x unrolled
//! `do/while` + tail loop that zeroes `16 * N` bytes in a single storage buffer (`0u`).
//! Lowering the pattern to a grid-strided vectorized `packed_uint4` loop across 64 x 256 threads
//! keeps exact buffer bounds while saturating all GPU memory/compute units.

const KERNEL_SIG: &str =
    "kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]])";
const PAR_THREADGROUP: [u32; 3] = [256, 1, 1];
/// Workgroup count on X used when dispatching a parallelized zero-fill compute shader.
pub const PAR_FILL_GRID_X: u32 = 64;

/// Parallelizes an eligible `[1, 1, 1]` serial buffer-zeroing compute kernel to `[256, 1, 1]`.
pub fn try_parallel_zero_fill(msl: &str, local_size: [u32; 3]) -> Option<(String, [u32; 3])> {
    if local_size != [1, 1, 1] || has_disallowed_token(msl) {
        return None;
    }

    let lines: Vec<&str> = msl.lines().collect();
    let (buf_name, block_ty) = find_single_rw_uint_buf(&lines)?;
    if !is_uint_flex_block(&lines, block_ty) {
        return None;
    }

    let sig_idx = lines.iter().position(|l| l.trim() == KERNEL_SIG)?;
    let body_open = sig_idx + 1;
    if lines.get(body_open).map(|l| l.trim()) != Some("{") {
        return None;
    }
    let body_close = find_matching_brace(&lines, body_open)?;
    let body = &lines[body_open + 1..body_close];

    if has_helper_call(body) || !verify_all_buf_accesses_are_zero_stores(body, buf_name) {
        return None;
    }

    let (count_var, count_expr) = extract_count_and_early_guard(body, buf_name)?;
    verify_unrolled_zero_fill_body(body, count_var, buf_name)?;

    let mut out: Vec<String> = lines[..sig_idx].iter().map(|s| (*s).to_string()).collect();
    out.push(
        "kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], \
         uint3 gl_GlobalInvocationID [[thread_position_in_grid]], \
         uint3 gl_NumWorkGroups [[threadgroups_per_grid]])"
            .to_string(),
    );
    out.push("{".to_string());
    out.push(format!("    int dm_n = {count_expr};"));
    out.push(format!(
        "    int dm_stride = int(gl_NumWorkGroups.x * {}u);",
        PAR_THREADGROUP[0]
    ));
    out.push(format!(
        "    device packed_uint4* dm_dst = (device packed_uint4*)(*spvDescriptorSet0.{buf_name})._m0;"
    ));
    out.push(
        "    for (int dm_i = int(gl_GlobalInvocationID.x); dm_i < dm_n; dm_i += dm_stride)"
            .to_string(),
    );
    out.push("    {".to_string());
    out.push("        dm_dst[dm_i] = packed_uint4(0u);".to_string());
    out.push("    }".to_string());
    out.push("}".to_string());
    out.extend(lines[body_close + 1..].iter().map(|s| (*s).to_string()));

    let mut joined = out.join("\n");
    if msl.ends_with('\n') {
        joined.push('\n');
    }
    Some((joined, PAR_THREADGROUP))
}

fn has_disallowed_token(msl: &str) -> bool {
    const FORBIDDEN: [&str; 9] = [
        "thread_position",
        "threadgroup_position",
        "simd_",
        "threadgroup",
        "atomic",
        "texture",
        "sampler",
        "dm_gmem",
        "image",
    ];
    FORBIDDEN.iter().any(|tok| msl.contains(tok))
}

fn find_single_rw_uint_buf<'a>(lines: &[&'a str]) -> Option<(&'a str, &'a str)> {
    let start = lines
        .iter()
        .position(|l| l.trim() == "struct spvDescriptorSetBuffer0")?;
    let open = start + 1;
    if lines.get(open).map(|l| l.trim()) != Some("{") {
        return None;
    }
    let close = lines[open + 1..].iter().position(|l| l.trim() == "};")?;
    let mut found: Option<(&'a str, &'a str)> = None;
    for &raw in &lines[open + 1..open + 1 + close] {
        let t = raw.trim();
        let Some(rest) = t.strip_prefix("device ") else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        let (block_ptr, after_star) = rest.split_once('*')?;
        let block_ty = block_ptr.trim();
        let buf_name = after_star.split_whitespace().next()?;
        if block_ty.is_empty() || buf_name.is_empty() || !t.contains("[[id(") {
            return None;
        }
        found = Some((buf_name, block_ty));
    }
    found
}

fn is_uint_flex_block(lines: &[&str], block_ty: &str) -> bool {
    let hdr = format!("struct {block_ty} {{");
    let Some(pos) = lines.iter().position(|l| l.trim() == hdr) else {
        return false;
    };
    lines.get(pos + 1).map(|l| l.trim()) == Some("uint _m0[1];")
        && lines.get(pos + 2).map(|l| l.trim()) == Some("};")
}

fn find_matching_brace(lines: &[&str], open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (i, &l) in lines.iter().enumerate().skip(open_idx) {
        let t = l.trim();
        depth += t.bytes().filter(|&b| b == b'{').count();
        depth = depth.saturating_sub(t.bytes().filter(|&b| b == b'}').count());
        if depth == 0 {
            return Some(i);
        }
    }
    None
}

fn has_helper_call(body: &[&str]) -> bool {
    body.iter().any(|l| {
        let b = l.as_bytes();
        let mut i = 0;
        while i + 3 < b.len() {
            if b[i] == b'f'
                && b[i + 1] == b'n'
                && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
                && b[i + 2].is_ascii_digit()
            {
                let mut j = i + 3;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                if b.get(j) == Some(&b'(') {
                    return true;
                }
            }
            i += 1;
        }
        false
    })
}

fn is_zero_store_line<'a>(t: &'a str, buf_name: &str) -> Option<&'a str> {
    let prefix = format!("(*spvDescriptorSet0.{buf_name})._m0[");
    let after = t.strip_prefix(&prefix)?;
    let (idx_expr, tail) = after.rsplit_once("] = 0u;")?;
    if !tail.is_empty() || idx_expr.contains(buf_name) {
        return None;
    }
    Some(idx_expr)
}

fn verify_all_buf_accesses_are_zero_stores(body: &[&str], buf_name: &str) -> bool {
    let needle = format!("spvDescriptorSet0.{buf_name}");
    let mut store_count = 0usize;
    for &raw in body {
        let t = raw.trim();
        if t.contains(&needle) {
            if is_zero_store_line(t, buf_name).is_none() {
                return false;
            }
            store_count += 1;
        }
    }
    store_count == 28
}

fn parse_v_ident(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0] == b'v' && b[1..].iter().all(u8::is_ascii_digit)
}

fn expr_uses_only_cbuf_or_lits(expr: &str, buf_name: &str) -> bool {
    if expr.contains(buf_name) {
        return false;
    }
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'v'
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1
                && j < bytes.len().saturating_add(1)
                && bytes
                    .get(j)
                    .is_none_or(|&c| !(c.is_ascii_alphanumeric() || c == b'_'))
            {
                return false;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    true
}

fn extract_count_and_early_guard<'a>(
    body: &[&'a str],
    buf_name: &str,
) -> Option<(&'a str, &'a str)> {
    let mut assigns: Vec<(&'a str, &'a str)> = Vec::new();
    for (idx, &raw) in body.iter().enumerate() {
        let t = raw.trim();
        if let Some((lhs, rhs_semi)) = t.split_once(" = ")
            && let Some(rhs) = rhs_semi.strip_suffix(';')
            && parse_v_ident(lhs)
        {
            assigns.push((lhs, rhs));
            continue;
        }
        if t.starts_with("if ") {
            if assigns.len() < 2 {
                return None;
            }
            let (guard_var, guard_rhs) = assigns[assigns.len() - 1];
            let (count_var, count_expr) = assigns[assigns.len() - 2];
            if guard_rhs != format!("(0 < {count_var})") {
                return None;
            }
            if !expr_uses_only_cbuf_or_lits(count_expr, buf_name) {
                return None;
            }
            if t != format!("if ((!{guard_var}))") {
                return None;
            }
            if body.get(idx + 1).map(|l| l.trim()) != Some("{")
                || body.get(idx + 2).map(|l| l.trim()) != Some("return;")
                || body.get(idx + 3).map(|l| l.trim()) != Some("}")
            {
                return None;
            }
            return Some((count_var, count_expr));
        }
    }
    None
}

fn verify_unrolled_zero_fill_body(body: &[&str], count_var: &str, buf_name: &str) -> Option<()> {
    let do_pos = body.iter().position(|l| l.trim() == "do")?;
    let while_pos = body[do_pos + 1..]
        .iter()
        .position(|l| l.trim().starts_with("} while ("))
        .map(|off| do_pos + 1 + off)?;
    let loop_body = &body[do_pos + 1..while_pos];

    let loop_stores: usize = loop_body
        .iter()
        .filter(|l| is_zero_store_line(l.trim(), buf_name).is_some())
        .count();
    if loop_stores != 16 {
        return None;
    }

    // Verify 4x loop step (`+ 4`) and bound (`count_var + (-3)`).
    let mut step_vars: Vec<&str> = Vec::new();
    for &raw in loop_body {
        let t = raw.trim();
        if let Some((lhs, rhs_semi)) = t.split_once(" = ")
            && let Some(rhs) = rhs_semi.strip_suffix(';')
            && let Some(base) = rhs.strip_prefix('(').and_then(|r| r.strip_suffix(" + 4)"))
            && parse_v_ident(lhs)
            && parse_v_ident(base)
        {
            step_vars.push(lhs);
        }
    }
    let bound_expr = format!("({count_var} + (-3))");
    let mut bound_vars: Vec<&str> = Vec::new();
    for &raw in &body[..do_pos] {
        let t = raw.trim();
        if let Some((lhs, rhs_semi)) = t.split_once(" = ")
            && rhs_semi.strip_suffix(';') == Some(bound_expr.as_str())
        {
            bound_vars.push(lhs);
        }
    }
    let has_bound = bound_vars.iter().any(|bv| {
        step_vars.iter().any(|sv| {
            let expected_cmp = format!("({sv} >= {bv});");
            loop_body.iter().any(|l| l.trim().ends_with(&expected_cmp))
        })
    });
    if !has_bound {
        return None;
    }

    // Verify 2x tail (`8` zero stores) and 1x tail (`4` zero stores).
    let after_loop = &body[while_pos + 1..];
    let tail_if = after_loop
        .iter()
        .position(|l| l.trim().starts_with("if "))?;
    let tail_close = find_matching_brace(after_loop, tail_if + 1)?;
    let tail2_stores: usize = after_loop[tail_if + 2..tail_close]
        .iter()
        .filter(|l| is_zero_store_line(l.trim(), buf_name).is_some())
        .count();
    if tail2_stores != 8 {
        return None;
    }

    let final_tail = &after_loop[tail_close + 1..];
    let tail1_if = final_tail
        .iter()
        .position(|l| l.trim().starts_with("if "))?;
    let tail1_close = find_matching_brace(final_tail, tail1_if + 1)?;
    if final_tail.get(tail1_if + 2).map(|l| l.trim()) != Some("return;") {
        return None;
    }
    let tail1_stores: usize = final_tail[tail1_close + 1..]
        .iter()
        .filter(|l| is_zero_store_line(l.trim(), buf_name).is_some())
        .count();
    if tail1_stores != 4 || final_tail.last().map(|l| l.trim()) != Some("return;") {
        return None;
    }
    Some(())
}
