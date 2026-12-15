use super::*;

fn enc_adrp(rd: u32, pc: u64, target: u64) -> u32 {
    let delta = ((target & !0xFFF) as i64 - (pc & !0xFFF) as i64) >> 12;
    let imm21 = (delta as u32) & 0x1F_FFFF;
    0x9000_0000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | (rd & 31)
}

fn enc_add(rd: u32, rn: u32, imm12: u64) -> u32 {
    0x9100_0000 | (((imm12 as u32) & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
}

fn enc_bl(pc: u64, target: u64) -> u32 {
    let delta = (target as i64 - pc as i64) >> 2;
    0x9400_0000 | ((delta as u32) & 0x03FF_FFFF)
}

fn words_to_bytes(ws: &[u32]) -> Vec<u8> {
    ws.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Encodes a stub `OodleLZ_Decompress` at `func_idx` that saves frame and reads `[sp+frame+24]` and `[sp+frame+40]`.
fn push_oodle_callee(ws: &mut Vec<u32>) -> usize {
    let start = ws.len();
    ws.push(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    ws.push(0xD101_03FF); // sub sp, sp, #0x40 (total frame = 0x50 = 80)
    // ldr x8, [sp, #80 + 24] -> uimm12 = 104 / 8 = 13
    ws.push(0xF940_03E8 | (13 << 10));
    // ldr w9, [sp, #80 + 40] -> uimm12 = 120 / 4 = 30
    ws.push(0xB940_03E9 | (30 << 10));
    ws.push(0xD65F_03C0); // ret
    start
}

#[test]
fn finds_decoder_via_string_referenced_in_body() {
    let base = 0x10_0000_0000u64;
    let text_off = 0x1000u64;
    let ro_off = 0x4000u64;
    let ro = b"\0OodleLZ_Decompress: bad input\0".to_vec();
    let str_va = base + ro_off + 1;
    let mut ws = Vec::new();
    let func_idx = push_oodle_callee(&mut ws);
    // Replace ret with adrp+add to string, then ret.
    ws.pop();
    let adrp_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_adrp(0, adrp_pc, str_va));
    ws.push(enc_add(0, 0, str_va & 0xFFF));
    ws.push(0xD65F_03C0);
    let text = words_to_bytes(&ws);
    let m = ModuleView {
        name: "main",
        base,
        text_offset: text_off,
        text: &text,
        rodata_offset: ro_off,
        rodata: &ro,
    };
    let found = find_decoder(&[m]).expect("found");
    assert_eq!(found.addr, base + text_off + (func_idx as u64) * 4);
    assert_eq!(found.how, "string-body");
}

/// Pokémon Scarlet's `OodleLZ_Decompress` (main+0xbec180) has an unconditional branch between its entry and its
/// string references and reads its stack arguments 121 words in. Before, the walk back stopped at the branch, and
/// the 14-argument signature took OpenSSL's `tls1_PRF` in its place.
#[test]
fn finds_decoder_whose_body_branches_before_its_string_and_stack_reads() {
    let base = 0x10_0000_0000u64;
    let text_off = 0x1000u64;
    let ro_off = 0x8000u64;
    let ro = b"\0OODLE ERROR : OodleLZ_Decompress: asked for len 0\0".to_vec();
    let str_va = base + ro_off + 1;
    let mut ws = vec![0xD65F_03C0]; // ret of the function before
    let func_idx = ws.len();
    ws.push(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    ws.push(0xD101_03FF); // sub sp, sp, #0x40 (frame 0x50)
    ws.push(0x1400_0002); // b +8, a branch in the body
    ws.push(0xD65F_03C0); // ret of an early exit
    ws.extend(std::iter::repeat_n(0xD503_201F, 110)); // nop
    ws.push(0xF940_03E8 | (13 << 10)); // ldr x8, [sp, #0x50 + 24]
    ws.push(0xB940_03E9 | (30 << 10)); // ldr w9, [sp, #0x50 + 40]
    let adrp_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_adrp(0, adrp_pc, str_va));
    ws.push(enc_add(0, 0, str_va & 0xFFF));
    ws.push(0xD65F_03C0);
    let text = words_to_bytes(&ws);
    let m = ModuleView {
        name: "main",
        base,
        text_offset: text_off,
        text: &text,
        rodata_offset: ro_off,
        rodata: &ro,
    };
    let found = find_decoder(&[m]).expect("found");
    assert_eq!(found.addr, base + text_off + (func_idx as u64) * 4);
    assert_eq!(found.how, "string-body");
}

#[test]
fn finds_decoder_via_wrapper_callsite_and_string() {
    let base = 0x10_0000_0000u64;
    let text_off = 0x1000u64;
    let ro_off = 0x4000u64;
    let ro = b"OodleLZ_Decompress failed\0".to_vec();
    let str_va = base + ro_off;
    let mut ws = Vec::new();
    let oodle_idx = push_oodle_callee(&mut ws);
    let oodle_va = base + text_off + (oodle_idx as u64) * 4;
    // Wrapper function calls BL oodle_va then references string.
    ws.push(0xA9BF_7BFD);
    let bl_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_bl(bl_pc, oodle_va));
    let adrp_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_adrp(1, adrp_pc, str_va));
    ws.push(enc_add(1, 1, str_va & 0xFFF));
    ws.push(0xD65F_03C0);
    let text = words_to_bytes(&ws);
    let m = ModuleView {
        name: "main",
        base,
        text_offset: text_off,
        text: &text,
        rodata_offset: ro_off,
        rodata: &ro,
    };
    let found = find_decoder(&[m]).expect("found");
    assert_eq!(found.addr, oodle_va);
    assert_eq!(found.how, "string-callsite");
}

#[test]
fn prefers_string_body_over_multi_arg_callee_inside_decoder() {
    let base = 0x10_0000_0000u64;
    let text_off = 0x1000u64;
    let ro_off = 0x4000u64;
    let ro = b"OodleLZ_Decompress about to DecodeSome\0".to_vec();
    let str_va = base + ro_off;
    let mut ws = Vec::new();
    let decode_some_idx = push_oodle_callee(&mut ws);
    let decode_some_va = base + text_off + (decode_some_idx as u64) * 4;
    // OodleLZ_Decompress itself reads stack slots, calls DecodeSome, then references its own error string.
    let decompress_idx = push_oodle_callee(&mut ws);
    let decompress_va = base + text_off + (decompress_idx as u64) * 4;
    ws.pop(); // drop ret of push_oodle_callee
    let bl_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_bl(bl_pc, decode_some_va));
    let adrp_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_adrp(0, adrp_pc, str_va));
    ws.push(enc_add(0, 0, str_va & 0xFFF));
    ws.push(0xD65F_03C0);
    let text = words_to_bytes(&ws);
    let m = ModuleView {
        name: "main",
        base,
        text_offset: text_off,
        text: &text,
        rodata_offset: ro_off,
        rodata: &ro,
    };
    let found = find_decoder(&[m]).expect("found");
    assert_eq!(found.addr, decompress_va);
    assert_eq!(found.how, "string-body");
}

#[test]
fn finds_decoder_via_fourteen_arg_signature_when_only_oodle_string_exists() {
    let base = 0x10_0000_0000u64;
    let text_off = 0x1000u64;
    let ro_off = 0x4000u64;
    let ro = b"some unreferenced Oodle marker\0".to_vec();
    let mut ws = Vec::new();
    let oodle_idx = push_oodle_callee(&mut ws);
    let oodle_va = base + text_off + (oodle_idx as u64) * 4;
    // Caller sets x4=1, x5=0, x6=0, x7=0, stp xzr, xzr, [sp], str xzr, [sp, #16], mov w8, #3, str w8, [sp, #40], bl
    ws.push(0x5280_0024); // mov w4, #1
    ws.push(0xAA1F_03E5); // mov x5, xzr
    ws.push(0xAA1F_03E6); // mov x6, xzr
    ws.push(0xAA1F_03E7); // mov x7, xzr
    ws.push(0xA900_7FFF); // stp xzr, xzr, [sp]
    ws.push(0xF900_0BFF); // str xzr, [sp, #16]
    ws.push(0x5280_0068); // mov w8, #3
    ws.push(0xB900_2BE8); // str w8, [sp, #40] (40/4 = 10)
    let bl_pc = base + text_off + (ws.len() as u64) * 4;
    ws.push(enc_bl(bl_pc, oodle_va));
    ws.push(0xD65F_03C0);
    let text = words_to_bytes(&ws);
    let m = ModuleView {
        name: "main",
        base,
        text_offset: text_off,
        text: &text,
        rodata_offset: ro_off,
        rodata: &ro,
    };
    let found = find_decoder(&[m]).expect("found");
    assert_eq!(found.addr, oodle_va);
    assert_eq!(found.how, "signature-callsite");
}

#[test]
fn returns_none_when_no_oodle_is_present() {
    let text = words_to_bytes(&[0xD65F_03C0]);
    let m = ModuleView {
        name: "main",
        base: 0x10_0000_0000,
        text_offset: 0x1000,
        text: &text,
        rodata_offset: 0x2000,
        rodata: b"no compression library here\0",
    };
    assert_eq!(find_decoder(&[m]), None);
}
