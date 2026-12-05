//! Unit tests for fullscreen vertex/index buffer target coverage proofs.

use super::cover::*;

#[test]
fn f16_decodes_normals_subnormals_negatives_and_rejects_inf_nan() {
    assert_eq!(f16_to_f32(0x0000), Some(0.0));
    assert_eq!(f16_to_f32(0x8000), Some(-0.0));
    assert_eq!(f16_to_f32(0x3C00), Some(1.0));
    assert_eq!(f16_to_f32(0xBC00), Some(-1.0));
    assert_eq!(f16_to_f32(0x3800), Some(0.5));
    assert_eq!(f16_to_f32(0xB800), Some(-0.5));
    assert_eq!(f16_to_f32(0x0001), Some(2.0f32.powi(-24)));
    assert_eq!(f16_to_f32(0x7C00), None);
    assert_eq!(f16_to_f32(0x7E00), None);
}

#[test]
fn fullscreen_triangle_respects_cull_winding_and_viewport_flip() {
    // (-0.5, 0.5), (1.5, 0.5), (-0.5, -1.5) * 2 = (-1, 1), (3, 1), (-1, -3):
    // in NDC this is clockwise (ndc_cross < 0); with negative height viewport (lower-left NVN origin),
    // win_cross = -w*(-h)*ndc_cross < 0 => CCW in window coordinates (front when front_face == 1).
    let verts = [[-1.0, 1.0], [3.0, 1.0], [-1.0, -3.0]];
    assert!(ndc_verts_cover_quad(
        &verts,
        4,
        [0.0, 720.0, 1280.0, -720.0],
        2,
        1
    ));
    assert!(!ndc_verts_cover_quad(
        &verts,
        4,
        [0.0, 720.0, 1280.0, -720.0],
        2,
        0
    ));
    assert!(ndc_verts_cover_quad(
        &verts,
        4,
        [0.0, 0.0, 1280.0, 720.0],
        2,
        0
    ));
    assert!(!ndc_verts_cover_quad(
        &verts,
        4,
        [0.0, 0.0, 1280.0, 720.0],
        2,
        1
    ));
}

#[test]
fn two_triangle_quad_and_strip_cover_and_partial_rejects() {
    let strip = [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]];
    assert!(ndc_verts_cover_quad(
        &strip,
        5,
        [0.0, 0.0, 1280.0, 720.0],
        0,
        1
    ));
    let tris = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ];
    assert!(ndc_verts_cover_quad(
        &tris,
        4,
        [0.0, 0.0, 1280.0, 720.0],
        0,
        1
    ));
    let partial = [[-1.0, -1.0], [0.9, -1.0], [-1.0, 1.0]];
    assert!(!ndc_verts_cover_quad(
        &partial,
        4,
        [0.0, 0.0, 1280.0, 720.0],
        0,
        1
    ));
}
