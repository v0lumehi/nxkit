//! Unreal Engine 3 shader caches and packages with zlib chunks against the reference.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use nxb_model::sha256;
use nxb_split::ue3;

fn rows(d: &[u8]) -> String {
    let body = if d.starts_with(&[0xc1, 0x83, 0x2a, 0x9e]) {
        ue3::body(d, "/x").unwrap()
    } else {
        d.to_vec()
    };
    ue3::shaders(&body, "/x")
        .unwrap()
        .iter()
        .map(|f| {
            format!(
                "{}\t{}\t{}\t{}\n",
                f.place,
                f.stage,
                &sha256(&f.ctl).to_hex()[..16],
                &sha256(&f.code).to_hex()[..16]
            )
        })
        .collect()
}

#[test]
fn global_cache() {
    let d = include_bytes!("data/ue3_cache.bin");
    assert!(ue3::is_ue3(d));
    assert_eq!(rows(d), include_str!("data/ue3_cache.exp"));
}

#[test]
fn package_with_zlib_and_stored_blocks() {
    let d = include_bytes!("data/ue3_package.bin");
    assert!(ue3::is_ue3(d));
    assert_eq!(rows(d), include_str!("data/ue3_package.exp"));
}

#[test]
fn oodle_blocks_are_unsupported() {
    let mut d = include_bytes!("data/ue3_package.bin").to_vec();
    // the first block's zlib header byte becomes something else
    let at = d.windows(2).position(|w| w == [0x78, 0x9c]).unwrap();
    d[at] = 0x8c;
    assert!(matches!(
        ue3::body(&d, "/x"),
        Err(nxb_split::SplitError::Unsupported(_))
    ));
}

fn synthetic_ue3_package(block: &[u8], raw_len: usize) -> Vec<u8> {
    let mut pkg = Vec::new();
    // 16-byte header with UE3 package magic
    pkg.extend_from_slice(&[0xc1, 0x83, 0x2a, 0x9e, 0x01, 0x00, 0x00, 0x00]);
    pkg.extend_from_slice(&[0; 8]);
    // 1 compressed chunk header: tag, block_size, comp_size, uncomp_size
    pkg.extend_from_slice(&[0xc1, 0x83, 0x2a, 0x9e]);
    pkg.extend_from_slice(&(raw_len as u32).to_le_bytes());
    pkg.extend_from_slice(&(block.len() as u32).to_le_bytes());
    pkg.extend_from_slice(&(raw_len as u32).to_le_bytes());
    // 1 block entry: comp_size, uncomp_size
    pkg.extend_from_slice(&(block.len() as u32).to_le_bytes());
    pkg.extend_from_slice(&(raw_len as u32).to_le_bytes());
    pkg.extend_from_slice(block);
    pkg
}

#[test]
fn package_with_lzo1x_and_lz4_blocks() {
    // LZO1X block: 4 literals "BMSG" + M2 match off=1, len=4 -> "BMSGGGGG" (8 bytes)
    let mut lzo = vec![21];
    lzo.extend_from_slice(b"BMSG");
    lzo.extend_from_slice(&[0x60, 0x00, 0x11, 0x00, 0x00]);
    let pkg_lzo = synthetic_ue3_package(&lzo, 8);
    let body_lzo = ue3::body(&pkg_lzo, "/x").unwrap();
    assert_eq!(&body_lzo[16..], b"BMSGGGGG");

    // LZ4 block: 5 literals "hello" (token 0x50) -> 5 bytes
    let mut lz4 = vec![0x50];
    lz4.extend_from_slice(b"hello");
    let pkg_lz4 = synthetic_ue3_package(&lz4, 5);
    let body_lz4 = ue3::body(&pkg_lz4, "/x").unwrap();
    assert_eq!(&body_lz4[16..], b"hello");
}
