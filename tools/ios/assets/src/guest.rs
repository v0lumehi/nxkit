//! Assemble the actual rewritten module slices with Apple's device tools. Check the result with the loader's parser.
use crate::Result;
use nxkit_host::Game;
use nxkit_host::layout::{self, PAGE, REGION_ALIGN};
use nxkit_host::macho;
use nxkit_host::module::Prot;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

fn bytes_at(bytes: &[u8], offset: u64, len: u64) -> Result<&[u8]> {
    let end = offset.checked_add(len).ok_or("file offset overflow")?;
    bytes
        .get(usize::try_from(offset)?..usize::try_from(end)?)
        .ok_or_else(|| "segment extends past its file".into())
}

fn same_contents(data: &[u8], source: &[u8]) -> bool {
    data.strip_prefix(source)
        .is_some_and(|padding| padding.iter().all(|&b| b == 0))
}

fn tail_size(span: u64, alignment_gap: u64) -> Result<u64> {
    span.checked_sub(alignment_gap)
        .and_then(|s| s.checked_add(REGION_ALIGN - PAGE))
        .ok_or_else(|| "guest reservation overflow".into())
}

fn check_image(game: &Game, path: &Path) -> Result<Vec<macho::Segment>> {
    let image = fs::read(path)?;
    let segs = macho::segments(&image)?;
    let unique: BTreeSet<_> = segs.iter().map(|s| &s.name).collect();
    if unique.len() != segs.len() {
        return Err(format!("{}: duplicate Mach-O segment", path.display()).into());
    }
    for m in &game.modules {
        macho::verify(m, &segs)?;
        let module = fs::read(game.path(&m.image))?;
        for s in &m.segments {
            let linked = segs
                .iter()
                .find(|g| g.name == s.name)
                .ok_or("missing segment")?;
            let data = bytes_at(&image, linked.fileoff, linked.filesize)?;
            let source = bytes_at(&module, s.file_offset, s.file_size)?;
            if !same_contents(data, source) {
                return Err(format!(
                    "{}: {} differs from the rewritten module",
                    path.display(),
                    s.name
                )
                .into());
            }
        }
    }
    Ok(segs)
}

fn clang(work: &Path) -> Command {
    let mut c = Command::new("/usr/bin/xcrun");
    c.current_dir(work).args([
        "--sdk",
        "iphoneos",
        "clang",
        "-target",
        "arm64-apple-ios26.2",
    ]);
    c
}

fn run(c: &mut Command) -> Result<()> {
    let status = c.status()?;
    if !status.success() {
        return Err(format!("{c:?} exited with {status}").into());
    }
    Ok(())
}

fn segment(
    work: &Path,
    link: &mut Command,
    name: &str,
    address: u64,
    size: u64,
    data: &[u8],
    exec: bool,
) -> Result<()> {
    if !name.starts_with("__NX_")
        || name.len() > 16
        || !name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return Err(format!("invalid nxb segment name {name:?}").into());
    }
    let file_len = (data.len() as u64).next_multiple_of(PAGE);
    let zeros = size
        .checked_sub(file_len)
        .ok_or("file size exceeds segment size")?;
    let mut asm = String::new();
    if !data.is_empty() {
        fs::write(work.join(format!("{name}.bin")), data)?;
        let attr = if exec { ",pure_instructions" } else { "" };
        asm.push_str(&format!(
            ".section {name},__game,regular{attr}\n.p2align 14\n.incbin \"{name}.bin\"\n.space {}\n",
            file_len - data.len() as u64
        ));
    }
    if zeros > 0 {
        asm.push_str(&format!(
            ".zerofill {name},__bss,_nxkit{name}_zeros,{zeros},14\n"
        ));
    }
    let source = format!("{name}.s");
    let object = format!("{name}.o");
    fs::write(work.join(&source), asm)?;
    run(clang(work).args(["-c", &source, "-o", &object]))?;
    let prot = if exec { "rx" } else { "rw" };
    link.arg(object).arg(format!(
        "-Wl,-segaddr,{name},{address:#x},-segprot,{name},{prot},{prot}"
    ));
    Ok(())
}

pub(super) fn build(game: &Game, work: &Path, output: &Path) -> Result<()> {
    // Verify the source dylib against the same manifest and bytes before invoking the device linker.
    check_image(game, &game.path(&game.dylib))?;
    let layout = layout::plan(game, 0)?;
    let header = layout
        .all
        .start
        .checked_sub(PAGE)
        .ok_or("no room for header")?;
    let start = layout.tls.start;
    // Account for every 16K dyld slide phase of the 2 MiB-aligned guest heap.
    let actual_gap = layout.heap.start - layout.shared.end();
    let size = tail_size(layout.all.end() - start, actual_gap)?;
    let end = start.checked_add(size).ok_or("heap end overflow")?;
    let mut link = clang(work);
    link.args([
        "-dynamiclib",
        "-Wl,-install_name,@rpath/NxGame.framework/NxGame",
        "-Wl,-no_adhoc_codesign",
    ])
    .arg(format!(
        "-Wl,-segaddr,__TEXT,{header:#x},-segaddr,__LINKEDIT,{end:#x}"
    ));
    let mut cursor = layout.all.start;
    let mut zero_fills = Vec::new();
    let mut modules: Vec<_> = game.modules.iter().collect();
    modules.sort_by_key(|m| m.start());
    for m in modules {
        let file = fs::read(game.path(&m.image))?;
        for s in &m.segments {
            let at = m.segment_addr(s);
            if at > cursor {
                let name = format!("__NX_G{}", zero_fills.len());
                segment(work, &mut link, &name, cursor, at - cursor, &[], false)?;
                zero_fills.push((name, cursor, at - cursor));
            }
            cursor = at.checked_add(s.size).ok_or("segment end overflow")?;
            segment(
                work,
                &mut link,
                &s.name,
                at,
                s.size,
                bytes_at(&file, s.file_offset, s.file_size)?,
                s.prot == Prot::Exec,
            )?;
        }
    }
    if cursor != start {
        return Err("manifest module extent differs from the last segment".into());
    }
    segment(work, &mut link, "__NX_HEAP", start, size, &[], false)?;
    run(link.arg("-o").arg(output))?;
    let linked = check_image(game, output)?;
    zero_fills.push(("__NX_HEAP".to_owned(), start, size));
    for (name, at, len) in zero_fills {
        let seg = linked
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| format!("missing {name}"))?;
        if (seg.vmaddr, seg.vmsize, seg.filesize, seg.initprot) != (at, len, 0, 3) {
            return Err(format!(
                "device linker did not produce the required RW zero-fill segment {name}"
            )
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_slices_and_zero_padding_must_match() {
        assert!(same_contents(&[1, 2, 0, 0], &[1, 2]));
        assert!(!same_contents(&[1, 2, 0, 3], &[1, 2]));
        assert!(!same_contents(&[1], &[1, 2]));
        assert!(bytes_at(&[1, 2], u64::MAX, 2).is_err());
    }

    #[test]
    fn zero_fill_covers_every_dyld_page_phase() -> Result<()> {
        let fixed = 0x1_2000_0000;
        for phase in (0..REGION_ALIGN).step_by(PAGE as usize) {
            let gap = (REGION_ALIGN - phase) % REGION_ALIGN;
            assert_eq!(tail_size(fixed + gap, gap)?, fixed + REGION_ALIGN - PAGE);
        }
        assert!(tail_size(u64::MAX, 0).is_err());
        Ok(())
    }
}
