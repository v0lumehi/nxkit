//! Placement (R18): the modules go into the one reservation of guest memory.
//!
//! The first way is `dlopen` of `nxgame.dylib`. The build gives every module the segments `__NX_<NAME>_TEXT`,
//! `_DATA` and `_PATCH` at the preferred addresses of `game.json`. dyld treats them as preferred only and may slide
//! the whole library. The host takes the slide, reserves the rest of the guest range behind what dyld mapped and
//! fills the gaps between the segments. All addresses of the game move by the slide, and the loader applies the
//! relocations for the real base (`loader.rs`, `reloc.rs`).
//!
//! The segments of the library are signed with the library, so no run time permission for unsigned code is needed.
//!
//! The second way is the file map. macOS arm64 does not run code in anonymous pages, even after `mprotect` to `r-x`
//! (measured 2026-11-08), so the host maps the code from the signed library itself. It reserves the whole range. It
//! asks for the preferred address first. The kernel models a 39-bit address space, so the range must end at or below
//! `1 << 39`. When the preferred range ends higher or is not free, the host takes the address that the system gives
//! below that limit and moves the game by the difference, as it does for a slid library. It reads the load commands
//! of `nxgame.dylib`, checks the segments against `game.json`, registers the code signature with `fcntl` once and maps
//! every `r-x` segment (the text and the patch area) from the file with `MAP_FIXED` over the reservation. The data
//! segments are copied from the image files. Nothing writes into the code pages after that, and `loader.rs` refuses
//! a relocation that targets one. A missing or unsigned library is an error, because no other way can run code.
//!
//! The reservation is read and write everywhere, because Metal refuses a no-copy buffer over a `PROT_NONE` page.
//!
//! A library that does not match `game.json` is an error and never a reason to copy (R15). The reason for a fall back
//! is written to the log.

use std::fs::File;
use std::os::unix::fs::FileExt;

use crate::error::{HostError, Result};
use crate::layout::{self, Layout};
use crate::macho::{self, Segment as MachSegment};
use crate::manifest::Game;
use crate::memory::{self, GuestMemory};
use crate::module::Prot;
use crate::sys::{self, Dylib, PROT_RW, Reservation};

/// How the modules came to their addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// dyld mapped the segments, and the library may have slid.
    Dylib,
    /// The host copied the data segments and mapped the code from the signed library file.
    FileMap,
}

/// The result of the placement.
#[derive(Debug)]
pub struct Placed {
    /// The game with the addresses where the modules really sit.
    pub game: Game,
    /// How the modules were placed.
    pub placement: Placement,
    /// The library, when dyld placed the modules. It stays open for the life of the process.
    pub dylib: Option<Dylib>,
    /// The reservation.
    pub mem: &'static GuestMemory,
    /// The image file of each module, in the order of `game.modules`.
    pub images: Vec<Vec<u8>>,
}

struct Mapped {
    game: Game,
    layout: Layout,
    res: Reservation,
}

fn read_images(game: &Game) -> Result<Vec<Vec<u8>>> {
    game.modules
        .iter()
        .map(|m| {
            let path = game.path(&m.image);
            std::fs::read(&path).map_err(|e| HostError::io(&path, &e))
        })
        .collect()
}

/// Maps read and write anonymous memory over every part of `[from, to)` that no segment of the library covers. A failure
/// gives back what it mapped.
fn fill_gaps(
    res: &Reservation,
    segs: &[MachSegment],
    slide: i64,
    from: u64,
    to: u64,
) -> Result<()> {
    let mut spans: Vec<(u64, u64)> = segs
        .iter()
        .map(|s| {
            let at = s.vmaddr.wrapping_add_signed(slide);
            (at, at.wrapping_add(s.vmsize))
        })
        .collect();
    spans.sort_unstable();
    let mut gaps = Vec::new();
    let mut cur = from;
    for (s, e) in spans {
        if s > cur {
            gaps.push((cur, s.min(to) - cur));
        }
        cur = cur.max(e);
        if cur >= to {
            break;
        }
    }
    if cur < to {
        gaps.push((cur, to - cur));
    }
    let mut done: Vec<(u64, u64)> = Vec::new();
    for (at, len) in gaps {
        if let Err(e) = res.map_anon(at, len, PROT_RW) {
            for (a, l) in done {
                let _ = res.unmap(a, l);
            }
            return Err(e);
        }
        done.push((at, len));
    }
    Ok(())
}

/// Tries the library. The outer error is a library that does not match `game.json`. The inner error is a reason to
/// copy instead, and then nothing of the attempt is left mapped except the library, which the caller closes.
fn attempt(game: &Game, dylib: &Dylib) -> Result<std::result::Result<Mapped, String>> {
    let image = match dylib.image() {
        Ok(i) => i,
        Err(e) => return Ok(Err(e.to_string())),
    };
    let cmds = match image.commands() {
        Ok(c) => c,
        Err(e) => return Ok(Err(e.to_string())),
    };
    let segs = macho::segments(&cmds)?;
    for m in &game.modules {
        macho::verify(m, &segs)?;
    }
    let moved = game.moved(image.slide)?;
    let floor = segs
        .iter()
        .map(|s| {
            s.vmaddr
                .wrapping_add_signed(image.slide)
                .wrapping_add(s.vmsize)
        })
        .max()
        .unwrap_or(0);
    let layout = layout::plan(&moved, floor)?;
    if !layout.fits_address_space() {
        return Ok(Err(format!(
            "the library at slide {:#x} would end at {:#x}, behind the {:#x} limit of the guest address space",
            image.slide,
            layout.all.end(),
            layout::SPACE_END
        )));
    }
    let tail_len = layout.all.end().saturating_sub(floor);
    let res = match sys::reserve_tail(layout.all.start, floor, layout.all.end()) {
        Ok(r) => r,
        Err(e) => return Ok(Err(e.to_string())),
    };
    if let Err(e) = fill_gaps(&res, &segs, image.slide, layout.all.start, floor) {
        let _ = res.unmap(floor, tail_len);
        return Ok(Err(e.to_string()));
    }
    if image.slide != 0 {
        eprintln!(
            "nxkit-host: dyld moved the library by {:#x}, the loader relocates the modules",
            image.slide
        );
    }
    Ok(Ok(Mapped {
        game: moved,
        layout,
        res,
    }))
}

fn via_dylib(game: &Game) -> Result<std::result::Result<(Mapped, Dylib), String>> {
    let dylib = match Dylib::open(&game.path(&game.dylib)) {
        Ok(d) => d,
        Err(e) => return Ok(Err(e.to_string())),
    };
    match attempt(game, &dylib) {
        Ok(Ok(m)) => Ok(Ok((m, dylib))),
        Ok(Err(reason)) => {
            dylib.close();
            Ok(Err(reason))
        }
        Err(e) => {
            dylib.close();
            Err(e)
        }
    }
}

/// The lowest address that the guest range may take when the host searches the map. The 4 GiB below it hold
/// `__PAGEZERO` of the host and stay free of guest addresses.
const GAP_FLOOR: u64 = 1 << 32;

/// The bases where `len` bytes fit into a hole of the address space: one per hole between the `mapped` ranges inside
/// `[floor, end)`, with `base % align == phase % align`, as high in its hole as possible. The highest base comes first.
/// `mapped` holds `(start, end)` pairs in any order and may overlap.
fn free_bases(
    mapped: &[(u64, u64)],
    len: u64,
    align: u64,
    phase: u64,
    floor: u64,
    end: u64,
) -> Vec<u64> {
    let align = align.max(1);
    let want = phase % align;
    let mut spans: Vec<(u64, u64)> = mapped
        .iter()
        .copied()
        .filter(|&(s, e)| s < e && e > floor && s < end)
        .collect();
    spans.sort_unstable();
    let mut holes = Vec::new();
    let mut cur = floor;
    for (s, e) in spans {
        if s > cur {
            holes.push((cur, s));
        }
        cur = cur.max(e);
    }
    if cur < end {
        holes.push((cur, end));
    }
    let mut bases: Vec<u64> = holes
        .into_iter()
        .filter_map(|(lo, hi)| {
            let top = hi.checked_sub(len)?;
            let back = top.checked_sub(want)? % align;
            let base = top - back;
            (base >= lo).then_some(base)
        })
        .collect();
    bases.sort_unstable_by(|a, b| b.cmp(a));
    bases
}

/// Reserves `len` bytes with `base % align == phase % align` in a hole of the address space below `end`. It reads the
/// VM map of the process and allocates in each hole that fits with `VM_FLAGS_FIXED`, the highest first. A hole can
/// close between the read and the allocation when another thread maps memory, so the next hole is tried then.
fn reserve_in_hole(len: u64, align: u64, phase: u64, end: u64) -> Result<Reservation> {
    let mapped = sys::vm::mapped_ranges(end);
    let bases = free_bases(&mapped, len, align, phase, GAP_FLOOR, end);
    let mut tried = Vec::new();
    for base in bases {
        match sys::reserve_fixed(base, len) {
            Ok(res) => return Ok(res),
            Err(e) => tried.push(format!("{base:#x}: {e}")),
        }
    }
    if tried.is_empty() {
        return Err(HostError::Memory(format!(
            "no hole of the address space between {GAP_FLOOR:#x} and {end:#x} holds {len:#x} bytes ({} ranges mapped)",
            mapped.len()
        )));
    }
    Err(HostError::Memory(format!(
        "every hole that holds {len:#x} bytes below {end:#x} was taken: {}",
        tried.join(", ")
    )))
}

/// Reserves the whole guest range below `SPACE_END` and returns the game moved to where the system gave it, with its
/// layout. The preferred address is tried first, if its range fits, then the address that the system gives near
/// `FALLBACK_BASE`. When neither serves, the host reads the VM map and takes a hole below `SPACE_END` that holds the
/// range (`reserve_in_hole`). On macOS 27 the malloc regions of the host lie between `FALLBACK_BASE` and `SPACE_END`
/// (measured 2026-12-10), so a large guest range often finds no room there but a hole lower down. The slide is a
/// multiple of `REGION_ALIGN`, so the regions keep their alignment.
pub fn reserve_guest(game: &Game) -> Result<(Reservation, Game, Layout)> {
    let wanted = layout::plan(game, 0)?;
    let (start, len) = (wanted.all.start, wanted.all.len);
    let mut hints = Vec::new();
    if wanted.fits_address_space() {
        hints.push(start);
    }
    hints.push(layout::FALLBACK_BASE + start % layout::REGION_ALIGN);
    let accept = |got: u64| {
        got.checked_add(len).is_some_and(|e| e <= layout::SPACE_END)
            && got.wrapping_sub(start) % layout::REGION_ALIGN == 0
    };
    // The hints first, then an aligned hint reservation, then a hole of the VM map.
    let res = sys::reserve_where(&hints, len, accept)
        .or_else(|first| {
            sys::reserve_aligned(
                layout::FALLBACK_BASE,
                len,
                layout::REGION_ALIGN,
                start,
                layout::SPACE_END,
            )
            .or_else(|aligned| {
                reserve_in_hole(len, layout::REGION_ALIGN, start, layout::SPACE_END).map_err(
                    |hole| HostError::Memory(format!("{first}; aligned: {aligned}; map: {hole}")),
                )
            })
        })
        .map_err(|e| {
            HostError::Memory(format!(
                "the guest range {start:#x} + {len:#x} has no home below {:#x}: {e}",
                layout::SPACE_END
            ))
        })?;
    let slide = res.base().wrapping_sub(start) as i64;
    if slide == 0 {
        return Ok((res, game.clone(), wanted));
    }
    let moved = game.moved(slide)?;
    let layout = layout::plan(&moved, 0)?;
    if layout.all.start != res.base() || layout.all.len != len {
        return Err(HostError::Memory(format!(
            "the guest range moved to {:#x} changes its size from {len:#x} to {:#x}",
            res.base(),
            layout.all.len
        )));
    }
    eprintln!(
        "nxkit-host: the guest moved by {slide:#x} to {:#x}",
        res.base()
    );
    Ok((res, moved, layout))
}

/// The library file, its segments and where its code signature is.
struct CodeFile {
    file: File,
    segs: Vec<MachSegment>,
    sig: (u64, u64),
}

/// Opens the library, reads its load commands and checks every segment of every module against `game.json`. A
/// library that is missing, not signed or different from `game.json` is an error (R15).
fn open_code_file(game: &Game) -> Result<CodeFile> {
    let path = game.path(&game.dylib);
    let missing = |e: std::io::Error| {
        HostError::Load(format!(
            "{}: {e}. The code of the game is mapped from this signed library, and nothing else can run it",
            path.display()
        ))
    };
    let file = File::open(&path).map_err(missing)?;
    let mut head = [0u8; macho::HEADER_SIZE];
    file.read_exact_at(&mut head, 0).map_err(missing)?;
    let mut cmds = vec![0u8; macho::commands_end(&head)?];
    file.read_exact_at(&mut cmds, 0).map_err(missing)?;
    let segs = macho::segments(&cmds)?;
    for m in &game.modules {
        macho::verify(m, &segs)?;
    }
    let Some((off, size)) = macho::code_signature(&cmds)? else {
        return Err(HostError::Load(format!(
            "{} has no code signature. Sign it with `codesign -s -`, because macOS runs only signed code",
            path.display()
        )));
    };
    Ok(CodeFile {
        file,
        segs,
        sig: (u64::from(off), u64::from(size)),
    })
}

fn via_file_map(game: &Game, images: &[Vec<u8>]) -> Result<Mapped> {
    let code = open_code_file(game)?;
    sys::add_file_signature(&code.file, code.sig.0, code.sig.1).map_err(|e| {
        HostError::Load(format!(
            "{}: the system does not take the code signature: {e}",
            game.dylib.display()
        ))
    })?;
    let (res, game, layout) = reserve_guest(game)?;
    for (m, image) in game.modules.iter().zip(images) {
        for s in &m.segments {
            let at = m.segment_addr(s);
            if s.prot == Prot::Exec {
                let found = code.segs.iter().find(|x| x.name == s.name).ok_or_else(|| {
                    HostError::Load(format!(
                        "module {}: the library has no segment {}",
                        m.name, s.name
                    ))
                })?;
                if found.filesize > 0 {
                    res.map_file_exec(at, found.filesize, &code.file, found.fileoff)?;
                }
                continue;
            }
            let bytes = usize::try_from(s.file_offset)
                .ok()
                .zip(usize::try_from(s.file_offset + s.file_size).ok())
                .and_then(|(a, b)| image.get(a..b))
                .ok_or_else(|| {
                    HostError::Load(format!(
                        "module {}: segment {} lies outside the image file",
                        m.name, s.name
                    ))
                })?;
            res.copy_in(at, bytes)?;
        }
    }
    Ok(Mapped { game, layout, res })
}

/// Puts the modules into the reservation and registers the reservation with `nxkit_abi::guest`.
///
/// `game` has the preferred addresses of `game.json`. The result has the real ones.
pub fn place(game: &Game) -> Result<Placed> {
    let images = read_images(game)?;
    let reason = match via_dylib(game)? {
        Ok((m, dylib)) => {
            let mem = memory::init(m.layout, m.res)?;
            return Ok(Placed {
                game: m.game,
                placement: Placement::Dylib,
                dylib: Some(dylib),
                mem,
                images,
            });
        }
        Err(reason) => reason,
    };
    eprintln!(
        "nxkit-host: not using {} ({reason}), copying the data segments and mapping the code from {} instead",
        game.dylib.display(),
        game.dylib.display()
    );
    let m = via_file_map(game, &images)?;
    let mem = memory::init(m.layout, m.res)?;
    Ok(Placed {
        game: m.game,
        placement: Placement::FileMap,
        dylib: None,
        mem,
        images,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u64 = layout::REGION_ALIGN;

    #[test]
    fn free_bases_takes_the_top_of_each_hole_highest_first() {
        let mapped = [
            (0x30_0000_0000, 0x31_0000_0000),
            (0x60_0000_0000, 0x80_0000_0000),
        ];
        let bases = free_bases(&mapped, 0x5_0000_0000, A, 0, GAP_FLOOR, 0x80_0000_0000);
        assert_eq!(bases, vec![0x5b_0000_0000, 0x2b_0000_0000]);
    }

    #[test]
    fn free_bases_keeps_the_phase_of_the_alignment() {
        let phase = 0x100_0000_0000 + 0x4000;
        let bases = free_bases(&[], 0x1_0000_0000, A, phase, GAP_FLOOR, 0x80_0000_0000);
        assert_eq!(bases.len(), 1);
        assert_eq!(bases[0] % A, phase % A);
        assert!(bases[0] + 0x1_0000_0000 <= 0x80_0000_0000);
        assert!(bases[0] + 0x1_0000_0000 > 0x80_0000_0000 - A);
    }

    #[test]
    fn free_bases_skips_holes_that_are_too_small_after_alignment() {
        // The hole is exactly `len` long but starts off the phase, so the aligned range does not fit.
        let len = 4 * A;
        let mapped = [(0, 0x40_0000_4000), (0x40_0000_4000 + len, 0x80_0000_0000)];
        assert!(free_bases(&mapped, len, A, 0, GAP_FLOOR, 0x80_0000_0000).is_empty());
        let wider = [
            (0, 0x40_0000_4000),
            (0x40_0000_4000 + len + A, 0x80_0000_0000),
        ];
        assert_eq!(
            free_bases(&wider, len, A, 0, GAP_FLOOR, 0x80_0000_0000),
            vec![0x40_0020_0000]
        );
    }

    #[test]
    fn free_bases_merges_overlapping_and_unsorted_ranges_and_clips_to_floor_and_end() {
        // The layout of issue #161 on macOS 27: malloc regions spread over 0x70..0x80, nothing below.
        let mapped = [
            (0x7b_0200_0000, 0x7b_0280_0000),
            (0x76_ee00_0000, 0x76_efc0_0000),
            (0x76_ef00_0000, 0x76_ef40_0000),
            (0x70_0000_0000, 0x70_1000_0000),
            (0x1_0000_0000, 0x2_8000_0000),
            (0x80_0000_0000, 0x90_0000_0000),
        ];
        let len = 0x5_52c0_0000;
        let bases = free_bases(&mapped, len, A, 0x100_0000_0000, GAP_FLOOR, 0x80_0000_0000);
        // 0x7b_0280_0000.. is too short, 0x76_efc0_0000..0x7b_0200_0000 is too short, 0x70_1000_0000..0x76_ee00_0000
        // holds it, and so does 0x2_8000_0000..0x70_0000_0000.
        assert_eq!(bases, vec![0x76_ee00_0000 - len, 0x70_0000_0000 - len]);
        for b in bases {
            assert!(b >= 0x2_8000_0000);
            assert_eq!(b % A, 0);
        }
    }

    #[test]
    fn free_bases_never_goes_below_the_floor() {
        let mapped = [(0x1_8000_0000, 0x80_0000_0000)];
        assert!(free_bases(&mapped, 0x1_0000_0000, A, 0, GAP_FLOOR, 0x80_0000_0000).is_empty());
    }

    #[test]
    fn reserve_in_hole_finds_aligned_range_below_the_limit() {
        let (len, phase, limit) = (
            0x1_0000_0000,
            0x100_0000_0000 + layout::PAGE,
            0x7b_0000_0000,
        );
        let res = reserve_in_hole(len, A, phase, limit).unwrap();
        assert_eq!(res.base() % A, phase % A);
        assert!(res.base() >= GAP_FLOOR);
        assert!(res.base() + len <= limit);
        res.unmap(res.base(), res.len()).unwrap();
    }
}
