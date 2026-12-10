//! The wiring of the observation gates: which subsystem answers which id (R46, rule 11).
//!
//! - The address region gates of the `sdk` (`REGION_ASK`, `REGION_GOT`, `REGION_FREE`) feed the kernel's table of
//!   the SDK's address regions (`nxkit-hos`).
//! - The entry of the SDK's `StandardAllocator::Initialize` (`STDALLOC_INIT`) gets the title's `stdalloc_cap`, or
//!   what the alias region has room for, in place of a larger size when it asks for an address region of its own.
//! - `nxkit-ue` answers the gates of an engine heap and an engine region. The host gives it the fixups of the main
//!   module, the kernel's answers and its settings, and registers the handlers it returns by their ids.

use std::sync::Arc;

use crate::error::{HostError, Result};
use crate::manifest::Game;
use crate::obs::ObsTable;
use nxkit_abi::obs;

/// The size of the arena that the kernel keeps at the end of the alias region of `alias` bytes for an engine heap (0
/// for none).
pub fn arena_size(game: &Game, ue: &nxkit_ue::settings::UeSettings, alias: u64) -> Result<u64> {
    nxkit_ue::wire::arena_size(&|k| game.main_fixup(k), ue, alias).map_err(HostError::Manifest)
}

/// The handlers of the observation gates of `game`. The kernel is started and the modules are relocated.
pub fn table(game: &Game) -> Result<ObsTable> {
    let mut t = ObsTable::default();
    let Some(kernel) = nxkit_rt::kernel() else {
        return Ok(t);
    };
    let k = kernel.clone();
    t.set(obs::REGION_ASK, Box::new(move |r, _| k.region_ask(r[2])));
    let k = kernel.clone();
    t.set(
        obs::REGION_GOT,
        Box::new(move |r, p| {
            if let Some(&a) = r.get(p as usize) {
                k.region_got(a);
            }
        }),
    );
    let k = kernel.clone();
    t.set(obs::REGION_FREE, Box::new(move |r, _| k.region_free(r[1])));
    let k = kernel.clone();
    let fixed = game.memory.stdalloc_cap;
    t.set(
        obs::STDALLOC_INIT,
        Box::new(move |r, _| {
            if let Some(cap) = stdalloc_size(r[1], r[2], fixed, || k.alias_room()) {
                eprintln!(
                    "nxkit-host: [mem] StandardAllocator::Initialize(nullptr, {:.2} GiB): {:.2} GiB of address space, {}",
                    gib(r[2]),
                    gib(cap),
                    if fixed != 0 {
                        "the title's stdalloc_cap"
                    } else {
                        "what the alias region has room for"
                    }
                );
                r[2] = cap;
            }
        }),
    );
    let k = kernel.clone();
    let handlers = nxkit_ue::wire::handlers(
        &|key| game.main_fixup(key),
        game.main_module()?.base,
        Arc::new(move || k.alias_room()),
        kernel.arena(),
        crate::stop::fatal,
    )
    .map_err(HostError::Load)?;
    for (id, h) in handlers {
        t.set(id, h);
    }
    Ok(t)
}

/// The size that `StandardAllocator::Initialize(addr, asked)` gets in place of `asked`, or `None` to keep it. Only an
/// allocator without memory of the game (`addr` is 0) asks for an address region. The cap is `fixed` (the title's
/// `stdalloc_cap`) when it is not 0, else what the alias region has room for. The SDK lays the allocator out from the
/// size it gets, and the application pool, not the region, bounds what the heap maps. With room for the request, or
/// with no room to give, nothing changes.
fn stdalloc_size(addr: u64, asked: u64, fixed: u64, room: impl FnOnce() -> u64) -> Option<u64> {
    if addr != 0 {
        return None;
    }
    let cap = if fixed != 0 { fixed } else { room() };
    (cap != 0 && asked > cap).then_some(cap)
}

fn gib(v: u64) -> f64 {
    v as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::stdalloc_size;

    const GIB: u64 = 1 << 30;

    #[test]
    fn a_request_past_the_alias_room_gets_the_room() {
        // Pokémon Scarlet's sdk asks for 12 GiB in nninitStartup; the alias region has room for about 4 GiB.
        assert_eq!(stdalloc_size(0, 12 * GIB, 0, || 4 * GIB), Some(4 * GIB));
    }

    #[test]
    fn the_titles_cap_wins_over_the_room() {
        assert_eq!(
            stdalloc_size(0, 12 * GIB, GIB, || panic!("not read")),
            Some(GIB)
        );
    }

    #[test]
    fn a_request_that_fits_or_memory_of_the_game_stays() {
        assert_eq!(stdalloc_size(0, 2 * GIB, 0, || 4 * GIB), None);
        assert_eq!(stdalloc_size(0x1000, 12 * GIB, GIB, || 4 * GIB), None);
        assert_eq!(stdalloc_size(0, 12 * GIB, 0, || 0), None);
    }
}
