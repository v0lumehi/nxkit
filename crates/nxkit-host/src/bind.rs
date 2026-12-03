//! Binding one module (R18, R76): its relocations and its imports. The loader binds the ExeFS modules at the start
//! with it, and `nro` binds an NRO when the game loads it.

use std::collections::HashSet;

use nxkit_rt::{Entry, find_big_in, find_in};

use crate::bigstack;
use crate::error::{HostError, Result};
use crate::manifest::Import;
use crate::module::{Module, Prot};
use crate::reloc;
use crate::sys::Reservation;

/// An import slot that waits for a module loaded later (R76). It holds 0 until then.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pending {
    /// The guest address of the slot.
    pub addr: u64,
    /// The symbol.
    pub name: String,
    /// What the relocation adds to the address.
    pub addend: i64,
}

/// What the relocations of a module give.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bound {
    /// How many relocations name an undefined symbol. The import list fills them.
    pub undefined: usize,
    /// The offset of `DT_INIT` from the base.
    pub init: Option<u64>,
    /// The address of `DT_FINI`.
    pub fini: Option<u64>,
}

/// The functions of the services that answer imports and relocations (R14).
#[derive(Debug, Clone)]
pub struct Services {
    /// The functions of the runtime for the graphics API of the game.
    table: &'static [Entry],
    mask: u64,
    big: HashSet<String>,
}

impl Services {
    /// The table of the graphics API, the mask of the enabled services and the names that need a big stack.
    pub(crate) fn new(table: &'static [Entry], mask: u64, big: HashSet<String>) -> Services {
        Services { table, mask, big }
    }

    /// No service: every name goes to the modules.
    #[cfg(test)]
    pub(crate) fn none() -> Services {
        Services {
            table: &[],
            mask: 0,
            big: HashSet::new(),
        }
    }

    /// The function of a service. One that is in `big` is reached through a big-stack stub.
    pub(crate) fn find(&self, name: &str) -> Result<Option<u64>> {
        if self.big.contains(name) {
            return match find_big_in(self.table, self.mask, name.as_bytes()) {
                Some(a) => bigstack::wrap(a as u64).map(Some),
                None => Ok(None),
            };
        }
        Ok(find_in(self.table, self.mask, name.as_bytes()).map(|a| a as u64))
    }
}

/// Applies the relocations of the image.
pub(crate) fn apply_relocations(
    res: &Reservation,
    m: &Module,
    image: &[u8],
    find: &mut dyn FnMut(&str) -> Result<Option<u64>>,
) -> Result<Bound> {
    let plan = reloc::plan(m, image, find)?;
    for w in &plan.writes {
        if !m.writable(w.offset, 8) {
            let seg = m
                .segment_at(w.offset)
                .map_or("no segment", |s| s.name.as_str());
            return Err(HostError::Load(format!(
                "module {}: a relocation targets offset {:#x} in {seg}, which is not writable",
                m.name, w.offset
            )));
        }
        res.write_u64(m.base + w.offset, w.value)?;
    }
    eprintln!(
        "nxkit-host: module {}: {} relative, {} relr, {} symbol relocations, {} left to the imports",
        m.name, plan.counts.relative, plan.counts.relr, plan.counts.symbols, plan.counts.undefined
    );
    let init = match plan.init {
        Some(offset) if m.segment_at(offset).is_none_or(|s| s.prot != Prot::Exec) => {
            return Err(HostError::Load(format!(
                "module {}: DT_INIT {offset:#x} is not in an r-x segment",
                m.name
            )));
        }
        init => init,
    };
    let fini = match plan.fini {
        Some(offset) if m.segment_at(offset).is_none_or(|s| s.prot != Prot::Exec) => {
            return Err(HostError::Load(format!(
                "module {}: DT_FINI {offset:#x} is not in an r-x segment",
                m.name
            )));
        }
        f => f.map(|o| m.base + o),
    };
    Ok(Bound {
        undefined: plan.counts.undefined,
        init,
        fini,
    })
}

/// Where the imports of a module come from, and what happens to one that nothing provides yet.
pub(crate) struct ImportSource<'a> {
    /// A service function or an export of a loaded module.
    pub find: &'a mut dyn FnMut(&str) -> Result<Option<u64>>,
    /// The names that a module of the game loads later exports (the NROs, R76). Such an import gets 0 and is pending.
    pub later: &'a dyn Fn(&str) -> bool,
    /// The imports that the title lets be 0 (`settings.optional_imports`).
    pub optional: &'a [String],
}

/// Fills the import slots of `m`. Gives the pending slots: the imports that only a module loaded later provides.
pub(crate) fn fill_imports(
    res: &Reservation,
    m: &Module,
    imports: &[Import],
    src: &mut ImportSource,
) -> Result<Vec<Pending>> {
    let mut pending = Vec::new();
    let mut weak_missing: Vec<&str> = Vec::new();
    for s in imports {
        if s.slot % 8 != 0 || !m.writable(s.slot, 8) {
            return Err(HostError::Load(format!(
                "module {}: the import slot of {} at {:#x} is not in a writable segment",
                m.name, s.name, s.slot
            )));
        }
        let addr = match (src.find)(&s.name)? {
            Some(a) => a.wrapping_add_signed(s.addend),
            None if (src.later)(&s.name) => {
                pending.push(Pending {
                    addr: m.base + s.slot,
                    name: s.name.clone(),
                    addend: s.addend,
                });
                0
            }
            None if s.weak => {
                weak_missing.push(&s.name);
                0
            }
            None if src.optional.contains(&s.name) => 0,
            None => {
                return Err(HostError::MissingImport {
                    module: m.name.clone(),
                    name: s.name.clone(),
                });
            }
        };
        res.write_u64(m.base + s.slot, addr)?;
    }
    if !pending.is_empty() {
        eprintln!(
            "nxkit-host: module {}: {} imports wait for an NRO that the game loads later",
            m.name,
            pending.len()
        );
    }
    if !weak_missing.is_empty() {
        weak_missing.dedup();
        let shown = weak_missing
            .iter()
            .take(8)
            .copied()
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!(
            "nxkit-host: module {}: {} weak imports have no provider and are 0: {shown}{}",
            m.name,
            weak_missing.len(),
            if weak_missing.len() > 8 { ", ..." } else { "" }
        );
    }
    Ok(pending)
}

/// Checks that the relocations of undefined symbols and the import list cover the same number of slots.
pub(crate) fn check_import_count(m: &Module, undefined: usize, imports: usize) -> Result<()> {
    if undefined != imports {
        return Err(HostError::Load(format!(
            "module {}: the image has {undefined} relocations of undefined symbols and the import list has {imports} slots",
            m.name
        )));
    }
    Ok(())
}
