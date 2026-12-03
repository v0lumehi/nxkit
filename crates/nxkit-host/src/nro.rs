//! The NRO modules that the game loads at run time with `nn::ro::LoadModule` (R76).
//!
//! The build rewrote every NRO of the RomFS and put it into `nxgame.dylib` with its own range, so `place` mapped its code
//! and the loader filled its key page and installed its gates. The loader did not bind it. That happens here, when the
//! game gives the image: the SHA-256 of the image bytes names the module. The data is copied from the image file
//! again and the bss is zeroed, so a module that was loaded before starts clean. Then the relocations and the imports
//! are applied, as the loader does it: the services first, then the exports of the ExeFS modules, then the exports
//! of the loaded NROs in load order, then the module's own definitions. The pending slots of the loaded modules that
//! the new exports provide are written. `nn::ro` runs `DT_INIT` after [`load`] and `DT_FINI` before [`unload`].
//!
//! The state is one lock. [`find_export`] takes it for the lookups of the services, so nothing here calls the lookup
//! of `guestsym` while it holds the lock (the ExeFS exports come through `Setup::exefs`), and no guest code runs
//! under it.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

pub use crate::bind::Pending;
use crate::bind::{self, ImportSource, Services};
use crate::error::{HostError, Result};
use crate::manifest::{Import, Slot};
use crate::module::Module;
use crate::sys::Reservation;

/// An NRO module as the loader leaves it: placed, not bound.
#[derive(Debug, Clone)]
pub struct Unloaded {
    /// The module, at its real address.
    pub module: Module,
    /// The rewritten image file.
    pub image: PathBuf,
    /// Its import list.
    pub imports: Vec<Import>,
    /// Its export list.
    pub exports: Vec<Slot>,
}

/// What the loader hands over.
pub struct Setup {
    /// The guest memory.
    pub res: &'static Reservation,
    /// The functions of the services.
    pub services: Services,
    /// The imports that the title lets be 0.
    pub optional: Vec<String>,
    /// The NRO modules, in the order of `game.json`.
    pub nros: Vec<Unloaded>,
    /// The pending slots of the ExeFS modules.
    pub pending: Vec<Pending>,
    /// The lookup of the exports of the ExeFS modules (`guestsym::find_exefs`).
    pub exefs: fn(&str) -> Option<u64>,
}

/// A pending slot with its owner and the module that filled it.
#[derive(Debug, Clone)]
struct Slot2 {
    p: Pending,
    /// The token of the NRO whose import it is, or 0 for an ExeFS module.
    owner: u64,
    /// The token of the NRO that filled it, or 0.
    by: u64,
}

struct Nro {
    u: Unloaded,
    exports: HashMap<String, u64>,
    fini: Option<u64>,
    loaded: bool,
}

struct State {
    res: &'static Reservation,
    services: Services,
    optional: Vec<String>,
    nros: Vec<Nro>,
    exefs: fn(&str) -> Option<u64>,
    /// The indices of the loaded NROs, in load order.
    order: Vec<usize>,
    slots: Vec<Slot2>,
}

// Process-wide (W26): the `nro_*` seams of the system service are bare `fn`s.
static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Takes the NRO modules and the pending slots of the loader. A second call replaces the first.
pub fn install(s: Setup) {
    let nros = s
        .nros
        .into_iter()
        .map(|u| Nro {
            exports: u
                .exports
                .iter()
                .map(|e| (e.name.clone(), u.module.base + e.slot))
                .collect(),
            u,
            fini: None,
            loaded: false,
        })
        .collect();
    let slots = s
        .pending
        .into_iter()
        .map(|p| Slot2 { p, owner: 0, by: 0 })
        .collect();
    *state() = Some(State {
        res: s.res,
        services: s.services,
        optional: s.optional,
        nros,
        exefs: s.exefs,
        order: Vec::new(),
        slots,
    });
}

/// A loaded module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loaded {
    /// The token that `nn::ro` keeps in the game's `Module` object. Never 0.
    pub token: u64,
    /// The address of `DT_INIT`, which the caller runs.
    pub init: Option<u64>,
}

/// Why a load gave no module.
#[derive(Debug)]
pub enum LoadError {
    /// No NRO module of `game.json` has the hash: the build did not find the file in the RomFS.
    Unknown,
    /// The module is loaded already. The path names it.
    Twice(String),
    /// The binding failed (R15).
    Failed(HostError),
}

fn token_of(i: usize) -> u64 {
    i as u64 + 1
}

fn index_of(token: u64) -> Option<usize> {
    usize::try_from(token.checked_sub(1)?).ok()
}

impl State {
    /// An export of a loaded NRO, in load order.
    fn loaded_export(&self, name: &str) -> Option<u64> {
        self.order
            .iter()
            .find_map(|&i| self.nros[i].exports.get(name).copied())
    }

    /// A service function, an export of an ExeFS module, or an export of a loaded NRO.
    fn find(&self, name: &str) -> Result<Option<u64>> {
        if let Some(a) = self.services.find(name)? {
            return Ok(Some(a));
        }
        Ok((self.exefs)(name).or_else(|| self.loaded_export(name)))
    }

    fn exported_by_any(&self, name: &str) -> bool {
        self.nros.iter().any(|n| n.exports.contains_key(name))
    }

    /// Copies the data from the image file again and zeroes the bss.
    fn reset_data(&self, m: &Module, image: &[u8]) -> Result<()> {
        let start = m.data.offset;
        let Some(seg) = m.segment_at(start) else {
            return Err(HostError::Load(format!(
                "module {}: the data is in no segment",
                m.name
            )));
        };
        let into = start.saturating_sub(u64::try_from(seg.offset).unwrap_or(0));
        let from = seg.file_offset + into;
        let have = seg.file_size.saturating_sub(into).min(m.data.size);
        let bytes = usize::try_from(from)
            .ok()
            .and_then(|f| image.get(f..f + usize::try_from(have).ok()?))
            .ok_or_else(|| {
                HostError::Load(format!(
                    "module {}: the image file is shorter than its data",
                    m.name
                ))
            })?;
        self.res.copy_in(m.base + start, bytes)?;
        self.res.zero(m.base + start + have, m.data.size - have)?;
        self.res.zero(m.base + m.bss_offset(), m.bss_size)
    }

    fn bind(&mut self, i: usize) -> Result<Loaded> {
        let token = token_of(i);
        let m = self.nros[i].u.module.clone();
        let path = self.nros[i].u.image.clone();
        let image = std::fs::read(&path).map_err(|e| HostError::io(&path, &e))?;
        self.reset_data(&m, &image)?;
        let b = bind::apply_relocations(self.res, &m, &image, &mut |n| self.find(n))?;
        bind::check_import_count(&m, b.undefined, self.nros[i].u.imports.len())?;
        let pending = {
            let this = &*self;
            bind::fill_imports(
                this.res,
                &m,
                &this.nros[i].u.imports,
                &mut ImportSource {
                    find: &mut |n| this.find(n),
                    later: &|n| this.exported_by_any(n),
                    optional: &this.optional,
                },
            )?
        };
        self.slots.extend(pending.into_iter().map(|p| Slot2 {
            p,
            owner: token,
            by: 0,
        }));
        self.order.push(i);
        self.nros[i].loaded = true;
        self.nros[i].fini = b.fini;
        // the slots of the loaded modules that this module provides
        let mut filled = 0;
        for s in &mut self.slots {
            if s.by != 0 || s.owner == token {
                continue;
            }
            if let Some(a) = self.nros[i].exports.get(&s.p.name) {
                self.res
                    .write_u64(s.p.addr, a.wrapping_add_signed(s.p.addend))?;
                s.by = token;
                filled += 1;
            }
        }
        eprintln!(
            "nxkit-host: NRO {} loaded as module {} at {:#x}, {filled} pending slots filled",
            m.nro.as_ref().map_or("", |n| n.path.as_str()),
            m.name,
            m.base
        );
        Ok(Loaded {
            token,
            init: b.init.map(|o| m.base + o),
        })
    }

    fn unbind(&mut self, i: usize) -> Result<()> {
        let token = token_of(i);
        self.nros[i].loaded = false;
        self.nros[i].fini = None;
        self.order.retain(|&j| j != i);
        self.slots.retain(|s| s.owner != token);
        for k in 0..self.slots.len() {
            if self.slots[k].by != token {
                continue;
            }
            // another loaded NRO with the name, else 0 again
            let name = self.slots[k].p.name.clone();
            let (by, value) = match self
                .order
                .iter()
                .find_map(|&j| Some((token_of(j), *self.nros[j].exports.get(&name)?)))
            {
                Some((by, a)) => (by, a.wrapping_add_signed(self.slots[k].p.addend)),
                None => (0, 0),
            };
            self.res.write_u64(self.slots[k].p.addr, value)?;
            self.slots[k].by = by;
        }
        eprintln!("nxkit-host: module {} unloaded", self.nros[i].u.module.name);
        Ok(())
    }
}

/// Binds the NRO module whose file has the SHA-256 `hash`.
pub fn load(hash: &[u8; 32]) -> std::result::Result<Loaded, LoadError> {
    let mut g = state();
    let Some(s) = g.as_mut() else {
        return Err(LoadError::Unknown);
    };
    let Some(i) = s
        .nros
        .iter()
        .position(|n| n.u.module.nro.as_ref().is_some_and(|o| &o.sha256 == hash))
    else {
        return Err(LoadError::Unknown);
    };
    if s.nros[i].loaded {
        let path = s.nros[i]
            .u
            .module
            .nro
            .as_ref()
            .map_or(String::new(), |n| n.path.clone());
        return Err(LoadError::Twice(path));
    }
    s.bind(i).map_err(LoadError::Failed)
}

/// The address of `DT_FINI` of a loaded module.
pub fn fini(token: u64) -> Option<u64> {
    let g = state();
    let n = g.as_ref()?.nros.get(index_of(token)?)?;
    if n.loaded { n.fini } else { None }
}

/// Unbinds a loaded module: its exports go, and the slots that it filled get another loaded provider or 0.
pub fn unload(token: u64) -> Result<()> {
    let mut g = state();
    let Some(s) = g.as_mut() else {
        return Ok(());
    };
    match index_of(token) {
        Some(i) if s.nros.get(i).is_some_and(|n| n.loaded) => s.unbind(i),
        _ => Ok(()),
    }
}

/// A symbol that the loaded module of `token` defines.
pub fn symbol(token: u64, name: &str) -> Option<u64> {
    let g = state();
    let n = g.as_ref()?.nros.get(index_of(token)?)?;
    if n.loaded {
        n.exports.get(name).copied()
    } else {
        None
    }
}

/// An export of a loaded NRO, in load order. The lookup of `guestsym` asks it after the ExeFS modules.
pub fn find_export(name: &str) -> Option<u64> {
    state().as_ref()?.loaded_export(name)
}

#[cfg(test)]
#[path = "nro_tests.rs"]
mod tests;
