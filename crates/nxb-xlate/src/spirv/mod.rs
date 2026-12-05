//! Pure-Rust Vulkan 1.2 SPIR-V binary shader backend for `nxb-xlate`.
//!
//! Translates Maxwell/Ampere shaders (`Job` + machine code) or already-structured IR (`Structured`) into Vulkan 1.2
//! (SPIR-V 1.5) binary words and static [`Reflection`] metadata (descriptor bindings, push constants, stage I/O).

mod consts;
mod ctx;
mod emit;
mod inst_alu;
mod inst_mem;
mod inst_tex;
mod io;
mod refl;
mod resources;
mod types;
mod writer;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_combined;
#[cfg(test)]
mod tests_ops;

pub use refl::{
    DescriptorBinding, DescriptorKind, Failure, IoType, Options, PushConstantRange, Reflection,
    ScalarType, Stage, StageIo, TRANSLATOR_ID, Translated, key_hash, parse_key,
};

use crate::front::msl_entry::{Structured, structure_job};
use crate::job::Job;

/// Translate a Maxwell/Ampere shader job and machine code into Vulkan 1.2 SPIR-V words + reflection.
pub fn translate(job: &Job, code: &[u8], options: &Options) -> Result<Translated, Failure> {
    if matches!(job.stage.as_str(), "hs" | "ds" | "gs" | "ts" | "ms") {
        return Err(Failure::new(
            "not ported",
            format!("unported: {} stage in SPIR-V backend", job.stage),
        ));
    }
    if job.mesh_stage.is_some() {
        return Err(Failure::new(
            "not ported",
            "unported: task/mesh stage in SPIR-V backend",
        ));
    }
    let structured = structure_job(job, code).map_err(Failure::from_err)?;
    translate_structured(&structured, options)
}

/// Translate an already-structured program into Vulkan 1.2 SPIR-V words + reflection.
pub fn translate_structured(s: &Structured, options: &Options) -> Result<Translated, Failure> {
    emit::emit_module(s, options)
}
