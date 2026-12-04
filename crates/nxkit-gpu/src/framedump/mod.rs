//! Binary dump and deterministic collection of single-frame GPU inputs for offline replay.

mod codec;
mod codec_detail;
mod codec_frame;
mod codec_intern;
mod codec_snap;
mod collect;
mod data;

pub use codec::{decode, encode};
pub(crate) use collect::collect_and_encode;
pub use data::{FrameDump, GpuTexDump};
