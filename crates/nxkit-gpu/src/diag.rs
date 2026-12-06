//! The opt-in diagnostics of the encoder: categories, knobs, filters and the sampled frame.
//!
//! Everything here is off unless an environment variable turns it on, and costs one cached check otherwise.
//! `docs/diagnostics.md` lists every category, knob and variable.
//!
//! - [`diag`]: `NXKIT_DIAG`, a comma separated list of categories (`all` for every one), shared with `nxkit-nvn` and
//!   `nxkit-rt` through [`nxkit_nvn::diag::on`].
//! - [`knob`]: `NXKIT_KNOB`, experiments that change what the encoder does. The key is live (W35), and the encoder
//!   reads it again on the next frame after a change. `NXKIT_KNOB_FILE` names a file with the same list that is read
//!   again every frame. While the file can be read, it wins over the key.
//! - [`nobar`]: the file `nobar` in the diagnostics directory holds a pass range ("lo hi") that gets full barriers,
//!   for bisecting a barrier problem. It is read every frame too.
//! - [`tex_match`]: `NXKIT_DIAG_TEX` narrows the texture and pass categories to the textures of one format or size.
//! - [`sampled`]: the per-draw categories print on one frame out of [`SAMPLE_EVERY`], so they stay readable.
//! - [`watched`]: `NXKIT_WATCH_TEX` names texture ids whose passes and copies are printed.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use nxkit_metal::Format;
use nxkit_nvn::resource::TexId;

/// Whether `NXKIT_DIAG` names `cat` or `all`.
pub(crate) fn diag(cat: &str) -> bool {
    nxkit_nvn::diag::on(cat)
}

/// The directory of the diagnostic files: `NXKIT_DIAG_DIR`, `/tmp/fmap` without it. The `nobar` file is read from it,
/// the `img` pictures are written into it.
pub(crate) fn diag_dir() -> &'static PathBuf {
    &crate::settings::env().diag_dir
}

/// The knobs, by name. Each one changes what the encoder does, for experiments while debugging a game. They are not
/// meant to render correctly.
const KNOBS: &[&str] = &[
    // The depth and stencil tests are off.
    "nodepth",
    // Turns the stencil test off and leaves the depth test.
    "nostencil",
    // Culling is off.
    "nocull",
    // A render pass with vertex stage stores between other draws is not split around them (`encode/split.rs`).
    "nosplit",
    // Transform feedback captures do not run (`feedback`): their readers are left out.
    "nofeedback",
    // The depth bias is zero.
    "nooffset",
    // A draw into four colour targets that the fragment shader all writes gets constant G-buffer values.
    "flat",
    // The depth test `equal` becomes `always`.
    "noeq",
    // Every draw into one colour target is painted magenta, or only the fragment programs of `NXKIT_PAINT_FS`.
    "paint",
    // Like `paint`, with the absolute value of the first varying as the colour.
    "paintdir",
    // A cube view is made as a cube array.
    "cubearr",
    // Every pass gets a full barrier from all earlier work.
    "allbar",
    // No pass gets a barrier. Wrong on purpose: it measures what the barriers cost the GPU.
    "nobarrier",
    // `nvnSyncWait` returns at once and does not wait for the GPU. Wrong on purpose: the game may write memory that the
    // frame on the GPU still reads. It measures what the wait for the newest fence costs.
    "nowait",
    // A render pass that samples what an earlier pass wrote holds its vertex stage too, also when no vertex shader of
    // it samples (the behaviour before the barriers looked at the stages of the bindings).
    "vsbar",
    // The pass plan keeps render passes that do nothing, and does not merge across a dropped pass or a change of the
    // target set (the behaviour before). For comparing the frame time.
    "nopassmerge",
    // The pass plan does not learn dead stores of scratch targets from the frames before.
    "noloadstore",
    // Opt in: a colour attachment that the first draw of its pass visibly covers whole (one full-screen triangle with
    // no vertex input, full viewport, no blend, no test) loads nothing. The shader may still discard, so it is off.
    "coverload",
    // A render condition whose two operands both are plain guest memory (not a report of the table) renders.
    "rcflag",
    // A render condition with an unknown result is left out instead of rendered.
    "rcunk",
    // Same-frame GPU conditional rendering (`nxkit_cond_draw`) is disabled; unknown conditions render unconditionally.
    "rcnogpu",
    // Every `SetRenderEnableConditional` renders. `SetRenderEnable` is not changed.
    "rcall",
    // The same as `NXKIT_RENDERCOND_STALE=0`, switched while the game runs: no counter of an earlier report is read.
    "rcnostale",
    // The same as `NXKIT_RENDERCOND=3d`, switched while the game runs: a false condition leaves out draws and clears only.
    "rc3d",
    // A Metal texture that the frame made new and that gets no upload is cleared to zero before the frame uses it.
    "freshzero",
    // The supersede rule of the texture store is off, the same as `NXKIT_TEX_SUPERSEDE=0`, switched while the game
    // runs, to compare both at one place.
    "nosupersede",
    // The blend word of every pixel shader is 0: a source colour with the blend factor 0 is not set to 0 in the shader,
    // and the Apple blender gives NaN for `0 x NaN`. It shows the blots that the rule removes.
    "nobz",
    // With `NXKIT_DIAG=meshvis`, every frame is a sampled frame.
    "meshvisall",
    // With `NXKIT_DIAG=nanscan`, a pass that loads its colour target counts the target before the pass too, also when
    // `NXKIT_DIAG_FS` is empty.
    "nanload",
    // With `NXKIT_DIAG=nanscan`, the storage images of every compute dispatch are counted before and after the compute
    // pass, also when `NXKIT_DIAG_FS` is empty.
    "nancomp",
    // With `NXKIT_DIAG=ubodump`, every dispatch of a sampled frame is dumped, not only the listed programs (400 lines).
    "ubodumpall",
    // The draws of the programs of `NXKIT_DIAG_FS` print nothing and use none of their lines: set it until the game
    // reaches the scene to look at, then clear it.
    "fsquiet",
    // The temporal upscale (`tupscale`) flips the sign of the jitter in x (`tupjx`) or y (`tupjy`), or of the motion
    // in x (`tupmx`) or y (`tupmy`), to find a wrong sign while the game runs.
    "tupjx",
    "tupjy",
    "tupmx",
    "tupmy",
    // With `NXKIT_DIAG=lum,img`, targets of the main resolution are written texel by texel (`lum.rs`), for formats of
    // 4 bytes per texel.
    "imgfull",
];

const _: () = assert!(KNOBS.len() <= 64);

/// Compile-time `u64` bitmask constants corresponding to [`KNOBS`] for O(1) hotpath checks.
pub(crate) struct KnobBits;

#[allow(dead_code)]
impl KnobBits {
    pub(crate) const NO_DEPTH: u64 = 1 << 0;
    pub(crate) const NO_STENCIL: u64 = 1 << 1;
    pub(crate) const NO_CULL: u64 = 1 << 2;
    pub(crate) const NO_SPLIT: u64 = 1 << 3;
    pub(crate) const NO_FEEDBACK: u64 = 1 << 4;
    pub(crate) const NO_OFFSET: u64 = 1 << 5;
    pub(crate) const FLAT: u64 = 1 << 6;
    pub(crate) const NO_EQ: u64 = 1 << 7;
    pub(crate) const PAINT: u64 = 1 << 8;
    pub(crate) const PAINT_DIR: u64 = 1 << 9;
    pub(crate) const CUBE_ARR: u64 = 1 << 10;
    pub(crate) const ALL_BAR: u64 = 1 << 11;
    pub(crate) const NO_BARRIER: u64 = 1 << 12;
    pub(crate) const NO_WAIT: u64 = 1 << 13;
    pub(crate) const VS_BAR: u64 = 1 << 14;
    pub(crate) const NO_PASS_MERGE: u64 = 1 << 15;
    pub(crate) const NO_LOAD_STORE: u64 = 1 << 16;
    pub(crate) const COVER_LOAD: u64 = 1 << 17;
    pub(crate) const RC_FLAG: u64 = 1 << 18;
    pub(crate) const RC_UNK: u64 = 1 << 19;
    pub(crate) const RC_NO_GPU: u64 = 1 << 20;
    pub(crate) const RC_ALL: u64 = 1 << 21;
    pub(crate) const RC_NO_STALE: u64 = 1 << 22;
    pub(crate) const RC_3D: u64 = 1 << 23;
    pub(crate) const FRESH_ZERO: u64 = 1 << 24;
    pub(crate) const NO_SUPERSEDE: u64 = 1 << 25;
    pub(crate) const NO_BZ: u64 = 1 << 26;
    pub(crate) const MESH_VIS_ALL: u64 = 1 << 27;
    pub(crate) const NAN_LOAD: u64 = 1 << 28;
    pub(crate) const NAN_COMP: u64 = 1 << 29;
    pub(crate) const UBO_DUMP_ALL: u64 = 1 << 30;
    pub(crate) const FS_QUIET: u64 = 1 << 31;
    pub(crate) const TUP_JX: u64 = 1 << 32;
    pub(crate) const TUP_JY: u64 = 1 << 33;
    pub(crate) const TUP_MX: u64 = 1 << 34;
    pub(crate) const TUP_MY: u64 = 1 << 35;
    pub(crate) const IMG_FULL: u64 = 1 << 36;
}

/// Returns the current active knob bitmask in O(1) via a single atomic load.
#[inline]
pub(crate) fn knob_bits() -> u64 {
    knobs().flags.load(Ordering::Relaxed)
}

/// Returns true if the given [`KnobBits`] bit is enabled.
#[inline]
pub(crate) fn knob_on(bit: u64) -> bool {
    knob_bits() & bit != 0
}

/// Whether `NXKIT_KNOB` (or the file of `NXKIT_KNOB_FILE`) names `name`.
pub(crate) fn knob(name: &str) -> bool {
    let bit = knob_bit(name);
    debug_assert!(bit != 0, "unknown knob {name}");
    knob_bits() & bit != 0
}

/// The names of the knobs that are on now.
pub(crate) fn knobs_on() -> Vec<&'static str> {
    let flags = knob_bits();
    KNOBS
        .iter()
        .enumerate()
        .filter(|(i, _)| flags & (1u64 << i) != 0)
        .map(|(_, k)| *k)
        .collect()
}

struct Knobs {
    flags: AtomicU64,
    file: Option<PathBuf>,
    /// The live generation of the last read of `NXKIT_KNOB`.
    seen: AtomicU64,
}

fn knobs() -> &'static Knobs {
    static K: OnceLock<Knobs> = OnceLock::new();
    K.get_or_init(|| {
        let flags = set_pass_options(parse_knobs(&crate::settings::live().knob));
        Knobs {
            flags: AtomicU64::new(flags),
            file: crate::settings::env().knob_file.clone(),
            seen: AtomicU64::new(nxkit_abi::live::generation()),
        }
    })
}

/// Hands the knobs that `nxkit-nvn` acts on to it: the two of the pass optimiser, which makes the plan, and the five
/// of the render conditions, which it decides on the guest thread. Returns `flags`.
fn set_pass_options(flags: u64) -> u64 {
    use nxkit_nvn::rendercond::force;
    nxkit_nvn::passes::set_options(
        flags & KnobBits::NO_PASS_MERGE == 0,
        flags & KnobBits::NO_LOAD_STORE == 0,
    );
    let on = |k: u64, bit: u8| if flags & k != 0 { bit } else { 0 };
    force::set_force(
        on(KnobBits::RC_FLAG, force::RCFLAG)
            | on(KnobBits::RC_UNK, force::RCUNK)
            | on(KnobBits::RC_ALL, force::RCALL)
            | on(KnobBits::RC_NO_STALE, force::NOSTALE)
            | on(KnobBits::RC_3D, force::ONLY_3D),
    );
    flags
}

fn knob_bit(name: &str) -> u64 {
    KNOBS
        .iter()
        .position(|k| *k == name)
        .map_or(0, |i| 1u64 << i)
}

fn parse_knobs(list: &str) -> u64 {
    list.split(',')
        .map(|s| knob_bit(s.trim()))
        .fold(0u64, |a, b| a | b)
}

/// The pass range `[lo, hi)` of the `nobar` file.
static NOBAR: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// The pass range of the `nobar` file, for the counters line.
pub(crate) fn nobar_range() -> Option<(usize, usize)> {
    NOBAR.lock().ok().and_then(|r| *r)
}

/// True when pass `index` lies in the range of the `nobar` file.
pub(crate) fn nobar(index: usize) -> bool {
    nobar_range().is_some_and(|(lo, hi)| (lo..hi).contains(&index))
}

/// Reads the `nobar` file and the knob file again, or `NXKIT_KNOB` after a change of a live setting. The encoder
/// calls it once per frame. Without `NXKIT_KNOB_FILE` and without the `nobar` file it costs one failed open.
pub(crate) fn refresh_knobs() {
    if let Ok(mut r) = NOBAR.lock() {
        *r = std::fs::read_to_string(diag_dir().join("nobar"))
            .ok()
            .and_then(|t| {
                let mut it = t.split_whitespace().filter_map(|w| w.parse::<usize>().ok());
                Some((it.next()?, it.next()?))
            });
    }
    let k = knobs();
    if let Some(value) = k
        .file
        .as_ref()
        .and_then(|f| std::fs::read_to_string(f).ok())
    {
        k.flags
            .store(set_pass_options(parse_knobs(&value)), Ordering::Relaxed);
        return;
    }
    let now = nxkit_abi::live::generation();
    if k.seen.swap(now, Ordering::Relaxed) != now {
        let flags = set_pass_options(parse_knobs(&crate::settings::live().knob));
        k.flags.store(flags, Ordering::Relaxed);
    }
}

/// The fragment program keys of `NXKIT_PAINT_FS` (comma separated) that the `paint` knobs paint. Empty paints every
/// draw into one colour target.
pub(crate) fn paint_programs() -> &'static [String] {
    &crate::settings::live().paint_fs
}

/// The fragment program keys of `NXKIT_DIAG_FS` (comma separated). With keys, the `draw` line prints every draw of
/// these programs and `nanscan` looks at the passes that hold one. Empty without the variable.
pub(crate) fn fs_programs() -> &'static [String] {
    &crate::settings::live().diag_fs
}

fn tex_filter() -> Option<&'static crate::settings::TexFilter> {
    crate::settings::live().diag_tex.as_ref()
}

/// Whether `NXKIT_DIAG_TEX` is set.
pub(crate) fn tex_filtered() -> bool {
    tex_filter().is_some()
}

/// Whether a texture passes `NXKIT_DIAG_TEX`. Without the variable every texture passes.
pub(crate) fn tex_match(format: Format, width: u32, height: u32, layers: u32) -> bool {
    let Some(f) = tex_filter() else { return true };
    f.size.is_none_or(|s| s == [width, height])
        && f.layers.is_none_or(|l| l == layers)
        && f.format
            .as_ref()
            .is_none_or(|n| *n == format!("{format:?}"))
}

/// The frames between two sampled frames.
pub(crate) const SAMPLE_EVERY: u64 = 300;

/// The number of the frame that the encoder works on.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// A request of the control socket (`sample`) that the next frame is a sampled frame. A flag that the control thread
/// sets and the encoder reads (W33, diagnostics).
static FORCE_NEXT: AtomicBool = AtomicBool::new(false);

/// The number of the frame that the request made a sampled frame. 0 when there is none.
static FORCED: AtomicU64 = AtomicU64::new(0);

/// Starts a frame for the diagnostics and gives its number.
pub(crate) fn begin_frame() -> u64 {
    let n = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
    if FORCE_NEXT.swap(false, Ordering::Relaxed) {
        FORCED.store(n, Ordering::Relaxed);
    }
    n
}

/// Makes the next frame a sampled frame, once.
pub(crate) fn force_sample() {
    FORCE_NEXT.store(true, Ordering::Relaxed);
}

/// The number of the frame that the encoder works on.
pub(crate) fn frame() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// True on the frames that the per-draw categories print: one frame out of [`SAMPLE_EVERY`], from the 150th on, so
/// the first one is past the boot screens. Also the frame that the `sample` verb asked for.
pub(crate) fn sampled() -> bool {
    let f = frame();
    f % SAMPLE_EVERY == SAMPLE_EVERY / 2 || f == FORCED.load(Ordering::Relaxed)
}

/// True for the first `max` calls with `budget` on the current frame. The budget starts again on the next frame.
pub(crate) fn sample_budget(budget: &AtomicU64, max: u32) -> bool {
    let f = frame();
    let v = budget.load(Ordering::Relaxed);
    if v >> 32 != f & 0xffff_ffff {
        budget.store((f & 0xffff_ffff) << 32, Ordering::Relaxed);
    }
    budget.fetch_add(1, Ordering::Relaxed) & 0xffff_ffff < u64::from(max)
}

/// True for the first `max` calls with `counter`.
pub(crate) fn first(counter: &AtomicU32, max: u32) -> bool {
    nxkit_nvn::diag::first(counter, max)
}

/// Whether `NXKIT_WATCH_TEX` (a comma separated list of texture ids) names `id`.
pub(crate) fn watched(id: TexId) -> bool {
    crate::settings::live().watch_tex.contains(&id.0)
}

/// `NXKIT_GPU_LABELS=1`, or a running GPU trace: the encoders of the passes get names (pass index, first attachment, draws) for Instruments.
pub(crate) fn gpu_labels() -> bool {
    crate::settings::live().gpu_labels || TRACING.load(Ordering::Relaxed)
}

/// True while a GPU trace of frames runs (`inspect::gpu_trace`): the passes get labels for these frames only.
static TRACING: AtomicBool = AtomicBool::new(false);

/// Turns the labels of a GPU trace on or off.
pub(crate) fn set_tracing(on: bool) {
    TRACING.store(on, Ordering::Relaxed);
}

/// Whether `NXKIT_SKIP_PROGRAMS` names a key or `NXKIT_SKIP_FILE` is set. One load of a cached value, so the check
/// of every draw costs nothing without a list.
pub(crate) fn skip_list_on() -> bool {
    skip_list_set(
        &crate::settings::live().skip_programs,
        crate::settings::env().skip_file.is_some(),
    )
}

/// True when `NXKIT_SKIP_PROGRAMS` holds a key or `NXKIT_SKIP_FILE` is set.
fn skip_list_set(programs: &[String], file: bool) -> bool {
    file || !programs.is_empty()
}

/// `NXKIT_SKIP_PROGRAMS=<key>,<key>`: dispatches whose compute shader has one of these keys are not run, and draws whose vertex, task, mesh or fragment
/// program has one are left out (`Skip::Listed`). A debugging aid
/// to find which pass of a chain turns a picture black, or which pass costs the GPU time.
///
/// `NXKIT_SKIP_FILE=<path>` does the same with the keys in a file (comma or line separated), read again twice a
/// second, so one run can measure one program after the other while the game stays in the same scene.
pub(crate) fn skipped_program(key: &str) -> bool {
    if !skip_list_on() {
        return false;
    }
    use crate::settings::skip_keys as parse;
    use std::sync::{Mutex, PoisonError};
    use std::time::{Duration, Instant};
    let keys = &crate::settings::live().skip_programs;
    if keys.iter().any(|k| k == key) {
        return true;
    }
    let Some(path) = &crate::settings::env().skip_file else {
        return false;
    };
    static READ: Mutex<Option<(Instant, Vec<String>)>> = Mutex::new(None);
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    let stale = read
        .as_ref()
        .is_none_or(|(at, _)| at.elapsed() > Duration::from_millis(500));
    if stale {
        let keys = std::fs::read_to_string(path)
            .map(|v| parse(&v))
            .unwrap_or_default();
        *read = Some((Instant::now(), keys));
    }
    read.as_ref()
        .is_some_and(|(_, keys)| keys.iter().any(|k| k == key))
}

/// The largest texture (in bytes) that `NXKIT_DIAG=tiny` prints.
pub(crate) const TINY_MAX: u64 = 256;

/// True for the first 400 `tiny` lines of the run, then only on sampled frames.
pub(crate) fn tiny_line() -> bool {
    static N: AtomicU32 = AtomicU32::new(0);
    diag("tiny") && (N.fetch_add(1, Ordering::Relaxed) < 400 || sampled())
}

/// The bytes as little-endian floats and as hex words, `f32 [..] hex [..]`. A tail below 4 bytes is left out.
pub(crate) fn tiny_words(bytes: &[u8]) -> String {
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let f: Vec<String> = words
        .iter()
        .map(|w| format!("{}", f32::from_bits(*w)))
        .collect();
    let h: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
    format!("f32 [{}] hex [{}]", f.join(", "), h.join(" "))
}

/// The ranges `(address, len)` of `NXKIT_DIAG_WATCH=0xADDR:LEN,..` (len at most 512).
pub(crate) fn watch_ranges() -> &'static [(u64, usize)] {
    &crate::settings::live().diag_watch
}

/// The texture each handle resolved to, kept for the diagnostics that [`tracks_handles`] names: for example `barr` and
/// `nanscan` compare the textures that the draws of a pass bind with the textures that the barrier planner thinks the
/// pass reads.
static HANDLES: Mutex<Option<std::collections::HashMap<u64, TexId>>> = Mutex::new(None);

/// Whether a diagnostic needs the map of [`note_handle`]: `barr`, `nanscan` and `comp` read it through [`texture_of`], and so
/// does a trace of `NXKIT_TRACE_FS`. With all of them off, the resolve does not fill the map.
pub(crate) fn tracks_handles() -> bool {
    static ON: nxkit_abi::live::Memo = nxkit_abi::live::Memo::new();
    ON.flag(|| {
        diag("barr")
            || diag("nanscan")
            || diag("comp")
            || crate::settings::live().trace_fs.is_some()
    })
}

/// Remembers which texture a handle resolved to.
pub(crate) fn note_handle(handle: u64, id: TexId) {
    if let Ok(mut m) = HANDLES.lock() {
        m.get_or_insert_with(std::collections::HashMap::new)
            .insert(handle, id);
    }
}

/// The texture that a handle resolved to.
pub(crate) fn texture_of(handle: u64) -> Option<TexId> {
    HANDLES.lock().ok()?.as_ref()?.get(&handle).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_skip_list_means_the_fast_path() {
        assert!(!skip_list_set(&[], false));
        assert!(!skip_list_set(&crate::settings::skip_keys(" , "), false));
        assert!(skip_list_set(&crate::settings::skip_keys("abc"), false));
        assert!(skip_list_set(&[], true));
        // Without a list, no key is skipped, whatever the process environment.
        if !skip_list_on() {
            assert!(!skipped_program("abc"));
        }
    }

    #[test]
    fn nanload_is_a_knob() {
        assert_ne!(knob_bit("nanload"), 0);
    }

    #[test]
    fn every_knob_has_its_own_bit() {
        assert!(KNOBS.len() <= 64);
        for (i, k) in KNOBS.iter().enumerate() {
            assert_eq!(knob_bit(k), 1u64 << i);
        }
        assert_eq!(KnobBits::NO_DEPTH, knob_bit("nodepth"));
        assert_eq!(KnobBits::NO_STENCIL, knob_bit("nostencil"));
        assert_eq!(KnobBits::NO_CULL, knob_bit("nocull"));
        assert_eq!(KnobBits::NO_SPLIT, knob_bit("nosplit"));
        assert_eq!(KnobBits::NO_FEEDBACK, knob_bit("nofeedback"));
        assert_eq!(KnobBits::NO_OFFSET, knob_bit("nooffset"));
        assert_eq!(KnobBits::FLAT, knob_bit("flat"));
        assert_eq!(KnobBits::NO_EQ, knob_bit("noeq"));
        assert_eq!(KnobBits::PAINT, knob_bit("paint"));
        assert_eq!(KnobBits::PAINT_DIR, knob_bit("paintdir"));
        assert_eq!(KnobBits::CUBE_ARR, knob_bit("cubearr"));
        assert_eq!(KnobBits::ALL_BAR, knob_bit("allbar"));
        assert_eq!(KnobBits::NO_BARRIER, knob_bit("nobarrier"));
        assert_eq!(KnobBits::NO_WAIT, knob_bit("nowait"));
        assert_eq!(KnobBits::VS_BAR, knob_bit("vsbar"));
        assert_eq!(KnobBits::NO_PASS_MERGE, knob_bit("nopassmerge"));
        assert_eq!(KnobBits::NO_LOAD_STORE, knob_bit("noloadstore"));
        assert_eq!(KnobBits::COVER_LOAD, knob_bit("coverload"));
        assert_eq!(KnobBits::RC_FLAG, knob_bit("rcflag"));
        assert_eq!(KnobBits::RC_UNK, knob_bit("rcunk"));
        assert_eq!(KnobBits::RC_NO_GPU, knob_bit("rcnogpu"));
        assert_eq!(KnobBits::RC_ALL, knob_bit("rcall"));
        assert_eq!(KnobBits::RC_NO_STALE, knob_bit("rcnostale"));
        assert_eq!(KnobBits::RC_3D, knob_bit("rc3d"));
        assert_eq!(KnobBits::FRESH_ZERO, knob_bit("freshzero"));
        assert_eq!(KnobBits::NO_SUPERSEDE, knob_bit("nosupersede"));
        assert_eq!(KnobBits::NO_BZ, knob_bit("nobz"));
        assert_eq!(KnobBits::MESH_VIS_ALL, knob_bit("meshvisall"));
        assert_eq!(KnobBits::NAN_LOAD, knob_bit("nanload"));
        assert_eq!(KnobBits::NAN_COMP, knob_bit("nancomp"));
        assert_eq!(KnobBits::UBO_DUMP_ALL, knob_bit("ubodumpall"));
        assert_eq!(KnobBits::FS_QUIET, knob_bit("fsquiet"));
        assert_eq!(KnobBits::TUP_JX, knob_bit("tupjx"));
        assert_eq!(KnobBits::TUP_JY, knob_bit("tupjy"));
        assert_eq!(KnobBits::TUP_MX, knob_bit("tupmx"));
        assert_eq!(KnobBits::TUP_MY, knob_bit("tupmy"));
        assert_eq!(KnobBits::IMG_FULL, knob_bit("imgfull"));
        assert_eq!(knob_bit("unknown"), 0);
        assert_eq!(
            parse_knobs("nocull, noeq"),
            knob_bit("nocull") | knob_bit("noeq")
        );
    }
}
