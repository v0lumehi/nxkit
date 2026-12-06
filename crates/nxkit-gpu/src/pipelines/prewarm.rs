//! The pipelines of the list, made before the first frame.
//!
//! The list (`record.rs`) says which pipelines the earlier runs needed. This module makes each one under the key that
//! the encoder will ask for, so the cache holds it when the first draw comes. A pipeline is made through the same
//! calls as a draw's (`build_render`, `mesh_traced`, `compute_traced`). A render pipeline the build archived fully
//! specialized (a recorded state, `nxb-archive` `exact.rs`), a pipeline of a runtime archive and a compute pipeline
//! of a shard are archive loads. One that no archive holds is compiled here, once, not specialized
//! (`RenderPipelineDesc::persist`: the serializer captures compiles and not specializations), and the runtime archive
//! is written when the last worker is done, before `prewarm.done` and before the line that reports the start, so the
//! next start loads it. A mesh pipeline is always a compile (an archive cannot be asked for one).
//!
//! The start waits for the work, up to `NXKIT_PIPELINE_PREWARM_WAIT` seconds (20), unless the list is one this app
//! build has not made yet (the identity folder has no `prewarm.done`, see `carry.rs`): then it waits for all of it,
//! however long, because a pipeline that is neither in the shipped archive nor in a runtime archive is compiled here,
//! once, and a draw that meets it later waits a frame or more for a background compile and is skipped meanwhile. The
//! list was recorded by an earlier build, so this is a one-time cost of a rebuilt app. A line says how far it is every
//! second, and the host's loading screen (`screen.rs`) shows it. A draw that finds its pipeline
//! missing waits a frame or more for a background compile, and a start that is a few seconds longer costs less than the
//! hitches of the first minutes. Waiting is bounded because the guest's first call into the GPU must not stall for a
//! long time on a list that grew over many sessions: what is not done by then goes on in the background threads while
//! the first frames run (a draw that asks for a pipeline the threads have not reached builds it itself, as before). The
//! work runs on several threads, as many as the background builds use. One line gives the counts and the time, and a
//! line says how far it is while the start waits (every 2 s, every second when it waits for all).
//!
//! When the list is done the open shards of the build archive are closed (`NXKIT_SHARD_TRIM=0` keeps them).
//! `newArchiveWithURL` holds each shard file in malloc memory (1.1 to 1.6 GB measured for 34 to 38 open archives). When
//! it is idle after the prewarm, it is the first memory that macOS compresses. A later draw that needs a shard opens it
//! again.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::time::{Duration, Instant};

use super::record::{Entry, MeshRec, RenderRec, Seen};
use super::*;

/// What became of one entry.
#[derive(Clone, Copy)]
enum Outcome {
    Cached,
    Archive,
    Specialized,
    Compiled,
    Compute,
    Failed,
    Skipped,
}

const NAMES: [&str; 7] = [
    "cached",
    "archive",
    "specialized",
    "compiled",
    "compute",
    "failed",
    "skipped",
];

impl From<Source> for Outcome {
    fn from(s: Source) -> Self {
        match s {
            Source::Cached => Self::Cached,
            Source::Archive(_) => Self::Archive,
            Source::Specialized(_) => Self::Specialized,
            Source::Compiled(_) => Self::Compiled,
        }
    }
}

/// Specialized function constants declared in a stage's `_b.json`.
#[derive(Clone, Copy, Default)]
struct StageFc {
    gmem_flat: bool,
    pool_nomark: bool,
    no_border: bool,
    no_bz: bool,
}

impl StageFc {
    fn gmem_flat(self, on: bool) -> Option<bool> {
        self.gmem_flat.then_some(on)
    }

    fn pool_nomark(self, on: bool) -> Option<bool> {
        self.pool_nomark.then_some(on)
    }

    fn no_border(self) -> Option<bool> {
        self.no_border.then_some(true)
    }
}

fn read_stage_fc(dir: &Path, stem: &str) -> StageFc {
    let json_path = dir.join(format!("{stem}.json"));
    let json_path = if json_path.is_file() {
        json_path
    } else if let Some(base) = stem.strip_suffix("_bp") {
        dir.join(format!("{base}_b.json"))
    } else {
        json_path
    };
    let Ok(text) = std::fs::read_to_string(&json_path) else {
        return StageFc::default();
    };
    let Some(json) = crate::json::parse(&text) else {
        return StageFc::default();
    };
    let flag = |k| {
        json.get(k)
            .and_then(crate::json::Json::as_bool)
            .unwrap_or(false)
    };
    StageFc {
        gmem_flat: flag("gmem_flat_fc"),
        pool_nomark: flag("pool_nomark_fc"),
        no_border: flag("no_border_fc"),
        no_bz: flag("no_bz_fc"),
    }
}

/// The shared state of the worker threads.
struct Work {
    entries: Vec<Entry>,
    next: AtomicUsize,
    finished: AtomicUsize,
    /// The first entries that the start waits for whatever the budget (the shipped list), and how many of them are
    /// done.
    must: usize,
    must_done: AtomicUsize,
    alive: AtomicUsize,
    counts: [AtomicUsize; 7],
    libs: Mutex<HashMap<String, Option<(ShaderLibrary, StageFc)>>>,
    cache: Arc<PipelineCache>,
    has_fallbacks: Arc<AtomicBool>,
    fallbacks: Arc<Mutex<FastSet<u64>>>,
    gmem_flat: bool,
    pool_nomark: bool,
    ctx: Context,
    dir: PathBuf,
    start: Instant,
    /// The start stopped waiting: the last worker prints the line.
    detached: AtomicBool,
    over: (Mutex<()>, Condvar),
    /// Written when every pipeline is made (`carry::DONE_FILE`).
    marker: Option<PathBuf>,
    /// Runs once when the last worker is done, before the marker is written and the start is told: the runtime
    /// archive and the list are written there, so that what the start had to compile is on disk when it reports done.
    after: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Work {
    fn lib(&self, stem: &str) -> Option<(ShaderLibrary, StageFc)> {
        if let Some(l) = self
            .libs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(stem)
        {
            return l.clone();
        }
        let path = self.dir.join(format!("{stem}.metallib"));
        let l = path
            .is_file()
            .then(|| {
                ShaderLibrary::from_path(&self.ctx, &path)
                    .ok()
                    .map(|lib| (lib, read_stage_fc(&self.dir, stem)))
            })
            .flatten();
        self.libs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(stem.to_string(), l.clone());
        l
    }

    fn render(&self, r: &RenderRec) -> Option<Outcome> {
        let (key, vertex_key) = r.key.zip(r.vertex_key)?;
        let (vl, vfc) = self.lib(&r.vertex.0)?;
        let frag = match &r.fragment {
            Some((s, _)) => Some(self.lib(s)?),
            None => None,
        };
        let ffc = frag.as_ref().map(|(_, fc)| *fc);
        let fragment = frag
            .as_ref()
            .zip(r.fragment.as_ref())
            .map(|((l, _), (_, e))| (l, e.as_str()));
        let mut desc = RenderPipelineDesc::new((&vl, r.vertex.1.as_str()), fragment, &[]);
        desc.colors = r.colors.clone();
        desc.vertex_layout = r.layout.clone();
        desc.topology = r.topology;
        desc.sample_count = r.samples;
        desc.alpha_to_coverage = r.a2c;
        desc.support_icb = r.icb;
        desc.gmem_flat = [
            vfc.gmem_flat(self.gmem_flat),
            ffc.and_then(|f| f.gmem_flat(self.gmem_flat)),
        ];
        desc.pool_nomark = [
            vfc.pool_nomark(self.pool_nomark),
            ffc.and_then(|f| f.pool_nomark(self.pool_nomark)),
        ];
        desc.no_border = [vfc.no_border(), ffc.and_then(StageFc::no_border)];
        desc.no_bz = ffc.and_then(|f| f.no_bz.then_some(false));
        // what no archive holds is compiled, so that the runtime archive keeps it for the next start
        desc.persist = true;
        let at = if r.fallback { key ^ FALLBACK_KEY } else { key };
        if self.cache.cached_render(at).is_some() {
            return Some(Outcome::Cached);
        }
        if r.fallback {
            let mut set = self
                .fallbacks
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            set.insert(key);
            set.insert(vertex_key);
            self.has_fallbacks.store(true, Ordering::Release);
        }
        Some(
            build_render(
                &self.cache,
                &self.has_fallbacks,
                &self.fallbacks,
                key,
                vertex_key,
                &mut desc,
            )
            .map_or(Outcome::Failed, |(_, s)| {
                // `NXKIT_DIAG=stats` or `pipe`: a compile says why the archive missed
                crate::pipelines::coverage::record(&self.cache, s, Some(&desc), "prewarm");
                s.into()
            }),
        )
    }

    fn mesh(&self, m: &MeshRec) -> Option<Outcome> {
        let key = m.key?;
        let load = |s: &Option<(String, String)>| match s {
            Some((stem, e)) => self
                .lib(stem)
                .map(|(l, fc)| Some((l, fc, e.clone()))),
            None => Some(None),
        };
        let (object, fragment) = (load(&m.object)?, load(&m.fragment)?);
        let (mesh_lib, mfc) = self.lib(&m.mesh.0)?;
        if self.cache.cached_render(key).is_some() {
            return Some(Outcome::Cached);
        }
        fn as_ref(s: &Option<(ShaderLibrary, StageFc, String)>) -> Option<(&ShaderLibrary, &str)> {
            s.as_ref().map(|(l, _, e)| (l, e.as_str()))
        }
        let ofc = object.as_ref().map(|(_, fc, _)| *fc);
        let ffc = fragment.as_ref().map(|(_, fc, _)| *fc);
        let desc = MeshPipelineDesc {
            object: as_ref(&object),
            mesh: (&mesh_lib, m.mesh.1.as_str()),
            fragment: as_ref(&fragment),
            colors: m.colors.clone(),
            sample_count: m.samples,
            alpha_to_coverage: m.a2c,
            object_threads: m.object_threads,
            mesh_threads: m.mesh_threads,
            payload_bytes: m.payload,
            gmem_flat: [
                ofc.and_then(|f| f.gmem_flat(self.gmem_flat)),
                mfc.gmem_flat(self.gmem_flat),
                ffc.and_then(|f| f.gmem_flat(self.gmem_flat)),
            ],
            pool_nomark: [
                ofc.and_then(|f| f.pool_nomark(self.pool_nomark)),
                mfc.pool_nomark(self.pool_nomark),
                ffc.and_then(|f| f.pool_nomark(self.pool_nomark)),
            ],
            no_border: [
                ofc.and_then(StageFc::no_border),
                mfc.no_border(),
                ffc.and_then(StageFc::no_border),
            ],
            no_bz: ffc.and_then(|f| f.no_bz.then_some(false)),
        };
        Some(
            self.cache
                .mesh_traced(key, &desc)
                .map_or(Outcome::Failed, |(_, s)| s.into()),
        )
    }

    fn make(&self, e: &Entry) -> Outcome {
        let done = match e {
            Entry::Render(r) => self.render(r),
            Entry::Mesh(m) => self.mesh(m),
            Entry::Compute(c) => c.key.zip(self.lib(&c.function.0)).map(|(key, (l, fc))| {
                if fc.gmem_flat || fc.pool_nomark || fc.no_border {
                    let consts = nxkit_metal::StageConsts {
                        gmem_flat: fc.gmem_flat(self.gmem_flat),
                        pool_nomark: fc.pool_nomark(self.pool_nomark),
                        no_border: fc.no_border(),
                        no_bz: None,
                    };
                    self.cache
                        .compute_specialized(key, &l, &c.function.1, consts)
                        .map_or(Outcome::Failed, |_| Outcome::Compute)
                } else {
                    self.cache.compute_traced(key, &l, &c.function.1).map_or(
                        Outcome::Failed,
                        |(_, s)| match s {
                            // a compute pipeline of the build's archive is a load, like a render pipeline's
                            Source::Compiled(_) => Outcome::Compute,
                            other => other.into(),
                        },
                    )
                }
            }),
        };
        done.unwrap_or(Outcome::Skipped)
    }

    fn line(&self, what: &str) -> String {
        let list: Vec<String> = NAMES
            .iter()
            .enumerate()
            .filter(|(i, _)| self.counts[*i].load(Ordering::Relaxed) > 0)
            .map(|(i, name)| format!("{name} {}", self.counts[i].load(Ordering::Relaxed)))
            .collect();
        format!(
            "nxkit-gpu: pipeline prewarm {what}: {} of {} in {:.1} s ({})",
            self.finished.load(Ordering::Relaxed),
            self.entries.len(),
            self.start.elapsed().as_secs_f64(),
            list.join(", ")
        )
    }
}

fn worker(w: &Work) {
    nxkit_metal::thread::set_user_initiated();
    loop {
        let i = w.next.fetch_add(1, Ordering::Relaxed);
        let Some(e) = w.entries.get(i) else { break };
        // a panic in one entry must not end the thread: the rest of the list still needs it
        let o = catch_unwind(AssertUnwindSafe(|| w.make(e))).unwrap_or(Outcome::Failed);
        w.counts[o as usize].fetch_add(1, Ordering::Relaxed);
        w.finished.fetch_add(1, Ordering::Relaxed);
        if i < w.must {
            w.must_done.fetch_add(1, Ordering::Relaxed);
        }
    }
    if w.alive.fetch_sub(1, Ordering::AcqRel) == 1 {
        w.libs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        if w.detached.load(Ordering::Acquire) {
            eprintln!("{}", w.line("finished in the background"));
        }
        // the shards of the build archive sit idle in malloc memory from here on (see the module)
        if crate::settings::env().shard_trim {
            let closed = w.cache.close_shards();
            if closed > 0 {
                eprintln!("nxkit-gpu: prewarm over, {closed} archive shards closed");
            }
        }
        if let Some(f) = w
            .after
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            f();
        }
        if let Some(m) = &w.marker {
            let _ = std::fs::write(m, b"");
        }
        let _g = w.over.0.lock().unwrap_or_else(PoisonError::into_inner);
        w.over.1.notify_all();
    }
}

/// The time the start waits before it shows the loading screen: a quick start shows none.
const SCREEN_AFTER: Duration = Duration::from_secs(1);

fn threads() -> usize {
    crate::settings::env().pipeline_threads.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8))
    })
}

impl Pipelines {
    /// Makes the pipelines of `seen` from the libraries in `shader_dir`. Waits for them up to the budget (see the
    /// module). What is left goes on in the background. `all` is the marker file to write when every pipeline is made,
    /// and says that the start waits for all of them without a budget. The first `must` entries (the shipped list) are
    /// waited for in any case.
    pub(super) fn prewarm(
        &self,
        seen: &Seen,
        must: usize,
        shader_dir: &Path,
        all: Option<PathBuf>,
        after: Option<Box<dyn FnOnce() + Send>>,
        screen: Option<Arc<dyn super::PrewarmScreen>>,
    ) {
        if seen.is_empty() {
            return;
        }
        let raw = seen.entries();
        let cap = crate::settings::env().pipeline_cache_cap;
        let (entries, must) = if all.is_none() && cap > 0 && raw.len() > cap {
            let split = must.min(raw.len());
            let tail = &raw[split..];
            let tail_slice = if tail.len() >= cap {
                &tail[tail.len() - cap..]
            } else {
                tail
            };
            let head_take = cap - tail_slice.len();
            let mut capped = Vec::with_capacity(cap);
            capped.extend_from_slice(&raw[..head_take]);
            capped.extend_from_slice(tail_slice);
            (capped, head_take)
        } else {
            (raw.to_vec(), must.min(raw.len()))
        };
        let total = entries.len();
        let n = threads().min(total);
        let w = Arc::new(Work {
            entries,
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            must,
            must_done: AtomicUsize::new(0),
            alive: AtomicUsize::new(n),
            counts: Default::default(),
            libs: Mutex::new(HashMap::new()),
            cache: self.cache.clone(),
            has_fallbacks: self.has_topology_fallbacks.clone(),
            fallbacks: self.topology_fallbacks.clone(),
            gmem_flat: self.gmem_flat.load(Ordering::Relaxed),
            pool_nomark: self.pool_nomark.load(Ordering::Relaxed),
            ctx: self.ctx.clone(),
            dir: shader_dir.to_path_buf(),
            start: Instant::now(),
            detached: AtomicBool::new(false),
            over: (Mutex::new(()), Condvar::new()),
            marker: all.clone(),
            after: Mutex::new(after),
        });
        let cap_note = if total < raw.len() {
            format!(" (capped from {})", raw.len())
        } else {
            String::new()
        };
        eprintln!(
            "nxkit-gpu: compiling shaders: making {total} pipelines on {n} threads{cap_note}{}",
            if all.is_some() {
                ", waiting for all of them (the list is from an earlier build, one time)"
            } else {
                ""
            }
        );
        let mut started = 0;
        for i in 0..n {
            let me = w.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("nxkit-prewarm-{i}"))
                .spawn(move || worker(&me));
            started += usize::from(spawned.is_ok());
        }
        // a thread that did not start leaves its share to the others. If no thread starts, the first draws build as
        // before
        if started < n {
            w.alive.fetch_sub(n - started, Ordering::AcqRel);
        }
        let budget = Duration::from_secs(crate::settings::env().pipeline_prewarm_wait);
        let every = Duration::from_secs(if all.is_some() { 1 } else { 2 });
        let mut screened = false;
        let mut shown = Instant::now();
        let mut g = w.over.0.lock().unwrap_or_else(PoisonError::into_inner);
        let waiting = || {
            all.is_some()
                || w.must_done.load(Ordering::Relaxed) < w.must
                || w.start.elapsed() < budget
        };
        while w.alive.load(Ordering::Acquire) > 0 && waiting() {
            g = w
                .over
                .1
                .wait_timeout(g, Duration::from_millis(100))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
            if w.start.elapsed() >= SCREEN_AFTER
                && let Some(s) = &screen
            {
                screened = true;
                s.update(w.finished.load(Ordering::Relaxed), w.entries.len());
            }
            if shown.elapsed() >= every {
                shown = Instant::now();
                eprintln!("{}", w.line("progress"));
            }
        }
        drop(g);
        if screened && let Some(s) = &screen {
            s.finish();
        }
        if w.alive.load(Ordering::Acquire) == 0 {
            eprintln!("{}", w.line("done"));
        } else {
            w.detached.store(true, Ordering::Release);
            // the last worker may have ended between the check and the flag
            if w.alive.load(Ordering::Acquire) == 0 {
                eprintln!("{}", w.line("done"));
            } else {
                eprintln!("{}", w.line("continues in the background"));
            }
        }
    }
}

/// A check against a real app, run by hand: `NXKIT_LOOKUP_APP=<run folder of the app> [NXKIT_LOOKUP_N=40]
/// NXKIT_DIAG=stats cargo test -p nxkit-gpu --lib lookup_of_a_real_app -- --ignored --nocapture`. It makes the first N
/// render pipelines of the app's list (`pipecache/seen-*.list`) from the app's shards and shaders, and prints what the
/// archive lookup did for each: the source, and for a compile the reason (`coverage.rs`). `NXKIT_LOOKUP_ALL=1` takes the
/// mesh and compute lines too, `NXKIT_PIPELINE_PREWARM_WAIT=600` waits for all of them. `NXKIT_LOOKUP_ARCHIVE=<file>`
/// uses one archive file instead of the shards, `NXKIT_LOOKUP_LIST=<file>` another list, `NXKIT_LOOKUP_SHADERS=<folder>`
/// another shader folder.
#[cfg(test)]
mod lookup {
    use super::*;

    #[test]
    #[ignore = "needs NXKIT_LOOKUP_APP, the run folder of a built app"]
    fn lookup_of_a_real_app() {
        let Ok(app) = std::env::var("NXKIT_LOOKUP_APP") else {
            eprintln!("NXKIT_LOOKUP_APP is not set: nothing checked");
            return;
        };
        let app = PathBuf::from(app);
        let n: usize = std::env::var("NXKIT_LOOKUP_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40);
        let list = std::env::var("NXKIT_LOOKUP_LIST")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                std::fs::read_dir(app.join("pipecache"))
                    .unwrap()
                    .flatten()
                    .map(|e| e.path())
                    .find(|p| {
                        p.file_name()
                            .is_some_and(|n| n.to_string_lossy().starts_with("seen-"))
                    })
                    .expect("a seen-*.list in pipecache")
            });
        let text = std::fs::read_to_string(list).unwrap();
        let mut keep = format!("{}\n", nxkit_pipestate::list::HEADER);
        let mut k = 0;
        // `NXKIT_LOOKUP_ALL=1`: the mesh and compute lines too (`N` counts them all)
        let all = std::env::var_os("NXKIT_LOOKUP_ALL").is_some();
        for l in text.lines().filter(|l| {
            l.starts_with("R\t") || all && (l.starts_with("M\t") || l.starts_with("C\t"))
        }) {
            if k < n {
                keep.push_str(l);
                keep.push('\n');
                k += 1;
            }
        }
        let seen = Seen::parse(&keep).unwrap();
        let ctx = Context::system_default().unwrap();
        let archive = match std::env::var("NXKIT_LOOKUP_ARCHIVE") {
            Ok(f) => nxkit_metal::ArchiveConfig {
                load: Some(PathBuf::from(f)),
                ..Default::default()
            },
            Err(_) => nxkit_metal::ArchiveConfig {
                shards: Some(app.join("pipelines")),
                ..Default::default()
            },
        };
        let shaders = std::env::var("NXKIT_LOOKUP_SHADERS")
            .map_or_else(|_| app.join("shaders"), PathBuf::from);
        let p = Pipelines::new(&ctx, &archive).unwrap();
        p.prewarm(&seen, 0, &shaders, None, None, None);
        eprintln!("{}", crate::pipelines::coverage::describe());
    }

    /// The runtime archive of the host keeps what a start had to make: `NXKIT_LOOKUP_APP=<run folder> [NXKIT_LOOKUP_N=60]
    /// cargo test -p nxkit-gpu --lib runtime_archive_keeps_what_the_start_made -- --ignored --nocapture`. A first
    /// pipeline cache with a serializer makes the first N render pipelines of the list, hands its capture to an archive
    /// file (`rotate_archive`, what `runtime.rs` does), and a second cache with that file as a runtime archive makes
    /// the same pipelines again. The counts of both lines say what the second one found.
    #[test]
    #[ignore = "needs NXKIT_LOOKUP_APP, the run folder of a built app"]
    fn runtime_archive_keeps_what_the_start_made() {
        let Ok(app) = std::env::var("NXKIT_LOOKUP_APP") else {
            return;
        };
        let app = PathBuf::from(app);
        let n: usize = std::env::var("NXKIT_LOOKUP_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        let list = std::env::var("NXKIT_LOOKUP_LIST")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                std::fs::read_dir(app.join("pipecache"))
                    .unwrap()
                    .flatten()
                    .map(|e| e.path())
                    .find(|p| {
                        p.file_name()
                            .is_some_and(|n| n.to_string_lossy().starts_with("seen-"))
                    })
                    .expect("a seen-*.list in pipecache")
            });
        let text = std::fs::read_to_string(list).unwrap();
        let mut keep = format!("{}\n", nxkit_pipestate::list::HEADER);
        let all = std::env::var_os("NXKIT_LOOKUP_ALL").is_some();
        for l in text
            .lines()
            .filter(|l| {
                l.starts_with("R\t") || all && (l.starts_with("M\t") || l.starts_with("C\t"))
            })
            .take(n)
        {
            keep.push_str(l);
            keep.push('\n');
        }
        let seen = Seen::parse(&keep).unwrap();
        let ctx = Context::system_default().unwrap();
        let shaders = app.join("shaders");
        let tmp = std::env::temp_dir().join(format!("nxkit-rt-keep-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let file = tmp.join("rt-0001.mtl4archive");
        // the build's archive: shards of the app, or one file (`NXKIT_LOOKUP_ARCHIVE`)
        let build =
            |runtime: Vec<PathBuf>, collect: bool| match std::env::var("NXKIT_LOOKUP_ARCHIVE") {
                Ok(f) => nxkit_metal::ArchiveConfig {
                    load: Some(PathBuf::from(f)),
                    runtime,
                    collect,
                    ..Default::default()
                },
                Err(_) => nxkit_metal::ArchiveConfig {
                    shards: Some(app.join("pipelines")),
                    runtime,
                    collect,
                    ..Default::default()
                },
            };
        let first = nxkit_metal::ArchiveConfig {
            exact_only: std::env::var_os("NXKIT_LOOKUP_EXACT_ONLY").is_some(),
            ..build(Vec::new(), true)
        };
        let p = Pipelines::new(&ctx, &first).unwrap();
        p.prewarm(&seen, 0, &shaders, None, None, None);
        let t = std::time::Instant::now();
        let written = p.cache.rotate_archive(&file);
        eprintln!(
            "capture: {:?}, {} bytes, {:.1} s",
            written.map_err(|e| e.to_string()),
            std::fs::metadata(&file).map_or(0, |m| m.len()),
            t.elapsed().as_secs_f64()
        );
        drop(p);
        let second = build(vec![file], false);
        let p = Pipelines::new(&ctx, &second).unwrap();
        p.prewarm(&seen, 0, &shaders, None, None, None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn read_stage_fc_parses_flags_and_falls_back_from_pull_stem() {
        let tmp = std::env::temp_dir().join(format!("nxkit-prewarm-fc-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("abcd_b.json"),
            br#"{"gmem_flat_fc":true,"pool_nomark_fc":true,"no_border_fc":true,"no_bz_fc":true}"#,
        )
        .unwrap();
        let fc = read_stage_fc(&tmp, "abcd_bp");
        assert!(fc.gmem_flat && fc.pool_nomark && fc.no_border && fc.no_bz);
        assert_eq!(fc.gmem_flat(false), Some(false));
        assert_eq!(fc.pool_nomark(true), Some(true));
        assert_eq!(fc.no_border(), Some(true));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
