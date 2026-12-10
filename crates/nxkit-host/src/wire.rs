//! The adapters between the service crates and the kernel: the system events, the guest threads that the services
//! start, and the hooks of the system service. `seams.rs` hands them to the crates.
//!
//! A seam that has no proper implementation yet stops the game with its name (R15).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use nxkit_hos::{GuestThread, Kernel};
use nxkit_svc_system::TextRequest;

use crate::guestjobs::Jobs;
use crate::{guestsym, stop};

/// The priority of the threads that a service starts when its seam gives none: `nn::os::DefaultThreadPriority`.
/// `nn::os::CreateThread` takes the priority of `nn::os`, 0 to 31, which is the kernel's minus 28. The kernel's default
/// 44 was 72 for the kernel, which refused it, and the SDK of Xenoblade Chronicles 3 aborted at its first movie.
const SERVICE_THREAD_PRIORITY: i32 = 16;
/// The stack of such a thread.
const SERVICE_THREAD_STACK: u64 = 0x10_0000;
/// The result code of a pacing bind that the kernel refused.
const BIND_REFUSED: u32 = 0x1;
/// The number of finished service threads that wait for a join before the next start joins them.
const REAP_AT: usize = 8;

fn kernel() -> Option<&'static Arc<Kernel>> {
    nxkit_rt::kernel()
}

fn need_kernel(what: &str) -> &'static Arc<Kernel> {
    match kernel() {
        Some(k) => k,
        None => stop::fatal(&format!("{what} was called before the kernel started")),
    }
}

/// Binds the `SystemEventType` of the guest at `event` to a new kernel event. It runs SDK code, so the caller is a
/// guest thread.
pub(crate) fn bind_system_event(event: u64, auto_clear: bool) {
    if let Err(why) = need_kernel("bind_system_event").bind_system_event(event, auto_clear) {
        stop::fatal(&format!("binding the system event at {event:#x}: {why}"));
    }
}

/// Signals the event that [`bind_system_event`] made for `event`.
pub(crate) fn signal_system_event(event: u64) {
    if let Err(why) = need_kernel("signal_system_event").signal_system_event(event) {
        eprintln!("nxkit-host: signalling the system event at {event:#x}: {why}");
    }
}

fn clear_system_event(event: u64) {
    if let Err(why) = need_kernel("clear_system_event").clear_system_event(event) {
        eprintln!("nxkit-host: clearing the system event at {event:#x}: {why}");
    }
}

fn dup_readable_handle(handle: u32) -> u32 {
    need_kernel("dup_readable_handle")
        .duplicate_readable_handle(handle)
        .unwrap_or(0)
}

fn fatal(message: &str) {
    stop::fatal(message)
}

/// The bind of the pacing service: the event of the game's `SystemEventType`, and the handle of its writable end. The
/// vsync event clears itself when a wait ends, as libnx loads it (`viGetDisplayVsyncEvent`). A game that waits and
/// never clears it, as Unity does, would otherwise run its frame loop without a wait.
pub(crate) fn pacing_bind(event: u64) -> Result<u32, u32> {
    let k = kernel().ok_or(BIND_REFUSED)?;
    k.bind_system_event(event, true).map_err(|_| BIND_REFUSED)?;
    Ok(k.system_event_writable_handle(event))
}

/// The guest threads that the services started and that nobody joined yet.
struct Threads {
    next: u64,
    live: Vec<(u64, GuestThread, Arc<AtomicBool>)>,
}

// Process-wide (W26): the guest threads of the audio and video services, reached through bare `fn` seams.
static THREADS: Mutex<Threads> = Mutex::new(Threads {
    next: 1,
    live: Vec::new(),
});

fn threads() -> std::sync::MutexGuard<'static, Threads> {
    THREADS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn spawn(
    body: impl FnOnce() + Send + 'static,
    priority: i32,
    stack: u64,
) -> Option<(u64, Arc<AtomicBool>)> {
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    let thread = GuestThread::spawn(
        move || {
            body();
            flag.store(true, Ordering::Release);
        },
        priority,
        stack,
    )
    .map_err(|why| eprintln!("nxkit-host: starting a service thread: {why}"))
    .ok()?;
    let mut t = threads();
    let id = t.next;
    t.next += 1;
    t.live.push((id, thread, done.clone()));
    Some((id, done))
}

/// Joins the threads that ended.
fn reap() {
    let ended: Vec<GuestThread> = {
        let mut t = threads();
        if t.live.len() < REAP_AT {
            return;
        }
        let (ended, live): (Vec<_>, Vec<_>) = std::mem::take(&mut t.live)
            .into_iter()
            .partition(|(_, _, done)| done.load(Ordering::Acquire));
        t.live = live;
        ended.into_iter().map(|(_, thread, _)| thread).collect()
    };
    for thread in ended {
        if let Err(why) = thread.join() {
            eprintln!("nxkit-host: joining a service thread: {why}");
        }
    }
}

fn audio_spawn(entry: extern "C" fn(u64), arg: u64, priority: i32, stack: usize) -> u64 {
    match spawn(move || entry(arg), priority, stack as u64) {
        Some((id, _)) => id,
        None => 0,
    }
}

fn audio_join(id: u64) {
    let thread = {
        let mut t = threads();
        t.live
            .iter()
            .position(|(i, _, _)| *i == id)
            .map(|k| t.live.swap_remove(k).1)
    };
    if let Some(thread) = thread
        && let Err(why) = thread.join()
    {
        eprintln!("nxkit-host: joining an audio thread: {why}");
    }
}

/// The audio service's view of the host.
pub(crate) fn audio_host() -> nxkit_svc_audio::Host {
    nxkit_svc_audio::Host {
        guest_sym: guestsym::audio_lookup,
        bind_system_event,
        signal_system_event,
        dup_readable_handle,
        spawn_guest_thread: audio_spawn,
        join_guest_thread: audio_join,
        fatal,
    }
}

// Process-wide (W26): the jobs of the video service that run on its guest thread (`guestjobs.rs`).
static GUEST_JOBS: LazyLock<Jobs> = LazyLock::new(Jobs::default);

/// The video service's view of the host.
pub(crate) struct VideoHost;

impl nxkit_svc_video::Host for VideoHost {
    fn resolve(&self, symbol: &str) -> Option<usize> {
        guestsym::video_lookup(symbol)
    }

    fn run_on_guest_thread(&self, delay: Duration, job: Box<dyn FnOnce() + Send>) {
        let on_guest = nxkit_hos::current_thread().is_some();
        if GUEST_JOBS.push(Instant::now() + delay, job, on_guest) {
            reap();
            if spawn(
                || loop {
                    GUEST_JOBS.next()();
                },
                SERVICE_THREAD_PRIORITY,
                SERVICE_THREAD_STACK,
            )
            .is_none()
            {
                stop::fatal("video seam run_on_guest_thread could not start a guest thread");
            }
        }
    }

    fn bind_system_event(&self, event: u64) {
        bind_system_event(event, false);
    }

    fn signal_system_event(&self, event: u64) {
        signal_system_event(event);
    }

    fn clear_system_event(&self, event: u64) {
        clear_system_event(event);
    }
}

static HANDHELD: AtomicBool = AtomicBool::new(false);

/// Tells the hooks whether the console is in handheld mode.
pub(crate) fn set_handheld(on: bool) {
    HANDHELD.store(on, Ordering::Relaxed);
}

/// The npad id of player 1: the handheld npad in handheld mode, else the first full key npad.
fn connected_npad() -> u32 {
    if HANDHELD.load(Ordering::Relaxed) {
        0x20
    } else {
        0
    }
}

/// The software keyboard: the host's text input screen (`textinput.rs`), which the game thread waits for.
fn text_input(req: &TextRequest) -> Option<String> {
    match crate::textinput::ask(req) {
        Ok(answer) => answer,
        Err(why) => stop::fatal(&format!("the software keyboard cannot show: {why}")),
    }
}

/// `nn::ro::LoadModule`: the module whose file has the SHA-256 of the image (R76).
fn nro_load(image: u64, size: u32) -> Option<nxkit_svc_system::NroLoaded> {
    let hash = match nxkit_abi::guest::with_slice(image, u64::from(size), nxb_model::sha256) {
        Ok(d) => d,
        Err(e) => {
            eprintln!(
                "nxkit-host: nn::ro::LoadModule: the image at {image:#x} + {size:#x} is not guest memory: {e:?}"
            );
            return None;
        }
    };
    match crate::nro::load(hash.as_bytes()) {
        Ok(l) => Some(nxkit_svc_system::NroLoaded {
            token: l.token,
            init: l.init,
        }),
        Err(crate::nro::LoadError::Unknown) => {
            if let Some(folder) = crate::nro_capture::folder() {
                capture(folder, hash.as_bytes(), image, size);
            }
            eprintln!(
                "nxkit-host: nn::ro::LoadModule: the build shipped no NRO with SHA-256 {} ({size:#x} bytes): it was not a file of the RomFS, so the load fails",
                hash.to_hex()
            );
            None
        }
        Err(crate::nro::LoadError::Twice(path)) => {
            eprintln!(
                "nxkit-host: nn::ro::LoadModule: the NRO {path} is loaded already, so the load fails"
            );
            None
        }
        Err(crate::nro::LoadError::Failed(e)) => stop::fatal(&format!("nn::ro::LoadModule: {e}")),
    }
}

/// The capture mode (`nxkit-host nro-capture`): writes the image that the build did not ship and ends the process with
/// status 0. The build reads the file.
fn capture(folder: &std::path::Path, hash: &[u8; 32], image: u64, size: u32) -> ! {
    let bytes = match nxkit_abi::guest::with_slice(image, u64::from(size), <[u8]>::to_vec) {
        Ok(b) => b,
        Err(e) => stop::tool_fatal(&format!(
            "nro-capture: the image at {image:#x} + {size:#x} is not guest memory: {e:?}"
        )),
    };
    match crate::nro_capture::write(folder, hash, &bytes) {
        Ok(path) => {
            eprintln!(
                "nxkit-host: nro-capture: nn::ro::LoadModule gave an NRO that the build did not ship, written to {} ({size:#x} bytes)",
                path.display()
            );
            std::process::exit(0)
        }
        Err(e) => stop::tool_fatal(&format!(
            "nro-capture: cannot write the NRO to {}: {e}",
            folder.display()
        )),
    }
}

fn nro_fini(token: u64) -> Option<u64> {
    crate::nro::fini(token)
}

fn nro_unload(token: u64) {
    if let Err(e) = crate::nro::unload(token) {
        stop::fatal(&format!("nn::ro::UnloadModule: {e}"));
    }
}

fn nro_symbol(token: u64, name: &str) -> Option<u64> {
    crate::nro::symbol(token, name)
}

fn quit() {
    stop::request("the game quit");
}

/// The hooks of the system service.
pub(crate) fn system_seams() -> nxkit_svc_system::Seams {
    nxkit_svc_system::Seams {
        guest_sym: Some(guestsym::system_lookup),
        hid_connected_npad: Some(connected_npad),
        text_input: Some(text_input),
        native_image_blank: Some(nxkit_svc_video::native_image_blank),
        native_image_free: Some(nxkit_svc_video::native_image_blank_free),
        guest_ns: None,
        execute_program: None,
        nro_load: Some(nro_load),
        nro_fini: Some(nro_fini),
        nro_unload: Some(nro_unload),
        nro_symbol: Some(nro_symbol),
        quit: Some(quit),
    }
}

/// The hooks with which the input service binds and signals its events.
pub(crate) fn input_hooks() -> nxkit_svc_input::SystemEventHooks {
    nxkit_svc_input::SystemEventHooks {
        bind: bind_system_event,
        signal: signal_system_event,
    }
}
