//! The UIKit scene owns one layer and one process-lifetime game.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nxkit_metal::{Context, DisplayLink, DisplayTick, FrameHooks, FrameInterval, Presenter};
use objc2::MainThreadMarker;

use crate::hostenv::RunSettings;
use crate::refresh::ScreenFacts;
use crate::{HostError, Result, loader, run, seams, stop, thread};

struct Scene {
    audio: sys::SceneAudio,
    gameplay_keys: Vec<u8>,
    ctx: Context,
    link: DisplayLink,
    _presenter: Presenter,
    _game: loader::Loaded,
}

thread_local! {
    static SCENE: RefCell<Option<Scene>> = const { RefCell::new(None) };
}

fn prepare(root: &Path, home: PathBuf) -> Result<run::Prepared> {
    let mut settings = RunSettings::from_env(&nxkit_abi::env::Env::capture());
    settings.host.home = Some(home);
    settings.host.save = None;
    settings.host.pause_unfocused = true;
    settings.gpu.gpu_buffer_pools = true;
    // The Core ML feeder can submit after the scene resigns active. Keep its work on the foreground-gated Metal path.
    for (_, network) in &mut settings.gpu.native {
        network.ane = false;
    }
    settings
        .install()
        .map_err(|e| HostError::Settings(e.to_string()))?;
    run::prepare(root, &settings)
}

fn start(
    mtm: MainThreadMarker,
    layer: sys::Layer,
    game: run::Prepared,
    hz: u32,
    on_error: sys::LaunchError,
    audio: sys::SceneAudio,
) -> Result<()> {
    let presenter = layer.presenter(&game.ctx)?;
    let plan = game.refresh.apply(&ScreenFacts {
        name: "UIScreen".into(),
        display: None,
        max_fps: hz,
        adaptive: false,
    });
    let link = DisplayLink::new(
        mtm,
        &presenter,
        FrameInterval::from_hz(plan.link_hz),
        Arc::new(SceneTicks(game.hooks)),
    );
    game.ctx
        .set_foreground(true)
        .map_err(|e| HostError::App(e.to_string()))?;
    let gameplay_keys = nxkit_svc_input::gameplay_keys();
    thread::start_main_reporting(game.boot, game.layout.main_stack.end(), move |message| {
        stop::request(message);
        sys::report(on_error, message);
    })?;
    SCENE.with_borrow_mut(|scene| {
        *scene = Some(Scene {
            audio,
            gameplay_keys,
            ctx: game.ctx,
            link,
            _presenter: presenter,
            _game: game.loaded,
        })
    });
    Ok(())
}

// Only the platform display link receives these hooks. The backend keeps its own frame hooks.
struct SceneTicks(Arc<dyn FrameHooks>);

impl FrameHooks for SceneTicks {
    fn display_tick(&self, tick: DisplayTick) {
        if stop::requested() {
            set_active(false);
        } else {
            self.0.display_tick(tick);
        }
    }
}

fn set_active(active: bool) {
    if MainThreadMarker::new().is_none() {
        return;
    }
    SCENE.with_borrow(|scene| {
        let Some(scene) = scene.as_ref() else { return };
        let active = active && !stop::requested();
        if !active {
            scene.link.set_paused(true);
        }
        if let Err(e) = scene.ctx.set_foreground(active) {
            eprintln!("nxkit-host: {e}");
        }
        (scene.audio)(active);
        nxkit_svc_input::set_blocked(!active);
        seams::focus_changed(active);
        if active {
            scene.link.set_paused(false);
        }
    });
}

fn set_audio_active(active: bool) {
    if let Err(e) = nxkit_svc_audio::set_foreground(active && !stop::requested()) {
        eprintln!("nxkit-audio: {e}");
    }
}

// All raw UIKit arguments stay inside this FFI boundary.
#[allow(unsafe_code)]
mod sys {
    use super::{Context, HostError, MainThreadMarker, Path, PathBuf, Presenter, Result};
    use std::ffi::{CStr, CString, OsStr, c_char, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::ptr::NonNull;

    pub(super) type LaunchError = extern "C" fn(*const c_char);
    pub(super) type SceneAudio = extern "C" fn(bool);

    // Game.m copies this string before the callback returns, including on the guest thread.
    pub(super) fn report(callback: LaunchError, message: &str) {
        eprintln!("nxkit-host: {message}");
        let text = CString::new(message);
        callback(
            text.as_deref()
                .unwrap_or(c"Could not start the game.")
                .as_ptr(),
        );
    }

    pub(super) struct Layer(NonNull<c_void>);

    impl Layer {
        pub(super) fn presenter(&self, ctx: &Context) -> Result<Presenter> {
            // SAFETY: Game.m lends its live GameView's CAMetalLayer. The presenter retains it.
            unsafe { Presenter::from_raw_layer(ctx, self.0) }
                .map_err(|e| HostError::App(format!("Metal layer: {e}")))
        }
    }

    // Only a Send value can cross from the preparation queue to the UIKit scene.
    fn transfer<T: Send>(value: T) -> *mut c_void {
        Box::into_raw(Box::new(value)).cast()
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn nxkit_prepare(
        bundle: *const c_char,
        home: *const c_char,
        on_error: LaunchError,
    ) -> *mut c_void {
        let result = (|| {
            if bundle.is_null() || home.is_null() || MainThreadMarker::new().is_some() {
                return Err(HostError::App(
                    "game preparation requires paths and a worker thread".into(),
                ));
            }
            // SAFETY: Game.m owns both NSStrings for the duration of this call on its worker.
            let (root, home) = unsafe { (CStr::from_ptr(bundle), CStr::from_ptr(home)) };
            let root = Path::new(OsStr::from_bytes(root.to_bytes()));
            let home = PathBuf::from(OsStr::from_bytes(home.to_bytes()));
            if !root.is_absolute() || !home.is_absolute() {
                return Err(HostError::App(
                    "expected absolute bundle and sandbox paths".into(),
                ));
            }
            super::prepare(root, home)
        })();
        match result {
            Ok(game) => transfer(game),
            Err(error) => {
                report(on_error, &error.to_string());
                std::ptr::null_mut()
            }
        }
    }

    #[unsafe(no_mangle)]
    unsafe extern "C" fn nxkit_start(
        prepared: *mut c_void,
        layer: *mut c_void,
        hz: u32,
        on_error: LaunchError,
        audio: SceneAudio,
    ) -> bool {
        let result = (|| {
            let prepared =
                NonNull::new(prepared).ok_or_else(|| HostError::App("missing game".into()))?;
            // SAFETY: Game.m hands the unique result of nxkit_prepare back exactly once.
            let game = unsafe { Box::from_raw(prepared.cast::<crate::run::Prepared>().as_ptr()) };
            let mtm = MainThreadMarker::new()
                .ok_or_else(|| HostError::App("UIKit main thread required".into()))?;
            let layer =
                NonNull::new(layer).ok_or_else(|| HostError::App("missing Metal layer".into()))?;
            if hz == 0 {
                return Err(HostError::App("missing screen rate".into()));
            }
            super::start(mtm, Layer(layer), *game, hz, on_error, audio)
        })();
        if let Err(error) = result {
            report(on_error, &error.to_string());
            return false;
        }
        true
    }

    #[unsafe(no_mangle)]
    extern "C" fn nxkit_maps_gameplay_key(usage: usize) -> bool {
        let Ok(key) = u8::try_from(usage) else {
            return false;
        };
        !super::stop::requested()
            && super::SCENE.with_borrow(|scene| {
                scene
                    .as_ref()
                    .is_some_and(|s| s.gameplay_keys.contains(&key))
            })
    }

    #[unsafe(no_mangle)]
    extern "C" fn nxkit_set_audio_active(active: bool) {
        super::set_audio_active(active);
    }

    #[unsafe(no_mangle)]
    extern "C" fn nxkit_set_active(active: bool) {
        super::set_active(active);
    }
}
