//! The startup order of the host (R47).
//!
//! 1. Read `game.json`.
//! 2. Place the modules: dyld maps the library, or the host maps the code from the library file and copies the data,
//!    and the one reservation holds everything, registered with `nxkit_abi::guest`. The GPU buffer over it comes
//!    next, and then the guard page.
//! 3. Start the kernel.
//! 4. Register the kernel and the IPC server and start the services.
//! 5. Finish the load: relocations, imports and gates.
//! 6. Attach the platform window to the Metal layer.
//! 7. Start the main guest thread, which boots the SDK and runs `nnMain` (R57).
//! 8. The platform scene or window drives the display link.
//!
//! The patches of the title are not applied here. The build applied them to the images (R2).

#[cfg(target_os = "ios")]
mod ios;

use crate::hostenv::RunSettings;
#[cfg(target_os = "macos")]
use std::path::PathBuf;
use std::sync::Arc;

use nxkit_metal::Context;

use crate::error::{HostError, Result};
use crate::graphics::Graphics;
use crate::manifest::Game;
#[cfg(target_os = "macos")]
use crate::stop;
#[cfg(target_os = "macos")]
use crate::sys::appkit::{self, AppEvents, MouseEvent, MouseMode, WindowConfig};
use crate::{loader, place, seams, sys, thread};

/// What the command line asks for.
#[cfg(target_os = "macos")]
#[derive(Debug, Clone)]
pub struct Options {
    /// The run folder, which holds `game.json`.
    pub root: PathBuf,
    /// Start in full screen.
    pub fullscreen: bool,
}

#[cfg(target_os = "macos")]
struct Events;

#[cfg(target_os = "macos")]
impl AppEvents for Events {
    fn focus_changed(&self, focused: bool) {
        seams::focus_changed(focused);
    }

    fn closing(&self) {
        stop::request("the window closed");
    }

    fn mouse(&self, event: MouseEvent) {
        seams::mouse(event);
    }

    fn mouse_mode(&self) -> MouseMode {
        seams::mouse_mode()
    }

    fn home_buttons(&self) -> crate::home::Buttons {
        seams::home_buttons()
    }

    fn home_input(&self, blocked: bool) {
        nxkit_svc_input::set_blocked(blocked);
    }

    fn game_focus(&self, focus: crate::home::GameFocus) {
        seams::game_focus(focus);
    }

    fn quit(&self, why: &'static str) {
        stop::request(why);
    }
}

/// Starts the control socket of the run (W35). A failure leaves the game running without it.
#[cfg(target_os = "macos")]
fn start_control(board: nxkit_abi::live::Board, game: &crate::manifest::Game, run: &RunSettings) {
    let mut info = vec![
        ("pid".to_string(), std::process::id().to_string()),
        ("game".to_string(), game.name.clone()),
        ("title_id".to_string(), game.title_id.clone()),
        ("version".to_string(), game.version.clone()),
    ];
    #[cfg(target_os = "macos")]
    info.push((
        "diag_dir".to_string(),
        run.gpu.diag_dir.display().to_string(),
    ));
    #[cfg(not(target_os = "macos"))]
    let _ = run;
    let mut control = crate::control::Control::new(board, info);
    crate::input_verbs::add(&mut control);
    #[cfg(target_os = "macos")]
    crate::shaderctl::shader_verbs(&mut control, &run.shader_hub);
    crate::patchctl::add(&mut control);
    #[cfg(target_os = "macos")]
    crate::capture::add_verbs(&mut control);
    match crate::control::start(control) {
        Ok(path) => eprintln!("nxkit-host: control socket {}", path.display()),
        Err(e) => eprintln!("nxkit-host: no control socket: {e}"),
    }
}

fn check_kernel_service(mask: u64) -> Result<()> {
    if mask & nxkit_rt::Service::Kernel.bit() == 0 {
        return Err(HostError::Manifest(
            "\"services\" must include \"kernel\", because every svc of the game goes through it"
                .into(),
        ));
    }
    Ok(())
}

/// Runs the game. It returns when the window or the game has stopped.
#[cfg(target_os = "macos")]
pub fn run(opts: &Options) -> Result<()> {
    sys::rlimit::raise_open_files();
    // The one read of the `NXKIT_*` environment (W27): every crate's typed settings come from this snapshot. The
    // crates that keep them for code with no context get them now, before any part exists. A crate that had them
    // already or was read before stops the run. The rest is passed in below. The saved choices of the player in the
    // preferences of the app fill the launch options that the environment leaves unset.
    let mut snapshot = nxkit_abi::env::Env::capture();
    sys::saved_choices(&mut snapshot);
    let run = RunSettings::from_env(&snapshot);
    run.install()
        .map_err(|e| HostError::Settings(e.to_string()))?;
    // The live keys (W35) get their values of the start now too. The board changes them later, on a command of the
    // control socket.
    let board = nxkit_abi::live::Board::new(snapshot.clone(), crate::hostenv::live_sections());
    let env = &run.host;
    sys::hud::enable(env.metal_hud);
    sys::hud::enable_capture(env.gpu_capture);
    sys::crashsig::install(env);
    // From here the log goes through a pipe, so a slow disk under stderr never holds a game thread (`logpipe`).
    sys::logpipe::install();
    let Prepared {
        loaded,
        boot,
        ctx,
        hooks,
        refresh,
        layout,
    } = prepare(&opts.root, &run)?;
    // Over a launcher the window shows with the first picture that is not black. An NVN game's presents tell it.
    let probed = env.overlay && matches!(loaded.game.graphics, Graphics::Nvn);
    if probed {
        nxkit_gpu::when_shown(crate::sys::present_picture_done);
    }
    let window = WindowConfig {
        title: format!("nxkit {} {}", loaded.game.title_id, loaded.game.version),
        size: None,
        fullscreen: opts.fullscreen || env.fullscreen,
        metal_hud: env.metal_hud,
        home: crate::home::Setup::new(
            env.home_menu,
            env.home_quit,
            env.launcher.clone(),
            env.launcher_pid,
            env.home_text.as_deref(),
            &loaded.game.name,
        ),
        probed,
    };
    if env.control {
        start_control(board, &loaded.game, &run);
    }
    // The Home button reaches the app only on a controller that GameController gives it to.
    nxkit_svc_input::claim_home(window.home.is_some());
    let stack_top = layout.main_stack.end();
    let result = appkit::run(
        &window,
        &ctx,
        hooks,
        refresh,
        Arc::new(Events),
        stop::flag(),
        move || thread::start_main(boot, stack_top),
    );
    drop(loaded);
    eprintln!(
        "nxkit-host: region use {}",
        crate::memreport::region_use(&layout)
    );
    eprintln!("{}", crate::memreport::end_line(&layout));
    for l in crate::texreport::lines() {
        eprintln!("{l}");
    }
    result
}

/// The loaded game and the objects the platform needs to start its main thread and display link.
pub(crate) struct Prepared {
    pub(crate) loaded: loader::Loaded,
    pub(crate) boot: crate::boot::Boot,
    pub(crate) ctx: Context,
    pub(crate) hooks: Arc<dyn nxkit_metal::FrameHooks>,
    pub(crate) refresh: Arc<crate::refresh::Refresh>,
    pub(crate) layout: crate::layout::Layout,
}

/// Places the game, boots its services and installs the frame hooks before the window starts it.
pub(crate) fn prepare(root: &std::path::Path, run: &RunSettings) -> Result<Prepared> {
    let env = &run.host;
    let game = Game::read(root, env)?;
    #[cfg(target_os = "ios")]
    {
        if game.dylib != std::path::Path::new("../Frameworks/NxGame.framework/NxGame") {
            return Err(HostError::Manifest(
                "expected the bundled NxGame framework".into(),
            ));
        }
        if !matches!(game.graphics, Graphics::Nvn) {
            return Err(HostError::Manifest(
                "the iOS host requires an NVN game".into(),
            ));
        }
    }
    if let Some(line) = &game.generic {
        eprintln!("nxkit-host: {line}");
    }
    #[cfg(target_os = "macos")]
    sys::loading::set_title(&game.name);
    let mask = loader::service_mask(&game.services)?;
    check_kernel_service(mask)?;
    let placed = place::place(&game)?;
    let mem = placed.mem;
    let (layout, settings) = (mem.layout, placed.game.settings.clone());
    // `rendercond_stale` of `game.json` applies unless `NXKIT_RENDERCOND_STALE` is set.
    nxkit_nvn::rendercond::set_title_stale(settings.rendercond_stale);
    // What the screen showed of the presents: the backend writes it, the NVN present and the refresh use it. The
    // refresh plans the link for the screen: the pacing seam, the window and the tick hook share it (W26).
    let screen = Arc::new(nxkit_nvn::screen::Screen::new(Some(
        crate::frames::shown_to_step,
    )));
    let refresh = Arc::new(crate::refresh::Refresh::new(
        crate::refresh::Request::from_settings(&settings, env)
            .at_120(seams::runs_at_120(&placed.game)),
        screen.clone(),
    ));

    // The GPU buffer comes first, while no page of the reservation is `PROT_NONE` (Metal refuses such a range).
    #[cfg(target_os = "macos")]
    let open = Context::system_default;
    #[cfg(target_os = "ios")]
    let open = Context::for_pending_scene;
    let ctx = open().map_err(|e| HostError::App(format!("Metal: {e}")))?;
    // `NXKIT_GPU_BUFFER=pools`: no buffer over the whole range. Each NVN memory pool gets its own, and only its pages
    // are wired and pinned. Otherwise one buffer over the whole range, wired in full and pinned for the run.
    let guest_buffer = if run.gpu.gpu_buffer_pools {
        nxkit_gpu::GuestBuffer::Pools {
            space: mem.gpu_space()?,
            pins: Arc::new(crate::memory::KernelPins),
        }
    } else {
        let whole = nxkit_gpu::GuestBuffer::Whole(Arc::new(mem.gpu_memory(&ctx)?));
        mem.keep_gpu_pages(env);
        whole
    };
    mem.seal()?;
    #[cfg(target_os = "macos")]
    crate::memreport::start(&ctx, &layout, env);

    nxkit_rt::nxkit_init(mask);
    let arena = crate::obswire::arena_size(&placed.game, &run.ue, layout.alias.len)?;
    sys::kernel_init(thread::guest_thread_entry, &layout, &placed.game, arena)?;
    seams::register_kernel()?;
    seams::register_server(mask)?;
    seams::init_services(&placed.game, mask, env, &refresh)?;

    let program_args = placed.game.program_args(placed.game.settings.render_dims());
    let mut loaded = loader::load(placed, mask)?;
    #[cfg(target_os = "macos")]
    crate::stall::start(env.stall_dump);
    eprintln!(
        "nxkit-host: {} modules loaded ({:?}), {} exports",
        loaded.game.modules.len(),
        loaded.placement,
        loaded.exports.len()
    );
    #[cfg(target_os = "macos")]
    sys::crashsig::set_modules(
        loaded
            .game
            .modules
            .iter()
            .map(|m| {
                let start = m.base.wrapping_add_signed(m.low);
                (m.name.clone(), start, start + m.span)
            })
            .collect(),
    );
    crate::guestsym::set(std::mem::take(&mut loaded.exports));
    let boot = crate::boot::Boot::resolve(std::mem::take(&mut loaded.inits), &program_args)?;

    // Only the layer of the game's graphics API is made (R64).
    let hooks = match loaded.game.graphics {
        Graphics::Nvn => {
            seams::frame_hooks(&ctx, &guest_buffer, root, &settings, run, &screen, &refresh)?
        }
        #[cfg(target_os = "ios")]
        Graphics::Vulkan => {
            return Err(HostError::Manifest(
                "the iOS host requires an NVN game".into(),
            ));
        }
        #[cfg(target_os = "macos")]
        Graphics::Vulkan => seams::vulkan_frame_hooks(&ctx, root, &settings, run, &refresh)?,
    };
    Ok(Prepared {
        loaded,
        boot,
        ctx,
        hooks,
        refresh,
        layout,
    })
}
