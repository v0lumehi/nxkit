//! Any thread can request a stop. The macOS window closes with a watchdog as a fallback. On iOS, UIKit stays
//! available after the guest stops.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once, OnceLock};
use std::time::Duration;

/// How long the application gets to stop before the watchdog ends the process.
#[cfg(not(target_os = "ios"))]
const GRACE: Duration = Duration::from_secs(5);

fn cell() -> &'static Arc<AtomicBool> {
    static CELL: OnceLock<Arc<AtomicBool>> = OnceLock::new();
    CELL.get_or_init(|| Arc::new(AtomicBool::new(false)))
}

/// The stop flag. The window loop reads it on every display tick.
pub fn flag() -> Arc<AtomicBool> {
    cell().clone()
}

/// True once a stop was requested.
pub fn requested() -> bool {
    cell().load(Ordering::Acquire)
}

/// Asks the host to stop and logs the reason. Outside iOS the first call also arms the watchdog.
pub fn request(why: &str) {
    static ARM: Once = Once::new();
    ARM.call_once(|| {
        eprintln!("nxkit-host: stopping, {why}");
        cell().store(true, Ordering::Release);
        #[cfg(not(target_os = "ios"))]
        std::thread::spawn(|| {
            std::thread::sleep(GRACE);
            eprintln!(
                "nxkit-host: the window did not stop in {} s, ending the process",
                GRACE.as_secs()
            );
            std::process::exit(0);
        });
    });
}

/// Ends the calling guest thread while UIKit keeps ownership of the app lifecycle.
#[cfg(target_os = "ios")]
pub(crate) extern "C" fn guest_exit(code: u32) {
    request(&format!("guest exited with status {code}"));
    park_forever();
}

/// Parks the calling thread until the process ends. On macOS the window closes after a stop request, with a
/// watchdog as a fallback. On iOS the guest thread stays parked while UIKit runs. Calling this on the UIKit
/// main thread aborts the process.
pub fn park_forever() -> ! {
    #[cfg(target_os = "ios")]
    if objc2::MainThreadMarker::new().is_some() {
        fatal("cannot park the UIKit main thread");
    }
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

/// Best-effort append of a fatal error line to `~/Library/Logs/nxkit/last-error.log`.
pub fn log_error(message: &str) {
    let Some(home) = std::env::var_os("HOME") else {
        return;
    };
    log_error_in_home(std::path::Path::new(&home), message);
}

fn log_error_in_home(home: &std::path::Path, message: &str) {
    use std::io::Write;

    let dir = home.join("Library/Logs/nxkit");
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("last-error.log"))
    else {
        return;
    };
    let _ = writeln!(file, "nxkit-host: fatal: {message}");
}

/// Ends the process with an error message. Used where the host cannot go on and cannot return an error (R15).
pub fn fatal(message: &str) -> ! {
    log_error(message);
    #[cfg(target_os = "ios")]
    {
        eprintln!("nxkit-host: fatal: {message}");
        std::process::abort();
    }
    #[cfg(not(target_os = "ios"))]
    tool_fatal(message)
}

/// Ends a tool mode such as `oodle-serve` with an error message, as [`fatal`] does, but keeps it out of
/// `last-error.log`. That file holds the errors of a game launch. `nxb build` starts the tool mode and reads its stderr,
/// so its exit (for example a game without an Oodle decoder) is an answer to `nxb`, not a launch error of the game.
pub fn tool_fatal(message: &str) -> ! {
    eprintln!("nxkit-host: fatal: {message}");
    std::process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::log_error_in_home;

    #[test]
    fn appends_fatal_lines_to_last_error_log() {
        let temp = std::env::temp_dir().join(format!("nxkit-host-stop-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        log_error_in_home(&temp, "first failure");
        log_error_in_home(&temp, "second failure");

        let log_path = temp.join("Library/Logs/nxkit/last-error.log");
        let contents = std::fs::read_to_string(&log_path);
        assert_eq!(
            contents.ok().as_deref(),
            Some("nxkit-host: fatal: first failure\nnxkit-host: fatal: second failure\n")
        );
        let _ = std::fs::remove_dir_all(&temp);
    }

    #[test]
    fn ignores_io_errors_without_panicking() {
        let temp =
            std::env::temp_dir().join(format!("nxkit-host-stop-log-err-{}", std::process::id()));
        assert!(std::fs::write(&temp, "not a directory").is_ok());
        log_error_in_home(&temp, "should not panic");
        let _ = std::fs::remove_file(&temp);
    }
}
