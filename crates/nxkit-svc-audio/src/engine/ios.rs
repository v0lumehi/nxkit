//! The UIKit scene starts and stops the mixer's RemoteIO output.

use super::{Mixer, Ordering, OutState, STARTED};

impl Mixer {
    pub(super) fn start_remote_io(&self, device: super::au::Output) -> OutState {
        // An interruption can arrive between session activation and the first device start.
        if let Err(e) = device.set_foreground(true) {
            eprintln!("nxkit-audio: {e}");
            self.foreground.store(false, Ordering::Relaxed);
        } else {
            let mode = device.mode();
            eprintln!("nxkit-audio: the output unit runs at 48000 Hz, {mode}");
        }
        OutState::Device(device)
    }

    pub(crate) fn set_foreground(&self, active: bool) -> Result<(), String> {
        let out = self
            .out
            .lock()
            .map_err(|_| "the output lock was poisoned")?;
        if self.foreground.load(Ordering::Relaxed) != active {
            // An interruption already stops the device. Allow a restart even if stopping it reports an error.
            self.foreground.store(false, Ordering::Relaxed);
            if let OutState::Device(device) = &*out {
                device.set_foreground(active)?;
            }
            self.foreground.store(active, Ordering::Relaxed);
        }
        if active
            && matches!(*out, OutState::Unstarted)
            && self
                .slots
                .iter()
                .any(|s| s.state.load(Ordering::Acquire) == STARTED)
        {
            drop(out);
            self.ensure_output();
        }
        Ok(())
    }
}
