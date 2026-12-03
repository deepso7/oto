//! The per-OS seam. The control thread only talks to a [`Platform`]; each OS provides one.
//!
//! - macOS: Core Audio, loopback through the Oto HAL driver (`macos`).
//! - Linux: an in-process PipeWire backend (`linux`): a persistent `Audio/Source` stream (Oto
//!   Microphone) and an on-demand capture stream on one graph clock, owned by the engine's
//!   `oto-pw` service thread.
//!
//! Besides the [`Platform`] the control thread drives, every backend module (`sys`) provides
//! the same free functions (`driver_status`, `input_devices`, `default_input_uid`,
//! `configured_default`, `set_configured_default`, …). Linux also provides the engine-lifetime
//! [`Service`] (the `oto-pw` thread); other platforms use the no-op `Service` stub defined
//! in this module.

use std::sync::Arc;

use oto_dsp::Chain;

use crate::pipeline::Shared;
use crate::{DriverStatus, InputDevice};

/// OS notifications the control thread reacts to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HalEvent {
    /// Devices appeared or disappeared (includes the driver being installed or removed).
    DeviceList,
    DefaultInput,
    /// The number of apps recording from Oto Microphone may have changed.
    MicClients,
    /// A device we stream with died or changed format: restart the streams.
    StreamDevice,
}

/// Device-level operations, owned by the control thread. Not `Send`: create it on that thread.
pub(crate) trait Platform {
    /// Whether the Oto HAL driver is loaded, and which revision ([`DriverStatus`]).
    fn driver_status(&self) -> DriverStatus;
    /// Whether any app records from Oto Microphone.
    fn clients_active(&self) -> bool;
    #[allow(dead_code)]
    fn input_devices(&self) -> Vec<InputDevice>;
    /// The physical mic to capture from: `preferred` if present, else the system default input,
    /// else a sensible fallback. Never an Oto device.
    fn resolve_input(&self, preferred: Option<&str>) -> Option<String>;
    /// Open the mic and the sink and start both callbacks.
    fn start(&mut self, input: &str, chain: Chain, shared: &Arc<Shared>) -> Result<(), String>;
    fn stop(&mut self);
    /// Re-register per-device watches after the device list changed.
    fn refresh(&mut self);
}

/// Device UIDs the backend uses. Overridable for development without the driver installed.
#[derive(Clone, Debug)]
pub(crate) struct Uids {
    pub mic: String,
    pub sink: String,
}

#[cfg(target_os = "macos")]
pub(crate) mod macos;
#[cfg(target_os = "macos")]
pub(crate) use macos as sys;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "linux")]
pub(crate) use linux as sys;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) mod unsupported;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) use unsupported as sys;

/// What the platform needs from the user before Oto Microphone works.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlatformCaps {
    /// A system audio driver must be installed (macOS: the HAL plug-in, then a reboot or
    /// `coreaudiod` restart). Linux needs nothing: Oto Microphone lives in the app's process.
    pub needs_driver_install: bool,
    /// Recording needs the user's permission (macOS TCC). Not on Linux.
    pub needs_mic_permission: bool,
}

pub fn platform_caps() -> PlatformCaps {
    let mac = cfg!(target_os = "macos");
    PlatformCaps {
        needs_driver_install: mac,
        needs_mic_permission: mac,
    }
}

/// The engine-lifetime audio service. Linux: the `oto-pw` PipeWire thread. Elsewhere there is
/// nothing to run, so this is a no-op with the same shape.
#[cfg(target_os = "linux")]
pub(crate) use linux::Service;

#[cfg(not(target_os = "linux"))]
pub(crate) struct Service;

#[cfg(not(target_os = "linux"))]
impl Service {
    pub fn publish(&self, _timeout: std::time::Duration) -> Result<(), String> {
        Ok(())
    }
    pub fn shutdown(self, _deadline: std::time::Instant) -> Result<(), String> {
        Ok(())
    }
}

/// Starts the engine's service. `publish` is false for an inert update candidate: connected,
/// but Oto Microphone appears only at [`Service::publish`].
pub(crate) fn start_service(publish: bool, shared: &Arc<Shared>) -> Result<Service, String> {
    #[cfg(target_os = "linux")]
    {
        let s = linux::Service::start(linux::ServiceOpts {
            publish,
            engine: Some(shared.clone()),
            one_shot: false,
        })?;
        linux::register(&s.handle);
        if publish {
            // Usually apps (and `is_oto_mic_active_checked`) see Oto Microphone once this
            // returns. Best effort: if PipeWire is unreachable or slow, this gives up after 2 s
            // and the source appears when the service (re)connects.
            s.wait_published(std::time::Duration::from_secs(2));
        }
        Ok(s)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (publish, shared);
        Ok(Service)
    }
}

/// Creates the control thread's backend, on that thread.
pub(crate) fn new_backend(
    uids: Uids,
    tx: std::sync::mpsc::Sender<crate::control::Msg>,
    state_dir: Option<std::path::PathBuf>,
    service: &Service,
) -> impl FnOnce() -> Result<sys::Backend, String> + Send + 'static {
    #[cfg(target_os = "linux")]
    {
        let h = service.handle.clone();
        move || sys::Backend::new(uids, tx, state_dir, h)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = service;
        move || sys::Backend::new(uids, tx, state_dir)
    }
}

/// Stops routing free functions to this engine's service (it is shutting down).
pub(crate) fn release_service(_service: &Service) {
    #[cfg(target_os = "linux")]
    linux::unregister(&_service.handle);
}
