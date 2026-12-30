//! The PipeWire backend against a real, isolated PipeWire + WirePlumber (Linux only).
//!
//! Boots a private `pipewire` and `dbus-run-session -- wireplumber` with their own runtime,
//! config and state directories (hardware monitors disabled, so the host's sound cards and
//! session are never touched), points this process at them, and runs every scenario in order:
//!
//! 1. node registration (`oto_microphone`, `Audio/Source`, stable identity);
//! 2. audio round trip through the Oto-1 chain, `oto latency`'s measurement (Oto-1 Clean, the
//!    Linux gates), and "Hear yourself" (mic to speakers);
//! 3. absent / UID / raw-JSON / rebound `default` metadata, restored exactly, and coherent
//!    `is_oto_mic_active_checked`;
//! 4. first / last reader detection ignoring level meters, and recovery after PipeWire restarts;
//! 5. a stalled (unplugged) mic keeps the call linked to Oto Microphone, never the raw mic;
//! 6. a partial stereo link is rejected (fail closed);
//! 7. a second link inserted on the capture stream, and a retarget to another device, play
//!    nothing of the intruder: silent from the acknowledged invalidation on;
//! 8. a shutdown that cannot confirm the audio callback let go reports a wedge, refuses new
//!    streams and keeps `engine.lock` (last: the lock stays held until the process exits).
//!
//! Skipped (with a note) when `pipewire`, `wireplumber`, `dbus-run-session`, `pw-dump`,
//! `pw-link`, `pw-metadata` or `pw-cli` are missing, unless `OTO_REQUIRE_PIPEWIRE_TESTS=1` (CI).
#![cfg(target_os = "linux")]

use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use oto_engine::pipewire_testing::{
    Recorder, ToneSource, capture_generations, peer_verified, simulate_wedge,
};
use oto_engine::{DriverStatus, Engine, EngineOptions, Event, Settings};
use serde_json::Value;

const MIC: &str = "oto_microphone";
const TEST_MIC: &str = "oto_test_mic";
const INTRUDER: &str = "oto_test_intruder";

// ---------------------------------------------------------------------------------------------
// The isolated session

struct Session {
    dir: PathBuf,
    pipewire: Option<Child>,
    wireplumber: Option<Child>,
}

/// A daemon of the isolated session. It (and, through `setpriv --pdeathsig`, WirePlumber under
/// `dbus-run-session`) is killed if this test process dies, so a crash never leaves daemons.
fn daemon(args: &[&str], log: Stdio) -> Child {
    let mut c = Command::new(args[0]);
    c.args(&args[1..])
        .stdout(Stdio::null())
        .stderr(log)
        .process_group(0);
    unsafe {
        c.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    c.spawn()
        .unwrap_or_else(|e| panic!("cannot start {args:?}: {e}"))
}

/// `dbus-run-session -- wireplumber`, with WirePlumber tied to dbus-run-session's life.
fn wireplumber_cmd() -> Vec<&'static str> {
    if have("setpriv") {
        vec![
            "dbus-run-session",
            "--",
            "setpriv",
            "--pdeathsig",
            "KILL",
            "wireplumber",
        ]
    } else {
        vec!["dbus-run-session", "--", "wireplumber"]
    }
}

fn have(bin: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {bin}")])
        .stdout(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

const WP05_CONF: &str = "\
wireplumber.profiles = {
  main = {
    monitor.alsa = disabled
    monitor.alsa-midi = disabled
    monitor.bluez = disabled
    monitor.bluez-midi = disabled
    monitor.v4l2 = disabled
    monitor.libcamera = disabled
    support.reserve-device = disabled
    monitor.alsa.reserve-device = disabled
    support.logind = disabled
    monitor.bluez.seat-monitoring = disabled
    support.portal-permissionstore = disabled
  }
}
";

const WP04_MAIN: &str = "\
alsa_monitor.enabled = false
v4l2_monitor.enabled = false
libcamera_monitor.enabled = false
";
const WP04_BT: &str = "bluez_monitor.enabled = false\n";

impl Session {
    fn start() -> Self {
        let base = std::env::var_os("OTO_TEST_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!("oto-pw-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in [
            "run",
            "state",
            "config/wireplumber/wireplumber.conf.d",
            "config/wireplumber/main.lua.d",
            "config/wireplumber/bluetooth.lua.d",
            "config/pipewire",
            "oto",
        ] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        let w = |p: &str, s: &str| std::fs::write(dir.join(p), s).unwrap();
        w(
            "config/wireplumber/wireplumber.conf.d/90-oto-test.conf",
            WP05_CONF,
        );
        w("config/wireplumber/main.lua.d/90-oto-test.lua", WP04_MAIN);
        w(
            "config/wireplumber/bluetooth.lua.d/90-oto-test.lua",
            WP04_BT,
        );
        let run = dir.join("run");
        std::fs::set_permissions(&run, std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .unwrap();
        // Only this test runs in this binary, before any PipeWire connection: no other thread
        // reads the environment concurrently.
        unsafe {
            std::env::set_var("PIPEWIRE_RUNTIME_DIR", &run);
            std::env::set_var("XDG_RUNTIME_DIR", &run);
            std::env::set_var("XDG_CONFIG_HOME", dir.join("config"));
            std::env::set_var("XDG_STATE_HOME", dir.join("state"));
            std::env::remove_var("PIPEWIRE_REMOTE");
            std::env::remove_var("DBUS_SESSION_BUS_ADDRESS");
            std::env::remove_var("PULSE_SERVER");
            // WirePlumber's GIO must not start gvfs daemons on the private bus.
            std::env::set_var("GIO_USE_VFS", "local");
            std::env::set_var("GVFS_DISABLE_FUSE", "1");
        }
        let mut s = Self {
            dir,
            pipewire: None,
            wireplumber: None,
        };
        s.start_daemons();
        s
    }

    fn log(&self, name: &str) -> Stdio {
        std::fs::File::create(self.dir.join(format!("{name}.log")))
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null())
    }

    fn start_daemons(&mut self) {
        self.pipewire = Some(daemon(&["pipewire"], self.log("pipewire")));
        let sock = self.dir.join("run/pipewire-0");
        wait_for(
            "the isolated PipeWire socket",
            Duration::from_secs(10),
            || sock.exists(),
        );
        self.wireplumber = Some(daemon(&wireplumber_cmd(), self.log("wireplumber")));
        wait_for(
            "WirePlumber's default metadata",
            Duration::from_secs(15),
            has_default_metadata,
        );
    }

    fn stop_daemons(&mut self) {
        for c in [self.wireplumber.take(), self.pipewire.take()]
            .into_iter()
            .flatten()
        {
            kill_group(c);
        }
    }

    /// Restarts WirePlumber alone. WirePlumber 0.4 (Ubuntu 24.04's 0.4.17) never finishes
    /// activating the session item of a node that already ran under the previous instance, and
    /// its `policy-node.lua` links nothing while any item is pending: every new stream stays
    /// unlinked. So the nodes a scenario has used (the test mic, the speakers) must be gone
    /// before this and re-created after. (WirePlumber 0.5 re-activates them fine.)
    fn restart_wireplumber(&mut self) {
        if let Some(c) = self.wireplumber.take() {
            kill_group(c);
        }
        self.wireplumber = Some(daemon(&wireplumber_cmd(), self.log("wireplumber2")));
        wait_for(
            "WirePlumber's default metadata",
            Duration::from_secs(15),
            has_default_metadata,
        );
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop_daemons();
        if std::thread::panicking() {
            eprintln!("logs kept in {}", self.dir.display());
        } else {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// Whether WirePlumber published the `default` metadata (`pw-dump` does not always list
/// objects exported by WirePlumber; `pw-cli` does).
fn has_default_metadata() -> bool {
    Command::new("pw-cli")
        .args(["ls", "Metadata"])
        .stderr(Stdio::null())
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("metadata.name = \"default\""))
}

fn kill_group(mut c: Child) {
    let pg = c.id() as i32;
    unsafe { libc::kill(-pg, libc::SIGTERM) };
    let end = Instant::now() + Duration::from_secs(3);
    while Instant::now() < end {
        if let Ok(Some(_)) = c.try_wait() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    unsafe { libc::kill(-pg, libc::SIGKILL) };
    let _ = c.wait();
}

fn wait_for(what: &str, limit: Duration, mut f: impl FnMut() -> bool) {
    let end = Instant::now() + limit;
    while !f() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn try_wait(limit: Duration, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + limit;
    while Instant::now() < end {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    f()
}

// ---------------------------------------------------------------------------------------------
// Graph inspection (pw-dump, pw-link, pw-metadata)

/// The whole graph. When objects change while it runs (an unplugged mic), `pw-dump` (seen with
/// PipeWire 1.0.5) prints a second JSON array with the updates after the first, an object that
/// went away as `{"id": N, "info": null}`: the arrays are applied in order.
fn dump() -> Vec<Value> {
    let mut last = String::new();
    for _ in 0..20 {
        match Command::new("pw-dump").output() {
            Ok(o) if o.status.success() => match merge_dump(&o.stdout) {
                Ok(v) if !v.is_empty() => return v,
                Ok(_) => last = "an empty graph".into(),
                Err(e) => last = e.to_string(),
            },
            Ok(o) => {
                last = format!(
                    "{}: {}",
                    o.status,
                    String::from_utf8_lossy(&o.stderr).trim()
                )
            }
            Err(e) => last = e.to_string(),
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("pw-dump gave no graph: {last}");
}

fn merge_dump(out: &[u8]) -> serde_json::Result<Vec<Value>> {
    let mut objs: Vec<Value> = Vec::new();
    for chunk in serde_json::Deserializer::from_slice(out).into_iter::<Vec<Value>>() {
        for o in chunk? {
            let i = objs.iter().position(|x| x.get("id") == o.get("id"));
            let gone = o.get("info").is_some_and(Value::is_null);
            match (i, gone) {
                (Some(i), true) => {
                    objs.remove(i);
                }
                (Some(i), false) => objs[i] = o,
                (None, false) => objs.push(o),
                (None, true) => {}
            }
        }
    }
    Ok(objs)
}

/// A property of a dumped object as text (`pw-dump` turns `"true"` and numbers into JSON
/// scalars).
fn prop(o: &Value, k: &str) -> Option<String> {
    match o
        .pointer("/info/props")
        .or_else(|| o.get("props"))?
        .get(k)?
    {
        Value::String(s) => Some(s.clone()),
        Value::Bool(b) => Some(b.to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn ty(o: &Value) -> &str {
    o.get("type").and_then(Value::as_str).unwrap_or("")
}

fn id(o: &Value) -> u64 {
    o.get("id").and_then(Value::as_u64).unwrap_or(0)
}

fn node(d: &[Value], name: &str) -> Option<Value> {
    d.iter()
        .find(|o| ty(o).ends_with(":Node") && prop(o, "node.name").as_deref() == Some(name))
        .cloned()
}

#[derive(Debug, Clone, Copy)]
struct Link {
    id: u64,
    out_node: u64,
    in_node: u64,
    in_port: u64,
}

fn links(d: &[Value]) -> Vec<Link> {
    d.iter()
        .filter(|o| ty(o).ends_with(":Link"))
        .filter_map(|o| {
            let i = o.get("info")?;
            let n = |k: &str| i.get(k).and_then(Value::as_u64);
            Some(Link {
                id: id(o),
                out_node: n("output-node-id")?,
                in_node: n("input-node-id")?,
                in_port: n("input-port-id")?,
            })
        })
        .collect()
}

/// `(port id, audio.channel)` of a node's ports in one direction.
fn ports(d: &[Value], node: u64, dir: &str) -> Vec<(u64, String)> {
    d.iter()
        .filter(|o| ty(o).ends_with(":Port"))
        .filter(|o| {
            prop(o, "node.id").and_then(|n| n.parse::<u64>().ok()) == Some(node)
                && prop(o, "port.direction").as_deref() == Some(dir)
        })
        .map(|o| (id(o), prop(o, "audio.channel").unwrap_or_default()))
        .collect()
}

fn pw_link(args: &[String]) {
    let st = Command::new("pw-link")
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(st.success(), "pw-link {args:?} failed");
}

const KEY: &str = "default.configured.audio.source";

/// `default.configured.audio.source` right now, as raw JSON (`None` when absent).
fn configured() -> Option<String> {
    let out = Command::new("pw-metadata")
        .args(["-n", "default", "0", KEY])
        .stderr(Stdio::null())
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().find(|l| l.contains(&format!("key:'{KEY}'")))?;
    let v = line.split("value:'").nth(1)?;
    Some(v[..v.find("' type:")?].to_owned())
}

fn set_configured(json: Option<&str>) {
    let mut c = Command::new("pw-metadata");
    c.args(["-n", "default"]);
    match json {
        Some(j) => c.args(["0", KEY, j, "Spa:String:JSON"]),
        None => c.args(["-d", "0", KEY]),
    };
    assert!(c.stdout(Stdio::null()).status().unwrap().success());
    let want = json.map(str::to_owned);
    wait_for("the metadata write", Duration::from_secs(5), || {
        configured() == want
    });
}

// ---------------------------------------------------------------------------------------------
// Signals

/// Amplitude of `freq` in `x` (48 kHz), by Goertzel.
fn tone_level(x: &[f32], freq: f64) -> f64 {
    let w = std::f64::consts::TAU * freq / 48_000.0;
    let c = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for &v in x {
        let s = v as f64 + c * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    let p = s1 * s1 + s2 * s2 - c * s1 * s2;
    2.0 * p.max(0.0).sqrt() / x.len() as f64
}

/// Everything a recorder on Oto Microphone received, as mono.
#[derive(Clone, Default)]
struct Tape(Arc<Mutex<Vec<f32>>>);

impl Tape {
    fn record(&self, extra: &[(&str, &str)]) -> Recorder {
        let t = self.0.clone();
        Recorder::start_with(
            MIC,
            extra,
            Box::new(move |data, ch, _| {
                let mut v = t.lock().unwrap();
                v.extend(data.chunks_exact(ch).map(|f| f[0]));
            }),
        )
        .expect("recorder")
    }
    fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }
    /// Level of `freq` per 1024-sample block from sample `from` on.
    fn levels(&self, from: usize, freq: f64) -> Vec<f64> {
        let v = self.0.lock().unwrap();
        v[from.min(v.len())..]
            .as_chunks::<1024>()
            .0
            .iter()
            .map(|b| tone_level(b, freq))
            .collect()
    }
    fn hears(&self, from: usize, freq: f64) -> bool {
        self.levels(from, freq).iter().any(|l| *l > 0.02)
    }
}

fn engine(dir: &Path, force: bool) -> Engine {
    let settings = Settings {
        // Bypassed: the test tones pass the chain unchanged (its delay is kept).
        enabled: false,
        input_device: Some(TEST_MIC.into()),
        ..Default::default()
    };
    let opts = EngineOptions {
        state_dir: Some(dir.to_owned()),
        force_clients_active: force,
        ..Default::default()
    };
    Engine::start_with(settings, opts).expect("engine")
}

fn events(e: &Engine, log: &mut Vec<Event>) {
    log.extend(e.try_events());
}

// ---------------------------------------------------------------------------------------------

#[test]
fn pipewire_backend_end_to_end() {
    let required = std::env::var_os("OTO_REQUIRE_PIPEWIRE_TESTS").is_some();
    let missing: Vec<_> = [
        "pipewire",
        "wireplumber",
        "dbus-run-session",
        "pw-dump",
        "pw-link",
        "pw-metadata",
        "pw-cli",
    ]
    .into_iter()
    .filter(|b| !have(b))
    .collect();
    if !missing.is_empty() {
        assert!(!required, "missing {missing:?}");
        eprintln!("skipping the PipeWire integration tests: missing {missing:?}");
        return;
    }
    let mut session = Session::start();
    let state = session.dir.join("oto");

    let mic = ToneSource::start(TEST_MIC, &[440.0, 880.0]).expect("test mic");
    wait_for("the test mic", Duration::from_secs(5), || {
        node(&dump(), TEST_MIC).is_some()
    });

    registration(&state);
    round_trip(&state);
    latency(&state);
    hear_yourself();
    let mic = default_metadata(&state, &mut session, mic);
    readers_and_reconnect(&state, &mut session);
    let mic = stall_keeps_the_call_on_oto(&state, mic);
    partial_stereo_is_rejected(&state);
    intruders_play_nothing(&state);
    wedged_shutdown_keeps_the_lock(&state);
    drop(mic);
}

/// Scenario 1: Oto Microphone is an `Audio/Source` with a stable identity, idle and silent.
fn registration(state: &Path) {
    eprintln!("1. registration");
    assert_eq!(
        Engine::driver_status(),
        DriverStatus::Loaded(oto_engine::BUNDLED_DRIVER_VERSION)
    );
    let e = engine(state, false);
    wait_for("oto_microphone", Duration::from_secs(5), || {
        node(&dump(), MIC).is_some()
    });
    let n = node(&dump(), MIC).unwrap();
    assert_eq!(prop(&n, "media.class").as_deref(), Some("Audio/Source"));
    assert_eq!(
        prop(&n, "node.description").as_deref(),
        Some("Oto Microphone")
    );
    assert_eq!(prop(&n, "media.name").as_deref(), Some("Oto Microphone"));
    assert_eq!(prop(&n, "node.virtual").as_deref(), Some("true"));
    assert_eq!(prop(&n, "node.passive").as_deref(), None, "never passive");
    assert_eq!(
        prop(&n, "node.latency").as_deref(),
        None,
        "no quantum asked while idle"
    );
    let group = format!("oto-loopback-{}", std::process::id());
    assert_eq!(prop(&n, "node.link-group").as_deref(), Some(group.as_str()));
    // Idle: no capture stream until an app records.
    assert!(node(&dump(), "oto_capture").is_none());
    assert_eq!(Engine::is_oto_mic_active_checked(), Ok(Some(false)));
    assert!(!e.stats().running);
    let st = oto_engine::status();
    assert!(st.microphone.is_some());
    assert!(st.inputs.iter().any(|d| d.id == TEST_MIC));
    assert!(
        st.inputs.iter().all(|d| d.id != MIC),
        "Oto is never an input choice"
    );
    e.shutdown_and_restore().unwrap();
    wait_for("oto_microphone to go", Duration::from_secs(5), || {
        node(&dump(), MIC).is_none()
    });
    assert_eq!(Engine::is_oto_mic_active_checked(), Ok(None));
}

/// Scenario 2: A recorder on Oto Microphone hears the test mic through the chain.
fn round_trip(state: &Path) {
    eprintln!("2. round trip");
    let e = engine(state, false);
    let tape = Tape::default();
    let rec = tape.record(&[]);
    wait_for("audio through Oto", Duration::from_secs(8), || {
        tape.hears(0, 440.0) && tape.hears(0, 880.0)
    });
    let d = dump();
    let cap = node(&d, "oto_capture").expect("capture stream");
    assert_eq!(prop(&cap, "node.latency").as_deref(), Some("512/48000"));
    assert_eq!(prop(&cap, "node.dont-reconnect").as_deref(), Some("true"));
    let serial = prop(&node(&d, TEST_MIC).unwrap(), "object.serial");
    assert_eq!(prop(&cap, "target.object"), serial, "pinned by serial");
    assert_eq!(peer_verified(), Some(true));
    let s = e.stats();
    assert!(s.running && s.capture.callbacks > 0 && s.output.callbacks > 0);
    assert_eq!(Engine::is_oto_mic_active_checked(), Ok(Some(true)));
    drop(rec);
    e.shutdown_and_restore().unwrap();
}

/// Scenario 2a: `oto latency`'s real measurement: tone bursts injected at the engine input are
/// detected on Oto Microphone, within the Oto-1 Clean gates that [`check`] enforces on Linux.
///
/// [`check`]: oto_engine::latency::LatencyReport::check
fn latency(state: &Path) {
    eprintln!("2a. latency");
    let settings = Settings {
        enabled: false,
        input_device: Some(TEST_MIC.into()),
        tier: oto_engine::Tier::Standard,
        ..Default::default()
    };
    let opts = EngineOptions {
        state_dir: Some(state.to_owned()),
        ..Default::default()
    };
    let r = oto_engine::latency::measure(settings, opts, 4.5).expect("latency run");
    let (min, median, max) = r.summary().expect("bursts measured");
    let p95 = r.p95_ms().unwrap();
    eprintln!(
        "   {} of {} bursts: min {min:.1} / median {median:.1} / p95 {p95:.1} / max {max:.1} ms",
        r.measurements_ms.len(),
        r.expected()
    );
    assert_eq!(r.stats.model, Some(oto_engine::dsp::Model::Oto1Clean));
    assert!(r.expected() >= 4, "{r:?}");
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(min > 0.0, "a burst cannot arrive before it was injected");
    assert_eq!(r.check(), Ok(()));
}

/// Scenario 2b: "Hear yourself" records the resolved physical mic (downmixed like live
/// capture) and plays it to the default output, with no engine running.
fn hear_yourself() {
    eprintln!("2b. hear yourself");
    // A null sink as the speakers (lingers after pw-cli exits).
    let made = Command::new("pw-cli")
        .args([
            "create-node",
            "adapter",
            "{ factory.name = support.null-audio-sink node.name = oto_test_speakers \
             media.class = Audio/Sink audio.position = [ FL FR ] object.linger = true \
             priority.session = 1000 }",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let m = oto_engine::test_capture::LiveMonitor::start(
        Some(TEST_MIC),
        oto_engine::dsp::Model::Oto1LiteClean,
        true,
        oto_engine::Strength::Balanced,
        oto_engine::VoicePreset::Off,
        &cancel,
    )
    .expect("live monitor");
    m.unmute();
    let h = m.health();
    let (i0, o0) = h.cycles();
    wait_for("mic callbacks", Duration::from_secs(5), || {
        h.cycles().0 > i0 + 20
    });
    wait_for("the mic's level", Duration::from_secs(5), || {
        m.levels().raw() > -40.0
    });
    if made {
        wait_for("speaker callbacks", Duration::from_secs(5), || {
            h.cycles().1 > o0 + 20
        });
    }
    assert!(!m.is_bluetooth_hfp());
    assert!(!h.rate_changed());
    drop(m);
    // Gone before scenario 3 restarts WirePlumber (see `restart_wireplumber`).
    if let Some(n) = node(&dump(), "oto_test_speakers") {
        let st = Command::new("pw-cli")
            .args(["destroy", &id(&n).to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        assert!(st.is_ok_and(|s| s.success()), "pw-cli destroy");
        wait_for("the speakers to go", Duration::from_secs(5), || {
            node(&dump(), "oto_test_speakers").is_none()
        });
    }
}

/// Scenario 3: `default.configured.audio.source` absent, a plain name, or JSON with extra fields: each
/// restored exactly, through a WirePlumber restart (rebound metadata) too. Takes the test mic
/// and returns a new one, created after the restart (see `restart_wireplumber`).
fn default_metadata(state: &Path, session: &mut Session, old_mic: ToneSource) -> ToneSource {
    eprintln!("3. default metadata");
    let file = state.join("restore-input");
    let raw = r#"{"name":"oto_test_mic","oto.test":"kept"}"#;
    for before in [None, Some(r#"{"name":"oto_test_mic"}"#), Some(raw)] {
        set_configured(before);
        let e = engine(state, false);
        assert_eq!(Engine::is_oto_mic_active_checked(), Ok(Some(false)));
        e.set_default_input_to_oto().unwrap();
        assert_eq!(
            configured().as_deref(),
            Some(r#"{"name":"oto_microphone"}"#)
        );
        let line = std::fs::read_to_string(&file).unwrap();
        let want = match before {
            None => "!unset".to_string(),
            Some(j) if j == raw => format!("!raw:{raw}"),
            Some(_) => TEST_MIC.to_string(),
        };
        assert_eq!(line.trim(), want);
        e.shutdown_and_restore().unwrap();
        assert_eq!(configured().as_deref(), before, "restored exactly");
        assert!(!file.exists(), "nothing left to restore");
    }
    // A run that died leaves the record; the next engine puts the default back at once.
    set_configured(None);
    std::fs::write(&file, "!unset\n").unwrap();
    set_configured(Some(r#"{"name":"oto_microphone"}"#));
    let e = engine(state, false);
    assert_eq!(configured(), None);
    assert!(!file.exists());
    // WirePlumber restarts: the metadata object is rebound and works as before.
    drop(old_mic);
    wait_for("the test mic to go", Duration::from_secs(5), || {
        node(&dump(), TEST_MIC).is_none()
    });
    session.restart_wireplumber();
    let mic = ToneSource::start(TEST_MIC, &[440.0, 880.0]).expect("test mic");
    wait_for("the test mic", Duration::from_secs(5), || {
        node(&dump(), TEST_MIC).is_some()
    });
    wait_for("a coherent snapshot again", Duration::from_secs(5), || {
        Engine::is_oto_mic_active_checked() == Ok(Some(false))
    });
    e.set_default_input_to_oto().unwrap();
    assert_eq!(
        configured().as_deref(),
        Some(r#"{"name":"oto_microphone"}"#)
    );
    e.shutdown_and_restore().unwrap();
    assert_eq!(configured(), None);
    mic
}

/// Scenario 4: Level meters never count as readers; real ones do, until the last leaves. After a
/// PipeWire restart Oto Microphone comes back and serves again.
fn readers_and_reconnect(state: &Path, session: &mut Session) {
    eprintln!("4. readers and reconnect");
    let e = engine(state, false);
    let mut log = Vec::new();
    // GNOME Settings' and pavucontrol's input meters.
    let meter_tape = Tape::default();
    let meter = meter_tape.record(&[
        ("stream.monitor", "true"),
        ("resample.peaks", "true"),
        ("port.ignore-latency", "true"),
    ]);
    let role_meter = meter_tape.record(&[("media.role", "Monitoring")]);
    std::thread::sleep(Duration::from_millis(800));
    events(&e, &mut log);
    assert!(!log.contains(&Event::ClientsActive(true)), "{log:?}");
    assert_eq!(Engine::is_oto_mic_active_checked(), Ok(Some(false)));
    assert!(!e.stats().running);
    // A call.
    let tape = Tape::default();
    let call = tape.record(&[]);
    wait_for("the first reader", Duration::from_secs(5), || {
        events(&e, &mut log);
        log.contains(&Event::ClientsActive(true))
    });
    wait_for("streams", Duration::from_secs(5), || e.stats().running);
    drop(call);
    wait_for("the last reader to leave", Duration::from_secs(5), || {
        events(&e, &mut log);
        log.contains(&Event::ClientsActive(false))
    });
    wait_for("idle", Duration::from_secs(5), || !e.stats().running);
    drop((meter, role_meter));
    // PipeWire restarts under the engine.
    log.clear();
    session.stop_daemons();
    wait_for("Unknown while reconnecting", Duration::from_secs(5), || {
        Engine::driver_status() == DriverStatus::Unknown
    });
    session.start_daemons();
    let _mic = ToneSource::start(TEST_MIC, &[440.0, 880.0]).expect("test mic");
    wait_for("reconnected", Duration::from_secs(10), || {
        Engine::driver_status().is_loaded() && node(&dump(), MIC).is_some()
    });
    let tape = Tape::default();
    let call = tape.record(&[]);
    wait_for("audio after the restart", Duration::from_secs(10), || {
        tape.hears(0, 440.0)
    });
    drop(call);
    e.shutdown_and_restore().unwrap();
    // The isolated PipeWire was restarted: re-create the test mic for later scenarios.
}

/// Scenario 5: The mic disappears mid-call: the call stays linked to Oto Microphone, never moved by
/// WirePlumber to another (raw) source; when the mic is back, audio resumes on the same link.
fn stall_keeps_the_call_on_oto(state: &Path, old_mic: ToneSource) -> ToneSource {
    eprintln!("5. stall keeps the call on Oto Microphone");
    drop(old_mic);
    let mic = ToneSource::start(TEST_MIC, &[440.0, 880.0]).expect("test mic");
    wait_for("the test mic", Duration::from_secs(5), || {
        node(&dump(), TEST_MIC).is_some()
    });
    // Another source the call could be moved to.
    let other = ToneSource::start("oto_test_other", &[1500.0]).expect("other mic");
    let e = engine(state, false);
    let tape = Tape::default();
    let call = tape.record(&[("node.name", "oto_test_call")]);
    wait_for("audio", Duration::from_secs(8), || tape.hears(0, 440.0));
    let call_link = |d: &[Value]| {
        let call = id(&node(d, "oto_test_call").unwrap());
        links(d)
            .into_iter()
            .filter(|l| l.in_node == call)
            .collect::<Vec<_>>()
    };
    let oto_id = id(&node(&dump(), MIC).unwrap());
    let before = call_link(&dump());
    assert!(!before.is_empty() && before.iter().all(|l| l.out_node == oto_id));
    // Unplug.
    drop(mic);
    let mark = tape.len();
    let end = Instant::now() + Duration::from_secs(4);
    while Instant::now() < end {
        let d = dump();
        let l = call_link(&d);
        assert!(
            !l.is_empty() && l.iter().all(|l| l.out_node == oto_id),
            "the call must stay on Oto Microphone: {l:?}"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
    assert!(
        node(&dump(), MIC).is_some(),
        "Oto Microphone never went away"
    );
    // (Oto itself may now capture from the other mic, as on any hot-unplug: the point is that
    // WirePlumber never linked the call to a raw mic.)
    let _ = mark;
    // Plugged back in (a new node): Oto picks it up, the call hears it on the same link.
    let mic = ToneSource::start(TEST_MIC, &[440.0, 880.0]).expect("test mic");
    let mark = tape.len();
    wait_for("audio after replug", Duration::from_secs(10), || {
        tape.hears(mark, 440.0)
    });
    assert!(call_link(&dump()).iter().all(|l| l.out_node == oto_id));
    drop(call);
    drop(other);
    e.shutdown_and_restore().unwrap();
    mic
}

/// Waits for audio with Oto's capture verified, and returns the capture node and the tape.
fn running_call(e: &Engine) -> (Tape, Recorder, u64) {
    let tape = Tape::default();
    let rec = tape.record(&[]);
    wait_for("audio", Duration::from_secs(8), || {
        tape.hears(0, 440.0) && tape.hears(0, 880.0)
    });
    assert!(e.stats().running);
    let cap = id(&node(&dump(), "oto_capture").unwrap());
    (tape, rec, cap)
}

/// Scenario 6: One port of a stereo capture loses its link: the half-linked capture is rejected and
/// restarted; audio from only one channel never plays (beyond the in-flight bound).
fn partial_stereo_is_rejected(state: &Path) {
    eprintln!("6. partial stereo");
    let e = engine(state, false);
    let (tape, rec, cap) = running_call(&e);
    let starts = e.stats().stream_starts;
    let (gen0, _, _) = capture_generations().unwrap();
    let d = dump();
    let fr = ports(&d, cap, "in")
        .into_iter()
        .find(|(_, ch)| ch == "FR")
        .expect("FR port")
        .0;
    let l = links(&d)
        .into_iter()
        .find(|l| l.in_port == fr)
        .expect("FR link");
    let mark = tape.len();
    pw_link(&["-d".into(), l.id.to_string()]);
    wait_for("invalidation acknowledged", Duration::from_secs(3), || {
        capture_generations().is_some_and(|(a, ack, _)| a != gen0 && ack >= gen0)
    });
    wait_for("a fresh, verified capture", Duration::from_secs(8), || {
        e.stats().stream_starts > starts && peer_verified() == Some(true)
    });
    wait_for("both channels again", Duration::from_secs(8), || {
        tape.hears(mark + 48_000 / 4, 880.0)
    });
    // Blocks carrying the left channel without the right are the partial link playing.
    let (l440, l880) = (tape.levels(mark, 440.0), tape.levels(mark, 880.0));
    let partial = l440
        .iter()
        .zip(&l880)
        .filter(|(a, b)| **a > 0.02 && **b < **a * 0.25)
        .count();
    eprintln!(
        "   partial-link blocks played: {partial} (of {} after the unlink)",
        l440.len()
    );
    assert!(
        partial <= 1,
        "{partial} blocks of a half-linked capture played"
    );
    drop(rec);
    e.shutdown_and_restore().unwrap();
}

/// Scenario 7: A patchbay adds a second link from another device onto the capture, then retargets the
/// capture to it: nothing of that device ever plays. The source goes silent from the
/// acknowledged invalidation on, and Oto restarts on the pinned mic.
fn intruders_play_nothing(state: &Path) {
    eprintln!("7. second link and retarget");
    let intruder = ToneSource::start(INTRUDER, &[3000.0, 3000.0]).expect("intruder");
    let e = engine(state, false);
    for retarget in [false, true] {
        let (tape, rec, cap) = running_call(&e);
        let starts = e.stats().stream_starts;
        let (gen0, _, _) = capture_generations().unwrap();
        let d = dump();
        let src = id(&node(&d, INTRUDER).unwrap());
        let ins = ports(&d, cap, "in");
        let outs = ports(&d, src, "out");
        let mark = tape.len();
        if retarget {
            for l in links(&d).into_iter().filter(|l| l.in_node == cap) {
                pw_link(&["-d".into(), l.id.to_string()]);
            }
        }
        for (port, ch) in &ins {
            let out = outs.iter().find(|(_, c)| c == ch).unwrap_or(&outs[0]).0;
            pw_link(&[out.to_string(), port.to_string()]);
            if !retarget {
                break; // One extra link on one port.
            }
        }
        let acked = try_wait(Duration::from_secs(3), || {
            capture_generations().is_some_and(|(a, ack, _)| a != gen0 && ack >= gen0)
        });
        assert!(acked, "the source acknowledged the invalidation");
        let at_ack = tape.len();
        wait_for("a fresh, verified capture", Duration::from_secs(8), || {
            e.stats().stream_starts > starts && peer_verified() == Some(true)
        });
        let mark2 = tape.len();
        wait_for("the pinned mic again", Duration::from_secs(8), || {
            tape.hears(mark2, 440.0)
        });
        // Nothing of the intruder, ever: not before the acknowledgement (in-flight bound of
        // one block), and not one frame after it.
        let leaked = tape
            .levels(mark, 3000.0)
            .iter()
            .filter(|l| **l > 0.01)
            .count();
        let after_ack = tape.levels(at_ack, 3000.0).len();
        eprintln!(
            "   retarget={retarget}: intruder blocks played {leaked}; {after_ack} blocks after the \
             acknowledged invalidation checked"
        );
        assert!(
            leaked <= 1,
            "retarget={retarget}: {leaked} intruder blocks played"
        );
        assert!(
            !tape.levels(at_ack, 3000.0).iter().any(|l| *l > 0.01),
            "retarget={retarget}: intruder audio after the acknowledged invalidation"
        );
        // The fresh capture is linked to the pinned mic only.
        let d = dump();
        let cap = id(&node(&d, "oto_capture").unwrap());
        let mic = id(&node(&d, TEST_MIC).unwrap());
        assert!(
            links(&d)
                .iter()
                .filter(|l| l.in_node == cap)
                .all(|l| l.out_node == mic)
        );
        drop(rec);
        // Let the engine settle idle before the next round.
        wait_for("idle", Duration::from_secs(5), || !e.stats().running);
    }
    e.shutdown_and_restore().unwrap();
    drop(intruder);
}

/// Scenario 8: The source callback's state was never confirmed released: no new streams, shutdown
/// reports a wedge, and `engine.lock` stays held so no other engine can start.
fn wedged_shutdown_keeps_the_lock(state: &Path) {
    eprintln!("8. wedged shutdown");
    let e = engine(state, false);
    assert!(simulate_wedge());
    // Starting streams is refused from now on.
    let tape = Tape::default();
    let rec = tape.record(&[]);
    std::thread::sleep(Duration::from_millis(1500));
    assert!(!e.stats().running, "no streams after a wedge");
    let err = e.shutdown_and_restore().unwrap_err();
    assert!(oto_engine::is_shutdown_wedged(&err), "{err}");
    let again = EngineOptions {
        state_dir: Some(state.to_owned()),
        ..Default::default()
    };
    assert_eq!(
        Engine::start_with(Settings::default(), again)
            .err()
            .as_deref(),
        Some(oto_engine::ALREADY_RUNNING),
        "engine.lock must stay held"
    );
    drop(rec);
}
