//! Packaged AppImage tests (Plan 0005, Phase 3): the updater's Linux pieces against real
//! type-2 AppImages, run through FUSE with the pinned, patched runtime.
//!
//! Contract with `.github/workflows/linux-pr-check.yml` (every test here has `packaged_appimage`
//! in its name; CI runs `cargo test --release -p oto-app -- packaged_appimage --test-threads=1`):
//!
//! - `OTO_TYPE2_RUNTIME`: the verified pinned `runtime-<arch>` to pack test AppImages with. If
//!   unset and `OTO_REQUIRE_APPIMAGE_TESTS=1`, `scripts/linux/build-type2-runtime.sh` builds (or
//!   reuses) one under `target/linux/` when Docker is there; otherwise (a plain
//!   `cargo test --workspace`) the tests skip cleanly.
//! - `OTO_TEST_APPIMAGE`: the real `Oto-<version>-linux-<arch>.AppImage` (read-only input; tests
//!   copy it into their own folder before swapping it).
//! - `OTO_REQUIRE_APPIMAGE_TESTS`: set, a missing prerequisite (runtime, `mksquashfs`,
//!   `/dev/fuse`, `fusermount3`, the real AppImage) fails the test instead of skipping it.
//!
//! Test AppImages wrap this very test binary (`AppRun` execs it), so the code under test runs
//! inside a real AppImage: it is started with `--exact <child test> --test-threads=1` and
//! `OTO_PACKAGED_CHILD=<mode>`, and [`packaged_appimage_child_entry`] does what `oto-app`'s
//! `main` would. Production gates stay on: identity is the runtime's handoff, the exchange
//! re-verifies digests, processes are found by `pidfd` + start time + `APPIMAGE`; only the
//! official-build flag is passed explicitly to `classify_with` (the cfg(test) seam).

use super::super::appimage;
use super::*;
use oto_engine::update_linux;
use std::collections::BTreeMap;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

const CHILD_VAR: &str = "OTO_PACKAGED_CHILD";
const OUT_VAR: &str = "OTO_PACKAGED_OUT";
const CHILD_TEST: &str = "updater::apply::packaged_tests::packaged_appimage_child_entry";

// ---------------------------------------------------------------------------------------------
// Prerequisites and fixtures

fn required() -> bool {
    std::env::var_os("OTO_REQUIRE_APPIMAGE_TESTS").is_some_and(|v| !v.is_empty() && v != "0")
}

/// `Some(())` when the test can run; otherwise fails (required) or skips with a note.
fn need(what: &str, ok: bool) -> Option<()> {
    if ok {
        return Some(());
    }
    if required() {
        panic!("packaged AppImage tests need {what} (OTO_REQUIRE_APPIMAGE_TESTS is set)");
    }
    eprintln!("skipping: packaged AppImage tests need {what}");
    None
}

fn which(tool: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|p| std::env::split_paths(&p).any(|d| d.join(tool).is_file()))
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The pinned runtime: `OTO_TYPE2_RUNTIME`, else built/cached by the repo script.
fn runtime() -> Option<PathBuf> {
    static RUNTIME: OnceLock<Option<PathBuf>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let script = repo_root().join("scripts/linux/build-type2-runtime.sh");
            let check = |p: &Path| {
                Command::new(&script)
                    .arg("--check")
                    .arg(p)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
            };
            if let Some(p) = std::env::var_os("OTO_TYPE2_RUNTIME").map(PathBuf::from) {
                return check(&p).then_some(p);
            }
            if !required() || !which("docker") {
                return None;
            }
            let out = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
                "../../target/linux/runtime-{}",
                std::env::consts::ARCH
            ));
            let ok = Command::new(&script)
                .arg("--out")
                .arg(&out)
                .status()
                .is_ok_and(|s| s.success());
            (ok && check(&out)).then_some(out)
        })
        .clone()
}

fn fuse_ok() -> bool {
    Path::new("/dev/fuse").exists() && which("fusermount3")
}

/// Everything a packed test AppImage needs.
fn prerequisites() -> Option<PathBuf> {
    need("/dev/fuse and fusermount3", fuse_ok())?;
    need("mksquashfs (squashfs-tools)", which("mksquashfs"))?;
    let rt = runtime();
    need(
        "the pinned runtime (OTO_TYPE2_RUNTIME, or Docker to build it)",
        rt.is_some(),
    )?;
    rt
}

/// A private folder (0700) for one test, under `$TMPDIR`.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let d = std::env::temp_dir().join(format!(
            "oto-packaged-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        fs::set_permissions(&d, fs::Permissions::from_mode(0o700)).unwrap();
        Self(d.canonicalize().unwrap())
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The shared test image's folder, removed when the test process exits (statics never drop).
static IMAGE_DIR: OnceLock<PathBuf> = OnceLock::new();

extern "C" fn remove_image_dir() {
    if let Some(d) = IMAGE_DIR.get() {
        let _ = fs::remove_dir_all(d);
    }
}

/// A type-2 AppImage of this test binary (built once per run, then copied).
fn test_appimage(rt: &Path) -> PathBuf {
    static IMAGE: OnceLock<(Dir, PathBuf)> = OnceLock::new();
    IMAGE
        .get_or_init(|| {
            let d = Dir::new("image");
            if IMAGE_DIR.set(d.0.clone()).is_ok() {
                // SAFETY: registers a plain extern "C" function with no captured state.
                unsafe { libc::atexit(remove_image_dir) };
            }
            let appdir = d.0.join("Oto.AppDir");
            fs::create_dir_all(appdir.join("usr/bin")).unwrap();
            fs::write(
                appdir.join("AppRun"),
                "#!/bin/sh\nHERE=\"$(dirname \"$(readlink -f \"$0\")\")\"\n\
                 exec \"$HERE/usr/bin/oto-test\" \"$@\"\n",
            )
            .unwrap();
            fs::set_permissions(appdir.join("AppRun"), fs::Permissions::from_mode(0o755)).unwrap();
            fs::copy(
                std::env::current_exe().unwrap(),
                appdir.join("usr/bin/oto-test"),
            )
            .unwrap();
            fs::write(
                appdir.join("dev.oto.app.desktop"),
                "[Desktop Entry]\nType=Application\nName=Oto\nExec=oto-app\nIcon=dev.oto.app\n\
                 Categories=AudioVideo;\n",
            )
            .unwrap();
            let sq = d.0.join("payload.squashfs");
            let ok = Command::new("mksquashfs")
                .arg(&appdir)
                .arg(&sq)
                .args(["-comp", "zstd", "-Xcompression-level", "1", "-root-owned"])
                .args(["-noappend", "-no-progress", "-quiet"])
                .stdout(Stdio::null())
                .status()
                .unwrap()
                .success();
            assert!(ok, "mksquashfs failed");
            let img = d.0.join("Oto-test.AppImage");
            let mut out = File::create(&img).unwrap();
            out.write_all(&fs::read(rt).unwrap()).unwrap();
            std::io::copy(&mut File::open(&sq).unwrap(), &mut out).unwrap();
            drop(out);
            fs::set_permissions(&img, fs::Permissions::from_mode(0o755)).unwrap();
            fs::remove_dir_all(&appdir).unwrap();
            fs::remove_file(&sq).unwrap();
            (d, img)
        })
        .1
        .clone()
}

/// Copies `src` to `dst` (0755), optionally appending `trailer` (a different build: the
/// runtime ignores bytes after the squashfs, the digest doesn't).
fn install(src: &Path, dst: &Path, trailer: &[u8]) {
    fs::copy(src, dst).unwrap();
    if !trailer.is_empty() {
        let mut f = fs::OpenOptions::new().append(true).open(dst).unwrap();
        f.write_all(trailer).unwrap();
    }
    fs::set_permissions(dst, fs::Permissions::from_mode(0o755)).unwrap();
}

fn digest(p: &Path) -> String {
    update_linux::verified_digest(p).unwrap().1
}

/// The FUSE mounts of AppImages right now.
fn appimage_mounts() -> Vec<PathBuf> {
    let info = fs::read_to_string("/proc/self/mountinfo").unwrap();
    update_linux::parse_mountinfo(&info)
        .into_iter()
        .filter(|(p, t)| t.starts_with("fuse") && p.to_string_lossy().contains("/.mount_"))
        .map(|(p, _)| p)
        .collect()
}

fn wait_until(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if f() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Starts `image` in child `mode`, reporting into `out` (key=value lines).
fn start_child(
    image: &Path,
    mode: &str,
    out: &Path,
    env: &[(&str, &OsStr)],
) -> std::process::Child {
    spawn_child(Command::new(image), mode, out, env)
}

fn spawn_child(
    mut cmd: Command,
    mode: &str,
    out: &Path,
    env: &[(&str, &OsStr)],
) -> std::process::Child {
    cmd.args(["--exact", CHILD_TEST, "--test-threads=1", "--nocapture"])
        .env(CHILD_VAR, mode)
        .env(OUT_VAR, out)
        .env_remove("OTO_APPIMAGE_FD")
        .env_remove("APPIMAGE_EXTRACT_AND_RUN")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.spawn().unwrap()
}

use std::ffi::OsStr;

fn report(out: &Path) -> BTreeMap<String, String> {
    fs::read_to_string(out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

fn wait_report(out: &Path, key: &str, timeout: Duration) -> BTreeMap<String, String> {
    wait_until(timeout, || report(out).contains_key(key));
    report(out)
}

fn kill(pid: u32) {
    // SAFETY: plain kill(2) on a positive pid we started.
    unsafe { libc::kill(pid as i32, libc::SIGKILL) };
}

/// Pipe inodes among `pid`'s open descriptors.
fn pipe_inodes(pid: u32) -> Vec<String> {
    let Ok(rd) = fs::read_dir(format!("/proc/{pid}/fd")) else {
        return Vec::new();
    };
    rd.flatten()
        .filter_map(|e| fs::read_link(e.path()).ok())
        .map(|l| l.to_string_lossy().into_owned())
        .filter(|l| l.starts_with("pipe:"))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The child side: runs inside a test AppImage, as oto-app's `main` would.

#[test]
fn packaged_appimage_child_entry() {
    let Some(mode) = std::env::var(CHILD_VAR).ok() else {
        return; // Only meaningful inside a test AppImage.
    };
    let out = PathBuf::from(std::env::var_os(OUT_VAR).unwrap());
    let mut lines = Vec::<String>::new();
    let mut put = |k: &str, v: String| {
        lines.push(format!("{k}={v}"));
        let tmp = out.with_extension("tmp");
        fs::write(&tmp, lines.join("\n") + "\n").unwrap();
        fs::rename(&tmp, &out).unwrap();
    };
    // Exactly what main() does first (the unsealed control skips the seal).
    let handoff_var = std::env::var(appimage::HANDOFF_VAR).ok();
    put("handoff_var", format!("{}", handoff_var.is_some()));
    // Pipes inherited from the runtime (its keepalive pipe), before sealing.
    let inherited: Vec<i32> = fs::read_dir("/proc/self/fd")
        .unwrap()
        .flatten()
        .filter_map(|e| {
            let fd: i32 = e.file_name().to_str()?.parse().ok()?;
            let l = fs::read_link(e.path()).ok()?;
            (fd > 2 && l.to_string_lossy().starts_with("pipe:")).then_some(fd)
        })
        .collect();
    if mode == "unsealed" {
        // The control: take the handoff but leave descriptors inheritable.
        if let Some(fd) = handoff_var.as_deref().and_then(|v| v.parse().ok()) {
            unsafe { libc::close(fd) };
        }
    } else {
        appimage::capture_handoff_and_seal_fds();
    }
    put(
        "var_after",
        format!("{}", std::env::var_os(appimage::HANDOFF_VAR).is_some()),
    );
    let cloexec: Vec<String> = inherited
        .iter()
        .map(|&fd| {
            let f = unsafe { libc::fcntl(fd, libc::F_GETFD) };
            format!("{fd}:{}", f >= 0 && f & libc::FD_CLOEXEC != 0)
        })
        .collect();
    put("inherited_pipes", cloexec.join(","));
    put("appdir", std::env::var("APPDIR").unwrap_or_default());
    let backing = appimage::current_backing();
    put("verified", format!("{}", backing.is_some()));
    if let Some(b) = &backing {
        put("path", b.path.display().to_string());
        put("sha256", b.sha256().unwrap());
    }
    let exe = std::env::current_exe().ok();
    let env = LinuxInstall::from_env(exe.as_deref(), true);
    put("classify", format!("{:?}", classify_with(&env, true)));
    put("pid", std::process::id().to_string());
    match mode.as_str() {
        "probe" | "unsealed" => {
            // A long-lived ordinary child (like xdg-open's browser) and the detached update
            // helper (setsid, inheriting exactly its two handshake pipe ends).
            let ordinary = Command::new("sleep")
                .arg("60")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let (c_rx, _c_tx) = pipe().unwrap();
            let (_r_rx, r_tx) = pipe().unwrap();
            let handshake = [
                fs::read_link(format!("/proc/self/fd/{}", c_rx.as_raw_fd())).unwrap(),
                fs::read_link(format!("/proc/self/fd/{}", r_tx.as_raw_fd())).unwrap(),
            ];
            let helper = spawn_setsid(
                Path::new("/bin/sleep"),
                &["60".into()],
                [c_rx.as_raw_fd(), r_tx.as_raw_fd()],
                Stdio::null(),
                Stdio::null(),
            )
            .unwrap();
            put("ordinary", ordinary.id().to_string());
            put("helper", helper.id().to_string());
            put(
                "handshake",
                handshake
                    .iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            put(
                "keepalive",
                inherited
                    .iter()
                    .filter_map(|fd| fs::read_link(format!("/proc/self/fd/{fd}")).ok())
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            put("done", "1".into());
            // Exit now: the children live on.
            std::mem::forget(ordinary);
            std::mem::forget(helper);
        }
        "candidate" => {
            // An update's new build: admitted only as the target AppImage with the new digest.
            let paths = UpdatePaths::new(std::env::var_os("OTO_PACKAGED_STATE").unwrap());
            let nonce = Nonce::parse(&std::env::var("OTO_PACKAGED_NONCE").unwrap()).unwrap();
            let me = Identity::current(exe.as_deref());
            let admitted = me
                .as_ref()
                .ok_or_else(|| "no verified AppImage".to_string())
                .and_then(|me| candidate_admit_with(&paths, &nonce, me, "1.1.0"));
            put("admitted", format!("{}", admitted.is_ok()));
            if admitted.is_err() {
                put("done", "1".into());
                return;
            }
            let lock = oto_engine::update_state::lock_holder_record();
            let mut f = fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(paths.engine_lock())
                .unwrap();
            f.try_lock().unwrap();
            f.set_len(0).unwrap();
            f.write_all(lock.as_bytes()).unwrap();
            candidate_mark_ready(&paths, &nonce).unwrap();
            put("ready", "1".into());
            if std::env::var_os("OTO_PACKAGED_COMMIT").is_some() {
                let stop = AtomicBool::new(false);
                let d = candidate_wait_for_commit_or_takeover(
                    &paths,
                    &nonce,
                    Duration::from_millis(20),
                    &stop,
                );
                put("decision", format!("{d:?}"));
                put("done", "1".into());
                return;
            }
            // Hang (until recovery stops us).
            std::thread::sleep(Duration::from_secs(60));
        }
        _ => {
            put("done", "1".into());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The parent side

#[test]
fn packaged_appimage_hands_over_its_backing_file_and_never_leaks_the_mount() {
    let Some(rt) = prerequisites() else { return };
    let d = Dir::new("probe");
    let image = d.0.join("Oto.AppImage");
    install(&test_appimage(&rt), &image, b"");
    let before = appimage_mounts();
    let out = d.0.join("probe.txt");
    let mut child = start_child(&image, "probe", &out, &[]);
    let r = wait_report(&out, "done", Duration::from_secs(300));
    let status = child.wait().unwrap();
    assert!(status.success(), "{status:?} {r:?}");
    // The runtime handed over the backing file; main() took it and removed the variable.
    assert_eq!(r["handoff_var"], "true", "{r:?}");
    assert_eq!(r["var_after"], "false", "{r:?}");
    assert_eq!(r["verified"], "true", "{r:?}");
    assert_eq!(Path::new(&r["path"]), image);
    assert_eq!(r["sha256"], digest(&image));
    // An owned AppImage in a private folder, with engine.lock, in an official build.
    assert_eq!(
        r["classify"],
        format!(
            "{:?}",
            InstallMode::SelfUpdatable {
                bundle: image.clone()
            }
        )
    );
    // The runtime's keepalive pipe was inherited and is close-on-exec now.
    assert!(!r["inherited_pipes"].is_empty(), "{r:?}");
    assert!(
        r["inherited_pipes"]
            .split(',')
            .all(|p| p.ends_with(":true")),
        "{r:?}"
    );
    let ordinary: u32 = r["ordinary"].parse().unwrap();
    let helper: u32 = r["helper"].parse().unwrap();
    let keepalive: Vec<&str> = r["keepalive"].split(',').collect();
    // Neither child holds the keepalive pipe; the helper holds exactly its handshake pipes.
    let mut helper_pipes = pipe_inodes(helper);
    helper_pipes.sort();
    let mut handshake: Vec<String> = r["handshake"].split(',').map(str::to_owned).collect();
    handshake.sort();
    let ordinary_pipes = pipe_inodes(ordinary);
    for k in &keepalive {
        assert!(!helper_pipes.iter().any(|p| p == k), "helper leaked {k}");
        assert!(!ordinary_pipes.iter().any(|p| p == k), "child leaked {k}");
    }
    assert_eq!(helper_pipes, handshake);
    assert!(ordinary_pipes.is_empty(), "{ordinary_pipes:?}");
    // With oto-app gone, its FUSE mount goes away although both children still run.
    let appdir = PathBuf::from(&r["appdir"]);
    assert!(!before.contains(&appdir));
    let unmounted = wait_until(Duration::from_secs(10), || {
        update_linux::mount_type_at(&appdir).is_none()
    });
    let alive = rec::sys::pid_alive(ordinary) && rec::sys::pid_alive(helper);
    kill(ordinary);
    kill(helper);
    assert!(alive, "the children must still run while we check");
    assert!(unmounted, "{} stayed mounted", appdir.display());
}

#[test]
fn packaged_appimage_unsealed_control_shows_the_leak_the_seal_prevents() {
    // Without close_range(CLOEXEC), an ordinary child inherits the keepalive pipe and pins the
    // mount after the app exits; this proves the test above can fail.
    let Some(rt) = prerequisites() else { return };
    let d = Dir::new("unsealed");
    let image = d.0.join("Oto.AppImage");
    install(&test_appimage(&rt), &image, b"");
    let out = d.0.join("probe.txt");
    let mut child = start_child(&image, "unsealed", &out, &[]);
    let r = wait_report(&out, "done", Duration::from_secs(300));
    assert!(child.wait().unwrap().success(), "{r:?}");
    let ordinary: u32 = r["ordinary"].parse().unwrap();
    let helper: u32 = r["helper"].parse().unwrap();
    let appdir = PathBuf::from(&r["appdir"]);
    std::thread::sleep(Duration::from_secs(2));
    let pinned = update_linux::mount_type_at(&appdir).is_some();
    kill(ordinary);
    kill(helper);
    assert!(pinned, "an inheriting child keeps the mount alive");
    assert!(wait_until(Duration::from_secs(10), || {
        update_linux::mount_type_at(&appdir).is_none()
    }));
}

#[test]
fn packaged_appimage_extract_and_run_is_notify_only() {
    let Some(rt) = prerequisites() else { return };
    let d = Dir::new("extract");
    let image = d.0.join("Oto.AppImage");
    install(&test_appimage(&rt), &image, b"");
    let out = d.0.join("probe.txt");
    let tmp = d.0.join("tmp");
    fs::create_dir_all(&tmp).unwrap();
    let mut child = start_child(
        &image,
        "info",
        &out,
        &[
            ("APPIMAGE_EXTRACT_AND_RUN", OsStr::new("1")),
            ("TMPDIR", tmp.as_os_str()),
        ],
    );
    let r = wait_report(&out, "done", Duration::from_secs(300));
    assert!(child.wait().unwrap().success(), "{r:?}");
    assert_eq!(r["handoff_var"], "false", "{r:?}");
    assert_eq!(r["verified"], "false", "{r:?}");
    assert_eq!(
        r["classify"],
        format!(
            "{:?}",
            InstallMode::NotifyOnly(NotifyReason::RequiresManualInstall)
        )
    );
}

/// A world with a real installed AppImage (v1) and a staged new one (v2).
struct Installed {
    d: Dir,
    paths: UpdatePaths,
    target: PathBuf,
    v1: String,
    v2: String,
    v2_bytes_path: PathBuf,
}

impl Installed {
    fn new(src: &Path, tag: &str) -> Self {
        let d = Dir::new(tag);
        let paths = UpdatePaths::new(d.0.join("state"));
        fs::create_dir_all(&paths.dir).unwrap();
        let apps = d.0.join("apps");
        fs::create_dir_all(&apps).unwrap();
        fs::set_permissions(&apps, fs::Permissions::from_mode(0o700)).unwrap();
        let target = apps.join("Oto.AppImage");
        install(src, &target, b"");
        let v2_bytes_path = d.0.join("v2.AppImage");
        install(src, &v2_bytes_path, &[0x42; 4096]);
        let (v1, v2) = (digest(&target), digest(&v2_bytes_path));
        assert_ne!(v1, v2);
        Self {
            d,
            paths,
            target,
            v1,
            v2,
            v2_bytes_path,
        }
    }

    fn tx(&self, nonce: &Nonce) -> UpdateTx {
        let now = us::now_unix();
        UpdateTx {
            nonce: nonce.clone(),
            phase: TxPhase::Swapping,
            started_at: now,
            // Generous: an unoptimized test binary hashes its own (large) AppImage slowly.
            stage1_deadline: Some(now + 600),
            stage2_deadline: Some(now + 600),
            commit_deadline: Some(now + 900),
            target_path: self.target.clone(),
            staging_path: self
                .target
                .parent()
                .unwrap()
                .join(format!("{STAGING_PREFIX}{nonce}")),
            old_version: "1.0.0".into(),
            new_version: "1.1.0".into(),
            helper_path: self.paths.update_helper(nonce),
            candidate_pid: None,
            relaunch_pending: false,
            old_sha256: Some(self.v1.clone()),
            new_sha256: Some(self.v2.clone()),
            candidate_start_ticks: None,
        }
    }

    /// Stages v2 (O_EXCL, synced) and exchanges it in with the production code.
    fn swap_in(&self, nonce: &Nonce) -> UpdateTx {
        let mut tx = self.tx(nonce);
        let staged = StagedUpdate::unowned(
            verify::UpdateInfo {
                version: "1.1.0".into(),
                notes_url: String::new(),
                asset_url: String::new(),
                sha256: self.v2.clone(),
                size: fs::metadata(&self.v2_bytes_path).unwrap().len(),
                min_os: "2.39".into(),
                driver_version: 0,
                min_driver_version: 0,
                published_at: String::new(),
            },
            self.v2_bytes_path.clone(),
            self.d.0.join("cache"),
        );
        appimage::stage_appimage(&staged, &tx.staging_path).unwrap();
        us::write_tx(&self.paths, &tx).unwrap();
        update_linux::exchange_tx(&tx, Exchange::Forward).unwrap();
        assert_eq!(digest(&self.target), self.v2);
        tx.phase = TxPhase::Verifying;
        us::write_tx(&self.paths, &tx).unwrap();
        us::write_tx_state(&self.paths, nonce, TxControlState::Active).unwrap();
        tx
    }

    fn start_candidate(&self, nonce: &Nonce, commit: bool) -> (std::process::Child, PathBuf) {
        let out = self.d.0.join(format!("cand-{nonce}.txt"));
        let mut env: Vec<(&str, &OsStr)> = vec![
            ("OTO_PACKAGED_STATE", self.paths.dir.as_os_str()),
            ("OTO_PACKAGED_NONCE", OsStr::new(nonce.as_str())),
        ];
        if commit {
            env.push(("OTO_PACKAGED_COMMIT", OsStr::new("1")));
        }
        (start_child(&self.target, "candidate", &out, &env), out)
    }
}

/// Recovery's real operations, except relaunching (which would start the GUI app).
#[derive(Default)]
struct NoRelaunch(Mutex<Vec<PathBuf>>);

impl RecoveryOps for NoRelaunch {
    fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
        rec::SystemOps.swap(a, b)
    }
    fn register(&self, _: &Path) {}
    fn bundle_version(&self, _: &Path) -> Option<String> {
        None
    }
    fn pid_exe(&self, pid: u32) -> Option<PathBuf> {
        rec::SystemOps.pid_exe(pid)
    }
    fn pid_alive(&self, pid: u32) -> bool {
        rec::SystemOps.pid_alive(pid)
    }
    fn terminate(&self, pid: u32, g: Duration) -> bool {
        rec::SystemOps.terminate(pid, g)
    }
    fn launch_restored(&self, target: &Path) -> Result<(), String> {
        self.0.lock().unwrap().push(target.into());
        Ok(())
    }
    fn log(&self, _: &str) {}
    fn installed_version(&self, p: &Path, tx: &UpdateTx) -> Option<String> {
        rec::SystemOps.installed_version(p, tx)
    }
    fn exchange(&self, tx: &UpdateTx, d: Exchange) -> io::Result<()> {
        rec::SystemOps.exchange(tx, d)
    }
    fn establish_rollback_durability(&self, tx: &UpdateTx) -> io::Result<()> {
        rec::SystemOps.establish_rollback_durability(tx)
    }
    fn runs_from(&self, who: ProcId, target: &Path) -> bool {
        rec::SystemOps.runs_from(who, target)
    }
    fn terminate_verified(&self, who: ProcId, target: &Path, g: Duration) -> bool {
        rec::SystemOps.terminate_verified(who, target, g)
    }
}

use std::sync::Mutex;

#[test]
fn packaged_appimage_swapped_candidate_commits_through_the_real_exchange() {
    let Some(rt) = prerequisites() else { return };
    let w = Installed::new(&test_appimage(&rt), "commit");
    let n = Nonce::parse("pkgcommit").unwrap();
    let tx = w.swap_in(&n);
    // The new AppImage starts, proves it is the target with the new digest, acknowledges,
    // finds no helper (updating.lock free) and commits itself through the two-phase commit.
    let (mut child, out) = w.start_candidate(&n, true);
    let r = wait_report(&out, "done", Duration::from_secs(300));
    assert!(child.wait().unwrap().success(), "{r:?}");
    assert_eq!(r["verified"], "true", "{r:?}");
    assert_eq!(r["admitted"], "true", "{r:?}");
    assert_eq!(r["decision"], "Committed", "{r:?}");
    // AppRun execs: the acknowledged PID is the one we started.
    assert_eq!(r["pid"], child.id().to_string());
    assert_eq!(digest(&w.target), w.v2);
    assert!(!tx.staging_path.exists());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(us::update_blocked(&w.paths), None);
}

#[test]
fn packaged_appimage_candidate_runs_from_the_verified_descriptor() {
    let Some(rt) = prerequisites() else { return };
    let w = Installed::new(&test_appimage(&rt), "fdlaunch");
    let n = Nonce::parse("pkgfd").unwrap();
    let tx = w.swap_in(&n);
    // Not the expected build at the target: nothing to launch.
    assert!(update_linux::verified_command(&w.target, &w.v1).is_err());
    // Exactly what the helper launches: the target, exec'd through the descriptor whose
    // digest was just checked. The runtime still hands over that inode and sets `$APPIMAGE` to
    // the target, so the candidate proves itself and commits.
    let (fd, cmd) = update_linux::verified_command(&w.target, &w.v2).unwrap();
    let out = w.d.0.join("cand-fd.txt");
    let env: [(&str, &OsStr); 3] = [
        ("OTO_PACKAGED_STATE", w.paths.dir.as_os_str()),
        ("OTO_PACKAGED_NONCE", OsStr::new(n.as_str())),
        ("OTO_PACKAGED_COMMIT", OsStr::new("1")),
    ];
    let mut child = spawn_child(cmd, "candidate", &out, &env);
    drop(fd);
    let r = wait_report(&out, "done", Duration::from_secs(300));
    assert!(child.wait().unwrap().success(), "{r:?}");
    assert_eq!(r["handoff_var"], "true", "{r:?}");
    assert_eq!(r["verified"], "true", "{r:?}");
    assert_eq!(Path::new(&r["path"]), w.target, "{r:?}");
    assert_eq!(r["sha256"], w.v2, "{r:?}");
    assert_eq!(r["admitted"], "true", "{r:?}");
    assert_eq!(r["decision"], "Committed", "{r:?}");
    assert_eq!(r["pid"], child.id().to_string());
    assert!(!tx.staging_path.exists());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
}

#[test]
fn packaged_appimage_hung_candidate_is_stopped_by_pidfd_and_rolled_back() {
    let Some(rt) = prerequisites() else { return };
    let w = Installed::new(&test_appimage(&rt), "rollback");
    let n = Nonce::parse("pkghung").unwrap();
    let mut tx = w.swap_in(&n);
    let (mut child, out) = w.start_candidate(&n, false);
    let r = wait_report(&out, "ready", Duration::from_secs(300));
    assert_eq!(r.get("admitted").map(String::as_str), Some("true"), "{r:?}");
    let pid = child.id();
    let who = ProcId {
        pid,
        start_ticks: us::proc_start_ticks(pid),
    };
    // Its acks and engine.lock record carry (pid, start time) and identify it.
    let ack = us::read_ack(&w.paths, &n, true).unwrap();
    assert_eq!((ack.pid, ack.start_ticks), (who.pid, who.start_ticks));
    assert_eq!(us::read_lock_holder(&w.paths), Some(who));
    assert!(update_linux::runs_appimage(who, &w.target));
    assert!(!update_linux::runs_appimage(who, &w.v2_bytes_path));
    let reused = ProcId {
        start_ticks: who.start_ticks.map(|t| t + 1),
        ..who
    };
    assert!(!update_linux::runs_appimage(reused, &w.target));
    let appdir = PathBuf::from(&r["appdir"]);
    assert!(update_linux::mount_type_at(&appdir).is_some());
    // It missed its deadlines: recovery stops it through a pidfd and rolls back by digest.
    tx.stage2_deadline = Some(1);
    tx.commit_deadline = Some(1);
    us::write_tx(&w.paths, &tx).unwrap();
    let ops = NoRelaunch::default();
    let reaper = std::thread::spawn(move || child.wait());
    let r2 = rec::recover(&w.paths, &ops, &RecoveryMode::Manual);
    assert_eq!(r2, RecoveryOutcome::Relaunched);
    let status = reaper.join().unwrap().unwrap();
    assert!(!status.success(), "it was terminated: {status:?}");
    assert_eq!(digest(&w.target), w.v1);
    assert!(!tx.staging_path.exists());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(*ops.0.lock().unwrap(), std::slice::from_ref(&w.target));
    // Its FUSE mount went away without signalling any other process.
    assert!(wait_until(Duration::from_secs(10), || {
        update_linux::mount_type_at(&appdir).is_none()
    }));
}

#[test]
fn packaged_appimage_a_candidate_of_another_build_is_refused() {
    let Some(rt) = prerequisites() else { return };
    let w = Installed::new(&test_appimage(&rt), "refused");
    let n = Nonce::parse("pkgrefused").unwrap();
    // The journal says v2 goes in, but the target still holds v1 (the exchange never ran):
    // the AppImage at the target is not the new build, whatever it claims.
    let mut tx = w.tx(&n);
    tx.phase = TxPhase::Verifying;
    us::write_tx(&w.paths, &tx).unwrap();
    us::write_tx_state(&w.paths, &n, TxControlState::Active).unwrap();
    let (mut child, out) = w.start_candidate(&n, false);
    let r = wait_report(&out, "done", Duration::from_secs(300));
    assert!(child.wait().unwrap().success(), "{r:?}");
    assert_eq!(r["verified"], "true", "{r:?}");
    assert_eq!(r["admitted"], "false", "{r:?}");
    assert!(us::read_ack(&w.paths, &n, false).is_none());
}

#[test]
fn packaged_appimage_real_oto_app_runs_swaps_and_rolls_back() {
    let real = std::env::var_os("OTO_TEST_APPIMAGE").map(PathBuf::from);
    if need(
        "OTO_TEST_APPIMAGE (scripts/linux/appimage.sh)",
        real.as_deref().is_some_and(Path::is_file),
    )
    .is_none()
    {
        return;
    }
    if need("/dev/fuse and fusermount3", fuse_ok()).is_none() {
        return;
    }
    let real = real.unwrap();
    // The release asset passes the same verifier the updater uses on downloads.
    let size = fs::metadata(&real).unwrap().len();
    oto_sign::verify_appimage(&real, &digest(&real), size).unwrap();
    let w = Installed::new(&real, "real");
    // The runtime mounts under $TMPDIR: a private one tells this test's mounts from others'.
    let mounts = w.d.0.join("mnt");
    fs::create_dir_all(&mounts).unwrap();
    let run = |p: &Path| {
        let out = Command::new(p)
            .arg("--list-scenes")
            .env("TMPDIR", &mounts)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.stdout.is_empty(), "no scenes from {}", p.display());
        // No mount outlives oto-app.
        assert!(wait_until(Duration::from_secs(10), || {
            appimage_mounts().iter().all(|m| !m.starts_with(&mounts))
        }));
    };
    run(&w.target);
    run(&w.v2_bytes_path);
    // v1 -> v2 through the production staging and verified exchange; the swapped-in file runs.
    let n = Nonce::parse("pkgreal").unwrap();
    let tx = w.swap_in(&n);
    run(&w.target);
    // Rollback: reverse exchange, then the fresh-epoch rewrite recovery uses after an uncertain
    // one; the old build runs again.
    update_linux::exchange_tx(&tx, Exchange::Back).unwrap();
    assert_eq!(digest(&w.target), w.v1);
    let ino = fs::metadata(&w.target).unwrap().ino();
    update_linux::repair_rollback(&tx).unwrap();
    assert_ne!(fs::metadata(&w.target).unwrap().ino(), ino);
    assert_eq!(digest(&w.target), w.v1);
    run(&w.target);
    assert_eq!(
        fs::metadata(&w.target).unwrap().permissions().mode() & 0o777,
        0o755
    );
}
