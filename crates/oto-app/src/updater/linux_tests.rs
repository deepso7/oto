//! The Linux update protocol end to end over real AppImage-shaped files (Plan 0005, Phase 3):
//! staging, `renameat2(RENAME_EXCHANGE)` with re-verification, the candidate's acknowledgment
//! and locked commit check, the shared two-phase commit, rollback and recovery, with injected
//! faults at every durable step (`update_state::durable::faults`).
//!
//! Files, digests, exchanges, `fsync`s and the rollback repair are the production code
//! (`oto_engine::update_linux`); only processes are faked (this test process stands in for the
//! old app and the candidate, launches run a closure on a thread). Fault hooks are per thread, so
//! each is installed in the thread whose step it fails: the helper's or the candidate's.

use super::super::appimage;
use super::*;
use crate::updater::verify::UpdateInfo;
use crate::updater::verify::tests::{Tmp, fake_appimage};
use oto_engine::update_state::durable::{Op, faults};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

fn sha(b: &[u8]) -> String {
    use std::io::Write as _;
    let mut f = tempfile_in_tmp();
    f.1.write_all(b).unwrap();
    let d = oto_engine::update_linux::sha256_fd(&f.1).unwrap();
    let _ = fs::remove_file(&f.0);
    d
}

fn tempfile_in_tmp() -> (PathBuf, File) {
    use std::sync::atomic::AtomicU64;
    static N: AtomicU64 = AtomicU64::new(0);
    let p = std::env::temp_dir().join(format!(
        "oto-lt-sha-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&p)
        .unwrap();
    (p, f)
}

/// Processes are a table of `(pid, AppImage it runs)`; this test process is the old app and,
/// once launched, the candidate.
#[derive(Default)]
struct LinuxFake {
    procs: Mutex<Vec<(u32, PathBuf)>>,
    launched_restored: Mutex<Vec<PathBuf>>,
    candidate: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    terminated: Mutex<Vec<u32>>,
    /// Runs inside `terminate` (once), like a real stopped process releasing what it held.
    on_terminate: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    logs: Mutex<Vec<String>>,
}

impl RecoveryOps for LinuxFake {
    fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
        oto_engine::update_linux::exchange_paths(a, b)
    }
    fn register(&self, _: &Path) {}
    fn bundle_version(&self, _: &Path) -> Option<String> {
        None
    }
    fn pid_exe(&self, _: u32) -> Option<PathBuf> {
        None
    }
    fn pid_alive(&self, pid: u32) -> bool {
        let me = std::process::id();
        self.procs.lock().unwrap().iter().any(|(x, _)| *x == pid)
            || (pid == me && !self.terminated.lock().unwrap().contains(&me))
    }
    fn terminate(&self, pid: u32, _: Duration) -> bool {
        self.procs.lock().unwrap().retain(|(x, _)| *x != pid);
        self.terminated.lock().unwrap().push(pid);
        if let Some(f) = self.on_terminate.lock().unwrap().take() {
            f();
        }
        true
    }
    fn launch_restored(&self, target: &Path) -> Result<(), String> {
        self.launched_restored.lock().unwrap().push(target.into());
        Ok(())
    }
    fn log(&self, msg: &str) {
        self.logs.lock().unwrap().push(msg.into());
    }
    // The real Linux file operations.
    fn installed_version(&self, path: &Path, tx: &UpdateTx) -> Option<String> {
        oto_engine::update_linux::installed_version(path, tx)
    }
    fn exchange(&self, tx: &UpdateTx, direction: Exchange) -> io::Result<()> {
        oto_engine::update_linux::exchange_tx(tx, direction)
    }
    fn establish_rollback_durability(&self, tx: &UpdateTx) -> io::Result<()> {
        oto_engine::update_linux::repair_rollback(tx)
    }
    fn runs_from(&self, who: ProcId, target: &Path) -> bool {
        self.procs
            .lock()
            .unwrap()
            .iter()
            .any(|(p, t)| *p == who.pid && t == target)
    }
    fn terminate_verified(&self, who: ProcId, target: &Path, g: Duration) -> bool {
        self.runs_from(who, target) && self.terminate(who.pid, g)
    }
}

impl UpdateOps for LinuxFake {
    fn verify_staged(&self, _: &Path, _: &str, _: &str) -> Result<(), String> {
        Err("unused on Linux".into())
    }
    fn verify_staged_tx(&self, tx: &UpdateTx) -> Result<(), String> {
        verify_staged_appimage(tx)
    }
    fn launch_candidate(&self, target: &Path, _: &Nonce) -> Result<Box<dyn Launched>, String> {
        let pid = std::process::id();
        self.procs.lock().unwrap().push((pid, target.into()));
        if let Some(c) = self.candidate.lock().unwrap().take() {
            std::thread::spawn(c);
        }
        Ok(Box::new(Started(pid)))
    }
}

struct Started(u32);
impl Launched for Started {
    fn wait(&self, _: Duration) -> Option<Result<Option<u32>, String>> {
        Some(Ok(Some(self.0)))
    }
    fn terminate(&self, _: Duration) {}
}

fn fast() -> HelperTimings {
    HelperTimings {
        lock_wait: Duration::from_millis(300),
        eof_wait: Duration::from_millis(500),
        stage1: Duration::from_millis(600),
        stage2: Duration::from_millis(1500),
        commit: Duration::from_secs(3),
        launch_settle: Duration::ZERO,
        terminate_grace: Duration::ZERO,
        poll: Duration::from_millis(10),
    }
}

struct World {
    _t: Tmp,
    paths: UpdatePaths,
    apps: PathBuf,
    target: PathBuf,
    staged: StagedUpdate,
    helper_exe: PathBuf,
    old: Vec<u8>,
    new: Vec<u8>,
}

impl World {
    fn new() -> Self {
        use std::os::unix::fs::PermissionsExt;
        let t = Tmp::new("linux-apply");
        let paths = UpdatePaths::new(t.0.join("state"));
        fs::create_dir_all(&paths.dir).unwrap();
        let apps = t.0.join("Applications");
        fs::create_dir_all(&apps).unwrap();
        fs::set_permissions(&apps, fs::Permissions::from_mode(0o700)).unwrap();
        let target = apps.join("Oto.AppImage");
        let old = fake_appimage(b"old build 1.0.0");
        let new = fake_appimage(b"new build 1.1.0, a little longer");
        fs::write(&target, &old).unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
        let cache = t.0.join("cache/work-x");
        fs::create_dir_all(&cache).unwrap();
        let cached = cache.join("Oto-1.1.0.AppImage");
        put_app(&cached, &new);
        let helper_exe = t.0.join("oto-app-binary");
        fs::write(&helper_exe, "exe").unwrap();
        let staged = StagedUpdate::unowned(
            UpdateInfo {
                version: "1.1.0".into(),
                notes_url: String::new(),
                asset_url: String::new(),
                sha256: sha(&new),
                size: new.len() as u64,
                min_os: "2.39".into(),
                driver_version: 0,
                min_driver_version: 0,
                published_at: String::new(),
            },
            cached,
            cache,
        );
        Self {
            _t: t,
            paths,
            apps,
            target,
            staged,
            helper_exe,
            old,
            new,
        }
    }

    fn restage(&self) {
        if !self.staged.cached_app_path.exists() {
            fs::create_dir_all(&self.staged.cache_dir).unwrap();
            fs::write(&self.staged.cached_app_path, &self.new).unwrap();
        }
    }

    fn target_bytes(&self) -> Vec<u8> {
        fs::read(&self.target).unwrap()
    }

    fn others_in_apps(&self) -> Vec<String> {
        let mut v: Vec<String> = fs::read_dir(&self.apps)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n != "Oto.AppImage")
            .collect();
        v.sort();
        v
    }

    fn tx(&self, nonce: &Nonce, phase: TxPhase) -> UpdateTx {
        let now = us::now_unix();
        UpdateTx {
            nonce: nonce.clone(),
            phase,
            started_at: now,
            stage1_deadline: Some(now + rec::STAGE1_SECS),
            stage2_deadline: Some(now + rec::STAGE2_SECS),
            commit_deadline: Some(now + rec::COMMIT_SECS),
            target_path: self.target.clone(),
            staging_path: self.apps.join(format!("{STAGING_PREFIX}{nonce}")),
            old_version: "1.0.0".into(),
            new_version: "1.1.0".into(),
            helper_path: self.paths.update_helper(nonce),
            candidate_pid: None,
            relaunch_pending: false,
            old_sha256: Some(sha(&self.old)),
            new_sha256: Some(sha(&self.new)),
            candidate_start_ticks: None,
        }
    }

    /// The state after a forward exchange: target new, staging old.
    fn swapped(&self, nonce: &Nonce, phase: TxPhase) -> UpdateTx {
        let tx = self.tx(nonce, phase);
        put_app(&tx.target_path, &self.new);
        put_app(&tx.staging_path, &self.old);
        us::write_tx(&self.paths, &tx).unwrap();
        tx
    }

    fn me(&self) -> Identity {
        Identity {
            path: self.target.clone(),
            sha256: Some(sha(&self.new)),
        }
    }
}

/// Writes an AppImage the way a real install has it: 0755 whatever the umask.
fn put_app(p: &Path, b: impl AsRef<[u8]>) {
    use std::os::unix::fs::PermissionsExt;
    fs::write(p, b).unwrap();
    fs::set_permissions(p, fs::Permissions::from_mode(0o755)).unwrap();
}

type HookFactory = Box<dyn FnOnce() -> faults::Guard + Send>;

/// Prepares the update; the helper runs on a thread with `helper_faults` installed there.
fn prepare(
    w: &World,
    ops: Arc<LinuxFake>,
    helper_faults: Option<HookFactory>,
) -> (
    Result<PreparedUpdate, String>,
    std::sync::mpsc::Receiver<HelperOutcome>,
) {
    w.restage();
    let (tx, rx) = std::sync::mpsc::channel();
    let paths = w.paths.clone();
    let hook = Mutex::new(helper_faults);
    let spawn = move |_: &Path, a: &HelperArgs, c: OwnedFd, r: OwnedFd| {
        let (a, paths, ops, tx) = (a.clone(), paths.clone(), ops.clone(), tx.clone());
        let hook = hook.lock().unwrap().take();
        std::thread::spawn(move || {
            let _g = hook.map(|h| h());
            let out = run_helper_with(&a, &paths, &*ops, &fast(), File::from(c), File::from(r));
            let _ = tx.send(out);
        });
        Ok(())
    };
    let old_sha = sha(&w.old);
    let p = PreparedUpdate::prepare_with(
        &w.staged,
        &w.target,
        "1.0.0",
        Some(&old_sha),
        &w.paths,
        &LinuxFake::default(),
        &w.helper_exe,
        &spawn,
    );
    (p, rx)
}

fn outcome(rx: &std::sync::mpsc::Receiver<HelperOutcome>) -> HelperOutcome {
    rx.recv_timeout(Duration::from_secs(15)).unwrap()
}

/// Holds `engine.lock` as a running engine does (lock plus `<pid> <start_ticks>`).
fn hold_engine_lock(paths: &UpdatePaths) -> File {
    use std::io::Write as _;
    let mut f = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(paths.engine_lock())
        .unwrap();
    f.try_lock().unwrap();
    f.set_len(0).unwrap();
    f.write_all(us::lock_holder_record().as_bytes()).unwrap();
    f
}

/// What the candidate thread decided, and every durable step it took.
type CandidateReport = (CandidateDecision, Vec<(Op, PathBuf)>);

/// A candidate: admitted by identity (target path + new digest), started, holds `engine.lock`,
/// ready, then the real wait/locked commit check. Its own fault hook records every durable step
/// and fails those `fail` says to.
fn candidate(
    w: &World,
    nonce: Arc<Mutex<Option<Nonce>>>,
    fail: impl FnMut(Op, &Path) -> bool + Send + 'static,
    report: std::sync::mpsc::Sender<CandidateReport>,
) -> Box<dyn FnOnce() + Send> {
    let (paths, me) = (w.paths.clone(), w.me());
    Box::new(move || {
        let n = loop {
            if let Some(n) = nonce.lock().unwrap().clone() {
                break n;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let seen = Rc::new(RefCell::new(Vec::new()));
        let s2 = seen.clone();
        let mut fail = fail;
        let _g = faults::inject(move |op, p| {
            s2.borrow_mut().push((op, p.to_path_buf()));
            fail(op, p).then(faults::eio)
        });
        candidate_admit_with(&paths, &n, &me, "1.1.0").unwrap();
        let engine = hold_engine_lock(&paths);
        candidate_mark_ready(&paths, &n).unwrap();
        let stop = AtomicBool::new(false);
        let d = candidate_wait_for_commit_or_takeover(&paths, &n, Duration::from_millis(5), &stop);
        drop(engine);
        let _ = report.send((d, seen.borrow().clone()));
    })
}

/// Runs a whole update; the nonce is published to the candidate once prepared.
fn run(
    w: &World,
    ops: Arc<LinuxFake>,
    helper_faults: Option<HookFactory>,
    candidate_fail: impl FnMut(Op, &Path) -> bool + Send + 'static,
) -> (HelperOutcome, Option<CandidateReport>) {
    let nonce = Arc::new(Mutex::new(None));
    let (rtx, rrx) = std::sync::mpsc::channel();
    *ops.candidate.lock().unwrap() = Some(candidate(w, nonce.clone(), candidate_fail, rtx));
    let (p, rx) = prepare(w, ops, helper_faults);
    let p = p.unwrap();
    *nonce.lock().unwrap() = Some(p.nonce.clone());
    p.commit_and_signal().unwrap();
    let out = outcome(&rx);
    let report = rrx.recv_timeout(Duration::from_secs(15)).ok();
    (out, report)
}

fn is_dir_sync(op: Op, p: &Path, dir: &Path) -> bool {
    op == Op::DirSync && p == dir
}

fn named(p: &Path, prefix: &str) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with(prefix))
}

// ---------------------------------------------------------------------------------------------

#[test]
fn linux_a_healthy_update_exchanges_the_appimage_and_commits() {
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let (out, report) = run(&w, ops.clone(), None, |_, _| false);
    assert_eq!(out, HelperOutcome::Committed);
    let (d, _) = report.unwrap();
    assert_eq!(d, CandidateDecision::Committed);
    assert_eq!(w.target_bytes(), w.new);
    assert!(w.others_in_apps().is_empty(), "{:?}", w.others_in_apps());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(us::update_blocked(&w.paths), None);
    // The new AppImage keeps the installed mode.
    use std::os::unix::fs::PermissionsExt;
    let mode = fs::metadata(&w.target).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o755);
    assert!(ops.launched_restored.lock().unwrap().is_empty());
}

#[test]
fn linux_staging_is_exclusive_and_verified() {
    let w = World::new();
    w.restage();
    let staging = w.apps.join(format!("{STAGING_PREFIX}x1"));
    appimage::stage_appimage(&w.staged, &staging).unwrap();
    assert_eq!(fs::read(&staging).unwrap(), w.new);
    // O_EXCL: an existing file (or a planted symlink) is never written through.
    assert!(appimage::stage_appimage(&w.staged, &staging).is_err());
    assert_eq!(fs::read(&staging).unwrap(), w.new, "left untouched");
    let planted = w.apps.join(format!("{STAGING_PREFIX}x2"));
    let victim = w.apps.join("victim");
    fs::write(&victim, "keep").unwrap();
    std::os::unix::fs::symlink(&victim, &planted).unwrap();
    assert!(appimage::stage_appimage(&w.staged, &planted).is_err());
    assert_eq!(fs::read(&victim).unwrap(), b"keep");
    // A cached copy that no longer matches the signed digest is refused.
    fs::write(
        &w.staged.cached_app_path,
        fake_appimage(b"tampered build......"),
    )
    .unwrap();
    let s3 = w.apps.join(format!("{STAGING_PREFIX}x3"));
    assert!(appimage::stage_appimage(&w.staged, &s3).is_err());
    assert!(!s3.exists());
    // The staged copy's sync failing removes it.
    fs::write(&w.staged.cached_app_path, &w.new).unwrap();
    let g = faults::inject(|op, _| (op == Op::FileSync).then(faults::eio));
    assert!(appimage::stage_appimage(&w.staged, &s3).is_err());
    drop(g);
    assert!(!s3.exists());
}

#[test]
fn linux_a_failed_exchange_aborts_before_anything_moved() {
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let hook: HookFactory =
        Box::new(|| faults::inject(|op, _| (op == Op::Exchange).then(faults::eio)));
    let (p, rx) = prepare(&w, ops.clone(), Some(hook));
    p.unwrap().commit_and_signal().unwrap();
    let out = outcome(&rx);
    assert!(
        matches!(out, HelperOutcome::Aborted(ref e) if e.contains("swap")),
        "{out:?}"
    );
    assert_eq!(w.target_bytes(), w.old);
    assert!(w.others_in_apps().is_empty(), "{:?}", w.others_in_apps());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
}

#[test]
fn linux_a_changed_target_or_staging_is_never_exchanged() {
    // The installed AppImage changed between prepare and swap (digest re-check).
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let (p, rx) = prepare(&w, ops.clone(), None);
    let p = p.unwrap();
    put_app(&w.target, fake_appimage(b"someone else's build"));
    p.commit_and_signal().unwrap();
    let out = outcome(&rx);
    assert!(matches!(out, HelperOutcome::Aborted(_)), "{out:?}");
    assert_eq!(w.target_bytes(), fake_appimage(b"someone else's build"));
    assert!(w.others_in_apps().is_empty());

    // The staged copy replaced by a symlink to good bytes: O_NOFOLLOW refuses it.
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let (p, rx) = prepare(&w, ops, None);
    let p = p.unwrap();
    let elsewhere = w.apps.join("elsewhere.AppImage");
    fs::write(&elsewhere, &w.new).unwrap();
    fs::remove_file(&p.staging).unwrap();
    std::os::unix::fs::symlink(&elsewhere, &p.staging).unwrap();
    p.commit_and_signal().unwrap();
    assert!(matches!(outcome(&rx), HelperOutcome::Aborted(_)));
    assert_eq!(w.target_bytes(), w.old);
}

#[test]
fn linux_a_post_exchange_sync_fault_is_uncertain_and_rolled_back_durably() {
    // The forward exchange happens but syncing the folder fails once: the helper must keep the
    // journal and both files and let recovery decide (it puts the old build back durably).
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let apps = w.apps.clone();
    let hook: HookFactory = Box::new(move || {
        let mut n = 0;
        faults::inject(move |op, p| {
            if is_dir_sync(op, p, &apps) {
                n += 1;
                // The first sync of the app folder (right after the forward exchange) fails.
                return (n == 1).then(faults::eio);
            }
            None
        })
    });
    let (p, rx) = prepare(&w, ops.clone(), Some(hook));
    p.unwrap().commit_and_signal().unwrap();
    let out = outcome(&rx);
    assert!(
        matches!(out, HelperOutcome::RecoveryNeeded(ref e) if e.contains("may not be durable")),
        "{out:?}"
    );
    // Recovery (run by the helper itself, still under updating.lock) restored the old build.
    assert_eq!(w.target_bytes(), w.old);
    assert!(w.others_in_apps().is_empty(), "{:?}", w.others_in_apps());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(
        *ops.launched_restored.lock().unwrap(),
        std::slice::from_ref(&w.target)
    );
}

#[test]
fn linux_when_every_folder_sync_fails_nothing_is_cleaned_up_until_recovery_can() {
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let apps = w.apps.clone();
    let hook: HookFactory = Box::new(move || {
        let mut n = 0;
        faults::inject(move |op, p| {
            if is_dir_sync(op, p, &apps) {
                n += 1;
                return (n >= 1).then(faults::eio);
            }
            None
        })
    });
    let (p, rx) = prepare(&w, ops.clone(), Some(hook));
    let nonce = p.as_ref().unwrap().nonce.clone();
    p.unwrap().commit_and_signal().unwrap();
    let out = outcome(&rx);
    assert!(matches!(out, HelperOutcome::RecoveryNeeded(_)), "{out:?}");
    // Both exchanges happened (forward, then back) but neither is known durable: the journal
    // says rolling_back, both files are kept, nothing was relaunched.
    let j = us::read_tx(&w.paths).unwrap().unwrap();
    assert_eq!(j.phase, TxPhase::RollingBack);
    assert_eq!(w.target_bytes(), w.old);
    assert_eq!(fs::read(&j.staging_path).unwrap(), w.new);
    assert!(ops.launched_restored.lock().unwrap().is_empty());
    // Every normal engine (desktop and CLI) stays blocked meanwhile.
    assert!(us::update_blocked(&w.paths).is_some());
    // Recovery later (no faults): the old build is at the target, so it rewrites it through a
    // fresh `.Oto-restore-<nonce>` and syncs on a fresh epoch before recording the rollback.
    use std::os::unix::fs::MetadataExt;
    let ino = fs::metadata(&w.target).unwrap().ino();
    let seen = Rc::new(RefCell::new(Vec::new()));
    let s2 = seen.clone();
    let g = faults::inject(move |op, p| {
        s2.borrow_mut().push((op, p.to_path_buf()));
        None
    });
    let r = rec::recover(&w.paths, &*ops, &RecoveryMode::Manual);
    drop(g);
    assert_eq!(r, RecoveryOutcome::Relaunched);
    assert_ne!(fs::metadata(&w.target).unwrap().ino(), ino, "rewritten");
    assert_eq!(w.target_bytes(), w.old);
    assert!(w.others_in_apps().is_empty(), "{:?}", w.others_in_apps());
    let seen = seen.borrow();
    let restore_sync = seen
        .iter()
        .position(|(op, p)| *op == Op::FileSync && named(p, ".Oto-restore-"))
        .expect("the repair file was synced");
    let folder_sync = seen
        .iter()
        .rposition(|(op, p)| is_dir_sync(*op, p, &w.apps))
        .unwrap();
    assert!(restore_sync < folder_sync);
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(us::read_tx_state(&w.paths, &nonce), None);
}

#[test]
fn linux_a_crash_between_creating_and_renaming_the_restore_file_is_repaired() {
    let w = World::new();
    let n = Nonce::parse("crashrestore").unwrap();
    // Rolling back, the reverse exchange done (target old, staging new) but not known durable,
    // and a half-written repair file left by a crash.
    let tx = w.tx(&n, TxPhase::RollingBack);
    put_app(&tx.staging_path, &w.new);
    us::write_tx(&w.paths, &tx).unwrap();
    let restore = oto_engine::update_linux::restore_path(&tx).unwrap();
    fs::write(&restore, b"half").unwrap();
    let ops = LinuxFake::default();
    // The rename over the target fails this time: nothing recorded, the journal stays.
    let g = faults::inject(|op, _| (op == Op::Rename).then(faults::eio));
    let r = rec::recover(&w.paths, &ops, &RecoveryMode::Manual);
    drop(g);
    assert!(matches!(r, RecoveryOutcome::Deferred(_)), "{r:?}");
    assert_eq!(
        us::read_tx(&w.paths).unwrap().unwrap().phase,
        TxPhase::RollingBack
    );
    assert!(tx.staging_path.exists());
    assert!(!restore.exists());
    // Crash again right after creating it.
    fs::write(&restore, b"half again").unwrap();
    assert_eq!(
        rec::recover(&w.paths, &ops, &RecoveryMode::Manual),
        RecoveryOutcome::Relaunched
    );
    assert_eq!(w.target_bytes(), w.old);
    assert!(w.others_in_apps().is_empty(), "{:?}", w.others_in_apps());
    // A symlink planted as the repair file is never followed: recovery waits.
    let tx = w.tx(&Nonce::parse("planted").unwrap(), TxPhase::RollingBack);
    put_app(&tx.staging_path, &w.new);
    us::write_tx(&w.paths, &tx).unwrap();
    let restore = oto_engine::update_linux::restore_path(&tx).unwrap();
    std::os::unix::fs::symlink(&w.target, &restore).unwrap();
    assert!(matches!(
        rec::recover(&w.paths, &ops, &RecoveryMode::Manual),
        RecoveryOutcome::Deferred(_)
    ));
    assert_eq!(w.target_bytes(), w.old);
}

#[test]
fn linux_helper_death_before_and_after_the_swap() {
    // Before: journal `swapping`, target still old.
    let w = World::new();
    let n = Nonce::parse("deadbefore").unwrap();
    let tx = w.tx(&n, TxPhase::Swapping);
    put_app(&tx.staging_path, &w.new);
    us::write_tx(&w.paths, &tx).unwrap();
    let ops = LinuxFake::default();
    assert_eq!(
        rec::recover(&w.paths, &ops, &RecoveryMode::Manual),
        RecoveryOutcome::Resolved
    );
    assert_eq!(w.target_bytes(), w.old);
    assert!(w.others_in_apps().is_empty());

    // After: target new, staging old, not committed: the old build goes back.
    let w = World::new();
    let n = Nonce::parse("deadafter").unwrap();
    w.swapped(&n, TxPhase::Swapping);
    let ops = LinuxFake::default();
    assert_eq!(
        rec::recover(&w.paths, &ops, &RecoveryMode::Manual),
        RecoveryOutcome::Relaunched
    );
    assert_eq!(w.target_bytes(), w.old);
    assert!(w.others_in_apps().is_empty());
    // Startup of the restored AppImage itself (identified by its path) carries on instead.
    let w = World::new();
    let n = Nonce::parse("deadafter2").unwrap();
    w.swapped(&n, TxPhase::Verifying);
    let mode = RecoveryMode::Startup {
        exe: w.target.clone(),
        version: "1.1.0".into(),
    };
    let out = rec::recover(&w.paths, &ops, &mode);
    assert_eq!(out, RecoveryOutcome::Relaunched);
    assert!(out.startup_should_exit());
    assert_eq!(w.target_bytes(), w.old);
    // Unknown bytes at the target: never touched.
    let w = World::new();
    let n = Nonce::parse("unknown").unwrap();
    let tx = w.swapped(&n, TxPhase::Verifying);
    put_app(&tx.target_path, fake_appimage(b"third build"));
    assert!(matches!(
        rec::recover(&w.paths, &ops, &RecoveryMode::Manual),
        RecoveryOutcome::Deferred(_)
    ));
    assert!(tx.staging_path.exists());
}

#[test]
fn linux_a_candidate_ready_when_the_helper_died_commits_itself() {
    let w = World::new();
    let n = Nonce::parse("postready").unwrap();
    let tx = w.swapped(&n, TxPhase::Verifying);
    us::write_tx_state(&w.paths, &n, TxControlState::Active).unwrap();
    candidate_admit_with(&w.paths, &n, &w.me(), "1.1.0").unwrap();
    candidate_mark_ready(&w.paths, &n).unwrap();
    let ack = us::read_ack(&w.paths, &n, true).unwrap();
    assert_eq!(ack.start_ticks, ProcId::current().start_ticks);
    let stop = AtomicBool::new(false);
    let d = candidate_wait_for_commit_or_takeover(&w.paths, &n, Duration::from_millis(5), &stop);
    assert_eq!(d, CandidateDecision::Committed);
    assert_eq!(w.target_bytes(), w.new);
    assert!(!tx.staging_path.exists());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(us::update_blocked(&w.paths), None);
}

#[test]
fn linux_a_helper_phase_a_sync_fault_is_redone_fresh_by_the_candidate() {
    // The helper's journal write (`committed`) is renamed into place but its folder sync fails:
    // the transaction stays unresolved. On Linux a second, bare `fsync` from another descriptor
    // would return Ok without making the rename durable (errseq), so the candidate must rewrite
    // the journal and the state file itself before cleaning up.
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let state_dir = w.paths.dir.clone();
    let hook: HookFactory = Box::new(move || {
        faults::inject(move |op, p| {
            // Fail the state folder's sync from the helper's `committed` journal write on.
            let committing = std::fs::read_to_string(state_dir.join("update-tx.json"))
                .is_ok_and(|j| j.contains("\"committed\""));
            (is_dir_sync(op, p, &state_dir) && committing).then(faults::eio)
        })
    });
    let (out, report) = run(&w, ops, Some(hook), |_, _| false);
    assert!(
        matches!(out, HelperOutcome::RecoveryNeeded(ref e) if e.contains("commit")),
        "{out:?}"
    );
    let (d, seen) = report.unwrap();
    assert_eq!(d, CandidateDecision::Committed);
    // Fresh, fully synced rewrites of both files (temp file synced, then the folder), then the
    // staging cleanup, then the journal removal.
    let file_sync = |name: &str| {
        seen.iter()
            .position(|(op, p)| *op == Op::FileSync && named(p, name))
            .unwrap_or_else(|| panic!("no fresh write of {name}: {seen:?}"))
    };
    let journal = file_sync(".update-tx.json.tmp");
    let state = file_sync(".tx-");
    let staging = seen
        .iter()
        .position(|(op, p)| is_dir_sync(*op, p, &w.apps))
        .unwrap();
    assert!(journal < state && state < staging, "{seen:?}");
    assert_eq!(w.target_bytes(), w.new);
    assert!(w.others_in_apps().is_empty());
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    assert_eq!(us::update_blocked(&w.paths), None);
}

#[test]
fn linux_a_helper_cleanup_sync_fault_keeps_the_journal_and_the_candidate_finishes() {
    // Phase B on the helper: the old build is removed but syncing its folder fails. The journal
    // must stay (admission blocked); the candidate's locked check redoes the commit and, finding
    // the staging path already gone (ENOENT), proves the removal durable with a fresh probe.
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let apps = w.apps.clone();
    let hook: HookFactory = Box::new(move || {
        faults::inject(move |op, p| {
            let staging_gone = fs::read_dir(&apps)
                .unwrap()
                .all(|e| !named(&e.unwrap().path(), STAGING_PREFIX));
            (is_dir_sync(op, p, &apps) && staging_gone).then(faults::eio)
        })
    });
    let (out, report) = run(&w, ops, Some(hook), |_, _| false);
    assert!(
        matches!(out, HelperOutcome::RecoveryNeeded(ref e) if e.contains("previous version")),
        "{out:?}"
    );
    let (d, seen) = report.unwrap();
    assert_eq!(d, CandidateDecision::Committed);
    let probe = seen
        .iter()
        .position(|(op, p)| *op == Op::FileSync && named(p, ".oto-sync-probe-"))
        .unwrap_or_else(|| panic!("no fresh-epoch probe: {seen:?}"));
    let folder = seen
        .iter()
        .rposition(|(op, p)| is_dir_sync(*op, p, &w.apps))
        .unwrap();
    let journal_gone = seen
        .iter()
        .rposition(|(op, p)| is_dir_sync(*op, p, &w.paths.dir))
        .unwrap();
    assert!(probe < folder && folder < journal_gone, "{seen:?}");
    assert!(us::read_tx(&w.paths).unwrap().is_none());
    // The candidate's own engine restart and the CLI start normally now.
    assert_eq!(us::update_blocked(&w.paths), None);
    assert!(w.others_in_apps().is_empty(), "{:?}", w.others_in_apps());
}

#[test]
fn linux_a_candidate_that_cannot_finish_the_commit_exits_and_startup_stays_blocked() {
    // Both the helper's and the candidate's Phase B fail: the candidate never activates, the
    // committed journal keeps blocking normal desktop and CLI engines after it exits, and only
    // a successful recovery unblocks them.
    let w = World::new();
    let ops = Arc::new(LinuxFake::default());
    let apps = w.apps.clone();
    let helper_apps = apps.clone();
    let hook: HookFactory = Box::new(move || {
        faults::inject(move |op, p| {
            let staging_gone = fs::read_dir(&helper_apps)
                .unwrap()
                .all(|e| !named(&e.unwrap().path(), STAGING_PREFIX));
            (is_dir_sync(op, p, &helper_apps) && staging_gone).then(faults::eio)
        })
    });
    let cand_apps = apps.clone();
    let (out, report) = run(&w, ops.clone(), Some(hook), move |op, p| {
        is_dir_sync(op, p, &cand_apps)
    });
    assert!(matches!(out, HelperOutcome::RecoveryNeeded(_)), "{out:?}");
    let (d, _) = report.unwrap();
    assert_eq!(d, CandidateDecision::Exit);
    let j = us::read_tx(&w.paths).unwrap().unwrap();
    assert_eq!(j.phase, TxPhase::Committed);
    assert_eq!(
        us::update_blocked(&w.paths),
        Some(us::Blocked::Unresolved(TxPhase::Committed))
    );
    // Startup recovery that still can't sync: the app exits instead of starting.
    let f = apps.clone();
    let g = faults::inject(move |op, p| is_dir_sync(op, p, &f).then(faults::eio));
    let mode = RecoveryMode::Startup {
        exe: w.target.clone(),
        version: "1.1.0".into(),
    };
    let r = rec::recover(&w.paths, &*ops, &mode);
    drop(g);
    assert!(matches!(r, RecoveryOutcome::CommitPending(_)), "{r:?}");
    assert!(r.startup_should_exit());
    assert!(us::update_blocked(&w.paths).is_some());
    // `oto recover-update` once the disk is fine: resolved, unblocked, new build kept.
    assert_eq!(
        rec::recover(&w.paths, &*ops, &RecoveryMode::Manual),
        RecoveryOutcome::Resolved
    );
    assert_eq!(us::update_blocked(&w.paths), None);
    assert_eq!(w.target_bytes(), w.new);
    assert!(w.others_in_apps().is_empty());
}

#[test]
fn linux_a_candidate_phase_a_fault_never_activates() {
    let w = World::new();
    let n = Nonce::parse("candphasea").unwrap();
    let tx = w.swapped(&n, TxPhase::Verifying);
    us::write_tx_state(&w.paths, &n, TxControlState::Active).unwrap();
    candidate_admit_with(&w.paths, &n, &w.me(), "1.1.0").unwrap();
    candidate_mark_ready(&w.paths, &n).unwrap();
    let dir = w.paths.dir.clone();
    let g = faults::inject(move |op, p| is_dir_sync(op, p, &dir).then(faults::eio));
    let stop = AtomicBool::new(false);
    let d = candidate_wait_for_commit_or_takeover(&w.paths, &n, Duration::from_millis(5), &stop);
    drop(g);
    assert_eq!(d, CandidateDecision::Exit);
    // Nothing was cleaned up; the journal blocks normal engines until recovery decides.
    assert!(tx.staging_path.exists());
    assert!(us::update_blocked(&w.paths).is_some());
    // The journal may already say committed (the rename happened): recovery then finishes the
    // commit; otherwise it rolls back. Either way it resolves and unblocks.
    let r = rec::recover(&w.paths, &LinuxFake::default(), &RecoveryMode::Manual);
    assert!(
        matches!(r, RecoveryOutcome::Resolved | RecoveryOutcome::Relaunched),
        "{r:?}"
    );
    assert_eq!(us::update_blocked(&w.paths), None);
    assert!(w.others_in_apps().is_empty());
}

#[test]
fn linux_a_candidate_never_activates_on_a_missing_journal_without_committed() {
    // A missing journal after a rollback must not look like a commit.
    let w = World::new();
    let n = Nonce::parse("gone").unwrap();
    us::write_tx_state(&w.paths, &n, TxControlState::Active).unwrap();
    assert_eq!(self_commit(&w.paths, &n), CandidateDecision::Exit);
    us::write_tx_state(&w.paths, &n, TxControlState::Committed).unwrap();
    assert_eq!(self_commit(&w.paths, &n), CandidateDecision::Committed);
    // An unreadable journal or another transaction's: exit, untouched.
    fs::write(w.paths.tx_journal(), "{garbage").unwrap();
    assert_eq!(self_commit(&w.paths, &n), CandidateDecision::Exit);
    us::write_tx(
        &w.paths,
        &w.tx(&Nonce::parse("other").unwrap(), TxPhase::Committed),
    )
    .unwrap();
    assert_eq!(self_commit(&w.paths, &n), CandidateDecision::Exit);
}

#[test]
fn linux_a_hung_candidate_is_identified_by_start_time_and_rolled_back() {
    let w = World::new();
    let n = Nonce::parse("hung").unwrap();
    let mut tx = w.swapped(&n, TxPhase::Verifying);
    us::write_tx_state(&w.paths, &n, TxControlState::Active).unwrap();
    // The candidate is another process: `engine.lock` records it as `<pid> <start_ticks>`.
    let cand = ProcId {
        pid: 4_000_000,
        start_ticks: Some(777),
    };
    let hold = || {
        use std::io::Write as _;
        let mut f = hold_engine_lock(&w.paths);
        f.set_len(0).unwrap();
        use std::io::Seek as _;
        f.rewind().unwrap();
        writeln!(f, "{} 777", cand.pid).unwrap();
        f
    };
    // The journal's launch record has another start time (the PID was reused): not it.
    tx.candidate_pid = Some(cand.pid);
    tx.candidate_start_ticks = Some(776);
    tx.stage2_deadline = Some(1);
    tx.commit_deadline = Some(1);
    us::write_tx(&w.paths, &tx).unwrap();
    let engine = hold();
    let ops = LinuxFake::default();
    ops.procs.lock().unwrap().push((cand.pid, w.target.clone()));
    let me = cand;
    assert!(matches!(
        rec::recover(&w.paths, &ops, &RecoveryMode::Manual),
        RecoveryOutcome::Deferred(_)
    ));
    assert!(ops.terminated.lock().unwrap().is_empty());
    drop(engine);
    // With the right start time it is this update's candidate, past its deadline: stopped and
    // rolled back.
    tx.candidate_start_ticks = me.start_ticks;
    us::write_tx(&w.paths, &tx).unwrap();
    let engine = hold();
    // Stopping the candidate releases its engine.lock (it exits inside `terminate`).
    *ops.on_terminate.lock().unwrap() = Some(Box::new(move || drop(engine)));
    let r = rec::recover(&w.paths, &ops, &RecoveryMode::Manual);
    assert_eq!(
        r,
        RecoveryOutcome::Relaunched,
        "{:?}",
        ops.logs.lock().unwrap()
    );
    assert_eq!(*ops.terminated.lock().unwrap(), [me.pid]);
    assert_eq!(w.target_bytes(), w.old);
}

#[test]
fn linux_classification_follows_plan_0005() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let w = World::new();
    let m = fs::metadata(&w.target).unwrap();
    // Un-overrides the handoff on this worker thread when done, even on a panic.
    let _guard = appimage::FakeHandoffGuard::new();
    appimage::fake_handoff(Some((m.dev(), m.ino())), true);
    let backing = || appimage::verify_appimage_backing(&w.target);
    let env = |appimage, sandboxed, lock, exe: Option<&str>| LinuxInstall {
        exe: exe.map(PathBuf::from),
        sandboxed,
        appimage,
        has_instance_lock: lock,
    };
    let fuse_exe = Some("/tmp/.mount_OtoAbc/usr/bin/oto-app");
    let ok = InstallMode::SelfUpdatable {
        bundle: w.target.clone(),
    };
    let manual = InstallMode::NotifyOnly(NotifyReason::RequiresManualInstall);
    assert_eq!(
        classify_with(&env(backing(), false, true, fuse_exe), true),
        ok
    );
    // 1. Not official: dev build, whatever else holds.
    assert_eq!(
        classify_with(&env(backing(), false, true, fuse_exe), false),
        InstallMode::Unsupported(UnsupportedReason::DevBuild)
    );
    // 2. Package-managed.
    let pm = InstallMode::NotifyOnly(NotifyReason::PackageManaged);
    assert_eq!(
        classify_with(&env(backing(), true, true, fuse_exe), true),
        pm
    );
    assert_eq!(
        classify_with(
            &env(None, false, true, Some("/nix/store/abc-oto/bin/oto-app")),
            true
        ),
        pm
    );
    // A root-owned /usr binary (the .deb): /usr/bin/env stands in for /usr/bin/oto-app.
    if fs::metadata("/usr/bin/env").is_ok_and(|m| m.uid() == 0) {
        assert_eq!(
            classify_with(&env(None, false, true, Some("/usr/bin/env")), true),
            pm
        );
    }
    // 4. No verified backing (extract-and-run), no engine.lock, a shared folder, not owned,
    // not writable, a renamed file: notify only.
    assert_eq!(
        classify_with(&env(None, false, true, fuse_exe), true),
        manual
    );
    assert_eq!(
        classify_with(&env(backing(), false, false, fuse_exe), true),
        manual
    );
    fs::set_permissions(&w.apps, fs::Permissions::from_mode(0o777)).unwrap();
    assert_eq!(
        classify_with(&env(backing(), false, true, fuse_exe), true),
        manual
    );
    fs::set_permissions(&w.apps, fs::Permissions::from_mode(0o720)).unwrap();
    assert_eq!(
        classify_with(&env(backing(), false, true, fuse_exe), true),
        manual
    );
    fs::set_permissions(&w.apps, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&w.target, fs::Permissions::from_mode(0o555)).unwrap();
    assert_eq!(
        classify_with(&env(backing(), false, true, fuse_exe), true),
        manual
    );
    // Group- or world-writable: another user could rewrite it after it is verified.
    for mode in [0o775, 0o777] {
        fs::set_permissions(&w.target, fs::Permissions::from_mode(mode)).unwrap();
        let mut b = backing();
        if let Some(b) = &mut b {
            b.meta = fs::metadata(&w.target).unwrap();
        }
        assert_eq!(
            classify_with(&env(b, false, true, fuse_exe), true),
            manual,
            "{mode:o}"
        );
    }
    fs::set_permissions(&w.target, fs::Permissions::from_mode(0o755)).unwrap();
    let renamed = w.apps.join("oto");
    fs::rename(&w.target, &renamed).unwrap();
    assert_eq!(
        classify_with(
            &env(
                appimage::verify_appimage_backing(&renamed),
                false,
                true,
                fuse_exe
            ),
            true
        ),
        manual
    );
    fs::rename(&renamed, &w.target).unwrap();
    // /tmp itself (sticky, world-writable) is never trusted.
    let in_tmp = Path::new("/tmp").join(format!("oto-cls-{}.AppImage", std::process::id()));
    fs::write(&in_tmp, &w.old).unwrap();
    let mt = fs::metadata(&in_tmp).unwrap();
    appimage::fake_handoff(Some((mt.dev(), mt.ino())), true);
    assert_eq!(
        classify_with(
            &env(
                appimage::verify_appimage_backing(&in_tmp),
                false,
                true,
                fuse_exe
            ),
            true
        ),
        manual
    );
    let _ = fs::remove_file(&in_tmp);
}

#[test]
fn linux_startup_identity_checks_the_backing_without_hashing_it() {
    use std::os::unix::fs::MetadataExt;
    let _guard = appimage::FakeHandoffGuard::new();
    // The restored AppImage starting normally, mid-recovery.
    let w = World::new();
    let n = Nonce::parse("startupid").unwrap();
    w.swapped(&n, TxPhase::Verifying);
    let m = fs::metadata(&w.target).unwrap();
    appimage::fake_handoff(Some((m.dev(), m.ino())), true);
    appimage::HASHES.with(|h| h.set(0));
    let me = appimage::backing_path_of(&w.target);
    assert_eq!(me.as_deref(), Some(w.target.as_path()));
    let mode = startup_mode(me);
    assert!(
        matches!(&mode, RecoveryMode::Startup { exe, .. } if *exe == w.target),
        "{mode:?}"
    );
    assert_eq!(
        appimage::HASHES.with(|h| h.get()),
        0,
        "startup never digests the AppImage"
    );
    // The counter does see a digest (so the zero above means something).
    appimage::verify_appimage_backing(&w.target)
        .unwrap()
        .sha256()
        .unwrap();
    assert_eq!(appimage::HASHES.with(|h| h.get()), 1);
    // And with that mode, the restored app carries on instead of rolling itself back again.
    let ops = LinuxFake::default();
    let out = rec::recover(&w.paths, &ops, &mode);
    assert_eq!(out, RecoveryOutcome::Relaunched);
    assert!(out.startup_should_exit());

    // Not a verified AppImage (no handoff, or not FUSE-mounted): no identity at all, so never
    // "the restored app", and no fallback to the executable inside a FUSE `$APPDIR`.
    appimage::fake_handoff(None, true);
    assert_eq!(appimage::backing_path_of(&w.target), None);
    assert_eq!(
        Identity::current_path(Some(Path::new("/tmp/.mount_x/usr/bin/oto-app"))),
        None
    );
    assert!(matches!(startup_mode(None), RecoveryMode::Manual));
    appimage::fake_handoff(Some((m.dev(), m.ino())), false);
    assert_eq!(appimage::backing_path_of(&w.target), None);
}
