//! Recovery of an app update whose helper died, shared by `oto-app` (at startup and as
//! `update-helper-<nonce> --recover-update`) and `oto recover-update`, so every entry point runs
//! exactly the same state machine over the files in [`crate::update_state`].
//!
//! See docs/plans/0003-app-updates.md, Decision 6 ("Complete dead-helper, hung-candidate &
//! independent recovery state machine"). Recovery only ever runs while holding `updating.lock`,
//! so it never races a live helper (which holds that lock for the whole transaction), and only
//! touches the installed bundle while also holding `engine.lock`, so it never swaps a bundle
//! under a running engine.
//!
//! Side effects outside the state directory (bundle swap, LaunchServices registration, process
//! inspection, relaunch) go through [`RecoveryOps`], so the logic is tested without touching
//! `/Applications` or real processes. [`SystemOps`] is the real implementation.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::update_state::{
    self as us, Nonce, ProcId, TxControlState, TxPhase, UpdatePaths, UpdateTx, UpdatingLock,
    durable,
};

/// Seconds after the swap by which the candidate must have written `ack-<nonce>-started`.
pub const STAGE1_SECS: u64 = 15;
/// Seconds after the swap by which the candidate must have written `ack-<nonce>-ready`.
pub const STAGE2_SECS: u64 = 35;
/// Seconds after the swap by which a ready candidate must have been committed.
pub const COMMIT_SECS: u64 = 50;
/// How long a candidate gets to exit after `SIGTERM` before `SIGKILL`.
pub const TERMINATE_GRACE: Duration = Duration::from_secs(3);
/// Bounded retry for `engine.lock` once the holder is known to be gone.
pub const ENGINE_LOCK_WAIT: Duration = Duration::from_secs(5);
/// The prefix of the staged sibling bundle (`<target dir>/.Oto-update-<nonce>`); never `.app`,
/// so LaunchServices never indexes a second copy.
pub const STAGING_PREFIX: &str = ".Oto-update-";
/// The argument a restored app is launched with after a rollback: it waits for `updating.lock`
/// to clear before starting its engine.
pub const WAIT_UPDATE_RELEASE_ARG: &str = "--wait-update-release";

/// Which way an exchange of the installed app goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exchange {
    /// Staging holds the new build and the target the old one: install the new build.
    Forward,
    /// Staging holds the old build and the target the new one: put the old build back.
    Back,
}

/// The exchange itself happened but could not be made durable (`fsync` of the directory
/// failed afterwards): both files and the journal must be kept, and nothing cleaned up, until
/// recovery has decided by digest which build is where (Plan 0005, Decision 6).
#[derive(Debug)]
pub struct UncertainDurability(pub String);

impl std::fmt::Display for UncertainDurability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the exchange happened but may not be durable: {}",
            self.0
        )
    }
}

impl std::error::Error for UncertainDurability {}

/// An [`UncertainDurability`] error.
pub fn uncertain_durability(why: impl Into<String>) -> io::Error {
    io::Error::other(UncertainDurability(why.into()))
}

/// Whether `e` is an [`UncertainDurability`] error (the exchange happened).
pub fn is_uncertain_durability(e: &io::Error) -> bool {
    e.get_ref()
        .is_some_and(|inner| inner.is::<UncertainDurability>())
}

/// Everything recovery does outside the state directory.
///
/// The defaults of the newer methods are the macOS behaviour (bundle versions from
/// `Info.plist`, `renamex_np`, `proc_pidpath`); Linux overrides them with digest identity,
/// `renameat2(RENAME_EXCHANGE)` with re-verification, `/proc` identity and `pidfd` signals.
pub trait RecoveryOps {
    /// Atomically exchanges two directory entries (`renamex_np(a, b, RENAME_SWAP)`).
    fn swap(&self, a: &Path, b: &Path) -> io::Result<()>;
    /// Tells LaunchServices the bundle at `app` changed (`LSRegisterURL(app, true)`).
    fn register(&self, app: &Path);
    /// `CFBundleShortVersionString` of the bundle at `app`, `None` if missing or unreadable.
    fn bundle_version(&self, app: &Path) -> Option<String>;
    /// The executable path of a running process (`proc_pidpath`).
    fn pid_exe(&self, pid: u32) -> Option<PathBuf>;
    /// Whether the process exists.
    fn pid_alive(&self, pid: u32) -> bool;
    /// `SIGTERM`, up to `grace`, then `SIGKILL`; true once the process is gone.
    fn terminate(&self, pid: u32, grace: Duration) -> bool;
    /// Launches a new instance of the app at `target` with [`WAIT_UPDATE_RELEASE_ARG`]. `Ok`
    /// once the launch has started.
    fn launch_restored(&self, target: &Path) -> Result<(), String>;
    /// [`Self::launch_restored`] of `tx`'s old build at `tx.target_path`. Linux launches only
    /// the file proven to hold `tx.old_sha256`, through the descriptor that proved it.
    fn launch_restored_tx(&self, tx: &UpdateTx) -> Result<(), String> {
        self.launch_restored(&tx.target_path)
    }
    /// Unix seconds.
    fn now(&self) -> u64 {
        us::now_unix()
    }
    fn log(&self, msg: &str) {
        eprintln!("oto-update: {msg}");
    }

    /// Which of the transaction's builds is at `path`: `Some(tx.old_version)`,
    /// `Some(tx.new_version)`, or anything else (`None`, another version). The default reads the
    /// bundle version; Linux compares the file's SHA-256 with `tx.old_sha256`/`tx.new_sha256`.
    fn installed_version(&self, path: &Path, tx: &UpdateTx) -> Option<String> {
        let _ = tx;
        self.bundle_version(path)
    }

    /// Exchanges `tx.staging_path` and `tx.target_path`. Implementations re-verify, right
    /// before exchanging, that each side is the build `direction` expects. An `Err` for which
    /// [`is_uncertain_durability`] holds means the exchange did happen.
    fn exchange(&self, tx: &UpdateTx, direction: Exchange) -> io::Result<()> {
        let _ = direction;
        self.swap(&tx.staging_path, &tx.target_path)
    }

    /// The target already holds the old build during a rollback, but the exchange that put it
    /// there may not be durable: make it durable before the rollback is recorded as done.
    /// Called under both locks.
    fn establish_rollback_durability(&self, tx: &UpdateTx) -> io::Result<()> {
        let _ = tx;
        Ok(())
    }

    /// Whether `who` is a live process running the app installed at `target`.
    fn runs_from(&self, who: ProcId, target: &Path) -> bool {
        self.pid_exe(who.pid)
            .is_some_and(|p| p.starts_with(exe_dir(target)))
    }

    /// Stops `who` (`SIGTERM`, up to `grace`, `SIGKILL`), but only if it still is that process
    /// running the app at `target`. True once it is gone.
    fn terminate_verified(&self, who: ProcId, target: &Path, grace: Duration) -> bool {
        let _ = target;
        self.terminate(who.pid, grace)
    }
}

/// Who is recovering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecoveryMode {
    /// `oto-app` starting normally (not as an update candidate): its canonical executable path
    /// and version, so recovery can tell whether this process *is* the restored app.
    Startup { exe: PathBuf, version: String },
    /// `update-helper-<nonce> --recover-update`, `oto recover-update`, or a helper clearing a
    /// stale journal before starting a new transaction.
    Manual,
}

/// What recovery did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecoveryOutcome {
    /// No journal.
    NoTransaction,
    /// `updating.lock` is held: a live helper (or a candidate finishing its own commit) owns the
    /// transaction.
    HelperRunning,
    /// Left alone for now (a candidate still starting, `engine.lock` held by some other
    /// process, an unexpected bundle state): the journal is kept.
    Deferred(String),
    /// The transaction is resolved; carry on.
    Resolved,
    /// The old app was put back and launched. A starting `oto-app` that is not that restored
    /// app exits.
    Relaunched,
    /// The old app was put back, but launching it failed; the journal keeps
    /// `relaunch_pending` so a later recovery launches it.
    RelaunchFailed(String),
    /// The update is committed but the commit or its cleanup could not be made durable (for
    /// example a directory `fsync` failed): the `committed` journal stays, and with it (on Linux)
    /// the block on engines, until a later recovery finishes it.
    CommitPending(String),
}

impl RecoveryOutcome {
    /// Whether a normally starting `oto-app` should exit instead of starting its engine. On
    /// Linux that includes an unfinished commit: its journal still blocks every engine.
    pub fn startup_should_exit(&self) -> bool {
        matches!(self, Self::Relaunched | Self::RelaunchFailed(_))
            || (cfg!(target_os = "linux") && matches!(self, Self::CommitPending(_)))
    }
}

// ---------------------------------------------------------------------------------------------
// The two-phase commit

/// Why [`commit_two_phase`] stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommitError {
    /// Recording the commit (journal `committed`, then `tx-<nonce>-state = committed`) failed:
    /// nothing was cleaned up and the transaction stays unresolved.
    Record(String),
    /// The commit is durable, but removing the old build at the staging path durably failed:
    /// the journal stays so admission stays blocked and recovery retries the cleanup.
    Cleanup(String),
}

impl std::fmt::Display for CommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Record(e) | Self::Cleanup(e) => f.write_str(e),
        }
    }
}

/// The one commit sequence every path uses (the helper, the candidate committing on its own or
/// taking over a retained journal, and recovery). The caller holds `updating.lock`.
///
/// - **Phase A**, the commit: a fresh, fully synced atomic write of the journal in `committed`,
///   then of `tx-<nonce>-state = committed`. Both are rewritten even if they already say so: on
///   Linux a writeback error is reported once per open file description, so an earlier failed
///   directory `fsync` is never taken as settled by a bare second `fsync` that returns `Ok`.
/// - **Phase B**, ordered cleanup, only after Phase A: the old build at the staging path is
///   removed and its directory synced first ([`remove_staging_durably`]); only then is the
///   journal unlinked, last. A failure to sync the state directory after that unlink is only
///   logged: the commit and the cleanup are durable, and a journal that comes back after power
///   loss is `committed`, which recovery finishes again.
///
/// `tx-<nonce>-state` and the acks stay for the candidate.
pub fn commit_two_phase(
    paths: &UpdatePaths,
    ops: &dyn RecoveryOps,
    tx: &UpdateTx,
) -> Result<(), CommitError> {
    let mut c = tx.clone();
    c.phase = TxPhase::Committed;
    us::write_tx(paths, &c)
        .map_err(|e| CommitError::Record(format!("couldn't record the commit durably: {e}")))?;
    us::write_tx_state(paths, &tx.nonce, TxControlState::Committed)
        .map_err(|e| CommitError::Record(format!("couldn't publish the commit durably: {e}")))?;
    remove_staging_durably(&tx.staging_path).map_err(|e| {
        CommitError::Cleanup(format!(
            "couldn't remove the previous version at {} durably: {e}",
            tx.staging_path.display()
        ))
    })?;
    // A journal still on disk blocks every engine start: its unlink must succeed. Only the
    // directory sync after it is best effort (see above).
    let journal = paths.tx_journal();
    durable::check(durable::Op::Unlink, &journal)
        .and_then(|()| match fs::remove_file(&journal) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        })
        .map_err(|e| CommitError::Cleanup(format!("couldn't remove the update journal: {e}")))?;
    if let Err(e) = durable::sync_dir(journal.parent().unwrap_or(Path::new("."))) {
        ops.log(&format!(
            "the commit is durable, but removing the journal wasn't confirmed: {e}"
        ));
    }
    let _ = remove_path(&tx.helper_path);
    Ok(())
}

/// Removes the old build at `staging` and syncs its directory. If it is already gone (an
/// earlier attempt removed it but its directory `fsync` failed), the removal's durability is
/// established on a fresh writeback-error epoch instead: a probe file is created, synced and
/// unlinked in that directory, which is then synced.
///
/// On Linux the old build is a single AppImage file: anything else at `staging` (a directory
/// or a symlink) is refused with an error rather than removed recursively. On macOS it is an
/// `.app` bundle directory, removed recursively.
pub fn remove_staging_durably(staging: &Path) -> io::Result<()> {
    let dir = staging.parent().unwrap_or(Path::new("."));
    match fs::symlink_metadata(staging) {
        Ok(m) => {
            remove_staging_entry(staging, &m)?;
            durable::sync_dir(dir)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => probe_dir_durability(dir),
        Err(e) => Err(e),
    }
}

#[cfg(target_os = "linux")]
fn remove_staging_entry(staging: &Path, m: &fs::Metadata) -> io::Result<()> {
    if !m.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is not a regular file (an AppImage); refusing to remove it",
                staging.display()
            ),
        ));
    }
    fs::remove_file(staging)
}

#[cfg(not(target_os = "linux"))]
fn remove_staging_entry(staging: &Path, _m: &fs::Metadata) -> io::Result<()> {
    remove_path(staging)
}

/// Creates, syncs and unlinks a probe file in `dir`, then syncs `dir`.
pub fn probe_dir_durability(dir: &Path) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let probe = dir.join(format!(
        ".oto-sync-probe-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut o = OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let f = o.open(&probe)?;
    let synced = durable::sync_file(&f, &probe);
    drop(f);
    let removed = fs::remove_file(&probe);
    synced?;
    removed?;
    durable::sync_dir(dir)
}

// ---------------------------------------------------------------------------------------------
// engine.lock from outside the engine

/// An exclusive `flock` on `engine.lock`, as the update helper and recovery take it to keep any
/// engine from starting while they swap bundles. Unlike the engine's own lock it writes no PID
/// (the file keeps whatever the last engine left, which the engine clears on exit).
#[derive(Debug)]
pub struct EngineLockGuard {
    _file: File,
}

impl EngineLockGuard {
    /// `Ok(None)` if another process holds it.
    pub fn try_acquire(paths: &UpdatePaths) -> io::Result<Option<Self>> {
        fs::create_dir_all(&paths.dir)?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(paths.engine_lock())?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }

    /// Retries [`Self::try_acquire`] until `timeout`.
    pub fn acquire_timeout(paths: &UpdatePaths, timeout: Duration) -> io::Result<Option<Self>> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(l) = Self::try_acquire(paths)? {
                return Ok(Some(l));
            }
            if Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Whether some process holds `engine.lock` right now (shared probe, never blocks).
    pub fn is_held(paths: &UpdatePaths) -> bool {
        let Ok(file) = OpenOptions::new().read(true).open(paths.engine_lock()) else {
            return false;
        };
        match file.try_lock_shared() {
            Ok(()) => false,
            Err(TryLockError::WouldBlock) => true,
            Err(TryLockError::Error(_)) => false,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Small file helpers (all best-effort where the plan says so)

/// Removes a file, directory tree or symlink; missing is fine.
pub fn remove_path(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(m) if m.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
    }
}

fn best_effort_remove(ops: &dyn RecoveryOps, path: &Path) {
    if let Err(e) = remove_path(path) {
        ops.log(&format!("couldn't remove {}: {e}", path.display()));
    }
}

/// Deletes `tx-<nonce>-state`, `ack-<nonce>-started` and `ack-<nonce>-ready`.
pub fn remove_state_and_acks(paths: &UpdatePaths, nonce: &Nonce) {
    for p in [
        paths.tx_state(nonce),
        paths.ack_started(nonce),
        paths.ack_ready(nonce),
    ] {
        let _ = remove_path(&p);
    }
}

/// The extension of the installed app: `.app` bundles on macOS, `.AppImage` files on Linux.
pub const TARGET_EXTENSION: &str = if cfg!(target_os = "linux") {
    "AppImage"
} else {
    "app"
};

/// The journal's paths must be exactly what a helper writes: an absolute `.app` (macOS) or
/// non-symlink `.AppImage` (Linux, with both digests recorded) target, the staging sibling for
/// this nonce, and the helper copy in the state directory. Anything else is treated as a corrupt
/// journal, so a tampered journal can never point recovery at other files.
pub fn validate_tx_paths(paths: &UpdatePaths, tx: &UpdateTx) -> Result<(), String> {
    let t = &tx.target_path;
    let ext_ok = t.extension().is_some_and(|e| e == TARGET_EXTENSION);
    if !t.is_absolute() || !ext_ok || t.parent().is_none() {
        return Err(format!(
            "target {} is not an absolute .{TARGET_EXTENSION} path",
            t.display()
        ));
    }
    if cfg!(target_os = "linux") {
        if fs::symlink_metadata(t).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!("target {} is a symlink", t.display()));
        }
        let digest_ok = |d: &Option<String>| d.as_deref().is_some_and(is_sha256_hex);
        if !digest_ok(&tx.old_sha256) || !digest_ok(&tx.new_sha256) {
            return Err("the journal lacks the AppImage digests".into());
        }
    }
    let expected_staging = t
        .parent()
        .map(|d| d.join(format!("{STAGING_PREFIX}{}", tx.nonce)));
    if expected_staging.as_deref() != Some(tx.staging_path.as_path()) {
        return Err(format!(
            "staging {} is not next to the target",
            tx.staging_path.display()
        ));
    }
    if tx.helper_path != paths.update_helper(&tx.nonce) {
        return Err(format!(
            "helper {} is not in the state directory",
            tx.helper_path.display()
        ));
    }
    Ok(())
}

/// 64 lowercase hex digits.
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn exe_dir(target: &Path) -> PathBuf {
    target.join("Contents/MacOS")
}

/// `who` is another live process running the app at `target`.
pub fn pid_runs_from(ops: &dyn RecoveryOps, who: ProcId, target: &Path) -> bool {
    who.pid != 0 && who.pid != std::process::id() && ops.runs_from(who, target)
}

/// The candidate as recorded: the journal's launch record, else its started ack.
fn recorded_candidate(paths: &UpdatePaths, tx: &UpdateTx) -> Option<ProcId> {
    match tx.candidate_pid {
        Some(pid) => Some(ProcId {
            pid,
            start_ticks: tx.candidate_start_ticks,
        }),
        None => us::read_ack(paths, &tx.nonce, false).map(|a| ProcId {
            pid: a.pid,
            start_ticks: a.start_ticks,
        }),
    }
}

fn is_restored_target(mode: &RecoveryMode, tx: &UpdateTx) -> bool {
    match mode {
        RecoveryMode::Startup { exe, version } => {
            exe.starts_with(&tx.target_path) && *version == tx.old_version
        }
        RecoveryMode::Manual => false,
    }
}

/// The deadlines persisted in a `verifying` journal (derived from `started_at` if a writer left
/// them out).
fn deadlines(tx: &UpdateTx) -> (u64, u64) {
    (
        tx.stage2_deadline.unwrap_or(tx.started_at + STAGE2_SECS),
        tx.commit_deadline.unwrap_or(tx.started_at + COMMIT_SECS),
    )
}

// ---------------------------------------------------------------------------------------------
// Entry points

/// Takes `updating.lock` (without waiting: a held lock means a live helper owns the update) and
/// runs [`recover_locked`].
pub fn recover(paths: &UpdatePaths, ops: &dyn RecoveryOps, mode: &RecoveryMode) -> RecoveryOutcome {
    if !paths.tx_journal().exists() {
        return RecoveryOutcome::NoTransaction;
    }
    let lock = match UpdatingLock::try_acquire(paths) {
        Ok(Some(l)) => l,
        Ok(None) => return RecoveryOutcome::HelperRunning,
        Err(e) => return RecoveryOutcome::Deferred(format!("updating.lock: {e}")),
    };
    recover_locked(paths, &lock, ops, mode)
}

/// Dead-helper recovery, dispatched on the journal's phase. The caller holds `updating.lock`
/// (the `_lock` argument proves it) and keeps holding it until this returns.
pub fn recover_locked(
    paths: &UpdatePaths,
    _lock: &UpdatingLock,
    ops: &dyn RecoveryOps,
    mode: &RecoveryMode,
) -> RecoveryOutcome {
    let tx = match us::read_tx(paths) {
        Ok(None) => return RecoveryOutcome::NoTransaction,
        Ok(Some(tx)) => tx,
        Err(e) => return quarantine_journal(paths, ops, &e.to_string()),
    };
    if let Err(e) = validate_tx_paths(paths, &tx) {
        return quarantine_journal(paths, ops, &e);
    }
    ops.log(&format!(
        "recovering update {} in phase {:?} ({} -> {})",
        tx.nonce, tx.phase, tx.old_version, tx.new_version
    ));
    match tx.phase {
        TxPhase::Prepared => {
            // No swap happened; the old app may legitimately still be running, so engine.lock is
            // not needed.
            best_effort_remove(ops, &tx.staging_path);
            remove_state_and_acks(paths, &tx.nonce);
            let _ = us::remove_tx(paths);
            let _ = remove_path(&tx.helper_path);
            RecoveryOutcome::Resolved
        }
        TxPhase::Committed => {
            // The helper (or candidate) may have died anywhere in the two-phase commit: redo it
            // from Phase A, which also publishes `committed` to a candidate still waiting. Never
            // delete the candidate's state or acks here.
            match commit_two_phase(paths, ops, &tx) {
                Ok(()) => RecoveryOutcome::Resolved,
                Err(e) => {
                    ops.log(&format!("the commit is still unfinished: {e}"));
                    RecoveryOutcome::CommitPending(e.to_string())
                }
            }
        }
        TxPhase::RolledBack => recover_rolled_back(paths, ops, mode, tx),
        TxPhase::Swapping | TxPhase::Verifying | TxPhase::RollingBack => {
            recover_unresolved(paths, ops, mode, tx)
        }
    }
}

/// An unreadable or tampered journal: keep it aside for inspection, revoke every candidate that
/// might be waiting for a commit (they exit with no side effects; whatever bundle is installed
/// starts normally next time), and carry on.
fn quarantine_journal(paths: &UpdatePaths, ops: &dyn RecoveryOps, why: &str) -> RecoveryOutcome {
    ops.log(&format!(
        "update journal is unusable ({why}); setting it aside"
    ));
    let aside = paths
        .dir
        .join(format!("update-tx.corrupt-{}.json", ops.now()));
    if let Err(e) = fs::rename(paths.tx_journal(), &aside) {
        return RecoveryOutcome::Deferred(format!("couldn't set the journal aside: {e}"));
    }
    for nonce in state_nonces(paths) {
        if us::read_tx_state(paths, &nonce) == Some(TxControlState::Active) {
            let _ = us::write_tx_state(paths, &nonce, TxControlState::Revoked);
        }
    }
    RecoveryOutcome::Resolved
}

/// Nonces with a `tx-<nonce>-state` file.
pub fn state_nonces(paths: &UpdatePaths) -> Vec<Nonce> {
    let Ok(rd) = fs::read_dir(&paths.dir) else {
        return Vec::new();
    };
    rd.filter_map(|e| {
        let name = e.ok()?.file_name().into_string().ok()?;
        let n = name.strip_prefix("tx-")?.strip_suffix("-state")?;
        Nonce::parse(n).ok()
    })
    .collect()
}

fn recover_rolled_back(
    paths: &UpdatePaths,
    ops: &dyn RecoveryOps,
    mode: &RecoveryMode,
    tx: UpdateTx,
) -> RecoveryOutcome {
    best_effort_remove(ops, &tx.staging_path);
    remove_state_and_acks(paths, &tx.nonce);
    let finish = || {
        let _ = us::remove_tx(paths);
        let _ = remove_path(&tx.helper_path);
        RecoveryOutcome::Resolved
    };
    if is_restored_target(mode, &tx) || !tx.relaunch_pending {
        return finish();
    }
    match EngineLockGuard::try_acquire(paths) {
        Ok(None) => {
            // Someone runs an engine: only if it is the restored app is the relaunch done.
            let restored = us::read_lock_holder(paths)
                .is_some_and(|who| pid_runs_from(ops, who, &tx.target_path));
            if restored {
                finish()
            } else {
                RecoveryOutcome::Deferred(
                    "engine.lock is held by another process; the restored app still has to be \
                     launched"
                        .into(),
                )
            }
        }
        Ok(Some(engine)) => {
            drop(engine);
            relaunch(paths, ops, &tx)
        }
        Err(e) => RecoveryOutcome::Deferred(format!("engine.lock: {e}")),
    }
}

/// Launches the restored app and, once the launch started, drops the journal (keeping the
/// helper copy for the restored app's startup cleanup).
fn relaunch(paths: &UpdatePaths, ops: &dyn RecoveryOps, tx: &UpdateTx) -> RecoveryOutcome {
    match ops.launch_restored_tx(tx) {
        Ok(()) => {
            let _ = us::remove_tx(paths);
            RecoveryOutcome::Relaunched
        }
        Err(e) => {
            ops.log(&format!(
                "couldn't relaunch {}: {e}",
                tx.target_path.display()
            ));
            RecoveryOutcome::RelaunchFailed(e)
        }
    }
}

fn recover_unresolved(
    paths: &UpdatePaths,
    ops: &dyn RecoveryOps,
    mode: &RecoveryMode,
    tx: UpdateTx,
) -> RecoveryOutcome {
    let engine = match EngineLockGuard::try_acquire(paths) {
        Ok(Some(g)) => g,
        Ok(None) => match take_over_from_candidate(paths, ops, &tx) {
            Ok(g) => g,
            Err(outcome) => return outcome,
        },
        Err(e) => return RecoveryOutcome::Deferred(format!("engine.lock: {e}")),
    };
    // Both locks held from here.
    let tv = ops.installed_version(&tx.target_path, &tx);
    let sv = ops.installed_version(&tx.staging_path, &tx);
    let old = Some(tx.old_version.as_str());
    let new = Some(tx.new_version.as_str());
    match tx.phase {
        TxPhase::Swapping | TxPhase::Verifying => {
            if tv.as_deref() == old {
                // The swap never happened.
                best_effort_remove(ops, &tx.staging_path);
                remove_state_and_acks(paths, &tx.nonce);
                let _ = us::remove_tx(paths);
                let _ = remove_path(&tx.helper_path);
                return RecoveryOutcome::Resolved;
            }
            let committed = us::read_tx_state(paths, &tx.nonce) == Some(TxControlState::Committed);
            if tv.as_deref() == new
                && committed
                && (sv.as_deref() == old || !tx.staging_path.exists())
            {
                // Committed, and the candidate is gone: finish the commit. With the old build
                // already removed, this still proves that removal durable before the journal
                // goes.
                return match commit_two_phase(paths, ops, &tx) {
                    Ok(()) => {
                        remove_state_and_acks(paths, &tx.nonce);
                        RecoveryOutcome::Resolved
                    }
                    Err(e) => RecoveryOutcome::CommitPending(e.to_string()),
                };
            }
            if tv.as_deref() == new && sv.as_deref() == old {
                return roll_back(paths, ops, mode, tx, engine);
            }
            if tv.as_deref() == new && !tx.staging_path.exists() {
                // Nothing to roll back to: keep the (verified) new build and stop any
                // candidate from waiting on a commit that will never come.
                ops.log("the old app is gone; keeping the new version");
                if us::read_tx_state(paths, &tx.nonce) == Some(TxControlState::Active) {
                    let _ = us::write_tx_state(paths, &tx.nonce, TxControlState::Revoked);
                }
                remove_state_and_acks(paths, &tx.nonce);
                let _ = us::remove_tx(paths);
                let _ = remove_path(&tx.helper_path);
                return RecoveryOutcome::Resolved;
            }
            RecoveryOutcome::Deferred(format!(
                "unexpected bundle versions (target {tv:?}, staging {sv:?})"
            ))
        }
        TxPhase::RollingBack => {
            if tv.as_deref() == new && sv.as_deref() == old {
                if let Err(e) = ops.exchange(&tx, Exchange::Back) {
                    return RecoveryOutcome::Deferred(format!("couldn't swap back: {e}"));
                }
                ops.register(&tx.target_path);
            } else if tv.as_deref() == old {
                // The old build is back, but the exchange that put it there may not have been
                // durable (its directory sync failed, or we died right after it): make it so
                // before recording the rollback, deleting the staging copy or relaunching.
                if let Err(e) = ops.establish_rollback_durability(&tx) {
                    return RecoveryOutcome::Deferred(format!(
                        "couldn't make the rollback durable: {e}"
                    ));
                }
            } else {
                return RecoveryOutcome::Deferred(format!(
                    "unexpected bundle versions while rolling back (target {tv:?}, staging {sv:?})"
                ));
            }
            finish_rollback(paths, ops, mode, tx, engine)
        }
        _ => RecoveryOutcome::Deferred("not an unresolved phase".into()),
    }
}

/// `engine.lock` is held. Only a verified candidate of this transaction in `verifying` may be
/// overridden, and only once it missed its persisted deadline. `Ok` carries `engine.lock`, taken
/// after the candidate was stopped.
fn take_over_from_candidate(
    paths: &UpdatePaths,
    ops: &dyn RecoveryOps,
    tx: &UpdateTx,
) -> Result<EngineLockGuard, RecoveryOutcome> {
    let holder = us::read_lock_holder(paths);
    let cand = recorded_candidate(paths, tx);
    let verified = match (holder, cand) {
        (Some(h), Some(c)) => {
            tx.phase == TxPhase::Verifying
                && c.matches(&h)
                && pid_runs_from(ops, h, &tx.target_path)
        }
        _ => false,
    };
    let Some(who) = holder.filter(|_| verified) else {
        return Err(RecoveryOutcome::Deferred(
            "engine.lock is held by a process that is not this update's candidate".into(),
        ));
    };
    let pid = who.pid;
    if us::read_tx_state(paths, &tx.nonce) == Some(TxControlState::Committed) {
        // Committed already: leave the live candidate alone and finish the commit.
        return Err(match commit_two_phase(paths, ops, tx) {
            Ok(()) => RecoveryOutcome::Resolved,
            Err(e) => RecoveryOutcome::CommitPending(e.to_string()),
        });
    }
    let now = ops.now();
    let (stage2, commit) = deadlines(tx);
    let ready = us::read_ack(paths, &tx.nonce, true).is_some_and(|a| a.pid == pid);
    let hung = (ready && now > commit) || (!ready && now > stage2);
    if !hung {
        return Err(RecoveryOutcome::Deferred(
            "the new version is still starting".into(),
        ));
    }
    ops.log(&format!(
        "candidate {pid} missed its deadline ({}); rolling back",
        if ready { "commit" } else { "ready" }
    ));
    if let Err(e) = us::write_tx_state(paths, &tx.nonce, TxControlState::Revoked) {
        return Err(RecoveryOutcome::Deferred(format!("couldn't revoke: {e}")));
    }
    ops.terminate_verified(who, &tx.target_path, TERMINATE_GRACE);
    match EngineLockGuard::acquire_timeout(paths, ENGINE_LOCK_WAIT) {
        Ok(Some(g)) => Ok(g),
        Ok(None) => Err(RecoveryOutcome::Deferred(
            "the candidate did not release engine.lock".into(),
        )),
        Err(e) => Err(RecoveryOutcome::Deferred(format!("engine.lock: {e}"))),
    }
}

/// Rolls back a swapped transaction: revokes the candidate, stops `tx.candidate_pid` if it still
/// runs from the target, records `rolling_back`, swaps the old build back (`target` new,
/// `staging` old), records `rolled_back` with `relaunch_pending`, cleans up, releases
/// `engine.lock` and launches the restored app (unless `mode` says this process is it). The
/// caller holds `updating.lock` and passes `engine.lock`. Used by the live helper and recovery.
pub fn roll_back_locked(
    paths: &UpdatePaths,
    _lock: &UpdatingLock,
    ops: &dyn RecoveryOps,
    mode: &RecoveryMode,
    tx: UpdateTx,
    engine: EngineLockGuard,
) -> RecoveryOutcome {
    roll_back(paths, ops, mode, tx, engine)
}

/// Swaps the old build back (target is new, staging is old), under both locks.
fn roll_back(
    paths: &UpdatePaths,
    ops: &dyn RecoveryOps,
    mode: &RecoveryMode,
    mut tx: UpdateTx,
    engine: EngineLockGuard,
) -> RecoveryOutcome {
    if let Err(e) = us::write_tx_state(paths, &tx.nonce, TxControlState::Revoked) {
        return RecoveryOutcome::Deferred(format!("couldn't revoke: {e}"));
    }
    if let Some(who) = tx.candidate_pid.map(|pid| ProcId {
        pid,
        start_ticks: tx.candidate_start_ticks,
    }) && ops.pid_alive(who.pid)
        && pid_runs_from(ops, who, &tx.target_path)
    {
        ops.terminate_verified(who, &tx.target_path, TERMINATE_GRACE);
    }
    tx.phase = TxPhase::RollingBack;
    if let Err(e) = us::write_tx(paths, &tx) {
        return RecoveryOutcome::Deferred(format!("couldn't write the journal: {e}"));
    }
    if let Err(e) = ops.exchange(&tx, Exchange::Back) {
        // Either nothing moved, or the exchange happened without being durable: the journal
        // (`rolling_back`) and both files stay, and the next recovery decides by identity.
        return RecoveryOutcome::Deferred(format!("couldn't swap back: {e}"));
    }
    ops.register(&tx.target_path);
    finish_rollback(paths, ops, mode, tx, engine)
}

/// The old build is at the target: record `rolled_back`, clean up, release `engine.lock`, then
/// either carry on (this process is the restored app) or launch it.
fn finish_rollback(
    paths: &UpdatePaths,
    ops: &dyn RecoveryOps,
    mode: &RecoveryMode,
    mut tx: UpdateTx,
    engine: EngineLockGuard,
) -> RecoveryOutcome {
    tx.phase = TxPhase::RolledBack;
    tx.relaunch_pending = true;
    if let Err(e) = us::write_tx(paths, &tx) {
        return RecoveryOutcome::Deferred(format!("couldn't write the journal: {e}"));
    }
    best_effort_remove(ops, &tx.staging_path);
    remove_state_and_acks(paths, &tx.nonce);
    drop(engine);
    if is_restored_target(mode, &tx) {
        let _ = us::remove_tx(paths);
        let _ = remove_path(&tx.helper_path);
        return RecoveryOutcome::Resolved;
    }
    relaunch(paths, ops, &tx)
}

// ---------------------------------------------------------------------------------------------
// The real side effects

/// The real [`RecoveryOps`]: on macOS `renamex_np`, `LSRegisterURL`, `plutil`, `proc_pidpath`,
/// signals and `/usr/bin/open -n`; on Linux the AppImage operations of
/// [`crate::update_linux`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemOps;

#[cfg(target_os = "linux")]
impl RecoveryOps for SystemOps {
    fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
        crate::update_linux::exchange_paths(a, b)
    }
    fn register(&self, _app: &Path) {}
    fn bundle_version(&self, _app: &Path) -> Option<String> {
        None
    }
    fn pid_exe(&self, pid: u32) -> Option<PathBuf> {
        sys::pid_path(pid)
    }
    fn pid_alive(&self, pid: u32) -> bool {
        sys::pid_alive(pid)
    }
    fn terminate(&self, pid: u32, grace: Duration) -> bool {
        sys::terminate(pid, grace)
    }
    fn launch_restored(&self, target: &Path) -> Result<(), String> {
        Err(format!(
            "{} is relaunched only as a verified build (launch_restored_tx)",
            target.display()
        ))
    }
    fn launch_restored_tx(&self, tx: &UpdateTx) -> Result<(), String> {
        let target = &tx.target_path;
        let old = tx
            .old_sha256
            .as_deref()
            .ok_or("the journal lacks the old AppImage's digest")?;
        crate::update_linux::launch_verified(target, old, &[WAIT_UPDATE_RELEASE_ARG.as_ref()])
            .map(|_| ())
            .map_err(|e| format!("couldn't start {}: {e}", target.display()))
    }
    fn installed_version(&self, path: &Path, tx: &UpdateTx) -> Option<String> {
        crate::update_linux::installed_version(path, tx)
    }
    fn exchange(&self, tx: &UpdateTx, direction: Exchange) -> io::Result<()> {
        crate::update_linux::exchange_tx(tx, direction)
    }
    fn establish_rollback_durability(&self, tx: &UpdateTx) -> io::Result<()> {
        crate::update_linux::repair_rollback(tx)
    }
    fn runs_from(&self, who: ProcId, target: &Path) -> bool {
        crate::update_linux::runs_appimage(who, target)
    }
    fn terminate_verified(&self, who: ProcId, target: &Path, grace: Duration) -> bool {
        crate::update_linux::terminate_verified(who, target, grace)
    }
}

#[cfg(not(target_os = "linux"))]
impl RecoveryOps for SystemOps {
    fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
        sys::rename_swap(a, b)
    }
    fn register(&self, app: &Path) {
        sys::ls_register(app);
    }
    fn bundle_version(&self, app: &Path) -> Option<String> {
        plist_string(
            &app.join("Contents/Info.plist"),
            "CFBundleShortVersionString",
        )
    }
    fn pid_exe(&self, pid: u32) -> Option<PathBuf> {
        sys::pid_path(pid)
    }
    fn pid_alive(&self, pid: u32) -> bool {
        sys::pid_alive(pid)
    }
    fn terminate(&self, pid: u32, grace: Duration) -> bool {
        sys::terminate(pid, grace)
    }
    fn launch_restored(&self, target: &Path) -> Result<(), String> {
        let out = std::process::Command::new("/usr/bin/open")
            .arg("-n")
            .arg(target)
            .args(["--args", WAIT_UPDATE_RELEASE_ARG])
            .output()
            .map_err(|e| format!("couldn't run open: {e}"))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
        }
    }
}

/// One string value from a property list (any format), through `plutil`.
pub fn plist_string(plist: &Path, key: &str) -> Option<String> {
    let out = std::process::Command::new("/usr/bin/plutil")
        .args(["-extract", key, "raw", "-o", "-"])
        .arg(plist)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Thin FFI for the update code: atomic exchange, LaunchServices, process inspection.
pub mod sys {
    use std::io;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    #[cfg(target_os = "macos")]
    mod ffi {
        use std::ffi::{c_char, c_int, c_uint, c_void};

        pub const RENAME_SWAP: c_uint = 0x0000_0002;
        pub const PROC_PIDPATHINFO_MAXSIZE: u32 = 4096;
        pub const SIGKILL: c_int = 9;
        pub const SIGTERM: c_int = 15;
        pub const EPERM: i32 = 1;

        unsafe extern "C" {
            pub fn renamex_np(from: *const c_char, to: *const c_char, flags: c_uint) -> c_int;
            pub fn proc_pidpath(pid: c_int, buffer: *mut c_void, size: u32) -> c_int;
            pub fn kill(pid: c_int, sig: c_int) -> c_int;
        }

        pub type CFTypeRef = *const c_void;
        pub type CFURLRef = *const c_void;

        #[link(name = "CoreFoundation", kind = "framework")]
        unsafe extern "C" {
            pub fn CFURLCreateFromFileSystemRepresentation(
                allocator: CFTypeRef,
                buffer: *const u8,
                len: isize,
                is_directory: u8,
            ) -> CFURLRef;
            pub fn CFRelease(cf: CFTypeRef);
        }

        #[link(name = "CoreServices", kind = "framework")]
        unsafe extern "C" {
            pub fn LSRegisterURL(url: CFURLRef, update: u8) -> i32;
        }
    }

    #[cfg(target_os = "macos")]
    fn cpath(p: &Path) -> io::Result<std::ffi::CString> {
        use std::os::unix::ffi::OsStrExt;
        std::ffi::CString::new(p.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))
    }

    /// `renamex_np(a, b, RENAME_SWAP)` (macOS) or `renameat2(a, b, RENAME_EXCHANGE)` (Linux):
    /// both must exist; they trade places in one step. No re-verification and no directory
    /// sync: see [`super::RecoveryOps::exchange`].
    pub fn rename_swap(a: &Path, b: &Path) -> io::Result<()> {
        #[cfg(target_os = "macos")]
        {
            let (ca, cb) = (cpath(a)?, cpath(b)?);
            // SAFETY: both are valid NUL-terminated paths.
            if unsafe { ffi::renamex_np(ca.as_ptr(), cb.as_ptr(), ffi::RENAME_SWAP) } == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        }
        #[cfg(target_os = "linux")]
        {
            crate::update_linux::rename_exchange(a, b)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = (a, b);
            Err(io::Error::from(io::ErrorKind::Unsupported))
        }
    }

    /// `LSRegisterURL(app, true)`; returns the `OSStatus` (0 on success).
    pub fn ls_register(app: &Path) -> i32 {
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::ffi::OsStrExt;
            let bytes = app.as_os_str().as_bytes();
            // SAFETY: plain CoreFoundation calls; the URL is released after use.
            unsafe {
                let url = ffi::CFURLCreateFromFileSystemRepresentation(
                    std::ptr::null(),
                    bytes.as_ptr(),
                    bytes.len() as isize,
                    1,
                );
                if url.is_null() {
                    return -1;
                }
                let st = ffi::LSRegisterURL(url, 1);
                ffi::CFRelease(url);
                st
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = app;
            -1
        }
    }

    /// The executable of a running process.
    pub fn pid_path(pid: u32) -> Option<PathBuf> {
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::ffi::OsStrExt;
            let pid = i32::try_from(pid).ok()?;
            let mut buf = vec![0u8; ffi::PROC_PIDPATHINFO_MAXSIZE as usize];
            // SAFETY: the buffer is as large as we say.
            let n = unsafe {
                ffi::proc_pidpath(pid, buf.as_mut_ptr().cast(), ffi::PROC_PIDPATHINFO_MAXSIZE)
            };
            (n > 0)
                .then(|| PathBuf::from(std::ffi::OsStr::from_bytes(&buf[..n as usize]).to_owned()))
        }
        #[cfg(not(target_os = "macos"))]
        {
            std::fs::read_link(format!("/proc/{pid}/exe")).ok()
        }
    }

    /// Whether `pid` exists (ours or not).
    pub fn pid_alive(pid: u32) -> bool {
        #[cfg(target_os = "macos")]
        {
            let Ok(p) = i32::try_from(pid) else {
                return false;
            };
            if p <= 0 {
                return false;
            }
            // SAFETY: signal 0 only checks.
            let ok = unsafe { ffi::kill(p, 0) == 0 };
            ok || io::Error::last_os_error().raw_os_error() == Some(ffi::EPERM)
        }
        #[cfg(target_os = "linux")]
        {
            // A zombie has exited: only its parent's wait is missing.
            std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|s| crate::update_state::parse_stat_state(&s))
                .is_some_and(|st| st != 'Z' && st != 'X')
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Path::new(&format!("/proc/{pid}")).exists()
        }
    }

    /// Sends `sig` (`SIGTERM` = 15, `SIGKILL` = 9).
    pub fn signal(pid: u32, sig: i32) -> bool {
        #[cfg(target_os = "macos")]
        {
            let Ok(p) = i32::try_from(pid) else {
                return false;
            };
            // SAFETY: plain kill(2) on a positive pid.
            p > 0 && unsafe { ffi::kill(p, sig) == 0 }
        }
        #[cfg(target_os = "linux")]
        {
            let Ok(p) = i32::try_from(pid) else {
                return false;
            };
            // SAFETY: plain kill(2) on a positive pid.
            p > 0 && unsafe { libc::kill(p, sig) == 0 }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = (pid, sig);
            false
        }
    }

    /// `SIGTERM`, wait up to `grace`, then `SIGKILL` and wait briefly. True once gone.
    pub fn terminate(pid: u32, grace: Duration) -> bool {
        #[cfg(target_os = "macos")]
        let (term, kill) = (ffi::SIGTERM, ffi::SIGKILL);
        #[cfg(not(target_os = "macos"))]
        let (term, kill) = (15, 9);
        if !pid_alive(pid) {
            return true;
        }
        signal(pid, term);
        if wait_gone(pid, grace) {
            return true;
        }
        signal(pid, kill);
        wait_gone(pid, Duration::from_secs(2))
    }

    /// Polls until `pid` is gone or `timeout` passes.
    pub fn wait_gone(pid: u32, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if !pid_alive(pid) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::state::tests::TempDir;
    use crate::update_state::AckRecord;
    use std::cell::{Cell, RefCell};

    /// Bundles are directories holding a `version` file (on Linux, AppImage-like regular files
    /// holding the version); swaps are three renames; processes are a table.
    #[derive(Default)]
    pub(crate) struct FakeOps {
        pub now: Cell<u64>,
        pub procs: RefCell<Vec<(u32, PathBuf)>>,
        pub launched: RefCell<Vec<PathBuf>>,
        pub terminated: RefCell<Vec<u32>>,
        pub launch_fails: Cell<bool>,
        pub registered: RefCell<Vec<PathBuf>>,
        /// Releases this lock when a process is terminated (the candidate's engine.lock).
        pub on_terminate: RefCell<Option<File>>,
    }

    impl RecoveryOps for FakeOps {
        fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
            let tmp = a.with_extension("swaptmp");
            fs::rename(a, &tmp)?;
            fs::rename(b, a)?;
            fs::rename(&tmp, b)
        }
        fn register(&self, app: &Path) {
            self.registered.borrow_mut().push(app.into());
        }
        fn bundle_version(&self, app: &Path) -> Option<String> {
            fake_version(app)
        }
        fn pid_exe(&self, pid: u32) -> Option<PathBuf> {
            let procs = self.procs.borrow();
            procs
                .iter()
                .find(|(p, _)| *p == pid)
                .map(|(_, e)| e.clone())
        }
        fn pid_alive(&self, pid: u32) -> bool {
            self.procs.borrow().iter().any(|(p, _)| *p == pid)
        }
        fn terminate(&self, pid: u32, _: Duration) -> bool {
            self.procs.borrow_mut().retain(|(p, _)| *p != pid);
            self.terminated.borrow_mut().push(pid);
            self.on_terminate.borrow_mut().take();
            true
        }
        fn launch_restored(&self, target: &Path) -> Result<(), String> {
            if self.launch_fails.get() {
                return Err("no".into());
            }
            self.launched.borrow_mut().push(target.into());
            Ok(())
        }
        fn now(&self) -> u64 {
            self.now.get()
        }
        fn log(&self, _: &str) {}
    }

    pub(crate) struct World {
        pub _t: TempDir,
        pub paths: UpdatePaths,
        pub apps: PathBuf,
        pub nonce: Nonce,
        pub tx: UpdateTx,
    }

    pub(crate) fn bundle(path: &Path, version: &str) {
        if cfg!(target_os = "linux") {
            fs::write(path, version).unwrap();
        } else {
            fs::create_dir_all(path.join("Contents/MacOS")).unwrap();
            fs::write(path.join("version"), version).unwrap();
        }
    }

    /// The version a fake [`bundle`] at `path` holds.
    pub(crate) fn fake_version(path: &Path) -> Option<String> {
        if fs::symlink_metadata(path).ok()?.is_file() {
            fs::read_to_string(path).ok()
        } else {
            fs::read_to_string(path.join("version")).ok()
        }
    }

    impl World {
        pub fn new(phase: TxPhase) -> Self {
            let t = TempDir::new();
            let paths = UpdatePaths::new(t.0.join("state"));
            let apps = t.0.join("Applications");
            fs::create_dir_all(&paths.dir).unwrap();
            fs::create_dir_all(&apps).unwrap();
            let nonce = Nonce::parse("abc").unwrap();
            let target = apps.join(format!("Oto.{TARGET_EXTENSION}"));
            let tx = UpdateTx {
                nonce: nonce.clone(),
                phase,
                started_at: 1000,
                stage1_deadline: Some(1015),
                stage2_deadline: Some(1035),
                commit_deadline: Some(1050),
                staging_path: apps.join(format!("{STAGING_PREFIX}abc")),
                target_path: target,
                old_version: "1.0.0".into(),
                new_version: "1.1.0".into(),
                helper_path: paths.update_helper(&nonce),
                candidate_pid: None,
                relaunch_pending: false,
                old_sha256: Some("a".repeat(64)),
                new_sha256: Some("b".repeat(64)),
                candidate_start_ticks: None,
            };
            fs::write(&tx.helper_path, "helper").unwrap();
            us::write_tx(&paths, &tx).unwrap();
            Self {
                _t: t,
                paths,
                apps,
                nonce,
                tx,
            }
        }
        /// Target and staging holding these versions (`None`: absent).
        pub fn bundles(&self, target: Option<&str>, staging: Option<&str>) {
            if let Some(v) = target {
                bundle(&self.tx.target_path, v);
            }
            if let Some(v) = staging {
                bundle(&self.tx.staging_path, v);
            }
        }
        pub fn write(&mut self) {
            us::write_tx(&self.paths, &self.tx).unwrap();
        }
        pub fn target_version(&self) -> Option<String> {
            fake_version(&self.tx.target_path)
        }
        pub fn state(&self) -> Option<TxControlState> {
            us::read_tx_state(&self.paths, &self.nonce)
        }
        pub fn journal(&self) -> Option<UpdateTx> {
            us::read_tx(&self.paths).unwrap()
        }
        pub fn candidate_exe(&self) -> PathBuf {
            self.tx.target_path.join("Contents/MacOS/oto-app")
        }
        /// Holds engine.lock in the way a running engine does: lock plus PID in the file.
        pub fn hold_engine_lock(&self, pid: u32) -> File {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(self.paths.engine_lock())
                .unwrap();
            f.try_lock().unwrap();
            fs::write(self.paths.engine_lock(), format!("{pid}\n")).unwrap();
            f
        }
        pub fn ack(&self, pid: u32, ready: bool) {
            us::write_ack(
                &self.paths,
                &AckRecord {
                    nonce: self.nonce.clone(),
                    pid,
                    ready_at: ready.then_some(1),
                    start_ticks: None,
                },
            )
            .unwrap();
        }
    }

    fn manual(w: &World, ops: &dyn RecoveryOps) -> RecoveryOutcome {
        recover(&w.paths, ops, &RecoveryMode::Manual)
    }

    #[test]
    fn nothing_to_do_and_a_live_helper_is_left_alone() {
        let w = World::new(TxPhase::Verifying);
        let ops = FakeOps::default();
        let held = UpdatingLock::try_acquire(&w.paths).unwrap().unwrap();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::HelperRunning);
        drop(held);
        us::remove_tx(&w.paths).unwrap();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::NoTransaction);
    }

    #[test]
    fn prepared_cleans_up_without_engine_lock() {
        let w = World::new(TxPhase::Prepared);
        w.bundles(Some("1.0.0"), Some("1.1.0"));
        // The old app may still run and hold engine.lock: prepared needs no engine.lock.
        let _engine = w.hold_engine_lock(4242);
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(w.journal().is_none());
        assert!(!w.tx.staging_path.exists());
        assert!(!w.tx.helper_path.exists());
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
    }

    #[test]
    fn swapping_before_the_exchange_keeps_the_old_app() {
        let w = World::new(TxPhase::Swapping);
        w.bundles(Some("1.0.0"), Some("1.1.0"));
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
        assert!(!w.tx.staging_path.exists());
        assert!(w.journal().is_none());
        assert!(ops.launched.borrow().is_empty());
    }

    #[test]
    fn swapping_after_the_exchange_rolls_back_and_relaunches() {
        let w = World::new(TxPhase::Swapping);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
        assert!(!w.tx.staging_path.exists());
        assert_eq!(
            *ops.launched.borrow(),
            std::slice::from_ref(&w.tx.target_path)
        );
        assert_eq!(
            *ops.registered.borrow(),
            std::slice::from_ref(&w.tx.target_path)
        );
        assert!(w.journal().is_none());
        assert_eq!(w.state(), None);
        // The helper copy stays until the restored app cleans it up.
        assert!(w.tx.helper_path.exists());
    }

    #[test]
    fn a_failed_relaunch_keeps_the_obligation() {
        let w = World::new(TxPhase::Swapping);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = FakeOps::default();
        ops.launch_fails.set(true);
        assert!(matches!(
            manual(&w, &ops),
            RecoveryOutcome::RelaunchFailed(_)
        ));
        let j = w.journal().unwrap();
        assert_eq!(j.phase, TxPhase::RolledBack);
        assert!(j.relaunch_pending);
        // Next time it launches.
        ops.launch_fails.set(false);
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert!(w.journal().is_none());
    }

    #[test]
    fn verifying_committed_but_dead_candidate_finalizes() {
        let w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Committed).unwrap();
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert_eq!(w.target_version().as_deref(), Some("1.1.0"));
        assert!(!w.tx.staging_path.exists());
        assert!(w.journal().is_none());
        assert!(!w.tx.helper_path.exists());
    }

    #[test]
    fn verifying_with_a_starting_candidate_is_deferred() {
        let mut w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        w.tx.candidate_pid = Some(77);
        w.write();
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Active).unwrap();
        let _engine = w.hold_engine_lock(77);
        let ops = FakeOps::default();
        ops.procs.borrow_mut().push((77, w.candidate_exe()));
        ops.now.set(1020);
        assert!(matches!(manual(&w, &ops), RecoveryOutcome::Deferred(_)));
        // Ready and within the commit deadline: still left to self-commit.
        w.ack(77, false);
        w.ack(77, true);
        ops.now.set(1045);
        assert!(matches!(manual(&w, &ops), RecoveryOutcome::Deferred(_)));
        assert_eq!(w.state(), Some(TxControlState::Active));
        assert_eq!(w.target_version().as_deref(), Some("1.1.0"));
    }

    #[test]
    fn a_candidate_hung_before_ready_is_rolled_back() {
        let mut w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        w.tx.candidate_pid = Some(77);
        w.write();
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Active).unwrap();
        w.ack(77, false);
        let engine = w.hold_engine_lock(77);
        let ops = FakeOps::default();
        ops.procs.borrow_mut().push((77, w.candidate_exe()));
        *ops.on_terminate.borrow_mut() = Some(engine);
        ops.now.set(1036);
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(*ops.terminated.borrow(), [77]);
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
        assert!(w.journal().is_none());
    }

    #[test]
    fn a_candidate_hung_after_ready_is_rolled_back_after_the_commit_deadline() {
        let w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        // No candidate_pid recorded (helper died first): the started ack identifies it.
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Active).unwrap();
        w.ack(78, false);
        w.ack(78, true);
        let engine = w.hold_engine_lock(78);
        let ops = FakeOps::default();
        ops.procs.borrow_mut().push((78, w.candidate_exe()));
        *ops.on_terminate.borrow_mut() = Some(engine);
        ops.now.set(1051);
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(*ops.terminated.borrow(), [78]);
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
        assert!(w.journal().is_none());
    }

    #[test]
    fn a_committed_live_candidate_is_left_untouched() {
        let mut w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        w.tx.candidate_pid = Some(77);
        w.write();
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Committed).unwrap();
        let _engine = w.hold_engine_lock(77);
        let ops = FakeOps::default();
        ops.procs.borrow_mut().push((77, w.candidate_exe()));
        ops.now.set(5000);
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(ops.terminated.borrow().is_empty());
        assert!(!w.tx.staging_path.exists());
        assert!(w.journal().is_none());
        // The candidate still reads its commit.
        assert_eq!(w.state(), Some(TxControlState::Committed));
    }

    #[test]
    fn an_unverified_lock_holder_blocks_recovery() {
        let mut w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        w.tx.candidate_pid = Some(77);
        w.write();
        // Some other engine (e.g. `oto run` from elsewhere) holds engine.lock.
        let _engine = w.hold_engine_lock(90);
        let ops = FakeOps::default();
        ops.procs
            .borrow_mut()
            .push((90, PathBuf::from("/usr/local/bin/oto")));
        ops.now.set(9999);
        assert!(matches!(manual(&w, &ops), RecoveryOutcome::Deferred(_)));
        assert!(w.journal().is_some());
        // Same PID as recorded but running from elsewhere: still not verified.
        let mut w2 = World::new(TxPhase::Swapping);
        w2.tx.candidate_pid = Some(90);
        w2.write();
        let _e = w2.hold_engine_lock(90);
        assert!(matches!(manual(&w2, &ops), RecoveryOutcome::Deferred(_)));
    }

    #[test]
    fn rolling_back_before_and_after_the_exchange() {
        // Before: target still new.
        let w = World::new(TxPhase::RollingBack);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
        assert!(w.journal().is_none());
        // After: target already old, staging holds the failed build.
        let w = World::new(TxPhase::RollingBack);
        w.bundles(Some("1.0.0"), Some("1.1.0"));
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
        assert!(!w.tx.staging_path.exists());
        assert_eq!(
            *ops.launched.borrow(),
            std::slice::from_ref(&w.tx.target_path)
        );
    }

    #[test]
    fn the_restored_app_itself_continues_startup() {
        let w = World::new(TxPhase::RollingBack);
        w.bundles(Some("1.0.0"), Some("1.1.0"));
        let ops = FakeOps::default();
        let mode = RecoveryMode::Startup {
            exe: w.candidate_exe(),
            version: "1.0.0".into(),
        };
        assert_eq!(recover(&w.paths, &ops, &mode), RecoveryOutcome::Resolved);
        assert!(ops.launched.borrow().is_empty());
        assert!(w.journal().is_none());
        assert!(!w.tx.helper_path.exists());
    }

    #[test]
    fn the_new_build_at_startup_rolls_back_and_exits() {
        let w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = FakeOps::default();
        let mode = RecoveryMode::Startup {
            exe: w.candidate_exe(),
            version: "1.1.0".into(),
        };
        let out = recover(&w.paths, &ops, &mode);
        assert_eq!(out, RecoveryOutcome::Relaunched);
        assert!(out.startup_should_exit());
        assert_eq!(w.target_version().as_deref(), Some("1.0.0"));
    }

    #[test]
    fn committed_publishes_the_commit_and_keeps_candidate_files() {
        let w = World::new(TxPhase::Committed);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Active).unwrap();
        w.ack(5, true);
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert_eq!(w.state(), Some(TxControlState::Committed));
        assert!(us::read_ack(&w.paths, &w.nonce, true).is_some());
        assert!(!w.tx.staging_path.exists());
        assert!(w.journal().is_none());
        // Idempotent.
        assert_eq!(manual(&w, &ops), RecoveryOutcome::NoTransaction);
    }

    #[test]
    fn rolled_back_relaunch_rules() {
        // Not pending: just clean up.
        let w = World::new(TxPhase::RolledBack);
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(!w.tx.helper_path.exists());

        // Pending, engine.lock free: launch.
        let mut w = World::new(TxPhase::RolledBack);
        w.tx.relaunch_pending = true;
        w.write();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert!(w.tx.helper_path.exists());

        // Pending, the restored app already holds engine.lock: done.
        let mut w = World::new(TxPhase::RolledBack);
        w.tx.relaunch_pending = true;
        w.write();
        let _e = w.hold_engine_lock(55);
        ops.procs.borrow_mut().push((55, w.candidate_exe()));
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(w.journal().is_none());

        // Pending, an unrelated engine holds it: keep the obligation.
        let mut w = World::new(TxPhase::RolledBack);
        w.tx.relaunch_pending = true;
        w.write();
        let _e = w.hold_engine_lock(56);
        assert!(matches!(manual(&w, &ops), RecoveryOutcome::Deferred(_)));
        assert!(w.journal().is_some());
        assert!(w.tx.helper_path.exists());
    }

    #[test]
    fn a_corrupt_or_tampered_journal_is_set_aside_and_candidates_revoked() {
        let w = World::new(TxPhase::Verifying);
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Active).unwrap();
        fs::write(w.paths.tx_journal(), "{garbage").unwrap();
        let ops = FakeOps::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(!w.paths.tx_journal().exists());
        assert_eq!(w.state(), Some(TxControlState::Revoked));
        assert!(
            fs::read_dir(&w.paths.dir).unwrap().any(|e| e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("corrupt"))
        );

        // Valid JSON pointing at somewhere else entirely.
        let mut w = World::new(TxPhase::Prepared);
        w.tx.staging_path = PathBuf::from("/Users/someone/Documents");
        w.write();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(!w.paths.tx_journal().exists());
    }

    #[test]
    fn engine_lock_guard_excludes_engines() {
        let w = World::new(TxPhase::Prepared);
        let g = EngineLockGuard::try_acquire(&w.paths).unwrap().unwrap();
        assert!(EngineLockGuard::try_acquire(&w.paths).unwrap().is_none());
        assert!(crate::state::InstanceLock::acquire(Some(&w.paths.dir)).is_err());
        drop(g);
        assert!(EngineLockGuard::try_acquire(&w.paths).unwrap().is_some());
        let _ = w.apps;
    }

    #[test]
    fn a_commit_whose_record_cannot_be_made_durable_stays_unresolved() {
        use crate::update_state::durable::{Op, faults};
        let w = World::new(TxPhase::Committed);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Active).unwrap();
        let ops = FakeOps::default();
        // Phase A: the state directory's sync fails.
        let dir = w.paths.dir.clone();
        let g = faults::inject(move |op, p| (op == Op::DirSync && p == dir).then(faults::eio));
        let out = manual(&w, &ops);
        drop(g);
        assert!(matches!(out, RecoveryOutcome::CommitPending(ref e) if e.contains("durably")));
        assert_eq!(out.startup_should_exit(), cfg!(target_os = "linux"));
        // Nothing was cleaned up: the old build and the journal stay.
        assert!(w.tx.staging_path.exists());
        assert_eq!(w.journal().unwrap().phase, TxPhase::Committed);
        if cfg!(target_os = "linux") {
            assert!(us::update_blocked(&w.paths).is_some());
        }
        // Next time it goes through.
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(!w.tx.staging_path.exists());
        assert!(w.journal().is_none());
        assert_eq!(us::update_blocked(&w.paths), None);
        assert_eq!(w.state(), Some(TxControlState::Committed));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_staging_cleanup_refuses_anything_but_a_regular_file() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let staging = t.0.join(".oto-staging-abc");
        // A directory (with contents) is never removed recursively.
        fs::create_dir_all(staging.join("keep")).unwrap();
        fs::write(staging.join("keep/file"), "x").unwrap();
        let e = remove_staging_durably(&staging).unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{e}");
        assert!(staging.join("keep/file").exists());
        fs::remove_dir_all(&staging).unwrap();
        // Nor is a symlink (or what it points to).
        let real = t.0.join("real.AppImage");
        fs::write(&real, "x").unwrap();
        std::os::unix::fs::symlink(&real, &staging).unwrap();
        assert!(remove_staging_durably(&staging).is_err());
        assert!(real.exists() && fs::symlink_metadata(&staging).is_ok());
        fs::remove_file(&staging).unwrap();
        // A regular file is removed; once gone, a second call is fine.
        fs::write(&staging, "old build").unwrap();
        remove_staging_durably(&staging).unwrap();
        assert!(!staging.exists());
        remove_staging_durably(&staging).unwrap();
    }

    #[test]
    fn staging_cleanup_must_be_durable_before_the_journal_goes() {
        use crate::update_state::durable::{Op, faults};
        let w = World::new(TxPhase::Committed);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = FakeOps::default();
        // Phase B: the staging directory's sync fails after the old build was removed.
        let apps = w.apps.clone();
        let g = faults::inject(move |op, p| (op == Op::DirSync && p == apps).then(faults::eio));
        let out = manual(&w, &ops);
        drop(g);
        assert!(
            matches!(out, RecoveryOutcome::CommitPending(ref e) if e.contains("previous version"))
        );
        assert!(!w.tx.staging_path.exists());
        // The journal stays, so admission stays blocked (Linux) and recovery retries.
        assert_eq!(w.journal().unwrap().phase, TxPhase::Committed);
        // The retry finds the staging path gone (ENOENT) and must not trust a bare second sync:
        // it probes the folder on a fresh writeback epoch (create, sync, unlink, sync).
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let s2 = seen.clone();
        let g = faults::inject(move |op, p| {
            s2.borrow_mut().push((op, p.to_path_buf()));
            None
        });
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        drop(g);
        let seen = seen.borrow();
        let probe = seen.iter().position(|(op, p)| {
            *op == Op::FileSync
                && p.parent() == Some(w.apps.as_path())
                && p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".oto-sync-probe-")
        });
        let apps_sync = seen
            .iter()
            .rposition(|(op, p)| *op == Op::DirSync && p == &w.apps);
        let journal_gone = seen
            .iter()
            .rposition(|(op, p)| *op == Op::DirSync && p == &w.paths.dir);
        assert!(probe.is_some(), "{seen:?}");
        assert!(probe < apps_sync && apps_sync < journal_gone, "{seen:?}");
        assert!(w.journal().is_none());
        // No probe file is left behind.
        assert!(
            fs::read_dir(&w.apps).unwrap().all(|e| !e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("probe"))
        );
    }

    #[test]
    fn the_journal_unlink_must_succeed_but_its_dir_sync_is_best_effort() {
        use crate::update_state::durable::{Op, faults};
        let w = World::new(TxPhase::Committed);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = FakeOps::default();
        // The unlink fails: the commit stays pending with the journal (which blocks engines).
        let g = faults::inject(|op, _| (op == Op::Unlink).then(faults::eio));
        let out = manual(&w, &ops);
        drop(g);
        assert!(matches!(out, RecoveryOutcome::CommitPending(ref e) if e.contains("journal")));
        assert_eq!(w.journal().unwrap().phase, TxPhase::Committed);
        // The unlink works but the state directory's sync after it fails: logged, resolved.
        let (dir, unlinked) = (w.paths.dir.clone(), Cell::new(false));
        let failed = std::rc::Rc::new(Cell::new(0));
        let f2 = failed.clone();
        let g = faults::inject(move |op, p| {
            unlinked.set(unlinked.get() || op == Op::Unlink);
            let fail = unlinked.get() && op == Op::DirSync && p == dir;
            f2.set(f2.get() + u32::from(fail));
            fail.then(faults::eio)
        });
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        drop(g);
        assert_eq!(failed.get(), 1);
        assert!(w.journal().is_none());
    }

    #[test]
    fn a_committed_verifying_tx_with_staging_gone_proves_the_removal_durable() {
        use crate::update_state::durable::{Op, faults};
        let w = World::new(TxPhase::Verifying);
        w.bundles(Some("1.1.0"), None);
        us::write_tx_state(&w.paths, &w.nonce, TxControlState::Committed).unwrap();
        let ops = FakeOps::default();
        // The probe of the staging folder fails: the journal must stay.
        let apps = w.apps.clone();
        let g = faults::inject(move |op, p| (op == Op::DirSync && p == apps).then(faults::eio));
        let out = manual(&w, &ops);
        drop(g);
        assert!(matches!(out, RecoveryOutcome::CommitPending(_)), "{out:?}");
        assert!(w.journal().is_some());
        assert_eq!(w.state(), Some(TxControlState::Committed));
        // Next time it goes through.
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Resolved);
        assert!(w.journal().is_none());
        assert_eq!(w.target_version().as_deref(), Some("1.1.0"));
    }

    #[test]
    fn a_rollback_found_done_is_made_durable_first() {
        #[derive(Default)]
        struct Repairing {
            inner: FakeOps,
            repairs: Cell<u32>,
            fail: Cell<bool>,
        }
        impl RecoveryOps for Repairing {
            fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
                self.inner.swap(a, b)
            }
            fn register(&self, app: &Path) {
                self.inner.register(app)
            }
            fn bundle_version(&self, app: &Path) -> Option<String> {
                self.inner.bundle_version(app)
            }
            fn pid_exe(&self, pid: u32) -> Option<PathBuf> {
                self.inner.pid_exe(pid)
            }
            fn pid_alive(&self, pid: u32) -> bool {
                self.inner.pid_alive(pid)
            }
            fn terminate(&self, pid: u32, g: Duration) -> bool {
                self.inner.terminate(pid, g)
            }
            fn launch_restored(&self, t: &Path) -> Result<(), String> {
                self.inner.launch_restored(t)
            }
            fn log(&self, _: &str) {}
            fn establish_rollback_durability(&self, _: &UpdateTx) -> io::Result<()> {
                self.repairs.set(self.repairs.get() + 1);
                if self.fail.get() {
                    Err(io::Error::other("EIO"))
                } else {
                    Ok(())
                }
            }
        }
        // Rolling back, target already old (the reverse exchange may not be durable).
        let w = World::new(TxPhase::RollingBack);
        w.bundles(Some("1.0.0"), Some("1.1.0"));
        let ops = Repairing::default();
        ops.fail.set(true);
        assert!(matches!(manual(&w, &ops), RecoveryOutcome::Deferred(_)));
        // Nothing recorded, deleted or launched before the repair succeeds.
        assert_eq!(w.journal().unwrap().phase, TxPhase::RollingBack);
        assert!(w.tx.staging_path.exists());
        assert!(ops.inner.launched.borrow().is_empty());
        ops.fail.set(false);
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(ops.repairs.get(), 2);
        assert!(!w.tx.staging_path.exists());
        // A rollback that still has to exchange needs no repair (the exchange syncs).
        let w = World::new(TxPhase::RollingBack);
        w.bundles(Some("1.1.0"), Some("1.0.0"));
        let ops = Repairing::default();
        assert_eq!(manual(&w, &ops), RecoveryOutcome::Relaunched);
        assert_eq!(ops.repairs.get(), 0);
    }

    #[test]
    fn uncertain_durability_is_recognized() {
        let e = uncertain_durability("fsync: EIO");
        assert!(is_uncertain_durability(&e));
        assert!(e.to_string().contains("may not be durable"));
        assert!(!is_uncertain_durability(&io::Error::other("x")));
    }

    #[test]
    fn linux_journals_need_an_appimage_target_and_digests() {
        let mut w = World::new(TxPhase::Prepared);
        validate_tx_paths(&w.paths, &w.tx).unwrap();
        if cfg!(target_os = "linux") {
            w.tx.old_sha256 = None;
            assert!(validate_tx_paths(&w.paths, &w.tx).is_err());
            w.tx.old_sha256 = Some("A".repeat(64));
            assert!(validate_tx_paths(&w.paths, &w.tx).is_err());
            w.tx.old_sha256 = Some("a".repeat(64));
            let real = w.apps.join("real.AppImage");
            fs::write(&real, "x").unwrap();
            std::os::unix::fs::symlink(&real, &w.tx.target_path).unwrap();
            assert!(validate_tx_paths(&w.paths, &w.tx).is_err());
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn real_rename_swap_exchanges_directories() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let (a, b) = (t.0.join("a.app"), t.0.join(".b"));
        bundle(&a, "1");
        bundle(&b, "2");
        sys::rename_swap(&a, &b).unwrap();
        assert_eq!(fs::read_to_string(a.join("version")).unwrap(), "2");
        assert_eq!(fs::read_to_string(b.join("version")).unwrap(), "1");
        assert!(sys::rename_swap(&a, &t.0.join("missing")).is_err());
        assert!(sys::pid_alive(std::process::id()));
        let me = sys::pid_path(std::process::id()).unwrap();
        assert_eq!(me, std::env::current_exe().unwrap().canonicalize().unwrap());
    }
}
