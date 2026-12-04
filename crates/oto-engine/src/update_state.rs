//! On-disk state of an in-progress app update, shared by every Oto process of one user.
//!
//! See docs/plans/0003-app-updates.md (Decision 6). Everything lives in the same non-purgeable
//! directory as `engine.lock` and `restore-input` ([`state_dir`]):
//!
//! | File | Writer | Content |
//! |---|---|---|
//! | `updating.lock` | update helper / recovery | held (`flock`) for a whole transaction |
//! | `update-tx.json` | helper / recovery, under `updating.lock` | [`UpdateTx`] |
//! | `tx-<nonce>-state` | helper / recovery, under `updating.lock` | [`TxControlState`] |
//! | `ack-<nonce>-started` | the candidate only | [`AckRecord`] |
//! | `ack-<nonce>-ready` | the candidate only | [`AckRecord`] with `ready_at` |
//! | `update-helper-<nonce>` | the old app | the helper executable |
//!
//! [`crate::Engine::start_with`] enforces admission with these: a normal engine does not start
//! while an update holds `updating.lock` or an unresolved journal exists ([`update_blocked`]),
//! and the designated new build (the candidate, [`CandidateToken`]) starts only while its
//! `tx-<nonce>-state` is `active`, inert until committed. Both are checked before and again
//! after taking `engine.lock`.
//!
//! All writes are atomic (temp file, fsync, rename, fsync of the directory), so readers see the
//! old content or the new, and a write that returns `Ok` is durable. Every fsync error
//! (including the directory's) is returned: see [`durable`].

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// The update journal.
pub const TX_JOURNAL: &str = "update-tx.json";
/// Held exclusively for the whole of an update transaction.
pub const UPDATING_LOCK: &str = "updating.lock";
/// Held by the running engine (see [`crate::Engine`]); holds that engine's PID.
pub const ENGINE_LOCK: &str = "engine.lock";
/// The default input to put back after a crash.
pub const RESTORE_INPUT: &str = "restore-input";

/// The per-user state directory (`~/Library/Application Support/oto` on macOS), or `None` if
/// the home directory is unknown. Never a cache directory: nothing here may be purged while a
/// transaction is unresolved.
pub fn state_dir() -> Option<PathBuf> {
    crate::state::default_dir()
}

/// The paths of the update files in one state directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdatePaths {
    pub dir: PathBuf,
}

impl UpdatePaths {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }
    /// In [`state_dir`].
    pub fn default_location() -> Option<Self> {
        state_dir().map(Self::new)
    }
    pub fn updating_lock(&self) -> PathBuf {
        self.dir.join(UPDATING_LOCK)
    }
    pub fn tx_journal(&self) -> PathBuf {
        self.dir.join(TX_JOURNAL)
    }
    pub fn engine_lock(&self) -> PathBuf {
        self.dir.join(ENGINE_LOCK)
    }
    pub fn restore_input(&self) -> PathBuf {
        self.dir.join(RESTORE_INPUT)
    }
    pub fn tx_state(&self, nonce: &Nonce) -> PathBuf {
        self.dir.join(format!("tx-{}-state", nonce.0))
    }
    pub fn ack_started(&self, nonce: &Nonce) -> PathBuf {
        self.dir.join(format!("ack-{}-started", nonce.0))
    }
    pub fn ack_ready(&self, nonce: &Nonce) -> PathBuf {
        self.dir.join(format!("ack-{}-ready", nonce.0))
    }
    pub fn update_helper(&self, nonce: &Nonce) -> PathBuf {
        self.dir.join(format!("update-helper-{}", nonce.0))
    }
}

/// Where the update helper and recovery log: `~/Library/Logs/Oto/updater.log` on macOS,
/// `updater.log` in [`state_dir`] elsewhere (`$XDG_STATE_HOME/oto/updater.log`, falling back to
/// `~/.local/state/oto/updater.log`).
pub fn updater_log_path() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME")
            .filter(|h| !h.is_empty())
            .map(|h| PathBuf::from(h).join("Library/Logs/Oto/updater.log"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        state_dir().map(|d| d.join("updater.log"))
    }
}

/// A transaction id, safe to embed in file names: 1 to 64 ASCII letters, digits, `-` or `_`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Nonce(String);

impl Nonce {
    pub fn parse(s: &str) -> Result<Self, String> {
        let ok = !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        if ok {
            Ok(Self(s.to_owned()))
        } else {
            Err(format!("invalid update nonce {s:?}"))
        }
    }
    /// A fresh random nonce (128 bits from the OS, hex).
    pub fn random() -> io::Result<Self> {
        let mut b = [0u8; 16];
        File::open("/dev/urandom").and_then(|mut f| io::Read::read_exact(&mut f, &mut b))?;
        Ok(Self(b.iter().map(|x| format!("{x:02x}")).collect()))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for Nonce {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        Self::parse(&s)
    }
}

impl From<Nonce> for String {
    fn from(n: Nonce) -> String {
        n.0
    }
}

impl std::fmt::Display for Nonce {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Where an update transaction is. Written to [`UpdateTx::phase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TxPhase {
    /// Staged; the installed app is untouched.
    Prepared,
    /// The bundle swap is in progress.
    Swapping,
    /// Swapped; the new build is starting and has not committed.
    Verifying,
    /// Terminal: the new build is in place for good.
    Committed,
    /// The old build is being swapped back.
    RollingBack,
    /// Terminal: the old build is back.
    RolledBack,
}

impl TxPhase {
    /// The installed app may be mid-swap or unverified: no engine but the candidate may run.
    pub fn is_unresolved(self) -> bool {
        matches!(self, Self::Swapping | Self::Verifying | Self::RollingBack)
    }

    /// Whether a journal in this phase, still on disk, keeps normal engines from starting.
    ///
    /// On Linux a `committed` journal that is still there means the two-phase commit's cleanup
    /// (Plan 0005, Decision 6) has not finished durably: the old AppImage may still sit at the
    /// staging path and the commit itself may not be durable yet, so it blocks admission until
    /// recovery finishes and removes the journal. macOS never leaves a `committed` journal behind
    /// on failure, so there it does not block.
    pub fn blocks_admission(self) -> bool {
        self.is_unresolved() || (cfg!(target_os = "linux") && self == Self::Committed)
    }
}

/// `update-tx.json`. Times are Unix seconds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateTx {
    pub nonce: Nonce,
    pub phase: TxPhase,
    pub started_at: u64,
    #[serde(default)]
    pub stage1_deadline: Option<u64>,
    #[serde(default)]
    pub stage2_deadline: Option<u64>,
    #[serde(default)]
    pub commit_deadline: Option<u64>,
    pub target_path: PathBuf,
    pub staging_path: PathBuf,
    pub old_version: String,
    pub new_version: String,
    pub helper_path: PathBuf,
    #[serde(default)]
    pub candidate_pid: Option<u32>,
    /// After a rollback: the restored app still has to be launched.
    #[serde(default)]
    pub relaunch_pending: bool,
    /// Linux: the SHA-256 of the installed (old) AppImage. Recovery tells the old build from the
    /// new one by digest, and every exchange re-checks it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub old_sha256: Option<String>,
    /// Linux: the SHA-256 of the new AppImage (the signed manifest's `sha256`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_sha256: Option<String>,
    /// Linux: `/proc/<candidate_pid>/stat` start time (clock ticks since boot), so a reused PID
    /// is never mistaken for the candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_start_ticks: Option<u64>,
}

/// `tx-<nonce>-state`: the helper's signal to the candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxControlState {
    /// The candidate may start (inert) and acknowledge.
    Active,
    /// The update is durable: the candidate commits ([`crate::Engine::commit_candidate`]).
    Committed,
    /// Rolled back or abandoned: the candidate exits with no side effects.
    Revoked,
}

impl TxControlState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Committed => "committed",
            Self::Revoked => "revoked",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "active" => Some(Self::Active),
            "committed" => Some(Self::Committed),
            "revoked" => Some(Self::Revoked),
            _ => None,
        }
    }
}

/// `ack-<nonce>-started` (no `ready_at`) and `ack-<nonce>-ready`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AckRecord {
    pub nonce: Nonce,
    pub pid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready_at: Option<u64>,
    /// Linux: the writer's start time ([`proc_start_ticks`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_ticks: Option<u64>,
}

impl AckRecord {
    /// An ack from this process: its PID and (on Linux) start time.
    pub fn mine(nonce: Nonce, ready_at: Option<u64>) -> Self {
        let pid = std::process::id();
        Self {
            nonce,
            pid,
            ready_at,
            start_ticks: proc_start_ticks(pid),
        }
    }
}

/// A process identity that survives PID reuse: the PID plus, on Linux, its start time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcId {
    pub pid: u32,
    /// `None` where the platform has none (macOS) or a record predates it.
    pub start_ticks: Option<u64>,
}

impl ProcId {
    /// This process.
    pub fn current() -> Self {
        let pid = std::process::id();
        Self {
            pid,
            start_ticks: proc_start_ticks(pid),
        }
    }

    /// Whether `other` (a live observation) is this recorded process: same PID, and the same
    /// start time when both are known.
    pub fn matches(&self, other: &ProcId) -> bool {
        self.pid == other.pid
            && match (self.start_ticks, other.start_ticks) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            }
    }
}

/// The start time of `pid` in clock ticks since boot (field 22 of `/proc/<pid>/stat`), which
/// together with the PID identifies a process for its whole life. `None` off Linux or if the
/// process is gone.
pub fn proc_start_ticks(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        parse_stat_start_ticks(&fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// Field 22 (`starttime`) of a `/proc/<pid>/stat` line. The command name (field 2) is in
/// parentheses and may itself contain spaces and `)`, so fields are counted after the last `)`.
pub fn parse_stat_start_ticks(stat: &str) -> Option<u64> {
    let rest = &stat[stat.rfind(')')? + 1..];
    // After the comm come field 3 (state) onwards: starttime is the 20th of those.
    rest.split_ascii_whitespace().nth(19)?.parse().ok()
}

/// The state letter (field 3) of a `/proc/<pid>/stat` line (`R`, `S`, `Z`, ...).
pub fn parse_stat_state(stat: &str) -> Option<char> {
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_ascii_whitespace().next()?.chars().next()
}

/// Identifies the process as the designated new build of transaction `nonce`
/// ([`crate::EngineOptions::update_candidate`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateToken {
    pub nonce: Nonce,
}

impl CandidateToken {
    pub fn new(nonce: Nonce) -> Self {
        Self { nonce }
    }
}

/// Seconds since the Unix epoch.
pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------------------------
// updating.lock

/// An exclusive `flock` on `updating.lock`. The kernel drops it when the file closes, including
/// on a crash, so it can never go stale. The file itself is never deleted.
#[derive(Debug)]
pub struct UpdatingLock {
    _file: File,
}

impl UpdatingLock {
    /// `Ok(None)` if another process holds it.
    pub fn try_acquire(paths: &UpdatePaths) -> io::Result<Option<Self>> {
        let file = open_lock_file(&paths.updating_lock())?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }

    /// Retries [`Self::try_acquire`] until `timeout`, so a momentary probe by another process
    /// never fails an update.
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

    /// Whether some process holds `updating.lock` right now. Probes with a shared lock, so
    /// concurrent probes never block each other (only an exclusive holder makes it `true`).
    /// A lock file that cannot be opened counts as not held.
    pub fn is_held(paths: &UpdatePaths) -> bool {
        let Ok(file) = OpenOptions::new().read(true).open(paths.updating_lock()) else {
            return false;
        };
        match file.try_lock_shared() {
            Ok(()) => false,
            Err(TryLockError::WouldBlock) => true,
            Err(TryLockError::Error(_)) => false,
        }
    }
}

fn open_lock_file(path: &Path) -> io::Result<File> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut o = OpenOptions::new();
    o.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o.open(path)
}

// ---------------------------------------------------------------------------------------------
// Journal, control state, acks

/// `Ok(None)` if there is no journal. A journal that exists but does not parse is an `Err`.
pub fn read_tx(paths: &UpdatePaths) -> io::Result<Option<UpdateTx>> {
    let text = match fs::read_to_string(paths.tx_journal()) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Atomically replaces `update-tx.json`. Call only while holding [`UpdatingLock`].
pub fn write_tx(paths: &UpdatePaths, tx: &UpdateTx) -> io::Result<()> {
    let json = serde_json::to_vec_pretty(tx).map_err(io::Error::other)?;
    write_atomic(&paths.tx_journal(), &json)
}

pub fn remove_tx(paths: &UpdatePaths) -> io::Result<()> {
    remove_if_exists(&paths.tx_journal())
}

/// `None` if missing or unreadable (both mean "not active" to a candidate).
pub fn read_tx_state(paths: &UpdatePaths, nonce: &Nonce) -> Option<TxControlState> {
    TxControlState::parse(&fs::read_to_string(paths.tx_state(nonce)).ok()?)
}

/// Atomically writes `tx-<nonce>-state`. Helper or recovery only, under [`UpdatingLock`].
pub fn write_tx_state(paths: &UpdatePaths, nonce: &Nonce, s: TxControlState) -> io::Result<()> {
    write_atomic(
        &paths.tx_state(nonce),
        format!("{}\n", s.as_str()).as_bytes(),
    )
}

/// Atomically writes `ack-<nonce>-started` (`ready_at: None`) or `ack-<nonce>-ready`. The
/// candidate only.
pub fn write_ack(paths: &UpdatePaths, ack: &AckRecord) -> io::Result<()> {
    let path = if ack.ready_at.is_some() {
        paths.ack_ready(&ack.nonce)
    } else {
        paths.ack_started(&ack.nonce)
    };
    let json = serde_json::to_vec(ack).map_err(io::Error::other)?;
    write_atomic(&path, &json)
}

/// Reads `ack-<nonce>-ready` (`ready = true`) or `ack-<nonce>-started`. `None` if missing,
/// unreadable or for another nonce.
pub fn read_ack(paths: &UpdatePaths, nonce: &Nonce, ready: bool) -> Option<AckRecord> {
    let path = if ready {
        paths.ack_ready(nonce)
    } else {
        paths.ack_started(nonce)
    };
    let ack: AckRecord = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    (ack.nonce == *nonce).then_some(ack)
}

/// The PID the running engine wrote into `engine.lock`, if any. Recovery compares it with the
/// candidate's PID before touching a running app.
pub fn read_lock_holder_pid(paths: &UpdatePaths) -> Option<u32> {
    read_lock_holder(paths).map(|h| h.pid)
}

/// The process the running engine recorded in `engine.lock`: `<pid>` (macOS, and older
/// writers) or `<pid> <start_ticks>` (Linux, [`proc_start_ticks`]).
pub fn read_lock_holder(paths: &UpdatePaths) -> Option<ProcId> {
    parse_lock_holder(&fs::read_to_string(paths.engine_lock()).ok()?)
}

/// Parses an `engine.lock` record ([`read_lock_holder`]).
pub fn parse_lock_holder(text: &str) -> Option<ProcId> {
    let mut it = text.split_ascii_whitespace();
    let pid = it.next()?.parse().ok()?;
    let start_ticks = match it.next() {
        Some(t) => Some(t.parse().ok()?),
        None => None,
    };
    if it.next().is_some() {
        return None;
    }
    Some(ProcId { pid, start_ticks })
}

/// The `engine.lock` record for this process ([`read_lock_holder`]).
pub fn lock_holder_record() -> String {
    let me = ProcId::current();
    match me.start_ticks {
        Some(t) => format!("{} {t}\n", me.pid),
        None => format!("{}\n", me.pid),
    }
}

// ---------------------------------------------------------------------------------------------
// Admission

/// Why an engine may not start now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Blocked {
    /// An update holds `updating.lock`.
    UpdateRunning,
    /// `update-tx.json` is in an unresolved phase (a helper died mid-update): recovery must run.
    Unresolved(TxPhase),
    /// `update-tx.json` exists but cannot be read: recovery must look at it.
    UnreadableJournal,
}

/// Whether a normal (non-candidate) engine must not start: an update holds `updating.lock`,
/// or the journal shows an unresolved transaction ([`TxPhase::blocks_admission`]). `prepared`
/// and terminal phases do not block, except a `committed` journal left on disk on Linux.
pub fn update_blocked(paths: &UpdatePaths) -> Option<Blocked> {
    if UpdatingLock::is_held(paths) {
        return Some(Blocked::UpdateRunning);
    }
    match read_tx(paths) {
        Ok(Some(tx)) if tx.phase.blocks_admission() => Some(Blocked::Unresolved(tx.phase)),
        Ok(_) => None,
        Err(_) => Some(Blocked::UnreadableJournal),
    }
}

/// Whether the candidate `token` may start its engine: its `tx-<nonce>-state` is `active`.
/// (The commit can only follow the candidate's `ready` ack, which follows engine start.)
pub fn candidate_admitted(paths: &UpdatePaths, token: &CandidateToken) -> bool {
    read_tx_state(paths, &token.nonce) == Some(TxControlState::Active)
}

// ---------------------------------------------------------------------------------------------

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Temp file (0600) next to `file`, fsync, rename over it, fsync the directory. Every step's
/// error is returned, including opening and syncing the directory: a write that returns `Ok`
/// survives power loss, and one that returns `Err` after the rename may or may not.
pub fn write_atomic(file: &Path, content: &[u8]) -> io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = file.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let name = file.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let tmp = dir.join(format!(
        ".{name}.tmp{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let res = (|| {
        let mut o = OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp)?;
        f.write_all(content)?;
        durable::sync_file(&f, &tmp)?;
        drop(f);
        fs::rename(&tmp, file)
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res?;
    durable::sync_dir(dir)
}

/// Removes `path` (a file; missing is fine) and fsyncs its directory, so the removal is
/// durable once this returns `Ok`.
pub fn remove_durably(path: &Path) -> io::Result<()> {
    remove_if_exists(path)?;
    durable::sync_dir(path.parent().unwrap_or(Path::new(".")))
}

/// The durability primitives of the update code, with test fault hooks.
///
/// Every fsync the update transaction relies on goes through [`durable::sync_file`] and
/// [`durable::sync_dir`], and every atomic exchange of the installed app first asks
/// [`durable::check`] with [`durable::Op::Exchange`], so tests (this crate's, and `oto-app`'s
/// with the `test-hooks` feature) can make exactly one of them fail. Without the hooks
/// compiled in, these are plain `fsync` calls.
pub mod durable {
    use std::fs::File;
    use std::io;
    use std::path::Path;

    /// A step a fault hook can fail.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Op {
        /// `fsync` of a regular file.
        FileSync,
        /// `fsync` of a directory.
        DirSync,
        /// `renameat2(RENAME_EXCHANGE)` / `renamex_np(RENAME_SWAP)` of the installed app.
        Exchange,
        /// `rename` of a repair file over the installed app.
        Rename,
        /// `unlink` of the transaction journal when a commit finishes.
        Unlink,
    }

    /// `Err` if a fault hook fails `op` on `path`; always `Ok` without hooks.
    pub fn check(op: Op, path: &Path) -> io::Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            faults::check(op, path)
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            let _ = (op, path);
            Ok(())
        }
    }

    /// `fsync(file)`.
    pub fn sync_file(f: &File, path: &Path) -> io::Result<()> {
        check(Op::FileSync, path)?;
        f.sync_all()
    }

    /// Opens `dir` and `fsync`s it; both errors are returned.
    pub fn sync_dir(dir: &Path) -> io::Result<()> {
        check(Op::DirSync, dir)?;
        File::open(dir)?.sync_all()
    }

    /// `fsync` of an already open (pinned) directory `f` at `dir`.
    pub fn sync_dir_fd(f: &File, dir: &Path) -> io::Result<()> {
        check(Op::DirSync, dir)?;
        f.sync_all()
    }

    /// Per-thread fault injection for tests.
    #[cfg(any(test, feature = "test-hooks"))]
    pub mod faults {
        use super::Op;
        use std::cell::RefCell;
        use std::io;
        use std::path::Path;

        type Hook = Box<dyn FnMut(Op, &Path) -> Option<io::Error>>;

        thread_local! {
            static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
        }

        /// Removes the hook when dropped.
        #[must_use = "the hook is removed when the guard drops"]
        pub struct Guard(());

        impl Drop for Guard {
            fn drop(&mut self) {
                HOOK.with(|h| h.borrow_mut().take());
            }
        }

        /// Installs `hook` for this thread: it sees every durable step and fails it by
        /// returning `Some(error)`.
        pub fn inject(hook: impl FnMut(Op, &Path) -> Option<io::Error> + 'static) -> Guard {
            HOOK.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
            Guard(())
        }

        pub(super) fn check(op: Op, path: &Path) -> io::Result<()> {
            HOOK.with(|h| match h.borrow_mut().as_mut() {
                Some(f) => f(op, path).map_or(Ok(()), Err),
                None => Ok(()),
            })
        }

        /// An `EIO`, as a failed writeback reports it.
        pub fn eio() -> io::Error {
            io::Error::from_raw_os_error(5)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::tests::TempDir;

    pub(crate) fn sample_tx(nonce: &Nonce, phase: TxPhase) -> UpdateTx {
        UpdateTx {
            nonce: nonce.clone(),
            phase,
            started_at: 1,
            stage1_deadline: None,
            stage2_deadline: None,
            commit_deadline: None,
            target_path: "/Applications/Oto.app".into(),
            staging_path: "/Applications/.Oto-update-x".into(),
            old_version: "0.0.3".into(),
            new_version: "0.0.4".into(),
            helper_path: "/tmp/update-helper-x".into(),
            candidate_pid: None,
            relaunch_pending: false,
            old_sha256: None,
            new_sha256: None,
            candidate_start_ticks: None,
        }
    }

    #[test]
    fn nonce_rejects_path_tricks() {
        assert!(Nonce::parse("abc-123_X").is_ok());
        for bad in ["", "../x", "a/b", "a.b", "a b", &"x".repeat(65)] {
            assert!(Nonce::parse(bad).is_err(), "{bad:?}");
        }
        let r = Nonce::random().unwrap();
        assert_eq!(r.as_str().len(), 32);
        assert!(serde_json::from_str::<Nonce>("\"../evil\"").is_err());
    }

    #[test]
    fn journal_round_trips_with_snake_case_phases() {
        let t = TempDir::new();
        let p = UpdatePaths::new(&t.0);
        assert!(read_tx(&p).unwrap().is_none());
        let n = Nonce::parse("n1").unwrap();
        let tx = sample_tx(&n, TxPhase::RollingBack);
        write_tx(&p, &tx).unwrap();
        assert_eq!(read_tx(&p).unwrap(), Some(tx));
        let raw = fs::read_to_string(p.tx_journal()).unwrap();
        assert!(raw.contains("\"rolling_back\""), "{raw}");
        // Only the journal is left: no temp file.
        assert_eq!(fs::read_dir(&t.0).unwrap().count(), 1);
        // Optional fields may be absent (older writers).
        fs::write(
            p.tx_journal(),
            r#"{"nonce":"n1","phase":"prepared","started_at":5,"target_path":"/a",
                "staging_path":"/b","old_version":"1","new_version":"2","helper_path":"/h"}"#,
        )
        .unwrap();
        let tx = read_tx(&p).unwrap().unwrap();
        assert_eq!(tx.phase, TxPhase::Prepared);
        assert_eq!(tx.candidate_pid, None);
        assert!(!tx.relaunch_pending);
        remove_tx(&p).unwrap();
        remove_tx(&p).unwrap();
    }

    #[test]
    fn control_state_and_acks() {
        let t = TempDir::new();
        let p = UpdatePaths::new(&t.0);
        let n = Nonce::parse("n2").unwrap();
        assert_eq!(read_tx_state(&p, &n), None);
        for s in [
            TxControlState::Active,
            TxControlState::Committed,
            TxControlState::Revoked,
        ] {
            write_tx_state(&p, &n, s).unwrap();
            assert_eq!(read_tx_state(&p, &n), Some(s));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(p.tx_state(&n)).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let started = AckRecord {
            nonce: n.clone(),
            pid: 42,
            ready_at: None,
            start_ticks: None,
        };
        let ready = AckRecord {
            ready_at: Some(7),
            ..started.clone()
        };
        write_ack(&p, &started).unwrap();
        assert_eq!(read_ack(&p, &n, false), Some(started));
        assert_eq!(read_ack(&p, &n, true), None);
        write_ack(&p, &ready).unwrap();
        assert_eq!(read_ack(&p, &n, true), Some(ready));
        // An ack for another nonce under this name is ignored.
        let other = Nonce::parse("other").unwrap();
        fs::copy(p.ack_ready(&n), p.ack_ready(&other)).unwrap();
        assert_eq!(read_ack(&p, &other, true), None);
    }

    #[test]
    fn updating_lock_is_exclusive_and_probe_sees_it() {
        let t = TempDir::new();
        let p = UpdatePaths::new(&t.0);
        assert!(!UpdatingLock::is_held(&p));
        let held = UpdatingLock::try_acquire(&p).unwrap().expect("free");
        assert!(UpdatingLock::is_held(&p));
        assert!(UpdatingLock::try_acquire(&p).unwrap().is_none());
        let start = Instant::now();
        assert!(
            UpdatingLock::acquire_timeout(&p, Duration::from_millis(120))
                .unwrap()
                .is_none()
        );
        assert!(start.elapsed() >= Duration::from_millis(120));
        drop(held);
        assert!(!UpdatingLock::is_held(&p));
        // The file stays (never deleted).
        assert!(p.updating_lock().exists());
        assert!(UpdatingLock::try_acquire(&p).unwrap().is_some());
    }

    #[test]
    fn blocked_by_lock_or_unresolved_journal_only() {
        let t = TempDir::new();
        let p = UpdatePaths::new(&t.0);
        let n = Nonce::parse("n3").unwrap();
        assert_eq!(update_blocked(&p), None);
        for phase in [TxPhase::Prepared, TxPhase::RolledBack] {
            write_tx(&p, &sample_tx(&n, phase)).unwrap();
            assert_eq!(update_blocked(&p), None, "{phase:?}");
        }
        // A committed journal left on disk: on Linux the two-phase cleanup isn't done yet, so
        // normal engines (desktop and CLI) wait for recovery; macOS never leaves one behind.
        write_tx(&p, &sample_tx(&n, TxPhase::Committed)).unwrap();
        if cfg!(target_os = "linux") {
            assert_eq!(
                update_blocked(&p),
                Some(Blocked::Unresolved(TxPhase::Committed))
            );
        } else {
            assert_eq!(update_blocked(&p), None);
        }
        for phase in [TxPhase::Swapping, TxPhase::Verifying, TxPhase::RollingBack] {
            write_tx(&p, &sample_tx(&n, phase)).unwrap();
            assert_eq!(update_blocked(&p), Some(Blocked::Unresolved(phase)));
        }
        fs::write(p.tx_journal(), "{not json").unwrap();
        assert_eq!(update_blocked(&p), Some(Blocked::UnreadableJournal));
        remove_tx(&p).unwrap();
        let l = UpdatingLock::try_acquire(&p).unwrap().unwrap();
        assert_eq!(update_blocked(&p), Some(Blocked::UpdateRunning));
        drop(l);
        assert_eq!(update_blocked(&p), None);
    }

    #[test]
    fn every_fsync_error_of_an_atomic_write_is_returned() {
        use durable::{Op, faults};
        let t = TempDir::new();
        let p = UpdatePaths::new(&t.0);
        let n = Nonce::parse("n5").unwrap();
        let tx = sample_tx(&n, TxPhase::Verifying);

        // The directory sync fails after the rename: the write is visible but reported as
        // failed (it may not survive power loss).
        let dir = p.dir.clone();
        let g =
            faults::inject(move |op, path| (op == Op::DirSync && path == dir).then(faults::eio));
        let e = write_tx(&p, &tx).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(5));
        let e = write_tx_state(&p, &n, TxControlState::Committed).unwrap_err();
        assert_eq!(e.raw_os_error(), Some(5));
        drop(g);
        assert_eq!(read_tx(&p).unwrap(), Some(tx.clone()));
        assert_eq!(read_tx_state(&p, &n), Some(TxControlState::Committed));

        // The file sync fails: nothing is renamed and no temp file is left.
        let mut tx2 = tx.clone();
        tx2.phase = TxPhase::Committed;
        let g = faults::inject(|op, _| (op == Op::FileSync).then(faults::eio));
        assert!(write_tx(&p, &tx2).is_err());
        drop(g);
        assert_eq!(read_tx(&p).unwrap(), Some(tx));
        let names: Vec<String> = fs::read_dir(&t.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.iter().all(|n| !n.contains(".tmp")), "{names:?}");

        // A directory that can't be opened for its sync is an error too.
        assert!(durable::sync_dir(&t.0.join("missing")).is_err());

        // remove_durably syncs the directory after unlinking.
        let dir = p.dir.clone();
        let g =
            faults::inject(move |op, path| (op == Op::DirSync && path == dir).then(faults::eio));
        assert!(remove_durably(&p.tx_journal()).is_err());
        drop(g);
        assert!(!p.tx_journal().exists());
        remove_durably(&p.tx_journal()).unwrap();
    }

    #[test]
    fn process_identities_survive_pid_reuse() {
        let stat = "123 (we ird) name)) S 1 123 123 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 \
                    987654 1000 10 18446744073709551615";
        assert_eq!(parse_stat_start_ticks(stat), Some(987654));
        assert_eq!(parse_stat_state(stat), Some('S'));
        assert_eq!(parse_stat_start_ticks("garbage"), None);
        assert_eq!(
            parse_lock_holder("42\n"),
            Some(ProcId {
                pid: 42,
                start_ticks: None
            })
        );
        assert_eq!(
            parse_lock_holder("42 777\n"),
            Some(ProcId {
                pid: 42,
                start_ticks: Some(777)
            })
        );
        assert_eq!(parse_lock_holder("42 x"), None);
        assert_eq!(parse_lock_holder("42 1 2"), None);
        assert_eq!(parse_lock_holder(""), None);
        let me = ProcId::current();
        assert_eq!(me.pid, std::process::id());
        if cfg!(target_os = "linux") {
            assert!(me.start_ticks.is_some());
            assert_eq!(parse_lock_holder(&lock_holder_record()), Some(me));
        }
        let other = ProcId {
            pid: me.pid,
            start_ticks: me.start_ticks.map(|t| t + 1),
        };
        assert!(me.matches(&me));
        assert_eq!(me.matches(&other), me.start_ticks.is_none());
        // An old record without a start time still matches by PID.
        let old = ProcId {
            pid: me.pid,
            start_ticks: None,
        };
        assert!(old.matches(&me));
        // Acks and journals written without the new fields still parse.
        let ack: AckRecord = serde_json::from_str(r#"{"nonce":"a","pid":3}"#).unwrap();
        assert_eq!(ack.start_ticks, None);
        let json = serde_json::to_string(&ack).unwrap();
        assert!(!json.contains("start_ticks"), "{json}");
    }

    #[test]
    fn candidate_admitted_only_while_active() {
        let t = TempDir::new();
        let p = UpdatePaths::new(&t.0);
        let tok = CandidateToken::new(Nonce::parse("n4").unwrap());
        assert!(!candidate_admitted(&p, &tok));
        write_tx_state(&p, &tok.nonce, TxControlState::Active).unwrap();
        assert!(candidate_admitted(&p, &tok));
        write_tx_state(&p, &tok.nonce, TxControlState::Committed).unwrap();
        assert!(!candidate_admitted(&p, &tok));
        write_tx_state(&p, &tok.nonce, TxControlState::Revoked).unwrap();
        assert!(!candidate_admitted(&p, &tok));
        fs::write(p.tx_state(&tok.nonce), "garbage").unwrap();
        assert!(!candidate_admitted(&p, &tok));
    }
}
