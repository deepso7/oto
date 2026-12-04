//! Small on-disk state shared by every Oto process of one user: the single-instance lock and
//! the default input to restore after a crash.
//!
//! Lives in `~/Library/Application Support/oto/` on macOS and `$XDG_STATE_HOME/oto/` (default
//! `~/.local/state/oto/`) elsewhere. All of it is best-effort: without a usable directory the
//! engine still runs, just without crash recovery or the instance check. Nothing here is ever
//! called from an audio callback.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

const LOCK_FILE: &str = "engine.lock";
const RESTORE_FILE: &str = "restore-input";

/// The per-user state directory, or `None` if the home directory is unknown.
pub(crate) fn default_dir() -> Option<PathBuf> {
    let home = || {
        std::env::var_os("HOME")
            .filter(|h| !h.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(target_os = "macos") {
        return Some(home()?.join("Library/Application Support/oto"));
    }
    match std::env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        Some(x) => Some(PathBuf::from(x).join("oto")),
        None => Some(home()?.join(".local/state/oto")),
    }
}

/// The physical default input an engine will put back once Oto Microphone stops being the
/// default, i.e. the mic it captures from while Oto Microphone is the default. `None` when
/// there is nothing to restore.
pub(crate) fn remembered_input(dir: &Path) -> Option<String> {
    let line = read(&dir.join(RESTORE_FILE))?;
    match RestoreValue::decode(&line)? {
        // Only Linux writes tagged lines; elsewhere the line is a UID whatever it looks like.
        _ if !cfg!(target_os = "linux") => Some(line),
        v => v.name(),
    }
}

/// Held for the lifetime of an [`crate::Engine`]: an exclusive advisory lock on a file in the
/// state directory. The OS releases it when the file closes, including when the process dies,
/// so a crash never leaves a stale lock. The holder's PID is written into the file
/// ([`crate::update_state::read_lock_holder_pid`]), so update recovery can tell which process
/// holds it. The descriptor is close-on-exec (std opens every file with `O_CLOEXEC`), so a
/// spawned child (the update helper) never inherits the lock.
pub(crate) struct InstanceLock {
    file: File,
    /// Whether `Drop` clears the holder PID (a synchronous write) before closing. Only
    /// [`Self::release_within`] turns it off, when there is no time left for that write.
    truncate_on_drop: bool,
}

impl InstanceLock {
    /// `Ok(None)` when the lock file cannot be used at all (no directory, read-only home): the
    /// engine then runs unguarded rather than refusing to start. `Err` only when another engine
    /// holds the lock.
    pub fn acquire(dir: Option<&Path>) -> Result<Option<Self>, String> {
        let Some(dir) = dir else { return Ok(None) };
        if fs::create_dir_all(dir).is_err() {
            return Ok(None);
        }
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(dir.join(LOCK_FILE));
        let Ok(mut file) = file else { return Ok(None) };
        match file.try_lock() {
            Ok(()) => {
                // Best-effort: a lock without a PID still locks.
                let _ = file
                    .set_len(0)
                    .and_then(|()| file.rewind())
                    .and_then(|()| {
                        file.write_all(crate::update_state::lock_holder_record().as_bytes())
                    })
                    .and_then(|()| file.sync_data());
                Ok(Some(Self {
                    file,
                    truncate_on_drop: true,
                }))
            }
            Err(TryLockError::WouldBlock) => Err(crate::ALREADY_RUNNING.into()),
            // Locks unsupported on this filesystem: nothing to enforce with.
            Err(TryLockError::Error(_)) => Ok(None),
        }
    }
}

impl InstanceLock {
    /// Releases the lock (clearing the holder PID, as `Drop` does) waiting only until
    /// `deadline`. With no time left, or no thread to do it on, the PID write is skipped and
    /// only the descriptor is closed, which releases the lock without touching the filesystem
    /// ([`CleanupOutcome::Skipped`]). [`CleanupOutcome::TimedOut`]: the worker still owns the
    /// lock, so `engine.lock` stays held until the stalled write returns or the process exits.
    pub(crate) fn release_within(mut self, deadline: Instant) -> CleanupOutcome {
        if deadline <= Instant::now() {
            self.truncate_on_drop = false;
            return CleanupOutcome::Skipped;
        }
        /// Owns the lock until the worker takes it; dropped unrun (the spawn failed), it
        /// closes the lock without the PID write.
        struct Pending(Option<InstanceLock>);
        impl Drop for Pending {
            fn drop(&mut self) {
                if let Some(l) = &mut self.0 {
                    l.truncate_on_drop = false;
                }
            }
        }
        let mut pending = Pending(Some(self));
        run_within(deadline, move || drop(pending.0.take()))
    }

    #[cfg(all(test, unix))]
    fn raw_fd(&self) -> i32 {
        use std::os::fd::AsRawFd;
        self.file.as_raw_fd()
    }
}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        // The next holder writes its own PID; clearing ours means a stale PID is never read
        // back while the lock is free. Best-effort, before the close releases the lock. A
        // wedged shutdown (`Engine::teardown`, e.g. a stalled state filesystem) leaks the lock
        // with `mem::forget` instead, so this never runs there.
        if self.truncate_on_drop {
            let _ = self.file.set_len(0);
        }
    }
}

/// What the system's configured default input was before Oto Microphone became it, and so what
/// [`RestoreTarget::restore`] puts back.
///
/// On macOS only [`RestoreValue::Uid`] is ever used (Core Audio always has a default device, and
/// "no default" is treated as nothing to restore). On Linux it mirrors PipeWire's
/// `default.configured.audio.source` metadata: a node name, an absent key, or a JSON value with
/// extra fields (optional WirePlumber selectors) to put back byte for byte.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RestoreValue {
    /// A device UID (macOS) or `node.name` (Linux).
    Uid(String),
    /// No configured default (Linux: the metadata key is absent).
    Unset,
    /// The exact metadata JSON (Linux), kept when it holds more than `{"name": ...}`.
    RawJson(String),
}

/// Prefix of [`RestoreValue::Unset`] in `restore-input` (Linux only).
const UNSET_LINE: &str = "!unset";
/// Prefix of [`RestoreValue::RawJson`] in `restore-input` (Linux only).
const RAW_PREFIX: &str = "!raw:";

/// Marks an error from a setter whose request may have reached the audio server (a timeout
/// after submission): the change may or may not have happened. See [`indeterminate`].
pub(crate) const INDETERMINATE: &str = "indeterminate: ";

/// Wraps `e` as an [`INDETERMINATE`] error.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn indeterminate(e: impl std::fmt::Display) -> String {
    format!("{INDETERMINATE}{e}")
}

fn is_indeterminate(e: &str) -> bool {
    e.starts_with(INDETERMINATE)
}

impl RestoreValue {
    /// The `"name"` this value selects, if any.
    pub fn name(&self) -> Option<String> {
        match self {
            Self::Uid(u) => Some(u.clone()),
            Self::Unset => None,
            Self::RawJson(j) => json_name(j),
        }
    }

    /// Whether this value selects `mic`.
    fn is(&self, mic: &str) -> bool {
        self.name().as_deref() == Some(mic)
    }

    /// Decodes a `restore-input` line. Plain lines are UIDs, so a file written by any version
    /// reads back the same, and an older binary reading a new file never mistakes a prefix for
    /// a UID it knows (it fails to find a device named `!unset` and keeps the file).
    pub fn decode(line: &str) -> Option<Self> {
        let line = line.trim();
        if line.is_empty() {
            None
        } else if line == UNSET_LINE {
            Some(Self::Unset)
        } else if let Some(j) = line.strip_prefix(RAW_PREFIX) {
            Some(Self::RawJson(j.to_owned()))
        } else {
            Some(Self::Uid(line.to_owned()))
        }
    }

    /// The `restore-input` line for this value.
    pub fn encode(&self) -> String {
        match self {
            Self::Uid(u) => u.clone(),
            Self::Unset => UNSET_LINE.into(),
            Self::RawJson(j) => format!("{RAW_PREFIX}{j}"),
        }
    }

    /// PipeWire metadata JSON to a value: `{"name":"x"}` alone is [`Self::Uid`], anything with
    /// more (or unparsable) is kept raw.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn from_json(json: Option<&str>) -> Self {
        let Some(json) = json.map(str::trim).filter(|j| !j.is_empty()) else {
            return Self::Unset;
        };
        match serde_json::from_str::<serde_json::Value>(json) {
            Ok(serde_json::Value::Object(m)) if m.len() == 1 => match m.get("name") {
                Some(serde_json::Value::String(n)) if !n.is_empty() => Self::Uid(n.clone()),
                _ => Self::RawJson(json.to_owned()),
            },
            _ => Self::RawJson(json.to_owned()),
        }
    }

    /// The metadata JSON for this value (`None` clears the key).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn to_json(&self) -> Option<String> {
        match self {
            Self::Uid(u) => Some(serde_json::json!({ "name": u }).to_string()),
            Self::Unset => None,
            Self::RawJson(j) => Some(j.clone()),
        }
    }
}

/// The `"name"` member of a JSON object, if it is a non-empty string.
pub(crate) fn json_name(json: &str) -> Option<String> {
    match serde_json::from_str::<serde_json::Value>(json).ok()? {
        serde_json::Value::Object(m) => match m.get("name") {
            Some(serde_json::Value::String(n)) if !n.is_empty() => Some(n.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// The default input to put back once Oto Microphone stops being it, kept in memory and
/// mirrored to disk so it survives a crash.
///
/// The system default itself is passed in by the caller (as values or closures), which keeps
/// this logic testable without an audio server. Reading it can fail (Core Audio errors, e.g.
/// while `coreaudiod` restarts; PipeWire not reachable): a failed read never clears or changes
/// the saved target.
///
/// On Linux (`strict`) the target must be durable before the default changes: no state
/// directory, or a failed `fsync`, refuses the switch. A setter error marked
/// [`INDETERMINATE`] (the request may have been applied) never removes or rolls back what is on
/// disk: the next start, or the next default-input notification, reconciles against the
/// confirmed metadata.
pub(crate) struct RestoreTarget {
    /// UID of Oto Microphone.
    mic: String,
    file: Option<PathBuf>,
    /// Linux rules: durable writes required, `Unset` is a real value to restore.
    strict: bool,
    /// Also serialises changes of the system default made through this type.
    prev: Mutex<Option<RestoreValue>>,
}

type Current = Result<RestoreValue, String>;

impl RestoreTarget {
    /// Picks up what a previous run left behind. A leftover target is adopted only while Oto
    /// Microphone is still the default (`current`); otherwise the user moved on and it is
    /// discarded. If the default cannot be read, the leftover is adopted: [`Self::restore`]
    /// checks the default again before acting on it.
    pub fn open(dir: Option<&Path>, mic: &str, current: Current) -> Self {
        Self::open_with(dir, mic, current, cfg!(target_os = "linux"))
    }

    pub(crate) fn open_with(dir: Option<&Path>, mic: &str, current: Current, strict: bool) -> Self {
        let file = dir.map(|d| d.join(RESTORE_FILE));
        let mut prev = file.as_deref().and_then(read).and_then(|l| {
            let v = RestoreValue::decode(&l)?;
            // Only Linux writes the tagged forms; anything else is a plain UID.
            if !strict && !matches!(v, RestoreValue::Uid(_)) {
                return Some(RestoreValue::Uid(l));
            }
            Some(v)
        });
        if prev.is_some()
            && let Ok(current) = current
            && !current.is(mic)
        {
            prev = None;
            if let Some(f) = &file {
                remove(f);
            }
        }
        Self {
            mic: mic.to_owned(),
            file,
            strict,
            prev: Mutex::new(prev),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<RestoreValue>> {
        self.prev.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub fn pending(&self) -> Option<RestoreValue> {
        self.lock().clone()
    }

    /// What to remember for `current`: on macOS "no default" is nothing to restore.
    fn remembered(&self, current: RestoreValue) -> Option<RestoreValue> {
        match current {
            RestoreValue::Uid(_) => Some(current),
            _ if self.strict => Some(current),
            _ => None,
        }
    }

    /// Make Oto Microphone the default. `current` is the default right now; `set` changes it.
    /// The target is written to disk *before* the default changes, so a crash at any point
    /// leaves either nothing to undo or a record of how to undo it. If `current` could not be
    /// read, nothing changes and the error is returned.
    pub fn switch_to_oto(
        &self,
        current: Current,
        set: impl FnOnce(&RestoreValue) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut prev = self.lock();
        let current = current?;
        if current.is(&self.mic) {
            // Already the default: whatever target we hold (possibly adopted) stays valid.
            return Ok(());
        }
        if self.strict && self.file.is_none() {
            return Err(
                "no state directory to remember the previous microphone in, so Oto \
                 Microphone is not made the default"
                    .into(),
            );
        }
        let before = prev.clone();
        let target = self.remembered(current);
        let stored = self.store(target.as_ref());
        if self.strict
            && let Err(e) = stored
        {
            // Nothing was submitted: put the previous file back (best effort) and refuse.
            let _ = self.store(before.as_ref());
            return Err(format!("cannot save the previous microphone: {e}"));
        }
        *prev = target;
        if let Err(e) = set(&RestoreValue::Uid(self.mic.clone())) {
            if is_indeterminate(&e) {
                // The change may have happened: keep the record on disk and in memory.
                return Err(e);
            }
            let _ = self.store(before.as_ref());
            *prev = before;
            return Err(e);
        }
        Ok(())
    }

    /// Put the remembered default back, if Oto Microphone is still the default. Clears the
    /// target either way, except when reading the default or setting it fails (so a later
    /// attempt can retry). `set` returns only once the change is confirmed.
    pub fn restore(
        &self,
        current: impl FnOnce() -> Current,
        set: impl FnOnce(&RestoreValue) -> Result<(), String>,
    ) -> Result<(), String> {
        self.restore_inner(current, set, None).map(|_| ())
    }

    /// [`Self::restore`], but removing the file on disk waits only until `deadline`: past it
    /// (a stalled filesystem) the file is left for the next start, which discards it once the
    /// default is no longer Oto Microphone. The [`CleanupOutcome`] says whether a removal
    /// worker may still be running ([`CleanupOutcome::TimedOut`]).
    ///
    /// Without `allow_cleanup` (the engine holds no `engine.lock`) no removal worker is started
    /// at all: one that outlived the deadline could delete a newer engine's record. The file is
    /// left for the next start ([`CleanupOutcome::Skipped`]).
    pub fn restore_within(
        &self,
        deadline: Instant,
        allow_cleanup: bool,
        current: impl FnOnce() -> Current,
        set: impl FnOnce(&RestoreValue) -> Result<(), String>,
    ) -> Result<CleanupOutcome, String> {
        self.restore_inner(current, set, Some((deadline, allow_cleanup)))
    }

    fn restore_inner(
        &self,
        current: impl FnOnce() -> Current,
        set: impl FnOnce(&RestoreValue) -> Result<(), String>,
        deadline: Option<(Instant, bool)>,
    ) -> Result<CleanupOutcome, String> {
        let mut prev = self.lock();
        let Some(target) = prev.clone() else {
            return Ok(CleanupOutcome::Finished);
        };
        if current()?.is(&self.mic) {
            set(&target)?;
        }
        *prev = None;
        Ok(match (deadline, &self.file) {
            (None, _) => {
                let _ = self.store(None);
                CleanupOutcome::Finished
            }
            (Some((_, false)), Some(_)) => CleanupOutcome::Skipped,
            (Some((deadline, true)), Some(file)) => {
                let file = file.clone();
                run_within(deadline, move || {
                    if fs::remove_file(&file).is_ok() {
                        let _ = sync_dir(&file);
                    }
                })
            }
            (Some(_), None) => CleanupOutcome::Finished,
        })
    }

    /// The system default input changed. If it is no longer Oto Microphone, the user (or we)
    /// picked something else and there is nothing left to restore. If it cannot be read, the
    /// target is kept.
    pub fn default_changed(&self, current: impl FnOnce() -> Current) {
        let mut prev = self.lock();
        if prev.is_some()
            && let Ok(current) = current()
            && !current.is(&self.mic)
        {
            *prev = None;
            let _ = self.store(None);
        }
    }

    fn store(&self, v: Option<&RestoreValue>) -> std::io::Result<()> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        match v {
            Some(v) => write_atomic(file, &v.encode()),
            None => match fs::remove_file(file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => sync_dir(file),
            },
        }
    }
}

/// How the bounded removal of the restore file after a restore ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CleanupOutcome {
    /// Nothing is left running: the removal finished in time, or there was nothing to remove.
    Finished,
    /// No worker was started (no time left, or the spawn failed): the file stays on disk for
    /// the next start's cleanup under `engine.lock`.
    Skipped,
    /// A worker was started and missed the deadline; it may still remove the file later, so
    /// `engine.lock` must not be released while this process lives (a newer engine's record
    /// could be deleted).
    TimedOut,
}

/// Runs `f` on a helper thread and waits for it until `deadline`. Past the deadline it is left
/// to finish, or not, alone ([`CleanupOutcome::TimedOut`]).
fn run_within(deadline: Instant, f: impl FnOnce() + Send + 'static) -> CleanupOutcome {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return CleanupOutcome::Skipped;
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let spawned = std::thread::Builder::new()
        .name("oto-cleanup".into())
        .spawn(move || {
            f();
            let _ = tx.send(());
        });
    match spawned {
        Err(_) => CleanupOutcome::Skipped,
        // Measured again: the spawn itself must not stretch the wait past `deadline`.
        Ok(_) => match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(()) => CleanupOutcome::Finished,
            Err(_) => CleanupOutcome::TimedOut,
        },
    }
}

fn read(file: &Path) -> Option<String> {
    let s = fs::read_to_string(file).ok()?;
    let s = s.trim();
    (!s.is_empty()).then(|| s.to_owned())
}

fn remove(file: &Path) {
    let _ = fs::remove_file(file);
}

/// `fsync`s the directory holding `file`, so a rename or unlink in it is durable.
fn sync_dir(file: &Path) -> std::io::Result<()> {
    match file.parent() {
        Some(dir) => File::open(dir)?.sync_all(),
        None => Ok(()),
    }
}

/// Write to a sibling temp file, flush it to disk, rename over the target, then flush the
/// directory: readers see the old content or the new, never a partial file, and the new
/// content survives power loss once this returns `Ok`. Every step's error is returned.
fn write_atomic(file: &Path, content: &str) -> std::io::Result<()> {
    #[cfg(test)]
    if let Some(e) = tests::injected_write_error() {
        return Err(e);
    }
    if let Some(dir) = file.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    let res = (|| {
        let mut f = File::create(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_all()?;
        fs::rename(&tmp, file)?;
        sync_dir(file)
    })();
    if res.is_err() {
        remove(&tmp);
    }
    res
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    thread_local! {
        static WRITE_FAULT: Cell<Option<std::io::ErrorKind>> = const { Cell::new(None) };
    }

    /// The next `write_atomic` on this thread fails with this error (an `fsync` fault).
    fn fail_next_write(kind: std::io::ErrorKind) {
        WRITE_FAULT.with(|f| f.set(Some(kind)));
    }

    pub(super) fn injected_write_error() -> Option<std::io::Error> {
        WRITE_FAULT.with(|f| f.take()).map(std::io::Error::from)
    }

    /// A fresh directory under the system temp dir, removed on drop.
    pub(crate) struct TempDir(pub PathBuf);

    impl TempDir {
        pub fn new() -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "oto-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const MIC: &str = "dev.oto.microphone";

    /// A stand-in for the system default input.
    struct Sys(RefCell<RestoreValue>);

    fn uid(s: &str) -> RestoreValue {
        RestoreValue::Uid(s.into())
    }

    impl Sys {
        fn new(d: &str) -> Self {
            Self(RefCell::new(uid(d)))
        }
        fn with(v: RestoreValue) -> Self {
            Self(RefCell::new(v))
        }
        fn get(&self) -> Result<RestoreValue, String> {
            Ok(self.0.borrow().clone())
        }
        fn peek(&self) -> Option<String> {
            self.0.borrow().name()
        }
        fn set(&self, v: &RestoreValue) -> Result<(), String> {
            *self.0.borrow_mut() = v.clone();
            Ok(())
        }
        fn set_uid(&self, u: &str) -> Result<(), String> {
            self.set(&uid(u))
        }
    }

    fn on_disk(t: &TempDir) -> Option<String> {
        read(&t.0.join(RESTORE_FILE))
    }

    fn pending_name(r: &RestoreTarget) -> Option<String> {
        r.pending().and_then(|v| v.name())
    }

    #[test]
    fn switch_persists_and_restore_clears() {
        let t = TempDir::new();
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        assert_eq!(r.pending(), None);
        r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some(MIC));
        assert_eq!(pending_name(&r).as_deref(), Some("builtin"));
        assert_eq!(on_disk(&t).as_deref(), Some("builtin"));
        // No temp file is left next to it.
        assert_eq!(fs::read_dir(&t.0).unwrap().count(), 1);
        // Asking again changes nothing.
        r.switch_to_oto(sys.get(), |_| panic!("already default"))
            .unwrap();
        assert_eq!(on_disk(&t).as_deref(), Some("builtin"));

        r.restore(|| sys.get(), |u| sys.set(u)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some("builtin"));
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
        // A second restore (e.g. on drop) is a no-op.
        r.restore(|| sys.get(), |_| panic!("nothing to restore"))
            .unwrap();
    }

    #[test]
    fn crash_leaves_a_target_the_next_run_adopts() {
        let t = TempDir::new();
        let sys = Sys::new("usb");
        {
            let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
            r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
            // Dropped without `restore`: SIGKILL, panic=abort, power loss.
        }
        assert_eq!(on_disk(&t).as_deref(), Some("usb"));
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        // Oto Microphone is still the default, so `switch_to_oto` keeps the adopted target.
        r.switch_to_oto(sys.get(), |_| panic!("already default"))
            .unwrap();
        r.restore(|| sys.get(), |u| sys.set(u)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some("usb"));
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn leftover_target_is_dropped_if_the_user_moved_on() {
        let t = TempDir::new();
        let sys = Sys::new("usb");
        {
            let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
            r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
        }
        // After the crash the user picked another mic in System Settings.
        sys.set_uid("airpods").unwrap();
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn picking_another_default_while_running_clears_the_target() {
        let t = TempDir::new();
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
        // A notification while Oto Microphone is still the default keeps it.
        r.default_changed(|| sys.get());
        assert_eq!(on_disk(&t).as_deref(), Some("builtin"));
        sys.set_uid("airpods").unwrap();
        r.default_changed(|| sys.get());
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
        // Restoring now must not override the user's choice.
        r.restore(|| sys.get(), |_| panic!("must not set")).unwrap();
        assert_eq!(sys.peek().as_deref(), Some("airpods"));
    }

    #[test]
    fn restore_skips_setting_when_default_already_changed_but_still_clears() {
        let t = TempDir::new();
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
        sys.set_uid("airpods").unwrap();
        r.restore(|| sys.get(), |_| panic!("must not set")).unwrap();
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn failures_keep_state_consistent() {
        let t = TempDir::new();
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        // Switching fails: nothing is left to restore.
        assert!(r.switch_to_oto(sys.get(), |_| Err("nope".into())).is_err());
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
        // Restoring fails (device unplugged): the target is kept for a retry.
        r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
        assert!(r.restore(|| sys.get(), |_| Err("gone".into())).is_err());
        assert_eq!(pending_name(&r).as_deref(), Some("builtin"));
        assert_eq!(on_disk(&t).as_deref(), Some("builtin"));
    }

    #[test]
    fn works_in_memory_without_a_directory() {
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open_with(None, MIC, sys.get(), false);
        r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();
        r.restore(|| sys.get(), |u| sys.set(u)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some("builtin"));
    }

    fn query_failed() -> Result<RestoreValue, String> {
        Err("Core Audio error -1".into())
    }

    #[test]
    fn query_errors_never_erase_the_target() {
        let t = TempDir::new();
        let sys = Sys::new("usb");
        let r = RestoreTarget::open(Some(&t.0), MIC, sys.get());
        r.switch_to_oto(sys.get(), |u| sys.set(u)).unwrap();

        // default_changed: a failed read keeps it.
        r.default_changed(query_failed);
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        assert_eq!(on_disk(&t).as_deref(), Some("usb"));

        // restore: a failed read keeps it, sets nothing and reports the error.
        let e = r.restore(query_failed, |_| panic!("must not set"));
        assert!(e.is_err());
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        assert_eq!(on_disk(&t).as_deref(), Some("usb"));

        // switch_to_oto: a failed read changes nothing.
        let e = r.switch_to_oto(query_failed(), |_| panic!("must not set"));
        assert!(e.is_err());
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        drop(r);

        // open: a failed read adopts the leftover rather than discarding it.
        let r = RestoreTarget::open(Some(&t.0), MIC, query_failed());
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        assert_eq!(on_disk(&t).as_deref(), Some("usb"));
        // And a later, successful restore still puts it back.
        r.restore(|| sys.get(), |u| sys.set(u)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some("usb"));
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn switch_with_a_failed_read_leaves_nothing_to_restore() {
        let t = TempDir::new();
        let r = RestoreTarget::open(Some(&t.0), MIC, Ok(uid("builtin")));
        assert!(
            r.switch_to_oto(query_failed(), |_| panic!("must not set"))
                .is_err()
        );
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn lock_records_the_holder_pid_and_is_close_on_exec() {
        let t = TempDir::new();
        let paths = crate::update_state::UpdatePaths::new(&t.0);
        assert_eq!(crate::update_state::read_lock_holder_pid(&paths), None);
        let lock = InstanceLock::acquire(Some(&t.0)).unwrap().unwrap();
        assert_eq!(
            crate::update_state::read_lock_holder_pid(&paths),
            Some(std::process::id())
        );
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            const F_GETFD: i32 = 1;
            const FD_CLOEXEC: i32 = 1;
            let flags = unsafe { fcntl(lock.raw_fd(), F_GETFD) };
            assert!(flags >= 0);
            assert_ne!(flags & FD_CLOEXEC, 0, "engine.lock must be O_CLOEXEC");
        }
        drop(lock);
        // Released: no stale PID is left behind.
        assert_eq!(crate::update_state::read_lock_holder_pid(&paths), None);
    }

    #[test]
    fn lock_release_is_bounded_by_the_deadline() {
        use std::time::Duration;
        let t = TempDir::new();
        let paths = crate::update_state::UpdatePaths::new(&t.0);
        // In time: the holder PID is cleared and the lock released.
        let lock = InstanceLock::acquire(Some(&t.0)).unwrap().unwrap();
        assert_eq!(
            lock.release_within(Instant::now() + Duration::from_secs(5)),
            CleanupOutcome::Finished
        );
        assert_eq!(crate::update_state::read_lock_holder_pid(&paths), None);
        // Out of time: no write at all (the PID stays), but closing still releases the lock.
        let lock = InstanceLock::acquire(Some(&t.0)).unwrap().unwrap();
        let start = Instant::now();
        assert_eq!(lock.release_within(start), CleanupOutcome::Skipped);
        assert!(start.elapsed() < Duration::from_millis(500));
        assert_eq!(
            crate::update_state::read_lock_holder_pid(&paths),
            Some(std::process::id())
        );
        let again = InstanceLock::acquire(Some(&t.0)).unwrap();
        assert!(again.is_some(), "released without the truncate");
        // A fresh holder rewrites the record and normal drops still clear it.
        drop(again);
        assert_eq!(crate::update_state::read_lock_holder_pid(&paths), None);
    }

    #[test]
    fn second_instance_is_refused_until_the_first_is_gone() {
        let t = TempDir::new();
        let first = InstanceLock::acquire(Some(&t.0)).unwrap();
        assert!(first.is_some());
        let second = InstanceLock::acquire(Some(&t.0));
        assert_eq!(second.err().as_deref(), Some(crate::ALREADY_RUNNING));
        drop(first);
        assert!(InstanceLock::acquire(Some(&t.0)).unwrap().is_some());
        // No directory: nothing to lock, but not an error.
        assert!(InstanceLock::acquire(None).unwrap().is_none());
    }

    #[test]
    fn restore_lines_round_trip_and_stay_rollback_compatible() {
        for v in [
            uid("alsa_input.pci-0000_00_1f.3.analog-stereo"),
            RestoreValue::Unset,
            RestoreValue::RawJson(r#"{"name":"usb","target.object":"42"}"#.into()),
        ] {
            assert_eq!(RestoreValue::decode(&v.encode()), Some(v.clone()));
        }
        // UIDs stay plain lines, so an older binary reads them unchanged.
        assert_eq!(
            uid("BuiltInMicrophoneDevice").encode(),
            "BuiltInMicrophoneDevice"
        );
        assert_eq!(RestoreValue::decode("  \n"), None);
        // A macOS build (or an older one) reads a tagged line as an opaque UID: never adopted
        // as a real device, and never misread as one it knows.
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        fs::write(t.0.join(RESTORE_FILE), "!unset\n").unwrap();
        let r = RestoreTarget::open_with(Some(&t.0), MIC, query_failed(), false);
        assert_eq!(r.pending(), Some(uid("!unset")));
    }

    #[test]
    fn remembered_input_decodes_every_form() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let f = t.0.join(RESTORE_FILE);
        assert_eq!(remembered_input(&t.0), None);
        fs::write(&f, "alsa_input.usb\n").unwrap();
        assert_eq!(remembered_input(&t.0).as_deref(), Some("alsa_input.usb"));
        fs::write(&f, "!unset\n").unwrap();
        let unset = remembered_input(&t.0);
        fs::write(&f, "!raw:{\"name\":\"bt\",\"x\":1}\n").unwrap();
        let raw = remembered_input(&t.0);
        if cfg!(target_os = "linux") {
            assert_eq!(unset, None);
            assert_eq!(raw.as_deref(), Some("bt"));
        } else {
            assert_eq!(unset.as_deref(), Some("!unset"));
        }
    }

    #[test]
    fn metadata_json_maps_to_values() {
        assert_eq!(RestoreValue::from_json(None), RestoreValue::Unset);
        assert_eq!(RestoreValue::from_json(Some("")), RestoreValue::Unset);
        assert_eq!(
            RestoreValue::from_json(Some(r#"{"name":"usb"}"#)),
            uid("usb")
        );
        let raw = r#"{"name":"usb","target.object":"7"}"#;
        assert_eq!(
            RestoreValue::from_json(Some(raw)),
            RestoreValue::RawJson(raw.into())
        );
        assert_eq!(
            RestoreValue::RawJson(raw.into()).name().as_deref(),
            Some("usb")
        );
        assert_eq!(uid("usb").to_json().as_deref(), Some(r#"{"name":"usb"}"#));
        assert_eq!(RestoreValue::Unset.to_json(), None);
        assert_eq!(
            RestoreValue::RawJson(raw.into()).to_json().as_deref(),
            Some(raw)
        );
        // Garbage is preserved, never interpreted as a device.
        assert_eq!(
            RestoreValue::from_json(Some("nope")),
            RestoreValue::RawJson("nope".into())
        );
        assert_eq!(RestoreValue::RawJson("nope".into()).name(), None);
    }

    #[test]
    fn unset_and_raw_defaults_are_restored_exactly() {
        let raw = RestoreValue::RawJson(r#"{"name":"usb","target.object":"7"}"#.into());
        for before in [RestoreValue::Unset, raw] {
            let t = TempDir::new();
            let sys = Sys::with(before.clone());
            let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
            r.switch_to_oto(sys.get(), |v| sys.set(v)).unwrap();
            assert_eq!(sys.peek().as_deref(), Some(MIC));
            assert_eq!(r.pending(), Some(before.clone()));
            assert_eq!(on_disk(&t), Some(before.encode()));
            // A crash: the next run adopts exactly that value.
            drop(r);
            let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
            assert_eq!(r.pending(), Some(before.clone()));
            r.restore(|| sys.get(), |v| sys.set(v)).unwrap();
            assert_eq!(*sys.0.borrow(), before);
            assert_eq!(on_disk(&t), None);
        }
    }

    #[test]
    fn macos_rules_treat_no_default_as_nothing_to_restore() {
        let t = TempDir::new();
        let sys = Sys::with(RestoreValue::Unset);
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), false);
        r.switch_to_oto(sys.get(), |v| sys.set(v)).unwrap();
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn strict_switch_needs_a_durable_record() {
        // No state directory: refused before anything changes.
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open_with(None, MIC, sys.get(), true);
        assert!(
            r.switch_to_oto(sys.get(), |_| panic!("must not set"))
                .is_err()
        );
        assert_eq!(sys.peek().as_deref(), Some("builtin"));
        // A failed fsync/rename: refused, nothing left behind.
        let t = TempDir::new();
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        fail_next_write(std::io::ErrorKind::Other);
        let e = r
            .switch_to_oto(sys.get(), |_| panic!("must not set"))
            .unwrap_err();
        assert!(e.contains("cannot save"), "{e}");
        assert_eq!(r.pending(), None);
        assert_eq!(on_disk(&t), None);
        assert_eq!(sys.peek().as_deref(), Some("builtin"));
        // macOS rules keep the old best-effort behaviour.
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), false);
        fail_next_write(std::io::ErrorKind::Other);
        r.switch_to_oto(sys.get(), |v| sys.set(v)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some(MIC));
    }

    #[test]
    fn a_failed_strict_write_keeps_an_adopted_record() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        fs::write(t.0.join(RESTORE_FILE), "usb\n").unwrap();
        // Adopted (Oto is the default), then the user picks a mic and Oto again.
        let sys = Sys::new(MIC);
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        sys.set_uid("builtin").unwrap();
        fail_next_write(std::io::ErrorKind::Other);
        assert!(
            r.switch_to_oto(sys.get(), |_| panic!("must not set"))
                .is_err()
        );
        assert_eq!(pending_name(&r).as_deref(), Some("usb"));
        assert_eq!(on_disk(&t).as_deref(), Some("usb"));
    }

    #[test]
    fn indeterminate_switch_keeps_the_record() {
        let t = TempDir::new();
        let sys = Sys::new("builtin");
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        let e = r
            .switch_to_oto(sys.get(), |_| Err(indeterminate("timed out")))
            .unwrap_err();
        assert!(e.starts_with(INDETERMINATE));
        assert_eq!(pending_name(&r).as_deref(), Some("builtin"));
        assert_eq!(on_disk(&t).as_deref(), Some("builtin"));
        // The request did land after all: the next start adopts and restores it.
        sys.set_uid(MIC).unwrap();
        drop(r);
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        r.restore(|| sys.get(), |v| sys.set(v)).unwrap();
        assert_eq!(sys.peek().as_deref(), Some("builtin"));
        assert_eq!(on_disk(&t), None);
        // Or it did not: the next start sees the default unchanged and drops the record.
        let t = TempDir::new();
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        r.switch_to_oto(sys.get(), |_| Err(indeterminate("timed out")))
            .unwrap_err();
        drop(r);
        let _ = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn unconfirmed_restore_keeps_the_record() {
        let t = TempDir::new();
        let sys = Sys::with(RestoreValue::Unset);
        let r = RestoreTarget::open_with(Some(&t.0), MIC, sys.get(), true);
        r.switch_to_oto(sys.get(), |v| sys.set(v)).unwrap();
        for e in [indeterminate("not confirmed"), "not submitted".to_string()] {
            assert!(r.restore(|| sys.get(), |_| Err(e.clone())).is_err());
            assert_eq!(r.pending(), Some(RestoreValue::Unset));
            assert_eq!(on_disk(&t).as_deref(), Some("!unset"));
        }
        r.restore(|| sys.get(), |v| sys.set(v)).unwrap();
        assert_eq!(*sys.0.borrow(), RestoreValue::Unset);
        assert_eq!(on_disk(&t), None);
    }

    #[test]
    fn cleanup_waits_only_until_the_deadline() {
        use std::time::Duration;
        // Already expired: never started, returns at once.
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r2 = ran.clone();
        assert_eq!(
            run_within(Instant::now(), move || r2.store(true, Relaxed)),
            CleanupOutcome::Skipped
        );
        // A stalled filesystem: stops waiting at the deadline.
        let start = Instant::now();
        let budget = Duration::from_millis(40);
        assert_eq!(
            run_within(start + budget, || std::thread::sleep(Duration::from_secs(
                2
            ))),
            CleanupOutcome::TimedOut
        );
        let took = start.elapsed();
        assert!(
            took >= budget && took < budget + Duration::from_millis(500),
            "{took:?}"
        );
        // The normal case: done, and waited for.
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let file = t.0.join(RESTORE_FILE);
        fs::write(&file, "x").unwrap();
        let f2 = file.clone();
        assert_eq!(
            run_within(Instant::now() + Duration::from_secs(5), move || {
                fs::remove_file(&f2).unwrap()
            }),
            CleanupOutcome::Finished
        );
        assert!(!file.exists());
        assert!(!ran.load(Relaxed));
    }
}
