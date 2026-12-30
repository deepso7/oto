//! Pass-1 `tear-host` model-based test for `oto-engine`'s Linux update & crash-recovery
//! state machine (`update_recovery`, `update_state`, `update_linux`).
//!
//! Runs real SHA-256 AppImage files, real `PinnedDir` + `renameat2(RENAME_EXCHANGE)`,
//! real `flock` (`updating.lock` and `engine.lock`), real `.Oto-restore-<nonce>` rollback
//! repair, and real `durable::faults` injection inside each trial's `ctx.data_dir`, paired
//! with a deterministic virtual clock and virtual process table.
//!
//! `--plant-bug` enables `unlink-journal-on-cleanup-fail`, simulating a buggy two-phase
//! commit that removes `update-tx.json` even when durable staging cleanup fails.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use oto_engine::update_linux::{self, APPIMAGE_MODE};
use oto_engine::update_recovery::{
    self as rec, COMMIT_SECS, CommitError, EngineLockGuard, Exchange, RecoveryMode, RecoveryOps,
    RecoveryOutcome, STAGE1_SECS, STAGE2_SECS, STAGING_PREFIX,
};
use oto_engine::update_state::{
    self as us, AckRecord, Blocked, Nonce, ProcId, TxControlState, TxPhase, UpdatePaths, UpdateTx,
    UpdatingLock, durable,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tear_host::{Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World, expect_eq};

/// Planted bug gated on `ctx.bug` (never touches `crates/`).
const BUG: &str = "unlink-journal-on-cleanup-fail";

/// Fixed virtual epoch start for deterministic trials.
const INITIAL_TIME: u64 = 1_700_000_000;

/// Virtual PID base, well above Linux's max PID (4_194_304) so it never equals our PID.
const VIRTUAL_PID_BASE: u32 = 900_000_000;

/// Fault to inject via `oto_engine::update_state::durable::faults` for one action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaultKind {
    None,
    AppsDirSync,
    StateDirSync,
    SecondStateDirSync,
    FileSync,
    Exchange,
    Rename,
    Unlink,
}

/// Which `RecoveryMode` to pass to `update_recovery::recover`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecMode {
    Manual,
    StartupOld,
    StartupNew,
}

/// Actions offered by the model test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    Prepare,
    SwapForward {
        fault: FaultKind,
    },
    EnterVerifying {
        record_pid: bool,
    },
    CandidateAckStarted,
    CandidateAckReady,
    CandidateExit,
    AdvanceClock {
        secs: u64,
    },
    ToggleUpdatingLock,
    Commit {
        fault: FaultKind,
    },
    Recover {
        mode: RecMode,
        fault: FaultKind,
        launch_fails: bool,
    },
    CorruptJournal,
}

/// Normalized recovery outcome (free of host temp-directory paths for deterministic `--twice`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeKind {
    NoTransaction,
    HelperRunning,
    Deferred,
    Resolved,
    Relaunched,
    RelaunchFailed,
    CommitPendingRecord,
    CommitPendingCleanup,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Reply {
    Prepared {
        nonce: String,
        old_version: String,
        new_version: String,
    },
    Swapped {
        ok: bool,
        uncertain_durability: bool,
    },
    EnteredVerifying {
        pid: u32,
        record_pid: bool,
    },
    Acked {
        ready: bool,
    },
    CandidateExited,
    ClockAdvanced {
        offset_secs: u64,
    },
    UpdatingLockToggled {
        held: bool,
    },
    Committed {
        outcome: CommitReply,
    },
    Recovered {
        outcome: OutcomeKind,
        startup_should_exit: bool,
        launched_delta: u64,
        clean_should_converge: bool,
    },
    Corrupted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitReply {
    Ok,
    RecordErr,
    CleanupErr,
}

/// Read-only snapshot at quiet (deterministic, no temp paths).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SimSnapshot {
    pub clock_offset_secs: u64,
    pub target_version: Option<String>,
    pub staging_exists: bool,
    pub journal_phase: Option<String>,
    pub journal_corrupt: bool,
    pub tx_state: Option<String>,
    pub updating_lock_held: bool,
    pub engine_lock_held: bool,
    pub candidate_alive: bool,
    pub update_blocked: Option<String>,
    pub launched_restored_count: u64,
}

/// Virtual candidate process holding `engine.lock`.
struct CandidateProc {
    who: ProcId,
    target: PathBuf,
    tx_nonce: Nonce,
    _engine_lock: File,
}

/// Deterministic `RecoveryOps` using real Linux AppImage file operations (`update_linux`)
/// paired with a virtual clock and virtual process table.
struct SimOps {
    now: Arc<AtomicU64>,
    candidate: Arc<Mutex<Option<CandidateProc>>>,
    launch_fails: Arc<AtomicBool>,
    launched_count: Arc<AtomicU64>,
    terminated_pids: Arc<Mutex<Vec<u32>>>,
}

impl SimOps {
    fn new(
        now: Arc<AtomicU64>,
        candidate: Arc<Mutex<Option<CandidateProc>>>,
        launch_fails: Arc<AtomicBool>,
        launched_count: Arc<AtomicU64>,
        terminated_pids: Arc<Mutex<Vec<u32>>>,
    ) -> Self {
        Self {
            now,
            candidate,
            launch_fails,
            launched_count,
            terminated_pids,
        }
    }
}

impl RecoveryOps for SimOps {
    fn swap(&self, a: &Path, b: &Path) -> io::Result<()> {
        update_linux::exchange_paths(a, b)
    }

    fn register(&self, _app: &Path) {}

    fn bundle_version(&self, _app: &Path) -> Option<String> {
        None
    }

    fn pid_exe(&self, _pid: u32) -> Option<PathBuf> {
        None
    }

    fn pid_alive(&self, pid: u32) -> bool {
        self.candidate
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|c| c.who.pid == pid)
    }

    fn terminate(&self, pid: u32, _grace: Duration) -> bool {
        let mut slot = self.candidate.lock().unwrap();
        if slot.as_ref().is_some_and(|c| c.who.pid == pid) {
            // Dropping CandidateProc drops its `engine.lock` File immediately.
            slot.take();
            self.terminated_pids.lock().unwrap().push(pid);
        }
        true
    }

    fn launch_restored(&self, _target: &Path) -> Result<(), String> {
        Err("linux relaunch must go through launch_restored_tx".into())
    }

    fn launch_restored_tx(&self, tx: &UpdateTx) -> Result<(), String> {
        if self.launch_fails.load(Ordering::Relaxed) {
            return Err("simulated launch failure".into());
        }
        let old = tx.old_sha256.as_deref().ok_or("journal lacks old_sha256")?;
        let (_f, digest) = update_linux::verified_digest(&tx.target_path)
            .map_err(|e| format!("target unreadable: {e}"))?;
        if digest != old {
            return Err(format!(
                "relaunch refused: target digest {digest} != expected old {old}"
            ));
        }
        self.launched_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn now(&self) -> u64 {
        self.now.load(Ordering::Relaxed)
    }

    fn log(&self, _msg: &str) {}

    fn installed_version(&self, path: &Path, tx: &UpdateTx) -> Option<String> {
        update_linux::installed_version(path, tx)
    }

    fn exchange(&self, tx: &UpdateTx, direction: Exchange) -> io::Result<()> {
        update_linux::exchange_tx(tx, direction)
    }

    fn establish_rollback_durability(&self, tx: &UpdateTx) -> io::Result<()> {
        update_linux::repair_rollback(tx)
    }

    fn runs_from(&self, who: ProcId, target: &Path) -> bool {
        self.candidate
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|c| c.who.matches(&who) && c.target == target)
    }

    fn terminate_verified(&self, who: ProcId, target: &Path, grace: Duration) -> bool {
        self.runs_from(who, target) && self.terminate(who.pid, grace)
    }
}

/// Metadata tracked for the active/most-recent update transaction.
#[derive(Clone, Debug)]
struct TrackedTx {
    nonce: Nonce,
    old_version: String,
    new_version: String,
    old_sha256: String,
    new_sha256: String,
    staging_path: PathBuf,
    /// True once commit Phase A (both `journal = committed` and `tx-state = committed`)
    /// has completed durably and cleanup was allowed to delete `staging_path`.
    phase_a_durable: bool,
    /// True once this transaction's journal was corrupted via `CorruptJournal`.
    corrupted: bool,
}

/// One trial's live environment.
pub struct SimApp {
    trial_dir: PathBuf,
    apps_dir: PathBuf,
    paths: UpdatePaths,
    target_path: PathBuf,
    bug_enabled: bool,
    now: Arc<AtomicU64>,
    candidate: Arc<Mutex<Option<CandidateProc>>>,
    launch_fails: Arc<AtomicBool>,
    launched_count: Arc<AtomicU64>,
    terminated_pids: Arc<Mutex<Vec<u32>>>,
    updating_lock: Option<UpdatingLock>,
    tx_seq: u32,
    next_pid: u32,
    installed_version: String,
    installed_sha256: String,
    known_builds: BTreeMap<String, String>,
    active_tx: Option<TrackedTx>,
}

impl Drop for SimApp {
    fn drop(&mut self) {
        self.updating_lock.take();
        self.candidate.lock().unwrap().take();
        let _ = fs::remove_dir_all(&self.trial_dir);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn put_appimage(path: &Path, bytes: &[u8]) -> io::Result<()> {
    fs::write(path, bytes)?;
    fs::set_permissions(path, fs::Permissions::from_mode(APPIMAGE_MODE))
}

fn hold_engine_lock(paths: &UpdatePaths, who: ProcId) -> io::Result<File> {
    fs::create_dir_all(&paths.dir)?;
    let mut f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(paths.engine_lock())?;
    f.try_lock()
        .map_err(|e| io::Error::other(format!("engine.lock unavailable: {e:?}")))?;
    f.set_len(0)?;
    f.rewind()?;
    match who.start_ticks {
        Some(t) => writeln!(f, "{} {t}", who.pid)?,
        None => writeln!(f, "{}", who.pid)?,
    }
    f.flush()?;
    Ok(f)
}

fn install_fault(
    fault: FaultKind,
    apps_dir: &Path,
    state_dir: &Path,
) -> Option<durable::faults::Guard> {
    if fault == FaultKind::None {
        return None;
    }
    let apps = apps_dir.to_path_buf();
    let state = state_dir.to_path_buf();
    let mut state_syncs = 0u32;
    Some(durable::faults::inject(move |op, path| {
        let hit = match fault {
            FaultKind::None => false,
            FaultKind::AppsDirSync => op == durable::Op::DirSync && path == apps,
            FaultKind::StateDirSync => op == durable::Op::DirSync && path == state,
            FaultKind::SecondStateDirSync => {
                if op == durable::Op::DirSync && path == state {
                    state_syncs += 1;
                    state_syncs == 2
                } else {
                    false
                }
            }
            FaultKind::FileSync => op == durable::Op::FileSync,
            FaultKind::Exchange => op == durable::Op::Exchange,
            FaultKind::Rename => op == durable::Op::Rename,
            FaultKind::Unlink => op == durable::Op::Unlink,
        };
        hit.then(durable::faults::eio)
    }))
}

fn host_err(msg: impl std::fmt::Display) -> Failure {
    Failure::assert("host-io", msg.to_string())
}

impl SimApp {
    fn open(ctx: &HostCtx) -> Result<Self, Failure> {
        let base = if ctx.data_dir.is_empty() {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            std::env::temp_dir().join(format!(
                "oto-tear-ur-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ))
        } else {
            PathBuf::from(&ctx.data_dir).join("trial")
        };
        let _ = fs::remove_dir_all(&base);
        let apps_dir = base.join("apps");
        let state_dir = base.join("state");
        fs::create_dir_all(&apps_dir).map_err(host_err)?;
        fs::create_dir_all(&state_dir).map_err(host_err)?;
        // `PinnedDir::of` requires owner-only writability (`mode & 0o022 == 0`).
        fs::set_permissions(&apps_dir, fs::Permissions::from_mode(0o700)).map_err(host_err)?;
        fs::set_permissions(&state_dir, fs::Permissions::from_mode(0o700)).map_err(host_err)?;

        let target_path = apps_dir.join("Oto.AppImage");
        let v0 = "1.0.0".to_owned();
        let v0_bytes = b"oto-appimage-build-1.0.0\n";
        let v0_sha = sha256_hex(v0_bytes);
        put_appimage(&target_path, v0_bytes).map_err(host_err)?;

        let mut known_builds = BTreeMap::new();
        known_builds.insert(v0_sha.clone(), v0.clone());

        Ok(Self {
            trial_dir: base,
            apps_dir,
            paths: UpdatePaths::new(state_dir),
            target_path,
            bug_enabled: ctx.bug.as_deref() == Some(BUG),
            now: Arc::new(AtomicU64::new(INITIAL_TIME)),
            candidate: Arc::new(Mutex::new(None)),
            launch_fails: Arc::new(AtomicBool::new(false)),
            launched_count: Arc::new(AtomicU64::new(0)),
            terminated_pids: Arc::new(Mutex::new(Vec::new())),
            updating_lock: None,
            tx_seq: 0,
            next_pid: 0,
            installed_version: v0,
            installed_sha256: v0_sha,
            known_builds,
            active_tx: None,
        })
    }

    fn ops(&self) -> SimOps {
        SimOps::new(
            Arc::clone(&self.now),
            Arc::clone(&self.candidate),
            Arc::clone(&self.launch_fails),
            Arc::clone(&self.launched_count),
            Arc::clone(&self.terminated_pids),
        )
    }

    fn target_sha(&self) -> Option<String> {
        update_linux::verified_digest(&self.target_path)
            .ok()
            .map(|(_, d)| d)
    }

    fn target_version(&self) -> Option<String> {
        let sha = self.target_sha()?;
        self.known_builds.get(&sha).cloned()
    }

    fn read_journal(&self) -> Result<Option<UpdateTx>, ()> {
        us::read_tx(&self.paths).map_err(|_| ())
    }

    fn has_candidate(&self) -> bool {
        self.candidate.lock().unwrap().is_some()
    }

    fn candidate_for_nonce(&self, nonce: &Nonce) -> bool {
        self.candidate
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|c| c.tx_nonce == *nonce)
    }

    fn snapshot(&self) -> SimSnapshot {
        let (journal_phase, journal_corrupt, tx_state) = match us::read_tx(&self.paths) {
            Ok(Some(tx)) => {
                let st = us::read_tx_state(&self.paths, &tx.nonce).map(|s| s.as_str().to_owned());
                (Some(format!("{:?}", tx.phase)), false, st)
            }
            Ok(None) => {
                let st = self
                    .active_tx
                    .as_ref()
                    .and_then(|t| us::read_tx_state(&self.paths, &t.nonce))
                    .map(|s| s.as_str().to_owned());
                (None, false, st)
            }
            Err(_) => (None, true, None),
        };
        let staging_exists = self
            .active_tx
            .as_ref()
            .is_some_and(|t| t.staging_path.exists());
        let update_blocked = us::update_blocked(&self.paths).map(|b| format!("{b:?}"));
        SimSnapshot {
            clock_offset_secs: self.now.load(Ordering::Relaxed) - INITIAL_TIME,
            target_version: self.target_version(),
            staging_exists,
            journal_phase,
            journal_corrupt,
            tx_state,
            updating_lock_held: self.updating_lock.is_some(),
            engine_lock_held: EngineLockGuard::is_held(&self.paths),
            candidate_alive: self.has_candidate(),
            update_blocked,
            launched_restored_count: self.launched_count.load(Ordering::Relaxed),
        }
    }

    fn can_clean_recover_converge(&self) -> bool {
        if self.updating_lock.is_some() {
            return false;
        }
        let journal = match us::read_tx(&self.paths) {
            Ok(None) => return true,
            Err(_) => return true, // quarantine_journal does not require engine.lock
            Ok(Some(tx)) => tx,
        };
        match journal.phase {
            TxPhase::Prepared | TxPhase::Committed => true,
            TxPhase::RolledBack => {
                // If an unrelated engine holds engine.lock, relaunch defers; our candidate
                // runs from target_path so `pid_runs_from` is true and resolves.
                true
            }
            TxPhase::Swapping | TxPhase::RollingBack => !EngineLockGuard::is_held(&self.paths),
            TxPhase::Verifying => {
                if !EngineLockGuard::is_held(&self.paths) {
                    return true;
                }
                let Some(cand) = self
                    .candidate
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|c| (c.who, c.tx_nonce.clone()))
                else {
                    return false;
                };
                if cand.1 != journal.nonce {
                    return false;
                }
                // Check whether candidate is recorded in journal or ack-started.
                let recorded = journal
                    .candidate_pid
                    .map(|pid| ProcId {
                        pid,
                        start_ticks: journal.candidate_start_ticks,
                    })
                    .or_else(|| {
                        us::read_ack(&self.paths, &journal.nonce, false).map(|a| ProcId {
                            pid: a.pid,
                            start_ticks: a.start_ticks,
                        })
                    });
                let Some(rec_id) = recorded else {
                    return false;
                };
                if !rec_id.matches(&cand.0) {
                    return false;
                }
                if us::read_tx_state(&self.paths, &journal.nonce) == Some(TxControlState::Committed)
                {
                    return true;
                }
                let now = self.now.load(Ordering::Relaxed);
                let stage2 = journal
                    .stage2_deadline
                    .unwrap_or(journal.started_at + STAGE2_SECS);
                let commit = journal
                    .commit_deadline
                    .unwrap_or(journal.started_at + COMMIT_SECS);
                let ready = us::read_ack(&self.paths, &journal.nonce, true)
                    .is_some_and(|a| a.pid == cand.0.pid);
                (ready && now > commit) || (!ready && now > stage2)
            }
        }
    }

    fn apply(&mut self, action: Action) -> Result<Reply, Failure> {
        match action {
            Action::Prepare => {
                let cur_sha = self
                    .target_sha()
                    .ok_or_else(|| Failure::assert("prepare-target", "target unreadable"))?;
                let old_ver = self
                    .known_builds
                    .get(&cur_sha)
                    .cloned()
                    .unwrap_or_else(|| self.installed_version.clone());

                self.tx_seq += 1;
                let nonce = Nonce::parse(&format!("tx{}", self.tx_seq)).map_err(host_err)?;
                let new_ver = format!("1.{}.0", self.tx_seq);
                let new_bytes = format!("oto-appimage-build-{new_ver}\n").into_bytes();
                let new_sha = sha256_hex(&new_bytes);
                self.known_builds.insert(new_sha.clone(), new_ver.clone());

                let staging_path = self.apps_dir.join(format!("{STAGING_PREFIX}{nonce}"));
                let helper_path = self.paths.update_helper(&nonce);
                put_appimage(&staging_path, &new_bytes).map_err(host_err)?;
                fs::write(&helper_path, b"fake-helper").map_err(host_err)?;

                let now = self.now.load(Ordering::Relaxed);
                let tx = UpdateTx {
                    nonce: nonce.clone(),
                    phase: TxPhase::Prepared,
                    started_at: now,
                    stage1_deadline: Some(now + STAGE1_SECS),
                    stage2_deadline: Some(now + STAGE2_SECS),
                    commit_deadline: Some(now + COMMIT_SECS),
                    target_path: self.target_path.clone(),
                    staging_path: staging_path.clone(),
                    old_version: old_ver.clone(),
                    new_version: new_ver.clone(),
                    helper_path,
                    candidate_pid: None,
                    relaunch_pending: false,
                    old_sha256: Some(cur_sha.clone()),
                    new_sha256: Some(new_sha.clone()),
                    candidate_start_ticks: None,
                };
                us::write_tx_state(&self.paths, &nonce, TxControlState::Active)
                    .map_err(host_err)?;
                us::write_tx(&self.paths, &tx).map_err(host_err)?;

                self.active_tx = Some(TrackedTx {
                    nonce: nonce.clone(),
                    old_version: old_ver.clone(),
                    new_version: new_ver.clone(),
                    old_sha256: cur_sha,
                    new_sha256: new_sha,
                    staging_path,
                    phase_a_durable: false,
                    corrupted: false,
                });

                Ok(Reply::Prepared {
                    nonce: nonce.as_str().to_owned(),
                    old_version: old_ver,
                    new_version: new_ver,
                })
            }

            Action::SwapForward { fault } => {
                let mut tx = us::read_tx(&self.paths)
                    .map_err(host_err)?
                    .ok_or_else(|| Failure::assert("swap-no-tx", "no journal to swap"))?;
                let _guard = install_fault(fault, &self.apps_dir, &self.paths.dir);
                tx.phase = TxPhase::Swapping;
                if let Err(_e) = us::write_tx(&self.paths, &tx) {
                    return Ok(Reply::Swapped {
                        ok: false,
                        uncertain_durability: false,
                    });
                }
                match update_linux::exchange_tx(&tx, Exchange::Forward) {
                    Ok(()) => Ok(Reply::Swapped {
                        ok: true,
                        uncertain_durability: false,
                    }),
                    Err(e) => Ok(Reply::Swapped {
                        ok: false,
                        uncertain_durability: rec::is_uncertain_durability(&e),
                    }),
                }
            }

            Action::EnterVerifying { record_pid } => {
                let mut tx = us::read_tx(&self.paths)
                    .map_err(host_err)?
                    .ok_or_else(|| Failure::assert("verify-no-tx", "no journal to verify"))?;
                self.next_pid += 1;
                let pid = VIRTUAL_PID_BASE + self.next_pid;
                let start_ticks = 50_000 + u64::from(self.next_pid);
                let who = ProcId {
                    pid,
                    start_ticks: Some(start_ticks),
                };
                let lock = hold_engine_lock(&self.paths, who).map_err(host_err)?;
                *self.candidate.lock().unwrap() = Some(CandidateProc {
                    who,
                    target: self.target_path.clone(),
                    tx_nonce: tx.nonce.clone(),
                    _engine_lock: lock,
                });

                let now = self.now.load(Ordering::Relaxed);
                tx.phase = TxPhase::Verifying;
                tx.started_at = now;
                tx.stage1_deadline = Some(now + STAGE1_SECS);
                tx.stage2_deadline = Some(now + STAGE2_SECS);
                tx.commit_deadline = Some(now + COMMIT_SECS);
                if record_pid {
                    tx.candidate_pid = Some(pid);
                    tx.candidate_start_ticks = Some(start_ticks);
                }
                us::write_tx(&self.paths, &tx).map_err(host_err)?;

                Ok(Reply::EnteredVerifying { pid, record_pid })
            }

            Action::CandidateAckStarted => {
                let (who, nonce) = {
                    let guard = self.candidate.lock().unwrap();
                    let c = guard.as_ref().ok_or_else(|| {
                        Failure::assert("ack-no-candidate", "no live candidate for ack-started")
                    })?;
                    (c.who, c.tx_nonce.clone())
                };
                let ack = AckRecord {
                    nonce,
                    pid: who.pid,
                    ready_at: None,
                    start_ticks: who.start_ticks,
                };
                us::write_ack(&self.paths, &ack).map_err(host_err)?;
                Ok(Reply::Acked { ready: false })
            }

            Action::CandidateAckReady => {
                let (who, nonce) = {
                    let guard = self.candidate.lock().unwrap();
                    let c = guard.as_ref().ok_or_else(|| {
                        Failure::assert("ack-no-candidate", "no live candidate for ack-ready")
                    })?;
                    (c.who, c.tx_nonce.clone())
                };
                let now = self.now.load(Ordering::Relaxed);
                let ack = AckRecord {
                    nonce,
                    pid: who.pid,
                    ready_at: Some(now),
                    start_ticks: who.start_ticks,
                };
                us::write_ack(&self.paths, &ack).map_err(host_err)?;
                Ok(Reply::Acked { ready: true })
            }

            Action::CandidateExit => {
                self.candidate.lock().unwrap().take();
                Ok(Reply::CandidateExited)
            }

            Action::AdvanceClock { secs } => {
                let prev = self.now.fetch_add(secs, Ordering::Relaxed);
                Ok(Reply::ClockAdvanced {
                    offset_secs: prev + secs - INITIAL_TIME,
                })
            }

            Action::ToggleUpdatingLock => {
                if self.updating_lock.is_some() {
                    self.updating_lock.take();
                    Ok(Reply::UpdatingLockToggled { held: false })
                } else {
                    let lock = UpdatingLock::try_acquire(&self.paths)
                        .map_err(host_err)?
                        .ok_or_else(|| {
                            Failure::assert("lock-busy", "updating.lock unexpectedly held")
                        })?;
                    self.updating_lock = Some(lock);
                    Ok(Reply::UpdatingLockToggled { held: true })
                }
            }

            Action::Commit { fault } => {
                let tx = us::read_tx(&self.paths)
                    .map_err(host_err)?
                    .ok_or_else(|| Failure::assert("commit-no-tx", "no journal to commit"))?;
                // `commit_two_phase` requires the caller to hold `updating.lock`.
                let _temp_lock = if self.updating_lock.is_none() {
                    UpdatingLock::try_acquire(&self.paths).map_err(host_err)?
                } else {
                    None
                };
                let ops = self.ops();
                let res = {
                    let _guard = install_fault(fault, &self.apps_dir, &self.paths.dir);
                    rec::commit_two_phase(&self.paths, &ops, &tx)
                };
                match res {
                    Ok(()) => {
                        if let Some(tracked) = self.active_tx.as_mut() {
                            tracked.phase_a_durable = true;
                        }
                        self.sync_installed_from_disk();
                        self.active_tx = None;
                        Ok(Reply::Committed {
                            outcome: CommitReply::Ok,
                        })
                    }
                    Err(CommitError::Record(_)) => Ok(Reply::Committed {
                        outcome: CommitReply::RecordErr,
                    }),
                    Err(CommitError::Cleanup(_)) => {
                        if let Some(tracked) = self.active_tx.as_mut() {
                            tracked.phase_a_durable = true;
                        }
                        if self.bug_enabled {
                            // Planted bug: mistakenly unlink update-tx.json despite failed cleanup,
                            // unblocking admission prematurely.
                            let _ = us::remove_tx(&self.paths);
                        }
                        Ok(Reply::Committed {
                            outcome: CommitReply::CleanupErr,
                        })
                    }
                }
            }

            Action::Recover {
                mode,
                fault,
                launch_fails,
            } => {
                let clean_should_converge =
                    fault == FaultKind::None && !launch_fails && self.can_clean_recover_converge();
                let rec_mode = match mode {
                    RecMode::Manual => RecoveryMode::Manual,
                    RecMode::StartupOld => RecoveryMode::Startup {
                        exe: self.target_path.clone(),
                        version: self.active_tx.as_ref().map_or_else(
                            || self.installed_version.clone(),
                            |t| t.old_version.clone(),
                        ),
                    },
                    RecMode::StartupNew => RecoveryMode::Startup {
                        exe: self.target_path.clone(),
                        version: self.active_tx.as_ref().map_or_else(
                            || self.installed_version.clone(),
                            |t| t.new_version.clone(),
                        ),
                    },
                };

                let launched_before = self.launched_count.load(Ordering::Relaxed);
                self.launch_fails.store(launch_fails, Ordering::Relaxed);
                let ops = self.ops();
                let out = {
                    let _guard = install_fault(fault, &self.apps_dir, &self.paths.dir);
                    rec::recover(&self.paths, &ops, &rec_mode)
                };
                self.launch_fails.store(false, Ordering::Relaxed);
                let launched_delta = self.launched_count.load(Ordering::Relaxed) - launched_before;
                let startup_should_exit = out.startup_should_exit();

                let kind = match &out {
                    RecoveryOutcome::NoTransaction => OutcomeKind::NoTransaction,
                    RecoveryOutcome::HelperRunning => OutcomeKind::HelperRunning,
                    RecoveryOutcome::Deferred(_) => OutcomeKind::Deferred,
                    RecoveryOutcome::Resolved => {
                        let target_sha = self.target_sha();
                        if let Some(tracked) = self.active_tx.as_mut()
                            && target_sha.as_deref() == Some(tracked.new_sha256.as_str())
                            && !tracked.corrupted
                        {
                            tracked.phase_a_durable = true;
                        }
                        self.sync_installed_from_disk();
                        self.active_tx = None;
                        OutcomeKind::Resolved
                    }
                    RecoveryOutcome::Relaunched => {
                        self.sync_installed_from_disk();
                        self.active_tx = None;
                        OutcomeKind::Relaunched
                    }
                    RecoveryOutcome::RelaunchFailed(_) => OutcomeKind::RelaunchFailed,
                    RecoveryOutcome::CommitPending(msg) => {
                        let is_cleanup =
                            msg.contains("previous version") || msg.contains("update journal");
                        if is_cleanup {
                            if let Some(tracked) = self.active_tx.as_mut() {
                                tracked.phase_a_durable = true;
                            }
                            if self.bug_enabled {
                                let _ = us::remove_tx(&self.paths);
                            }
                            OutcomeKind::CommitPendingCleanup
                        } else {
                            OutcomeKind::CommitPendingRecord
                        }
                    }
                };

                Ok(Reply::Recovered {
                    outcome: kind,
                    startup_should_exit,
                    launched_delta,
                    clean_should_converge,
                })
            }

            Action::CorruptJournal => {
                fs::write(self.paths.tx_journal(), b"{truncated-corrupt-json").map_err(host_err)?;
                if let Some(tracked) = self.active_tx.as_mut() {
                    tracked.corrupted = true;
                }
                Ok(Reply::Corrupted)
            }
        }
    }

    fn sync_installed_from_disk(&mut self) {
        if let Some(sha) = self.target_sha()
            && let Some(ver) = self.known_builds.get(&sha).cloned()
        {
            self.installed_version = ver;
            self.installed_sha256 = sha;
        }
    }
}

/// Host implementation for `SimApp`.
pub struct UpdateRecoveryHost;

impl Host for UpdateRecoveryHost {
    type App = SimApp;
    type Action = Action;
    type Reply = Reply;
    type Snap = SimSnapshot;

    fn open(&self, ctx: &HostCtx) -> Result<SimApp, Failure> {
        SimApp::open(ctx)
    }

    fn act(&self, app: &mut SimApp, action: Action, _ctx: &HostCtx) -> Result<Reply, Failure> {
        app.apply(action)
    }

    fn observe(&self, app: &SimApp, _ctx: &HostCtx) -> Option<SimSnapshot> {
        Some(app.snapshot())
    }
}

/// Oracle state maintained across the trial.
#[derive(Clone, Debug, Default, Serialize)]
pub struct OracleState {
    pub last_recover_outcome: Option<OutcomeKind>,
    pub commit_pending_active: bool,
    pub total_commits: u32,
    pub total_recoveries: u32,
}

pub struct UpdateRecoveryTest;

impl Test for UpdateRecoveryTest {
    type State = OracleState;
    type Action = Action;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "update-recovery".to_owned(),
            description: Some(
                "Model-based test of oto-engine Linux update & crash-recovery state machine"
                    .to_owned(),
            ),
            max_steps: Some(24),
            bug: Some(BUG.to_owned()),
            services: None,
            hosts: vec!["updater".to_owned()],
            concurrency: None,
            cover: None,
            allow_pending: None,
            processes: None,
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("updater", UpdateRecoveryHost)
    }

    fn state(&self) -> OracleState {
        OracleState::default()
    }

    fn choices(&self, w: &World<'_, OracleState>) -> Vec<Choice<Action>> {
        let app = w.app::<SimApp>("updater");
        let mut out = Vec::new();
        let journal_exists = app.paths.tx_journal().exists();
        let lock_held = app.updating_lock.is_some();
        let engine_held = EngineLockGuard::is_held(&app.paths);

        if !journal_exists {
            if !lock_held {
                out.push(Choice::exact(Action::Prepare).weight(5));
            } else {
                out.push(Choice::exact(Action::ToggleUpdatingLock).weight(4));
            }
            if app.has_candidate() {
                out.push(Choice::exact(Action::CandidateExit).weight(3));
            }
            out.push(
                Choice::exact(Action::Recover {
                    mode: RecMode::Manual,
                    fault: FaultKind::None,
                    launch_fails: false,
                })
                .weight(1),
            );
            return out;
        }

        // Journal exists on disk (valid or corrupt).
        let parsed = app.read_journal();
        let target_sha = app.target_sha();

        if let Ok(Some(tx)) = parsed {
            let new_sha = tx.new_sha256.as_deref();
            let target_is_new = target_sha.as_deref() == new_sha;
            let tx_state = us::read_tx_state(&app.paths, &tx.nonce);

            match tx.phase {
                TxPhase::Prepared => {
                    if !engine_held {
                        out.push(
                            Choice::exact(Action::SwapForward {
                                fault: FaultKind::None,
                            })
                            .weight(5),
                        );
                        out.push(
                            Choice::exact(Action::SwapForward {
                                fault: FaultKind::AppsDirSync,
                            })
                            .weight(2),
                        );
                        out.push(
                            Choice::exact(Action::SwapForward {
                                fault: FaultKind::Exchange,
                            })
                            .weight(1),
                        );
                        out.push(
                            Choice::exact(Action::SwapForward {
                                fault: FaultKind::StateDirSync,
                            })
                            .weight(1),
                        );
                        out.push(
                            Choice::exact(Action::SwapForward {
                                fault: FaultKind::FileSync,
                            })
                            .weight(1),
                        );
                    }
                }
                TxPhase::Swapping => {
                    if target_is_new && !engine_held {
                        out.push(
                            Choice::exact(Action::EnterVerifying { record_pid: true }).weight(4),
                        );
                        out.push(
                            Choice::exact(Action::EnterVerifying { record_pid: false }).weight(2),
                        );
                    }
                }
                TxPhase::Verifying => {
                    if app.candidate_for_nonce(&tx.nonce) {
                        if us::read_ack(&app.paths, &tx.nonce, false).is_none() {
                            out.push(Choice::exact(Action::CandidateAckStarted).weight(4));
                        }
                        if us::read_ack(&app.paths, &tx.nonce, true).is_none() {
                            out.push(Choice::exact(Action::CandidateAckReady).weight(4));
                        }
                    }
                    let ready = us::read_ack(&app.paths, &tx.nonce, true).is_some();
                    if target_is_new && ready && tx_state != Some(TxControlState::Revoked) {
                        out.push(
                            Choice::exact(Action::Commit {
                                fault: FaultKind::None,
                            })
                            .weight(3),
                        );
                        out.push(
                            Choice::exact(Action::Commit {
                                fault: FaultKind::AppsDirSync,
                            })
                            .weight(2),
                        );
                        out.push(
                            Choice::exact(Action::Commit {
                                fault: FaultKind::StateDirSync,
                            })
                            .weight(1),
                        );
                        out.push(
                            Choice::exact(Action::Commit {
                                fault: FaultKind::SecondStateDirSync,
                            })
                            .weight(1),
                        );
                        out.push(
                            Choice::exact(Action::Commit {
                                fault: FaultKind::FileSync,
                            })
                            .weight(1),
                        );
                        out.push(
                            Choice::exact(Action::Commit {
                                fault: FaultKind::Unlink,
                            })
                            .weight(2),
                        );
                    }
                }
                TxPhase::Committed => {
                    out.push(
                        Choice::exact(Action::Commit {
                            fault: FaultKind::None,
                        })
                        .weight(2),
                    );
                    out.push(
                        Choice::exact(Action::Commit {
                            fault: FaultKind::AppsDirSync,
                        })
                        .weight(1),
                    );
                    out.push(
                        Choice::exact(Action::Commit {
                            fault: FaultKind::Unlink,
                        })
                        .weight(1),
                    );
                }
                TxPhase::RollingBack | TxPhase::RolledBack => {}
            }

            // Can corrupt any valid journal.
            out.push(Choice::exact(Action::CorruptJournal).weight(1));
        }

        if app.has_candidate() {
            out.push(Choice::exact(Action::CandidateExit).weight(2));
        }

        // Virtual clock advancement to cross STAGE1/STAGE2/COMMIT deadlines.
        out.push(Choice::exact(Action::AdvanceClock { secs: 20 }).weight(2));

        // Lock contention toggle (favor unlocking when held).
        out.push(Choice::exact(Action::ToggleUpdatingLock).weight(if lock_held { 4 } else { 1 }));

        // Recovery in Manual and Startup modes, with and without faults / launch failure.
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::None,
                launch_fails: false,
            })
            .weight(4),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::StartupOld,
                fault: FaultKind::None,
                launch_fails: false,
            })
            .weight(2),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::StartupNew,
                fault: FaultKind::None,
                launch_fails: false,
            })
            .weight(2),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::AppsDirSync,
                launch_fails: false,
            })
            .weight(2),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::StateDirSync,
                launch_fails: false,
            })
            .weight(1),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::FileSync,
                launch_fails: false,
            })
            .weight(1),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::Rename,
                launch_fails: false,
            })
            .weight(1),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::Unlink,
                launch_fails: false,
            })
            .weight(1),
        );
        out.push(
            Choice::exact(Action::Recover {
                mode: RecMode::Manual,
                fault: FaultKind::None,
                launch_fails: true,
            })
            .weight(2),
        );

        out
    }

    fn act(&self, w: &mut World<'_, OracleState>, action: Action) -> Result<(), Failure> {
        w.send("updater", action);
        Ok(())
    }

    fn reply(
        &self,
        w: &mut World<'_, OracleState>,
        sent: &Sent,
        reply: Value,
    ) -> Result<(), Failure> {
        let action: Action = sent.decode()?;
        let reply: Reply = serde_json::from_value(reply)
            .map_err(|e| Failure::assert("reply-decode", format!("bad reply: {e}")))?;

        match (action, reply) {
            (Action::Commit { .. }, Reply::Committed { outcome }) => {
                w.state.total_commits += 1;
                w.state.commit_pending_active = outcome != CommitReply::Ok;
                let app = w.app::<SimApp>("updater");
                match outcome {
                    CommitReply::Ok => {
                        if app.paths.tx_journal().exists() {
                            return Err(Failure::assert(
                                "commit-ok-removes-journal",
                                "commit_two_phase returned Ok but update-tx.json still exists",
                            ));
                        }
                        if app.updating_lock.is_none() && us::update_blocked(&app.paths).is_some() {
                            return Err(Failure::assert(
                                "commit-ok-unblocks-admission",
                                format!(
                                    "commit_two_phase returned Ok but admission still blocked: {:?}",
                                    us::update_blocked(&app.paths)
                                ),
                            ));
                        }
                    }
                    CommitReply::RecordErr | CommitReply::CleanupErr => {
                        if !app.paths.tx_journal().exists() {
                            return Err(Failure::assert(
                                "commit-err-keeps-journal",
                                format!(
                                    "commit_two_phase returned {outcome:?} but update-tx.json is missing"
                                ),
                            ));
                        }
                        if us::update_blocked(&app.paths).is_none() {
                            return Err(Failure::assert(
                                "commit-err-keeps-admission-blocked",
                                format!(
                                    "commit_two_phase returned {outcome:?} but admission is not blocked"
                                ),
                            ));
                        }
                    }
                }
            }
            (
                Action::Recover {
                    launch_fails,
                    fault,
                    ..
                },
                Reply::Recovered {
                    outcome,
                    startup_should_exit,
                    launched_delta,
                    clean_should_converge,
                },
            ) => {
                w.state.total_recoveries += 1;
                w.state.last_recover_outcome = Some(outcome);
                match outcome {
                    OutcomeKind::NoTransaction
                    | OutcomeKind::Resolved
                    | OutcomeKind::Relaunched => {
                        w.state.commit_pending_active = false;
                    }
                    OutcomeKind::CommitPendingRecord | OutcomeKind::CommitPendingCleanup => {
                        w.state.commit_pending_active = true;
                    }
                    _ => {}
                }
                let app = w.app::<SimApp>("updater");

                match outcome {
                    OutcomeKind::NoTransaction => {
                        if app.paths.tx_journal().exists() {
                            return Err(Failure::assert(
                                "no-tx-has-no-journal",
                                "RecoveryOutcome::NoTransaction returned while update-tx.json exists",
                            ));
                        }
                    }
                    OutcomeKind::HelperRunning => {
                        if app.updating_lock.is_none() {
                            return Err(Failure::assert(
                                "helper-running-requires-lock",
                                "RecoveryOutcome::HelperRunning returned when updating.lock is not held",
                            ));
                        }
                    }
                    OutcomeKind::Resolved => {
                        if app.paths.tx_journal().exists() {
                            return Err(Failure::assert(
                                "resolved-clears-journal",
                                "RecoveryOutcome::Resolved left update-tx.json on disk",
                            ));
                        }
                        if us::update_blocked(&app.paths).is_some() {
                            return Err(Failure::assert(
                                "resolved-unblocks-admission",
                                format!(
                                    "RecoveryOutcome::Resolved left admission blocked: {:?}",
                                    us::update_blocked(&app.paths)
                                ),
                            ));
                        }
                        expect_eq!("resolved-does-not-exit", startup_should_exit, false);
                    }
                    OutcomeKind::Relaunched => {
                        if app.paths.tx_journal().exists() {
                            return Err(Failure::assert(
                                "relaunched-clears-journal",
                                "RecoveryOutcome::Relaunched left update-tx.json on disk",
                            ));
                        }
                        if us::update_blocked(&app.paths).is_some() {
                            return Err(Failure::assert(
                                "relaunched-unblocks-admission",
                                format!(
                                    "RecoveryOutcome::Relaunched left admission blocked: {:?}",
                                    us::update_blocked(&app.paths)
                                ),
                            ));
                        }
                        expect_eq!("relaunched-startup-exits", startup_should_exit, true);
                        expect_eq!("relaunched-invoked-once", launched_delta, 1u64);
                    }
                    OutcomeKind::RelaunchFailed => {
                        expect_eq!("relaunch-failed-startup-exits", startup_should_exit, true);
                        expect_eq!("relaunch-failed-zero-launches", launched_delta, 0u64);
                        match us::read_tx(&app.paths) {
                            Ok(Some(tx))
                                if tx.phase == TxPhase::RolledBack && tx.relaunch_pending => {}
                            other => {
                                return Err(Failure::assert(
                                    "relaunch-failed-keeps-rolled-back-journal",
                                    format!(
                                        "expected RolledBack journal with relaunch_pending, got {other:?}"
                                    ),
                                ));
                            }
                        }
                    }
                    OutcomeKind::CommitPendingRecord | OutcomeKind::CommitPendingCleanup => {
                        if !app.paths.tx_journal().exists() {
                            return Err(Failure::assert(
                                "commit-pending-keeps-journal",
                                "RecoveryOutcome::CommitPending did not keep update-tx.json on disk",
                            ));
                        }
                        if us::update_blocked(&app.paths).is_none() {
                            return Err(Failure::assert(
                                "commit-pending-blocks-admission",
                                "RecoveryOutcome::CommitPending left Linux admission unblocked",
                            ));
                        }
                        expect_eq!("commit-pending-startup-exits", startup_should_exit, true);
                    }
                    OutcomeKind::Deferred => {}
                }

                // Convergence invariant: with faults cleared, locks released, launch enabled,
                // and no un-timed-out candidate blocking, recovery must converge cleanly
                // (never loop forever or stall in Deferred/CommitPending).
                if clean_should_converge
                    && !matches!(
                        outcome,
                        OutcomeKind::NoTransaction
                            | OutcomeKind::Resolved
                            | OutcomeKind::Relaunched
                    )
                {
                    return Err(Failure::assert(
                        "clean-recovery-converges",
                        format!(
                            "clean recover(fault={fault:?}, launch_fails={launch_fails}) did not converge: {outcome:?}"
                        ),
                    ));
                }
            }
            _ => {}
        }

        Ok(())
    }

    fn check(&self, w: &World<'_, OracleState>) -> Result<(), Failure> {
        let app = w.app::<SimApp>("updater");

        // 1. Target must always exist as a regular file (never missing, never a symlink).
        let meta = fs::symlink_metadata(&app.target_path).map_err(|e| {
            Failure::assert(
                "target-exists",
                format!("installed target missing or unreadable: {e}"),
            )
        })?;
        if !meta.file_type().is_file() {
            return Err(Failure::assert(
                "target-regular-file",
                "installed target is not a regular file",
            ));
        }

        // 2. Target must always hash to a known valid build (old or new; never corrupted/bricked).
        let (_f, target_sha) = update_linux::verified_digest(&app.target_path).map_err(|e| {
            Failure::assert(
                "target-verified-digest",
                format!("target failed verified_digest: {e}"),
            )
        })?;
        if !app.known_builds.contains_key(&target_sha) {
            return Err(Failure::assert(
                "target-valid-build",
                format!("target digest {target_sha} is not any known valid build"),
            ));
        }
        if let Some(tracked) = &app.active_tx {
            if target_sha != tracked.old_sha256 && target_sha != tracked.new_sha256 {
                return Err(Failure::assert(
                    "target-matches-tx-builds",
                    format!("target digest {target_sha} matches neither old nor new build"),
                ));
            }

            // 3. Staging preservation: never delete staging while the target holds the new
            //    build AND the transaction has not durably completed Phase A of commit.
            if target_sha == tracked.new_sha256 && !tracked.phase_a_durable {
                let staging_sha = update_linux::verified_digest(&tracked.staging_path)
                    .map(|(_, d)| d)
                    .ok();
                if staging_sha.as_deref() != Some(tracked.old_sha256.as_str()) {
                    return Err(Failure::assert(
                        "staging-preserved-while-uncommitted",
                        format!(
                            "target holds new build before durable commit, but staging no longer holds old build (staging_sha={staging_sha:?})"
                        ),
                    ));
                }
            }
        } else if target_sha != app.installed_sha256 {
            return Err(Failure::assert(
                "target-matches-installed",
                format!(
                    "no active tx, but target digest {target_sha} != installed {}",
                    app.installed_sha256
                ),
            ));
        }

        // 4. Admission invariant: `update_blocked` must agree with lock & journal state.
        let blocked = us::update_blocked(&app.paths);
        if app.updating_lock.is_some() {
            expect_eq!(
                "admission-blocked-by-lock",
                blocked.map(|b| format!("{b:?}")),
                Some(format!("{:?}", Blocked::UpdateRunning))
            );
        } else {
            match us::read_tx(&app.paths) {
                Ok(None) => {
                    if blocked.is_some() {
                        return Err(Failure::assert(
                            "admission-unblocked-without-journal",
                            format!("no lock and no journal, yet update_blocked = {blocked:?}"),
                        ));
                    }
                }
                Ok(Some(tx)) => {
                    let expected = tx
                        .phase
                        .blocks_admission()
                        .then_some(Blocked::Unresolved(tx.phase));
                    expect_eq!(
                        "admission-matches-journal-phase",
                        blocked.map(|b| format!("{b:?}")),
                        expected.map(|b| format!("{b:?}"))
                    );
                }
                Err(_) => {
                    expect_eq!(
                        "admission-blocked-by-corrupt-journal",
                        blocked.map(|b| format!("{b:?}")),
                        Some(format!("{:?}", Blocked::UnreadableJournal))
                    );
                }
            }
        }

        // 5. No leftover atomic-write temp files, sync probes, or repair temp files at quiet.
        for dir in [&app.paths.dir, &app.apps_dir] {
            for entry in fs::read_dir(dir).map_err(host_err)? {
                let name = entry.map_err(host_err)?.file_name();
                let name = name.to_string_lossy();
                if name.contains(".tmp")
                    || name.starts_with(".oto-sync-probe-")
                    || name.starts_with(update_linux::RESTORE_PREFIX)
                {
                    return Err(Failure::assert(
                        "no-stray-temp-files",
                        format!("stray temporary file left at quiet: {name}"),
                    ));
                }
            }
        }

        Ok(())
    }
}
