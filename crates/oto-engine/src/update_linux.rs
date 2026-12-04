//! The Linux side of app updates: the installed app is one AppImage file, identified by its
//! SHA-256 (Plan 0005, Decision 6). Shared by `oto-app` (helper, candidate, startup recovery) and
//! `oto recover-update` through [`crate::update_recovery::SystemOps`].
//!
//! - Identity is passive: the journal records the old and new AppImages' digests, and recovery
//!   decides which build sits at the target or staging path by hashing them, each through one
//!   `O_NOFOLLOW` descriptor checked to be a regular file owned by this user.
//! - Every open, exchange, rename, unlink and `fsync` goes through one descriptor of the
//!   AppImage's folder ([`PinnedDir`]: owned by this user, writable by nobody else), and a build
//!   is launched only through the descriptor whose digest was checked ([`launch_verified`]).
//! - The swap is `renameat2(RENAME_EXCHANGE)`, re-verifying both sides right before it and
//!   syncing the directory right after. If the exchange happened but the sync failed, the error
//!   is [`UncertainDurability`](crate::update_recovery::UncertainDurability): nothing may be
//!   cleaned up until recovery has looked again.
//! - A rollback whose exchange may not be durable is repaired by writing the verified old build
//!   into a fresh `.Oto-restore-<nonce>` file and renaming it over the target ([`repair_rollback`]).
//! - Processes are identified by `(pid, start time)` plus their `APPIMAGE` environment, and
//!   stopped through a `pidfd`, so a reused PID is never signalled.

use std::ffi::{CString, OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::update_recovery::{Exchange, uncertain_durability};
use crate::update_state::{self as us, ProcId, UpdateTx, durable};

/// The mode of an installed AppImage.
pub const APPIMAGE_MODE: u32 = 0o755;
/// The prefix of the rollback repair file next to the target (`.Oto-restore-<nonce>`).
pub const RESTORE_PREFIX: &str = ".Oto-restore-";
/// How long [`terminate_verified`] waits for a stopped AppImage's FUSE mount to go away.
pub const UNMOUNT_WAIT: Duration = Duration::from_secs(5);

fn cpath(p: &Path) -> io::Result<CString> {
    CString::new(p.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))
}

fn euid() -> u32 {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

/// Opens `path` read-only without following a final symlink (and without blocking on a FIFO).
pub fn open_nofollow(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
}

/// The metadata of `f`, which must be a regular file owned by this user.
pub fn owned_regular(f: &File, path: &Path) -> io::Result<fs::Metadata> {
    let m = f.metadata()?;
    if !m.is_file() {
        return Err(io::Error::other(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    if m.uid() != euid() {
        return Err(io::Error::other(format!(
            "{} is owned by uid {}, not {}",
            path.display(),
            m.uid(),
            euid()
        )));
    }
    // Another user able to write it could swap its bytes between hashing and running.
    if m.mode() & 0o022 != 0 {
        return Err(io::Error::other(format!(
            "{} is group- or world-writable",
            path.display()
        )));
    }
    Ok(m)
}

/// The lowercase hex SHA-256 of everything in `f`, read with `pread` from offset 0 (the file
/// position is left alone).
pub fn sha256_fd(f: &File) -> io::Result<String> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut off = 0u64;
    loop {
        match f.read_at(&mut buf, off) {
            Ok(0) => break,
            Ok(n) => {
                h.update(&buf[..n]);
                off += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Opens `path` (`O_NOFOLLOW`), checks it is a regular file owned by this user, and hashes it
/// through that descriptor.
pub fn verified_digest(path: &Path) -> io::Result<(File, String)> {
    let f = open_nofollow(path)?;
    owned_regular(&f, path)?;
    let d = sha256_fd(&f)?;
    Ok((f, d))
}

/// Which of `tx`'s builds is at `path`, by digest: `old_version`, `new_version` or `None`.
pub fn installed_version(path: &Path, tx: &UpdateTx) -> Option<String> {
    let (_, d) = verified_digest(path).ok()?;
    if tx.old_sha256.as_deref() == Some(d.as_str()) {
        Some(tx.old_version.clone())
    } else if tx.new_sha256.as_deref() == Some(d.as_str()) {
        Some(tx.new_version.clone())
    } else {
        None
    }
}

/// `renameat2(AT_FDCWD, a, AT_FDCWD, b, RENAME_EXCHANGE)`.
pub fn rename_exchange(a: &Path, b: &Path) -> io::Result<()> {
    let (ca, cb) = (cpath(a)?, cpath(b)?);
    // SAFETY: valid NUL-terminated paths.
    let r = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            ca.as_ptr(),
            libc::AT_FDCWD,
            cb.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    if r == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn check_errno(r: libc::c_int) -> io::Result<()> {
    if r == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The folder holding the installed AppImage, opened once (`O_DIRECTORY | O_NOFOLLOW`): every
/// open, exchange, rename, unlink and `fsync` of the update goes through this descriptor, so
/// renaming the folder (or a parent) in between cannot redirect any of them.
pub struct PinnedDir {
    dir: File,
    path: PathBuf,
}

impl PinnedDir {
    /// Opens the folder of `files` (all siblings, each a plain single-component name in it),
    /// which must be owned by this user and writable by nobody else.
    pub fn of(files: &[&Path]) -> io::Result<Self> {
        let path = files
            .first()
            .and_then(|f| f.parent())
            .filter(|d| !d.as_os_str().is_empty())
            .ok_or_else(|| io::Error::other("the AppImage has no folder"))?;
        for f in files {
            if f.parent() != Some(path) || Self::leaf(f).is_err() {
                return Err(io::Error::other(format!(
                    "{} is not a file directly in {}",
                    f.display(),
                    path.display()
                )));
            }
        }
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let m = dir.metadata()?;
        if m.uid() != euid() || m.mode() & 0o022 != 0 {
            return Err(io::Error::other(format!(
                "{} must be owned by uid {} and writable by nobody else",
                path.display(),
                euid()
            )));
        }
        Ok(Self {
            dir,
            path: path.to_owned(),
        })
    }

    fn leaf(f: &Path) -> io::Result<CString> {
        match f.file_name() {
            Some(n) if n != ".." && n != "." => CString::new(n.as_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL")),
            _ => Err(io::Error::other(format!(
                "{} has no file name",
                f.display()
            ))),
        }
    }

    /// `openat(dir, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)`, checked to be a
    /// regular file of this user, and its SHA-256 through that descriptor.
    pub fn verified(&self, f: &Path) -> io::Result<(File, String)> {
        let n = Self::leaf(f)?;
        let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
        // SAFETY: valid descriptor and NUL-terminated name.
        let fd = unsafe { libc::openat(self.dir.as_raw_fd(), n.as_ptr(), flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a fresh descriptor we own.
        let file = unsafe { File::from_raw_fd(fd) };
        owned_regular(&file, f)?;
        let d = sha256_fd(&file)?;
        Ok((file, d))
    }

    /// `renameat2(dir, a, dir, b, RENAME_EXCHANGE)` (fault hook [`durable::Op::Exchange`]),
    /// then `fsync(dir)`; a failed sync is [`UncertainDurability`](crate::update_recovery::UncertainDurability).
    fn exchange(&self, a: &Path, b: &Path) -> io::Result<()> {
        let (na, nb) = (Self::leaf(a)?, Self::leaf(b)?);
        durable::check(durable::Op::Exchange, b)?;
        let d = self.dir.as_raw_fd();
        // SAFETY: valid descriptor and NUL-terminated names.
        check_errno(unsafe {
            libc::renameat2(d, na.as_ptr(), d, nb.as_ptr(), libc::RENAME_EXCHANGE)
        })?;
        self.sync()
            .map_err(|e| uncertain_durability(format!("fsync({}): {e}", self.path.display())))
    }

    fn sync(&self) -> io::Result<()> {
        durable::sync_dir_fd(&self.dir, &self.path)
    }
}

/// Exchanges `a` and `b` (siblings) and syncs their directory. `Err` before the exchange leaves
/// both untouched; an [`UncertainDurability`](crate::update_recovery::UncertainDurability) error
/// means they were exchanged but the directory sync failed.
pub fn exchange_paths(a: &Path, b: &Path) -> io::Result<()> {
    PinnedDir::of(&[a, b])?.exchange(a, b)
}

/// Re-verifies, right before exchanging, that `tx.staging_path` and `tx.target_path` are regular
/// files owned by this user (opened `O_NOFOLLOW` in their [`PinnedDir`]) holding exactly the
/// builds `direction` expects (forward: staging new and target old; back: staging old and
/// target new), then exchanges them through the same folder descriptor and syncs it.
pub fn exchange_tx(tx: &UpdateTx, direction: Exchange) -> io::Result<()> {
    let (old, new) = match (&tx.old_sha256, &tx.new_sha256) {
        (Some(o), Some(n)) => (o.as_str(), n.as_str()),
        _ => return Err(io::Error::other("the journal lacks the AppImage digests")),
    };
    let (want_staging, want_target) = match direction {
        Exchange::Forward => (new, old),
        Exchange::Back => (old, new),
    };
    let dir = PinnedDir::of(&[&tx.staging_path, &tx.target_path])?;
    let (_s, ds) = dir.verified(&tx.staging_path)?;
    let (_t, dt) = dir.verified(&tx.target_path)?;
    if ds != want_staging {
        return Err(io::Error::other(format!(
            "{} is not the expected build (SHA-256 {ds})",
            tx.staging_path.display()
        )));
    }
    if dt != want_target {
        return Err(io::Error::other(format!(
            "{} is not the expected build (SHA-256 {dt})",
            tx.target_path.display()
        )));
    }
    dir.exchange(&tx.staging_path, &tx.target_path)
}

/// `.Oto-restore-<nonce>` next to the target.
pub fn restore_path(tx: &UpdateTx) -> Option<PathBuf> {
    Some(
        tx.target_path
            .parent()?
            .join(format!("{RESTORE_PREFIX}{}", tx.nonce)),
    )
}

/// Makes a rollback durable whose exchange may not be: the target holds the old build (verified
/// by digest), but the directory sync after the reverse exchange failed, or nobody can tell.
/// Because a writeback error is reported once per open file description, a second bare
/// `fsync` could return `Ok` without the exchange being on disk, so the old build is written
/// anew and renamed over the target, and the directory synced on that fresh epoch. All of it
/// relative to the target's [`PinnedDir`]:
///
/// 1. remove a leftover `.Oto-restore-<nonce>` from an interrupted repair (a regular file only;
///    a symlink or directory there is refused, never followed);
/// 2. create `.Oto-restore-<nonce>` with `O_CREAT | O_EXCL | O_NOFOLLOW`, mode `0755`;
/// 3. copy the target into it through one `O_NOFOLLOW` descriptor, checking the copy's SHA-256 is
///    `tx.old_sha256`, and `fsync` it;
/// 4. `renameat` it over the target and `fsync` the directory.
///
/// Call under `updating.lock` and `engine.lock`.
pub fn repair_rollback(tx: &UpdateTx) -> io::Result<()> {
    let old = tx
        .old_sha256
        .as_deref()
        .ok_or_else(|| io::Error::other("the journal lacks the old AppImage's digest"))?;
    let restore = restore_path(tx).ok_or_else(|| io::Error::other("the target has no folder"))?;
    let dir = PinnedDir::of(&[&tx.target_path, &restore])?;
    let d = dir.dir.as_raw_fd();
    let (rn, tn) = (
        PinnedDir::leaf(&restore)?,
        PinnedDir::leaf(&tx.target_path)?,
    );
    let unlink = || {
        // SAFETY: valid descriptor and NUL-terminated name.
        check_errno(unsafe { libc::unlinkat(d, rn.as_ptr(), 0) })
    };
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: valid descriptor, name and out-pointer.
    match check_errno(unsafe { libc::fstatat(d, rn.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW) })
    {
        Ok(()) if st.st_mode & libc::S_IFMT == libc::S_IFREG => unlink()?,
        Ok(()) => {
            return Err(io::Error::other(format!(
                "{} is not a regular file; remove it by hand",
                restore.display()
            )));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let (src, _) = dir.verified(&tx.target_path)?;
    let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    // SAFETY: valid descriptor and NUL-terminated name.
    let fd = unsafe { libc::openat(d, rn.as_ptr(), flags, APPIMAGE_MODE as libc::c_uint) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let res = (|| {
        // SAFETY: a fresh descriptor we own.
        let mut dst = unsafe { File::from_raw_fd(fd) };
        dst.set_permissions(fs::Permissions::from_mode(APPIMAGE_MODE))?;
        let digest = copy_hashing(&src, &mut dst)?;
        if digest != old {
            return Err(io::Error::other(format!(
                "{} is not the previous version (SHA-256 {digest})",
                tx.target_path.display()
            )));
        }
        durable::sync_file(&dst, &restore)?;
        drop(dst);
        durable::check(durable::Op::Rename, &tx.target_path)?;
        // SAFETY: valid descriptor and NUL-terminated names.
        check_errno(unsafe { libc::renameat(d, rn.as_ptr(), d, tn.as_ptr()) })
    })();
    if res.is_err() {
        let _ = unlink();
    }
    res?;
    dir.sync()
}

/// Copies all of `src` (by `pread` from 0) to `dst`, returning the SHA-256 of what was copied.
pub fn copy_hashing(src: &File, dst: &mut File) -> io::Result<String> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut off = 0u64;
    loop {
        let n = match src.read_at(&mut buf, off) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        h.update(&buf[..n]);
        dst.write_all(&buf[..n])?;
        off += n as u64;
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

// ---------------------------------------------------------------------------------------------
// Processes

/// The environment of `pid` (same user only: `/proc/<pid>/environ` is private).
pub fn proc_environ(pid: u32) -> Option<Vec<(OsString, OsString)>> {
    let mut raw = Vec::new();
    File::open(format!("/proc/{pid}/environ"))
        .ok()?
        .read_to_end(&mut raw)
        .ok()?;
    Some(
        raw.split(|&b| b == 0)
            .filter(|kv| !kv.is_empty())
            .filter_map(|kv| {
                let i = kv.iter().position(|&b| b == b'=')?;
                Some((
                    OsString::from_vec(kv[..i].to_vec()),
                    OsString::from_vec(kv[i + 1..].to_vec()),
                ))
            })
            .collect(),
    )
}

/// One variable of `pid`'s environment.
pub fn proc_env_var(pid: u32, key: &str) -> Option<OsString> {
    proc_environ(pid)?
        .into_iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
}

/// The real and effective UIDs of `pid` (`Uid:` in `/proc/<pid>/status`).
pub fn proc_uids(pid: u32) -> Option<(u32, u32)> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = status.lines().find(|l| l.starts_with("Uid:"))?;
    let mut it = line["Uid:".len()..].split_ascii_whitespace();
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

/// Whether `who` is, right now, a live process of this user, started at the recorded time, whose
/// `APPIMAGE` is `target`: the Oto that the AppImage at `target` runs.
pub fn runs_appimage(who: ProcId, target: &Path) -> bool {
    let Some(ticks) = who.start_ticks else {
        return false;
    };
    let alive = fs::read_to_string(format!("/proc/{}/stat", who.pid))
        .ok()
        .is_some_and(|s| {
            us::parse_stat_start_ticks(&s) == Some(ticks)
                && us::parse_stat_state(&s).is_some_and(|c| c != 'Z' && c != 'X')
        });
    alive
        && proc_uids(who.pid) == Some((euid(), euid()))
        && proc_env_var(who.pid, "APPIMAGE").is_some_and(|v| Path::new(&v) == target)
        // Re-check the start time last: the reads above were of this process, not a successor.
        && us::proc_start_ticks(who.pid) == Some(ticks)
}

fn pidfd_open(pid: u32) -> io::Result<OwnedFd> {
    let pid = libc::pid_t::try_from(pid).map_err(|_| io::Error::from_raw_os_error(libc::ESRCH))?;
    // SAFETY: plain syscall; a non-negative return is a new descriptor we own.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fresh descriptor (pidfds are always close-on-exec).
    Ok(unsafe { OwnedFd::from_raw_fd(fd as i32) })
}

fn pidfd_send_signal(fd: &OwnedFd, sig: i32) -> io::Result<()> {
    // SAFETY: plain syscall on a pidfd we own; no siginfo.
    let r = unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            fd.as_raw_fd(),
            sig,
            std::ptr::null::<libc::siginfo_t>(),
            0,
        )
    };
    if r == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Waits up to `timeout` for the process behind `fd` to exit (the pidfd becomes readable).
fn pidfd_wait(fd: &OwnedFd, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let mut p = libc::pollfd {
            fd: fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = left.as_millis().min(i32::MAX as u128) as i32;
        // SAFETY: one pollfd.
        let r = unsafe { libc::poll(&mut p, 1, ms) };
        if r > 0 {
            return true;
        }
        if r == 0 || Instant::now() >= deadline {
            return false;
        }
    }
}

/// Stops `who` if, while a `pidfd` on it is held, it still is the recorded process
/// ([`runs_appimage`] with `target`): `SIGTERM`, up to `grace`, then `SIGKILL`, all through the
/// pidfd so a PID reused in between is never signalled. Then waits (bounded, [`UNMOUNT_WAIT`])
/// for its AppImage's FUSE mount (`$APPDIR`) to go away: the daemonized FUSE worker is neither
/// its parent nor its child, and unmounts once the last holder of the runtime's keepalive pipe
/// (`oto-app` itself) is gone. True once the process is gone.
pub fn terminate_verified(who: ProcId, target: &Path, grace: Duration) -> bool {
    let fd = match pidfd_open(who.pid) {
        Ok(fd) => fd,
        Err(e) if e.raw_os_error() == Some(libc::ESRCH) => return true,
        Err(_) => return false,
    };
    if pidfd_wait(&fd, Duration::ZERO) {
        return true;
    }
    if !runs_appimage(who, target) {
        // Not (or no longer) that process: never signal it.
        return pidfd_wait(&fd, Duration::ZERO);
    }
    let appdir = proc_env_var(who.pid, "APPDIR").map(PathBuf::from);
    let _ = pidfd_send_signal(&fd, libc::SIGTERM);
    let mut gone = pidfd_wait(&fd, grace);
    if !gone {
        let _ = pidfd_send_signal(&fd, libc::SIGKILL);
        gone = pidfd_wait(&fd, Duration::from_secs(2));
    }
    if gone && let Some(dir) = appdir {
        wait_unmounted(&dir, UNMOUNT_WAIT);
    }
    gone
}

/// Unescapes a `/proc/self/mountinfo` field (`\040` for a space, etc.).
fn unescape_mountinfo(field: &str) -> OsString {
    let b = field.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\'
            && i + 3 < b.len()
            && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c))
        {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + (b[i + 3] - b'0'));
            i += 4;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    OsString::from_vec(out)
}

/// `(mount point, filesystem type)` of every mount in `mountinfo`.
pub fn parse_mountinfo(mountinfo: &str) -> Vec<(PathBuf, String)> {
    mountinfo
        .lines()
        .filter_map(|l| {
            let (pre, post) = l.split_once(" - ")?;
            let point = pre.split(' ').nth(4)?;
            let fstype = post.split(' ').next()?;
            Some((PathBuf::from(unescape_mountinfo(point)), fstype.to_owned()))
        })
        .collect()
}

/// The filesystem type mounted exactly at `dir`, if `dir` is a mount point.
pub fn mount_type_at(dir: &Path) -> Option<String> {
    let info = fs::read_to_string("/proc/self/mountinfo").ok()?;
    parse_mountinfo(&info)
        .into_iter()
        .rev()
        .find(|(p, _)| p == dir)
        .map(|(_, t)| t)
}

/// Waits up to `timeout` until nothing is mounted at `dir`. True once unmounted.
pub fn wait_unmounted(dir: &Path, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if mount_type_at(dir).is_none() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// A `Command` that runs exactly the AppImage at `target` with SHA-256 `sha256`: `target` is
/// opened once in its [`PinnedDir`] (`O_NOFOLLOW`, a regular file of this user), hashed through
/// that descriptor, and executed through it (`/proc/self/fd/<n>`, `argv[0]` = `target`), so no
/// rename between the check and the `exec` can substitute another file. Keep the returned
/// descriptor open until the command is spawned. The kernel opens the image before it closes
/// the descriptor (`O_CLOEXEC`), so the child inherits nothing; the patched runtime then opens
/// `/proc/self/exe` (that same inode) for its mount and `OTO_APPIMAGE_FD`, and sets
/// `$APPIMAGE` to its real path.
pub fn verified_command(target: &Path, sha256: &str) -> io::Result<(File, std::process::Command)> {
    use std::os::unix::process::CommandExt;
    let (file, d) = PinnedDir::of(&[target])?.verified(target)?;
    if d != sha256 {
        return Err(io::Error::other(format!(
            "{} is not the expected build (SHA-256 {d})",
            target.display()
        )));
    }
    let mut cmd = std::process::Command::new(format!("/proc/self/fd/{}", file.as_raw_fd()));
    cmd.arg0(target);
    Ok((file, cmd))
}

/// Starts exactly the build at `target` with SHA-256 `sha256` ([`verified_command`]) with
/// `args` in its own session (`setsid`), stdin from `/dev/null` and output appended to
/// [`us::updater_log_path`] (or discarded). Nothing else is inherited: Rust opens every
/// descriptor close-on-exec, and `oto-app` marks the AppImage runtime's own descriptors
/// close-on-exec at startup. Returns the new process's identity; a thread reaps it if it exits
/// while this process runs.
pub fn launch_verified(target: &Path, sha256: &str, args: &[&OsStr]) -> io::Result<ProcId> {
    let (file, cmd) = verified_command(target, sha256)?;
    let who = spawn_detached(cmd, args);
    drop(file);
    who
}

fn spawn_detached(mut cmd: std::process::Command, args: &[&OsStr]) -> io::Result<ProcId> {
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;
    let (out, err) = match log_file() {
        Some(f) => {
            let e = f.try_clone()?;
            (Stdio::from(f), Stdio::from(e))
        }
        None => (Stdio::null(), Stdio::null()),
    };
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(out)
        .stderr(err)
        .env_remove("OTO_APPIMAGE_FD");
    // SAFETY: only setsid, which is async-signal-safe, between fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = cmd.spawn()?;
    let pid = child.id();
    let who = ProcId {
        pid,
        start_ticks: us::proc_start_ticks(pid),
    };
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(who)
}

/// [`us::updater_log_path`], opened for appending (`0600`).
fn log_file() -> Option<File> {
    let path = us::updater_log_path()?;
    if let Some(d) = path.parent() {
        let _ = fs::create_dir_all(d);
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .custom_flags(libc::O_CLOEXEC)
        .open(path)
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::tests::TempDir;
    use crate::update_recovery::is_uncertain_durability;
    use crate::update_state::{Nonce, TxPhase, durable::faults};

    fn sha(b: &[u8]) -> String {
        Sha256::digest(b)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Writes an AppImage the way a real install has it: 0755 whatever the umask.
    fn put(p: &Path, b: &[u8]) {
        fs::write(p, b).unwrap();
        fs::set_permissions(p, fs::Permissions::from_mode(APPIMAGE_MODE)).unwrap();
    }

    fn tx_in(dir: &Path) -> UpdateTx {
        // Whatever the umask: the folder must be writable by this user only.
        fs::set_permissions(dir, fs::Permissions::from_mode(0o755)).unwrap();
        let nonce = Nonce::parse("lin").unwrap();
        UpdateTx {
            nonce: nonce.clone(),
            phase: TxPhase::Verifying,
            started_at: 0,
            stage1_deadline: None,
            stage2_deadline: None,
            commit_deadline: None,
            target_path: dir.join("Oto.AppImage"),
            staging_path: dir.join(".Oto-update-lin"),
            old_version: "1.0.0".into(),
            new_version: "1.1.0".into(),
            helper_path: dir.join("h"),
            candidate_pid: None,
            relaunch_pending: false,
            old_sha256: Some(sha(b"old")),
            new_sha256: Some(sha(b"new")),
            candidate_start_ticks: None,
        }
    }

    #[test]
    fn identity_is_by_digest_through_nofollow() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let tx = tx_in(&t.0);
        put(&tx.target_path, b"old");
        put(&tx.staging_path, b"new");
        assert_eq!(
            installed_version(&tx.target_path, &tx).as_deref(),
            Some("1.0.0")
        );
        assert_eq!(
            installed_version(&tx.staging_path, &tx).as_deref(),
            Some("1.1.0")
        );
        put(&tx.staging_path, b"other");
        assert_eq!(installed_version(&tx.staging_path, &tx), None);
        // A symlink to the right bytes is not the installed app.
        let link = t.0.join("link.AppImage");
        std::os::unix::fs::symlink(&tx.target_path, &link).unwrap();
        assert_eq!(installed_version(&link, &tx), None);
        assert!(
            verified_digest(&t.0).is_err(),
            "a directory is not an AppImage"
        );
    }

    #[test]
    fn exchange_reverifies_both_sides_and_reports_uncertain_durability() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let tx = tx_in(&t.0);
        put(&tx.target_path, b"old");
        put(&tx.staging_path, b"new");
        // Wrong direction: refused, untouched.
        let e = exchange_tx(&tx, Exchange::Back).unwrap_err();
        assert!(!is_uncertain_durability(&e));
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"old");
        // The exchange itself fails: untouched, not uncertain.
        let g = faults::inject(|op, _| (op == durable::Op::Exchange).then(faults::eio));
        let e = exchange_tx(&tx, Exchange::Forward).unwrap_err();
        assert!(!is_uncertain_durability(&e));
        drop(g);
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"old");
        // Exchanged, but the directory sync fails: uncertain, and the files did move.
        let dir = t.0.clone();
        let g =
            faults::inject(move |op, p| (op == durable::Op::DirSync && p == dir).then(faults::eio));
        let e = exchange_tx(&tx, Exchange::Forward).unwrap_err();
        assert!(is_uncertain_durability(&e), "{e}");
        drop(g);
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"new");
        assert_eq!(fs::read(&tx.staging_path).unwrap(), b"old");
        // And back, cleanly.
        exchange_tx(&tx, Exchange::Back).unwrap();
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"old");
        // A symlinked staging path is refused.
        fs::remove_file(&tx.staging_path).unwrap();
        let elsewhere = t.0.join("elsewhere");
        put(&elsewhere, b"new");
        std::os::unix::fs::symlink(&elsewhere, &tx.staging_path).unwrap();
        assert!(exchange_tx(&tx, Exchange::Forward).is_err());
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"old");
    }

    #[test]
    fn rollback_repair_rewrites_the_old_build_and_handles_leftovers() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let tx = tx_in(&t.0);
        put(&tx.target_path, b"old");
        let ino_before = fs::metadata(&tx.target_path).unwrap().ino();
        // A crash between creating and renaming the repair file left one behind.
        let restore = restore_path(&tx).unwrap();
        fs::write(&restore, b"partial").unwrap();
        repair_rollback(&tx).unwrap();
        assert!(!restore.exists());
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"old");
        let m = fs::metadata(&tx.target_path).unwrap();
        assert_ne!(m.ino(), ino_before, "the target is a fresh, synced inode");
        assert_eq!(m.mode() & 0o777, 0o755);
        // The rename fails: the target stays, the repair file is cleaned up.
        let g = faults::inject(|op, _| (op == durable::Op::Rename).then(faults::eio));
        assert!(repair_rollback(&tx).is_err());
        drop(g);
        assert!(!restore.exists());
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"old");
        // The final directory sync fails: an error (the caller keeps the journal).
        let dir = t.0.clone();
        let g =
            faults::inject(move |op, p| (op == durable::Op::DirSync && p == dir).then(faults::eio));
        assert!(repair_rollback(&tx).is_err());
        drop(g);
        // The target isn't the old build: refused, untouched.
        put(&tx.target_path, b"new");
        assert!(repair_rollback(&tx).is_err());
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"new");
        // A symlink or directory where the repair file goes is never followed or removed.
        put(&tx.target_path, b"old");
        std::os::unix::fs::symlink(t.0.join("x"), &restore).unwrap();
        assert!(repair_rollback(&tx).is_err());
        assert!(
            fs::symlink_metadata(&restore)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        fs::remove_file(&restore).unwrap();
        fs::create_dir(&restore).unwrap();
        assert!(repair_rollback(&tx).is_err());
        assert!(restore.is_dir());
    }

    #[test]
    fn the_folder_is_pinned_and_must_be_private() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let tx = tx_in(&t.0);
        put(&tx.target_path, b"old");
        put(&tx.staging_path, b"new");
        // Group- or world-writable, a symlinked folder, or files in different folders: refused.
        for mode in [0o775, 0o757] {
            fs::set_permissions(&t.0, fs::Permissions::from_mode(mode)).unwrap();
            assert!(exchange_tx(&tx, Exchange::Forward).is_err(), "{mode:o}");
        }
        fs::set_permissions(&t.0, fs::Permissions::from_mode(0o755)).unwrap();
        // A group- or world-writable AppImage could be rewritten after it is verified.
        for mode in [0o775, 0o777] {
            fs::set_permissions(&tx.target_path, fs::Permissions::from_mode(mode)).unwrap();
            let f = File::open(&tx.target_path).unwrap();
            assert!(owned_regular(&f, &tx.target_path).is_err(), "{mode:o}");
            let dir = PinnedDir::of(&[&tx.target_path]).unwrap();
            assert!(dir.verified(&tx.target_path).is_err(), "{mode:o}");
            assert!(exchange_tx(&tx, Exchange::Forward).is_err(), "{mode:o}");
        }
        fs::set_permissions(&tx.target_path, fs::Permissions::from_mode(0o755)).unwrap();
        let link = t.0.with_extension("link");
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(&t.0, &link).unwrap();
        assert!(PinnedDir::of(&[&link.join("Oto.AppImage")]).is_err());
        fs::remove_file(&link).unwrap();
        assert!(PinnedDir::of(&[&tx.target_path, &t.0.join("sub/x")]).is_err());
        // Once pinned, renaming the folder and planting another in its place redirects
        // nothing: the checks and the exchange act on the original files.
        let dir = PinnedDir::of(&[&tx.staging_path, &tx.target_path]).unwrap();
        let moved = t.0.with_extension("moved");
        fs::rename(&t.0, &moved).unwrap();
        fs::create_dir(&t.0).unwrap();
        put(&tx.target_path, b"evil");
        put(&tx.staging_path, b"evil");
        assert_eq!(dir.verified(&tx.target_path).unwrap().1, sha(b"old"));
        dir.exchange(&tx.staging_path, &tx.target_path).unwrap();
        assert_eq!(fs::read(moved.join("Oto.AppImage")).unwrap(), b"new");
        assert_eq!(fs::read(&tx.target_path).unwrap(), b"evil");
        fs::remove_dir_all(&moved).unwrap();
    }

    #[test]
    fn launch_runs_exactly_the_verified_bytes() {
        let t = TempDir::new();
        fs::create_dir_all(&t.0).unwrap();
        let tx = tx_in(&t.0);
        let sh = fs::read("/bin/sh").unwrap();
        put(&tx.target_path, &sh);
        fs::set_permissions(&tx.target_path, fs::Permissions::from_mode(0o755)).unwrap();
        let out = t.0.join("out");
        let script = format!("echo \"$0 $(readlink /proc/$$/exe)\" > {}", out.display());
        let args = [OsStr::new("-c"), OsStr::new(&script)];
        // Another build at the target: refused, nothing runs.
        assert!(launch_verified(&tx.target_path, &sha(b"old"), &args).is_err());
        // The expected build: run from the checked descriptor, as `target`.
        launch_verified(&tx.target_path, &sha(&sh), &args).unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        while !fs::read_to_string(&out).is_ok_and(|s| s.ends_with('\n')) {
            assert!(Instant::now() < end, "the launched build never ran");
            std::thread::sleep(Duration::from_millis(20));
        }
        let t = tx.target_path.display();
        assert_eq!(fs::read_to_string(&out).unwrap(), format!("{t} {t}\n"));
    }

    #[test]
    fn mountinfo_parsing() {
        let info = "36 35 98:0 /mnt1 /mnt\\040with\\040space rw,noatime master:1 - ext3 /dev/root rw\n\
                    99 22 0:55 / /tmp/.mount_OtoAbC ro,nosuid,nodev - fuse.Oto.AppImage Oto.AppImage ro\n";
        let m = parse_mountinfo(info);
        assert_eq!(m[0].0, PathBuf::from("/mnt with space"));
        assert_eq!(m[0].1, "ext3");
        assert_eq!(m[1].0, PathBuf::from("/tmp/.mount_OtoAbC"));
        assert_eq!(m[1].1, "fuse.Oto.AppImage");
        assert_eq!(mount_type_at(Path::new("/proc")).as_deref(), Some("proc"));
        assert!(wait_unmounted(
            &PathBuf::from("/no/such/mount"),
            Duration::ZERO
        ));
    }

    #[test]
    fn this_process_is_identified_and_never_signalled_by_mistake() {
        let me = ProcId::current();
        // Our APPIMAGE (if any) is not this path.
        let target = Path::new("/nonexistent/Oto.AppImage");
        assert!(!runs_appimage(me, target));
        assert_eq!(proc_uids(me.pid), Some((euid(), euid())));
        assert!(proc_environ(me.pid).is_some());
        // A sleeping child that is not an AppImage of `target` is left alone.
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let who = ProcId {
            pid: child.id(),
            start_ticks: us::proc_start_ticks(child.id()),
        };
        assert!(!terminate_verified(who, target, Duration::from_millis(100)));
        assert!(crate::update_recovery::sys::pid_alive(who.pid));
        // With APPIMAGE pointing at the target it is ours: stopped through the pidfd.
        let mut child2 = std::process::Command::new("sleep")
            .arg("30")
            .env("APPIMAGE", target)
            .spawn()
            .unwrap();
        let who2 = ProcId {
            pid: child2.id(),
            start_ticks: us::proc_start_ticks(child2.id()),
        };
        // `spawn` returns once the child's new image is mapped, but its environment only shows
        // in /proc a moment later (the ELF loader sets it up): wait for it.
        let end = Instant::now() + Duration::from_secs(5);
        while proc_env_var(who2.pid, "APPIMAGE").is_none() {
            assert!(
                Instant::now() < end,
                "the child's environment never appeared"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(runs_appimage(who2, target));
        // A wrong start time (PID reuse) is not it.
        let reused = ProcId {
            start_ticks: who2.start_ticks.map(|t| t + 1),
            ..who2
        };
        assert!(!runs_appimage(reused, target));
        assert!(!terminate_verified(
            reused,
            target,
            Duration::from_millis(100)
        ));
        assert!(terminate_verified(who2, target, Duration::from_secs(2)));
        let _ = child2.wait();
        // A zombie counts as gone.
        assert!(!crate::update_recovery::sys::pid_alive(who2.pid));
        let _ = child.kill();
        let _ = child.wait();
    }
}
