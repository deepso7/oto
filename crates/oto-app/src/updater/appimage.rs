//! Which AppImage this process runs from, proven by the kernel (Plan 0005, Decision 6), and the
//! Linux staging of an update next to it.
//!
//! The pinned, patched `type2-runtime` (packaging/linux/type2-runtime-oto-appimage-fd.patch)
//! opens the AppImage once, mounts exactly that descriptor's inode with FUSE, and passes an
//! `O_RDONLY` duplicate to the payload as `OTO_APPIMAGE_FD=<n>`. As the very first thing in
//! `main`, before any thread exists, [`capture_handoff_and_seal_fds`] records that inode's
//! `(st_dev, st_ino)`, closes the descriptor, removes the variable, and marks every inherited
//! descriptor (the runtime's keepalive pipe among them) close-on-exec, so this process keeps the
//! FUSE mount alive while no child (`xdg-open`, the update helper, a relaunched app) ever does.
//!
//! [`verify_appimage_backing`] then opens `$APPIMAGE` once with `O_NOFOLLOW` and accepts it only
//! if that descriptor's inode is the recorded one and this executable runs from a FUSE-mounted
//! `$APPDIR`; its digest is computed from the same descriptor. Without the handoff
//! (`--appimage-extract-and-run`, `APPIMAGE_EXTRACT_AND_RUN=1`, a plain binary, a stock runtime)
//! nothing is verified, and the install is only ever notified about updates.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::RawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use oto_engine::update_linux;
use oto_engine::update_state::durable;

use super::verify::StagedUpdate;

/// The environment variable the patched runtime hands the backing-image descriptor in.
pub const HANDOFF_VAR: &str = "OTO_APPIMAGE_FD";

/// `CLOSE_RANGE_CLOEXEC` (`linux/close_range.h`).
const CLOSE_RANGE_CLOEXEC: libc::c_uint = 1 << 2;

/// `(st_dev, st_ino)` of the AppImage the runtime mounted for this process.
static HANDOFF: OnceLock<(u64, u64)> = OnceLock::new();

#[cfg(test)]
thread_local! {
    /// Tests stand in for the runtime's handoff (`Some(None)`: no handoff).
    static HANDOFF_OVERRIDE: std::cell::Cell<Option<Option<(u64, u64)>>> =
        const { std::cell::Cell::new(None) };
    /// Tests stand in for "this executable runs from a FUSE-mounted `$APPDIR`".
    static FUSE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pretends (on this thread) that the runtime handed over `id`, and whether this process runs
/// from a FUSE-mounted `$APPDIR`. Tests only.
#[cfg(test)]
pub(crate) fn fake_handoff(id: Option<(u64, u64)>, fuse: bool) {
    HANDOFF_OVERRIDE.with(|h| h.set(Some(id)));
    FUSE_OVERRIDE.with(|f| f.set(Some(fuse)));
}

/// Drops this thread's [`fake_handoff`] overrides, so the real (process-wide) handoff and
/// `$APPDIR` check apply again. Tests only.
#[cfg(test)]
pub(crate) fn clear_fake_handoff() {
    HANDOFF_OVERRIDE.with(|h| h.set(None));
    FUSE_OVERRIDE.with(|f| f.set(None));
}

/// Calls [`clear_fake_handoff`] when dropped, also when the test panics, so later tests on the
/// same worker thread see the real environment. Create one before any [`fake_handoff`].
#[cfg(test)]
#[must_use]
pub(crate) struct FakeHandoffGuard(());

#[cfg(test)]
impl FakeHandoffGuard {
    pub(crate) fn new() -> Self {
        Self(())
    }
}

#[cfg(test)]
impl Drop for FakeHandoffGuard {
    fn drop(&mut self) {
        clear_fake_handoff();
    }
}

#[cfg(test)]
thread_local! {
    /// How many times this thread hashed a backing AppImage. Tests only.
    pub(crate) static HASHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Takes over the runtime's handoff and seals inherited descriptors. **Call first in `main`,
/// before any thread is spawned**: it removes an environment variable, which is only sound
/// while this is the only thread.
///
/// 1. `OTO_APPIMAGE_FD=<n>` (n ≥ 3, a regular file): records its `(st_dev, st_ino)`, closes
///    it, and removes the variable (also when it is malformed, so no child sees it).
/// 2. `close_range(3, ~0, CLOSE_RANGE_CLOEXEC)` (Linux 5.11+; a `/proc/self/fd` walk setting
///    `FD_CLOEXEC` otherwise): every inherited descriptor stays open here but closes in every
///    child on `exec`.
pub fn capture_handoff_and_seal_fds() {
    if let Some(v) = std::env::var_os(HANDOFF_VAR) {
        if let Some(fd) = v.to_str().and_then(|s| s.parse::<RawFd>().ok())
            && let Some(id) = take_handoff_fd(fd)
        {
            let _ = HANDOFF.set(id);
        }
        // SAFETY: called first in `main`, while this is the only thread (see above), so
        // nothing reads the environment concurrently.
        unsafe { std::env::remove_var(HANDOFF_VAR) };
    }
    seal_inherited_fds();
}

/// `fstat`s and closes the handed-over descriptor: its identity if it is a regular file.
fn take_handoff_fd(fd: RawFd) -> Option<(u64, u64)> {
    if fd < 3 {
        return None;
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: valid out-pointer; fstat on an arbitrary number is harmless (EBADF).
    let ok = unsafe { libc::fstat(fd, &mut st) } == 0;
    // SAFETY: the runtime gave this descriptor to us alone; nothing else in this process uses it.
    unsafe { libc::close(fd) };
    (ok && st.st_mode & libc::S_IFMT == libc::S_IFREG).then_some((st.st_dev, st.st_ino))
}

/// Marks every descriptor from 3 up close-on-exec.
pub fn seal_inherited_fds() {
    // SAFETY: plain syscall; no memory is passed.
    let r = unsafe {
        libc::syscall(
            libc::SYS_close_range,
            3 as libc::c_uint,
            libc::c_uint::MAX,
            CLOSE_RANGE_CLOEXEC,
        )
    };
    if r == 0 {
        return;
    }
    // Older kernels: walk /proc/self/fd.
    let Ok(rd) = fs::read_dir("/proc/self/fd") else {
        return;
    };
    let fds: Vec<RawFd> = rd
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse().ok())
        .filter(|&fd| fd >= 3)
        .collect();
    for fd in fds {
        // SAFETY: fcntl on a descriptor number; harmless if it is already closed.
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFD);
            if flags >= 0 {
                libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
            }
        }
    }
}

/// The identity the runtime handed over, if any.
pub fn handoff_identity() -> Option<(u64, u64)> {
    #[cfg(test)]
    if let Some(o) = HANDOFF_OVERRIDE.with(|h| h.get()) {
        return o;
    }
    HANDOFF.get().copied()
}

/// This executable runs from inside `$APPDIR`, and `$APPDIR` is a FUSE mount.
fn runs_from_fuse_appdir() -> bool {
    #[cfg(test)]
    if let Some(f) = FUSE_OVERRIDE.with(|f| f.get()) {
        return f;
    }
    runs_from_fuse_appdir_real()
}

fn runs_from_fuse_appdir_real() -> bool {
    let Some(appdir) = std::env::var_os("APPDIR").map(PathBuf::from) else {
        return false;
    };
    let exe = std::env::current_exe().ok();
    exe.is_some_and(|e| e.starts_with(&appdir))
        && update_linux::mount_type_at(&appdir).is_some_and(|t| t.starts_with("fuse"))
}

/// The AppImage this process provably runs from, opened once.
#[derive(Debug)]
pub struct Backing {
    /// Its canonical path (`$APPIMAGE`).
    pub path: PathBuf,
    /// The one `O_NOFOLLOW` descriptor every check and the digest go through.
    pub file: File,
    pub meta: fs::Metadata,
}

impl Backing {
    /// SHA-256 of the file, read through the verified descriptor (no second open by path).
    pub fn sha256(&self) -> io::Result<String> {
        #[cfg(test)]
        HASHES.with(|h| h.set(h.get() + 1));
        update_linux::sha256_fd(&self.file)
    }
}

/// Whether `path` is the AppImage this process runs from:
///
/// 1. it is absolute and canonical, and opens (`O_RDONLY | O_NOFOLLOW`) as a regular file;
/// 2. that descriptor's `(st_dev, st_ino)` is the one the runtime handed over
///    ([`handoff_identity`]);
/// 3. this executable runs from inside a FUSE-mounted `$APPDIR` (supporting check).
///
/// The returned [`Backing`] keeps the descriptor for the digest. `None` in extract-and-run
/// mode (no handoff).
pub fn verify_appimage_backing(path: &Path) -> Option<Backing> {
    let handoff = handoff_identity()?;
    if !path.is_absolute() || fs::canonicalize(path).ok()? != path {
        return None;
    }
    let file = update_linux::open_nofollow(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || (meta.dev(), meta.ino()) != handoff {
        return None;
    }
    if !runs_from_fuse_appdir() {
        return None;
    }
    Some(Backing {
        path: path.to_path_buf(),
        file,
        meta,
    })
}

/// [`verify_appimage_backing`] of `$APPIMAGE`.
pub fn current_backing() -> Option<Backing> {
    let p = PathBuf::from(std::env::var_os("APPIMAGE")?);
    verify_appimage_backing(&p)
}

/// The canonical path of the AppImage this process provably runs from, verified exactly like
/// [`current_backing`] (handed-over inode, FUSE `$APPDIR`) but without reading the file: for
/// callers that need only the path (startup recovery), not the multi-megabyte digest. `None`
/// when this process isn't a verified AppImage.
pub fn current_backing_path() -> Option<PathBuf> {
    backing_path_of(Path::new(&std::env::var_os("APPIMAGE")?))
}

/// `path` if [`verify_appimage_backing`] accepts it. Opens and `fstat`s it; never reads it.
pub(crate) fn backing_path_of(path: &Path) -> Option<PathBuf> {
    verify_appimage_backing(path).map(|b| b.path)
}

/// Whether `dir`'s filesystem supports `renameat2(RENAME_EXCHANGE)`: exchanges two fresh probe
/// files there and removes them.
pub fn exchange_supported(dir: &Path) -> bool {
    let Ok(n) = oto_engine::Nonce::random() else {
        return false;
    };
    let a = dir.join(format!(".Oto-probe-{n}-a"));
    let b = dir.join(format!(".Oto-probe-{n}-b"));
    let mk = |p: &Path| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(p)
    };
    let ok = mk(&a).is_ok() && mk(&b).is_ok() && update_linux::rename_exchange(&a, &b).is_ok();
    let _ = fs::remove_file(&a);
    let _ = fs::remove_file(&b);
    ok
}

/// Writes the verified update next to the installed AppImage as `staging`
/// (`.Oto-update-<nonce>`): created with `O_CREAT | O_EXCL | O_NOFOLLOW`, mode `0755`, filled
/// from the cached copy re-verified through one `O_NOFOLLOW` descriptor (size, ELF/AppImage
/// magic and SHA-256, [`oto_sign::verify_appimage`]), checked again as written, then the file
/// and its folder are synced. A failure removes the partial copy.
pub fn stage_appimage(staged: &StagedUpdate, staging: &Path) -> Result<(), String> {
    let info = &staged.info;
    let src = oto_sign::verify_appimage(&staged.cached_app_path, &info.sha256, info.size)
        .map_err(|e| format!("The downloaded update is no longer valid: {e}"))?;
    let dir = staging.parent().ok_or("Oto isn\u{2019}t in a folder.")?;
    let res = (|| -> io::Result<()> {
        let mut dst = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .mode(update_linux::APPIMAGE_MODE)
            .open(staging)?;
        dst.set_permissions(fs::Permissions::from_mode(update_linux::APPIMAGE_MODE))?;
        let digest = update_linux::copy_hashing(src.file(), &mut dst)?;
        if digest != info.sha256.to_ascii_lowercase() {
            return Err(io::Error::other(
                "the copy doesn\u{2019}t match the download",
            ));
        }
        durable::sync_file(&dst, staging)?;
        drop(dst);
        durable::sync_dir(dir)
    })();
    if let Err(e) = res {
        if e.kind() != io::ErrorKind::AlreadyExists {
            let _ = fs::remove_file(staging);
        }
        return Err(format!("Couldn\u{2019}t copy the update next to Oto: {e}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_handoff_is_taken_once_and_only_from_a_regular_file() {
        let dir = std::env::temp_dir().join(format!("oto-handoff-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let f = dir.join("img");
        fs::write(&f, "x").unwrap();
        let file = File::open(&f).unwrap();
        let m = file.metadata().unwrap();
        let fd = std::os::fd::IntoRawFd::into_raw_fd(file);
        assert_eq!(take_handoff_fd(fd), Some((m.dev(), m.ino())));
        // Closed: a second fstat fails.
        assert_eq!(unsafe { libc::fcntl(fd, libc::F_GETFD) }, -1);
        // Stdio and directories never count.
        assert_eq!(take_handoff_fd(1), None);
        assert!(
            unsafe { libc::fcntl(1, libc::F_GETFD) } >= 0,
            "stdout stays open"
        );
        let d = std::os::fd::IntoRawFd::into_raw_fd(File::open(&dir).unwrap());
        assert_eq!(take_handoff_fd(d), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sealing_marks_inherited_descriptors_close_on_exec() {
        let mut fds = [0; 2];
        // A pipe without O_CLOEXEC, like the runtime's keepalive pipe.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let flags = |fd| unsafe { libc::fcntl(fd, libc::F_GETFD) };
        assert_eq!(flags(fds[0]) & libc::FD_CLOEXEC, 0);
        seal_inherited_fds();
        assert_ne!(flags(fds[0]) & libc::FD_CLOEXEC, 0);
        assert_ne!(flags(fds[1]) & libc::FD_CLOEXEC, 0);
        // Still open here.
        assert!(flags(fds[0]) >= 0);
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
        // Stdio is untouched.
        assert_eq!(flags(2) & libc::FD_CLOEXEC, 0);
    }

    #[test]
    fn backing_needs_the_handed_over_inode_and_a_fuse_appdir() {
        let dir = std::env::temp_dir().join(format!("oto-backing-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let img = dir.join("Oto.AppImage");
        fs::write(&img, "image").unwrap();
        let m = fs::metadata(&img).unwrap();
        let id = (m.dev(), m.ino());

        let _guard = FakeHandoffGuard::new();
        fake_handoff(Some(id), true);
        let b = verify_appimage_backing(&img).expect("the handed-over inode");
        assert_eq!(b.path, img);
        assert_eq!(b.sha256().unwrap().len(), 64);
        // Without the FUSE mount (e.g. extracted), or without any handoff: not verified.
        fake_handoff(Some(id), false);
        assert!(verify_appimage_backing(&img).is_none());
        fake_handoff(None, true);
        assert!(verify_appimage_backing(&img).is_none());
        // Another file, a symlink to it, a relative or non-canonical path: never.
        fake_handoff(Some(id), true);
        let other = dir.join("Other.AppImage");
        fs::write(&other, "image").unwrap();
        assert!(verify_appimage_backing(&other).is_none());
        let link = dir.join("Link.AppImage");
        std::os::unix::fs::symlink(&img, &link).unwrap();
        assert!(verify_appimage_backing(&link).is_none());
        assert!(verify_appimage_backing(Path::new("Oto.AppImage")).is_none());
        assert!(verify_appimage_backing(&dir.join("x/../Oto.AppImage")).is_none());
        // Replaced by a new file at the same path (an update swapped in): no longer ours.
        fs::remove_file(&img).unwrap();
        fs::write(&img, "image").unwrap();
        let m2 = fs::metadata(&img).unwrap();
        if (m2.dev(), m2.ino()) != id {
            assert!(verify_appimage_backing(&img).is_none());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_guard_restores_the_real_handoff() {
        let real = (HANDOFF.get().copied(), runs_from_fuse_appdir_real());
        {
            let _guard = FakeHandoffGuard::new();
            fake_handoff(Some((1, 2)), true);
            assert_eq!(handoff_identity(), Some((1, 2)));
            assert!(runs_from_fuse_appdir());
        }
        assert_eq!(HANDOFF_OVERRIDE.with(|h| h.get()), None);
        assert_eq!(FUSE_OVERRIDE.with(|f| f.get()), None);
        assert_eq!((handoff_identity(), runs_from_fuse_appdir()), real);
    }

    #[test]
    fn exchange_is_probed_without_leftovers() {
        let dir = std::env::temp_dir().join(format!("oto-xprobe-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert!(
            exchange_supported(&dir),
            "tmpfs/ext4/btrfs support RENAME_EXCHANGE"
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        assert!(!exchange_supported(&dir.join("missing")));
        let _ = fs::remove_dir_all(&dir);
    }
}
