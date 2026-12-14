// SPDX-License-Identifier: MIT OR Apache-2.0
//! The single-file verifier for Linux AppImage update assets (`Oto-<version>-linux-<arch>.AppImage`).
//!
//! An AppImage is installed as one file, so unlike the macOS `.zip` there is nothing to unpack:
//! the signed manifest's `sha256` binds the exact AppImage bytes to `manifest.version`. This
//! module checks, all on one open descriptor (no pathname re-use after the first open):
//!
//! - the path is a regular file, not a symlink (`lstat` + `O_NOFOLLOW`), and the descriptor
//!   opened is the same inode `lstat` saw;
//! - its size is exactly `expected_size`, within `1..=MAX_ARCHIVE_BYTES`;
//! - it starts with the ELF magic `\x7fELF` and carries the AppImage type-2 magic `AI\x02`
//!   at offset 8;
//! - its SHA-256 is `expected_sha256`.
//!
//! The verified descriptor is returned ([`VerifiedAppImage`]) so the caller can `fchmod` it to
//! `0755` ([`VerifiedAppImage::set_executable`]) and link or copy exactly those bytes into
//! place.

use std::fs::{self, File, OpenOptions};
use std::io::{Seek as _, SeekFrom};
use std::os::unix::fs::{FileExt as _, MetadataExt as _, OpenOptionsExt as _, PermissionsExt as _};
use std::path::Path;
use std::sync::atomic::AtomicBool;

use crate::extract::{CANCELLED, is_cancelled, sha256_reader};
use crate::is_sha256_hex;
use crate::manifest::MAX_ARCHIVE_BYTES;

/// ELF identification magic at offset 0.
pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
/// AppImage type-2 magic (`AI\x02`), stored in the ELF `e_ident` padding.
pub const APPIMAGE_TYPE2_MAGIC: [u8; 3] = [0x41, 0x49, 0x02];
/// Offset of [`APPIMAGE_TYPE2_MAGIC`] in the file.
pub const APPIMAGE_MAGIC_OFFSET: usize = 8;
/// The mode an installed AppImage gets.
pub const APPIMAGE_MODE: u32 = 0o755;

/// Bytes [`check_appimage_header`] needs.
pub const APPIMAGE_HEADER_LEN: usize = APPIMAGE_MAGIC_OFFSET + APPIMAGE_TYPE2_MAGIC.len();

// `O_NOFOLLOW` / `O_NONBLOCK` without a libc dependency. `O_NONBLOCK` keeps a FIFO swapped in
// between `lstat` and `open` from blocking the open; it has no effect on regular files.
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    )
))]
const O_NOFOLLOW: i32 = 0o100_000;
#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64"
    ))
))]
const O_NOFOLLOW: i32 = 0o400_000;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly"
))]
const O_NOFOLLOW: i32 = 0x100;

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x",
        target_arch = "loongarch64"
    )
))]
const O_NONBLOCK: i32 = 0o4000;
#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly"
))]
const O_NONBLOCK: i32 = 0x4;
#[cfg(not(any(
    all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "s390x",
            target_arch = "loongarch64"
        )
    ),
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly"
)))]
const O_NONBLOCK: i32 = 0;

/// An AppImage whose size, magic and SHA-256 were checked on this open descriptor, which is
/// rewound to byte 0.
#[derive(Debug)]
pub struct VerifiedAppImage {
    file: File,
    size: u64,
    dev: u64,
    ino: u64,
}

impl VerifiedAppImage {
    /// The verified descriptor (positioned at byte 0 when returned).
    pub fn file(&self) -> &File {
        &self.file
    }

    /// Takes the verified descriptor.
    pub fn into_file(self) -> File {
        self.file
    }

    /// The verified byte size.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// `st_dev` of the verified inode.
    pub fn dev(&self) -> u64 {
        self.dev
    }

    /// `st_ino` of the verified inode.
    pub fn ino(&self) -> u64 {
        self.ino
    }

    /// The current permission bits (`st_mode & 0o7777`) of the verified inode.
    pub fn mode(&self) -> Result<u32, String> {
        Ok(self.file.metadata().map_err(|e| e.to_string())?.mode() & 0o7777)
    }

    /// `fchmod`s the verified inode to [`APPIMAGE_MODE`] (`0755`, clearing setuid/setgid/sticky).
    pub fn set_executable(&self) -> Result<(), String> {
        self.file
            .set_permissions(fs::Permissions::from_mode(APPIMAGE_MODE))
            .map_err(|e| format!("making the AppImage executable: {e}"))?;
        match self.mode()? {
            APPIMAGE_MODE => Ok(()),
            m => Err(format!(
                "AppImage mode is {m:04o} after chmod, expected 0755"
            )),
        }
    }
}

/// Checks the ELF magic at offset 0 and the AppImage type-2 magic at offset 8.
pub fn check_appimage_header(header: &[u8]) -> Result<(), String> {
    if header.len() < APPIMAGE_HEADER_LEN {
        return Err(format!(
            "file is too short to be an AppImage ({} bytes)",
            header.len()
        ));
    }
    if header[..ELF_MAGIC.len()] != ELF_MAGIC {
        return Err("file is not an ELF executable (bad ELF magic)".into());
    }
    if header[APPIMAGE_MAGIC_OFFSET..APPIMAGE_HEADER_LEN] != APPIMAGE_TYPE2_MAGIC {
        return Err("file is not a type-2 AppImage (no AI\\x02 magic at offset 8)".into());
    }
    Ok(())
}

/// Opens `path` without following symlinks and verifies it is a regular, type-2 AppImage of
/// exactly `expected_size` bytes (1..=150 MiB) with SHA-256 `expected_sha256`.
pub fn verify_appimage(
    path: &Path,
    expected_sha256: &str,
    expected_size: u64,
) -> Result<VerifiedAppImage, String> {
    verify_appimage_inner(path, expected_sha256, expected_size, None)
}

/// Like [`verify_appimage`], stopping early with [`CANCELLED`] if `cancel` is set.
pub fn verify_appimage_cancellable(
    path: &Path,
    expected_sha256: &str,
    expected_size: u64,
    cancel: &AtomicBool,
) -> Result<VerifiedAppImage, String> {
    verify_appimage_inner(path, expected_sha256, expected_size, Some(cancel))
}

fn verify_appimage_inner(
    path: &Path,
    expected_sha256: &str,
    expected_size: u64,
    cancel: Option<&AtomicBool>,
) -> Result<VerifiedAppImage, String> {
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    check_expectations(expected_sha256, expected_size)?;
    if is_cancelled(cancel) {
        return Err(CANCELLED.into());
    }
    let link = fs::symlink_metadata(path).map_err(at)?;
    if !link.file_type().is_file() {
        return Err(format!(
            "{} is not a regular file (symlinks are refused)",
            path.display()
        ));
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)
        .map_err(at)?;
    let meta = file.metadata().map_err(at)?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if (meta.dev(), meta.ino()) != (link.dev(), link.ino()) {
        return Err(format!("{} changed while it was opened", path.display()));
    }
    verify_appimage_file(file, expected_sha256, expected_size, cancel)
}

/// Verifies an already-open descriptor (for example the downloader's own `.part` file):
/// regular file, exact size, AppImage header and SHA-256, all read through `file`.
pub fn verify_appimage_file(
    mut file: File,
    expected_sha256: &str,
    expected_size: u64,
    cancel: Option<&AtomicBool>,
) -> Result<VerifiedAppImage, String> {
    let expected_sha256 = check_expectations(expected_sha256, expected_size)?;
    if is_cancelled(cancel) {
        return Err(CANCELLED.into());
    }
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("the AppImage is not a regular file".into());
    }
    if meta.len() != expected_size {
        return Err(format!(
            "AppImage is {} bytes, expected {expected_size}",
            meta.len()
        ));
    }
    let mut header = [0u8; APPIMAGE_HEADER_LEN];
    let n = read_at_most(&file, &mut header)?;
    check_appimage_header(&header[..n])?;
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let (digest, read) = sha256_reader(&mut file, expected_size, cancel).map_err(|e| {
        if is_cancelled(cancel) {
            CANCELLED.to_owned()
        } else {
            format!("reading the AppImage: {e}")
        }
    })?;
    if read != expected_size {
        return Err(format!(
            "AppImage is {read} bytes, expected {expected_size}"
        ));
    }
    if digest != expected_sha256 {
        return Err(format!(
            "AppImage SHA-256 is {digest}, expected {expected_sha256}"
        ));
    }
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    Ok(VerifiedAppImage {
        size: expected_size,
        dev: meta.dev(),
        ino: meta.ino(),
        file,
    })
}

/// Validates the caller's expectations; returns the lowercased digest.
fn check_expectations(expected_sha256: &str, expected_size: u64) -> Result<String, String> {
    let sha = expected_sha256.to_ascii_lowercase();
    if !is_sha256_hex(&sha) {
        return Err(format!("expected SHA-256 '{sha}' is not 64 hex digits"));
    }
    if expected_size == 0 || expected_size > MAX_ARCHIVE_BYTES {
        return Err(format!(
            "expected size {expected_size} is outside 1..={MAX_ARCHIVE_BYTES}"
        ));
    }
    Ok(sha)
}

/// `pread`s up to `buf.len()` bytes from offset 0.
fn read_at_most(file: &File, buf: &mut [u8]) -> Result<usize, String> {
    let mut n = 0;
    while n < buf.len() {
        match file.read_at(&mut buf[n..], n as u64) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(format!("reading the AppImage header: {e}")),
        }
    }
    Ok(n)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::extract::sha256_file;
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    pub(crate) struct TempDir(pub PathBuf);
    impl TempDir {
        pub(crate) fn new() -> Self {
            use std::sync::atomic::AtomicUsize;
            static N: AtomicUsize = AtomicUsize::new(0);
            let p = std::env::temp_dir().join(format!(
                "oto-sign-appimage-test-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A minimal byte string that passes the header checks.
    pub(crate) fn fake_appimage(body: &[u8]) -> Vec<u8> {
        let mut v = vec![
            0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0x41, 0x49, 0x02, 0, 0, 0, 0, 0,
        ];
        v.extend_from_slice(body);
        v
    }

    fn write(t: &TempDir, name: &str, bytes: &[u8]) -> (PathBuf, String, u64) {
        let p = t.0.join(name);
        fs::write(&p, bytes).unwrap();
        let (sha, size) = sha256_file(&p).unwrap();
        (p, sha, size)
    }

    #[test]
    fn accepts_a_valid_appimage() {
        let t = TempDir::new();
        let (p, sha, size) = write(&t, "Oto.AppImage", &fake_appimage(b"payload"));
        fs::set_permissions(&p, fs::Permissions::from_mode(0o600)).unwrap();
        let v = verify_appimage(&p, &sha, size).unwrap();
        assert_eq!(v.size(), size);
        let meta = fs::metadata(&p).unwrap();
        assert_eq!((v.dev(), v.ino()), (meta.dev(), meta.ino()));
        assert_eq!(v.mode().unwrap(), 0o600);
        v.set_executable().unwrap();
        assert_eq!(fs::metadata(&p).unwrap().mode() & 0o7777, 0o755);
        // Rewound to byte 0.
        let mut f = v.into_file();
        let mut first = [0u8; 4];
        std::io::Read::read_exact(&mut f, &mut first).unwrap();
        assert_eq!(first, ELF_MAGIC);
        // Uppercase expected digests are accepted, like the ZIP path.
        verify_appimage(&p, &sha.to_ascii_uppercase(), size).unwrap();
    }

    #[test]
    fn rejects_wrong_sha256() {
        let t = TempDir::new();
        let (p, sha, size) = write(&t, "a", &fake_appimage(b"x"));
        let flipped = if sha.as_bytes()[0] == b'0' { '1' } else { '0' };
        let wrong = format!("{flipped}{}", &sha[1..]);
        let e = verify_appimage(&p, &wrong, size).unwrap_err();
        assert!(e.contains("SHA-256"), "{e}");
        assert!(verify_appimage(&p, "nothex", size).is_err());
    }

    #[test]
    fn rejects_wrong_sizes() {
        let t = TempDir::new();
        let (p, sha, size) = write(&t, "a", &fake_appimage(b"x"));
        assert!(
            verify_appimage(&p, &sha, size + 1)
                .unwrap_err()
                .contains("bytes")
        );
        assert!(
            verify_appimage(&p, &sha, size - 1)
                .unwrap_err()
                .contains("bytes")
        );
        assert!(
            verify_appimage(&p, &sha, 0)
                .unwrap_err()
                .contains("outside")
        );
        assert!(
            verify_appimage(&p, &sha, MAX_ARCHIVE_BYTES + 1)
                .unwrap_err()
                .contains("outside")
        );
        // Empty file.
        let (e, esha, _) = write(&t, "empty", b"");
        assert!(verify_appimage(&e, &esha, 1).is_err());
        // Too short to hold the magic, with matching size and digest.
        let (s, ssha, ssize) = write(&t, "short", &ELF_MAGIC);
        assert!(
            verify_appimage(&s, &ssha, ssize)
                .unwrap_err()
                .contains("too short")
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let t = TempDir::new();
        let mut not_elf = fake_appimage(b"x");
        not_elf[0] = b'M';
        let (p, sha, size) = write(&t, "a", &not_elf);
        assert!(verify_appimage(&p, &sha, size).unwrap_err().contains("ELF"));

        let mut type1 = fake_appimage(b"x");
        type1[10] = 0x01;
        let (p, sha, size) = write(&t, "b", &type1);
        assert!(verify_appimage(&p, &sha, size).unwrap_err().contains("AI"));

        let mut plain_elf = fake_appimage(b"x");
        plain_elf[8..11].copy_from_slice(&[0, 0, 0]);
        let (p, sha, size) = write(&t, "c", &plain_elf);
        assert!(verify_appimage(&p, &sha, size).unwrap_err().contains("AI"));

        assert!(check_appimage_header(&fake_appimage(b"")).is_ok());
        assert!(check_appimage_header(&[0x7f, b'E', b'L', b'F']).is_err());
    }

    #[test]
    fn rejects_symlinks_and_non_files() {
        let t = TempDir::new();
        let (p, sha, size) = write(&t, "real", &fake_appimage(b"x"));
        let link = t.0.join("link");
        std::os::unix::fs::symlink(&p, &link).unwrap();
        let e = verify_appimage(&link, &sha, size).unwrap_err();
        assert!(e.contains("not a regular file"), "{e}");
        // A dangling symlink too.
        let dangling = t.0.join("dangling");
        std::os::unix::fs::symlink(t.0.join("missing"), &dangling).unwrap();
        assert!(verify_appimage(&dangling, &sha, size).is_err());
        // A directory.
        assert!(verify_appimage(&t.0, &sha, size).is_err());
        // Missing.
        assert!(verify_appimage(&t.0.join("missing"), &sha, size).is_err());
    }

    #[test]
    fn o_nofollow_refuses_a_symlink_on_open() {
        let t = TempDir::new();
        let (p, _, _) = write(&t, "real", &fake_appimage(b"x"));
        let link = t.0.join("link");
        std::os::unix::fs::symlink(&p, &link).unwrap();
        let r = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(&link);
        assert!(r.is_err(), "O_NOFOLLOW must refuse the symlink");
        OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(&p)
            .unwrap();
    }

    #[test]
    fn verifies_an_open_descriptor_and_cancels() {
        let t = TempDir::new();
        let (p, sha, size) = write(&t, "a", &fake_appimage(&[7u8; 300_000]));
        let f = File::open(&p).unwrap();
        verify_appimage_file(f, &sha, size, None).unwrap();
        let cancel = AtomicBool::new(true);
        assert_eq!(
            verify_appimage_cancellable(&p, &sha, size, &cancel).unwrap_err(),
            CANCELLED
        );
        cancel.store(false, Ordering::Release);
        verify_appimage_cancellable(&p, &sha, size, &cancel).unwrap();
    }
}
