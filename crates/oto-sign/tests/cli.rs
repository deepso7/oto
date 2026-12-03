// SPDX-License-Identifier: MIT OR Apache-2.0
//! End-to-end tests of the `oto-sign` binary as release CI drives it: `make-payload` (macOS, as
//! `scripts/macos/release.sh` calls it, and Linux fragments), `merge-payload`, `sign`, `verify`
//! and `verify-appimage`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use oto_sign::manifest::{PLATFORM_LINUX_X86_64_APPIMAGE, PLATFORM_MACOS, REPO};
use oto_sign::{PayloadFragment, UpdateManifest};

const BIN: &str = env!("CARGO_BIN_EXE_oto-sign");
const TS: &str = "2026-11-27T00:00:00Z";

struct TempDir(PathBuf);
impl TempDir {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("oto-sign-cli-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut c = Command::new(BIN);
    c.args(args).env_remove("OTO_UPDATE_SIGNING_KEY");
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().unwrap()
}

#[track_caller]
fn ok(args: &[&str], env: &[(&str, &str)]) -> String {
    let o = run(args, env);
    assert!(
        o.status.success(),
        "{args:?} failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

#[track_caller]
fn fails(args: &[&str], env: &[(&str, &str)]) -> String {
    let o = run(args, env);
    assert_eq!(o.status.code(), Some(2), "{args:?} should fail");
    String::from_utf8(o.stderr).unwrap()
}

fn appimage_bytes() -> Vec<u8> {
    let mut v = vec![
        0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0x41, 0x49, 0x02, 0, 0, 0, 0, 0,
    ];
    v.extend_from_slice(&[0x5a; 4096]);
    v
}

/// Writes the two release assets and returns (zip, appimage) paths.
fn assets(t: &TempDir, version: &str) -> (String, String) {
    let zip = t.path(&format!("Oto-{version}-macos.zip"));
    fs::write(
        &zip,
        b"PK\x03\x04 not really a zip, make-payload only hashes it",
    )
    .unwrap();
    let img = t.path(&format!("Oto-{version}-x86_64.AppImage"));
    fs::write(&img, appimage_bytes()).unwrap();
    (zip, img)
}

/// `make-payload` exactly as scripts/macos/release.sh runs it.
fn mac_payload(t: &TempDir, zip: &str, version: &str, out: &str) -> String {
    ok(
        &[
            "make-payload",
            "--version",
            version,
            "--zip",
            zip,
            "--driver-version",
            "7",
            "--min-driver-version",
            "5",
            "--min-os",
            "12.0",
            "--published-at",
            TS,
            "--out",
            &t.path(out),
        ],
        &[],
    )
}

fn linux_payload(t: &TempDir, img: &str, version: &str, out: &str) -> String {
    ok(
        &[
            "make-payload",
            "--version",
            version,
            "--platform",
            PLATFORM_LINUX_X86_64_APPIMAGE,
            "--asset",
            img,
            "--min-os",
            "2.39",
            "--published-at",
            "2026-11-27T00:09:00Z",
            "--out",
            &t.path(out),
        ],
        &[],
    )
}

fn keypair() -> (String, String) {
    let seed = [3u8; 32];
    let public = oto_sign::envelope::public_key(&seed);
    (
        format!("2026-11:{}", B64.encode(seed)),
        format!("2026-11:{}", B64.encode(public)),
    )
}

#[test]
fn macos_make_payload_is_unchanged() {
    let t = TempDir::new("mac");
    let (zip, _) = assets(&t, "0.1.0");
    let stdout = mac_payload(&t, &zip, "0.1.0", "p.json");
    let written = fs::read_to_string(t.path("p.json")).unwrap();
    assert_eq!(stdout, written);
    // Same key order and shape as every manifest released so far.
    let keys: Vec<_> = written
        .lines()
        .filter(|l| l.starts_with("  \""))
        .map(|l| l.trim().split('"').nth(1).unwrap().to_owned())
        .collect();
    assert_eq!(
        keys,
        [
            "schema",
            "version",
            "published_at",
            "notes_url",
            "driver_version",
            "min_driver_version",
            "platforms"
        ]
    );
    let m = UpdateManifest::parse(written.as_bytes()).unwrap();
    assert_eq!((m.driver_version, m.min_driver_version), (7, 5));
    assert_eq!(
        m.platforms[PLATFORM_MACOS].url,
        "https://github.com/deepso7/oto/releases/download/v0.1.0/Oto-0.1.0-macos.zip"
    );
    // macOS still requires the driver revisions.
    let e = fails(
        &[
            "make-payload",
            "--version",
            "0.1.0",
            "--zip",
            &zip,
            "--min-os",
            "12.0",
            "--out",
            &t.path("x.json"),
        ],
        &[],
    );
    assert!(e.contains("--driver-version is required"), "{e}");
}

#[test]
fn linux_fragment_has_no_driver_revisions() {
    let t = TempDir::new("linux");
    let (_, img) = assets(&t, "0.1.0");
    let out = linux_payload(&t, &img, "0.1.0", "l.json");
    assert!(!out.contains("driver_version"), "{out}");
    let f = PayloadFragment::parse_for_repo(out.as_bytes(), REPO).unwrap();
    let a = &f.platforms[PLATFORM_LINUX_X86_64_APPIMAGE];
    assert_eq!(a.size, appimage_bytes().len() as u64);
    assert!(a.url.ends_with("/v0.1.0/Oto-0.1.0-x86_64.AppImage"));
    // A fragment alone can't be signed: clients need the driver revisions.
    let (secret, _) = keypair();
    let e = fails(
        &[
            "sign",
            "--payload",
            &t.path("l.json"),
            "--out",
            &t.path("u.json"),
        ],
        &[("OTO_UPDATE_SIGNING_KEY", &secret)],
    );
    assert!(e.contains("manifest"), "{e}");

    // Not an AppImage: refused before anything is written.
    let bad = t.path("Oto-0.1.0-x86_64.AppImage.bad");
    fs::write(&bad, b"\x7fELF\x02\x01\x01\x00\x00\x00\x00 plain elf").unwrap();
    let e = fails(
        &[
            "make-payload",
            "--version",
            "0.1.0",
            "--platform",
            PLATFORM_LINUX_X86_64_APPIMAGE,
            "--asset",
            &bad,
            "--min-os",
            "2.39",
            "--out",
            &t.path("bad.json"),
        ],
        &[],
    );
    assert!(e.contains("AppImage"), "{e}");
    assert!(!Path::new(&t.path("bad.json")).exists());
    // --zip and --asset together.
    let e = fails(
        &[
            "make-payload",
            "--version",
            "0.1.0",
            "--zip",
            &img,
            "--asset",
            &img,
            "--min-os",
            "2.39",
            "--out",
            &t.path("x.json"),
        ],
        &[],
    );
    assert!(e.contains("not both"), "{e}");
}

#[test]
fn merge_sign_verify_round_trip() {
    let t = TempDir::new("merge");
    let (zip, img) = assets(&t, "0.1.0");
    mac_payload(&t, &zip, "0.1.0", "mac.json");
    linux_payload(&t, &img, "0.1.0", "linux.json");
    let merged = ok(
        &[
            "merge-payload",
            "--fragment",
            &t.path("linux.json"),
            "--fragment",
            &t.path("mac.json"),
            "--out",
            &t.path("update-payload.json"),
        ],
        &[],
    );
    let m = UpdateManifest::parse(merged.as_bytes()).unwrap();
    assert_eq!((m.driver_version, m.min_driver_version), (7, 5));
    assert_eq!(m.published_at, "2026-11-27T00:09:00Z");
    assert_eq!(m.platforms.len(), 2);

    let (secret, public) = keypair();
    ok(
        &[
            "sign",
            "--payload",
            &t.path("update-payload.json"),
            "--out",
            &t.path("update.json"),
        ],
        &[("OTO_UPDATE_SIGNING_KEY", &secret)],
    );
    let verified = ok(
        &[
            "verify",
            "--envelope",
            &t.path("update.json"),
            "--repo",
            REPO,
            "--pubkey",
            &public,
        ],
        &[],
    );
    assert_eq!(verified, merged);
    ok(
        &[
            "verify",
            "--envelope",
            &t.path("update.json"),
            "--key-env",
            "K",
        ],
        &[("K", &secret)],
    );

    // The signed AppImage digest verifies the asset itself.
    let a = &m.platforms[PLATFORM_LINUX_X86_64_APPIMAGE];
    let size = a.size.to_string();
    let out = ok(
        &[
            "verify-appimage",
            "--appimage",
            &img,
            "--expected-sha256",
            &a.sha256,
            "--expected-size",
            &size,
        ],
        &[],
    );
    assert_eq!(out.trim(), img);
    let e = fails(
        &[
            "verify-appimage",
            "--appimage",
            &zip,
            "--expected-sha256",
            &a.sha256,
            "--expected-size",
            &size,
        ],
        &[],
    );
    assert!(e.contains("bytes") || e.contains("ELF"), "{e}");
}

#[test]
fn merge_payload_rejects_mismatches() {
    let t = TempDir::new("reject");
    let (zip, img) = assets(&t, "0.1.0");
    let (_, img2) = assets(&t, "0.1.1");
    mac_payload(&t, &zip, "0.1.0", "mac.json");
    linux_payload(&t, &img, "0.1.0", "linux.json");
    linux_payload(&t, &img2, "0.1.1", "linux-next.json");
    let merge = |frags: &[&str]| {
        let mut args = vec!["merge-payload".to_owned()];
        for f in frags {
            args.push("--fragment".into());
            args.push(t.path(f));
        }
        args.extend(["--out".into(), t.path("out.json")]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        fails(&args, &[])
    };
    assert!(merge(&["mac.json", "linux-next.json"]).contains("version"));
    assert!(merge(&["mac.json", "mac.json"]).contains("appears in"));
    assert!(merge(&["linux.json"]).contains("no fragment carries"));

    // Release URL from the wrong tag.
    let mut v: serde_json::Value =
        serde_json::from_slice(&fs::read(t.path("linux.json")).unwrap()).unwrap();
    v["notes_url"] = "https://github.com/deepso7/oto/releases/tag/v0.1.1".into();
    fs::write(t.path("tag.json"), v.to_string()).unwrap();
    assert!(merge(&["mac.json", "tag.json"]).contains("notes_url"));

    // Conflicting driver revisions.
    let mut v: serde_json::Value =
        serde_json::from_slice(&fs::read(t.path("linux.json")).unwrap()).unwrap();
    v["driver_version"] = 9.into();
    v["min_driver_version"] = 5.into();
    fs::write(t.path("drv.json"), v.to_string()).unwrap();
    assert!(merge(&["mac.json", "drv.json"]).contains("driver_version"));

    fs::write(t.path("junk.json"), b"{not json").unwrap();
    assert!(merge(&["mac.json", "junk.json"]).contains("invalid payload JSON"));
    assert!(merge(&["mac.json", "missing.json"]).contains("missing.json"));
    let e = fails(&["merge-payload", "--out", &t.path("out.json")], &[]);
    assert!(e.contains("--fragment"), "{e}");
    assert!(!Path::new(&t.path("out.json")).exists());
}
