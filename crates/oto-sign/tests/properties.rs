// SPDX-License-Identifier: MIT OR Apache-2.0
//! Property-based tests for `oto-sign` using `tear-pbt`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{Cursor, Write as _};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use oto_sign::envelope::{TrustedKey, VerifyError, public_key, sign_envelope, verify_envelope};
use oto_sign::extract::{
    APP_DIR, extract_verified_zip, inspect_zip_uncompressed_total, sha256_file,
};
use oto_sign::manifest::{
    MAX_ENVELOPE_BYTES, MAX_EXTRACTED_BYTES, PLATFORM_LINUX_X86_64_APPIMAGE, PLATFORM_MACOS,
    PayloadFragment, PlatformAsset, REPO, SCHEMA, UpdateManifest, asset_url_prefix,
    merge_fragments, notes_url, validate_manifest_url, validate_redirect_url,
};
use oto_sign::{OsVersion, SemVer};
use tear_pbt::r#gen as g;
use tear_pbt::prelude::*;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

// ---------------------------------------------------------------------------
// 1. SemVer & OsVersion properties
// ---------------------------------------------------------------------------

fn gen_version_part() -> Gen<u64> {
    g::frequency([
        (4, g::u64_range(0..=4)),
        (
            1,
            g::constant_from([
                0,
                1,
                9,
                10,
                99,
                100,
                u32::MAX as u64,
                u64::MAX - 1,
                u64::MAX,
            ]),
        ),
    ])
}

#[derive(Clone, Debug, Arbitrary)]
struct VersionParts {
    #[arbitrary(with = gen_version_part())]
    major: u64,
    #[arbitrary(with = gen_version_part())]
    minor: u64,
    #[arbitrary(with = gen_version_part())]
    patch: u64,
}

#[derive(Clone, Debug, Arbitrary)]
struct SmallVersion {
    #[arbitrary(with = g::u64_range(0..=2))]
    major: u64,
    #[arbitrary(with = g::u64_range(0..=2))]
    minor: u64,
    #[arbitrary(with = g::u64_range(0..=2))]
    patch: u64,
}

#[tear_pbt::test(runs = 200)]
fn semver_and_os_version_roundtrip(cx: &mut PropCx<'_>, parts: VersionParts) {
    let v = SemVer {
        major: parts.major,
        minor: parts.minor,
        patch: parts.patch,
    };
    if v.major == u64::MAX || v.minor == u64::MAX || v.patch == u64::MAX {
        cx.collect("u64_max_boundary");
    } else if v.major == 0 && v.minor == 0 && v.patch == 0 {
        cx.collect("all_zero");
    } else {
        cx.collect("ordinary");
    }

    let formatted = v.to_string();
    prop_assert_eq!(formatted.parse::<SemVer>(), Ok(v));
    prop_assert_eq!(SemVer::parse_tag(&format!("v{formatted}")), Ok(v));
    prop_assert!(
        SemVer::parse_tag(&formatted).is_err(),
        "parse_tag must require leading 'v': {formatted}"
    );

    let os = OsVersion {
        major: parts.major,
        minor: parts.minor,
        patch: parts.patch,
    };
    let os_str = os.to_string();
    prop_assert_eq!(os_str.parse::<OsVersion>(), Ok(os));

    let two_part = format!("{}.{}", parts.major, parts.minor);
    let expected_zero_patch = OsVersion {
        major: parts.major,
        minor: parts.minor,
        patch: 0,
    };
    prop_assert_eq!(two_part.parse::<OsVersion>(), Ok(expected_zero_patch));
    prop_assert_eq!(
        format!("{two_part}.0").parse::<OsVersion>(),
        two_part.parse::<OsVersion>()
    );
}

#[tear_pbt::test(runs = 200)]
fn semver_and_os_version_ordering_consistency(
    cx: &mut PropCx<'_>,
    a: SmallVersion,
    b: SmallVersion,
) {
    let va = SemVer {
        major: a.major,
        minor: a.minor,
        patch: a.patch,
    };
    let vb = SemVer {
        major: b.major,
        minor: b.minor,
        patch: b.patch,
    };
    let expected_ord = (a.major, a.minor, a.patch).cmp(&(b.major, b.minor, b.patch));
    if va == vb {
        cx.collect("equal");
    } else if a.major == b.major && a.minor == b.minor {
        cx.collect("tie_major_minor");
    } else if a.major == b.major {
        cx.collect("tie_major");
    } else {
        cx.collect("distinct_major");
    }

    prop_assert_eq!(va.cmp(&vb), expected_ord);
    prop_assert_eq!(va.partial_cmp(&vb), Some(expected_ord));

    let oa = OsVersion {
        major: a.major,
        minor: a.minor,
        patch: a.patch,
    };
    let ob = OsVersion {
        major: b.major,
        minor: b.minor,
        patch: b.patch,
    };
    prop_assert_eq!(oa.cmp(&ob), expected_ord);

    // Omitted `.0` patch equals explicit `.0` and is strictly less than any non-zero patch.
    let omitted: OsVersion = format!("{}.{}", a.major, a.minor).parse().unwrap();
    let explicit_zero: OsVersion = format!("{}.{}.0", a.major, a.minor).parse().unwrap();
    prop_assert_eq!(omitted, explicit_zero);
    if a.patch > 0 {
        prop_assert!(oa > omitted);
    } else {
        prop_assert_eq!(oa, omitted);
    }

    // PlatformAsset::supports_os matches OsVersion ordering.
    let asset = PlatformAsset {
        url: format!("{}Oto-1.0.0-macos.zip", asset_url_prefix(REPO, "1.0.0")),
        sha256: "ab".repeat(32),
        size: 1024,
        min_os: if b.patch == 0 {
            format!("{}.{}", b.major, b.minor)
        } else {
            ob.to_string()
        },
    };
    prop_assert_eq!(asset.supports_os(oa), Ok(oa >= ob));
}

#[derive(Clone, Debug)]
enum VersionInputCase {
    LeadingZero(String),
    Whitespace(String),
    Sign(String),
    WrongComponentCount { s: String, count: usize },
    NonAsciiOrSuffix(String),
    Overflow(String),
    Arbitrary(String),
}

fn gen_version_input_case() -> Gen<VersionInputCase> {
    let small_num = g::u64_range(0..=15);

    let leading_zero = g::tuple((
        g::usize_range(0..=2),
        g::usize_range(1..=3),
        small_num.clone(),
        small_num.clone(),
        small_num.clone(),
    ))
    .map(|(which, zeros, a, b, c)| {
        let mut parts = [a.to_string(), b.to_string(), c.to_string()];
        parts[which] = format!("{}{}", "0".repeat(zeros), parts[which]);
        VersionInputCase::LeadingZero(parts.join("."))
    });

    let whitespace = g::tuple((
        small_num.clone(),
        small_num.clone(),
        small_num.clone(),
        g::usize_range(0..=3),
        g::constant_from([" ", "\t", "\n", "\r"]),
    ))
    .map(|(a, b, c, pos, ws)| {
        let s = match pos {
            0 => format!("{ws}{a}.{b}.{c}"),
            1 => format!("{a}.{b}.{c}{ws}"),
            2 => format!("{a}.{ws}{b}.{c}"),
            _ => format!("{a}.{b}{ws}.{c}"),
        };
        VersionInputCase::Whitespace(s)
    });

    let sign = g::tuple((
        g::usize_range(0..=2),
        g::constant_from(['+', '-']),
        small_num.clone(),
        small_num.clone(),
        small_num.clone(),
    ))
    .map(|(which, ch, a, b, c)| {
        let mut parts = [a.to_string(), b.to_string(), c.to_string()];
        parts[which] = format!("{ch}{}", parts[which]);
        VersionInputCase::Sign(parts.join("."))
    });

    let wrong_count = g::tuple((
        g::constant_from([0usize, 1, 2, 4, 5]),
        g::vec(small_num.clone(), 5..=5),
    ))
    .map(|(count, nums)| {
        let s = nums[..count]
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(".");
        VersionInputCase::WrongComponentCount { s, count }
    });

    let non_ascii_or_suffix = g::tuple((
        small_num.clone(),
        small_num.clone(),
        small_num.clone(),
        g::constant_from([
            "\u{0661}", // Arabic-Indic digit 1
            "\u{FF12}", // Fullwidth digit 2
            "\u{0967}", // Devanagari digit 1
            "-rc.1", "+build.7", "x", "v",
        ]),
        g::bool(),
    ))
    .map(|(a, b, c, bad, prepend)| {
        let s = if prepend {
            format!("{bad}{a}.{b}.{c}")
        } else {
            format!("{a}.{b}.{c}{bad}")
        };
        VersionInputCase::NonAsciiOrSuffix(s)
    });

    let overflow = g::tuple((
        g::usize_range(0..=2),
        g::constant_from([
            "18446744073709551616",
            "99999999999999999999",
            "340282366920938463463374607431768211456",
        ]),
        small_num.clone(),
        small_num,
    ))
    .map(|(which, huge, a, b)| {
        let mut parts = [a.to_string(), b.to_string(), "0".to_string()];
        parts[which] = huge.to_string();
        VersionInputCase::Overflow(parts.join("."))
    });

    let alphabet = g::constant_from([
        '0', '1', '2', '9', '.', ' ', '+', '-', 'v', 'a', '\u{0661}', '\n',
    ]);
    let digit_dot = g::constant_from(['0', '1', '2', '.']);
    let arbitrary = g::one_of([
        g::string_of(alphabet, 0..=12),
        g::string_of(digit_dot, 3..=7),
    ])
    .map(VersionInputCase::Arbitrary);

    g::one_of([
        leading_zero,
        whitespace,
        sign,
        wrong_count,
        non_ascii_or_suffix,
        overflow,
        arbitrary,
    ])
}

#[test]
fn semver_and_os_version_strict_rejection_and_canonical_form() {
    property(gen_version_input_case(), |cx, case| {
        let s = match &case {
            VersionInputCase::LeadingZero(s) => {
                cx.collect("leading_zero");
                prop_assert!(s.parse::<SemVer>().is_err(), "leading zero parsed: {s:?}");
                prop_assert!(
                    s.parse::<OsVersion>().is_err(),
                    "leading zero parsed as OsVersion: {s:?}"
                );
                s.as_str()
            }
            VersionInputCase::Whitespace(s) => {
                cx.collect("whitespace");
                prop_assert!(s.parse::<SemVer>().is_err(), "whitespace parsed: {s:?}");
                prop_assert!(
                    s.parse::<OsVersion>().is_err(),
                    "whitespace parsed as OsVersion: {s:?}"
                );
                s.as_str()
            }
            VersionInputCase::Sign(s) => {
                cx.collect("sign");
                prop_assert!(s.parse::<SemVer>().is_err(), "signed version parsed: {s:?}");
                prop_assert!(
                    s.parse::<OsVersion>().is_err(),
                    "signed OsVersion parsed: {s:?}"
                );
                s.as_str()
            }
            VersionInputCase::WrongComponentCount { s, count } => {
                cx.collect("wrong_component_count");
                prop_assert!(
                    s.parse::<SemVer>().is_err(),
                    "wrong component count ({count}) parsed as SemVer: {s:?}"
                );
                if *count == 2 {
                    prop_assert!(
                        s.parse::<OsVersion>().is_ok(),
                        "2-part version should parse as OsVersion: {s:?}"
                    );
                } else {
                    prop_assert!(
                        s.parse::<OsVersion>().is_err(),
                        "wrong component count ({count}) parsed as OsVersion: {s:?}"
                    );
                }
                s.as_str()
            }
            VersionInputCase::NonAsciiOrSuffix(s) => {
                cx.collect("non_ascii_or_suffix");
                prop_assert!(
                    s.parse::<SemVer>().is_err(),
                    "non-ascii/suffix parsed: {s:?}"
                );
                prop_assert!(
                    s.parse::<OsVersion>().is_err(),
                    "non-ascii/suffix parsed as OsVersion: {s:?}"
                );
                s.as_str()
            }
            VersionInputCase::Overflow(s) => {
                cx.collect("overflow");
                prop_assert!(s.parse::<SemVer>().is_err(), "u64 overflow parsed: {s:?}");
                prop_assert!(
                    s.parse::<OsVersion>().is_err(),
                    "u64 overflow parsed as OsVersion: {s:?}"
                );
                s.as_str()
            }
            VersionInputCase::Arbitrary(s) => {
                if s.parse::<SemVer>().is_ok() {
                    cx.collect("arbitrary_valid_semver");
                } else {
                    cx.collect("arbitrary_rejected");
                }
                s.as_str()
            }
        };

        // Canonical form invariant for ANY string:
        if let Ok(v) = s.parse::<SemVer>() {
            prop_assert_eq!(
                v.to_string(),
                s,
                "SemVer accepted non-canonical input {s:?}"
            );
        }
        if let Ok(os) = s.parse::<OsVersion>() {
            let is_canonical =
                os.to_string() == s || (os.patch == 0 && format!("{}.{}", os.major, os.minor) == s);
            prop_assert!(
                is_canonical,
                "OsVersion accepted non-canonical input {s:?} -> {os}"
            );
        }
        if let Ok(v) = SemVer::parse_tag(s) {
            prop_assert_eq!(
                format!("v{v}"),
                s,
                "SemVer::parse_tag accepted non-canonical tag {s:?}"
            );
        }
    })
    .runs(400)
    .check();
}

// ---------------------------------------------------------------------------
// 2. Bounded ZIP extractor properties
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "oto-sign-pbt-{tag}-{}-{}",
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

fn zip_opts(mode: u32, is_dir: bool, deflated: bool) -> SimpleFileOptions {
    let file_type = if is_dir { 0o040_000 } else { 0o100_000 };
    SimpleFileOptions::default()
        .compression_method(if deflated {
            CompressionMethod::Deflated
        } else {
            CompressionMethod::Stored
        })
        // Write full Unix st_mode via external_attributes so setuid/setgid/sticky bits survive
        // into the archive (`unix_permissions` masks with 0o777).
        .external_attributes((file_type | (mode & 0o7777)) << 16)
}

fn mode_of(p: &Path) -> u32 {
    fs::symlink_metadata(p).unwrap().permissions().mode() & 0o7777
}

fn patch_zip_headers(
    bytes: &mut [u8],
    name: &str,
    central: impl Fn(&mut [u8]),
    local: impl Fn(&mut [u8]),
) {
    let n = name.as_bytes();
    let mut hit = false;
    for i in 0..bytes.len().saturating_sub(46) {
        if bytes[i..i + 4] == [0x50, 0x4b, 0x01, 0x02] {
            let len = u16::from_le_bytes([bytes[i + 28], bytes[i + 29]]) as usize;
            if bytes.get(i + 46..i + 46 + len) == Some(n) {
                central(&mut bytes[i..i + 46]);
                hit = true;
            }
        } else if bytes[i..i + 4] == [0x50, 0x4b, 0x03, 0x04] {
            let len = u16::from_le_bytes([bytes[i + 26], bytes[i + 27]]) as usize;
            if bytes.get(i + 30..i + 30 + len) == Some(n) {
                local(&mut bytes[i..i + 30]);
            }
        }
    }
    assert!(hit, "no central header found for {name:?}");
}

#[derive(Clone, Debug)]
struct RawEntrySpec {
    segments: Vec<String>,
    is_dir: bool,
    raw_mode: u32,
    deflated: bool,
    data: Vec<u8>,
}

#[derive(Clone, Debug)]
struct ValidArchiveSpec {
    explicit_root: bool,
    entries: Vec<RawEntrySpec>,
}

fn gen_valid_archive_spec() -> Gen<ValidArchiveSpec> {
    let segment = g::constant_from([
        "Contents",
        "MacOS",
        "Resources",
        "Info.plist",
        "bin",
        "a",
        "b",
        "Sub",
    ])
    .map(str::to_owned);

    let dangerous_mode = g::constant_from([
        0o000u32, 0o600, 0o644, 0o666, 0o700, 0o755, 0o777, 0o100, 0o010, 0o001, 0o4644, 0o4755,
        0o4777, 0o2644, 0o2755, 0o1644, 0o1777, 0o6777, 0o7777,
    ]);

    let entry = g::tuple((
        g::vec(segment, 1..=3),
        g::bool(),
        dangerous_mode,
        g::bool(),
        g::bytes_len(0..=128),
    ))
    .map(
        |(segments, is_dir, raw_mode, deflated, data)| RawEntrySpec {
            segments,
            is_dir,
            raw_mode,
            deflated,
            data,
        },
    );

    g::tuple((g::bool(), g::vec(entry, 0..=8))).map(|(explicit_root, entries)| ValidArchiveSpec {
        explicit_root,
        entries,
    })
}

fn collect_tree(
    root: &Path,
    cur: &Path,
    files: &mut BTreeSet<PathBuf>,
    dirs: &mut BTreeSet<PathBuf>,
) {
    for entry in fs::read_dir(cur).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        let rel = path.strip_prefix(root).unwrap().to_path_buf();
        let ft = fs::symlink_metadata(&path).unwrap().file_type();
        assert!(!ft.is_symlink(), "extracted symlink at {}", rel.display());
        if ft.is_dir() {
            dirs.insert(rel);
            collect_tree(root, &path, files, dirs);
        } else {
            assert!(
                ft.is_file(),
                "extracted non-regular file at {}",
                rel.display()
            );
            files.insert(rel);
        }
    }
}

#[test]
fn zip_valid_archive_extracts_cleanly_with_scrubbed_modes() {
    property(gen_valid_archive_spec(), |cx, spec| {
        // Filter raw entries into a valid, collision-free archive under `Oto.app/`.
        // Keep draw order so explicit directories after implied directories are exercised.
        // Map: folded_path -> (exact_path, is_dir, explicit)
        let mut seen: HashMap<String, (String, bool, bool)> = HashMap::new();
        let mut accepted: Vec<RawEntrySpec> = Vec::new();
        let mut expected_files: BTreeMap<PathBuf, (Vec<u8>, u32)> = BTreeMap::new();
        let mut expected_dirs: BTreeSet<PathBuf> = BTreeSet::new();
        expected_dirs.insert(PathBuf::from(APP_DIR));

        if spec.explicit_root {
            seen.insert(APP_DIR.to_lowercase(), (APP_DIR.to_string(), true, true));
        } else {
            seen.insert(APP_DIR.to_lowercase(), (APP_DIR.to_string(), true, false));
        }

        let mut had_explicit_after_implied = false;

        for e in spec.entries {
            let mut full = Vec::with_capacity(e.segments.len() + 1);
            full.push(APP_DIR.to_string());
            full.extend(e.segments.iter().cloned());

            // Ensure all ancestors are compatible directories.
            let mut ok = true;
            for depth in 1..full.len() {
                let exact = full[..depth].join("/");
                let key = exact.to_lowercase();
                if let Some((other, is_dir, _)) = seen.get(&key)
                    && (!*is_dir || *other != exact)
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let exact = full.join("/");
            let key = exact.to_lowercase();
            match seen.get(&key) {
                None => {}
                Some((other, true, false)) if e.is_dir && *other == exact => {
                    had_explicit_after_implied = true;
                }
                Some(_) => continue,
            }

            // Commit ancestors and entry.
            for depth in 1..full.len() {
                let anc = full[..depth].join("/");
                seen.entry(anc.to_lowercase())
                    .or_insert_with(|| (anc.clone(), true, false));
                expected_dirs.insert(PathBuf::from(&anc));
            }
            seen.insert(key, (exact.clone(), e.is_dir, true));
            if e.is_dir {
                expected_dirs.insert(PathBuf::from(&exact));
            } else {
                let want_mode = if e.raw_mode & 0o111 != 0 {
                    0o755
                } else {
                    0o644
                };
                expected_files.insert(PathBuf::from(&exact), (e.data.clone(), want_mode));
            }
            accepted.push(e);
        }

        if !spec.explicit_root && accepted.is_empty() {
            cx.collect("root_dir_only");
        } else if had_explicit_after_implied {
            cx.collect("explicit_dir_after_implied");
        } else {
            cx.collect("mixed_tree");
        }

        let mut w = ZipWriter::new(Cursor::new(Vec::new()));
        if spec.explicit_root || accepted.is_empty() {
            w.add_directory(format!("{APP_DIR}/"), zip_opts(0o7777, true, false))
                .unwrap();
        }
        for e in &accepted {
            let rel = format!("{APP_DIR}/{}", e.segments.join("/"));
            if e.is_dir {
                w.add_directory(format!("{rel}/"), zip_opts(e.raw_mode, true, e.deflated))
                    .unwrap();
            } else {
                w.start_file(&rel, zip_opts(e.raw_mode, false, e.deflated))
                    .unwrap();
                w.write_all(&e.data).unwrap();
            }
        }
        let zip_bytes = w.finish().unwrap().into_inner();

        let tmp = TempDir::new("valid");
        let zip_path = tmp.0.join("update.zip");
        fs::write(&zip_path, &zip_bytes).unwrap();
        let dest = tmp.0.join("out");
        fs::create_dir(&dest).unwrap();

        let (sha, size) = sha256_file(&zip_path).unwrap();
        let expected_total: u64 = expected_files.values().map(|(d, _)| d.len() as u64).sum();
        let inspected = inspect_zip_uncompressed_total(&zip_path);
        prop_assert_eq!(inspected, Ok(expected_total));

        let app_path =
            extract_verified_zip(&zip_path, &dest, &sha, size).expect("valid archive must extract");
        prop_assert_eq!(app_path, dest.join(APP_DIR));

        let mut actual_files = BTreeSet::new();
        let mut actual_dirs = BTreeSet::new();
        collect_tree(&dest, &dest, &mut actual_files, &mut actual_dirs);

        let expected_file_keys: BTreeSet<PathBuf> = expected_files.keys().cloned().collect();
        prop_assert_eq!(actual_files, expected_file_keys);
        prop_assert_eq!(actual_dirs, expected_dirs);

        for (rel, (want_bytes, want_mode)) in &expected_files {
            let full = dest.join(rel);
            let got_bytes = fs::read(&full).unwrap();
            prop_assert_eq!(
                got_bytes,
                *want_bytes,
                "bytes mismatch at {}",
                rel.display()
            );
            let got_mode = mode_of(&full);
            prop_assert_eq!(got_mode, *want_mode, "mode mismatch at {}", rel.display());
            prop_assert_eq!(
                got_mode & 0o7022,
                0,
                "special or group/world-write bits leaked: {got_mode:o}"
            );
        }
        for rel in &expected_dirs {
            let got_mode = mode_of(&dest.join(rel));
            prop_assert_eq!(got_mode, 0o755, "dir mode mismatch at {}", rel.display());
        }
    })
    .runs(100)
    .check();
}

#[derive(Clone, Debug)]
enum AdversarialZip {
    PathTraversal(String),
    AbsolutePath(String),
    ForbiddenChar(String),
    CaseCollision {
        a: String,
        b: String,
        b_is_dir: bool,
    },
    OutsideAppDir(String),
    Symlink {
        name: String,
        target: String,
    },
    SpecialUnixMode {
        name: String,
        is_dir_entry: bool,
        mode: u32,
    },
    OversizedDeclared {
        extra_bytes: u32,
    },
}

fn gen_adversarial_zip() -> Gen<AdversarialZip> {
    let leaf = g::constant_from(["escape", "evil", "pwn", "x", "Info.plist"]);

    let traversal = g::tuple((
        g::constant_from([
            "Oto.app/../",
            "Oto.app/Contents/../../",
            "../Oto.app/",
            "Oto.app/./",
            "Oto.app//",
            "Oto.app/Contents//MacOS/",
        ]),
        leaf.clone(),
    ))
    .map(|(prefix, name)| AdversarialZip::PathTraversal(format!("{prefix}{name}")));

    let absolute = g::tuple((
        g::constant_from(["/Oto.app/", "/tmp/", "/etc/", "/"]),
        leaf.clone(),
    ))
    .map(|(prefix, name)| AdversarialZip::AbsolutePath(format!("{prefix}{name}")));

    let forbidden = g::tuple((
        g::constant_from(["\0", "\\", "\\..\\", "\n", "\r", "\x01", "\x1f", "\x7f"]),
        leaf.clone(),
    ))
    .map(|(bad, name)| AdversarialZip::ForbiddenChar(format!("Oto.app/a{bad}{name}")));

    let case_collision = g::constant_from([
        ("Oto.app/Foo", "Oto.app/foo", false),
        (
            "Oto.app/Contents/Info.plist",
            "Oto.app/Contents/INFO.PLIST",
            false,
        ),
        ("Oto.app/Dir/a", "Oto.app/dir/b", false),
        (
            "Oto.app/Contents/MacOS/bin",
            "Oto.app/Contents/macos/",
            true,
        ),
        ("Oto.app/Sub/file", "Oto.app/sub", false),
        ("Oto.app/Contents/é", "Oto.app/Contents/É", false),
    ])
    .map(|(a, b, b_is_dir)| AdversarialZip::CaseCollision {
        a: a.to_string(),
        b: b.to_string(),
        b_is_dir,
    });

    let outside = g::tuple((
        g::constant_from([
            "oto.app/",
            "Other.app/",
            "__MACOSX/Oto.app/",
            "Oto.app.evil/",
            "",
        ]),
        leaf,
    ))
    .map(|(prefix, name)| AdversarialZip::OutsideAppDir(format!("{prefix}{name}")));

    let symlink = g::tuple((
        g::constant_from(["Oto.app/Contents/link", "Oto.app/link", "Oto.app"]),
        g::constant_from(["/etc/passwd", "../escape", "/Applications"]),
    ))
    .map(|(name, target)| AdversarialZip::Symlink {
        name: name.to_string(),
        target: target.to_string(),
    });

    let special_mode = g::constant_from([
        ("Oto.app/Contents/item", false, 0o010_644u32), // FIFO
        ("Oto.app/Contents/item", false, 0o020_644),    // char device
        ("Oto.app/Contents/item", false, 0o060_644),    // block device
        ("Oto.app/Contents/item", false, 0o140_644),    // socket
        ("Oto.app/Contents/item", false, 0o120_777),    // symlink mode bit
        ("Oto.app/Contents/item", false, 0o040_755),    // dir mode without trailing /
        ("Oto.app/Contents/sub/", true, 0o100_644),     // reg mode with trailing /
    ])
    .map(
        |(name, is_dir_entry, mode)| AdversarialZip::SpecialUnixMode {
            name: name.to_string(),
            is_dir_entry,
            mode,
        },
    );

    let oversized = g::u32_range(1..=10_000_000)
        .map(|extra_bytes| AdversarialZip::OversizedDeclared { extra_bytes });

    g::one_of([
        traversal,
        absolute,
        forbidden,
        case_collision,
        outside,
        symlink,
        special_mode,
        oversized,
    ])
}

fn build_adversarial_zip_bytes(case: &AdversarialZip) -> Vec<u8> {
    let mut w = ZipWriter::new(Cursor::new(Vec::new()));
    let include_valid_base =
        !matches!(case, AdversarialZip::Symlink { name, .. } if name == APP_DIR);
    if include_valid_base {
        w.add_directory(format!("{APP_DIR}/"), zip_opts(0o755, true, false))
            .unwrap();
    }

    match case {
        AdversarialZip::PathTraversal(name)
        | AdversarialZip::AbsolutePath(name)
        | AdversarialZip::ForbiddenChar(name)
        | AdversarialZip::OutsideAppDir(name) => {
            w.start_file(name, zip_opts(0o644, false, true)).unwrap();
            w.write_all(b"evil").unwrap();
            w.finish().unwrap().into_inner()
        }
        AdversarialZip::CaseCollision { a, b, b_is_dir } => {
            w.start_file(a, zip_opts(0o644, false, true)).unwrap();
            w.write_all(b"first").unwrap();
            if *b_is_dir {
                w.add_directory(b, zip_opts(0o755, true, false)).unwrap();
            } else {
                w.start_file(b, zip_opts(0o644, false, true)).unwrap();
                w.write_all(b"second").unwrap();
            }
            w.finish().unwrap().into_inner()
        }
        AdversarialZip::Symlink { name, target } => {
            let sym_opts = SimpleFileOptions::default()
                .compression_method(CompressionMethod::Stored)
                .unix_permissions(0o755);
            w.add_symlink(name, target, sym_opts).unwrap();
            w.finish().unwrap().into_inner()
        }
        AdversarialZip::SpecialUnixMode {
            name,
            is_dir_entry,
            mode,
        } => {
            if *is_dir_entry {
                w.add_directory(name, zip_opts(0o755, true, false)).unwrap();
            } else {
                w.start_file(name, zip_opts(0o644, false, true)).unwrap();
                w.write_all(b"x").unwrap();
            }
            let mut bytes = w.finish().unwrap().into_inner();
            patch_zip_headers(
                &mut bytes,
                name,
                |h| h[38..42].copy_from_slice(&(mode << 16).to_le_bytes()),
                |_| {},
            );
            bytes
        }
        AdversarialZip::OversizedDeclared { extra_bytes } => {
            let name = "Oto.app/big";
            w.start_file(name, zip_opts(0o644, false, true)).unwrap();
            w.write_all(b"tiny").unwrap();
            let mut bytes = w.finish().unwrap().into_inner();
            let declared = (MAX_EXTRACTED_BYTES as u32).saturating_add(*extra_bytes);
            let le = declared.to_le_bytes();
            patch_zip_headers(
                &mut bytes,
                name,
                |h| h[24..28].copy_from_slice(&le),
                |h| h[22..26].copy_from_slice(&le),
            );
            bytes
        }
    }
}

#[test]
fn zip_adversarial_archives_always_rejected_without_escape() {
    property(gen_adversarial_zip(), |cx, case| {
        let label = match &case {
            AdversarialZip::PathTraversal(_) => "path_traversal",
            AdversarialZip::AbsolutePath(_) => "absolute_path",
            AdversarialZip::ForbiddenChar(_) => "forbidden_char",
            AdversarialZip::CaseCollision { .. } => "case_collision",
            AdversarialZip::OutsideAppDir(_) => "outside_app_dir",
            AdversarialZip::Symlink { .. } => "symlink",
            AdversarialZip::SpecialUnixMode { .. } => "special_unix_mode",
            AdversarialZip::OversizedDeclared { .. } => "oversized_declared",
        };
        cx.collect(label);

        let zip_bytes = build_adversarial_zip_bytes(&case);
        let sandbox = TempDir::new("adv");
        let input_dir = sandbox.0.join("input");
        let dest_dir = sandbox.0.join("dest");
        fs::create_dir(&input_dir).unwrap();
        fs::create_dir(&dest_dir).unwrap();

        let zip_path = input_dir.join("adv.zip");
        fs::write(&zip_path, &zip_bytes).unwrap();
        let (sha, size) = sha256_file(&zip_path).unwrap();

        prop_assert!(
            inspect_zip_uncompressed_total(&zip_path).is_err(),
            "inspect_zip_uncompressed_total should reject {case:?}"
        );
        prop_assert!(
            extract_verified_zip(&zip_path, &dest_dir, &sha, size).is_err(),
            "extract_verified_zip should reject {case:?}"
        );

        let mut sandbox_children: Vec<String> = fs::read_dir(&sandbox.0)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        sandbox_children.sort();
        prop_assert_eq!(
            sandbox_children,
            vec!["dest".to_string(), "input".to_string()],
            "extractor touched paths outside dest_dir for {case:?}"
        );
        prop_assert_eq!(
            fs::read_dir(&dest_dir).unwrap().count(),
            0,
            "dest_dir was not left empty after rejecting {case:?}"
        );
    })
    .runs(160)
    .check();
}

// ---------------------------------------------------------------------------
// 3. Envelope signing/verification & manifest properties
// ---------------------------------------------------------------------------

const KEY_IDS: [&str; 6] = ["2026-11", "2027-05", "k1", "k_2", "prod.key-3", "A.B_C-9"];

#[derive(Clone, Debug)]
struct EnvelopeCase {
    key_indices: Vec<usize>,
    seeds: Vec<[u8; 32]>,
    wrong_seed: [u8; 32],
    payload: Vec<u8>,
    sig_flip_byte: usize,
    sig_flip_bit: u8,
    payload_flip_byte: usize,
    payload_flip_bit: u8,
}

fn gen_seed() -> Gen<[u8; 32]> {
    g::bytes_len(32..=32).map(|v| v.try_into().unwrap())
}

fn gen_envelope_case() -> Gen<EnvelopeCase> {
    g::tuple((
        g::unique_vec(g::usize_range(0..=KEY_IDS.len() - 2), 1..=3),
        g::vec(gen_seed(), 3..=3),
        gen_seed(),
        g::bytes_len(0..=256),
        g::usize_range(0..=63),
        g::u8_range(0..=7),
        g::usize_range(0..=255),
        g::u8_range(0..=7),
    ))
    .map(
        |(
            key_indices,
            seeds,
            wrong_seed,
            payload,
            sig_flip_byte,
            sig_flip_bit,
            payload_flip_byte,
            payload_flip_bit,
        )| EnvelopeCase {
            key_indices,
            seeds,
            wrong_seed,
            payload,
            sig_flip_byte,
            sig_flip_bit,
            payload_flip_byte,
            payload_flip_bit,
        },
    )
}

#[test]
fn envelope_sign_verify_roundtrip_and_bitflip_rejection() {
    property(gen_envelope_case(), |cx, case| {
        cx.collect(if case.key_indices.len() == 1 {
            "single_key"
        } else {
            "multi_key"
        });
        cx.collect(if case.payload.is_empty() {
            "empty_payload"
        } else {
            "non_empty_payload"
        });

        let signing_pairs: Vec<(&'static str, &[u8; 32])> = case
            .key_indices
            .iter()
            .enumerate()
            .map(|(i, &idx)| (KEY_IDS[idx], &case.seeds[i]))
            .collect();

        let env = sign_envelope(&case.payload, &signing_pairs).expect("sign_envelope succeeds");
        let env_bytes = serde_json::to_vec(&env).unwrap();
        prop_assert!(env_bytes.len() <= MAX_ENVELOPE_BYTES);

        // Every signing key independently verifies and recovers the exact payload + key_id.
        let mut all_trusted = Vec::new();
        for &(key_id, seed) in &signing_pairs {
            let tk = TrustedKey {
                key_id,
                pubkey: public_key(seed),
            };
            all_trusted.push(tk);
            let verified = verify_envelope(&env_bytes, &[tk]);
            prop_assert_eq!(verified, Ok((case.payload.clone(), key_id.to_string())));
        }

        // An unrecognized key_id is always UnrecognizedKey.
        let unrecognized = TrustedKey {
            key_id: KEY_IDS[KEY_IDS.len() - 1],
            pubkey: public_key(&case.wrong_seed),
        };
        prop_assert_eq!(
            verify_envelope(&env_bytes, &[unrecognized]),
            Err(VerifyError::UnrecognizedKey)
        );

        // Same key_id with a different seed is InvalidSignature (unless seeds collided by chance).
        if case.wrong_seed != *signing_pairs[0].1 {
            let mismatched = TrustedKey {
                key_id: signing_pairs[0].0,
                pubkey: public_key(&case.wrong_seed),
            };
            prop_assert_eq!(
                verify_envelope(&env_bytes, &[mismatched]),
                Err(VerifyError::InvalidSignature)
            );
        }

        // Flipping any bit in signature[0] always fails verification under key[0].
        let mut sig_tampered = env.clone();
        let mut raw_sig = B64.decode(&sig_tampered.signatures[0].sig).unwrap();
        raw_sig[case.sig_flip_byte] ^= 1u8 << case.sig_flip_bit;
        sig_tampered.signatures[0].sig = B64.encode(&raw_sig);
        let sig_tampered_bytes = serde_json::to_vec(&sig_tampered).unwrap();
        prop_assert_eq!(
            verify_envelope(&sig_tampered_bytes, &[all_trusted[0]]),
            Err(VerifyError::InvalidSignature)
        );

        // Flipping any bit in the payload always fails verification against ALL trusted keys.
        let mut payload_tampered = env;
        let mut bad_payload = case.payload.clone();
        if bad_payload.is_empty() {
            bad_payload.push(1u8 << case.payload_flip_bit);
        } else {
            let idx = case.payload_flip_byte % bad_payload.len();
            bad_payload[idx] ^= 1u8 << case.payload_flip_bit;
        }
        payload_tampered.payload = B64.encode(&bad_payload);
        let payload_tampered_bytes = serde_json::to_vec(&payload_tampered).unwrap();
        prop_assert_eq!(
            verify_envelope(&payload_tampered_bytes, &all_trusted),
            Err(VerifyError::InvalidSignature)
        );
    })
    .runs(40)
    .check();
}

#[derive(Clone, Debug, Arbitrary)]
struct MergeCase {
    #[arbitrary(with = g::u64_range(0..=9))]
    major: u64,
    #[arbitrary(with = g::u64_range(0..=9))]
    minor: u64,
    #[arbitrary(with = g::u64_range(0..=9))]
    patch: u64,
    #[arbitrary(with = g::u32_range(0..=5))]
    driver_version: u32,
    #[arbitrary(with = g::u32_range(0..=5))]
    min_driver_version: u32,
    #[arbitrary(with = g::u32_range(0..=59))]
    mac_sec: u32,
    #[arbitrary(with = g::u32_range(0..=59))]
    linux_sec: u32,
}

#[tear_pbt::test(runs = 120)]
fn manifest_merge_commutativity_and_driver_bounds(cx: &mut PropCx<'_>, case: MergeCase) {
    let version = format!("{}.{}.{}", case.major, case.minor, case.patch);
    let ts_mac = format!("2026-11-27T12:00:{:02}Z", case.mac_sec);
    let ts_linux = format!("2026-11-27T12:00:{:02}Z", case.linux_sec);

    let mac = PayloadFragment {
        schema: SCHEMA,
        version: version.clone(),
        published_at: ts_mac.clone(),
        notes_url: notes_url(REPO, &version),
        driver_version: Some(case.driver_version),
        min_driver_version: Some(case.min_driver_version),
        platforms: BTreeMap::from([(
            PLATFORM_MACOS.to_string(),
            PlatformAsset {
                url: format!(
                    "{}Oto-{version}-macos.zip",
                    asset_url_prefix(REPO, &version)
                ),
                sha256: "ab".repeat(32),
                size: 1024,
                min_os: "12.0".to_string(),
            },
        )]),
    };

    let linux = PayloadFragment {
        schema: SCHEMA,
        version: version.clone(),
        published_at: ts_linux.clone(),
        notes_url: notes_url(REPO, &version),
        driver_version: None,
        min_driver_version: None,
        platforms: BTreeMap::from([(
            PLATFORM_LINUX_X86_64_APPIMAGE.to_string(),
            PlatformAsset {
                url: format!(
                    "{}Oto-{version}-x86_64.AppImage",
                    asset_url_prefix(REPO, &version)
                ),
                sha256: "cd".repeat(32),
                size: 2048,
                min_os: "2.39".to_string(),
            },
        )]),
    };

    if case.min_driver_version > case.driver_version {
        cx.collect("invalid_driver_bounds");
        prop_assert!(merge_fragments(&[mac.clone(), linux.clone()], REPO, None).is_err());
        prop_assert!(merge_fragments(&[linux, mac], REPO, None).is_err());
    } else {
        cx.collect("valid_merge");
        let ab = merge_fragments(&[mac.clone(), linux.clone()], REPO, None)
            .expect("valid merge [mac, linux]");
        let ba = merge_fragments(&[linux, mac], REPO, None).expect("valid merge [linux, mac]");
        prop_assert_eq!(&ab, &ba, "merge_fragments must be order-independent");
        prop_assert_eq!(&ab.published_at, std::cmp::max(&ts_mac, &ts_linux));
        prop_assert_eq!(ab.driver_version, case.driver_version);
        prop_assert_eq!(ab.min_driver_version, case.min_driver_version);

        let bytes = serde_json::to_vec(&ab).unwrap();
        prop_assert_eq!(UpdateManifest::parse(&bytes), Ok(ab));
    }
}

#[test]
fn redirect_url_rejects_injected_special_chars() {
    let bad_url = g::tuple((
        g::constant_from([" ", "\t", "\n", "\\", "@", ":8443", "http://"]),
        g::alphanumeric().min_len(1).max_len(10),
    ))
    .map(|(inject, host)| match inject {
        "http://" => format!("http://{host}.example.com/a"),
        "@" => format!("https://user@{host}.example.com/a"),
        ":8443" => format!("https://{host}.example.com:8443/a"),
        other => format!("https://{host}.example.com/a{other}b"),
    });

    property(bad_url, |cx, url| {
        if url.starts_with("http://") {
            cx.collect("non_https");
        } else if url.contains('@') {
            cx.collect("userinfo");
        } else if url.contains(":8443") {
            cx.collect("bad_port");
        } else {
            cx.collect("ws_ctrl_or_backslash");
        }
        prop_assert!(
            validate_redirect_url(&url).is_err(),
            "redirect URL should be rejected: {url:?}"
        );
    })
    .runs(100)
    .check();
}

#[derive(Clone, Debug)]
enum ManifestUrlCase {
    Pathless(String),
    BareRoot(String),
    ValidPath(String),
}

#[test]
fn manifest_url_requires_path_before_query_or_fragment() {
    let authority = g::tuple((
        g::alphanumeric().min_len(1).max_len(10),
        g::constant_from([".com", ".org", ".example", ".xn--p1ai"]),
        g::bool(),
    ))
    .map(|(label, tld, with_port)| {
        if with_port {
            format!("{label}{tld}:443")
        } else {
            format!("{label}{tld}")
        }
    });

    let qf_char = g::constant_from([
        'a', 'b', '0', '1', '=', '&', '/', '-', '_', '.', '%', '?', '#',
    ]);
    let qf_part = g::string_of(qf_char, 0..=12);

    let path_char = g::constant_from(['a', 'b', '0', '1', '-', '_', '.', '/']);
    let valid_path = g::tuple((
        g::alphanumeric().min_len(1).max_len(8),
        g::string_of(path_char, 0..=12),
    ))
    .map(|(head, tail)| format!("{head}{tail}"));

    let pathless = g::tuple((
        authority.clone(),
        g::constant_from(["", "?", "#"]),
        qf_part.clone(),
        qf_part.clone(),
    ))
    .map(|(auth, delim, pre, post)| {
        let url = if delim.is_empty() {
            format!("https://{auth}")
        } else {
            format!("https://{auth}{delim}{pre}/{post}")
        };
        ManifestUrlCase::Pathless(url)
    });

    let bare_root = g::tuple((
        authority.clone(),
        g::constant_from(["", "?", "#"]),
        qf_part.clone(),
    ))
    .map(|(auth, delim, suffix)| {
        let url = if delim.is_empty() {
            format!("https://{auth}/")
        } else {
            format!("https://{auth}/{delim}{suffix}")
        };
        ManifestUrlCase::BareRoot(url)
    });

    let valid = g::tuple((
        authority,
        valid_path,
        g::constant_from(["", "?", "#"]),
        qf_part,
    ))
    .map(|(auth, path, delim, suffix)| {
        let url = if delim.is_empty() {
            format!("https://{auth}/{path}")
        } else {
            format!("https://{auth}/{path}{delim}{suffix}")
        };
        ManifestUrlCase::ValidPath(url)
    });

    let cases = g::one_of([pathless, bare_root, valid]);
    property(cases, |cx, case| match case {
        ManifestUrlCase::Pathless(url) => {
            cx.collect("pathless");
            prop_assert!(
                validate_redirect_url(&url).is_ok(),
                "redirect URL should accept pathless DNS URL: {url:?}"
            );
            prop_assert!(
                validate_manifest_url(&url).is_err(),
                "manifest URL must reject pathless URL: {url:?}"
            );
        }
        ManifestUrlCase::BareRoot(url) => {
            cx.collect("bare_root");
            prop_assert!(
                validate_redirect_url(&url).is_ok(),
                "redirect URL should accept bare-root DNS URL: {url:?}"
            );
            prop_assert!(
                validate_manifest_url(&url).is_err(),
                "manifest URL must reject bare-root URL: {url:?}"
            );
        }
        ManifestUrlCase::ValidPath(url) => {
            cx.collect("valid_path");
            prop_assert!(
                validate_redirect_url(&url).is_ok(),
                "redirect URL should accept valid URL: {url:?}"
            );
            prop_assert!(
                validate_manifest_url(&url).is_ok(),
                "manifest URL should accept real path: {url:?}"
            );
        }
    })
    .runs(200)
    .check();
}

#[derive(Clone, Debug)]
enum NumericHostCase {
    Ipv4Quad {
        a: u8,
        b: u8,
        c: u8,
        d: u8,
        port: bool,
        path: &'static str,
    },
    Ipv4Short {
        host: String,
        port: bool,
        path: &'static str,
    },
    SingleDecimal {
        n: u32,
        port: bool,
        path: &'static str,
    },
    OctalOrHex {
        host: String,
        port: bool,
        path: &'static str,
    },
    NumericTld {
        label: String,
        tld: u32,
        port: bool,
        path: &'static str,
    },
}

#[test]
fn redirect_url_rejects_ipv4_and_numeric_hosts() {
    let octet = g::u8_range(0..=255);
    let path = g::constant_from(["", "/", "/update.json", "/a/b?x=1"]);

    let ipv4_quad = g::tuple((
        octet.clone(),
        octet.clone(),
        octet.clone(),
        octet.clone(),
        g::bool(),
        path.clone(),
    ))
    .map(|(a, b, c, d, port, path)| NumericHostCase::Ipv4Quad {
        a,
        b,
        c,
        d,
        port,
        path,
    });

    let ipv4_short = g::tuple((
        octet.clone(),
        octet.clone(),
        octet.clone(),
        g::bool(),
        g::bool(),
        path.clone(),
    ))
    .map(|(a, b, c, two_part, port, path)| {
        let host = if two_part {
            format!("{a}.{b}")
        } else {
            format!("{a}.{b}.{c}")
        };
        NumericHostCase::Ipv4Short { host, port, path }
    });

    let single_decimal = g::tuple((g::u32_range(0..=u32::MAX), g::bool(), path.clone()))
        .map(|(n, port, path)| NumericHostCase::SingleDecimal { n, port, path });

    let octal_or_hex = g::tuple((
        octet.clone(),
        octet.clone(),
        octet.clone(),
        octet,
        g::u32_range(0..=u32::MAX),
        g::usize_range(0..=3),
        g::bool(),
        path.clone(),
    ))
    .map(|(a, b, c, d, n, kind, port, path)| {
        let host = match kind {
            0 => format!("0{a:o}.{b}.{c}.{d}"),
            1 => format!("0x{n:x}"),
            2 => format!("0X{n:X}"),
            _ => format!("{a}.{b}.{c}.0x{d:x}"),
        };
        NumericHostCase::OctalOrHex { host, port, path }
    });

    let numeric_tld = g::tuple((
        g::alphanumeric().min_len(1).max_len(10),
        g::u32_range(0..=99999),
        g::bool(),
        path,
    ))
    .map(|(label, tld, port, path)| NumericHostCase::NumericTld {
        label,
        tld,
        port,
        path,
    });

    let cases = g::one_of([
        ipv4_quad,
        ipv4_short,
        single_decimal,
        octal_or_hex,
        numeric_tld,
    ]);

    property(cases, |cx, case| {
        let (host, port, path) = match &case {
            NumericHostCase::Ipv4Quad {
                a,
                b,
                c,
                d,
                port,
                path,
            } => {
                cx.collect("ipv4_quad");
                // Contrast: numeric non-TLD labels under a real TLD remain valid DNS names.
                let dns_url = format!("https://{a}.{b}.example.com/update.json");
                prop_assert!(
                    validate_redirect_url(&dns_url).is_ok(),
                    "numeric subdomain under real TLD should be accepted: {dns_url:?}"
                );
                (format!("{a}.{b}.{c}.{d}"), *port, *path)
            }
            NumericHostCase::Ipv4Short { host, port, path } => {
                cx.collect("ipv4_short");
                (host.clone(), *port, *path)
            }
            NumericHostCase::SingleDecimal { n, port, path } => {
                cx.collect("single_decimal");
                (n.to_string(), *port, *path)
            }
            NumericHostCase::OctalOrHex { host, port, path } => {
                cx.collect("octal_or_hex");
                (host.clone(), *port, *path)
            }
            NumericHostCase::NumericTld {
                label,
                tld,
                port,
                path,
            } => {
                cx.collect("numeric_tld");
                (format!("{label}.{tld}"), *port, *path)
            }
        };
        let port_str = if port { ":443" } else { "" };
        let url = format!("https://{host}{port_str}{path}");
        prop_assert!(
            validate_redirect_url(&url).is_err(),
            "redirect URL must reject numeric/IPv4 host: {url:?}"
        );
        prop_assert!(
            validate_manifest_url(&url).is_err(),
            "manifest URL must reject numeric/IPv4 host: {url:?}"
        );
    })
    .runs(200)
    .check();
}
