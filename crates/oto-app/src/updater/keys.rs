//! Where updates come from and who may sign them.

use oto_sign::TrustedKey;

/// The signed envelope of the latest release. Pinned: see [`manifest_url`].
pub const MANIFEST_URL: &str = oto_sign::manifest::MANIFEST_URL;

/// Shown (as a fixed link) when an update can't be verified.
pub const RELEASES_URL: &str = oto_sign::manifest::RELEASES_URL;

/// The Ed25519 public keys an update envelope must be signed with (any one suffices).
///
/// Generate a key **offline** with `oto-sign keygen --key-id <YYYY-MM>`, store the secret
/// value only in the `release` environment's `OTO_UPDATE_SIGNING_KEY` and an offline backup,
/// and paste the printed `TrustedKey { … }` line below, before the first signed release
/// (packaging/macos/README.md, *Update signing key*). During a rotation both the old and the
/// new key are listed here for at least 6 months / 3 releases.
///
/// While this list is empty every envelope is reported as signed by an unrecognized key, so
/// the app never offers an update it cannot verify; it only points at [`RELEASES_URL`].
pub const TRUSTED_KEYS: &[TrustedKey] = &[TrustedKey {
    key_id: "2026-11",
    pubkey: [
        0x24, 0x29, 0x02, 0xc1, 0xc4, 0x2d, 0x61, 0xa8, 0x15, 0x87, 0x0f, 0xea, 0x1e, 0x46, 0x8a,
        0xdd, 0xfd, 0x50, 0xbb, 0x54, 0x2f, 0x8b, 0x94, 0xa2, 0xa4, 0xbe, 0xd9, 0x3d, 0x5c, 0xd6,
        0x31, 0x9d,
    ],
}];

/// Whether this is an official release build: compiled by release CI with
/// `OTO_OFFICIAL_BUILD=1` (Linux's counterpart of the macOS Developer ID team, `OTO_TEAM_ID`).
/// Only official builds replace themselves, and they never honour `OTO_UPDATE_URL`. `build.rs`
/// makes Cargo rebuild when the variable changes.
pub fn is_official_build() -> bool {
    option_env!("OTO_OFFICIAL_BUILD") == Some("1")
}

/// Whether update checks run at all: the `updater` cargo feature is on (distro packages may
/// build without it) and `OTO_NO_UPDATE_CHECK` isn't set to a true value.
pub fn update_checks_enabled() -> bool {
    checks_enabled_with(
        cfg!(feature = "updater"),
        std::env::var_os("OTO_NO_UPDATE_CHECK").as_deref(),
    )
}

fn checks_enabled_with(feature: bool, no_check: Option<&std::ffi::OsStr>) -> bool {
    feature
        && !no_check.is_some_and(|v| {
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("false")
                && !v.eq_ignore_ascii_case("no")
        })
}

/// The manifest URL to fetch. `OTO_UPDATE_URL` overrides it only in debug builds and in builds
/// that aren't official (macOS: no Developer ID team; Linux: no `OTO_OFFICIAL_BUILD=1`), never
/// in a release build made for distribution. An override that is not a valid `https://` URL is
/// ignored.
pub fn manifest_url() -> String {
    url_with_override(
        override_allowed(),
        std::env::var("OTO_UPDATE_URL").ok().as_deref(),
    )
}

fn override_allowed() -> bool {
    override_allowed_with(cfg!(debug_assertions), distribution_build())
}

/// A build made for distribution: Developer ID-signed on macOS, official elsewhere.
fn distribution_build() -> bool {
    if cfg!(target_os = "macos") {
        crate::driver::TEAM_ID.is_some()
    } else {
        is_official_build()
    }
}

fn override_allowed_with(debug: bool, distribution: bool) -> bool {
    debug || !distribution
}

fn url_with_override(allowed: bool, value: Option<&str>) -> String {
    match value {
        Some(v) if allowed && oto_sign::manifest::validate_manifest_url(v).is_ok() => v.to_owned(),
        _ => MANIFEST_URL.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pinned_urls_are_the_repository_s() {
        assert_eq!(
            MANIFEST_URL,
            "https://github.com/deepso7/oto/releases/latest/download/update.json"
        );
        assert_eq!(RELEASES_URL, "https://github.com/deepso7/oto/releases");
        oto_sign::manifest::validate_manifest_url(MANIFEST_URL).unwrap();
    }

    #[test]
    fn the_override_applies_only_where_allowed_and_valid() {
        let custom = "https://example.com/oto/update.json";
        assert_eq!(url_with_override(true, Some(custom)), custom);
        assert_eq!(url_with_override(false, Some(custom)), MANIFEST_URL);
        assert_eq!(url_with_override(true, None), MANIFEST_URL);
        for bad in [
            "http://example.com/u.json",
            "https://user@x.com/u",
            "file:///tmp/u",
        ] {
            assert_eq!(url_with_override(true, Some(bad)), MANIFEST_URL, "{bad}");
        }
        // A release build made for distribution never honours it.
        if !cfg!(debug_assertions) && distribution_build() {
            assert!(!override_allowed());
        }
        assert!(!override_allowed_with(false, true));
        assert!(override_allowed_with(false, false));
        assert!(override_allowed_with(true, true));
    }

    #[test]
    fn official_builds_are_marked_at_compile_time_only() {
        assert_eq!(
            is_official_build(),
            option_env!("OTO_OFFICIAL_BUILD") == Some("1")
        );
        // Off Linux the macOS team decides; on Linux only OTO_OFFICIAL_BUILD=1 does.
        if cfg!(target_os = "linux") {
            assert_eq!(distribution_build(), is_official_build());
        }
    }

    #[test]
    fn update_checks_can_be_turned_off() {
        use std::ffi::OsStr;
        assert!(checks_enabled_with(true, None));
        assert!(!checks_enabled_with(false, None));
        for off in ["1", "true", "yes"] {
            assert!(!checks_enabled_with(true, Some(OsStr::new(off))), "{off}");
        }
        for on in ["", "0", "false", "FALSE", "no", "NO", "No"] {
            assert!(checks_enabled_with(true, Some(OsStr::new(on))), "{on:?}");
        }
    }

    #[test]
    fn trusted_keys_are_well_formed_and_unique() {
        for (i, k) in TRUSTED_KEYS.iter().enumerate() {
            assert!(oto_sign::envelope::valid_key_id(k.key_id), "{}", k.key_id);
            assert!(
                TRUSTED_KEYS[..i].iter().all(|o| o.key_id != k.key_id),
                "duplicate {}",
                k.key_id
            );
            assert_ne!(k.pubkey, [0; 32]);
        }
    }
}
