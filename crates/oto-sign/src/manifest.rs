// SPDX-License-Identifier: MIT OR Apache-2.0
//! The update manifest (the envelope's decoded `payload`), its size limits, and the URL
//! allowlists every manifest and redirect hop must pass.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::is_sha256_hex;
use crate::semver::{OsVersion, SemVer};

/// The GitHub repository releases come from.
pub const REPO: &str = "deepso7/oto";
/// Where the updater fetches the signed envelope.
pub const MANIFEST_URL: &str =
    "https://github.com/deepso7/oto/releases/latest/download/update.json";
/// The fixed page shown when an update can't be verified.
pub const RELEASES_URL: &str = "https://github.com/deepso7/oto/releases";
/// The manifest schema this crate reads and writes.
pub const SCHEMA: u32 = 1;
/// The macOS platform key.
pub const PLATFORM_MACOS: &str = "macos-universal";
/// The Linux x86_64 AppImage platform key (first wave). Sits next to [`PLATFORM_MACOS`] in the
/// same schema-1 manifest; macOS clients ignore it.
pub const PLATFORM_LINUX_X86_64_APPIMAGE: &str = "linux-x86_64-appimage";
/// Reserved for the second wave (Linux aarch64 AppImage); not published yet.
pub const PLATFORM_LINUX_AARCH64_APPIMAGE: &str = "linux-aarch64-appimage";

/// How an asset is verified and installed, by platform key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    /// `Oto-<version>-macos.zip` holding a single `Oto.app/`: [`crate::extract`].
    MacosAppZip,
    /// A single type-2 AppImage file: [`crate::appimage`].
    AppImage,
}

impl AssetKind {
    /// The kind for a known platform key; `None` for keys this build doesn't install.
    pub fn for_platform(key: &str) -> Option<Self> {
        match key {
            PLATFORM_MACOS => Some(Self::MacosAppZip),
            PLATFORM_LINUX_X86_64_APPIMAGE | PLATFORM_LINUX_AARCH64_APPIMAGE => {
                Some(Self::AppImage)
            }
            _ => None,
        }
    }

    /// The file name suffix this kind's asset URL must end with.
    pub fn file_suffix(self) -> &'static str {
        match self {
            Self::MacosAppZip => ".zip",
            Self::AppImage => ".AppImage",
        }
    }
}

/// Largest `update.json` accepted.
pub const MAX_ENVELOPE_BYTES: usize = 64 * 1024;
/// Largest update archive accepted (compressed).
pub const MAX_ARCHIVE_BYTES: u64 = 150 * 1024 * 1024;
/// Most bytes the extractor will write for one archive.
pub const MAX_EXTRACTED_BYTES: u64 = 400 * 1024 * 1024;
/// Most entries (files and directories) one archive may hold.
pub const MAX_ZIP_ENTRIES: usize = 5_000;
/// Most redirect hops the updater follows.
pub const MAX_REDIRECTS: usize = 5;

/// The decoded manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateManifest {
    pub schema: u32,
    pub version: String,
    /// UTC, `YYYY-MM-DDTHH:MM:SSZ`.
    pub published_at: String,
    pub notes_url: String,
    /// The HAL driver revision bundled in this release (`driver/macos/DRIVER_VERSION`).
    pub driver_version: u32,
    /// The oldest loaded driver revision this release's engine accepts.
    pub min_driver_version: u32,
    pub platforms: BTreeMap<String, PlatformAsset>,
}

/// One downloadable archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformAsset {
    pub url: String,
    pub sha256: String,
    pub size: u64,
    pub min_os: String,
}

impl UpdateManifest {
    /// Parses and fully validates manifest bytes against the pinned repository.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let m: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid manifest JSON: {e}"))?;
        m.validate()?;
        Ok(m)
    }

    /// The release version.
    pub fn semver(&self) -> Result<SemVer, String> {
        self.version.parse()
    }

    /// Checks every field against the pinned repository ([`REPO`]).
    pub fn validate(&self) -> Result<(), String> {
        self.validate_for_repo(REPO)
    }

    /// Checks every field, with URLs pinned to `repo` (`owner/name`).
    pub fn validate_for_repo(&self, repo: &str) -> Result<(), String> {
        if self.schema != SCHEMA {
            return Err(format!(
                "unsupported manifest schema {} (expected {SCHEMA})",
                self.schema
            ));
        }
        self.semver()?;
        validate_timestamp(&self.published_at)?;
        validate_notes_url_for(repo, &self.notes_url, &self.version)?;
        if self.min_driver_version > self.driver_version {
            return Err(format!(
                "min_driver_version {} is above driver_version {}",
                self.min_driver_version, self.driver_version
            ));
        }
        if self.platforms.is_empty() {
            return Err("the manifest lists no platforms".into());
        }
        for (key, asset) in &self.platforms {
            if key.is_empty()
                || key.len() > 64
                || !key.bytes().all(|b| {
                    b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_')
                })
            {
                return Err(format!("invalid platform key '{key}'"));
            }
            asset
                .validate_for_repo(repo, &self.version)
                .map_err(|e| format!("platform {key}: {e}"))?;
            // Only AppImage keys are pinned to their suffix; the macOS key keeps its historical
            // (unpinned) rule so every manifest released so far still validates.
            if AssetKind::for_platform(key) == Some(AssetKind::AppImage)
                && !asset.url.ends_with(AssetKind::AppImage.file_suffix())
            {
                return Err(format!(
                    "platform {key}: asset URL '{}' does not end in .AppImage",
                    asset.url
                ));
            }
        }
        Ok(())
    }
}

/// One release job's unsigned payload: a schema-1 manifest listing only that job's platforms.
/// The driver revisions are optional because only the macOS job knows them; a fragment that
/// carries them is byte-for-byte a [`UpdateManifest`]. [`merge_fragments`] combines fragments
/// into the one manifest that gets signed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadFragment {
    pub schema: u32,
    pub version: String,
    pub published_at: String,
    pub notes_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_driver_version: Option<u32>,
    pub platforms: BTreeMap<String, PlatformAsset>,
}

impl From<UpdateManifest> for PayloadFragment {
    fn from(m: UpdateManifest) -> Self {
        Self {
            schema: m.schema,
            version: m.version,
            published_at: m.published_at,
            notes_url: m.notes_url,
            driver_version: Some(m.driver_version),
            min_driver_version: Some(m.min_driver_version),
            platforms: m.platforms,
        }
    }
}

impl PayloadFragment {
    /// Parses and fully validates fragment bytes, with URLs pinned to `repo`.
    pub fn parse_for_repo(bytes: &[u8], repo: &str) -> Result<Self, String> {
        let f: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid payload JSON: {e}"))?;
        f.validate_for_repo(repo)?;
        Ok(f)
    }

    /// The driver revisions, if this fragment carries them (both or neither).
    pub fn drivers(&self) -> Result<Option<(u32, u32)>, String> {
        match (self.driver_version, self.min_driver_version) {
            (Some(d), Some(m)) => Ok(Some((d, m))),
            (None, None) => Ok(None),
            _ => Err("driver_version and min_driver_version must be given together".into()),
        }
    }

    /// Every [`UpdateManifest`] check, with the driver revisions optional, plus: a fragment
    /// listing [`PLATFORM_MACOS`] must carry them.
    pub fn validate_for_repo(&self, repo: &str) -> Result<(), String> {
        let drivers = self.drivers()?;
        if drivers.is_none() && self.platforms.contains_key(PLATFORM_MACOS) {
            return Err(format!(
                "a payload listing {PLATFORM_MACOS} must carry driver_version and min_driver_version"
            ));
        }
        let (driver_version, min_driver_version) = drivers.unwrap_or((0, 0));
        self.to_manifest(driver_version, min_driver_version)
            .validate_for_repo(repo)
    }

    /// This fragment as a full manifest, if it carries the driver revisions.
    pub fn into_manifest(self) -> Result<UpdateManifest, String> {
        let (d, m) = self.drivers()?.ok_or(
            "the payload carries no driver_version / min_driver_version (only the macOS job knows them)",
        )?;
        Ok(self.to_manifest(d, m))
    }

    fn to_manifest(&self, driver_version: u32, min_driver_version: u32) -> UpdateManifest {
        UpdateManifest {
            schema: self.schema,
            version: self.version.clone(),
            published_at: self.published_at.clone(),
            notes_url: self.notes_url.clone(),
            driver_version,
            min_driver_version,
            platforms: self.platforms.clone(),
        }
    }
}

/// Merges per-job fragments into one schema-1 manifest for `repo`.
///
/// Every fragment is validated first. They must agree on `schema`, `version` (hence the tag)
/// and `notes_url` (the release page); a platform key may appear in only one fragment. The
/// driver revisions come from the fragments that carry them — the macOS fragment must, and any
/// other fragment carrying them must match it exactly. `published_at` is `published_at` if
/// given, otherwise the latest of the fragments' timestamps (jobs finish at different times).
pub fn merge_fragments(
    fragments: &[PayloadFragment],
    repo: &str,
    published_at: Option<&str>,
) -> Result<UpdateManifest, String> {
    let first = fragments.first().ok_or("no payload fragments to merge")?;
    for (i, f) in fragments.iter().enumerate() {
        f.validate_for_repo(repo)
            .map_err(|e| format!("fragment #{}: {e}", i + 1))?;
    }
    let mut drivers: Option<(usize, (u32, u32))> = None;
    let mut platforms: BTreeMap<String, PlatformAsset> = BTreeMap::new();
    let mut owner: BTreeMap<&str, usize> = BTreeMap::new();
    let mut latest = first.published_at.as_str();
    for (i, f) in fragments.iter().enumerate() {
        let n = i + 1;
        if f.schema != first.schema {
            return Err(format!(
                "fragment #{n} has schema {}, fragment #1 has {}",
                f.schema, first.schema
            ));
        }
        if f.version != first.version {
            return Err(format!(
                "fragment #{n} is version {}, fragment #1 is {} (tags differ)",
                f.version, first.version
            ));
        }
        if f.notes_url != first.notes_url {
            return Err(format!(
                "fragment #{n} has notes_url {}, fragment #1 has {}",
                f.notes_url, first.notes_url
            ));
        }
        if let Some(d) = f.drivers()? {
            match drivers {
                None => drivers = Some((n, d)),
                Some((at, seen)) if seen != d => {
                    return Err(format!(
                        "fragment #{n} has driver_version/min_driver_version {}/{}, fragment #{at} has {}/{}",
                        d.0, d.1, seen.0, seen.1
                    ));
                }
                Some(_) => {}
            }
        }
        for (key, asset) in &f.platforms {
            if let Some(at) = owner.insert(key, n) {
                return Err(format!(
                    "platform {key} appears in fragment #{at} and fragment #{n}"
                ));
            }
            platforms.insert(key.clone(), asset.clone());
        }
        // Fixed-width UTC timestamps (validated above) sort lexically.
        if f.published_at.as_str() > latest {
            latest = f.published_at.as_str();
        }
    }
    let (_, (driver_version, min_driver_version)) = drivers.ok_or(
        "no fragment carries driver_version / min_driver_version; the macOS fragment must, since every schema-1 client requires them",
    )?;
    let m = UpdateManifest {
        schema: first.schema,
        version: first.version.clone(),
        published_at: published_at.unwrap_or(latest).to_string(),
        notes_url: first.notes_url.clone(),
        driver_version,
        min_driver_version,
        platforms,
    };
    m.validate_for_repo(repo)?;
    Ok(m)
}

impl PlatformAsset {
    fn validate_for_repo(&self, repo: &str, version: &str) -> Result<(), String> {
        validate_asset_url_for(repo, &self.url, version)?;
        if !is_sha256_hex(&self.sha256) {
            return Err(format!(
                "sha256 '{}' is not 64 lowercase hex digits",
                self.sha256
            ));
        }
        if self.size == 0 || self.size > MAX_ARCHIVE_BYTES {
            return Err(format!(
                "size {} is outside 1..={MAX_ARCHIVE_BYTES}",
                self.size
            ));
        }
        self.min_os.parse::<OsVersion>()?;
        Ok(())
    }

    /// True if `os` meets this asset's `min_os`.
    pub fn supports_os(&self, os: OsVersion) -> Result<bool, String> {
        Ok(os >= self.min_os.parse::<OsVersion>()?)
    }
}

/// `YYYY-MM-DDTHH:MM:SSZ` with plausible field ranges.
fn validate_timestamp(s: &str) -> Result<(), String> {
    let b = s.as_bytes();
    let shape = b.len() == 20
        && b.iter().enumerate().all(|(i, &c)| match i {
            4 | 7 => c == b'-',
            10 => c == b'T',
            13 | 16 => c == b':',
            19 => c == b'Z',
            _ => c.is_ascii_digit(),
        });
    let num = |r: std::ops::Range<usize>| s[r].parse::<u32>().unwrap_or(u32::MAX);
    if !shape
        || !(1..=12).contains(&num(5..7))
        || !(1..=31).contains(&num(8..10))
        || num(11..13) > 23
        || num(14..16) > 59
        || num(17..19) > 60
    {
        return Err(format!(
            "published_at '{s}' is not a UTC timestamp YYYY-MM-DDTHH:MM:SSZ"
        ));
    }
    Ok(())
}

fn is_numeric_host_label(label: &str) -> bool {
    !label.is_empty()
        && (label.bytes().all(|b| b.is_ascii_digit())
            || label
                .strip_prefix("0x")
                .or_else(|| label.strip_prefix("0X"))
                .is_some_and(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit())))
}

/// Validates one URL the updater may fetch, initial or after a redirect: `https://` only,
/// port 443 (or none), no userinfo, a plain DNS host, and no whitespace, control characters
/// or backslashes anywhere.
pub fn validate_redirect_url(url: &str) -> Result<(), String> {
    if url.len() > 4096 {
        return Err("URL is too long".into());
    }
    if url
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return Err(format!(
            "URL '{}' contains whitespace, control characters or backslashes",
            url.escape_debug()
        ));
    }
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| format!("URL '{url}' is not https://"))?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    if authority.contains('@') {
        return Err(format!("URL '{url}' carries credentials"));
    }
    let host = match authority.rsplit_once(':') {
        Some((host, "443")) => host,
        Some(_) => return Err(format!("URL '{url}' uses a port other than 443")),
        None => authority,
    };
    let last_label = host.rsplit('.').next().unwrap_or("");
    let host_ok = !host.is_empty()
        && host.len() <= 253
        && !is_numeric_host_label(last_label)
        && host.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        });
    if !host_ok {
        return Err(format!("URL '{url}' has an invalid host"));
    }
    Ok(())
}

/// Validates the URL the envelope is fetched from (the pinned [`MANIFEST_URL`], or a debug
/// override): the redirect rules, plus a real path.
pub fn validate_manifest_url(url: &str) -> Result<(), String> {
    validate_redirect_url(url)?;
    let rest = &url["https://".len()..];
    let before_query_or_frag = match rest.find(['?', '#']) {
        Some(end) => &rest[..end],
        None => rest,
    };
    match before_query_or_frag.find('/') {
        Some(i) if before_query_or_frag.len() > i + 1 => Ok(()),
        _ => Err(format!("manifest URL '{url}' has no path")),
    }
}

/// The prefix every asset of `version` must start with.
pub fn asset_url_prefix(repo: &str, version: &str) -> String {
    format!("https://github.com/{repo}/releases/download/v{version}/")
}

/// The only release-notes URL accepted for `version`.
pub fn notes_url(repo: &str, version: &str) -> String {
    format!("https://github.com/{repo}/releases/tag/v{version}")
}

/// An archive URL: `https://github.com/deepso7/oto/releases/download/v<version>/<file>`, with
/// a single plain file name (no further path, query or fragment).
pub fn validate_asset_url(url: &str, version: &str) -> Result<(), String> {
    validate_asset_url_for(REPO, url, version)
}

pub fn validate_asset_url_for(repo: &str, url: &str, version: &str) -> Result<(), String> {
    validate_redirect_url(url)?;
    let prefix = asset_url_prefix(repo, version);
    let file = url
        .strip_prefix(&prefix)
        .ok_or_else(|| format!("asset URL '{url}' is not under {prefix}"))?;
    let file_ok = !file.is_empty()
        && !file.starts_with('.')
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'));
    if !file_ok {
        return Err(format!(
            "asset URL '{url}' does not end in a plain file name"
        ));
    }
    Ok(())
}

/// The release notes link must be exactly the release page for `version`.
pub fn validate_notes_url(url: &str, version: &str) -> Result<(), String> {
    validate_notes_url_for(REPO, url, version)
}

fn validate_notes_url_for(repo: &str, url: &str, version: &str) -> Result<(), String> {
    let expected = notes_url(repo, version);
    if url == expected {
        Ok(())
    } else {
        Err(format!("notes_url '{url}' is not {expected}"))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample(version: &str) -> UpdateManifest {
        UpdateManifest {
            schema: 1,
            version: version.into(),
            published_at: "2026-11-27T00:00:00Z".into(),
            notes_url: notes_url(REPO, version),
            driver_version: 1,
            min_driver_version: 0,
            platforms: BTreeMap::from([(
                PLATFORM_MACOS.to_string(),
                PlatformAsset {
                    url: format!("{}Oto-{version}-macos.zip", asset_url_prefix(REPO, version)),
                    sha256: "ab".repeat(32),
                    size: 45_123_456,
                    min_os: "12.0".into(),
                },
            )]),
        }
    }

    #[test]
    fn sample_validates_and_round_trips() {
        let m = sample("0.1.0");
        m.validate().unwrap();
        let bytes = serde_json::to_vec(&m).unwrap();
        assert_eq!(UpdateManifest::parse(&bytes).unwrap(), m);
    }

    #[test]
    fn rejects_bad_manifests() {
        let check = |f: &dyn Fn(&mut UpdateManifest)| {
            let mut m = sample("0.1.0");
            f(&mut m);
            m.validate()
        };
        let check_asset = |f: &dyn Fn(&mut PlatformAsset)| {
            check(&|m| f(m.platforms.get_mut(PLATFORM_MACOS).unwrap()))
        };
        assert!(check(&|m| m.schema = 2).is_err());
        assert!(check(&|m| m.version = "0.1".into()).is_err());
        assert!(check(&|m| m.published_at = "2026-11-27".into()).is_err());
        assert!(check(&|m| m.published_at = "2026-13-27T00:00:00Z".into()).is_err());
        assert!(check(&|m| m.notes_url = notes_url(REPO, "0.0.9")).is_err());
        assert!(check(&|m| m.min_driver_version = 2).is_err());
        assert!(check(&|m| m.platforms.clear()).is_err());
        assert!(check_asset(&|a| a.sha256 = "AB".repeat(32)).is_err());
        assert!(check_asset(&|a| a.sha256 = "ab".repeat(31)).is_err());
        assert!(check_asset(&|a| a.size = 0).is_err());
        assert!(check_asset(&|a| a.size = MAX_ARCHIVE_BYTES + 1).is_err());
        assert!(check_asset(&|a| a.min_os = "twelve".into()).is_err());
        assert!(
            check_asset(&|a| {
                a.url =
                    "https://github.com/deepso7/oto/releases/download/v0.0.9/Oto-0.1.0-macos.zip"
                        .into()
            })
            .is_err()
        );
        assert!(
            check(&|m| {
                let a = m.platforms.remove(PLATFORM_MACOS).unwrap();
                m.platforms.insert("macOS Universal".into(), a);
            })
            .is_err()
        );
        // Wrong repository.
        assert!(sample("0.1.0").validate_for_repo("someone/else").is_err());
    }

    pub(crate) fn linux_asset(version: &str) -> PlatformAsset {
        PlatformAsset {
            url: format!(
                "{}Oto-{version}-x86_64.AppImage",
                asset_url_prefix(REPO, version)
            ),
            sha256: "cd".repeat(32),
            size: 98_765_432,
            min_os: "2.39".into(),
        }
    }

    /// A Linux job's fragment: no driver revisions.
    pub(crate) fn linux_fragment(version: &str) -> PayloadFragment {
        PayloadFragment {
            schema: 1,
            version: version.into(),
            published_at: "2026-11-27T00:05:00Z".into(),
            notes_url: notes_url(REPO, version),
            driver_version: None,
            min_driver_version: None,
            platforms: BTreeMap::from([(
                PLATFORM_LINUX_X86_64_APPIMAGE.to_string(),
                linux_asset(version),
            )]),
        }
    }

    fn mac_fragment(version: &str) -> PayloadFragment {
        let mut m = sample(version);
        m.driver_version = 7;
        m.min_driver_version = 5;
        m.into()
    }

    #[test]
    fn asset_kinds() {
        assert_eq!(
            AssetKind::for_platform(PLATFORM_MACOS),
            Some(AssetKind::MacosAppZip)
        );
        assert_eq!(
            AssetKind::for_platform(PLATFORM_LINUX_X86_64_APPIMAGE),
            Some(AssetKind::AppImage)
        );
        assert_eq!(
            AssetKind::for_platform(PLATFORM_LINUX_AARCH64_APPIMAGE),
            Some(AssetKind::AppImage)
        );
        assert_eq!(AssetKind::for_platform("windows-x86_64"), None);
        let mut m = sample("0.1.0");
        let mut a = linux_asset("0.1.0");
        a.url = format!("{}Oto-0.1.0-linux.zip", asset_url_prefix(REPO, "0.1.0"));
        m.platforms.insert(PLATFORM_LINUX_X86_64_APPIMAGE.into(), a);
        assert!(m.validate().unwrap_err().contains(".AppImage"));
    }

    /// The JSON a macOS client built before Linux support decodes the manifest into: the same
    /// fields, no `deny_unknown_fields`, and the macOS asset looked up by key.
    #[derive(Deserialize)]
    #[allow(dead_code)]
    struct LegacyManifest {
        schema: u32,
        version: String,
        published_at: String,
        notes_url: String,
        driver_version: u32,
        min_driver_version: u32,
        platforms: BTreeMap<String, PlatformAsset>,
    }

    #[test]
    fn mixed_macos_linux_manifest_round_trips() {
        let merged = merge_fragments(
            &[mac_fragment("0.1.0"), linux_fragment("0.1.0")],
            REPO,
            None,
        )
        .unwrap();
        assert_eq!(merged.schema, SCHEMA);
        let bytes = serde_json::to_vec_pretty(&merged).unwrap();
        let seed = [9u8; 32];
        let env = crate::sign_envelope(&bytes, &[("k1", &seed)]).unwrap();
        let env_bytes = serde_json::to_vec(&env).unwrap();
        let trusted = [crate::TrustedKey {
            key_id: "k1",
            pubkey: crate::envelope::public_key(&seed),
        }];
        let (payload, key_id) = crate::verify_envelope(&env_bytes, &trusted).unwrap();
        assert_eq!(key_id, "k1");
        assert_eq!(payload, bytes);

        // An existing macOS client: parses, validates, takes the macOS asset and the driver
        // revisions, and never looks at the Linux entry.
        let m = UpdateManifest::parse(&payload).unwrap();
        assert_eq!(m, merged);
        assert_eq!((m.driver_version, m.min_driver_version), (7, 5));
        assert_eq!(
            m.platforms[PLATFORM_MACOS],
            sample("0.1.0").platforms[PLATFORM_MACOS]
        );
        let legacy: LegacyManifest = serde_json::from_slice(&payload).unwrap();
        assert_eq!(legacy.schema, 1);
        assert!(legacy.platforms.contains_key(PLATFORM_MACOS));

        // A Linux client: same manifest, its own key and glibc minimum.
        let linux = &m.platforms[PLATFORM_LINUX_X86_64_APPIMAGE];
        assert_eq!(linux, &linux_asset("0.1.0"));
        assert!(linux.supports_os("2.39".parse().unwrap()).unwrap());
        assert!(!linux.supports_os("2.35".parse().unwrap()).unwrap());
        assert_eq!(
            AssetKind::for_platform(PLATFORM_LINUX_X86_64_APPIMAGE),
            Some(AssetKind::AppImage)
        );
        assert_eq!(m.published_at, "2026-11-27T00:05:00Z");
    }

    #[test]
    fn merge_keeps_the_macos_driver_revisions() {
        // Order doesn't matter; a Linux fragment that repeats the same revisions is fine.
        let mut linux = linux_fragment("0.1.0");
        let m1 = merge_fragments(&[linux.clone(), mac_fragment("0.1.0")], REPO, None).unwrap();
        assert_eq!((m1.driver_version, m1.min_driver_version), (7, 5));
        assert_eq!(m1.platforms.len(), 2);
        linux.driver_version = Some(7);
        linux.min_driver_version = Some(5);
        let m2 = merge_fragments(&[mac_fragment("0.1.0"), linux], REPO, None).unwrap();
        assert_eq!(m1, m2);
        // A single macOS fragment passes through unchanged.
        let solo = merge_fragments(&[mac_fragment("0.1.0")], REPO, None).unwrap();
        assert_eq!(solo, mac_fragment("0.1.0").into_manifest().unwrap());
        // Explicit timestamp.
        let ts = merge_fragments(
            &[mac_fragment("0.1.0"), linux_fragment("0.1.0")],
            REPO,
            Some("2026-12-01T10:00:00Z"),
        )
        .unwrap();
        assert_eq!(ts.published_at, "2026-12-01T10:00:00Z");
        assert!(merge_fragments(&[mac_fragment("0.1.0")], REPO, Some("yesterday")).is_err());
    }

    #[test]
    fn merge_rejects_mismatches() {
        let mac = mac_fragment("0.1.0");
        let err = |frags: &[PayloadFragment]| merge_fragments(frags, REPO, None).unwrap_err();

        assert!(err(&[]).contains("no payload fragments"));
        // Version (and so tag) mismatch.
        assert!(err(&[mac.clone(), linux_fragment("0.1.1")]).contains("version"));
        // Tag mismatch hidden behind the same version string: the notes URL / asset URL tag.
        let mut f = linux_fragment("0.1.0");
        f.notes_url = notes_url(REPO, "0.1.1");
        assert!(err(&[mac.clone(), f]).contains("notes_url"));
        let mut f = linux_fragment("0.1.0");
        f.platforms
            .get_mut(PLATFORM_LINUX_X86_64_APPIMAGE)
            .unwrap()
            .url = format!(
            "{}Oto-0.1.0-x86_64.AppImage",
            asset_url_prefix(REPO, "0.1.1")
        );
        assert!(err(&[mac.clone(), f]).contains("fragment #2"));
        // Release URL from another repository.
        let mut f = linux_fragment("0.1.0");
        f.notes_url = notes_url("someone/else", "0.1.0");
        assert!(err(&[mac.clone(), f]).contains("fragment #2"));
        // Schema mismatch.
        let mut f = linux_fragment("0.1.0");
        f.schema = 2;
        assert!(err(&[mac.clone(), f]).contains("schema"));
        // Duplicate platform key, identical or conflicting.
        assert!(err(&[mac.clone(), mac.clone()]).contains("appears in"));
        let mut f = linux_fragment("0.1.0");
        let mut dup = f.clone();
        dup.platforms
            .get_mut(PLATFORM_LINUX_X86_64_APPIMAGE)
            .unwrap()
            .sha256 = "ef".repeat(32);
        f.platforms.insert("linux-x86_64-deb".into(), {
            let mut a = linux_asset("0.1.0");
            a.url = format!("{}oto_0.1.0_amd64.deb", asset_url_prefix(REPO, "0.1.0"));
            a
        });
        assert!(err(&[mac.clone(), f, dup]).contains("appears in"));
        // Conflicting driver revisions.
        let mut f = linux_fragment("0.1.0");
        f.driver_version = Some(8);
        f.min_driver_version = Some(5);
        assert!(err(&[mac.clone(), f]).contains("driver_version"));
        // Half a driver pair.
        let mut f = linux_fragment("0.1.0");
        f.driver_version = Some(7);
        assert!(err(&[mac.clone(), f]).contains("together"));
        // Nobody carries the driver revisions.
        assert!(err(&[linux_fragment("0.1.0")]).contains("no fragment carries"));
        // A macOS fragment without them is invalid on its own.
        let mut f = mac.clone();
        f.driver_version = None;
        f.min_driver_version = None;
        assert!(err(&[f, linux_fragment("0.1.0")]).contains("must carry"));
    }

    #[test]
    fn fragments_parse_strictly() {
        let linux = linux_fragment("0.1.0");
        let json = serde_json::to_string(&linux).unwrap();
        assert!(!json.contains("driver_version"));
        assert_eq!(
            PayloadFragment::parse_for_repo(json.as_bytes(), REPO).unwrap(),
            linux
        );
        // A Linux fragment is not a manifest by itself.
        assert!(UpdateManifest::parse(json.as_bytes()).is_err());
        assert!(linux.into_manifest().is_err());
        // A full macOS manifest is a fragment.
        let mac = serde_json::to_vec(&sample("0.1.0")).unwrap();
        PayloadFragment::parse_for_repo(&mac, REPO).unwrap();
        for bad in [&b"not json"[..], b"{}", br#"{"schema":1}"#, b"[]"] {
            assert!(PayloadFragment::parse_for_repo(bad, REPO).is_err());
        }
        // Unknown fields are refused (typos in CI).
        let mut v: serde_json::Value = serde_json::from_slice(&mac).unwrap();
        v["drvier_version"] = 3.into();
        assert!(PayloadFragment::parse_for_repo(v.to_string().as_bytes(), REPO).is_err());
    }

    #[test]
    fn min_os() {
        let a = &sample("0.1.0").platforms[PLATFORM_MACOS];
        assert!(a.supports_os("12.0".parse().unwrap()).unwrap());
        assert!(a.supports_os("27.1.2".parse().unwrap()).unwrap());
        assert!(!a.supports_os("11.7.10".parse().unwrap()).unwrap());
    }

    #[test]
    fn redirect_urls() {
        for ok in [
            MANIFEST_URL,
            "https://release-assets.githubusercontent.com/github-production-release-asset/1?sp=r&sig=x%2By",
            "https://objects.githubusercontent.com:443/a/b",
            "https://example.com",
            "https://example.com?x=1",
            "https://123.example.com/x",
        ] {
            validate_redirect_url(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for bad in [
            "http://github.com/deepso7/oto",
            "HTTPS://github.com/x",
            "ftp://github.com/x",
            "https://user:pass@github.com/x",
            "https://user@github.com/x",
            "https://github.com:8443/x",
            "https://github.com:/x",
            "https://github.com:443:443/x",
            "https:///x",
            "https://[::1]/x",
            "https://127.0.0.1/x",
            "https://127.1/x",
            "https://2130706433/x",
            "https://0177.0.0.1/x",
            "https://0x7f000001/x",
            "https://127.0.0.0x1/x",
            "https://example.123/x",
            "https://git hub.com/x",
            "https://github.com/x y",
            "https://github.com/x\n",
            "https://github.com\\@evil.com/x",
            "https://-github.com/x",
            "https://github..com/x",
            "//github.com/x",
            "github.com/x",
        ] {
            assert!(
                validate_redirect_url(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn manifest_urls() {
        for ok in [
            MANIFEST_URL,
            "https://github.com/a",
            "https://github.com/a?x=1",
            "https://github.com/a#frag",
            "https://github.com:443/a?x=/y#z/w",
        ] {
            validate_manifest_url(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for bad in [
            "https://github.com",
            "https://github.com/",
            "https://github.com/?x=1",
            "https://github.com/#frag",
            "https://github.com/?a=/b",
            "https://github.com/#a/b",
            "https://github.com?a=/b",
            "https://github.com#a/b",
            "https://github.com:443/?x=1",
            "https://127.0.0.1/update.json",
            "http://github.com/deepso7/oto/releases/latest/download/update.json",
        ] {
            assert!(
                validate_manifest_url(bad).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn asset_urls() {
        let good = "https://github.com/deepso7/oto/releases/download/v0.1.0/Oto-0.1.0-macos.zip";
        validate_asset_url(good, "0.1.0").unwrap();
        for bad in [
            "https://github.com/deepso7/oto/releases/download/v0.1.1/Oto-0.1.0-macos.zip",
            "https://github.com/deepso7/oto/releases/download/v0.1.0/",
            "https://github.com/deepso7/oto/releases/download/v0.1.0/../v0.0.1/Oto.zip",
            "https://github.com/deepso7/oto/releases/download/v0.1.0/a/b.zip",
            "https://github.com/deepso7/oto/releases/download/v0.1.0/Oto.zip?x=1",
            "https://github.com/deepso7/oto/releases/download/v0.1.0/Oto.zip#x",
            "https://github.com/deepso7/oto/releases/download/v0.1.0/.hidden",
            "https://github.com/evil/oto/releases/download/v0.1.0/Oto-0.1.0-macos.zip",
            "https://github.com.evil.com/deepso7/oto/releases/download/v0.1.0/Oto.zip",
            "https://evil.com/https://github.com/deepso7/oto/releases/download/v0.1.0/Oto.zip",
            "http://github.com/deepso7/oto/releases/download/v0.1.0/Oto-0.1.0-macos.zip",
            "https://github.com:444/deepso7/oto/releases/download/v0.1.0/Oto-0.1.0-macos.zip",
        ] {
            assert!(
                validate_asset_url(bad, "0.1.0").is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn notes_urls() {
        validate_notes_url(
            "https://github.com/deepso7/oto/releases/tag/v0.1.0",
            "0.1.0",
        )
        .unwrap();
        for bad in [
            "https://github.com/deepso7/oto/releases/tag/v0.1.1",
            "https://github.com/deepso7/oto/releases/tag/v0.1.0/",
            "https://github.com/deepso7/oto/releases/tag/v0.1.0?x",
            "http://github.com/deepso7/oto/releases/tag/v0.1.0",
            "https://evil.com/deepso7/oto/releases/tag/v0.1.0",
            "javascript:alert(1)",
        ] {
            assert!(
                validate_notes_url(bad, "0.1.0").is_err(),
                "{bad:?} should be rejected"
            );
        }
    }
}
