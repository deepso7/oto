//! Start at login.
//!
//! On macOS this is a LaunchAgent plist in `~/Library/LaunchAgents` that starts the executable
//! inside `Oto.app` (SMAppService needs a Developer ID-signed bundle). It is only offered when
//! Oto runs from an app bundle: a `cargo run` binary has no Info.plist, so macOS would refuse it
//! the microphone, and its path is a build directory that will not last.
//!
//! On Linux it's an XDG autostart entry, `~/.config/autostart/dev.oto.app.desktop`, that starts
//! the AppImage (or the installed binary) with `--autostart` after a short delay, so GNOME's
//! tray extension has a chance to load first. Development builds and Flatpak can't register.

/// The flag the login item starts Oto with (Linux): wait a little for a tray host.
pub const AUTOSTART_ARG: &str = "--autostart";

/// Whether Oto starts at login.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Registered, and the registration points at the app that is running now.
    Enabled,
    /// Not registered, or registered for some other copy of Oto.
    Disabled,
    /// This process can't be registered (see [`UNAVAILABLE`]).
    Unavailable,
}

/// Why start at login can't be turned on; what [`set`] returns as its error in that case.
#[cfg(not(target_os = "linux"))]
pub const UNAVAILABLE: &str =
    "Start at login needs Oto.app. Move Oto to your Applications folder and open it from there.";
#[cfg(target_os = "linux")]
pub const UNAVAILABLE: &str = "Start at login needs an installed Oto: the AppImage, or the .deb or tarball package. Development builds and Flatpak can\u{2019}t register.";

pub fn is_enabled() -> bool {
    status() == Status::Enabled
}

/// False when turning start at login on would fail with [`UNAVAILABLE`].
pub fn is_available() -> bool {
    status() != Status::Unavailable
}

#[cfg(target_os = "macos")]
pub(crate) use macos::registrable_bundle;
#[cfg(target_os = "macos")]
pub use macos::{set, status};

#[cfg(target_os = "macos")]
mod macos {
    use super::{Status, UNAVAILABLE};
    use std::path::{Path, PathBuf};

    /// The LaunchAgent's label and file name; also the app's bundle identifier.
    const LABEL: &str = "dev.oto.app";

    /// The app bundle `exe` (a resolved path) can be registered as, if any. Gatekeeper runs a
    /// quarantined app from a random read-only "translocated" path that is gone after it
    /// quits, so that doesn't count.
    pub(crate) fn registrable_bundle(exe: &Path) -> Option<PathBuf> {
        let translocated = exe
            .components()
            .any(|c| c.as_os_str() == "AppTranslocation");
        crate::driver::app_bundle(exe).filter(|_| !translocated)
    }

    fn xml_escape(s: &str) -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }

    fn xml_unescape(s: &str) -> String {
        s.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&amp;", "&")
    }

    /// The LaunchAgent that starts `program` at login.
    pub(super) fn agent_plist(program: &Path) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>{LABEL}</string>
	<key>AssociatedBundleIdentifiers</key>
	<array>
		<string>{LABEL}</string>
	</array>
	<key>ProgramArguments</key>
	<array>
		<string>{}</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
</dict>
</plist>
"#,
            xml_escape(&program.to_string_lossy())
        )
    }

    /// The program a LaunchAgent plist starts: the first of its `ProgramArguments`.
    pub(super) fn registered_program(plist: &str) -> Option<PathBuf> {
        let (_, rest) = plist.split_once("<key>ProgramArguments</key>")?;
        let (array, _) = rest.split_once("</array>")?;
        let (_, rest) = array.split_once("<string>")?;
        let (program, _) = rest.split_once("</string>")?;
        Some(PathBuf::from(xml_unescape(program)))
    }

    /// `exe` is the running executable (resolved); `plist` is the LaunchAgent on disk, if any.
    pub(super) fn status_for(exe: &Path, plist: Option<&str>) -> Status {
        let Some(bundle) = registrable_bundle(exe) else {
            return Status::Unavailable;
        };
        let registered = plist
            .and_then(registered_program)
            .and_then(|p| crate::driver::app_bundle(&p));
        if registered == Some(bundle) {
            Status::Enabled
        } else {
            Status::Disabled
        }
    }

    fn agent_file() -> Result<PathBuf, String> {
        let home = dirs::home_dir().ok_or("Couldn't find your home folder.")?;
        Ok(home
            .join("Library/LaunchAgents")
            .join(format!("{LABEL}.plist")))
    }

    fn current_exe() -> Option<PathBuf> {
        std::env::current_exe().and_then(|p| p.canonicalize()).ok()
    }

    pub fn status() -> Status {
        let Some(exe) = current_exe() else {
            return Status::Unavailable;
        };
        let plist = agent_file()
            .ok()
            .and_then(|f| std::fs::read_to_string(f).ok());
        status_for(&exe, plist.as_deref())
    }

    /// Turns start at login on or off. Turning it on fails with [`UNAVAILABLE`] outside an app
    /// bundle; turning it off always removes the registration, whoever it pointed at.
    pub fn set(on: bool) -> Result<(), String> {
        let fail = |e: std::io::Error| format!("Couldn't change start at login: {e}");
        let file = agent_file()?;
        if !on {
            return match std::fs::remove_file(&file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(fail(e)),
                _ => Ok(()),
            };
        }
        let exe = current_exe()
            .filter(|exe| registrable_bundle(exe).is_some())
            .ok_or(UNAVAILABLE)?;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(fail)?;
        }
        // Write beside it and rename, so launchd never reads half a file.
        let tmp = file.with_extension("plist.tmp");
        std::fs::write(&tmp, agent_plist(&exe)).map_err(fail)?;
        std::fs::rename(&tmp, &file).map_err(fail)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod other {
    use super::Status;
    use auto_launch::{AutoLaunch, AutoLaunchBuilder};

    fn launcher() -> Result<AutoLaunch, String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut b = AutoLaunchBuilder::new();
        b.set_app_name("dev.oto.app")
            .set_app_path(&exe.to_string_lossy());
        b.build().map_err(|e| e.to_string())
    }

    pub fn status() -> Status {
        match launcher().and_then(|l| l.is_enabled().map_err(|e| e.to_string())) {
            Ok(true) => Status::Enabled,
            _ => Status::Disabled,
        }
    }

    pub fn set(on: bool) -> Result<(), String> {
        let l = launcher()?;
        let r = if on { l.enable() } else { l.disable() };
        r.map_err(|e| format!("Couldn't change start at login: {e}"))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub use other::{set, status};

#[cfg(target_os = "linux")]
pub use linux::{set, status};

#[cfg(target_os = "linux")]
pub(crate) mod linux {
    use super::{Status, UNAVAILABLE};
    use std::path::{Path, PathBuf};

    /// The entry's file name: the app id, as the `.desktop` file Oto installs is named.
    const FILE: &str = "dev.oto.app.desktop";
    use super::AUTOSTART_ARG;

    /// Where Oto may run from to register: the package managers' and users' install places.
    /// Anything else (a build directory, Downloads) won't last.
    pub(crate) fn installed_path(exe: &Path, home: Option<&Path>) -> bool {
        if !exe.is_absolute()
            || exe
                .components()
                .any(|c| c.as_os_str() == "target" || c.as_os_str() == "..")
        {
            return false;
        }
        let system = ["/usr/bin", "/usr/local/bin", "/usr/lib", "/opt"];
        if system.iter().any(|p| exe.starts_with(p)) {
            return true;
        }
        home.is_some_and(|h| {
            [
                ".local/bin",
                ".local/opt",
                ".local/share",
                "bin",
                "Applications",
            ]
            .iter()
            .any(|p| exe.starts_with(h.join(p)))
        })
    }

    /// The AppImage this process runs from, if `$APPIMAGE` names it provably: an absolute,
    /// canonical path ending in `.AppImage` whose `O_NOFOLLOW` descriptor is the backing inode
    /// the AppImage runtime handed over, with this executable on its FUSE mount
    /// ([`crate::updater::appimage::verify_appimage_backing`], the identity the updater uses
    /// too). `None` in extract-and-run mode.
    pub(crate) fn verified_appimage_path(appimage: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
        let p = PathBuf::from(appimage?);
        let named = p
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".AppImage"));
        if !named {
            return None;
        }
        crate::updater::appimage::verify_appimage_backing(&p).map(|b| b.path)
    }

    /// What the entry should start: the AppImage, else the installed executable. `None` when
    /// this copy can't register (Flatpak, a development build).
    pub(crate) fn target_for(
        appimage: Option<PathBuf>,
        exe: Option<PathBuf>,
        home: Option<&Path>,
        flatpak: bool,
        debug_build: bool,
    ) -> Option<PathBuf> {
        if flatpak {
            return None;
        }
        if let Some(image) = appimage {
            return Some(image);
        }
        exe.filter(|e| !debug_build && installed_path(e, home))
    }

    fn target() -> Option<PathBuf> {
        target_for(
            verified_appimage_path(std::env::var_os("APPIMAGE").as_deref()),
            std::env::current_exe().and_then(|p| p.canonicalize()).ok(),
            dirs::home_dir().as_deref(),
            std::env::var_os("FLATPAK_ID").is_some(),
            cfg!(debug_assertions),
        )
    }

    /// Quotes `program` as an `Exec` argument (Desktop Entry spec): inside double quotes `"`,
    /// `` ` ``, `$` and `\` take a backslash; then the value's own escaping doubles every
    /// backslash, and `%` becomes `%%` (a field code otherwise).
    pub(crate) fn exec_quote(program: &str) -> String {
        let mut quoted = String::from("\"");
        for c in program.chars() {
            if matches!(c, '"' | '`' | '$' | '\\') {
                quoted.push('\\');
            }
            quoted.push(c);
        }
        quoted.push('"');
        quoted.replace('\\', "\\\\").replace('%', "%%")
    }

    /// The program an `Exec` value starts: its first argument, unquoted.
    pub(crate) fn exec_program(exec: &str) -> Option<PathBuf> {
        // Undo the value escaping first, then the argument quoting.
        let mut value = String::new();
        let mut chars = exec.trim().chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('\\') => value.push('\\'),
                    Some('s') => value.push(' '),
                    Some(other) => {
                        value.push('\\');
                        value.push(other);
                    }
                    None => value.push('\\'),
                }
            } else {
                value.push(c);
            }
        }
        let value = value.replace("%%", "%");
        let mut chars = value.chars();
        let mut program = String::new();
        match chars.next()? {
            '"' => loop {
                match chars.next()? {
                    '"' => break,
                    '\\' => program.push(chars.next()?),
                    c => program.push(c),
                }
            },
            c => {
                program.push(c);
                program.extend(chars.take_while(|c| !c.is_whitespace()));
            }
        }
        Some(PathBuf::from(program))
    }

    /// The autostart entry that starts `program` at login.
    pub(crate) fn desktop_entry(program: &Path) -> String {
        format!(
            "[Desktop Entry]\n\
             Type=Application\n\
             Name=Oto\n\
             Comment=Noise cancellation for your microphone\n\
             Exec={} {AUTOSTART_ARG}\n\
             Icon=dev.oto.app\n\
             Terminal=false\n\
             StartupWMClass=dev.oto.app\n\
             X-GNOME-Autostart-enabled=true\n\
             X-GNOME-Autostart-Delay=3\n",
            exec_quote(&program.to_string_lossy())
        )
    }

    /// The program an entry starts, unless the entry is switched off (`Hidden=true`,
    /// `X-GNOME-Autostart-enabled=false`).
    pub(crate) fn registered_program(entry: &str) -> Option<PathBuf> {
        let mut in_entry = false;
        let mut program = None;
        for line in entry.lines().map(str::trim) {
            if line.starts_with('[') {
                in_entry = line == "[Desktop Entry]";
                continue;
            }
            if !in_entry {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            match (key.trim(), value.trim()) {
                ("Hidden", "true") | ("X-GNOME-Autostart-enabled", "false") => return None,
                ("Exec", exec) => program = exec_program(exec),
                _ => {}
            }
        }
        program
    }

    /// `target` is what this copy would register; `entry` is the autostart file, if any.
    pub(crate) fn status_for(target: Option<&Path>, entry: Option<&str>) -> Status {
        let Some(target) = target else {
            return Status::Unavailable;
        };
        if entry.and_then(registered_program).as_deref() == Some(target) {
            Status::Enabled
        } else {
            Status::Disabled
        }
    }

    fn entry_file() -> Result<PathBuf, String> {
        let config = dirs::config_dir().ok_or("Couldn\u{2019}t find your config folder.")?;
        Ok(config.join("autostart").join(FILE))
    }

    pub fn status() -> Status {
        let entry = entry_file()
            .ok()
            .and_then(|f| std::fs::read_to_string(f).ok());
        status_for(target().as_deref(), entry.as_deref())
    }

    /// Turns start at login on or off. Turning it on fails with [`UNAVAILABLE`] for a copy that
    /// can't register; turning it off always removes the entry, whoever it pointed at.
    pub fn set(on: bool) -> Result<(), String> {
        let fail = |e: std::io::Error| format!("Couldn\u{2019}t change start at login: {e}");
        let file = entry_file()?;
        if !on {
            return match std::fs::remove_file(&file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(fail(e)),
                _ => Ok(()),
            };
        }
        let program = target().ok_or(UNAVAILABLE)?;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(fail)?;
        }
        // Write beside it and rename, so the session never reads half a file.
        let tmp = file.with_extension("desktop.tmp");
        std::fs::write(&tmp, desktop_entry(&program)).map_err(fail)?;
        std::fs::rename(&tmp, &file).map_err(fail)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::Status;
    use super::macos::*;
    use std::path::Path;

    const APP_EXE: &str = "/Applications/Oto.app/Contents/MacOS/oto-app";

    #[test]
    fn only_an_app_bundle_can_be_registered() {
        assert_eq!(
            registrable_bundle(Path::new(APP_EXE)).unwrap(),
            Path::new("/Applications/Oto.app")
        );
        assert_eq!(
            registrable_bundle(Path::new("/repo/target/debug/oto-app")),
            None
        );
        let translocated =
            "/private/var/folders/ab/T/AppTranslocation/1234/d/Oto.app/Contents/MacOS/oto-app";
        assert_eq!(registrable_bundle(Path::new(translocated)), None);
    }

    #[test]
    fn a_dev_binary_is_unavailable_even_if_registered() {
        let exe = Path::new("/repo/target/debug/oto-app");
        assert_eq!(status_for(exe, None), Status::Unavailable);
        assert_eq!(
            status_for(exe, Some(&agent_plist(exe))),
            Status::Unavailable
        );
    }

    #[test]
    fn enabled_only_when_the_registration_is_this_app() {
        let exe = Path::new(APP_EXE);
        assert_eq!(status_for(exe, None), Status::Disabled);
        assert_eq!(status_for(exe, Some("not a plist")), Status::Disabled);
        assert_eq!(status_for(exe, Some(&agent_plist(exe))), Status::Enabled);
        // A stale registration: a dev binary, or another copy of the app.
        for other in [
            "/repo/target/debug/oto-app",
            "/Users/me/Downloads/Oto.app/Contents/MacOS/oto-app",
        ] {
            let plist = agent_plist(Path::new(other));
            assert_eq!(status_for(exe, Some(&plist)), Status::Disabled, "{other}");
        }
    }

    #[test]
    fn the_plist_round_trips_awkward_paths() {
        let exe = Path::new("/Users/a & b/<Apps>/Oto.app/Contents/MacOS/oto-app");
        let plist = agent_plist(exe);
        assert!(plist.contains(
            "<string>/Users/a &amp; b/&lt;Apps&gt;/Oto.app/Contents/MacOS/oto-app</string>"
        ));
        assert_eq!(registered_program(&plist).unwrap(), exe);
        assert_eq!(status_for(exe, Some(&plist)), Status::Enabled);
    }

    #[test]
    fn reads_the_plist_older_versions_wrote() {
        // auto-launch's layout: everything in the array on one line.
        let old = "<key>Label</key>\n<string>dev.oto.app</string>\n<key>AssociatedBundleIdentifiers</key>\n<array></array>\n<key>ProgramArguments</key>\n<array><string>/Applications/Oto.app/Contents/MacOS/oto-app</string></array>";
        assert_eq!(registered_program(old).unwrap(), Path::new(APP_EXE));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod linux_tests {
    use super::Status;
    use super::linux::*;
    use std::path::{Path, PathBuf};

    const HOME: &str = "/home/me";

    #[test]
    fn the_entry_starts_oto_with_autostart_after_a_delay() {
        let image = Path::new("/home/me/Applications/Oto-0.1.0-linux-x86_64.AppImage");
        let entry = desktop_entry(image);
        assert!(entry.starts_with("[Desktop Entry]\n"));
        assert!(entry.contains("\nX-GNOME-Autostart-Delay=3\n"));
        assert!(entry.contains("\nType=Application\n"));
        assert!(entry.contains(&format!("\nExec=\"{}\" --autostart\n", image.display())));
        assert_eq!(registered_program(&entry).as_deref(), Some(image));
        assert_eq!(status_for(Some(image), Some(&entry)), Status::Enabled);
    }

    #[test]
    fn exec_quoting_round_trips_awkward_paths() {
        for p in [
            "/home/a b/Apps/Oto.AppImage",
            "/home/me/100%/Oto.AppImage",
            "/home/me/$HOME`x`/\"q\"/back\\slash/Oto.AppImage",
        ] {
            let entry = desktop_entry(Path::new(p));
            assert_eq!(
                registered_program(&entry),
                Some(PathBuf::from(p)),
                "{entry}"
            );
        }
        // Unquoted entries other tools wrote.
        assert_eq!(
            exec_program("/usr/bin/oto-app --autostart"),
            Some(PathBuf::from("/usr/bin/oto-app"))
        );
    }

    #[test]
    fn switched_off_or_foreign_entries_are_disabled() {
        let target = Path::new("/usr/bin/oto-app");
        let entry = desktop_entry(target);
        assert_eq!(status_for(Some(target), None), Status::Disabled);
        assert_eq!(
            status_for(Some(target), Some(&format!("{entry}Hidden=true\n"))),
            Status::Disabled
        );
        assert_eq!(
            status_for(
                Some(target),
                Some(&entry.replace("enabled=true", "enabled=false"))
            ),
            Status::Disabled
        );
        let other = desktop_entry(Path::new("/opt/old/oto-app"));
        assert_eq!(status_for(Some(target), Some(&other)), Status::Disabled);
        assert_eq!(status_for(Some(target), Some("garbage")), Status::Disabled);
    }

    #[test]
    fn dev_builds_and_flatpak_are_unavailable() {
        let home = Some(Path::new(HOME));
        let dev = PathBuf::from("/home/me/src/oto/target/debug/oto-app");
        let release = PathBuf::from("/home/me/src/oto/target/release/oto-app");
        let installed = PathBuf::from("/usr/bin/oto-app");
        assert_eq!(
            target_for(None, Some(dev.clone()), home, false, false),
            None
        );
        assert_eq!(target_for(None, Some(release), home, false, false), None);
        assert_eq!(
            target_for(
                None,
                Some(PathBuf::from("/home/me/Downloads/oto-app")),
                home,
                false,
                false
            ),
            None
        );
        // A debug build never registers, wherever it is.
        assert_eq!(
            target_for(None, Some(installed.clone()), home, false, true),
            None
        );
        assert_eq!(
            target_for(None, Some(installed.clone()), home, false, false),
            Some(installed.clone())
        );
        assert_eq!(
            target_for(
                None,
                Some(PathBuf::from("/home/me/.local/bin/oto-app")),
                home,
                false,
                false
            ),
            Some(PathBuf::from("/home/me/.local/bin/oto-app"))
        );
        // The AppImage wins over the executable inside its mount.
        let image = PathBuf::from("/home/me/Apps/Oto.AppImage");
        assert_eq!(
            target_for(
                Some(image.clone()),
                Some(PathBuf::from("/tmp/.mount_OtoXYZ/usr/bin/oto-app")),
                home,
                false,
                false
            ),
            Some(image.clone())
        );
        // Flatpak never registers.
        assert_eq!(
            target_for(Some(image), Some(installed.clone()), home, true, false),
            None
        );
        assert_eq!(target_for(None, Some(installed), home, true, false), None);
        assert_eq!(
            status_for(None, Some(&desktop_entry(&dev))),
            Status::Unavailable
        );
    }

    #[test]
    fn only_a_real_appimage_counts() {
        use std::os::unix::fs::MetadataExt;
        let dir = std::env::temp_dir().join(format!("oto-login-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir = dir.canonicalize().unwrap();
        let image = dir.join("Oto.AppImage");
        std::fs::write(&image, b"\x7fELF").unwrap();
        let link = dir.join("Link.AppImage");
        std::os::unix::fs::symlink(&image, &link).unwrap();
        let other = dir.join("oto-app");
        std::fs::write(&other, b"").unwrap();
        // Without the runtime's handoff (extract-and-run, a plain binary): nothing is verified.
        crate::updater::appimage::fake_handoff(None, true);
        assert_eq!(verified_appimage_path(Some(image.as_os_str())), None);
        // With it, only the handed-over inode counts.
        let m = std::fs::metadata(&image).unwrap();
        crate::updater::appimage::fake_handoff(Some((m.dev(), m.ino())), true);
        assert_eq!(
            verified_appimage_path(Some(image.as_os_str())),
            Some(image.clone())
        );
        assert_eq!(verified_appimage_path(Some(link.as_os_str())), None);
        assert_eq!(verified_appimage_path(Some(other.as_os_str())), None);
        assert_eq!(verified_appimage_path(Some("Oto.AppImage".as_ref())), None);
        assert_eq!(verified_appimage_path(None), None);
        crate::updater::appimage::fake_handoff(None, false);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
