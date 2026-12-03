// Release version and download links, resolved at build time from the workspace Cargo.toml
// (release-plz bumps `[workspace.package] version` for every release), so the site never
// advertises a stale version. Artifact names must match what the release scripts publish:
// scripts/macos/release.sh and scripts/linux/{package-deb,appimage,build}.sh.
import cargoToml from "../../Cargo.toml?raw";

function workspaceVersion(toml: string): string {
  const section = toml.split(/^\[workspace\.package\]\s*$/m)[1]?.split(/^\[/m)[0] ?? "";
  const version = section.match(/^version\s*=\s*"([^"]+)"/m)?.[1];
  if (!version) throw new Error("web/lib/release.ts: no [workspace.package] version in Cargo.toml");
  return version;
}

export const VERSION = workspaceVersion(cargoToml);
export const REPO = "https://github.com/deepso7/oto";
export const RELEASES = `${REPO}/releases/latest`;
const download = (file: string) => `${REPO}/releases/download/v${VERSION}/${file}`;

export const MAC_DMG = { file: `Oto-${VERSION}.dmg`, href: download(`Oto-${VERSION}.dmg`) };
export const BREW_INSTALL = "brew install --cask deepso7/oto/oto";

export const LINUX_DEB = { file: `oto_${VERSION}_amd64.deb`, href: download(`oto_${VERSION}_amd64.deb`) };
export const LINUX_APPIMAGE = {
  file: `Oto-${VERSION}-linux-x86_64.AppImage`,
  href: download(`Oto-${VERSION}-linux-x86_64.AppImage`),
};
export const LINUX_TARBALL = {
  file: `oto-${VERSION}-linux-x86_64.tar.gz`,
  href: download(`oto-${VERSION}-linux-x86_64.tar.gz`),
};
