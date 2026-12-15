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

// Linux ships for x86_64 and aarch64; the .deb uses Debian's names (amd64, arm64).
const linuxFiles = (arch: string, debArch: string) => {
  const file = (name: string) => ({ file: name, href: download(name) });
  return {
    deb: file(`oto_${VERSION}_${debArch}.deb`),
    appimage: file(`Oto-${VERSION}-linux-${arch}.AppImage`),
    tarball: file(`oto-${VERSION}-linux-${arch}.tar.gz`),
  };
};
export const LINUX_X86_64 = linuxFiles("x86_64", "amd64");
export const LINUX_AARCH64 = linuxFiles("aarch64", "arm64");

// The apt repository (packaging/linux/README.md); /etc/apt/keyrings exists on Ubuntu 22.04+ and
// Debian 12+. web/docs/installation.mdx has the same commands.
export const APT_INSTALL = [
  "curl -fsSL https://tryo.to/apt/oto.gpg | sudo tee /etc/apt/keyrings/oto.gpg > /dev/null",
  'echo "deb [signed-by=/etc/apt/keyrings/oto.gpg] https://tryo.to/apt stable main" | sudo tee /etc/apt/sources.list.d/oto.list',
  "sudo apt update && sudo apt install oto",
];
