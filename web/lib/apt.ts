// The apt repository at https://tryo.to/apt (pages/apt/[...path].astro). Nothing is stored here:
// every release carries its own signed index (scripts/linux/apt-repo.sh, uploaded by
// scripts/macos/publish-release.sh), so the index files come from the latest release and the
// .deb files are redirects to GitHub Releases. apt checks everything against the key at
// /apt/oto.gpg (public/apt/oto.gpg), so this code is not trusted with integrity.
//
//   dists/stable/{InRelease,Release,Release.gpg}   ← apt-{InRelease,Release,Release.gpg}
//   dists/stable/main/binary-<arch>/Packages       ← apt-Packages-<arch>      (amd64, arm64)
//   pool/vX.Y.Z/oto_X.Y.Z_<arch>.deb               → 302 to releases/download/vX.Y.Z/...
//
// Keep this layout in step with `layout` in scripts/linux/apt-repo.sh.

export const RELEASES = "https://github.com/deepso7/oto/releases";

const INDEX: Record<string, { asset: string; type: string }> = {
  "dists/stable/InRelease": { asset: "apt-InRelease", type: "text/plain; charset=utf-8" },
  "dists/stable/Release": { asset: "apt-Release", type: "text/plain; charset=utf-8" },
  "dists/stable/Release.gpg": { asset: "apt-Release.gpg", type: "application/pgp-signature" },
  "dists/stable/main/binary-amd64/Packages": { asset: "apt-Packages-amd64", type: "text/plain; charset=utf-8" },
  "dists/stable/main/binary-arm64/Packages": { asset: "apt-Packages-arm64", type: "text/plain; charset=utf-8" },
};
const POOL = /^pool\/v(\d+\.\d+\.\d+)\/(oto_\1_(?:amd64|arm64)\.deb)$/;
const LATEST_TAG = /^https:\/\/github\.com\/deepso7\/oto\/releases\/tag\/(v\d+\.\d+\.\d+)$/;

// The index changes only when a release is published; a short TTL picks that up within minutes.
const INDEX_MAX_AGE = 300;

type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

const text = (status: number, body: string) =>
  new Response(body, { status, headers: { "content-type": "text/plain; charset=utf-8" } });

// The tag GitHub's /releases/latest redirect points at. A draft or a pre-release never is.
async function latestTag(fetchImpl: Fetch): Promise<string | null> {
  const res = await fetchImpl(`${RELEASES}/latest`, { redirect: "manual" });
  return LATEST_TAG.exec(res.headers.get("location") ?? "")?.[1] ?? null;
}

export async function aptResponse(path: string, method: string, fetchImpl: Fetch = fetch): Promise<Response> {
  if (method !== "GET" && method !== "HEAD") return text(405, "method not allowed\n");

  const pool = POOL.exec(path);
  if (pool) {
    return new Response(null, {
      status: 302,
      headers: {
        location: `${RELEASES}/download/v${pool[1]}/${pool[2]}`,
        "cache-control": "public, max-age=86400",
      },
    });
  }

  const index = INDEX[path];
  if (!index) return text(404, "not found\n");
  let tag: string | null;
  let upstream: Response;
  try {
    tag = await latestTag(fetchImpl);
    if (!tag) return text(502, "couldn't find the latest release\n");
    // A tag's assets never change once published (releases are immutable), so the edge may keep them.
    upstream = await fetchImpl(`${RELEASES}/download/${tag}/${index.asset}`, {
      cf: { cacheTtl: 86400, cacheEverything: true },
    } as RequestInit);
  } catch {
    return text(502, "GitHub is unreachable\n");
  }
  // Releases from before the apt repository have no index.
  if (upstream.status === 404) return text(404, `${tag} has no apt index\n`);
  if (!upstream.ok) return text(502, `GitHub answered ${upstream.status}\n`);
  return new Response(method === "HEAD" ? null : upstream.body, {
    headers: {
      "content-type": index.type,
      "cache-control": `public, max-age=${INDEX_MAX_AGE}`,
      "x-oto-release": tag,
    },
  });
}
