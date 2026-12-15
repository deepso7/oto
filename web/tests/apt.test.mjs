// Unit tests for web/lib/apt.ts, the tryo.to/apt routes (run with `pnpm test` in web/).
import assert from "node:assert/strict";
import test from "node:test";
import { aptResponse, RELEASES } from "../lib/apt.ts";

// A fake GitHub: /releases/latest → tag, and the given assets of that tag.
function github(tag, assets) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    calls.push(url);
    if (url === `${RELEASES}/latest`) {
      assert.equal(init?.redirect, "manual");
      return new Response(null, { status: 302, headers: { location: `${RELEASES}/tag/${tag}` } });
    }
    const name = url.startsWith(`${RELEASES}/download/${tag}/`) && url.slice(`${RELEASES}/download/${tag}/`.length);
    return name in assets ? new Response(assets[name]) : new Response("Not Found", { status: 404 });
  };
  return { fetchImpl, calls };
}

test("index files come from the latest release's assets", async () => {
  const gh = github("v0.1.0", {
    "apt-InRelease": "signed",
    "apt-Release": "release",
    "apt-Release.gpg": "sig",
    "apt-Packages-amd64": "pkgs amd64",
    "apt-Packages-arm64": "pkgs arm64",
  });
  const cases = [
    ["dists/stable/InRelease", "signed", "text/plain; charset=utf-8"],
    ["dists/stable/Release", "release", "text/plain; charset=utf-8"],
    ["dists/stable/Release.gpg", "sig", "application/pgp-signature"],
    ["dists/stable/main/binary-amd64/Packages", "pkgs amd64", "text/plain; charset=utf-8"],
    ["dists/stable/main/binary-arm64/Packages", "pkgs arm64", "text/plain; charset=utf-8"],
  ];
  for (const [path, body, type] of cases) {
    const res = await aptResponse(path, "GET", gh.fetchImpl);
    assert.equal(res.status, 200, path);
    assert.equal(await res.text(), body);
    assert.equal(res.headers.get("content-type"), type);
    assert.equal(res.headers.get("x-oto-release"), "v0.1.0");
    assert.match(res.headers.get("cache-control"), /max-age=300/);
  }
  const head = await aptResponse("dists/stable/InRelease", "HEAD", gh.fetchImpl);
  assert.equal(head.status, 200);
  assert.equal(await head.text(), "");
});

test("pool .debs redirect to that version's GitHub release without asking GitHub", async () => {
  const gh = github("v0.1.0", {});
  for (const arch of ["amd64", "arm64"]) {
    const res = await aptResponse(`pool/v0.0.9/oto_0.0.9_${arch}.deb`, "GET", gh.fetchImpl);
    assert.equal(res.status, 302);
    assert.equal(res.headers.get("location"), `${RELEASES}/download/v0.0.9/oto_0.0.9_${arch}.deb`);
  }
  assert.deepEqual(gh.calls, []);
});

test("anything else is a 404 and never reaches GitHub (no open redirect)", async () => {
  const gh = github("v0.1.0", { "apt-InRelease": "x" });
  for (const path of [
    "",
    "dists/stable",
    "dists/stable/main/binary-i386/Packages",
    "dists/stable/main/binary-amd64/Packages.xz",
    "dists/noble/InRelease",
    "pool/v0.0.9/oto_0.1.0_amd64.deb", // version mismatch
    "pool/v0.0.9/Oto-0.0.9-linux-x86_64.AppImage",
    "pool/v0.0.9/../../evil.deb",
    "pool/v0.0.9/oto_0.0.9_amd64.deb/x",
    "constructor",
    "__proto__",
    "toString",
  ]) {
    const res = await aptResponse(path, "GET", gh.fetchImpl);
    assert.equal(res.status, 404, path);
    assert.equal(res.headers.get("location"), null, path);
  }
  assert.deepEqual(gh.calls, []);
});

test("a latest release without an apt index is a 404, GitHub trouble a 502", async () => {
  assert.equal((await aptResponse("dists/stable/InRelease", "GET", github("v0.0.14", {}).fetchImpl)).status, 404);

  const noRedirect = async () => new Response("html", { status: 200 });
  assert.equal((await aptResponse("dists/stable/InRelease", "GET", noRedirect)).status, 502);

  const down = async () => { throw new TypeError("network"); };
  assert.equal((await aptResponse("dists/stable/InRelease", "GET", down)).status, 502);

  const flaky = async (url) =>
    url.endsWith("/latest")
      ? new Response(null, { status: 302, headers: { location: `${RELEASES}/tag/v0.1.0` } })
      : new Response("oops", { status: 503 });
  assert.equal((await aptResponse("dists/stable/InRelease", "GET", flaky)).status, 502);

  // A redirect somewhere other than one of our tags is not trusted.
  const elsewhere = async () =>
    new Response(null, { status: 302, headers: { location: "https://github.com/evil/oto/releases/tag/v9.9.9" } });
  assert.equal((await aptResponse("dists/stable/InRelease", "GET", elsewhere)).status, 502);
});

test("only GET and HEAD", async () => {
  assert.equal((await aptResponse("dists/stable/InRelease", "POST", github("v0.1.0", {}).fetchImpl)).status, 405);
});
