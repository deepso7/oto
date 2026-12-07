// Ensures the Oto-1 weights (../MODELS.toml) and browser WASM binaries (demo-wasm.json) exist in
// public/demo/{models,wasm}/ (gitignored), so the live hero and /demo work in `pnpm dev` and
// `pnpm build` (including Cloudflare Workers Builds) without storing binaries in git.
//
// Weights (.otow):
//   1. If public/demo/models/<file> already matches the pinned SHA-256, skip it.
//   2. Else if ../crates/oto-dsp/models/<file> exists and matches the SHA-256, copy it.
//   3. Else download from the pinned HTTPS `url`, verify its SHA-256, and write it atomically.
//
// WASM (oto-{simd,scalar}.wasm):
//   1. If public/demo/wasm/<file> matches the pinned SHA-256 in demo-wasm.json, skip it.
//   2. If OTO_LOCAL_WASM=1 and public/demo/wasm/<file> exists, keep the locally built binary.
//   3. Else download from the pinned HTTPS `url` in demo-wasm.json, verify SHA-256, and replace it.
//
// Strict by default (fails `pnpm build` / `pnpm sync-models` if any asset is missing or invalid).
// Pass `--allow-missing` (used by `predev`) to warn instead of failing on network/missing-url errors;
// SHA-256 mismatches always fail.
import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const repo = join(web, "..");
const manifestPath = join(repo, "MODELS.toml");
const wasmManifestPath = join(web, "demo-wasm.json");
const modelsDst = join(web, "public", "demo", "models");
const wasmDst = join(web, "public", "demo", "wasm");
const allowMissing = process.argv.includes("--allow-missing");
const keepLocalWasm = process.env.OTO_LOCAL_WASM === "1";

function parseManifest(text) {
  const models = [];
  let cur = null;
  const flush = () => {
    if (cur && cur.path) models.push(cur);
    cur = null;
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    const header = line.match(/^\[models\.([^\]]+)\](?:\s*#.*)?$/);
    if (header) {
      flush();
      cur = { key: header[1], path: "", url: "", sha256: "" };
      continue;
    }
    if (line.startsWith("[")) {
      flush();
      continue;
    }
    if (!cur) continue;
    const field = line.match(/^(path|url|sha256)\s*=\s*"([^"]*)"/);
    if (field) cur[field[1]] = field[2];
  }
  flush();
  return models;
}

function sha256File(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function sha256Bytes(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

async function fetchVerified(url, expectedSha, to) {
  if (!url || !url.startsWith("https://")) {
    throw new Error(`missing or non-HTTPS URL: ${url || "(empty)"}`);
  }
  if (!/^[0-9a-f]{64}$/.test(expectedSha)) {
    throw new Error(`invalid sha256 for ${url}: ${expectedSha}`);
  }
  let lastErr;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await fetch(url, { redirect: "follow" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} ${res.statusText} fetching ${url}`);
      }
      const bytes = Buffer.from(await res.arrayBuffer());
      const got = sha256Bytes(bytes);
      if (got !== expectedSha) {
        throw new Error(`SHA-256 mismatch for ${url}: expected ${expectedSha}, got ${got}`);
      }
      mkdirSync(dirname(to), { recursive: true });
      const part = `${to}.part.${process.pid}`;
      try {
        writeFileSync(part, bytes);
        renameSync(part, to);
      } catch (err) {
        rmSync(part, { force: true });
        throw err;
      }
      return;
    } catch (err) {
      lastErr = err;
      if (String(err.message).includes("SHA-256 mismatch") || attempt === 3) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, attempt * 1000));
    }
  }
  throw lastErr;
}

const models = parseManifest(readFileSync(manifestPath, "utf8"));
if (models.length === 0) {
  throw new Error(`sync-demo-models: no models found in ${manifestPath}`);
}

let copied = 0, fetched = 0, fresh = 0, missing = 0;

for (const m of models) {
  const name = basename(m.path);
  const from = join(repo, m.path);
  const to = join(modelsDst, name);

  if (existsSync(to)) {
    if (sha256File(to) === m.sha256) {
      fresh++;
      continue;
    }
    rmSync(to, { force: true });
  }

  if (existsSync(from) && sha256File(from) === m.sha256) {
    mkdirSync(modelsDst, { recursive: true });
    copyFileSync(from, to);
    copied++;
    continue;
  }

  try {
    await fetchVerified(m.url, m.sha256, to);
    fetched++;
  } catch (err) {
    if (!allowMissing || String(err.message).includes("SHA-256 mismatch")) {
      throw err;
    }
    console.warn(
      `sync-demo-models: failed to fetch ${name} (${err.message}); run ../scripts/fetch-models.sh or pick the file in the demo instead.`,
    );
    missing++;
  }
}

console.log(
  `sync-demo-models: ${copied} copied, ${fetched} fetched, ${fresh} up to date, ${missing} missing -> ${relative(web, modelsDst)}/`,
);

const REQUIRED_WASM = ["oto-simd.wasm", "oto-scalar.wasm"];
const wasmManifest = JSON.parse(readFileSync(wasmManifestPath, "utf8"));
for (const name of REQUIRED_WASM) {
  if (!wasmManifest[name] || typeof wasmManifest[name] !== "object") {
    throw new Error(`sync-demo-wasm: ${wasmManifestPath} is missing required entry ${name}`);
  }
}
let wasmFresh = 0, wasmLocal = 0, wasmFetched = 0, wasmMissing = 0;

for (const name of REQUIRED_WASM) {
  const entry = wasmManifest[name];
  const to = join(wasmDst, name);
  if (existsSync(to)) {
    if (sha256File(to) === entry.sha256) {
      wasmFresh++;
      continue;
    }
    if (keepLocalWasm) {
      wasmLocal++;
      continue;
    }
    rmSync(to, { force: true });
  }
  try {
    await fetchVerified(entry.url, entry.sha256, to);
    wasmFetched++;
  } catch (err) {
    if (!allowMissing || String(err.message).includes("SHA-256 mismatch")) {
      throw err;
    }
    console.warn(
      `sync-demo-wasm: failed to fetch ${name} (${err.message}); run crates/oto-wasm/build-wasm.sh to build locally.`,
    );
    wasmMissing++;
  }
}

console.log(
  `sync-demo-wasm: ${wasmFetched} fetched, ${wasmFresh} up to date, ${wasmLocal} local, ${wasmMissing} missing -> ${relative(web, wasmDst)}/`,
);
