// Copies the trained Oto-1 weights from crates/oto-dsp/models/ into public/demo/models/ (gitignored),
// so /demo/models/<id>.otow works in `npm run dev` and `npm run build` without a second copy in git.
// Runs as predev/prebuild; run it directly with `npm run sync-models`. Skips files that are missing
// (with a note) or already up to date (same size and mtime).
import { copyFileSync, existsSync, mkdirSync, statSync, utimesSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(web, "..", "crates", "oto-dsp", "models");
const dst = join(web, "public", "demo", "models");
const MODELS = [
  "oto1_clean.otow",
  "oto1_isolate.otow",
  "oto1_lite_clean.otow",
  "oto1_lite_isolate.otow",
];

let copied = 0, fresh = 0, missing = 0;
for (const name of MODELS) {
  const from = join(src, name);
  const to = join(dst, name);
  if (!existsSync(from)) {
    console.warn(`sync-demo-models: ${relative(web, from)} not found; /demo/models/${name} will 404 (pick the file in the demo instead).`);
    missing++;
    continue;
  }
  const s = statSync(from);
  if (existsSync(to)) {
    const d = statSync(to);
    if (d.size === s.size && Math.abs(d.mtimeMs - s.mtimeMs) < 1) {
      fresh++;
      continue;
    }
  }
  mkdirSync(dst, { recursive: true });
  copyFileSync(from, to);
  utimesSync(to, s.atimeMs / 1000, s.mtimeMs / 1000); // keep the source mtime so the next run sees it as up to date
  copied++;
}
console.log(`sync-demo-models: ${copied} copied, ${fresh} up to date, ${missing} missing -> ${relative(web, dst)}/`);
