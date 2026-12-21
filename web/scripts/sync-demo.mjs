// Copies ../demo-repo into src/data/demo-repo.json for the /demo IDE panel.
// If ../demo-repo is missing (e.g. a deploy that uploads only web/), the committed JSON is kept.
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..", "demo-repo");
const out = join(here, "..", "src", "data", "demo-repo.json");

if (!existsSync(root)) {
  console.log(`sync-demo: ${root} not found; keeping ${out}`);
  process.exit(0);
}

const files = [];
function walk(dir) {
  for (const name of readdirSync(dir).sort()) {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) {
      walk(full);
      continue;
    }
    // Never ship real env files; the template .env.example is fine.
    if (name === ".env" || (name.startsWith(".env.") && name !== ".env.example")) continue;
    const path = relative(root, full).split("\\").join("/");
    files.push({ path, content: readFileSync(full, "utf8").replace(/\r\n/g, "\n") });
  }
}
walk(root);

mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify({ root: "demo-repo", files }, null, 2) + "\n");
console.log(`sync-demo: ${files.length} files -> src/data/demo-repo.json`);
