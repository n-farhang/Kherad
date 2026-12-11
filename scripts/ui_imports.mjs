#!/usr/bin/env node
/* Regenerate every import header under ui/js from what each module uses.
 *
 * The UI has no bundler and no build step, so nothing else keeps the import
 * lines true. Run this after moving a function between modules:
 *
 *     node scripts/ui_imports.mjs
 *
 * It reads each module's exports, finds which of them every other module
 * uses -- with comments and plain strings removed but template literals kept,
 * because that is where the HTML is -- and rewrites the header. Three rules
 * are enforced rather than trusted: nothing imports main.js (the entry), the
 * runtime reaches the router and the shell only through the hooks main.js
 * registers, a page never imports the router, and a page never imports
 * another page -- only pages/stage.js, which dispatches to them, may. */
import fs from "node:fs";
import path from "node:path";

const JS = "ui/js";
const files = [];
(function walk(d) {
  for (const e of fs.readdirSync(d, { withFileTypes: true })) {
    e.isDirectory() ? walk(path.join(d, e.name)) : e.name.endsWith(".js") && files.push(path.join(d, e.name));
  }
})(JS);
const id = (f) => path.relative(JS, f).replace(/\.js$/, "");
// Comments go; strings stay. Stripping quoted strings looked right and was
// not: inside a template literal a quoted attribute swallows the ${...} after
// it, and a name used there vanishes. A spare import costs nothing; a
// missing one is a blank page.
const code = (s) => s
  .replace(/^import [^\n]*\n/gm, "")
  .replace(/\/\*[\s\S]*?\*\//g, "")
  .replace(/(^|[^:])\/\/.*$/gm, "$1");

const exportsOf = new Map();
for (const f of files) {
  const s = fs.readFileSync(f, "utf8"); const names = new Set();
  for (const m of s.matchAll(/^export \{ ([^}]*) \};/gm)) m[1].split(",").map((x) => x.trim()).filter(Boolean).forEach((n) => names.add(n));
  for (const m of s.matchAll(/^export (?:async )?(?:function|const|let) ([\w$]+)/gm)) names.add(m[1]);
  exportsOf.set(id(f), names);
}
const forbidden = (from, to) =>
  to === "main"
  || (from === "runtime" && (to.startsWith("pages/") || to === "shell" || to === "router"))
  || (from.startsWith("pages/") && to === "router")
  || (from.startsWith("pages/") && to.startsWith("pages/") && from !== "pages/stage")
  || from === "polling";

let changed = 0;
for (const f of files) {
  const me = id(f); const s = fs.readFileSync(f, "utf8");
  const body = s.replace(/^import [^\n]*\n/gm, "").replace(/^\n+/, "");
  const used = code(body); const needs = [];
  for (const [other, names] of exportsOf) {
    if (other === me || forbidden(me, other)) continue;
    const mine = exportsOf.get(me) || new Set();
    // A name right after a backslash is an escape in a string ("\n", "\t"), never a use.
    const hit = [...names].filter((n) => !mine.has(n)
      && new RegExp("(?<![\\w$.#\\\\])" + n.replace("$", "\\$") + "(?![\\w$])").test(used));
    if (hit.length) needs.push([other, hit]);
  }
  const depth = me.split("/").length - 1;
  const rel = (to) => (depth ? "../".repeat(depth) : "./") + to + ".js";
  const header = needs.map(([o, n]) => `import { ${n.join(", ")} } from "${rel(o)}";`).join("\n");
  const out = (header ? header + "\n\n" : "") + body;
  if (out !== s) { fs.writeFileSync(f, out); changed += 1; }
  if (process.argv.includes("--graph")) console.log(me.padEnd(18), "->", needs.map(([o]) => o).join(", ") || "-");
}
console.log(`${changed} header(s) rewritten`);
