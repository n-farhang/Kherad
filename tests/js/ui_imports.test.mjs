/* The import-header regenerator (scripts/ui_imports.mjs) on a tree of its own.
 *
 * It finds uses by name in the code with strings kept, so the escape "\n" in a
 * string once read as a use of dom.js's `n` and gave five modules an import they
 * never used. These pin that an escape is not a use and a real use still is.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const SCRIPT = path.resolve("scripts/ui_imports.mjs");

function regenerate(modules) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "ui-imports-"));
  try {
    fs.mkdirSync(path.join(root, "ui/js"), { recursive: true });
    for (const [name, text] of Object.entries(modules)) fs.writeFileSync(path.join(root, "ui/js", name), text);
    execFileSync(process.execPath, [SCRIPT], { cwd: root });
    return Object.fromEntries(Object.keys(modules).map((name) => [name, fs.readFileSync(path.join(root, "ui/js", name), "utf8")]));
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
}

const dom = "export function n(v) { return String(v); }\nexport function esc(v) { return v; }\n";

test("an escape in a string is not a use of a name", () => {
  const out = regenerate({ "dom.js": dom, "page.js": 'export const lines = (a) => a.join("\\n") + esc("\\t");\n' });
  assert.match(out["page.js"], /^import \{ esc \} from "\.\/dom\.js";/);
  assert.doesNotMatch(out["page.js"], /import \{[^}]*\bn\b/);
});

test("a real use is still found, in code and inside a template literal", () => {
  const out = regenerate({ "dom.js": dom, "page.js": 'export const row = (v) => `<td>${n(v)}</td>\\n`;\n' });
  assert.match(out["page.js"], /^import \{ n \} from "\.\/dom\.js";/);
});
