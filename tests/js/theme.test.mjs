import assert from "node:assert/strict";
import test from "node:test";

globalThis.window = { matchMedia: () => ({ matches: true }) };
const store = {};
globalThis.localStorage = { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = v; } };
const { currentTheme, toggleTheme } = await import("../../ui/js/theme.js");

test("with no pick the system decides, and the toggle flips it and remembers the pick", () => {
  const root = { dataset: {} };
  assert.equal(currentTheme(root), "dark");
  assert.equal(toggleTheme(root), "light");
  assert.equal(root.dataset.theme, "light");
  assert.equal(store["kherad.theme"], "light");
  assert.equal(toggleTheme(root), "dark");
});
