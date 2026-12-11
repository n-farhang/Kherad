/* The palette (ui/styles.css): one set of names in two themes, each pair that is
 * drawn held to its contrast.
 *
 * WCAG's ratios, computed from the tokens themselves: 4.5:1 for text against
 * what it sits on, 3:1 for the outline of a control and for a symbol that
 * carries a status. A value changed to taste fails here before it reaches a
 * reader who cannot make it out. The two dark blocks -- one for the system's
 * preference, one for the toggle -- must be the same block, and the pages
 * served before a session (login, password, reset) must restate the
 * workspace's values rather than keep a palette of their own.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (name) => readFileSync(new URL(`../../ui/${name}`, import.meta.url), "utf8");
const css = read("styles.css");

/** The declarations of the first rule whose selector is `selector`, as { name: value }. */
function tokens(source, selector) {
  const at = source.indexOf(`${selector} {`);
  assert.notEqual(at, -1, `no rule for ${selector}`);
  const body = source.slice(source.indexOf("{", at) + 1, source.indexOf("}", at)).replace(/\/\*[\s\S]*?\*\//g, "");
  // Not split on ";": a mask's data URI carries one. A declaration starts at a
  // name and runs to the ";" before the next name, or the end of the rule.
  return Object.fromEntries([...body.matchAll(/(--[\w-]+)\s*:\s*([\s\S]*?);(?=\s*(?:--[\w-]+\s*:|[\w-]+\s*:|$))/g)]
    .map(([, name, value]) => [name.slice(2), value.trim()]));
}

const light = tokens(css, ":root");
const darkBySystem = tokens(css, ':root:not([data-theme="light"])');
const darkByToggle = tokens(css, ':root[data-theme="dark"]');
const themes = { light, dark: { ...light, ...darkByToggle } };

function luminance(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
function contrast(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}
/** A token's colour, following var() to the token it names. */
function colour(theme, name) {
  let value = theme[name];
  for (let hops = 0; value && value.startsWith("var(") && hops < 5; hops += 1) value = theme[value.slice(6, -1)];
  assert.match(value || "", /^#[0-9a-f]{6}$/, `--${name} is not a six-digit colour`);
  return value;
}

const SURFACES = ["bg", "surface", "surface-2", "surface-3"];
const STATES = ["ok", "warn", "fail", "verify", "pending", "accent", "human", "agent"];
const RAIL = ["sidebar-bg", "sidebar-bg-2", "sidebar-hover", "sidebar-active"];

/** Every pair drawn somewhere in the stylesheet, as [foreground, background, least ratio]. */
function pairs() {
  const out = [];
  for (const text of ["text", "text-muted", "text-faint"]) for (const on of SURFACES) out.push([text, on, 4.5]);
  // A state's colour is text on its own fill, and on a card.
  for (const state of STATES) for (const on of [`${state}-soft`, "surface", "surface-2"]) out.push([state, on, 4.5]);
  out.push(["text", "accent-soft", 4.5], ["text-muted", "accent-soft", 4.5]);          // the open tab
  for (const fill of ["accent", "accent-hover", "accent-press"]) out.push(["on-accent", fill, 4.5]);
  for (const fill of ["primary", "primary-hover", "primary-press"]) out.push(["on-primary", fill, 4.5]);
  for (const on of ["surface", "surface-2", "bg"]) out.push(["primary", on, 3]);
  for (const fill of ["human-fill", "human-hover", "human-press"]) out.push(["on-human", fill, 4.5]);
  out.push(["on-fail", "fail-solid", 4.5], ["inverse-text", "inverse-bg", 4.5], ["mark-text", "mark-bg", 4.5]);
  out.push(["text-disabled", "surface-3", 3]);                                           // disabled: legible, not prominent
  for (const on of ["surface", "surface-2", "bg"]) out.push(["control", on, 3], ["focus", on, 3]);
  for (const on of ["bg", "surface", "surface-2", "accent-soft"]) out.push(["accent-rule", on, 3], ["focus", on, 3]);   // the red marks
  out.push(["accent", "accent-soft", 3], ["human-strong", "surface", 3], ["human-strong", "human-soft", 3]);
  for (const on of RAIL) {
    for (const text of ["sidebar-text", "sidebar-muted", "sidebar-strong", "sidebar-accent"]) out.push([text, on, 4.5]);
  }
  for (const dot of ["rail-ok", "rail-warn", "rail-active", "rail-human", "rail-verify", "rail-fail", "rail-pending"]) {
    out.push([dot, "sidebar-bg", 3], [dot, "sidebar-active", 3], ["sidebar-bg", dot, 4.5]);   // the dot, and the symbol in it
  }
  // A table: what is written in its head, on a shaded row and on the row under the pointer.
  for (const on of ["table-head", "row-alt", "row-hover"]) for (const text of ["text", "text-muted", "text-faint"]) out.push([text, on, 4.5]);
  for (const on of ["row-alt", "row-hover"]) out.push(["accent", on, 4.5]);                // a link in a row
  return out;
}

for (const [name, theme] of Object.entries(themes)) {
  test(`${name}: text reads at 4.5:1 and controls at 3:1 on everything they are drawn on`, () => {
    const short = pairs().map(([fg, bg, least]) => ({ fg, bg, least, ratio: contrast(colour(theme, fg), colour(theme, bg)) }))
      .filter((pair) => pair.ratio < pair.least)
      .map((pair) => `--${pair.fg} on --${pair.bg}: ${pair.ratio.toFixed(2)}, needs ${pair.least}`);
    assert.deepEqual(short, []);
  });
}

test("the dark theme is one block written twice, and renames nothing", () => {
  assert.deepEqual(darkBySystem, darkByToggle, "the system's dark and the toggle's dark have drifted apart");
  const unknown = Object.keys(darkByToggle).filter((name) => !(name in light));
  assert.deepEqual(unknown, [], "a dark value with no light counterpart is a name only one theme knows");
  for (const kind of ["soft", "line"]) {
    const kept = STATES.filter((state) => !(`${state}-${kind}` in darkByToggle));
    assert.deepEqual(kept, [], `light -${kind} fills left showing in the dark theme`);
  }
});

test("a rule names a token, never a colour", () => {
  const rules = css.slice(css.indexOf("/* ---", css.indexOf(':root[data-theme="dark"]')));
  // Inside a declaration block -- the next brace closes it -- so `#main {` is not one.
  const literal = [...rules.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/#[0-9a-fA-F]{3,8}\b(?=[^{}]*\})/g)].map((m) => m[0]);
  assert.deepEqual(literal, [], "a colour written into a rule is one the other theme never changes");
  const named = new Set([...rules.matchAll(/var\(--([\w-]+)/g)].map((m) => m[1]));
  // Names a rule sets for itself, beside the tokens.
  const local = new Set([...rules.matchAll(/(?:^|[\s{;])--([\w-]+)\s*:/g)].map((m) => m[1]));
  const undefinedNames = [...named].filter((name) => !(name in light) && !local.has(name));
  assert.deepEqual(undefinedNames, [], "var() of a name nothing defines draws nothing at all");
});

test("the pages served before a session restate the workspace's palette", () => {
  for (const page of ["login.html", "password.html", "reset.html"]) {
    const style = read(page).match(/<style>([\s\S]*?)<\/style>/)[1];
    const own = { light: tokens(style, ":root"), dark: tokens(style, ':root[data-theme="dark"]') };
    assert.deepEqual(tokens(style, ':root:not([data-theme="light"])'), own.dark, `${page}: its two dark blocks differ`);
    for (const [theme, values] of Object.entries(own)) {
      const drifted = Object.entries(values).filter(([name, value]) => name !== "color-scheme" && themes[theme][name] !== value)
        .map(([name, value]) => `--${name}: ${value}, the workspace has ${themes[theme][name]}`);
      assert.deepEqual(drifted, [], `${page} (${theme})`);
    }
  }
});
