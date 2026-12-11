/* Who acted is shown as a symbol and a word together (dom.js), never by colour
 * alone, and every symbol the page can ask for is one the stylesheet draws. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const { actorSymbol, actorTag } = await import("../../ui/js/dom.js");
const { KIND_LABEL } = await import("../../ui/js/state.js");
const css = readFileSync(new URL("../../ui/styles.css", import.meta.url), "utf8");

test("an actor is its symbol and its name, and the name is escaped", () => {
  const html = actorTag("agent", "Agent <1>");
  assert.match(html, /^<span class="actor actor-agent"><i class="ico ico-agent" aria-hidden="true"><\/i>Agent &lt;1&gt;<\/span>$/);
  assert.match(actorTag("human", "ada"), /ico-human.*ada/);
});

test("a kind with no symbol gets none, rather than an empty box", () => {
  assert.equal(actorSymbol("<img>"), "");
  assert.equal(actorSymbol(undefined), "");
  assert.doesNotMatch(actorTag("other", "x"), /class="ico/);
});

test("every kind of ledger event has a symbol, and the stylesheet draws each one", () => {
  for (const kind of Object.keys(KIND_LABEL)) {
    assert.notEqual(actorSymbol(kind), "", `${kind} events would be told apart by colour alone`);
    assert.match(css, new RegExp(`\\.ico-${kind} \\{ --ico: var\\(--icon-[a-z]+\\); \\}`), `no mask for .ico-${kind}`);
  }
});

test("every status a pill can show has a shape of its own, not only a colour", () => {
  for (const status of ["completed", "completed_with_warnings", "awaiting_human", "needs_verification", "failed", "blocked", "retrying"]) {
    assert.match(css, new RegExp(`\\.s-${status}[^{]*\\{ --ico: var\\(--icon-`), `the ${status} pill has no symbol`);
    assert.match(css, new RegExp(`\\.rail-item\\.k-${status} \\.rail-dot[^{]*\\{[^}]*--ico: var\\(--icon-`), `the ${status} rail dot has no symbol`);
  }
});

test("a review's tag is what it is doing now, never its stored status", async () => {
  const { runStatePill } = await import("../../ui/js/dom.js");
  const idle = runStatePill({ status: "running", run_state: { key: "idle", label: "Not running" } });
  assert.match(idle, /class="pill s-idle"/);
  assert.match(idle, />Not running<\/span>$/);
  assert.match(runStatePill({ status: "running", run_state: { key: "stopped", label: "Stopped" } }), /s-stopped.*Stopped/);
  // An older server sends no run_state: the page still does not claim anything is running.
  const old = runStatePill({ status: "running" });
  assert.doesNotMatch(old, /s-running|s-active|>running</);
  for (const held of ["paused", "stopped"]) {
    assert.match(css, new RegExp(`\\.s-${held} \\{ --ico: var\\(--icon-`), `the ${held} tag has no symbol`);
  }
});
