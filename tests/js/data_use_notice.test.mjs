/* Choosing a model that sends the review's documents to a third party says so
 * on the page, and is confirmed once per provider before it is saved.
 *
 * Run with: node --test tests/js/
 */
import assert from "node:assert/strict";
import test from "node:test";

let stored = null;
globalThis.localStorage = { getItem: () => stored, setItem: (_k, v) => { stored = v; } };
// The confirmation dialog: record what was asked and answer with `answer`.
let answer = "ok";
const asked = [];
globalThis.document = {
  querySelector: () => null, querySelectorAll: () => [],
  createElement: () => {
    const listeners = {};
    return {
      set innerHTML(html) { asked.push(html); }, returnValue: "",
      addEventListener: (name, fn) => { listeners[name] = fn; },
      showModal() { this.returnValue = answer; listeners.close(); },
      remove() {},
    };
  },
  body: { appendChild() {} },
};

const { externalProviders, dataUseNotice, confirmDataLeavesMachine } = await import("../../ui/js/components/model_picker.js");

const catalogue = { providers: [
  { name: "local", label: "This workspace's local model server (Ollama, vLLM, LM Studio)" }, { name: "9router", label: "9router" },
  { name: "openai", label: "OpenAI" }, { name: "anthropic", label: "Anthropic" },
] };

test("a bare name and an Ollama tag stay on this machine; a provider prefix and 9router do not", () => {
  assert.deepEqual(externalProviders(["muse-glimmer-spec:latest", "qwen3:32b", "", null], catalogue), []);
  assert.deepEqual(externalProviders(["openai:gpt-5.5", "9router:oc/x-free", "openai:gpt-5.5-mini"], catalogue),
    ["9router", "openai"]);
  assert.deepEqual(externalProviders(["anthropic:claude-opus-5"], null), ["anthropic"], "without a menu, the known providers");
});

test("the page names the responsibility and the local alternative", () => {
  const html = dataUseNotice();
  assert.match(html, /your responsibility/i);
  assert.match(html, /training/);
  assert.match(html, /own local model server sends nothing/);
});

test("each provider is asked about once, and a refusal saves nothing and is not remembered", async () => {
  stored = null; asked.length = 0;
  assert.equal(await confirmDataLeavesMachine([], catalogue), true, "nothing external, nothing to ask");
  assert.equal(asked.length, 0);

  answer = "cancel";
  assert.equal(await confirmDataLeavesMachine(["openai"], catalogue), false);
  assert.equal(stored, null, "a refusal is not an acknowledgement");

  answer = "ok";
  assert.equal(await confirmDataLeavesMachine(["openai"], catalogue), true);
  assert.match(asked.at(-1), /OpenAI/);
  assert.deepEqual(JSON.parse(stored), ["openai"]);

  const before = asked.length;
  assert.equal(await confirmDataLeavesMachine(["openai"], catalogue), true);
  assert.equal(asked.length, before, "OpenAI is not asked about again");

  assert.equal(await confirmDataLeavesMachine(["openai", "9router"], catalogue), true);
  assert.equal(asked.length, before + 1, "a new provider is");
  assert.doesNotMatch(asked.at(-1), /OpenAI/, "and only the new one is named");
  assert.deepEqual(JSON.parse(stored), ["openai", "9router"]);
});
