/* The login page's script, run against a stand-in DOM.
 *
 * It must post JSON (the server refuses what a cross-site form could send),
 * go to the workspace on success, and on a refusal show the server's reason
 * and clear the password rather than leave the page silent.
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const html = readFileSync(new URL("../../ui/login.html", import.meta.url), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function mount(answer) {
  const field = (value) => ({ value, focus() { this.focused = true; } });
  const elements = { username: field("ada"), password: field("analytical engine") };
  const form = { elements, ...elements, addEventListener(type, fn) { this.submit = fn; } };
  const error = { hidden: true, textContent: "" };
  const submit = { disabled: false };
  const byId = { login: form, error, submit };
  const sent = [];
  const location = { replace(to) { this.to = to; } };
  const run = new Function("document", "fetch", "window", script);
  run({ getElementById: (id) => byId[id] },
      async (path, options) => { sent.push({ path, options }); return answer; },
      { location });
  return { form, error, submit, sent, location };
}

test("a good login posts JSON and opens the workspace", async () => {
  const page = mount({ ok: true, status: 200, json: async () => ({ account: { username: "ada" } }) });
  await page.form.submit({ preventDefault() {} });
  assert.equal(page.sent[0].path, "/api/login");
  assert.equal(page.sent[0].options.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(page.sent[0].options.body), { username: "ada", password: "analytical engine" });
  assert.equal(page.location.to, "/");
});

test("a refused login says why and clears the password", async () => {
  const page = mount({ ok: false, status: 401, json: async () => ({ error: "wrong username or password" }) });
  await page.form.submit({ preventDefault() {} });
  assert.equal(page.error.hidden, false);
  assert.equal(page.error.textContent, "wrong username or password");
  assert.equal(page.form.password.value, "");
  assert.equal(page.submit.disabled, false);
  assert.equal(page.location.to, undefined);
});

/* The two pages that set a password: from a reset link, and while logged in. */
function mountPasswordPage(file, answer, search = "") {
  const page = readFileSync(new URL(`../../ui/${file}`, import.meta.url), "utf8");
  const code = page.match(/<script>([\s\S]*?)<\/script>/)[1];
  const field = (value) => ({ value });
  const elements = { current: field("old password!"), password: field("new password!"), repeat: field("new password!") };
  const form = { elements, ...elements, addEventListener(type, fn) { this.submit = fn; } };
  const error = { hidden: true, textContent: "" };
  const submit = { disabled: false };
  const byId = { form, error, submit };
  const sent = [];
  const location = { search, replace(to) { this.to = to; } };
  const history = { replaced: [], replaceState(_s, _t, url) { this.replaced.push(url); } };
  new Function("document", "fetch", "window", "URLSearchParams", code)(
    { getElementById: (id) => byId[id] },
    async (path, options) => { sent.push({ path, body: JSON.parse(options.body), options }); return answer; },
    { location, history }, URLSearchParams);
  return { form, error, submit, sent, location, history };
}

test("a reset link sends its code once and drops it from the address bar", async () => {
  const page = mountPasswordPage("reset.html", { ok: true, status: 200, json: async () => ({}) }, "?code=abc123");
  assert.deepEqual(page.history.replaced, ["/reset"], "the code is not left in the browser history");
  await page.form.submit({ preventDefault() {} });
  assert.equal(page.sent[0].path, "/api/reset");
  assert.deepEqual(page.sent[0].body, { code: "abc123", password: "new password!", repeat: "new password!" });
  assert.equal(page.sent[0].options.headers["Content-Type"], "application/json");
  assert.equal(page.location.to, "/");
});

test("changing a password sends the current one and shows a refusal", async () => {
  const page = mountPasswordPage("password.html",
    { ok: false, status: 401, json: async () => ({ error: "the current password is wrong" }) });
  await page.form.submit({ preventDefault() {} });
  assert.equal(page.sent[0].path, "/api/password");
  assert.deepEqual(page.sent[0].body, { current: "old password!", password: "new password!", repeat: "new password!" });
  assert.equal(page.error.hidden, false);
  assert.equal(page.error.textContent, "the current password is wrong");
  assert.equal(page.submit.disabled, false);
  assert.equal(page.location.to, undefined);
});
