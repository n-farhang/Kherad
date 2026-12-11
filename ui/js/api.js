import { $ } from "./dom.js";
import { apiFailure } from "./polling.js";
import { app } from "./state.js";

// Who is logged in belongs to the browser, not to a review: never prefixed.
const UNSCOPED = new Set(["/api/session", "/api/logout"]);
function scoped(path) {
  if (!path.startsWith("/api/") || path.startsWith("/api/reviews") || UNSCOPED.has(path)) return path;
  if (!app.reviewId) throw new Error("No review is open.");
  return `/api/r/${encodeURIComponent(app.reviewId)}${path.slice(4)}`;
}
async function api(path, options) {
  path = scoped(path);
  // Every write says which account this page is acting as. One browser holds
  // one login for all its tabs: if someone else has logged in on it since this
  // page loaded, the server refuses the write rather than record it under them.
  const headers = { "content-type": "application/json" };
  const account = app.session && app.session.account;
  if (account) headers["X-Kherad-Account"] = account.username;
  const res = await fetch(path, options ? { headers, ...options } : undefined);
  let body = null;
  try { body = await res.json(); } catch (e) { body = null; }
  // A session that has expired or been signed out elsewhere would otherwise
  // surface as an unexplained failure on every panel and every poll.
  const failure = apiFailure(res.status, body, res.statusText);
  if (failure) { if (failure.signedOut) signedOut(); throw new Error(failure.message); }
  return body;
}
function signedOut() {
  clearTimeout(app.timer);
  app.timer = null;
  // Where there are accounts the way back is the login page; otherwise the link.
  const way = app.session && app.session.logins
    ? `<a href="/login">Log in again</a> with your account.`
    : `Open the link the <code>serve</code> command printed &mdash; it carries the access token.`;
  document.querySelector(".shell").innerHTML = `<div class="signed-out"><div class="card">
    <h2>You are logged out</h2>
    <p class="muted">The workspace logs you out when you ask, when the session expires, or when it
    is restarted. Any run the agents had going keeps going.</p>
    <p class="muted">${way}</p>
    <p class="muted">Anything you had typed but not saved is not recorded.</p></div></div>`;
}
const post = (path, payload) => api(path, { method: "POST", body: JSON.stringify(payload || {}) });

export { scoped, api, signedOut, post };
