import { installTabs } from "./components/tabs.js";
import { $ } from "./dom.js";
import { loadProjects, closeReview } from "./pages/projects.js";
import { renderView, route } from "./router.js";
import { hooks } from "./runtime.js";
import { renderChrome, closeNav, openNav } from "./shell.js";
import { app } from "./state.js";
import { installThemeToggle } from "./theme.js";

hooks.loadProjects = loadProjects; hooks.renderChrome = renderChrome; hooks.renderView = renderView; hooks.route = route;
// Tabs and folds are handled once for the document, so a re-rendered page needs no binding.
installTabs();
installThemeToggle($("#themeToggle"));

$("#navToggle").onclick = () => (document.body.classList.contains("nav-open") ? closeNav() : openNav());
$("#navClose").onclick = closeNav;
$("#scrim").onclick = closeNav;
document.querySelectorAll("#tabs a").forEach((a) => a.addEventListener("click", closeNav));

// Screening is repetitive, so it is worth doing from the keyboard.  The
// shortcuts only pick a decision — submitting it is still an explicit act.
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const el = document.activeElement;
  if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) && el.type !== "radio") return;
  if (e.key === "Escape") { closeNav(); return; }
  // Only the open checkpoint accepts a decision, so there is nothing to step
  // through; the shortcuts just pick an answer on the record in front of you.
  if (app.view !== "stage") return;
  const choice = { i: "include", e: "exclude" }[e.key];
  if (!choice) return;
  const radio = document.querySelector(`#decisionForm [name=decision][value="${choice}"]`);
  if (!radio) return;
  e.preventDefault();
  radio.checked = true; radio.dispatchEvent(new Event("change", { bubbles: true })); radio.focus();
});

$("#main").addEventListener("input", () => { app.dirty = true; });
// Choosing a file fires `change`, not always `input`.
$("#main").addEventListener("change", (e) => { if (e.target && e.target.type === "file") app.dirty = true; });
window.addEventListener("hashchange", route);
const back = document.querySelector("#backToProjects");
if (back) back.onclick = closeReview;
route();

