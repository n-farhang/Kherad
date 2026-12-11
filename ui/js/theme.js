/* The light/dark toggle. Until the reader picks, the system preference decides (styles.css); a pick is
 * remembered in the browser and set on <html> as data-theme, which the stylesheet reads. */
const KEY = "kherad.theme";

function systemDark() { return !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches); }

function currentTheme(root = document.documentElement) { return root.dataset.theme || (systemDark() ? "dark" : "light"); }

/** The theme the toggle switches to, saved when storage allows. */
function toggleTheme(root = document.documentElement) {
  const next = currentTheme(root) === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  try { localStorage.setItem(KEY, next); } catch (e) { /* private mode: the pick lasts for this page */ }
  return next;
}

function installThemeToggle(button) { if (button) button.onclick = () => toggleTheme(); }

export { currentTheme, installThemeToggle, toggleTheme };
