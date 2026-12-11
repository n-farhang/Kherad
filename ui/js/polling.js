/* Decisions the workspace makes on a timer, separated from the DOM it makes
 * them about.
 *
 * The panel is rebuilt from server state on every render, so a background
 * poll can throw away what a reviewer is in the middle of typing. When to
 * hold that rebuild, and how often to poll at all, are the two rules most
 * likely to be got wrong and the two least likely to be noticed when they
 * are: the symptom is a lost half-written exclusion reason, three seconds
 * after it was typed.
 *
 * They are pure functions here so a test can state them. */

/** Whether a background re-render would take something away from the reviewer.
 *
 * @param {object} state
 * @param {Element|null} state.activeElement  document.activeElement
 * @param {Element|null} state.main           the panel that gets rebuilt
 * @param {Array}  state.fileInputs           file inputs inside it
 * @param {boolean} state.dirty               a form said it had changes
 */
export function holdRender({ activeElement, main, fileInputs = [], dirty = false }) {
  if (activeElement && main && main.contains(activeElement)
      && /^(INPUT|TEXTAREA|SELECT)$/.test(activeElement.tagName)) return true;
  // A chosen file lives only in the input element. Re-rendering throws it
  // away, and the workspace re-renders every three seconds while the agents
  // are running -- so picking a file and then reading the form was enough to
  // lose it. Focus is not a reliable signal: it returns from the file dialog
  // to wherever the browser feels like, and file inputs do not fire `input`
  // in every browser. The presence of the file is what matters.
  if (fileInputs.some((i) => i.files && i.files.length)) return true;
  return Boolean(dirty);
}

/** How long until the next poll, in milliseconds.
 *
 * Fast while something is happening, slow while nothing is. A review waiting
 * on a person changes only when that person does something, and they are
 * looking at the page when they do. */
export function pollDelay(overview) {
  const working = Boolean(overview && (overview.agent_running || (overview.supervisor && overview.supervisor.working) || overview.status === "running"));
  return working ? 3000 : 15000;
}

/** What went wrong with a request, as a message or null.
 *
 * A 401 is its own answer: a session that has expired or been signed out
 * elsewhere would otherwise surface as an unexplained failure on every panel
 * and every poll. */
export function apiFailure(status, body, statusText) {
  if (status === 401) return { signedOut: true, message: "Your session has ended." };
  if (status >= 200 && status < 300) return null;
  return { signedOut: false, message: (body && body.error) || `${status} ${statusText}` };
}
