import { $, esc, label } from "../dom.js";

/* Asking the reviewer something, without window.prompt or window.confirm.
 *
 * Those two are not available everywhere this workspace is opened. A sandboxed
 * iframe blocks them outright, and an embedded browser -- a desktop app's web
 * view, an editor's preview pane, anything reached through a port forward --
 * commonly does too. When they are blocked the call does not throw somewhere a
 * reviewer can see: it returns undefined, and the handler behaves as though the
 * question had been cancelled. Re-run and Reset simply did nothing, and the
 * reason a phase was reset -- which the ledger requires -- had no way in.
 *
 * These render a real element instead, so the question is part of the page and
 * works wherever the page does. Both resolve rather than block, which is why
 * every caller awaits them.
 */

function shell(title, body, confirmText, danger) {
  const dialog = document.createElement("dialog");
  dialog.className = "modal";
  dialog.innerHTML = `<form method="dialog" class="modal-form">
      <h2 class="modal-title">${esc(title)}</h2>
      ${body}
      <div class="modal-actions">
        <button type="submit" value="cancel" class="btn btn-ghost">Cancel</button>
        <button type="submit" value="ok" class="${danger ? "btn-danger" : "btn-human"}">${esc(confirmText)}</button>
      </div>
    </form>`;
  document.body.appendChild(dialog);
  return dialog;
}

/** A yes/no question. Resolves true only if the reviewer confirmed. */
function askConfirm({ title, message = "", confirmText = "Confirm", danger = false }) {
  return new Promise((resolve) => {
    const dialog = shell(title, message ? `<p class="modal-message">${esc(message)}</p>` : "", confirmText, danger);
    dialog.addEventListener("close", () => {
      const ok = dialog.returnValue === "ok";
      dialog.remove();
      resolve(ok);
    }, { once: true });
    dialog.showModal();
  });
}

/** A line of text. Resolves the text, or null if the reviewer cancelled.
 *
 * Null and empty are different answers and both callers care: cancelling means
 * do nothing, while an empty box on a required question is a mistake to correct
 * rather than a reason to abandon what they were doing.
 */
function askText({ title, message = "", label = "Reason", value = "", required = true,
                   confirmText = "Record", danger = false, rows = 3 }) {
  return new Promise((resolve) => {
    const body = `${message ? `<p class="modal-message">${esc(message)}</p>` : ""}
      <div class="field"><label for="modalInput">${esc(label)}</label>
        <textarea id="modalInput" rows="${esc(rows)}">${esc(value)}</textarea></div>
      <p class="modal-error" hidden>${esc(required ? "This is recorded in the audit trail and cannot be left empty." : "")}</p>`;
    const dialog = shell(title, body, confirmText, danger);
    const input = dialog.querySelector("#modalInput");
    const error = dialog.querySelector(".modal-error");
    dialog.querySelector("form").addEventListener("submit", (event) => {
      if (event.submitter && event.submitter.value === "ok" && required && !input.value.trim()) {
        event.preventDefault();
        error.hidden = false;
        input.focus();
      }
    });
    dialog.addEventListener("close", () => {
      const answer = dialog.returnValue === "ok" ? input.value : null;
      dialog.remove();
      resolve(answer);
    }, { once: true });
    dialog.showModal();
    input.focus();
  });
}

/** Pick one of a fixed set, and say why. Resolves {choice, note}, or null.
 *
 * Separate from askText because the answer is two things and both are
 * required: which one, and the reason that goes in the ledger. A reviewer
 * changing a recorded judgment is making a decision, and a decision without
 * its reason is the thing this system exists not to record.
 *
 * `note: false` asks only which one, for a choice that is not a judgment --
 * saying who you are is not something to justify. The answer keeps its shape,
 * with an empty note, so a caller reads `answer.choice` either way.
 */
function askChoice({ title, message = "", label = "Choice", options, value = "", note = true,
                     noteLabel = "Why? (recorded in the audit trail)", confirmText = "Save", danger = false }) {
  return new Promise((resolve) => {
    const body = `${message ? `<p class="modal-message">${esc(message)}</p>` : ""}
      <div class="field"><label for="modalChoice">${esc(label)}</label>
        <select id="modalChoice">${options.map((option) => {
          const key = typeof option === "string" ? option : option.value;
          const text = typeof option === "string" ? option : option.label;
          return `<option value="${esc(key)}"${key === value ? " selected" : ""}>${esc(text)}</option>`;
        }).join("")}</select></div>
      ${note ? `<div class="field"><label for="modalInput">${esc(noteLabel)}</label>
        <textarea id="modalInput" rows="3"></textarea></div>
      <p class="modal-error" hidden>This is recorded in the audit trail and cannot be left empty.</p>` : ""}`;
    const dialog = shell(title, body, confirmText, danger);
    const choice = dialog.querySelector("#modalChoice");
    const input = dialog.querySelector("#modalInput");
    const error = dialog.querySelector(".modal-error");
    dialog.querySelector("form").addEventListener("submit", (event) => {
      if (input && event.submitter && event.submitter.value === "ok" && !input.value.trim()) {
        event.preventDefault();
        error.hidden = false;
        input.focus();
      }
    });
    dialog.addEventListener("close", () => {
      const answer = dialog.returnValue === "ok" ? { choice: choice.value, note: input ? input.value : "" } : null;
      dialog.remove();
      resolve(answer);
    }, { once: true });
    dialog.showModal();
    choice.focus();
  });
}

export { askChoice, askConfirm, askText };
