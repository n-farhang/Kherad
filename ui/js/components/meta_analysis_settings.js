import { api, post } from "../api.js";
import { askText } from "../components/dialog.js";
import { $, esc, label, toast } from "../dom.js";
import { refresh } from "../runtime.js";
import { app } from "../state.js";

/* Whether, and how, the synthesis pools: the meta-analysis settings of the
 * synthesis strategy, on the page where their result is read.
 *
 * Pooling is off until the reviewer turns it on, and that default is the
 * point: pooling claims the studies estimate the same thing. The settings are
 * run settings (synthesis_strategy), editable after the criteria are approved,
 * and take effect when the synthesis runs again. A save merges into the saved
 * strategy, so the outcome selection and anything else in it are kept, and
 * the reason goes into the audit trail with it. The draft is held here, not in
 * the DOM: the page is rebuilt by background polls. */

const draft = { values: null };

//: The defaults the synthesis applies when a setting is not saved (application/policy.py).
const DEFAULTS = { allow_meta_analysis: false, min_studies: 2, pool_prevalence_dependent: false,
                   random_effects: true, tau2_estimator: "REML", hksj: true, subgroups: ["population"] };
const KEYS = Object.keys(DEFAULTS);
const ESTIMATORS = [["REML", "REML (restricted maximum likelihood)"], ["DL", "DerSimonian-Laird"], ["PM", "Paule-Mandel"]];

function savedStrategy() {
  return ((app.overview || {}).config || {}).synthesis_strategy || {};
}

/** The settings in force: what is saved, else the default. */
function effective(strategy) {
  return Object.fromEntries(KEYS.map((key) => [key, strategy[key] ?? DEFAULTS[key]]));
}

/** The settings in plain words, as <dt>/<dd> pairs, for the protocol page's summary. */
function poolingSummary(strategy) {
  const s = effective(strategy || {});
  const rows = [["Meta-analysis", s.allow_meta_analysis ? `allowed, at least ${s.min_studies} independent studies per group`
    : "not allowed: every group is described, not pooled"]];
  if (s.allow_meta_analysis) {
    rows.push(["Subgroup analyses", s.subgroups.length ? `by ${s.subgroups.map(label).join(", ")}` : "none"]);
    rows.push(["Model", s.random_effects ? `random effects, ${estimatorName(s.tau2_estimator)}${s.hksj ? ", Hartung-Knapp-Sidik-Jonkman interval" : ""}`
      : "fixed effect"]);
    rows.push(["Accuracy, PPV, NPV, F1, AUPRC", s.pool_prevalence_dependent ? "pooled" : "described, not pooled"]);
  }
  return rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
}

function estimatorName(key) {
  return ((ESTIMATORS.find(([k]) => k === key) || [key, key])[1]).replace(/ \(.*\)$/, "");
}

/** What the last synthesis ran with differs from what is saved now. */
function changedSinceRun(ranWith, saved) {
  if (!ranWith) return false;
  const now = effective(saved);
  const then = { ...ranWith, allow_meta_analysis: ranWith.authorised };
  return KEYS.some((key) => then[key] !== undefined && JSON.stringify(then[key]) !== JSON.stringify(now[key]));
}

/** What a pooled group can be split by: the defaults, the review's data items, and anything already saved. */
function subgroupChoices(chosen) {
  const fields = (((app.overview || {}).config || {}).extraction_schema || {}).fields || [];
  const names = fields.map((f) => (typeof f === "string" ? f : (f || {}).name)).filter(Boolean);
  // The time point is never a subgroup: every group is keyed by it, or by its outcome's declared window.
  return [...new Set([...DEFAULTS.subgroups, ...names, ...chosen])].filter((d) => !["outcome", "metric", "time_horizon"].includes(d));
}

function check(name, on, title, hint, disabled) {
  return `<label class="choice"><input type="checkbox" name="${name}" ${on ? "checked" : ""} ${disabled ? "disabled" : ""}>
    <span><b>${esc(title)}</b><br><small>${esc(hint)}</small></span></label>`;
}

/** The card: whether the synthesis pools, and how. */
function metaAnalysisCard(m) {
  const saved = savedStrategy();
  const v = draft.values || effective(saved);
  const off = !v.allow_meta_analysis;
  const ran = (m || {}).pooling_settings || null;
  return `<div class="card" id="synMeta"><div class="card-head"><h2>Meta-analysis</h2></div>
    <dl class="kv">${poolingSummary(saved)}</dl>
    ${changedSinceRun(ran, saved) ? `<div class="notice"><span>These settings have changed since the synthesis ran. Re-run the synthesis to apply them.</span></div>`
      : !ran ? `<p class="muted">They apply when the synthesis phase runs.</p>` : ""}
    <details ${draft.values ? "open" : ""}><summary>Change the meta-analysis settings</summary>
      <p class="muted">A group is one outcome measured with one metric. It is pooled only when meta-analysis is allowed here,
        enough independent studies give an estimate with a standard error and a verified quote, and the metric can be pooled.
        Every group is also described: median, range and direction of effect.</p>
      <div class="choices">${check("maAllow", v.allow_meta_analysis, "Allow meta-analysis",
        "pooling claims the studies estimate the same thing; off, every group is described instead")}</div>
      <fieldset id="maOptions" ${off ? "disabled" : ""}>
        <div class="grid grid-3">
          <div class="field"><label for="maMinStudies">At least this many independent studies per group</label>
            <input type="number" id="maMinStudies" min="2" step="1" value="${esc(v.min_studies)}"></div>
          <div class="field"><label for="maModel">Model</label>
            <select id="maModel"><option value="random" ${v.random_effects ? "selected" : ""}>Random effects (recommended)</option>
              <option value="fixed" ${v.random_effects ? "" : "selected"}>Fixed effect</option></select></div>
          <div class="field"><label for="maEstimator">Between-study variance (τ²) estimator</label>
            <select id="maEstimator" ${v.random_effects ? "" : "disabled"}>${ESTIMATORS.map(([key, text]) =>
              `<option value="${key}" ${v.tau2_estimator === key ? "selected" : ""}>${esc(text)}</option>`).join("")}</select></div>
        </div>
        <div class="choices">
          ${check("maHksj", v.hksj, "Hartung-Knapp-Sidik-Jonkman interval (recommended)",
            "a wider, more honest interval when there are few studies; used with three or more studies and some heterogeneity, as in RevMan", !v.random_effects)}
          ${check("maPrevalence", v.pool_prevalence_dependent, "Also pool accuracy, PPV, NPV, F1 and AUPRC",
            "these move with the prevalence in each sample, so pooled values mix different populations; off by default")}
        </div>
        <p class="muted">Subgroup analyses: each pooled group is also pooled within each category of what you tick, with a
          test for subgroup differences. Choose them before seeing the results; with fewer than about ten studies a
          difference is weak evidence either way.</p>
        <div class="choices">${subgroupChoices(v.subgroups).map((d) => `<label class="choice"><input type="checkbox" name="maSubgroup"
          value="${esc(d)}" ${v.subgroups.includes(d) ? "checked" : ""}><span>${esc(label(d))}</span></label>`).join("")}</div>
      </fieldset>
      <div class="field"><label for="maMetrics">This review's own metrics, one per line: name | unit | other names separated by ;</label>
        <textarea id="maMetrics" rows="3" placeholder="Peak efficiency | % | efficiency; peak eff.&#10;Latency | ms">${esc(metricsText(savedMetrics()))}</textarea>
        <p class="muted">For what the studies report that is not a standard effect measure or performance metric: an
          efficiency, a latency, a power density. A result is grouped with others of the same declared metric in the
          same unit, as reported; a metric nobody declared is listed apart and compared with nothing.</p></div>
      <div class="actions"><button type="button" class="btn btn-sm btn-primary" id="maSave">Save</button>
        ${rerunAllowed() ? `<button type="button" class="btn btn-sm" id="maSaveRerun">Save and re-run the synthesis</button>` : ""}</div>
    </details></div>`;
}

function savedMetrics() {
  return ((((app.overview || {}).config || {}).synthesis_strategy || {}).metrics) || [];
}

/** The declared metrics as the box shows them: one per line, name | unit | other names. */
function metricsText(metrics) {
  return (metrics || []).map((m) => [m.name, m.unit || "", (m.aliases || []).join("; ")].join(" | ")
    .replace(/( \| )+$/, "")).join("\n");
}

/** The box read back. What a saved metric holds that the box does not show (its direction, its bounds) is kept. */
function metricsOf(text, saved) {
  const kept = Object.fromEntries((saved || []).map((m) => [m.name, m]));
  return String(text || "").split("\n").map((line) => line.split("|").map((part) => part.trim())).filter(([name]) => name)
    .map(([name, unit, aliases]) => {
      const { name: _n, unit: _u, aliases: _a, ...rest } = kept[name] || {};
      const others = (aliases || "").split(";").map((a) => a.trim()).filter(Boolean);
      return { ...rest, name, ...(unit ? { unit } : {}), ...(others.length ? { aliases: others } : {}) };
    });
}

function rerunAllowed() {
  const row = (((app.phases || {}).phases) || []).find((p) => p.key === "synthesis");
  return Boolean(row && (row.actions || []).includes("RERUN"));
}

function readForm() {
  const box = (name) => Boolean((document.querySelector(`[name="${name}"]`) || {}).checked);
  const min = Number(($("#maMinStudies") || {}).value);
  return { allow_meta_analysis: box("maAllow"), min_studies: Number.isInteger(min) ? min : NaN,
           random_effects: (($("#maModel") || {}).value || "random") === "random",
           tau2_estimator: ($("#maEstimator") || {}).value || DEFAULTS.tau2_estimator,
           hksj: box("maHksj"), pool_prevalence_dependent: box("maPrevalence"),
           subgroups: [...document.querySelectorAll('[name="maSubgroup"]')].filter((b) => b.checked).map((b) => b.value),
           metrics: metricsOf(($("#maMetrics") || {}).value, savedMetrics()) };
}

/** The strategy to save: the saved one with these settings merged in, nothing else touched. */
function mergedStrategy(saved, values) {
  return { ...saved, ...values };
}

async function save(rerun) {
  const values = readForm();
  if (!(values.min_studies >= 2)) return toast("The minimum number of studies must be a whole number of at least 2", true);
  const note = await askText({ title: "Change the meta-analysis settings?", label: "Why? (recorded in the audit trail)",
    message: values.allow_meta_analysis ? "Groups that meet the conditions will be pooled when the synthesis runs."
      : "Every group will be described, not pooled, when the synthesis runs.",
    confirmText: "Save", value: values.allow_meta_analysis ? "allow meta-analysis" : "describe the groups without pooling" });
  if (note === null) return;
  try {
    await post("/api/config", { synthesis_strategy: mergedStrategy(savedStrategy(), values), note });
    draft.values = null;
    if (rerun) {
      await post("/api/phase/rerun", { phase: "synthesis", note });
      toast("Saved; the synthesis is running again");
    } else toast(rerunAllowed() ? "Saved; re-run the synthesis to apply it" : "Saved; it applies when the synthesis runs");
    await refresh(true);
  } catch (err) { toast(err.message, true); }
}

function bindMetaAnalysis() {
  const card = $("#synMeta"); if (!card) return;
  const sync = () => {
    draft.values = readForm();
    const options = $("#maOptions"); if (options) options.disabled = !draft.values.allow_meta_analysis;
    const estimator = $("#maEstimator"); if (estimator) estimator.disabled = !draft.values.random_effects;
    const hksj = document.querySelector('[name="maHksj"]'); if (hksj) hksj.disabled = !draft.values.random_effects;
  };
  card.querySelectorAll("input, select").forEach((input) => { input.onchange = sync; input.oninput = sync; });
  const saveBtn = $("#maSave"); if (saveBtn) saveBtn.onclick = () => save(false);
  const rerunBtn = $("#maSaveRerun"); if (rerunBtn) rerunBtn.onclick = () => save(true);
}

export { metaAnalysisCard, bindMetaAnalysis, poolingSummary, mergedStrategy, changedSinceRun, metricsText, metricsOf };
