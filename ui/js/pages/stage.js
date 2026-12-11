import { api } from "../api.js";
import { bindBulkImport, bindReportUpload } from "../components/bulk_fulltext.js";
import { gateCard, bindGateForms } from "../components/cards.js";
import { bindEventRows } from "../components/events.js";
import { phaseHeaderCards } from "../components/panels.js";
import { bindPrismaDiagram } from "../components/prisma_diagram.js";
import { bindSearch } from "../components/search.js";
import { loadSources } from "../components/sources.js";
import { bindComparisonTables } from "../components/tables.js";
import { warningList } from "../components/warnings.js";
import { $, esc, label, pill } from "../dom.js";
import { viewPrisma, bindPrismaReport } from "../pages/prisma.js";
import { stageProtocol, bindProtocol } from "../pages/protocol.js";
import { stageScreening, bindScreening } from "../pages/screening.js";
import { bindRiskBias, stageSearch, stageDeduplication, stageRetrieval, stageExtraction, stageRiskOfBias, stageCompletion } from "../pages/stages.js";
import { stageSynthesis, bindSynthesis } from "../pages/synthesis.js";
import { stageMetric } from "../shell.js";
import { app, stageOf } from "../state.js";

// Each persisted stage gets its own page, so the pipeline in the rail is the
// navigation rather than a picture of it. Every page shows the stage's own
// state, its open checkpoint if it has one, and nothing from another stage.
const STAGE_BLURB = {
  planning: "The research question and the criteria every record is judged against. Approving freezes them for this protocol version.",
  search: "One query per database, stored verbatim. Databases with an API are searched from here; the rest are searched in their own interface and their export imported.",
  deduplication: "Records that arrived from more than one database. Identifier matches are merged automatically; title matches need your judgement.",
  screening: "Three agents read each title and abstract and recommend. You decide. Nothing advances on an agent's recommendation alone.",
  retrieval: "Full texts for the records you included. A report with no full text cannot be included at the next stage.",
  eligibility: "Three agents assess each full text against the criteria and recommend. You decide.",
  extraction: "Structured fields pulled from each included report, each with the sentence it came from.",
  risk_of_bias: "A framework is chosen per study design and each domain is judged with quoted evidence. Uncertain domains come to you.",
  synthesis: "Evidence grouped and summarised across the included studies.",
  reporting: "The PRISMA 2020 flow and the automation disclosure, generated from the counts this review actually recorded.",
  completion: "Final approval. Completion re-validates every human decision, the cross-phase links, the PRISMA accounting and the decision trail.",
};

function stageHeader(stage) {
  const gates = app.overview.pending_actions.filter((a) => a.stage === stage.key).length;
  return `<div class="stage-head">
    <div class="stage-head-main">
      <div class="stage-head-top"><h1>${esc(stage.label)}</h1>${pill(stage.status)}
        ${gates ? `<span class="pill s-awaiting_human"><span class="pill-dot"></span>${gates} waiting on you</span>` : ""}</div>
      <p class="muted">${esc(STAGE_BLURB[stage.key] || "")}</p>
    </div>
    <div class="stage-head-metric">${esc(stageMetric(stage))}</div>
  </div>
  ${warningList(stage.warnings)}`;
}
// Previous / next step, in the order the review runs them.
function stageNav(key) {
  const stages = app.overview.stages || []; const i = stages.findIndex((s) => s.key === key);
  const prev = i > 0 ? stages[i - 1] : null; const next = i >= 0 && i < stages.length - 1 ? stages[i + 1] : null;
  return `<nav class="stage-nav" aria-label="Steps">
    ${prev ? `<a class="btn btn-sm btn-ghost" href="#stage/${esc(prev.key)}">&larr; Previous: ${esc(prev.label)}</a>` : `<span></span>`}
    <span class="muted">step ${i + 1} of ${stages.length}</span>
    ${next ? `<a class="btn btn-sm" href="#stage/${esc(next.key)}">Next: ${esc(next.label)} &rarr;</a>` : `<span></span>`}</nav>`;
}

// The checkpoints that belong to this stage, rendered above its content: the
// thing being asked of you should never be below the thing it is about.
function stageGates(key) {
  const actions = (app.queue && app.queue.actions ? app.queue.actions : [])
    .filter((a) => a.stage === key && a.kind !== "evidence_decision");
  return actions.map(gateCard).join("");
}

async function viewStage(key) {
  const stage = stageOf(key);
  if (!stage) return `<div class="card blocked"><h2>Unknown stage</h2><p>${esc(key)}</p></div>`;
  app.queue = await api("/api/queue");
  let body = "";
  switch (key) {
    case "planning":
      app.models = await api("/api/models").catch(() => null);
      app.prompts = await api("/api/prompts").catch(() => null);
      body = stageProtocol(); break;
    case "search":
      app.sources = await loadSources();
      app.batches = await api("/api/search-batches").catch(() => null);
      app.uploads = await api("/api/uploads").catch(() => null);
      body = stageSearch(); break;
    case "deduplication": body = await stageDeduplication(); break;
    case "screening": body = await stageScreening("screening"); break;
    case "eligibility": body = await stageScreening("eligibility"); break;
    case "retrieval":
      app.credentials = await api("/api/credentials").catch(() => null);
      app.uploads = await api("/api/uploads?reports_only=1").catch(() => null);
      body = await stageRetrieval(); break;
    case "extraction":
      app.studyLinks = await api("/api/study-links").catch(() => null);
      body = await stageExtraction(); break;
    case "risk_of_bias":
      app.riskOfBiasTables = await api("/api/risk-of-bias/tables").catch(() => null);
      body = stageRiskOfBias(); break;
    case "synthesis": {
      // The results narrative is written with the PRISMA counts, so it comes from there.
      const [tables, prisma] = await Promise.all([api("/api/synthesis/tables").catch(() => null), api("/api/prisma").catch(() => null)]);
      app.synthesisTables = tables; app.synthesisNarrative = prisma ? prisma.narrative : null;
      body = stageSynthesis(); break;
    }
    case "reporting": app.prisma = await api("/api/prisma"); body = viewPrisma(); break;
    case "completion": body = stageCompletion(); break;
    default: body = "";
  }
  // The step navigation is the first thing on the page, above the title.
  return `${stageNav(key)}${stageHeader(stage)}${phaseHeaderCards(key)}${stageGates(key)}${body}`;
}

function bindStage(key) {
  bindGateForms();
  if (key === "planning") bindProtocol();
  if (key === "search") bindSearch();
  if (key === "screening" || key === "eligibility") bindScreening();
  if (key === "reporting") { bindPrismaDiagram(); bindPrismaReport(); }
  if (key === "synthesis") bindSynthesis();
  if (key === "risk_of_bias") { bindRiskBias(); bindComparisonTables(app.riskOfBiasTables, "risk-of-bias-tables"); }
  if (key === "search") bindBulkImport();
  if (key === "retrieval") bindReportUpload(app.uploads);
  if (key === "deduplication" || key === "retrieval" || key === "extraction" || key === "eligibility") bindStageLinks();
  bindEventRows();
}
function bindStageLinks() {
  document.querySelectorAll("tr.clickable").forEach((tr) => (tr.onclick = () => { location.hash = `#record/${encodeURIComponent(tr.dataset.id)}`; }));
}

export { STAGE_BLURB, stageHeader, stageNav, stageGates, viewStage, bindStage, bindStageLinks };
