import { api, post } from "../api.js";
import { agentCard, setAside, FOCUS_LABELS } from "../components/cards.js";
import { askConfirm } from "../components/dialog.js";
import { identityBadge, documentDetails } from "../components/document_details.js";
import { progressBar } from "../components/panels.js";
import { fold, paged } from "../components/tabs.js";
import { $, esc, n, fmtTs, label, toast, pill, badge, actorSymbol, actorTag } from "../dom.js";
import { refresh, rerender } from "../runtime.js";
import { app, stageOf } from "../state.js";

// Covidence splits a screening stage into tabs by what the record is waiting
// for. The same split works here, except the conflicts are between our three
// agents rather than between two human reviewers.
const TABS = [
  { key: "todo", label: "Needs your decision" },
  { key: "rconflict", label: "Reviewer conflicts", multi: true },
  { key: "conflict", label: "Agent conflicts" },
  { key: "decided", label: "Decided" },
  { key: "unassessed", label: "Not yet assessed" },
];

function isConflict(x) {
  // Agents that did not assess a record did not disagree about it. A blind
  // reference set has no agent votes and says "no consensus"; read as a
  // conflict, every one of its records was listed as the agents disagreeing.
  const review = x.review || {};
  if (!["a", "b", "c"].some((k) => review[`agent_decision_${k}`])) return false;
  const consensus = review.automated_consensus || {};
  const agreement = String(consensus.agreement || "");
  return /disagree|no consensus|conflict/i.test(agreement)
    || String(consensus.recommendation || "") === "no consensus"
    || (agreement !== "" && /^(1|2)\/3/.test(agreement) && !/3\/3/.test(agreement));
}
// The decision of record: a person's if there is one, else the agents' where
// the policy makes the phase automated. The server reads it through the
// derivation and sends it on every queue item; the page never falls back to
// the raw fields, which can say "exclude" for a report nobody read, or name an
// automated call in a review where only a person's counts.
const decisionOf = (x) => x.decision_of_record || null;
const isDecided = (x) => Boolean(decisionOf(x));

function autoDecisionBlock(v) {
  const a = (v || {}).automated_final_decision;
  if (!a) return `<div class="side-block"><span class="side-label">${actorSymbol("human")}Your decision</span><span class="badge d-none">not decided</span></div>`;
  const reason = a.standardized_reason ? ` <span class="muted">${esc(label(a.standardized_reason))}</span>` : "";
  return `<div class="side-block"><span class="side-label">${actorSymbol("agent")}Decided by the agents</span>${badge(a.decision)}${reason}
    <small class="muted">${esc(a.agreement || "")}${a.dissenting_exclusion ? ` · one AI assessor found an exclusion criterion met (${esc(label(a.dissenting_exclusion.exclusion_reason || "unspecified"))}) — flagged for you` : a.needs_verification ? " · flagged for you" : ""}</small></div>`;
}
function buckets(items, multi) {
  return {
    // With several reviewers a record waits on you until you have voted;
    // one you voted on waits on the others and is not on your list.
    todo: items.filter((x) => !isDecided(x) && !(multi && (x.your_vote || x.in_conflict))),
    rconflict: items.filter((x) => !isDecided(x) && x.in_conflict),
    conflict: items.filter(isConflict),
    decided: items.filter(isDecided),
  };
}

// What this step decided, report by report: the full text it read, the three
// votes and how much of their evidence was found in it, the decision of
// record and who made it, and the reason. The screening tabs below are for
// working the queue; this table is for reading the outcome.
function eligibilityDecisions(items, counts) {
  if (!items.length) return "";
  const order = { include: 0, uncertain: 1, exclude: 2 };
  const rows = [...items].sort((a, b) => (order[(decisionOf(a) || {}).decision] ?? 3) - (order[(decisionOf(b) || {}).decision] ?? 3)).map((x) => {
    const r = x.record || {}; const v = x.review || {}; const d = decisionOf(x) || {}; const ret = x.retrieval || {};
    const who = x.decided_by === "human" ? "you" : d.decision ? "agents" : "";
    const text = v.full_text_available === false ? `<span class="badge d-exclude">not retrieved</span>`
      : ret.text_path ? `<span class="badge j-low">read</span> ${identityBadge((ret.identity || {}).status === "mismatch" ? ret.identity : null)} <small class="muted">${esc(String(ret.text_path).split("/").pop())}</small>`
      : ret.available ? `<span class="badge j-low">obtained</span>` : `<span class="muted">—</span>`;
    const votes = ["agent_decision_a", "agent_decision_b", "agent_decision_c"].map((k) => v[k]).filter(Boolean).map((a) => {
      const ver = a.verification || {};
      const g = ver.grounded !== undefined ? ` <small class="muted">${ver.grounded}/${ver.total}</small>` : "";
      return `<span class="badge d-${esc(a.decision || "none")}">${esc(a.decision || "?")}</span>${g}`;
    }).join(" ");
    const reason = d.decision === "exclude" ? `${esc(label(d.standardized_reason || "unspecified"))}${d.free_text_reason && d.free_text_reason !== d.standardized_reason ? ` <small class="muted">${esc(d.free_text_reason)}</small>` : ""}`
      : d.dissenting_exclusion ? `<small class="muted">included over an exclusion vote with a verified quote — flagged for you</small>`
      : d.needs_verification ? `<small class="muted">no agreement — flagged for you</small>` : "";
    return `<tr class="clickable" data-id="${esc(x.record_id)}">
      <td><b>${esc(r.title || x.record_id)}</b><br><small class="muted">${r.doi ? `DOI ${esc(r.doi)}` : esc(x.record_id)}</small></td>
      <td>${text}</td><td>${votes || `<span class="muted">not assessed</span>`}</td>
      <td>${d.decision ? `${badge(d.decision)} <small class="muted">by ${who}</small>` : `<span class="badge d-none">awaiting</span>`}</td>
      <td>${reason}</td></tr>`;
  }).join("");
  // Counted by the server, from the decision of record.
  const c = counts || {};
  const unread = c.not_retrieved ? ` · ${n(c.not_retrieved)} not retrieved` : "";
  return `<div class="card"><div class="card-head"><h2>Full-text eligibility decisions</h2>
      <span class="muted">${n(c.include)} included · ${n(c.exclude)} excluded${unread} · ${n(c.awaiting)} awaiting</span></div>
    <div class="table-wrap"><table class="phase-table">
      <thead><tr><th>Report</th><th>Full text</th><th>Three AI assessors (quotes found)</th><th>Decision</th><th>Reason</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <small class="muted">The decision of record is yours where you decided, the agents' where the protocol runs this step automatically. Click a row for the evidence and the document.</small></div>`;
}

async function stageScreening(phase) {
  const q = await api(`/api/queue?phase=${encodeURIComponent(phase)}`);
  app.phaseQueue = q;
  const stage = stageOf(phase === "eligibility" ? "eligibility" : "screening");
  const metrics = stage.metrics || {};
  const items = q.all_items || [];
  const group = buckets(items, q.multi_reviewer);
  const totalRecords = phase === "eligibility"
    ? (metrics.eligible_reports !== undefined ? metrics.eligible_reports : metrics.assessed)
    : metrics.records;
  const unassessed = Math.max((Number(totalRecords) || 0) - items.length, 0);
  const counts = { todo: group.todo.length, rconflict: group.rconflict.length, conflict: group.conflict.length,
                   decided: group.decided.length, unassessed };
  const tabs = TABS.filter((t) => !t.multi || q.multi_reviewer);
  if (!tabs.some((t) => t.key === app.tab)) app.tab = "todo";
  const eligibilityTable = phase === "eligibility" ? eligibilityDecisions(items, q.decision_counts) : "";

  const bar = `<div class="card">
    ${progressBar(Number(totalRecords) || items.length, metrics.included || 0, metrics.excluded || 0)}
    <div class="tabs-row" role="tablist">${tabs.map((t) => `<button type="button" role="tab" class="tab ${app.tab === t.key ? "is-active" : ""}" aria-selected="${app.tab === t.key}" data-tab="${t.key}">
      ${esc(t.label)} <span class="tab-n ${t.key === "todo" && counts.todo ? "hot" : ""} ${(t.key === "conflict" && counts.conflict) || (t.key === "rconflict" && counts.rconflict) ? "warn" : ""}">${counts[t.key]}</span></button>`).join("")}</div>
    ${q.multi_reviewer ? `<p class="muted tabs-note">Screened independently by <b>${q.reviewers.map(esc).join(", ")}</b>. You are <b>${esc(q.reviewer)}</b>: your list holds the records you have not voted on; the others' votes appear once yours is in.</p>` : ""}
    ${counts.conflict ? `<p class="muted tabs-note">Three agents assess every record independently. Where they did not agree, the recommendation carries less weight — those records are collected under <b>Agent conflicts</b>.</p>` : ""}
  </div>`;

  let panel = "";
  if (app.tab === "todo") panel = todoPanel(q, group.todo);
  else if (app.tab === "rconflict") {
    const picked = group.rconflict.find((x) => x.record_id === app.pick);
    panel = (picked ? decisionChain(picked, q) : "") + (group.rconflict.length
      ? `<div class="card"><div class="card-head"><h3>Records the reviewers disagree on</h3><span class="muted">${group.rconflict.length}</span></div>
         <p class="muted">Any named reviewer may resolve one; the decision is attributed to whoever does, with every vote kept.</p>
         <div class="study-list">${group.rconflict.filter((x) => !picked || x.record_id !== picked.record_id).map((x) => studyCard(x, q, { compact: true, pick: true })).join("")}</div></div>`
      : `<div class="card"><div class="empty-block"><h3>No reviewer conflicts</h3><p class="muted">Every record the reviewers have all voted on, they agreed on.</p></div></div>`);
  }
  else if (app.tab === "conflict") panel = listPanel(group.conflict, q,
    "No agent conflicts", "The three agents reached the same recommendation on every record assessed so far.");
  else if (app.tab === "decided") panel = listPanel(group.decided, q,
    "Nothing decided yet", "Records you have decided will be listed here with the reason you gave.");
  else panel = `<div class="card"><div class="empty-block">
      <h3>${unassessed} record${unassessed === 1 ? "" : "s"} not yet assessed</h3>
      <p class="muted">${unassessed ? "The agents have not reached these records yet. Run the agents to continue." : "Every record in this phase has been assessed."}</p>
      ${unassessed ? `<a class="btn" href="#overview">Back to review summary</a>` : ""}</div></div>`;
  return eligibilityTable + bar + panel;
}

// The record at the open checkpoint, in full. The orchestrator presents one
// at a time, so the rest are listed but not actionable — saying so is kinder
// than showing a form that will be refused.
function todoPanel(q, todo) {
  const open = (q.actions || []).find((a) => a.kind === "evidence_decision");
  let active = open ? todo.find((x) => x.record_id === open.target_id) : null;
  if (q.multi_reviewer) {
    // Every reviewer works through the whole list on their own; the one
    // shown is the one picked, else the open checkpoint, else the first.
    active = todo.find((x) => x.record_id === app.pick) || active || todo[0] || null;
  }
  const others = todo.filter((x) => !active || x.record_id !== active.record_id);
  if (!active) {
    return `<div class="card"><div class="empty-block"><h3>No record is waiting for your decision</h3>
      <p class="muted">${esc(app.overview.activity)}</p></div></div>`
      + (others.length ? queuedList(others, q) : "");
  }
  return decisionChain(active, q) + (others.length ? queuedList(others, q) : "");
}
function queuedList(items, q) {
  const multi = q.multi_reviewer;
  return `<div class="card"><div class="card-head"><h3>${multi ? "Also waiting for your vote" : "Queued behind this one"}</h3><span class="muted">${items.length}</span></div>
    <p class="muted">${multi ? "Pick any of them to vote on it; the order does not matter." : "The review presents one decision at a time, so these are not decidable yet. They are listed in the order they will be presented."}</p>
    ${studyList(`queued:${q.phase}`, items.map((x) => studyCard(x, q, { compact: true, pick: multi })))}</div>`;
}
function listPanel(items, q, emptyTitle, emptyBody) {
  if (!items.length) return `<div class="card"><div class="empty-block"><h3>${esc(emptyTitle)}</h3><p class="muted">${esc(emptyBody)}</p></div></div>`;
  return studyList(`list:${q.phase}:${emptyTitle}`, items.map((x) => studyCard(x, q)));
}
function studyList(key, cards) {
  const list = paged(key, cards);
  return `<div class="study-list">${list.rows}</div>${list.bar}`;
}

// Covidence's study card: identity and citation on the left, the decision and
// its reason on the right. Ours adds what the agents recommended, so an
// override is visible without opening anything.
function studyCard(x, q, opts) {
  const r = x.record || {}; const v = x.review || {};
  const h = v.human_final_decision; const cons = v.automated_consensus || {};
  const year = (r.publication_date || r.year || "").slice(0, 4);
  const first = (r.authors || [])[0] || "";
  const surname = first.split(/[\s,]+/)[0] || "";
  const ident = r.doi
    ? `DOI <a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">${esc(r.doi)}</a>`
    : r.pmid ? `PMID ${esc(r.pmid)}` : "";
  const override = h && cons.recommendation && cons.recommendation !== h.decision;
  return `<article class="study ${isConflict(x) ? "is-conflict" : ""}">
    <div class="study-main">
      <div class="study-id"><code>${esc(x.record_id)}</code>${surname ? ` · ${esc(surname)} ${esc(year)}` : ""}</div>
      <h3 class="study-title">${esc(r.title || x.record_id)}</h3>
      <p class="study-cite">${esc((r.authors || []).slice(0, 6).join("; "))}${(r.authors || []).length > 6 ? " et al." : ""}
        ${r.journal ? `<span class="sep">·</span> ${esc(r.journal)}` : ""}${year ? ` ${esc(year)}` : ""}
        ${ident ? `<span class="sep">·</span> ${ident}` : ""}</p>
      ${r.abstract ? `<details class="study-abstract"><summary>Abstract</summary><div class="abstract">${esc(r.abstract)}</div></details>`
                   : `<p class="muted study-noabs">No abstract in the record</p>`}
      <div class="study-actions"><a href="#record/${encodeURIComponent(x.record_id)}">Audit trail &amp; evidence &rarr;</a>${opts && opts.pick ? ` · <a href="#" data-pick="${esc(x.record_id)}">${x.in_conflict ? "Resolve" : "Vote on this record"} &rarr;</a>` : ""}</div>
    </div>
    <aside class="study-side">
      ${h ? `<div class="side-block"><span class="side-label">${actorSymbol("human")}${q.multi_reviewer ? "Decision of record" : "Your decision"}</span>${badge(h.decision)}
               ${h.standardized_reason ? `<div class="side-reason">${esc(label(h.standardized_reason))}</div>` : ""}
               <div class="side-meta">by ${esc(h.reviewer)}${h.revised ? " · revised" : ""}</div></div>`
           : q.multi_reviewer ? `<div class="side-block"><span class="side-label">${actorSymbol("human")}${x.in_conflict ? "Reviewers disagree" : "Your vote"}</span>${x.your_vote ? badge(x.your_vote.decision) : `<span class="badge d-none">not yet</span>`}
               <div class="side-meta">${x.in_conflict ? "needs resolving" : (x.waiting_for || []).length ? `waiting for ${esc(x.waiting_for.join(", "))}` : ""}</div></div>`
           : autoDecisionBlock(v)}
      <div class="side-block"><span class="side-label">${actorSymbol("agent")}Agents</span>${badge(cons.recommendation)}
        <div class="side-meta">${esc(cons.agreement || "no assessment")}</div></div>
      ${priorityBlock(x, q)}
      ${override ? `<div class="side-flag">${actorSymbol("human")} You overrode the agents</div>` : ""}
    </aside>
  </article>`;
}

// The server's screening priority: how strongly the screeners' checked evidence
// points to inclusion. It orders the screening queue and decides nothing.
function priorityBlock(x, q) {
  if (q.phase === "eligibility" || x.priority === null || x.priority === undefined) return "";
  const shown = `${x.priority > 0 ? "+" : ""}${x.priority}`;
  return `<div class="side-block" title="How strongly the screeners' checked evidence points to inclusion: criteria shown met count for it, criteria shown to fail count against it. It orders this list, likeliest includes first, and decides nothing.">
    <span class="side-label">Priority</span><span class="side-meta">${esc(shown)}</span></div>`;
}

const MOVE_LABELS = { held: "held its position", moved: "changed its decision",
                      withdrew: "withdrew to uncertain" };
function deliberationBlock(v) {
  const d = v.deliberation; if (!d) return "";
  const sum = v.deliberated_consensus || d.summary || {};
  // Said on the page, not just carried in the payload: three agents agreeing after
  // reading each other are not three independent assessments, and telling the two
  // apart is the only reason this section exists.
  const warn = sum.converged
    ? `<div class="notice warn"><span>They agree now, but they did not to begin with. This is agreement reached by discussion, not three independent reads — weigh it as one argued position, not as three.</span></div>`
    : `<div class="notice warn"><span>They argued and still disagree. That is a real signal: the record is genuinely borderline, or the criteria are ambiguous on it. Read it yourself.</span></div>`;
  return `<div class="chain-arrow">▼</div>
    <div class="chain-step ai"><div class="step-title"><span>${actorSymbol("agent")}2b · The agents argued it out</span>${pill("pending", `${esc(sum.prior_agreement || "?")} → ${esc(sum.agreement || "?")}`)}</div>
    ${warn}
    <p class="muted">${sum.moved ? `${sum.moved} of 3 changed position after reading the others.` : "None of them changed position."}</p>
    <details class="agent-detail" open>
      <summary>What each agent said after reading the others</summary>
      <div class="agents">${(d.positions || []).map((pos, i) => `
        <div class="agent"><div class="agent-head">${actorTag("agent", `Agent ${i + 1}`)}
          <span class="muted">· ${esc(FOCUS_LABELS[pos.focus] || pos.focus || "")}</span>${badge(pos.decision)}</div>
          <div class="muted"><b>${esc(MOVE_LABELS[pos.position] || pos.position || "")}</b></div>
          <div>${esc(pos.rationale || "")}</div>
          ${pos.evidence_span ? `<div class="evidence ${(pos.verification || {}).valid !== false ? "grounded" : "ungrounded"}">“${esc(pos.evidence_span)}”</div>` : ""}
          ${pos.deliberation_error ? `<small class="muted">The discussion could not take place: <code>${esc(pos.deliberation_error)}</code> — its independent position stands.</small>` : ""}
        </div>`).join("")}</div>
    </details></div>`;
}
function decisionChain(x, q) {
  const r = x.record || {}; const v = x.review || {}; const h = v.human_final_decision; const cons = v.automated_consensus || {};
  const criteria = v.criteria_snapshot || q.criteria || {}; const inc = criteria.inclusion || criteria.inclusion_criteria || []; const exc = criteria.exclusion || criteria.exclusion_criteria || [];
  const agents = ["agent_decision_a", "agent_decision_b", "agent_decision_c"].map((k) => v[k]);
  const isElig = q.phase === "eligibility";
  // Criteria the protocol leaves to the full text were not asked of this abstract.
  const squash = (t) => String(t || "").split(/\s+/).filter(Boolean).join(" ");
  const deferred = new Set(isElig ? [] : (criteria.fulltext_only || []).map(squash));
  const core = new Map(isElig ? [] : (criteria.core || []).map((item) => [squash(item.criterion), item.terms || []]));
  const later = (c) => deferred.has(squash(c)) ? ' <small class="muted">(judged at full text, not asked here)</small>'
    : core.has(squash(c)) ? ` <small class="muted">(core: excluded when the abstract never mentions it — ${esc(core.get(squash(c)).join(", "))})</small>` : "";
  // A report whose full text was never read can only be recorded as not retrieved.
  const unread = isElig && v.full_text_available === false; const shown = h ? decisionOf(x) || {} : null;
  const votes = cons.votes || {};
  const pendingHere = q.actions.some((a) => a.kind === "evidence_decision" && a.target_id === x.record_id);
  const ident = r.doi ? `DOI <a href="https://doi.org/${esc(r.doi)}" target="_blank" rel="noopener">${esc(r.doi)}</a>` : r.pmid ? `PMID ${esc(r.pmid)}` : `<code>${esc(x.record_id)}</code>`;
  const cite = [
    (r.authors || []).slice(0, 4).join("; ") + ((r.authors || []).length > 4 ? " et al." : ""),
    r.journal || r.source || "", (r.publication_date || r.year || "").slice(0, 10),
  ].filter(Boolean).map(esc);
  return `<div class="card rec-head"><div class="card-head"><h2>${esc(r.title || x.record_id)}</h2>
        <a href="#record/${encodeURIComponent(x.record_id)}">Audit trail &rarr;</a></div>
      <p class="rec-cite">${cite.join(' <span class="sep">·</span> ')} <span class="sep">·</span> ${ident}</p>
      ${isElig ? `${unverifiedNotice(x)}<div id="docPreview" class="doc" data-id="${esc(x.record_id)}">Loading full text preview…</div>` : `<div class="abstract">${r.abstract ? esc(r.abstract) : v.title_only ? "<i>Abstract unavailable — the agents assessed the title alone.</i>" : "<i>Abstract unavailable — the AI screeners could not assess this record; decide from the title and metadata or retrieve the abstract.</i>"}</div>`}
    </div>
    <div class="card">${fold(`criteria:${q.phase}`, "Eligibility criteria", `<div class="grid grid-2">
      <div><h4>Inclusion criteria <span class="muted">(all must be met)</span></h4><ul class="plain crit-list crit-in">${inc.map((c) => `<li><span class="m">&#10003;</span><span>${esc(c)}${later(c)}</span></li>`).join("") || "<li class='empty'>none</li>"}</ul></div>
      <div><h4>Exclusion criteria <span class="muted">(any one excludes)</span></h4><ul class="plain crit-list crit-ex">${exc.map((c) => `<li><span class="m">&#10007;</span><span>${esc(c)}${later(c)}</span></li>`).join("") || "<li class='empty'>none</li>"}</ul></div></div>`,
      { open: true, note: `${n(inc.length)} inclusion · ${n(exc.length)} exclusion` })}</div>
    <div class="chain">
      ${agentOpinion(x, agents, cons, votes, v)}
      <div class="chain-arrow">▼</div>
      <div class="chain-step human"><div class="step-title"><span>${actorSymbol("human")}3 · Human final decision (authoritative)</span>${h ? pill("completed", "decided") : x.in_conflict ? pill("failed", "reviewers disagree") : pill("awaiting_human", "required")}</div>
        ${h ? `<p><b>${badge(shown.decision)}</b>${shown.recorded_as ? ` <small class="muted">(recorded as ${esc(shown.recorded_as)} before a report without its full text could only be not retrieved)</small>` : ""} by <b>${esc(h.reviewer)}</b>${h.how === "reviewer_consensus" ? " · <i>independent agreement</i>" : h.resolved_conflict ? " · <i>resolved a disagreement</i>" : ""}${h.standardized_reason ? ` · reason: ${esc(label(h.standardized_reason))}` : ""}${h.revised ? " · <i>revised</i>" : ""}</p>${h.note ? `<p class="muted">“${esc(h.note)}”</p>` : ""}
           ${q.multi_reviewer ? votesBlock(x, q) : ""}
           ${(v.decision_history || []).length ? `<details><summary>Previous decisions (${v.decision_history.length})</summary><ul class="plain">${v.decision_history.map((d) => `<li>${badge(d.decision)} by ${esc(d.reviewer)} — superseded ${esc(fmtTs(d.superseded_at))}${d.note ? `: ${esc(d.note)}` : ""}</li>`).join("")}</ul></details>` : ""}
           ${!unread && (h.decision === "uncertain" || app.overview.status !== "completed") ? reviseForm(x.record_id, isElig, h) : ""}`
         : q.multi_reviewer ? `${votesBlock(x, q)}${x.in_conflict
             ? `<div class="notice warn"><span>The reviewers disagree on this record. Any of you may resolve it; the decision is attributed to whoever does, and every vote is kept.</span></div>${decisionForm(x.record_id, isElig, q.exclusion_reasons, { multi: true, resolution: true, unread })}`
             : x.your_vote ? `<p class="muted">Your vote is in. The decision of record is written when the others have voted.</p>`
             : decisionForm(x.record_id, isElig, q.exclusion_reasons, { multi: true, unread })}`
         : pendingHere ? decisionForm(x.record_id, isElig, q.exclusion_reasons, { unread })
         : `<p class="muted">This record is not the one awaiting your decision. The review presents one record at a time; decide the highlighted record first.</p>`}
      </div></div>`;
}
// The eligibility decision is made on this document, so if it could not be
// confirmed to be this record's paper the reviewer has to be told before they
// read it, not after.
function unverifiedNotice(x) {
  const ret = x.retrieval;
  if (!ret || !ret.available) return "";
  const mismatch = (ret.identity || {}).status === "mismatch";
  const notice = ret.verified ? "" : mismatch
    ? `<div class="notice warn"><span><b>This full text appears to be another paper</b> — ${esc(ret.identity.reason || "")}.
      It was assessed anyway, as the protocol asks; check it is the paper this record describes before deciding.
      ${ret.source ? ` (obtained from ${esc(ret.source)})` : ""}</span></div>`
    : `<div class="notice warn"><span><b>This full text was not confirmed to be this record's paper.</b>
      ${ret.verification ? esc(ret.verification) : "Check that the document below is the right one before deciding."}
      ${ret.source ? ` (obtained from ${esc(ret.source)})` : ""}</span></div>`;
  return notice + documentDetails(ret);
}

// One line of agent output by default; the per-agent rationale, quoted
// evidence and model version stay folded away unless the agents disagreed —
// in which case the disagreement is the thing worth reading, so it opens.
function agentOpinion(x, agents, cons, votes, v) {
  const present = agents.filter(Boolean).length;
  const conflict = isConflict(x);
  const ungrounded = agents.filter((a) => a && (a.verification || {}).valid === false).length;
  // The server's reading, from the models that made the assessments; the stored
  // label said "independent" for three prompts of one model.
  const replicated = (x.independence || v.evaluator_independence) === "replicated_single_evaluator";
  if (!present) {
    return `<div class="chain-step ai"><div class="step-title"><span>${actorSymbol("agent")}What the agents found</span></div>
      <p class="muted">No agent assessment was made for this record${(cons.note ? ` — ${esc(cons.note)}` : ".")}
      Decide from the record itself.</p></div>`;
  }
  return `<div class="chain-step ai ${conflict ? "is-conflict" : ""}">
    <div class="step-title"><span>${actorSymbol("agent")}What the agents found &mdash; advisory, not a decision</span>
      ${v.title_only ? `<span class="pill s-completed_with_warnings"><span class="pill-dot"></span>decided on the title alone</span>` : ""}
      ${replicated ? `<span class="pill s-completed_with_warnings"><span class="pill-dot"></span>one model ×3</span>`
                   : `<span class="pill s-completed"><span class="pill-dot"></span>3 independent AI screeners</span>`}</div>
    ${v.title_only ? `<div class="notice warn"><span>This record has no abstract. The agents assessed the title alone, which can show a criterion violated or make the record plausibly relevant but cannot confirm what the title does not mention. Weigh their votes accordingly.</span></div>` : ""}
    <div class="consensus">
      <span class="votes">${["include", "exclude", "uncertain"].map((k) => `<span class="d-${k}">${votes[k] ?? 0}</span>`).join("")}</span>
      <span class="consensus-text"><b>${esc(cons.agreement || "no assessment")}</b> &middot; they recommend ${badge(cons.recommendation)}</span>
      ${ungrounded ? `<span class="ground bad">${ungrounded} quote${ungrounded === 1 ? "" : "s"} not found in the source</span>`
                   : `<span class="ground ok">all quoted evidence found in the source</span>`}
    </div>
    ${conflict ? `<div class="notice warn"><span>The agents did not agree, so their recommendation carries little weight here. Read the record yourself.</span></div>` : ""}
    ${replicated ? `<div class="notice warn"><span>${esc(cons.independent === false && cons.note ? cons.note
      : "One model made all three assessments (three viewpoints from one model); agreement is not independent evidence.")}</span></div>` : ""}
    <details class="agent-detail" ${conflict ? "open" : ""}>
      <summary>What each agent said independently (${present})</summary>
      <div class="agents">${agents.map((a, i) => agentCard(a, i, setAside(v))).join("")}</div>
    </details>
    ${deliberationBlock(v)}</div>`;
}
function reasonSelect(id, reasons) {
  return `<select id="${id}"><option value="">Select exclusion reason…</option>${reasons.map((r) => `<option value="${esc(r)}">${esc(label(r))}</option>`).join("")}</select>`;
}
function decisionForm(recordId, isElig, reasons, opts) {
  const multi = opts && opts.multi; const resolution = opts && opts.resolution;
  const button = resolution ? "Record the decision of record" : multi ? "Record my vote" : "Record my decision";
  const note = resolution ? "You are resolving the reviewers' disagreement; every vote is kept beside the decision."
    : multi ? "Your vote is recorded under your name. The record is decided when every reviewer has voted and agrees."
    : "Your decision is authoritative and is written to the audit trail.";
  if (opts && opts.unread) {
    return `<form id="decisionForm" data-id="${esc(recordId)}" data-resolution="${resolution ? "1" : "0"}">
    <div class="notice warn"><span>No full text was retrieved for this report, so it cannot be included or excluded:
      nobody has read it. Record it as not retrieved (PRISMA counts it apart from exclusions), or add the file on the
      record's page and retry retrieval.</span></div>
    <div class="choices"><label class="choice c-uncertain"><input type="radio" name="decision" value="not_retrieved" checked required> Not retrieved</label></div>
    <div class="field"><label for="note">Reviewer note (optional)</label><textarea id="note"></textarea></div>
    <input type="hidden" id="reason" value="">
    <div class="decision-bar"><div class="form-foot"><button class="btn-human btn-lg">${esc(button)}</button>
      <small class="muted">${esc(note)}</small></div></div></form>`;
  }
  return `<form id="decisionForm" data-id="${esc(recordId)}" data-resolution="${resolution ? "1" : "0"}">
    <div class="choices">
      <label class="choice c-include"><input type="radio" name="decision" value="include" required> Include${isElig ? "" : " (proceed to full text)"} <kbd>i</kbd></label>
      <label class="choice c-exclude"><input type="radio" name="decision" value="exclude" required> Exclude <kbd>e</kbd></label>
    </div>
    ${isElig ? `<p class="muted">Full-text review is the final decision: include or exclude. Exclude only on a criterion the paper shows it fails; if the paper leaves it open, keep it.</p>` : ""}
    <div class="field" id="reasonField" hidden><label for="reason">Exclusion reason (required, recorded for PRISMA)</label>${reasonSelect("reason", reasons)}</div>
    <div class="field"><label for="note">Reviewer note (optional; required when reason is “other”)</label><textarea id="note"></textarea></div>
    <div class="decision-bar"><div class="form-foot"><button class="btn-human btn-lg">${esc(button)}</button>
      <small class="muted">${esc(note)}</small></div></div></form>`;
}
// What the named reviewers said, once you may see it: your own vote always,
// the others' once yours is in or the record is in conflict.
function votesBlock(x, q) {
  const v = x.review || {}; const votes = v.human_decisions || {};
  const rows = Object.entries(votes).map(([who, d]) => `<li>${badge(d.decision)} <b>${esc(who)}</b>${d.standardized_reason ? ` · ${esc(label(d.standardized_reason))}` : ""}${d.note ? ` — “${esc(d.note)}”` : ""}${who === q.reviewer ? " <small class='muted'>(you)</small>" : ""}</li>`);
  const hidden = v.votes_hidden ? `<li class="muted">${v.votes_hidden} vote(s) recorded by the other reviewer(s), shown once you have voted.</li>` : "";
  const waiting = (x.waiting_for || []).length ? `<p class="muted">Waiting for: ${x.waiting_for.map(esc).join(", ")}</p>` : "";
  return rows.length || hidden ? `<ul class="plain">${rows.join("")}${hidden}</ul>${waiting}` : waiting;
}
function reviseForm(recordId, isElig, h) {
  return `<details style="margin-top:.5rem"><summary>Revise this decision</summary><form id="reviseForm" data-id="${esc(recordId)}" data-phase="${isElig ? "eligibility" : "screening"}">
    <div class="choices">
      <label class="choice c-include"><input type="radio" name="rdecision" value="include" required> Include</label>
      <label class="choice c-exclude"><input type="radio" name="rdecision" value="exclude" required> Exclude</label></div>
    <div class="field" id="rreasonField" hidden><label for="rreason">Exclusion reason</label>${reasonSelect("rreason", app.overview.exclusion_reasons)}</div>
    <div class="field"><label for="rnote">Why are you revising? (required)</label><textarea id="rnote" required></textarea></div>
    <button class="btn-sm">Record revision</button> <small class="muted">The previous decision is kept in history.</small></form></details>`;
}
function bindScreening() {
  document.querySelectorAll(".tab[data-tab]").forEach((b) => (b.onclick = () => {
    app.tab = b.dataset.tab; location.hash = `#stage/${app.stageKey}/${app.tab}`;
  }));
  const f = $("#decisionForm");
  if (f) {
    f.querySelectorAll("[name=decision]").forEach((r) => (r.onchange = () => { $("#reasonField").hidden = r.value !== "exclude"; $("#reason").required = r.value === "exclude"; }));
    f.onsubmit = async (e) => {
      e.preventDefault();
      const decision = f.querySelector("[name=decision]:checked").value; const reason = $("#reason").value || null; const note = $("#note").value;
      if (decision === "exclude" && !reason) { toast("Select an exclusion reason", true); return; }
      if (decision === "exclude" && reason === "other" && !note.trim()) { toast("A note is required for reason “other”", true); return; }
      if (decision === "exclude" && !await askConfirm({
            title: "Exclude this record?",
            message: `Reason: ${label(reason)}. This is your final decision on this record.`,
            confirmText: "Exclude", danger: true })) return;
      const resolution = f.dataset.resolution === "1";
      try { await post("/api/decisions", { record_id: f.dataset.id, decision, reason, note, resolution }); toast(resolution ? "Disagreement resolved" : "Decision recorded"); app.pick = null; await refresh(true); }
      catch (err) { toast(err.message, true); }
    };
  }
  // "Resolve" on a reviewer conflict opens it where it is listed: the conflicts
  // tab shows the picked record with the resolution form. Sending it to the
  // to-do tab, which leaves conflicts out, opened the next unvoted record
  // instead, and the form under the reviewer's hand was for a different paper.
  document.querySelectorAll("[data-pick]").forEach((a) => (a.onclick = (e) => {
    e.preventDefault(); app.pick = a.dataset.pick; if (app.tab !== "rconflict") app.tab = "todo"; rerender();
  }));
  const rf = $("#reviseForm");
  if (rf) {
    rf.querySelectorAll("[name=rdecision]").forEach((r) => (r.onchange = () => { $("#rreasonField").hidden = r.value !== "exclude"; }));
    rf.onsubmit = async (e) => {
      e.preventDefault();
      const decision = rf.querySelector("[name=rdecision]:checked").value; const reason = $("#rreason").value || null;
      // A revision that changes whether the report goes forward reopens full-text
      // review or withdraws what stood on the old decision; say which, as an upload does.
      try {
        const done = await post("/api/revise", { record_id: rf.dataset.id, phase: rf.dataset.phase, decision, reason, note: $("#rnote").value });
        const withdrew = (done && done.withdrew) || [];
        toast(withdrew.length ? `Revision recorded. Withdrawn: ${withdrew.join("; ")}` : "Revision recorded");
        await refresh(true);
      }
      catch (err) { toast(err.message, true); }
    };
  }
  const dp = $("#docPreview");
  if (dp && dp.dataset.id) api(`/api/document/${encodeURIComponent(dp.dataset.id)}`)
    .then((d) => { dp.textContent = d.available ? (d.text !== null ? d.text + (d.truncated ? "\n…[truncated preview]" : "") : `${d.reason} (${d.path})`) : `Full text not available: ${d.reason}`; })
    .catch((err) => { dp.textContent = err.message; });
}

export { TABS, isConflict, decisionOf, isDecided, autoDecisionBlock, buckets, eligibilityDecisions, stageScreening, todoPanel, queuedList, listPanel, studyCard, MOVE_LABELS, deliberationBlock, decisionChain, unverifiedNotice, agentOpinion, reasonSelect, decisionForm, reviseForm, bindScreening };
