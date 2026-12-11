const STAGE_STATUS_LABEL = {
  pending: "Not started", active: "In progress", completed: "Completed",
  completed_with_warnings: "Done · warnings", awaiting_human: "Awaiting you",
  needs_verification: "Needs verification", retrying: "Retrying", failed: "Failed", blocked: "Blocked",
};
const KIND_LABEL = { human: "Human", agent: "Agent", failure: "Failure", checkpoint: "Approval point", system: "System" };
const ACTION_LABEL = {
  review_created: "Review created", review_configuration_updated: "Protocol updated", metadata_search: "Metadata search (manual)",
  search: "Database search", revise_search: "Search revised", deduplicate_records: "Deduplication",
  screen_title_abstract: "Title/abstract screened by 3 agents", retrieve_full_text: "Full text retrieval", read_document_details: "Document details read",
  assess_fulltext_eligibility: "Full text assessed by 3 agents", extract_evidence: "Data extracted",
  assess_risk_of_bias: "Risk of bias assessed", synthesize_evidence: "Evidence synthesised",
  generate_prisma_report: "PRISMA report generated", human_review_requested: "Human decision requested",
  human_decision_applied: "Human decision applied", human_decision_revised: "Human decision revised",
  human_queue_item_resolved: "Queue item resolved", tool_failed: "Step failed", escalation_rejected: "Approval rejected",
  evidence_human_review: "Human decision recorded", human_vote_recorded: "Reviewer vote recorded",
  human_decision_attributed: "Decision attributed to the reviewers",
  plan_search_revision: "Search strategy reconsidered", probe_search_revision: "Proposed query checked against the database",
  approve_search_revision: "Search query change approved",
  review_resumed: "Review resumed by reviewer", duplicate_resolved: "Duplicate resolved", approve_criteria: "Criteria approved",
  screening_complete: "Screening confirmed", fulltext_extraction_complete: "Extraction confirmed",
  risk_of_bias_complete: "Risk of bias confirmed", synthesis_complete: "Synthesis approved", report_complete: "Report approved",
  complete_review: "Review completed", search_complete: "Search confirmed", select_risk_framework: "Framework selected",
  risk_bias_human_review: "Risk of bias adjudicated", search_sufficiency_escalation: "Search sufficiency decided",
};

// A few values the server stores, and logic compares, read better to a person
// in other words. Only the text shown changes: the stored value, and anything
// branching on it, stays as it is.
const VALUE_LABEL = { "no consensus": "no agreement", "ungrounded evidence": "unverified quote" };
function displayValue(value) {
  const text = String(value ?? "");
  if (VALUE_LABEL[text]) return VALUE_LABEL[text];
  return text.startsWith("ungrounded evidence:") ? "unverified quotes:" + text.slice("ungrounded evidence:".length) : text;
}

// reviewId is the open project. Null means the dashboard: no project is open,
// and no project-scoped request can be made, which is what keeps one project's
// view from ever being drawn with another's data.
const app = { reviewId: null, reviews: null, reviewsTab: "current",
              view: "overview", overview: null, queue: null, phaseQueue: null,
              records: null, recordFilters: { stage: "", decision: "", q: "" }, events: null, eventFilters: { kind: "", stage: "" },
              stageKey: "screening", tab: "todo",
              prisma: null, sources: null, detail: null, timer: null, busy: false, dirty: false, deferred: false };

function stageOf(key) { return (app.overview.stages || []).find((s) => s.key === key); }

export { STAGE_STATUS_LABEL, KIND_LABEL, ACTION_LABEL, displayValue, app, stageOf };
