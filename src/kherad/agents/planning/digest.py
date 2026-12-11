"""What the planner is allowed to see.

A review outgrows any context window: ten thousand records, a decision and three
advisory recommendations each. So the planner is never handed the state document.
It is handed a *digest* — a deterministic projection, bounded by construction —
and a read-only lens it can use to ask for more.

Two properties are load-bearing:

* **Bounded.** Every list has a cap and every string a length, so the brief is
  the same size for a review with ten records and one with ten thousand. The cap
  is enforced when the digest is built, not by truncating the rendered text.
* **Derived, never recomputed.** Counts come from ``prisma_counts`` and stage
  status from ``derive_workflow`` — the same functions the workspace and the
  PRISMA report use. The planner must not see a number that only it can see.

Reads through the lens are not provenance events. Looking at a review is not
something that happened to it; only actions are.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kherad.domain.derivations import derive_workflow, event_summary, record_pipeline_status
from kherad.domain.derivations.stages import STAGES
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.prompts import prompts

#: The digest's headings and lines as the planner reads them, from ``planner.prompt.yaml``.
PROMPTS = prompts("planner")

#: Phases a record can be filtered by, and where the decision for it lives.
PHASE_COLLECTIONS = {"screening": Phase.SCREENING.collection, "eligibility": Phase.ELIGIBILITY.collection}


@dataclass(frozen=True)
class DigestLimits:
    """Caps that make the brief the same size regardless of review size."""

    max_criteria: int = 12
    max_criterion_chars: int = 200
    max_warnings: int = 8
    max_recent_events: int = 8
    max_sources: int = 10
    max_open_checkpoints: int = 5
    max_chars: int = 9000
    max_records_page: int = 25


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _numbered(items: list[str], prefix: str, limits: DigestLimits) -> list[str]:
    """Criteria carry their identifier, because decisions cite them by it."""
    shown = [f"{prefix}{i}: {_clip(item, limits.max_criterion_chars)}"
             for i, item in enumerate(items[: limits.max_criteria], start=1)]
    if len(items) > limits.max_criteria:
        shown.append(f"(+{len(items) - limits.max_criteria} more)")
    return shown


def state_digest(state: dict[str, Any], *, events: list[dict[str, Any]] | None = None,
                 repository_counts: dict[str, int] | None = None,
                 limits: DigestLimits = DigestLimits()) -> dict[str, Any]:
    """A bounded, deterministic brief of where the review stands."""
    workflow = derive_workflow(state, events or [], repository_counts)
    config = state.get(StateKey.REVIEW_CONFIG, {}) or {}
    prisma = workflow.get("prisma", {}) or {}

    stages = [{
        "stage": stage["key"],
        "status": stage["status"],
        "metrics": {k: v for k, v in (stage.get("metrics") or {}).items()
                    if v not in (None, "", [], {})},
    } for stage in workflow.get("stages", [])]

    anomalies: list[str] = []
    for warning in workflow.get("warnings", []):
        anomalies.append(f"{warning['stage']}: {_clip(warning['message'], 160)}")
    for error in (prisma.get("reconciliation_errors") or []):
        anomalies.append(f"prisma: {_clip(error, 160)}")
    if workflow.get("last_error"):
        anomalies.append(f"failure: {_clip(workflow['last_error'], 160)}")
    for action, count in (workflow.get("retry_counts") or {}).items():
        if count:
            anomalies.append(f"retries: {action} has failed {count} time(s)")

    checkpoints = [{
        "gate": item.get("gate"),
        "target": (item.get("input") or {}).get("target"),
        "target_id": (item.get("input") or {}).get("target_id"),
    } for item in (state.get(StateKey.HUMAN_REVIEW_QUEUE) or []) if item.get("status") == "open"]

    recent = [{
        "action": summary.get("action"),
        "stage": summary.get("stage"),
        "kind": summary.get("kind"),
        "model": summary.get("model_version"),
        "note": _clip(summary.get("uncertainty") or "", 140),
    } for summary in [event_summary(event)
                      for event in (events or [])[-limits.max_recent_events:]]]

    searched = list(state.get(StateKey.SEARCHED_SOURCES, []) or [])
    active_queries = state.get("active_queries") or {}
    sources = [{
        "source": source,
        "searched": source in searched,
        "query_revised": source in active_queries,
    } for source in (config.get("search_sources") or [])[: limits.max_sources]]

    return {
        "review_id": workflow.get("review_id"),
        "title": _clip(workflow.get("title"), 200),
        "research_question": _clip(workflow.get("research_question"), 300),
        "protocol_version": workflow.get("workflow_version"),
        "status": workflow.get("status"),
        "active_stage": workflow.get("active_stage"),
        StateKey.PENDING_GATE: workflow.get(StateKey.PENDING_GATE),
        "activity": workflow.get("activity"),
        "inclusion_criteria": _numbered(list(state.get("inclusion_criteria") or []), "I", limits),
        "exclusion_criteria": _numbered(list(state.get("exclusion_criteria") or []), "E", limits),
        "stages": stages,
        "counts": dict(prisma.get("counts") or {}),
        "sources": sources,
        "open_checkpoints": checkpoints[: limits.max_open_checkpoints],
        "open_checkpoint_total": len(checkpoints),
        "anomalies": anomalies[: limits.max_warnings],
        "anomaly_total": len(anomalies),
        "recent_activity": recent,
        "record_total": len(state.get(StateKey.RECORDS) or {}),
    }


def render_digest(digest: dict[str, Any], limits: DigestLimits = DigestLimits()) -> str:
    """The digest as compact text for a model prompt."""
    text = PROMPTS.text
    lines: list[str] = [
        text("digest_review", review_id=str(digest.get("review_id")), version=str(digest.get("protocol_version"))),
        text("digest_title", title=str(digest.get("title"))),
        text("digest_question", question=str(digest.get("research_question"))),
        text("digest_status", status=str(digest.get("status")), stage=str(digest.get("active_stage") or "—"),
             gate=str(digest.get(StateKey.PENDING_GATE) or text("digest_no_gate"))),
        text("digest_now", activity=str(digest.get("activity"))),
        "",
        text("digest_inclusion"),
        *[f"  {line}" for line in digest.get("inclusion_criteria", [])],
        text("digest_exclusion"),
        *[f"  {line}" for line in digest.get("exclusion_criteria", [])],
        "",
        text("digest_stages"),
    ]
    for stage in digest.get("stages", []):
        metrics = ", ".join(f"{k}={v}" for k, v in list(stage["metrics"].items())[:6])
        lines.append(f"  {stage['stage']:<14} {stage['status']}{'  · ' + metrics if metrics else ''}")

    counts = digest.get("counts") or {}
    if counts:
        lines += ["", text("digest_counts"),
                  "  " + ", ".join(f"{k}={v}" for k, v in counts.items())]

    sources = digest.get("sources") or []
    if sources:
        lines += ["", text("digest_databases")]
        for source in sources:
            marks = []
            if source["searched"]:
                marks.append(text("digest_searched"))
            if source["query_revised"]:
                marks.append(text("digest_query_revised"))
            lines.append(f"  {source['source']:<16} {' · '.join(marks) or text('digest_not_searched')}")

    checkpoints = digest.get("open_checkpoints") or []
    if checkpoints:
        lines += ["", text("digest_checkpoints", total=str(digest.get("open_checkpoint_total")))]
        for item in checkpoints:
            target = f" → {item['target']}:{item['target_id']}" if item.get("target_id") else ""
            lines.append(f"  {item['gate']}{target}")

    anomalies = digest.get("anomalies") or []
    if anomalies:
        lines += ["", text("digest_anomalies", total=str(digest.get("anomaly_total")))]
        lines += [f"  - {item}" for item in anomalies]

    recent = digest.get("recent_activity") or []
    if recent:
        lines += ["", text("digest_recent")]
        for item in recent:
            note = f" — {item['note']}" if item.get("note") else ""
            lines.append(f"  [{item.get('kind')}] {item.get('stage') or '—'} · {item.get('action')}{note}")

    lines += ["", text("digest_records", total=str(digest.get("record_total")))]
    brief = "\n".join(lines)
    if len(brief) > limits.max_chars:
        brief = brief[: limits.max_chars - 40].rstrip() + "\n" + text("digest_truncated")
    return brief


@dataclass
class ReviewLens:
    """Bounded read-only views. Looking at a review is not an event in it."""

    state: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)
    repository_counts: dict[str, int] | None = None
    limits: DigestLimits = field(default_factory=DigestLimits)

    def digest(self) -> dict[str, Any]:
        return state_digest(self.state, events=self.events,
                            repository_counts=self.repository_counts, limits=self.limits)

    def brief(self) -> str:
        return render_digest(self.digest(), self.limits)

    def find_records(self, *, phase: str | None = None, decision: str | None = None,
                     query: str | None = None, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        """Page through records. The planner asks for these; it is never given them."""
        if phase is not None and phase not in PHASE_COLLECTIONS:
            raise ValueError(f"unknown phase: {phase} (use {', '.join(PHASE_COLLECTIONS)})")
        limit = max(1, min(int(limit), self.limits.max_records_page))
        collection = (self.state.get(PHASE_COLLECTIONS[phase]) if phase else None) or {}
        records = self.state.get(StateKey.RECORDS) or {}
        needle = (query or "").strip().lower()

        matched: list[dict[str, Any]] = []
        for key in (collection or records):
            item = collection.get(key, {}) if phase else {}
            if phase and item.get("withdrawn"):
                continue
            human = (item.get(StateKey.HUMAN_FINAL_DECISION) or {}) if phase else {}
            if decision is not None and human.get("decision") != decision:
                continue
            record = records.get(key) or item.get("record_snapshot") or {}
            title = str(record.get("title") or "")
            if needle and needle not in f"{title} {key}".lower():
                continue
            matched.append({
                "record_id": key,
                "title": _clip(title, 140),
                "year": record.get("year") or record.get("publication_date"),
                "decision": human.get("decision"),
                "consensus": (item.get("automated_consensus") or {}).get("agreement") if phase else None,
            })

        matched.sort(key=lambda row: row["record_id"])
        return {"total": len(matched), "offset": offset, "limit": limit,
                "records": matched[offset: offset + limit]}

    def record(self, record_id: str) -> dict[str, Any]:
        """One record's position and the authoritative decisions taken on it."""
        return record_pipeline_status(self.state, record_id)


#: Tool schemas for the planner's function-calling. These describe the lens, not
#: the orchestrator's tools: calling them changes nothing and records nothing.
LENS_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "review_digest",
        "description": "The current bounded brief of the review: status, stages, criteria, "
                       "PRISMA counts, open checkpoints and anomalies.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "find_records",
        "description": "Page through the review's records, optionally filtered by phase, "
                       "human decision or a title substring.",
        "parameters": {
            "type": "object",
            "properties": {
                "phase": {"type": "string", "enum": sorted(PHASE_COLLECTIONS)},
                "decision": {"type": "string", "enum": ["include", "exclude", "uncertain"]},
                "query": {"type": "string", "description": "substring of the title or identifier"},
                "limit": {"type": "integer", "minimum": 1, "maximum": DigestLimits.max_records_page},
                "offset": {"type": "integer", "minimum": 0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "record_detail",
        "description": "Where one record sits in the workflow, with the decisions taken on it.",
        "parameters": {
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
            "additionalProperties": False,
        },
    },
)

STAGE_KEYS: tuple[str, ...] = tuple(key for key, _ in STAGES)
