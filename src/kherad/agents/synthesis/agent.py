"""The agent that decides when a synthesis is worth attempting.

Kept apart from the tool that performs it: one asks whether the evidence
base is ready and comparable, the other pools it."""
from __future__ import annotations

from typing import Any

from kherad.agents.study import study_of
from kherad.agents.synthesis.measures import DIMENSIONS, dimension_value, field_key, field_measures
from kherad.agents.synthesis.results import relational_measures
from kherad.domain.contracts import Action
from kherad.domain.evidence.metrics import declared_metrics, outcome_without_metric
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Gate, Phase, StateKey


class SynthesisAgent:
    name = "synthesis_agent"

    def __init__(self, measures: list[dict[str, Any]], studies: dict[str, dict[str, Any]], *, allow_meta_analysis: bool = False,
                 random_effects: bool = True, strategy: dict[str, Any] | None = None) -> None:
        self.measures, self.studies = measures, studies
        self.allow_meta_analysis, self.random_effects = allow_meta_analysis, random_effects
        self.strategy = dict(strategy or {})
        self.notes: list[str] = []

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        if state.get("status") in {"completed", "blocked"} or str(state.get("status", "")).startswith("awaiting_human"):
            return None
        # Absent or cleared: a reset or a reopened full-text phase leaves the key
        # holding None, and a synthesis that stood on a different included set is
        # not one to approve.
        document = ReviewState(state)
        if not state.get("synthesis"):
            config = state.get(StateKey.REVIEW_CONFIG) or {}
            return Action("synthesize_evidence", "evidence_synthesis", {
                "measures": self.measures, "studies": self.studies,
                "allow_meta_analysis": self.allow_meta_analysis,
                "random_effects": self.random_effects,
                "strategy": self.strategy, "notes": self.notes,
                "research_question": config.get("research_question") or state.get("research_question") or "",
                # What the outcome selector reads beside the question.
                "title": config.get("title") or "",
                "inclusion_criteria": list(config.get("inclusion_criteria") or []),
                "dependent_reports": state.get("dependent_reports", []),
                StateKey.REPORT_STUDY_LINKS: document.report_study_links(),
                # The raw entries: this goes into an Action and is serialised.
                "risk_of_bias": {key: entry.raw
                                 for key, entry in document.entries(Phase.RISK_OF_BIAS).items()},
            })
        return Action(Gate.SYNTHESIS_COMPLETE, requires_human=True, input={"gate": "synthesis_approval"})


class StateSynthesisAgent(SynthesisAgent):
    """Synthesis input derived from persisted extraction rather than a fixed list.

    Every number an included report carries is read -- the flat fields and the
    relational results alike -- and unified into its canonical metric; which of
    them can be pooled is the tool's question, per group. Pooling still needs
    the reviewer's authorisation in the configuration; without it the synthesis
    is descriptive, which is the defensible default.
    """

    def __init__(self, strategy: dict[str, Any]) -> None:
        super().__init__([], {}, allow_meta_analysis=bool(strategy.get("allow_meta_analysis", False)),
                         random_effects=bool(strategy.get("random_effects", True)), strategy=strategy)

    def _dimensions(self) -> list[str]:
        named = [*(self.strategy.get("group_by") or []), *(self.strategy.get("subgroups") or [])]
        return list(dict.fromkeys([*DIMENSIONS, "task", *named]))

    def choose_action(self, state: dict[str, Any]):
        # Metric names are read as the review declared them, where it declared any.
        with declared_metrics(self.strategy.get("metrics")):
            return self._from_state(state)

    def _from_state(self, state: dict[str, Any]):
        # The decision of record. Reading the reviewer's field alone made every
        # unattended synthesis narrative over zero studies.
        from kherad.domain.execution import included_keys
        eligible = set(included_keys(state, Phase.ELIGIBILITY.collection))
        studies: dict[str, dict[str, Any]] = {}
        measures: list[dict[str, Any]] = []
        notes: list[str] = []
        dimensions = self._dimensions()
        for report_id, item in sorted((state.get(Phase.EXTRACTION.collection) or {}).items()):
            if item.get("withdrawn") or item.get("reset"):
                continue   # superseded: not this review's extraction
            if report_id not in eligible:
                continue
            values = {f.get("field"): f for f in item.get("fields", []) if isinstance(f, dict)}
            # Keyed by study: two reports of one trial are one row of the
            # evidence table, and the first report to describe a dimension
            # supplies it. Keying this by report was how a trial published
            # twice became two studies in the synthesis.
            study_id = study_of(state, report_id)
            existing = studies.get(study_id, {})
            # Looked up by a folded name: a protocol's "Outcome" is the outcome.
            by_key = {field_key(name): entry for name, entry in values.items()}
            labels = {dim: dimension_value(by_key.get(field_key(dim))) for dim in dimensions}
            if labels.get("outcome"):   # "accuracy" in the outcome field is a metric, not an outcome
                labels["outcome"] = outcome_without_metric(labels["outcome"])
            studies[study_id] = {dim: existing.get(dim) if existing.get(dim) is not None else labels.get(dim)
                                 for dim in dimensions}
            labels = {k: v for k, v in labels.items() if v is not None}
            found = field_measures(values, report_id, labels=labels, pooled_field=self.strategy.get("pooled_field"))
            structured = item.get("structured") or {}
            if structured:
                # A relationally extracted result carries its own outcome, arm,
                # timepoint and interval; the flat fields describe the study.
                relational, remarks = relational_measures(structured, report_id, labels=labels,
                                                          outcome_name=self.strategy.get("pooled_outcome"))
                notes.extend(remarks)
                taken = {(m["normalized_metric"], round(float(m["normalized_value"]), 6)) for m in relational
                         if isinstance(m.get("normalized_value"), (int, float))}
                found = relational + [m for m in found if (m["normalized_metric"], round(float(m["normalized_value"]), 6))
                                      not in taken]
            for index, measure in enumerate(found, 1):
                measure["measure_id"] = f"{report_id}#{index}"
                measure["study_id"] = study_id
            measures.extend(found)
        self.measures, self.studies, self.notes = measures, studies, notes
        return super().choose_action(state)
