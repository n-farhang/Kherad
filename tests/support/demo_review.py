"""The offline demo review behind a service, run one phase at a time."""
from __future__ import annotations

from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.application import HumanReviewService
from kherad.application.composition import build_default_orchestrator
from kherad.domain.state import new_event_id

REVIEW_ID = "demo-readmission-review"


DECISIONS = {"10.1000/demo.1": ("include", None), "10.1000/demo.2": ("include", None),
             "10.1000/demo.3": ("exclude", "wrong_population"), "10.1000/demo.4": ("exclude", "wrong_publication_type")}


def demo_service(tmp: Path, checkpoints):
    store, _ = build_review(tmp)
    config = {**store.get_state(REVIEW_ID)["review_config"],
              "execution_policy": {"mode": "step_by_step", "human_checkpoints": checkpoints,
                                   "allow_heuristic_evaluators": True}}
    store.record_event(REVIEW_ID, event_id=new_event_id(REVIEW_ID, "config"), agent="human",
                       action="review_configuration_updated", state_update={"review_config": config})
    service = HumanReviewService(store, REVIEW_ID, "researcher", build_default_orchestrator(REVIEW_ID, store),
                                 adapters={"pubmed": OfflineAdapter(RECORDS)},
                                 orchestrator_factory=lambda: build_default_orchestrator(REVIEW_ID, store))
    service.search_metadata({"query": "readmission", "sources": ["pubmed"]})
    return store, service


def statuses(table):
    return {r["key"]: r["status"] for r in table["phases"]}
