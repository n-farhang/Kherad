"""End-to-end demonstration against the real persisted state model.

Creates a review directory (SQLite state + config + artifacts), imports
records through the same metadata-search path the UI uses (with an offline
adapter), and drives the complete workflow — criteria approval, search
confirmation, deduplication, three-agent screening with human decisions,
full-text retrieval/eligibility, extraction, risk of bias, synthesis, PRISMA
report and final approval — through ``HumanReviewService``.  No LLM is
required; the heuristic evaluators are used and labelled as such.

    python3 examples/research_demo_review.py            # run to completion
    python3 examples/research_demo_review.py --stop-at screening --serve
    python3 examples/research_demo_review.py --stop-at eligibility --serve --port 8090

``--serve`` leaves the workspace running so the UI can be inspected at the
chosen point.  ``--data-dir`` defaults to a temporary directory.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.application import HumanReviewService
from kherad.application.composition import build_default_orchestrator
from kherad.domain.config import ReviewConfig
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.http import create_server, workspace_url

RECORDS = [
    BibliographicRecord("Machine learning prediction of 30-day hospital readmission in adults", "pubmed", ["Alvarez M", "Chen L"],
                        "J Med Inform", "2023-04-01", doi="10.1000/demo.1", pmid="1001",
                        abstract="We trained gradient boosting models on electronic health records of 41,000 adult patients to predict 30-day readmission. The model achieved an AUROC of 0.81 in external validation."),
    BibliographicRecord("Deep learning for readmission risk after heart failure hospitalisation", "pubmed", ["Okafor B"],
                        "Cardiol Digital", "2022-11-15", doi="10.1000/demo.2", pmid="1002",
                        abstract="A recurrent neural network predicted readmission among 9,800 adults with heart failure; discrimination was moderate (AUROC 0.74) and calibration was not reported."),
    BibliographicRecord("Readmission prediction in a murine sepsis model", "openalex", ["Singh R"], "Lab Anim Sci", "2021-06-01",
                        doi="10.1000/demo.3", abstract="An animal model of sepsis was used to study recovery trajectories in mice."),
    BibliographicRecord("Protocol: AI-based readmission risk tools in primary care", "crossref", ["Dube K"], "BMJ Open", "2024-01-10",
                        doi="10.1000/demo.4", abstract=None),
    BibliographicRecord("Machine learning prediction of 30-day hospital readmission in adults", "openalex", ["Alvarez M", "Chen L"],
                        "J Med Inform", "2023-04-01", doi="10.1000/demo.1"),  # duplicate occurrence (same DOI)
]

FULL_TEXTS = {
    "10.1000/demo.1": (
        "Population: adults admitted to three tertiary hospitals\nSample size: 41000\nModel: gradient boosting\n"
        "Outcome: 30-day unplanned readmission\nAUROC: 0.81\nAUROC_se: 0.02\nStudy design: prediction model\n"
        "Data leakage was prevented by temporal splitting. External validation was performed in a second health system. "
        "Calibration slope was 0.96. Overfitting was mitigated with early stopping. Reporting followed TRIPOD."
    ),
    "10.1000/demo.2": (
        "Population: adults with heart failure\nSample size: 9800\nModel: recurrent neural network\n"
        "Outcome: 30-day readmission\nAUROC: 0.74\nAUROC_se: 0.03\nStudy design: prediction model\n"
        "Internal validation only. Calibration was not assessed. Insufficient evidence on generalizability."
    ),
}


class OfflineAdapter:
    name = "pubmed"

    def __init__(self, records):
        self.records = records

    def search(self, query, *, page=1, page_size=100):
        return SearchPage(self.records, len(self.records), page, page_size, None)


def build_review(data_dir: Path, review_id: str = "demo-readmission-review") -> tuple[ReviewStateStore, Path]:
    from kherad.domain.config import initial_state
    root = data_dir / review_id
    if root.exists():
        shutil.rmtree(root)
    (root / "artifacts").mkdir(parents=True)
    config = ReviewConfig(
        review_id=review_id, version=1,
        title="Machine-learning prediction of hospital readmission (demo)",
        research_question="Among adults, how accurate are machine-learning models for predicting hospital readmission?",
        inclusion_criteria=["Human adult participants", "Machine-learning prediction model", "Reports a readmission outcome"],
        exclusion_criteria=["Animal or synthetic-only data", "No readmission outcome", "Protocol or abstract without results"],
        study_designs=["prediction_model"], search_sources=["pubmed", "openalex"],
        search_strategy={}, screening_policy={"number_of_agents": 3, "human_required": True,
                                              # A demo: heuristic evaluators stand in for models,
                                              # and the review says so rather than passing as screened.
                                              "allow_heuristic_evaluators": True},
        extraction_schema={"fields": ["Population", "Sample size", "Model", "Outcome", "AUROC", "AUROC_se", "Study design"]},
        risk_of_bias_framework="ai_prediction",
        synthesis_strategy={"method": "descriptive", "pooled_field": "AUROC", "allow_meta_analysis": False},
        human_approval_gates=["criteria", "search", "screening", "eligibility", "extraction", "risk_bias", "synthesis", "reporting", "final"],
        completion_criteria={"require_prisma": True},
    )
    store = ReviewStateStore(root / "review.sqlite3")
    store.create(review_id, 1, initial_state(config, review_id))
    config.save(root / "config.json")
    for key, text in FULL_TEXTS.items():
        (root / "artifacts" / f"{key.replace('/', '_')}.txt").write_text(text, encoding="utf-8")
    return store, root


def drive(service: HumanReviewService, stop_at: str | None, log) -> None:
    def run():
        service.run()
        state = service.store.get_state(service.review_id)
        log(f"  → status={state['status']} gate={state.get('pending_gate')}")

    log("1. protocol: importing records via metadata search")
    service.search_metadata({"query": "(machine learning OR artificial intelligence) AND readmission", "sources": ["pubmed"],
                             "date_from": "2020-01-01", "date_to": "2024-12-31"})
    run()  # approve_criteria gate
    if stop_at == "criteria":
        return
    log("2. approving criteria")
    service.resolve_gate(True, "Protocol reviewed against PICO")
    run()  # search_complete gate (records imported manually)
    if stop_at == "search":
        return
    log("3. confirming search sufficiency")
    service.resolve_gate(True, "Two databases searched; grey literature deferred")
    run()  # dedup -> first screening gate
    if stop_at == "screening":
        return
    log("4. screening with human decisions")
    decisions = {"10.1000/demo.1": ("include", None), "10.1000/demo.2": ("include", None),
                 "10.1000/demo.3": ("exclude", "wrong_population"), "10.1000/demo.4": ("exclude", "wrong_publication_type")}
    while True:
        state = service.store.get_state(service.review_id)
        if state.get("pending_gate") != "evidence_human_review":
            break
        queue = service.queue()
        current = next(a for a in queue["actions"] if a["kind"] == "evidence_decision")
        decision, reason = decisions.get(current["target_id"], ("exclude", "other"))
        service.submit(current["target_id"], decision, reason, note="demo reviewer decision" if reason != "other" else "no criteria matched")
        run()
    log("5. confirming screening complete")
    service.resolve_gate(True, "All records decided")
    run()  # retrieval + first eligibility gate
    if stop_at == "eligibility":
        return
    log("6. full-text eligibility decisions")
    while True:
        state = service.store.get_state(service.review_id)
        if state.get("pending_gate") != "evidence_human_review":
            break
        queue = service.queue()
        current = next(a for a in queue["actions"] if a["kind"] == "evidence_decision")
        review = state["fulltext_eligibility"][current["target_id"]]
        if review.get("full_text_available") is False:
            service.submit(current["target_id"], "exclude", "full_text_unavailable", note="no full text could be obtained")
        else:
            service.submit(current["target_id"], "include", None, note="eligible on full text")
        run()
    log("7. extraction review")
    service.resolve_gate(True, "Extraction checked against source")
    run()
    if stop_at == "risk_bias":
        return
    log("8. risk-of-bias adjudication")
    while service.store.get_state(service.review_id).get("pending_gate") == "risk_bias_human_review":
        service.resolve_gate(True, "Adjudicated", decision="some_concerns", payload={"domain_judgments": {"reporting": "low"}})
        run()
    service.resolve_gate(True, "Risk of bias reviewed")
    run()
    log("9. synthesis approval")
    service.resolve_gate(True, "Descriptive synthesis appropriate; pooling not authorised")
    run()
    log("10. report approval")
    service.resolve_gate(True, "PRISMA counts reconcile")
    run()
    log("11. final approval")
    service.resolve_gate(True, "Review complete")
    state = service.store.get_state(service.review_id)
    log(f"final status: {state['status']} · events: {len(service.store.events(service.review_id))}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--stop-at", choices=("criteria", "search", "screening", "eligibility", "risk_bias"), default=None)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    log = (lambda *_: None) if args.quiet else print
    data_dir = Path(args.data_dir) if args.data_dir else Path(tempfile.mkdtemp(prefix="kherad-demo-"))
    store, root = build_review(data_dir)
    review_id = "demo-readmission-review"
    orchestrator = build_default_orchestrator(review_id, store)
    service = HumanReviewService(store, review_id, "demo-reviewer", orchestrator,
                                 adapters={"pubmed": OfflineAdapter(RECORDS)},
                                 orchestrator_factory=lambda: build_default_orchestrator(review_id, store))
    drive(service, args.stop_at, log)
    overview = service.overview()
    log("stages: " + ", ".join(f"{s['key']}={s['status']}" for s in overview["stages"]))
    if args.serve:
        server = create_server(service, port=args.port)
        print(f"workspace: {workspace_url(server)}  (review dir {root})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
