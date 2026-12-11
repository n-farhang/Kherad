"""Everything a model is sent, for fixed inputs.

Used by ``tests/architecture/test_prompt_files.py`` against ``tests/golden/prompts.json``.
The prompts live in ``*.prompt.yaml`` files beside the code that sends them, and
moving a prompt there must not change one character a model is sent. A
deliberate change to a prompt shows here as a diff to read, beside the version
it bumps.

Every component that talks to a model has a scenario: the screeners and the
full-text assessors (each focus; independent, title-only, repaired, in parts,
deliberating), the document-details reader, both extractors, the risk-of-bias
assessor, the harmoniser and the outcome selector, the search strategist, the
review planner, the phase agents (system message, task brief, tool
descriptions, corrections and notes), the vision reader, and the client's own
repair turns.

    PYTHONPATH=src .venv/bin/python -m tests.support.prompt_capture > tests/golden/prompts.json
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from kherad.agents.fulltext.evaluator import LLMEligibilityEvaluator
from kherad.agents.screening.evaluator import LLMScreeningEvaluator
from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.llm import LLMSettings, three_settings

CONFIG = {
    "research_question": "Does wrist actigraphy predict chronic disease?",
    "inclusion_criteria": ["1. Adults aged 18 or over", "2. Wrist-worn actigraphy", "3. Peer-reviewed article",
                           "- Count a study with a mixed sample when adults are reported apart"],
    "exclusion_criteria": ["1. Animal studies", "2. Conference abstracts"],
    "fulltext_only_criteria": ["3. Peer-reviewed article"],
    "glossary": ["Actigraphy: wrist-worn accelerometry for 24 hours or more", "Chronic disease: lasting a year or more"],
}
STATE = {"review_config": CONFIG}
RECORD = {"record_key": "r1", "title": "Actigraphy and diabetes in adults",
          "abstract": "We followed 120 adults wearing a wrist actigraph for seven days."}
NO_ABSTRACT = {"record_key": "r2", "title": "Actigraphy in mice", "abstract": ""}
FULLTEXT_PROTOCOL = {"research_question": CONFIG["research_question"],
                     "inclusion": ["Adults aged 18 or over", "Wrist-worn actigraphy", "Peer-reviewed article"],
                     "exclusion": ["Animal studies", "Conference abstracts"],
                     "notes": ["Count a study with a mixed sample when adults are reported apart"],
                     "glossary": CONFIG["glossary"]}
PAPER = "# Methods\nWe enrolled 120 adults. Participants wore a wrist actigraph for 7 days.\n# Results\nAUROC was 0.81."
PEERS = [{"label": "Screener B", "focus": "methodology", "decision": "exclude", "rationale": "animal study",
          "criterion_judgements": [{"id": "E1", "judgement": "met", "quote": "mice"}]}]
#: Longer than any document limit, so the note that a text was cut is sent.
LONG = PAPER * 700
#: How much of a long message's end a scenario keeps: the note, not the paper.
TAIL = 120


class Recording:
    """Answers in the order a scenario needs, and keeps every (system, user) it was sent."""
    last_usage = None
    settings = LLMSettings(model="m")
    _client = None

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers, self.sent = list(answers), []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.sent.append({"system": system, "user": user})
        return self.answers.pop(0) if self.answers else {"criteria": []}


PARTIAL = {"criteria": [{"id": "I1", "judgement": "met", "quote": "adults", "analysis": "a"}],
           "rationale": "r", "uncertainty": "low"}
HOLISTIC = {"decision": "include", "rationale": "r", "uncertainty": "low"}


def _tails(sent: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"system": item["system"], "user_tail": item["user"][-TAIL:]} for item in sent]


def capture() -> dict[str, Any]:
    out: dict[str, Any] = {}
    out.update(capture_assessors())
    out.update(capture_evaluators())
    out.update(capture_search_and_planning())
    out.update(capture_phase_agents())
    out.update(capture_infrastructure())
    return out


def capture_assessors() -> dict[str, Any]:
    """The three screeners and the three full-text assessors, each focus, each kind of call."""
    out: dict[str, Any] = {}
    for settings in three_settings(LLMSettings(model="m")):
        focus = settings.persona
        for name, answers, call in (
            ("screening/partial", [PARTIAL], lambda e: e(RECORD, STATE)),
            ("screening/repaired", [HOLISTIC, PARTIAL], lambda e: e(RECORD, STATE)),
            ("screening/deliberate", [PARTIAL], lambda e: e.deliberate(RECORD, STATE, PARTIAL, PEERS)),
        ):
            client = Recording(answers)
            call(LLMScreeningEvaluator(settings, client))
            out[f"{name}/{focus}"] = client.sent
        client = Recording([PARTIAL])
        LLMScreeningEvaluator(settings, client, title_only=True)(NO_ABSTRACT, STATE)
        out[f"screening/title_only/{focus}"] = client.sent
        for name, answers, call in (
            ("fulltext/partial", [PARTIAL], lambda e: e(PAPER, FULLTEXT_PROTOCOL, "r1", "h")),
            ("fulltext/repaired", [HOLISTIC, PARTIAL], lambda e: e(PAPER, FULLTEXT_PROTOCOL, "r1", "h")),
            ("fulltext/deliberate", [PARTIAL],
             lambda e: e.deliberate(PAPER, FULLTEXT_PROTOCOL, "r1", "h", PARTIAL, PEERS)),
        ):
            client = Recording(answers)
            call(LLMEligibilityEvaluator(settings, client))
            out[f"{name}/{focus}"] = client.sent
        client = Recording([PARTIAL] * 12)       # parts are at least 1,000 characters: three of them
        LLMEligibilityEvaluator(settings, client, max_chars=80)(PAPER * 30, FULLTEXT_PROTOCOL, "r1", "h")
        out[f"fulltext/in_parts/{focus}"] = client.sent
    settings = LLMSettings(model="m")
    client = Recording([PARTIAL])
    LLMScreeningEvaluator(settings, client)({**RECORD, "abstract": LONG}, STATE)
    out["screening/long_abstract"] = _tails(client.sent)
    bare = {"label": "Screener C", "decision": "include", "uncertainty": "high"}      # no quote, no focus, no reasons
    client = Recording([PARTIAL])
    LLMScreeningEvaluator(settings, client).deliberate(RECORD, STATE, bare, [bare, {}])
    out["screening/deliberate_bare"] = client.sent
    client = Recording([PARTIAL])
    LLMEligibilityEvaluator(settings, client).deliberate(PAPER, FULLTEXT_PROTOCOL, "r1", "h", bare, [bare, {}])
    out["fulltext/deliberate_bare"] = client.sent
    client = Recording([PARTIAL])
    LLMEligibilityEvaluator(settings, client)(PAPER, ["Adults aged 18 or over"], "r1", "h")
    out["fulltext/criteria_only"] = client.sent
    client = Recording([PARTIAL])
    LLMEligibilityEvaluator(settings, client)(PAPER, [], "r1", "h")
    out["fulltext/no_criteria"] = client.sent
    return out


def capture_evaluators() -> dict[str, Any]:
    """The document-details reader, both extractors, risk of bias, and the two synthesis judgements."""
    from kherad.agents.extraction.evaluator import LLMExtractor, LLMRelationalExtractor
    from kherad.agents.fulltext.evaluator import LLMDocumentDetailsReader
    from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
    from kherad.agents.risk_bias.tool import FRAMEWORKS_BY_NAME
    from kherad.agents.synthesis.evaluator import LLMHarmoniser, LLMOutcomeSelector
    settings = LLMSettings(model="m")
    out: dict[str, Any] = {}
    client = Recording([{"fields": []}])
    LLMExtractor(settings, client)(PAPER, ["population", "auroc", "auroc_se"], "r1", "h")
    out["extraction/fields"] = client.sent
    client = Recording([{"fields": []}])
    LLMExtractor(settings, client)(LONG, ["population"], "r1", "h")
    out["extraction/fields_long"] = _tails(client.sent)
    client = Recording([{"fields": []}])
    LLMExtractor(settings, client)(PAPER, ["population", "Outbreak country"], "r1", "h",
                                   definitions={"Outbreak country": "The country of an outbreak the report describes."})
    out["extraction/fields_definitions"] = client.sent
    # Rows are asked for only in a group the fields gave a value in: "Outbreaks" is not sent.
    client = Recording([{"fields": [{"field": "Parameter type", "value": "Reproduction number"}]}, {"rows": []}])
    LLMExtractor(settings, client)(PAPER, ["Parameter type", "Parameter value", "Deaths"], "r1", "h",
                                   definitions={"Parameter type": "An epidemiological parameter the report estimates.",
                                                "Parameters": "One row per parameter, for the whole sample."},
                                   groups={"Parameters": ["Parameter type", "Parameter value"], "Outbreaks": ["Deaths"]})
    out["extraction/rows"] = client.sent
    # A grouped field with options is coded in a second call; one outside a group is told its options.
    client = Recording([{"fields": [{"field": "Parameter type", "value": "Seroprevalence"}]},
                        {"rows": [{"Parameter type": "Seroprevalence", "evidence_span": "x"}]}, {"rows": [{"row": 1}]}])
    LLMExtractor(settings, client)(PAPER, ["Parameter type", "Population group", "Study setting"], "r1", "h",
                                   definitions={"Population group": "Who the value was measured in."},
                                   groups={"Parameters": ["Parameter type", "Population group"]},
                                   choices={"Population group": ["General population", "Unspecified"],
                                            "Study setting": ["Hospital based", "Community based"]})
    out["extraction/fields_options"], out["extraction/coding"] = client.sent[:1], client.sent[2:]
    from kherad.agents.extraction.form import LLMFormProposer
    proposal = {"fields": [{"name": "Dataset", "definition": "The data a model was tested on."}]}
    client = Recording([proposal, proposal])
    proposer = LLMFormProposer(settings, client)
    proposer(question="How well do models predict software defects?", title="Defect prediction",
             inclusion=["Empirical evaluation on a public dataset"], exclusion=["No evaluation"])
    proposer(question="How well do models predict software defects?", outcomes=["AUROC"],
             current={"fields": ["Dataset"], "definitions": {"Dataset": "The data a model was tested on."}})
    out["extraction/form"], out["extraction/form_revision"] = client.sent[:1], client.sent[1:]
    client = Recording([{"fields": []}, {}])
    LLMRelationalExtractor(settings, client)(PAPER, ["population"], "r1", "h")
    out["extraction/relational"] = client.sent
    client = Recording([{"fields": []}, {}])
    LLMRelationalExtractor(settings, client)(LONG, ["population"], "r1", "h")
    out["extraction/relational_long"] = _tails(client.sent)
    client = Recording([{"fields": []}, {}])
    LLMRelationalExtractor(settings, client)(PAPER, ["outcome"], "r1", "h",
                                             outcomes={"Mortality": "Death from any cause at 1 year."})
    out["extraction/relational_review_outcomes"] = client.sent
    misquoted = {"arms": [{"arm_id": "a1", "label": "Drug", "role": "intervention", "n_randomised": 12,
                           "evidence_span": "twelve patients took the drug (n=12)"}]}
    client = Recording([{"fields": []}, misquoted, {"quotes": []}])
    LLMRelationalExtractor(settings, client)(PAPER, ["population"], "r1", "h")
    out["extraction/relational_requote"] = client.sent
    from kherad.agents.extraction.targeted import LLMTargetedExtractor
    client = Recording([{}])
    LLMTargetedExtractor(settings, client)(PAPER, [], "r1", "h", target={
        "outcome": "Adverse effects", "meaning": "Side effects of treatment.",
        "subgroup": "Study withdrawal due to side effects", "comparison": "Dienogest versus placebo",
        "kind": "dichotomous"})
    out["extraction/targeted"] = client.sent
    client = Recording([{}])
    LLMTargetedExtractor(settings, client)(PAPER, [], "r1", "h", target={
        "outcome": "Pain", "comparison": "Dienogest versus placebo", "kind": "continuous"})
    out["extraction/targeted_continuous"] = client.sent
    for name, framework in sorted(FRAMEWORKS_BY_NAME.items()):
        client = Recording([{"domains": []}])
        LLMRiskBiasAssessor(settings, client)(PAPER, framework, "r1", "h")
        out[f"risk_bias/{name}"] = client.sent
    # RoB 2 judges a result: asked for one of the review's declared outcomes.
    client = Recording([{"reported": False, "outcome": None, "result": None, "domains": []}])
    LLMRiskBiasAssessor(settings, client)(PAPER, FRAMEWORKS_BY_NAME["randomized_trials"], "r1", "h",
                                          outcome=("30-day readmission", "unplanned readmission within 30 days"))
    out["risk_bias/randomized_trials_declared_outcome"] = client.sent
    # 5.1 answered against the trial's registry record, where the report prints its number.
    client = Recording([{"reported": True, "outcome": None, "result": None, "domains": []}])
    LLMRiskBiasAssessor(settings, client)(PAPER, FRAMEWORKS_BY_NAME["randomized_trials"], "r1", "h",
                                          registry="Registry record NCT01234567, current version.\n"
                                                   "First posted: 2019-01-15; study start: 2019-03-01.")
    out["risk_bias/randomized_trials_registry"] = client.sent
    # QUADAS-2 judges applicability against the review question, where the review has one.
    client = Recording([{"domains": [], "applicability": []}])
    LLMRiskBiasAssessor(settings, client)(PAPER, FRAMEWORKS_BY_NAME["diagnostic_prediction"], "r1", "h",
                                          question="How accurate is the index test for the target condition?")
    out["risk_bias/diagnostic_prediction_review_question"] = client.sent
    # RoB 2's variants for cluster-randomized and crossover trials ask their own questions.
    for variant in ("cluster", "crossover"):
        client = Recording([{"reported": True, "outcome": None, "result": None, "domains": []}])
        LLMRiskBiasAssessor(settings, client)(PAPER, FRAMEWORKS_BY_NAME["randomized_trials"], "r1", "h", variant=variant)
        out[f"risk_bias/randomized_trials_{variant}"] = client.sent
    client = Recording([{"domains": []}])
    LLMRiskBiasAssessor(settings, client)(LONG, sorted(FRAMEWORKS_BY_NAME.items())[0][1], "r1", "h")
    out["risk_bias/long"] = _tails(client.sent)
    placed = {"dimensions": {"outcome": [{"category": "Depression", "members": ["depression", "MDD"],
                                          "rationale": "r"}]}}
    client = Recording([placed])
    LLMHarmoniser(settings, client)({"outcome": ["depression", "MDD"]}, categories={"outcome": ["Depression"]},
                                    context="Does actigraphy detect depression?", aliases={},
                                    definitions={"Depression": "a clinical diagnosis"})
    out["synthesis/harmonise"] = client.sent
    client = Recording([placed])
    LLMHarmoniser(settings, client)({"outcome": ["depression", "MDD"]})
    out["synthesis/harmonise_bare"] = client.sent
    # What the reports say of a value beyond its name travels in a block of its own.
    client = Recording([{"dimensions": {"comparison": [{"category": "Drug vs placebo", "rationale": "r",
                                                         "members": ["Intervention group vs Control group"]}]}}])
    LLMHarmoniser(settings, client)(
        {"comparison": ["Intervention group vs Control group"]}, categories={"comparison": ["Drug vs placebo"]},
        described={"comparison": {"Intervention group vs Control group": [
            "Intervention group: drug 1 mg twice daily; Control group: matching placebo"]}})
    out["synthesis/harmonise_described"] = client.sent
    # An answer that placed none of a dimension's values is shown back and asked for once more.
    client = Recording([{"dimensions": {}}, placed])
    LLMHarmoniser(settings, client)({"outcome": ["depression", "MDD"]})
    out["synthesis/harmonise_repair"] = client.sent
    client = Recording([{"outcomes": []}])
    LLMOutcomeSelector(settings, client)([{"label": "depression", "studies": 2, "metrics": ["AUROC"]}],
                                         question="q", title="t", criteria=["Adults"])
    out["synthesis/select_outcomes"] = client.sent
    client = Recording([{"outcomes": []}])
    LLMOutcomeSelector(settings, client)([{"label": "depression", "studies": 2, "metrics": ["AUROC"]}])
    out["synthesis/select_outcomes_bare"] = client.sent
    client = Recording([{}])
    LLMDocumentDetailsReader(settings, client)(PAPER, ["doi", "title", "authors"])
    out["fulltext/document_details"] = client.sent
    out.update(capture_report_writing(settings))
    return out


def capture_report_writing(settings: LLMSettings) -> dict[str, Any]:
    """The writer's first draft, its revision shown every kind of problem, and the reviewer's reading."""
    from kherad.agents.reporting.evaluator import LLMReportReviewer, LLMReportWriter
    from kherad.agents.reporting.paragraphs import Paragraph
    from kherad.agents.reporting.verification import Problem
    from kherad.domain.report_facts import Fact
    paragraph = Paragraph("syntheses.group-1", "Results of syntheses",
                          (Fact("group.group-1.k", 2, "2", ("s-a", "s-b")),
                           Fact("group.group-1.pooled.estimate", 0.76, "0.76", ("s-a", "s-b"))),
                          (("s-a", "Rykov et al., 2021"), ("s-b", "Price et al., 2024")),
                          "For depression, 2 studies reported AUROC; the summary AUROC was 0.76.", ("RoB 2",))
    out: dict[str, Any] = {}
    client = Recording([{"sentences": []}])
    LLMReportWriter(settings, client).write(paragraph)
    out["reporting/write_paragraph"] = client.sent
    client = Recording([{"sentences": []}])
    LLMReportWriter(settings, client).revise(paragraph, ["Across [[f1]] studies the AUROC was 0.76."], [
        Problem("not_sentences"), Problem("unknown_handle", 1, "[[f9]]"), Problem("typed_number", 1, "0.76."),
        Problem("opens_with_handle", 2),
        Problem("fact_missing", None, "[[f2]]"), Problem("study_missing", None, "[[s1]]"),
        Problem("term_missing", None, "median"),
        Problem("reviewer", 1, "overstated: the paragraph calls the effect robust"), Problem("not_reviewed", 2)])
    out["reporting/revise_paragraph"] = client.sent
    client = Recording([{"sentences": []}])
    LLMReportReviewer(settings, client).review(paragraph, ["[[f1]] studies ([[s1]]; [[s2]]) gave [[f2]]."])
    out["reporting/review_paragraph"] = client.sent
    return out


DIGEST = {
    "review_id": "review-1", "protocol_version": 3, "title": "Actigraphy and chronic disease",
    "research_question": CONFIG["research_question"], "status": "running", "active_stage": "screening",
    "pending_gate": None, "activity": "screening 12 of 40",
    "inclusion_criteria": ["I1: Adults aged 18 or over", "I2: Wrist-worn actigraphy"],
    "exclusion_criteria": ["E1: Animal studies"],
    "stages": [{"stage": "search", "status": "complete", "metrics": {"records": 40, "sources": 2}},
               {"stage": "screening", "status": "active", "metrics": {}}],
    "counts": {"records_identified": 44, "records_screened": 12},
    "sources": [{"source": "pubmed", "searched": True, "query_revised": True},
                {"source": "scopus", "searched": True, "query_revised": False},
                {"source": "embase", "searched": False, "query_revised": False}],
    "open_checkpoints": [{"gate": "evidence_human_review", "target": "record", "target_id": "r7"},
                         {"gate": "approve_search", "target": None, "target_id": None}],
    "open_checkpoint_total": 2,
    "anomalies": ["screening: 3 records have no abstract"], "anomaly_total": 1,
    "recent_activity": [{"action": "screen_title_abstract", "stage": "screening", "kind": "tool",
                         "model": "m", "note": "one quote not found"},
                        {"action": "approve_criteria", "stage": None, "kind": "human", "model": None, "note": ""}],
    "record_total": 40,
}
BARE_DIGEST = {"review_id": "review-1", "protocol_version": 1, "title": "t", "research_question": "q",
               "status": "running", "active_stage": None, "pending_gate": "approve_criteria", "activity": "waiting",
               "inclusion_criteria": [], "exclusion_criteria": [], "stages": [], "record_total": 0}
SEARCH_STATE = {
    StateKey.SEARCH_HISTORY: [
        {"source": "pubmed", "retrieved": 120, "new_records": 100, "total_available": 480, "truncated": True},
        {"source": "scopus", "retrieved": 0, "new_records": 0}],
    "search_failures": [{"source": "scopus", "error": "HTTP 400"}],
    StateKey.HUMAN_REVIEW_QUEUE: [
        {"gate": "approve_search_revision", "status": "rejected", "note": "too broad",
         "input": {"source": "pubmed", "proposed_query": "x"}},
        {"gate": "approve_search_revision", "status": "rejected", "note": None,
         "input": {"source": "scopus", "proposed_query": "y"}}],
    "unique_records": 100,
}
SOURCES = ["pubmed", "scopus", "embase"]
QUERIES = {"pubmed": "actigraph*[Title/Abstract] AND diabetes[Title/Abstract]"}


def capture_search_and_planning() -> dict[str, Any]:
    """The search strategist's one-shot judgement and the review planner's supervisory one."""
    from kherad.agents.planning import llm_planner
    from kherad.agents.search.strategist import SearchStrategyTool
    out: dict[str, Any] = {}
    client = Recording([{"action": "conclude", "rationale": "r"}])
    SearchStrategyTool(client, sources=SOURCES, model_version="m").execute(
        SEARCH_STATE, Action("search_strategy", "search_strategy", {"sources": SOURCES, "queries": QUERIES}))
    out["search/strategist"] = client.sent
    client = Recording([{"action": "conclude", "rationale": "r"}])
    SearchStrategyTool(client, sources=["pubmed"], model_version="m").execute(
        {}, Action("search_strategy", "search_strategy", {"sources": ["pubmed"], "queries": {}}))
    out["search/strategist_bare"] = client.sent
    verdict = {"decision": "proceed", "rationale": "r"}
    accepted = {StateKey.PLANNER_OVERRIDES: {"k": {"stamp": "s", "concern": "the search returned few records"}}}
    for name, digest, state, action in (
        ("planning/judge", DIGEST, accepted,
         Action("screen_title_abstract", "title_abstract_screening", {}, rationale="the next record in the queue")),
        ("planning/judge_bare", BARE_DIGEST, {}, Action("advance_phase")),
    ):
        client = Recording([verdict])
        with patch.object(llm_planner, "state_digest", return_value=digest):
            llm_planner.LLMReviewPlanner(baseline=SimpleNamespace(), client=client).judge(state, action)
        out[name] = client.sent
    client = Recording([verdict])
    with patch.object(llm_planner, "state_digest", return_value=DIGEST):
        llm_planner.LLMReviewPlanner(baseline=SimpleNamespace(), client=client,
                                     limits=llm_planner.DigestLimits(max_chars=300)).judge({}, Action("advance_phase"))
    out["planning/judge_long_brief"] = client.sent
    return out


AGENT_STATE = {StateKey.RECORDS: {"r1": RECORD}, "inclusion_criteria": ["Adults aged 18 or over"],
               "exclusion_criteria": ["Animal studies"]}


def _phase_tools() -> list[tuple[SimpleNamespace, dict[str, Any]]]:
    """A stand-in for each phase's tool, with what its phase agent is constructed with."""
    def tool(name: str, **attrs: Any) -> SimpleNamespace:
        return SimpleNamespace(name=name, **attrs)
    routes = [SimpleNamespace(name="supplied_artifact"), SimpleNamespace(name="europe_pmc_oa"),
              SimpleNamespace(name="unpaywall_oa")]
    panel = {"evaluators": [object(), object(), object()], "set_aside": lambda *a: None}
    return [
        (tool("title_abstract_screening", **panel), {}),
        (tool("fulltext_retriever", routes=routes), {}),
        (tool(Phase.ELIGIBILITY.collection, **panel), {}),
        (tool("structured_extraction", extractor=object(), set_aside=lambda *a: None), {}),
        (tool("risk_of_bias_assessment", assessor=object()), {}),
        (tool("search_strategy", sources=["pubmed", "scopus"]), {"adapters": {"pubmed": object(), "scopus": object()}}),
        (tool("prisma_reporting"), {}),
    ]


def capture_phase_agents() -> dict[str, Any]:
    """What a phase agent is sent: the system message, its task, its tools, corrections and notes."""
    from kherad.application.agentic import retrieval, runner, scope, search
    from kherad.application.agentic.assessment import EvidenceClient
    out: dict[str, Any] = {}
    client = SimpleNamespace(settings=LLMSettings(model="m"))
    retriever = None
    for tool, extra in _phase_tools():
        agent = runner.PhaseAgentTool(tool, None, client, model_options=["m2", "m3"],
                                      settings_for=lambda model, settings: settings, **extra)
        stage = agent.phase.stage
        action = Action("task", tool.name, {"record_key": "r1", "record": RECORD, "sources": ["pubmed", "scopus"],
                                            "queries": QUERIES, "schema": ["population"], "framework": "observational"})
        out[f"agent/session/{stage}"] = agent._new_session(AGENT_STATE, action, "fingerprint")["messages"]
        out[f"agent/tools/{stage}"] = [{"name": s["function"]["name"], "description": s["function"]["description"]}
                                       for s in agent.schemas]
        if agent.phase == Phase.RETRIEVAL:
            retriever = (agent, action)
        if agent.phase == Phase.SCREENING:
            out["agent/correction"] = [runner.correction(ValueError("unknown arguments 'x'"), agent.schemas),
                                       runner.correction(RuntimeError("boom"), agent.schemas)]
            out["agent/evidence/screening"] = scope.evidence(AGENT_STATE, action, query="zebra")
        if agent.phase == Phase.ELIGIBILITY:
            with patch.object(scope, "artifact", return_value=Path(__file__)), \
                    patch.object(scope, "read_document", return_value=PAPER):
                out["agent/evidence/no_match"] = scope.evidence(AGENT_STATE, action, query="zebra")
    # No assessment tools: the model is not asked to recover what it cannot run.
    bare = runner.PhaseAgentTool(SimpleNamespace(name="structured_extraction"), None, client)
    out["agent/tools/extraction_no_recovery"] = [s["function"]["name"] for s in bare.schemas]
    out["search/guidance"] = [{"system": search.GUIDANCE, "user": json.dumps(
        search.search_capabilities(["pubmed", "scopus"]), sort_keys=True)}]
    agent, action = retriever
    session = {"turns": 0, "seconds": 0.0, "routes_tried": ["supplied_artifact"], "messages": []}
    agent._supplied_first(AGENT_STATE, action, session)
    out["agent/retrieval_note"] = session["messages"]
    held = SimpleNamespace(name="fulltext_retriever", routes=[SimpleNamespace(name="europe_pmc_oa")], downloader=None,
                           execute=lambda state, action: Observation(True, result={"state_update": {
                               Phase.RETRIEVAL.collection: {"r1": {"available": True, "verified": False}}},
                               "available": True}))
    out["agent/retrieval_holding"] = retrieval.try_route(held, AGENT_STATE, action, {}, "europe_pmc_oa").result["holding"]
    recording = Recording([{}])
    EvidenceClient(recording, {"validation_errors": ["the quoted span is missing from the source"]}, 30).complete_json(
        "SYSTEM", "USER")
    out["agent/evidence_client"] = recording.sent
    return out


class _VisionChat:
    """The one call the vision reader makes, kept."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> SimpleNamespace:
        self.sent.append(request["messages"][0]["content"][0]["text"])
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="t"))])


def _client_turns(first: Any) -> list[list[dict[str, str]]]:
    """Every conversation the JSON client sends when its first answer is ``first`` and its second is good."""
    from kherad.infrastructure.llm import LLMClient
    sent: list[list[dict[str, str]]] = []
    answers = [first, '{"ok": true}']

    def transport(messages: list[dict[str, str]], settings: LLMSettings) -> str:
        sent.append([dict(message) for message in messages])
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    LLMClient(LLMSettings(model="m", max_retries=1), transport).complete_json("SYSTEM", "USER")
    return sent


def capture_infrastructure() -> dict[str, Any]:
    """The client's own repair turns, and the vision reader's transcription request."""
    from kherad.infrastructure.llm import LLMTruncatedError
    from kherad.infrastructure.vision import VisionReader
    out: dict[str, Any] = {"client/repair_malformed": _client_turns("not json at all"),
                           "client/repair_truncated": _client_turns(LLMTruncatedError("cut off"))}
    chat = _VisionChat()
    reader = VisionReader(LLMSettings(model="m"), chat)
    reader.transcribe(b"png")
    reader.transcribe(b"png", anchor="Table 2. Sensitivity 0.81, specificity 0.77 in the validation cohort. " * 2)
    out["vision/transcribe"] = chat.sent
    whole = _VisionChat()
    VisionReader(LLMSettings(model="m"), whole, whole_document=True).transcribe(
        b"png", anchor="Results. Of 376 confirmed cases, 112 died during the outbreak in the state. " * 2)
    out["vision/transcribe_whole_page"] = whole.sent
    return out


if __name__ == "__main__":
    print(json.dumps(capture(), indent=1, sort_keys=True, ensure_ascii=False, default=str))
