"""Default orchestrator factory for the researcher launcher.

``build_default_orchestrator(review_id, store)`` composes the production
planner from the persisted review configuration:

* search adapters for the configured public sources (only when the
  configuration provides an explicit concept-based search strategy; otherwise
  the reviewer imports records through the UI and confirms the search);
* three screening / eligibility evaluators — LLM-backed when credentials are
  configured, heuristic placeholders otherwise (always labelled as such);
* full-text retrieval from ``<review_dir>/artifacts`` (files named after the
  record key), extraction, risk of bias, synthesis, and PRISMA reporting.

The factory never hides which evaluator is in use: model versions are
persisted with each decision and surfaced by the UI.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from kherad.agents.dedup import DeduplicationAgent, DeduplicationTool
from kherad.agents.extraction import ExtractionTool, simple_extractor
from kherad.agents.extraction.by_group import LLMGroupExtractor
from kherad.agents.extraction.form import LLMFormProposer
from kherad.agents.fulltext import FullTextEligibilityTool, conservative_eligibility_evaluator
from kherad.agents.fulltext.agent import FullTextAgent
from kherad.agents.fulltext.artifacts import ArtifactResolver
from kherad.agents.fulltext.evaluator import LLMDocumentDetailsReader
from kherad.agents.fulltext.retrieval import FullTextRetriever
from kherad.agents.fulltext.tool import DocumentDetailsTool
from kherad.agents.planning import LLMReviewPlanner, ProductionReviewAgent, planner_settings_from_env
from kherad.agents.reporting import ReportingAgent, ReportingTool, ReportWritingTool
from kherad.agents.reporting.evaluator import LLMReportReviewer, LLMReportWriter
from kherad.agents.risk_bias import RiskBiasTool
from kherad.agents.risk_bias.agent import RiskBiasAgent
from kherad.agents.risk_bias.registry import fetch_ctgov
from kherad.agents.screening.mock import conservative_mock_evaluator
from kherad.agents.screening.planner import ScreeningAgent
from kherad.agents.screening.tool import AutomatedScreeningDecisionTool, ScreeningTool
from kherad.agents.search.adapters import (
    AcmDigitalLibraryAdapter,
    ArxivAdapter,
    CochraneLibraryAdapter,
    CrossrefAdapter,
    EmbaseAdapter,
    EuropePmcAdapter,
    IeeeXploreAdapter,
    OpenAlexAdapter,
    PubMedAdapter,
    ScopusAdapter,
    SemanticScholarAdapter,
    WebOfScienceAdapter,
)
from kherad.agents.search.agent import AgenticSearchAgent
from kherad.agents.search.planner import build_search_plan
from kherad.agents.search.repository import SearchRepository
from kherad.agents.search.strategist import SearchStrategyTool
from kherad.agents.search.tool import ScholarlySearchTool
from kherad.agents.study import StudyLinkingTool
from kherad.agents.synthesis import StateSynthesisAgent, SynthesisTool
from kherad.agents.synthesis.evaluator import LLMHarmoniser, LLMOutcomeSelector
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import Agent
from kherad.domain.model_slots import resolve_slots
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.config import settings as runtime_settings
from kherad.infrastructure.llm import (
    PERSONAS,
    PROMPT_VERSION,
    LLMEligibilityEvaluator,
    LLMExtractor,
    LLMRelationalExtractor,
    LLMRiskBiasAssessor,
    LLMScreeningEvaluator,
    LLMSettings,
    OpenAICompatibleClient,
)
from kherad.infrastructure.providers import settings_for

#: Every source the workspace knows. Import-only and key-gated sources are included
#: so their protocol query is visible and their records can be imported; they raise
#: an explanatory error rather than silently returning nothing if searched.
PUBLIC_ADAPTERS = (PubMedAdapter, EuropePmcAdapter, OpenAlexAdapter, CrossrefAdapter, SemanticScholarAdapter, ArxivAdapter,
                   IeeeXploreAdapter, ScopusAdapter, AcmDigitalLibraryAdapter, WebOfScienceAdapter,
                   EmbaseAdapter, CochraneLibraryAdapter)


def public_adapters() -> dict[str, Any]:
    return {adapter.name: adapter for adapter in (cls() for cls in PUBLIC_ADAPTERS)}


def review_directory(store: Any) -> Path | None:
    path = getattr(store, "path", None)
    if not path or path == ":memory:":
        return None
    return Path(path).parent


def load_review_config(store: Any, state: dict[str, Any]) -> dict[str, Any]:
    """The protocol the orchestrator is built from.

    The persisted state wins. ``config.json`` is the copy written at ``init`` and
    is never updated afterwards, so preferring it meant every protocol edit made
    in the workspace — models, temperature, the screening policy, the extraction
    schema — was written to state, shown back to the reviewer, and then ignored
    by the agents. Worse, the derivations in ``workflow.py`` already read the
    state, so the two disagreed about the same protocol.

    The file is kept because a review directory should be readable without
    opening the database, and it is still the fallback for a state that carries
    no protocol at all.
    """
    persisted = dict(state.get(StateKey.REVIEW_CONFIG, {}) or {})
    if persisted:
        return persisted
    directory = review_directory(store)
    if directory and (directory / "config.json").is_file():
        try:
            return json.loads((directory / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def llm_settings_from(config: dict[str, Any]) -> LLMSettings | None:
    """Credentials come from the environment only; the config may name models."""
    policy = config.get("screening_policy", {}) or {}
    base = LLMSettings.from_env()
    if base is None:
        return None
    if policy.get("temperature") is not None:
        # replace(), not a fresh LLMSettings: rebuilding it by hand silently reset
        # max_output_tokens, timeout, max_retries and extra to their defaults, so
        # naming a temperature in the protocol discarded the deployment's budget.
        base = replace(base, temperature=float(policy["temperature"]))
    return base






@dataclass(frozen=True)
class Evaluators:
    """Who assesses what, and under which model version it is recorded."""

    screening: Any
    eligibility: Any
    extractor: Any
    assessor: Any
    model_version: str
    #: The second risk-of-bias assessor on another model; ``None`` without one.
    second_assessor: Any = None
    #: Reads a trial's registry record for the risk-of-bias assessor; ``None`` with no model to give it to.
    registry: Any = None
    #: Reads a paper's own DOI, title or abstract where the rules found none;
    #: ``None`` without a model, and the details then stay missing.
    details_reader: Any = None
    #: Decides which outcome and population descriptions name the same thing
    #: for the synthesis; ``None`` without a model, and the lexical rule then
    #: merges nothing worded differently.
    harmoniser: Any = None
    #: Chooses the outcomes a synthesis is about, critically, from the question
    #: and what the studies reported; ``None`` without a model, and every
    #: outcome reported then forms groups.
    outcome_selector: Any = None
    #: Proposes the extraction form from the review's question and criteria, for a
    #: reviewer to edit and save; ``None`` without a model, and the form is then written by hand.
    form_proposer: Any = None
    #: Writes a paragraph of the results from its facts, and the model that reviews
    #: what it wrote: another model than the writer's where the review names one.
    #: ``None`` without a model, and the narrative is then the code's own wording.
    report_writer: Any = None
    report_reviewer: Any = None
    #: Whether the review asked for agents to write its narrative (``narrative_agents``) and has a model to.
    writes_narrative: bool = False
    #: Composed from placeholders because no model is configured anywhere.
    heuristic: bool = False
    #: The search strategist's model; ``None`` without one.
    search: LLMSettings | None = None
    #: The review's own supervisory planner model, when it names one.
    planner: LLMSettings | None = None
    #: Every model setting a role runs on, for the run's recorded environment.
    settings: tuple[LLMSettings, ...] = ()


def recovery_models(policy: dict[str, Any], llm: Any | None) -> dict[Phase, list[str]]:
    """Per assessment phase, the models a failing evaluator slot may be moved to, best first.

    The phase's own models, then the deployment's (``KHERAD_LLM_MODEL``, the
    local one this workspace runs), then the fallbacks the review names (``screening_policy.fallback_models``). A model
    the review names only for another role is not offered: one chosen to
    appraise risk of bias was not chosen to screen, and a review's
    screening was moved onto it and blocked when it thought past its budget.
    """
    from kherad.domain.model_slots import normalise_ref
    slots = resolve_slots(policy, llm.ref if llm is not None else None)
    own = {Phase.SCREENING: list(slots.screening or ()), Phase.ELIGIBILITY: list(slots.eligibility or ()),
           Phase.EXTRACTION: [slots.extraction], Phase.RISK_OF_BIAS: [slots.risk_bias]}
    shared = ([llm.ref] if llm is not None else [])
    shared += [normalise_ref(m) for m in policy.get("fallback_models") or [] if isinstance(m, str) and m.strip()]
    return {phase: list(dict.fromkeys(ref for ref in refs + shared if ref)) for phase, refs in own.items()}


def build_evaluators(config: dict[str, Any], llm: Any | None) -> Evaluators:
    """Choose the evaluators from the protocol and the credentials.

    Every role runs on the model its slot names (``domain/model_slots.py``),
    each from whichever provider that name says -- three screeners can be three
    model families. Heuristic placeholders stand in only when no model is
    configured at all, labelled as such in the model version, because a review
    has to be able to say afterwards what assessed it.
    """
    policy = config.get("screening_policy", {}) or {}
    slots = resolve_slots(policy, llm.ref if llm is not None else None)
    if not slots.screening or (llm is None and not slots.uses_hosted()):
        return Evaluators(screening=conservative_mock_evaluator, eligibility=conservative_eligibility_evaluator,
                          extractor=simple_extractor, assessor=None,
                          model_version="heuristic-placeholder (no LLM credentials configured)", heuristic=True)
    temperature = float(policy["temperature"]) if policy.get("temperature") is not None else None
    personas = list(PERSONAS)

    def settings(ref: str, persona: str = personas[0]) -> LLMSettings:
        return settings_for(ref, llm, persona=persona, temperature=temperature)

    screening_settings = [settings(ref, personas[i]) for i, ref in enumerate(slots.screening)]
    eligibility_settings = [settings(ref, personas[i]) for i, ref in enumerate(slots.eligibility or slots.screening)]
    extractor_settings = settings(slots.extraction or slots.screening[0])
    title_only = bool(policy.get("title_only_when_no_abstract", True))
    # The *form* extraction collects into, which is not the same question as
    # which model does the collecting (the extraction slot above). Relational
    # unless the protocol says fields: the flat fields are still collected, and
    # only the relational form carries the arms, intervals and every model and
    # subgroup a paper reports, which is what a synthesis needs.
    form = str(policy.get("extraction_form") or config.get("extraction_form") or "relational").strip().lower()
    planner = None
    if slots.planner:
        # The planner samples: Muse-Glimmer degrades under greedy decoding
        # (planner_settings_from_env), and a reasoning model ignores it anyway.
        planner = settings_for(slots.planner, llm, persona="planner", temperature=1.0)
    writer_ref = slots.synthesis or slots.screening[0]
    # The reviewer reads what the writer wrote, so it is another model wherever the
    # review names one for any role; the same model reading its own draft is said to be.
    reviewer_ref = next((ref for ref in (slots.risk_bias_second, slots.risk_bias, slots.extraction, *slots.screening,
                                         slots.default) if ref and ref != writer_ref), writer_ref)
    return Evaluators(
        report_writer=LLMReportWriter(settings(writer_ref)), writes_narrative=bool(policy.get("narrative_agents")),
        report_reviewer=LLMReportReviewer(settings(reviewer_ref)),
        screening=[LLMScreeningEvaluator(item, title_only=title_only) for item in screening_settings],
        eligibility=[LLMEligibilityEvaluator(item) for item in eligibility_settings],
        extractor={"relational": LLMRelationalExtractor, "targeted": LLMGroupExtractor}.get(form, LLMExtractor)(
            extractor_settings),
        assessor=LLMRiskBiasAssessor(settings(slots.risk_bias or slots.screening[0])),
        second_assessor=LLMRiskBiasAssessor(settings(slots.risk_bias_second)) if slots.risk_bias_second else None,
        registry=fetch_ctgov,
        details_reader=LLMDocumentDetailsReader(extractor_settings),
        harmoniser=LLMHarmoniser(settings(slots.synthesis or slots.screening[0])),
        outcome_selector=LLMOutcomeSelector(settings(slots.synthesis or slots.screening[0])),
        form_proposer=LLMFormProposer(extractor_settings),
        model_version=slots.default or slots.screening[0],
        search=settings(slots.search or slots.screening[0]),
        planner=planner,
        settings=(*screening_settings, *eligibility_settings, extractor_settings,
                  settings(slots.risk_bias or slots.screening[0]), settings(slots.synthesis or slots.screening[0]),
                  settings(slots.search or slots.screening[0]), *([planner] if planner else []),
                  # The narrative's reviewer is part of the run only where agents write the narrative.
                  *([settings(reviewer_ref)] if policy.get("narrative_agents") else []),
                  *([settings(slots.risk_bias_second)] if slots.risk_bias_second else [])),
    )


def _reporting_tools(store: Any, review_id: str, evaluators: Evaluators) -> dict[str, Any]:
    """The report itself, and the writing of its narrative's paragraphs by the writer and the reviewer."""
    return {"prisma_reporting": ReportingTool(events_provider=lambda: store.events(review_id)),
            "report_writing": ReportWritingTool(evaluators.report_writer, evaluators.report_reviewer)}


def build_default_orchestrator(review_id: str, store: Any, *, llm: LLMSettings | None = None,
                               max_steps: int = 200) -> Any:
    state = store.get_state(review_id)
    config = load_review_config(store, state)
    directory = review_directory(store)
    llm = llm or llm_settings_from(config)
    policy = config.get("screening_policy", {}) or {}
    # One execution policy, read once, applied per phase. Each tool used to read
    # ``human_required`` for itself, which is how the setting came to be honoured
    # by four components and ignored by the fifth.
    from kherad.domain.execution import ExecutionPolicy
    execution = ExecutionPolicy.from_config(config)
    screening_human = execution.requires_human("screening")
    eligibility_human = execution.requires_human("eligibility")
    # The adjudication gate is *raised* whenever a person could answer it and
    # suppressed only when the review is fully automated — raising and resolving
    # are different questions. In human-in-the-loop the gate opens and the runner
    # derives a judgment when risk_bias is not a human checkpoint; wiring it to the
    # checkpoint instead of the mode meant a reviewed review never got asked.
    # One source of truth for who settles an uncertain domain: the checkpoint
    # list, which is also what the runner reads. ExecutionPolicy has already
    # folded the protocol's `human_adjudication` into it, so asking the policy
    # here cannot disagree with the runner the way `not automated` did.
    risk_of_bias_policy = config.get("risk_of_bias_policy") or {}
    risk_bias_human = execution.requires_human("risk_bias")
    human_required = screening_human  # the screening planner's switch
    # Disagreeing evaluators argue unless the protocol says not to. On by
    # default: the argument is what the three-evaluator design is for.
    deliberate = bool(policy.get("deliberation", True))
    gate_each_record = screening_human and execution.review_mode == "per_record"
    evaluators = build_evaluators(config, llm)
    screening_evaluators, eligibility_evaluators = evaluators.screening, evaluators.eligibility
    extractor, assessor, second = evaluators.extractor, evaluators.assessor, evaluators.second_assessor
    model_version = evaluators.model_version

    criteria = list(config.get("inclusion_criteria", []) or state.get("inclusion_criteria", []))
    schema = config.get("extraction_schema", {}) or {}
    fields = schema.get("fields", []) if isinstance(schema, dict) else list(schema)
    delegates: dict[str, Any] = {
        "screening": ScreeningAgent(None, human_required=human_required),
        "fulltext": FullTextAgent(None, criteria, list(fields), read_details=evaluators.details_reader is not None),
        "risk_bias": RiskBiasAgent(None, {}, configured_framework=config.get("risk_of_bias_framework"),
                                   allowed_frameworks=tuple(risk_of_bias_policy.get("frameworks") or ()),
                                   fallback_framework=risk_of_bias_policy.get("default"), not_assessed=risk_of_bias_policy.get("not_assessed"), checklist=risk_of_bias_policy.get("checklist")),
        "synthesis": StateSynthesisAgent(config.get("synthesis_strategy", {}) or {}),
        "reporting": ReportingAgent(write_narrative=evaluators.writes_narrative),
    }
    repository = SearchRepository(store.connection)
    tools: dict[str, Any] = {
        "title_abstract_screening": ScreeningTool(screening_evaluators, model_version=model_version,
                                                 gate_each_record=gate_each_record,
                                                 human_required=human_required, deliberate=deliberate),
        "fulltext_retriever": FullTextRetriever(ArtifactResolver(directory), (directory / "retrieved") if directory else Path("retrieved")),
        "document_details": DocumentDetailsTool(evaluators.details_reader),
        "fulltext_eligibility": FullTextEligibilityTool(eligibility_evaluators, model_version=model_version,
                                                       human_required=eligibility_human, deliberate=deliberate),
        "structured_extraction": ExtractionTool(extractor, model_version=model_version),
        "study_linking": StudyLinkingTool(),
        "risk_of_bias_assessment": RiskBiasTool(assessor, human_required=risk_bias_human, second=second,
                                                registry=evaluators.registry),
        "automated_screening_decision": AutomatedScreeningDecisionTool(model_version=model_version),
        "evidence_synthesis": SynthesisTool(evaluators.harmoniser, evaluators.outcome_selector),
        **_reporting_tools(store, review_id, evaluators),
    }
    strategy = config.get("search_strategy", {}) or {}
    adapters = public_adapters()
    configured = [source for source in config.get("search_sources", []) if source in adapters]
    # A database that has no public API, or whose key is not set, cannot be searched
    # from here — its records arrive as an export the reviewer imports. Planning a
    # search against it only produces a failure that retries and then blocks a review
    # whose records came from somewhere else entirely.
    sources = [source for source in configured if getattr(adapters[source], "ready", True)]
    if (strategy.get("concepts") or strategy.get("database_queries")) and sources \
            and policy.get("automated_search", True) and runtime_settings().search.automated:
        plan = build_search_plan(config.get("research_question", ""), strategy, sources)
        delegates["search"] = AgenticSearchAgent(
            plan,
            minimum_unique_records=int(strategy.get("minimum_unique_records", 0) or 0),
            maximum_rounds=int(strategy.get("maximum_rounds", 12) or 12),
        )
        tools["scholarly_search"] = ScholarlySearchTool(
            adapters, repository,
            # search_policy.max_records_per_source caps what one database may
            # contribute. Absent means no cap, which is what a real review wants;
            # setting it is how you run the whole workflow over a corpus you can
            # finish, and the cap is recorded on the search so the shortfall is
            # never mistaken for the database having nothing more.
            max_records=(config.get("search_policy") or {}).get("max_records_per_source"))
        # The strategist reasons about query revisions; without credentials it says so
        # rather than pretending, and the agent simply stops after one pass.
        tools["search_strategy"] = SearchStrategyTool(
            OpenAICompatibleClient(evaluators.search) if evaluators.search is not None else None,
            sources=sources,
            max_revisions=int(strategy.get("max_revisions", 3) or 3),
            model_version=model_version,
        )
    orchestrator = build_production_orchestrator(
        review_id, store, delegates, tools, max_steps=max_steps,
        model_version=model_version, prompt_version="heuristic" if evaluators.heuristic else PROMPT_VERSION,
    )
    # Composed from placeholders. Recorded as a fact about the orchestrator so the
    # workspace can say so before a single record is screened, rather than after.
    orchestrator.heuristic_evaluators, orchestrator.form_proposer = evaluators.heuristic, evaluators.form_proposer
    orchestrator.execution_policy = execution
    from kherad.application.agentic.composition import enable_phase_agents
    agentic = enable_phase_agents(orchestrator, llm, recovery_models(policy, llm))
    # The review's own planner model wins over the deployment's.
    planner_settings = evaluators.planner or planner_settings_from_env()
    if planner_settings is not None:
        # Supervisory judgment over the methodological sequence. Absent this
        # configuration the deterministic planner runs the review by itself.
        orchestrator.planner = LLMReviewPlanner(
            orchestrator.planner, OpenAICompatibleClient(planner_settings),
            store=store, review_id=review_id)
        orchestrator.model_version = f"{model_version} + planner:{planner_settings.ref}"
    from kherad.infrastructure.environment import capture_environment, served_digest
    models = (*evaluators.settings, planner_settings, agentic)
    orchestrator.environment_source = lambda: capture_environment(
        models, heuristic=evaluators.heuristic, digest=served_digest)
    return orchestrator


def build_production_orchestrator(
    review_id: str,
    store: Any,
    delegates: dict[str, Agent],
    tools: dict[str, Any],
    **kwargs: Any,
) -> Orchestrator:
    """Build a resumable orchestrator from phase delegates and tool adapters."""
    delegates = dict(delegates)
    tools = dict(tools)
    delegates.setdefault("deduplication", DeduplicationAgent())
    if "deduplication" not in tools:
        repository = SearchRepository(store.connection) if hasattr(store, "connection") else None
        tools["deduplication"] = DeduplicationTool(repository=repository)
    return Orchestrator(review_id, store, ProductionReviewAgent(delegates), tools, **kwargs)
