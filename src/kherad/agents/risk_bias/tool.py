from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from kherad.agents.risk_bias import quadas2, rob2
from kherad.agents.risk_bias.registry import RegistryRecord, ctgov_registration
from kherad.domain.contracts import Action, Observation
from kherad.domain.declared_outcomes import sought
from kherad.domain.grounding import is_grounded
from kherad.domain.risk_judgement import severity
from kherad.domain.state.document import ReviewState
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.documents import read_document


@dataclass(frozen=True)
class RiskBiasItem:
    domain: str
    judgment: str
    evidence_span: str | None
    location: str | None
    rationale: str
    uncertainty: str
    reported_information: str | None = None
    #: RoB 2 and QUADAS-2: each signalling question's answer and the quote it rests on. The
    #: judgment is derived from these by ``rob2.judge`` or ``quadas2.judge``, never given by the model.
    signalling: dict[str, dict[str, Any]] | None = None


@dataclass
class RiskBiasAssessment:
    report_id: str
    framework: str
    framework_version: str
    items: list[RiskBiasItem]
    document_hash: str
    agent: str = "risk_of_bias_agent"
    model_version: str = "rob-v1"
    final_adjudication: dict[str, Any] | None = None
    #: RoB 2 only. The outcome as the report names it, and the numerical result
    #: assessed: RoB 2 judges a result, so the record says which.
    outcome: str | None = None
    result: str | None = None
    #: False when the report gives no result for the declared outcome asked about.
    reported: bool = True
    #: The review's declared outcome this assessment is for, where one was asked about.
    review_outcome: str | None = None
    #: What the assessor read, by the guidance's names for them, and whether the
    #: report was cut at the length it reads: a domain judged on part of a paper
    #: and one judged on all of it are not the same statement.
    sources: list[str] | None = None
    truncated: bool = False
    #: QUADAS-2 only: its concerns about applicability, one per domain it asks them of. Kept apart
    #: from ``items``: they are not risk of bias, and an overall judgement is not read from them.
    applicability: list[RiskBiasItem] | None = None
    #: RoB 2 only: which of its versions asked the questions -- the main tool, or its variant for
    #: cluster-randomized or crossover trials -- since the domains and the algorithms differ.
    variant: str | None = None


@dataclass(frozen=True)
class RiskBiasFramework:
    """One instrument: which designs it suits, and what it judges them on.

    ``summary`` and ``citation`` are not decoration. A reviewer choosing an
    instrument in the protocol is making a methodological commitment, and the
    tool it comes from is the thing that makes it defensible in the write-up.

    RoB 2 is applied as the published instrument: its signalling questions,
    answered, and its algorithm (``rob2``). So is QUADAS-2 (``questions``), with
    the one rule the tool leaves to review authors fixed in ``quadas2``, and
    RoB 1.0 by the Handbook's criteria. The others are ``adapted``: the assessor is given each domain's name and asked for a
    level, without the tool's signalling questions, algorithm or judgement
    scale, and some domains are not the tool's own. Naming one of them as the
    published tool tells a reader it was applied, which it was not, so every
    reader of the catalogue says "adapted from" and ``adaptation`` says how.
    """

    name: str
    version: str
    designs: tuple[str, ...]
    domains: tuple[str, ...]
    summary: str = ""
    citation: str = ""
    #: The instrument's name as a reader knows it, for a table's title.
    label: str = ""
    #: The published tool this one is, or is adapted from, by its usual name.
    instrument: str = ""
    #: True where the published tool is not what is applied; see ``adaptation``.
    adapted: bool = False
    #: What an adapted instrument leaves out of, or adds to, the published tool.
    adaptation: str = ""
    #: The levels a domain is judged on, as the instrument names them.
    levels: tuple[str, ...] = ("low", "some_concerns", "high", "unclear")
    #: The prompt file that gives the instrument's own rules and judgement criteria
    #: (``risk_bias_<key>.prompt.yaml``); empty for an instrument asked on its domains' names alone.
    criteria: str = ""
    #: The instrument's own signalling questions, where it is asked by them and each domain's level is
    #: derived from the answers in code: ``QUADAS``. RoB 2 is asked so too, and is known by its name
    #: (``SIGNALLED``), since it alone judges a result and has variants.
    questions: str = ""
    #: Applied only where the protocol selects it. RoB 1.0 suits the same designs as RoB 2; a review
    #: that selects nothing is assessed with the current tool, not with both.
    opt_in: bool = False

    @property
    def short_name(self) -> str:
        """The name a sentence or a column uses: the tool's own, or "adapted from" it."""
        if not self.instrument:
            return self.label.split(" — ")[0] if self.label else self.name.replace("_", " ")
        return f"{self.instrument} (adapted)" if self.adapted else self.instrument


#: What a design that says it was not randomised is read as. "Non-randomised
#: trial" contains "randomised" and "trial", and both once sent it to RoB 2, an
#: instrument for randomised trials only; such a study is one ROBINS-I is for.
NON_RANDOMISED = "non-randomised"
_NOT_RANDOMISED = re.compile(r"(?<![a-z0-9])(?:(?:non|quasi)[\s-]?|not\s+)randomi[sz]ed(?![a-z0-9])")

FRAMEWORKS = (
    RiskBiasFramework(
        "randomized_trials", "1.0", ("randomized", "randomised", "rct"),
        ("randomization", "deviations", "missing_outcome", "measurement", "reporting"),
        summary="Randomised trials. Judges how the allocation was generated and concealed, departures from "
                "the intended intervention, outcome data that went missing, how the outcome was measured, and "
                "selective reporting of results.",
        label="RoB 2 — randomised trials", instrument="RoB 2",
        citation="Sterne JAC, Savovic J, Page MJ, et al. RoB 2: a revised tool for "
                 "assessing risk of bias in randomised trials. BMJ 2019;366:l4898."),
    RiskBiasFramework(
        "randomized_trials_rob1", "1.0", ("randomized", "randomised", "rct"),
        ("sequence_generation", "allocation_concealment", "blinding_participants_personnel",
         "blinding_outcome_assessment", "incomplete_outcome_data", "selective_reporting", "other_bias"),
        summary="Randomised trials, with the earlier Cochrane tool most published Cochrane reviews used. Judges "
                "sequence generation, allocation concealment, blinding of participants and personnel, blinding of "
                "outcome assessment, incomplete outcome data, selective reporting and other bias, each low, high or "
                "unclear by the Handbook's criteria.",
        label="Cochrane RoB 1.0 — randomised trials", instrument="RoB 1.0",
        levels=("low", "high", "unclear"), criteria="rob1", opt_in=True,
        citation="Higgins JPT, Altman DG, Gotzsche PC, et al. The Cochrane Collaboration's tool for assessing "
                 "risk of bias in randomised trials. BMJ 2011;343:d5928."),
    RiskBiasFramework(
        "observational", "1.0", ("cohort", "case-control", "observational", "cross-sectional", NON_RANDOMISED,
                                  "quasi-experimental"),
        ("confounding", "selection", "measurement", "missing_data", "reporting"),
        summary="Cohort, case-control and cross-sectional studies. Judges confounding, how participants came "
                "to be in the study, measurement of exposure and outcome, missing data, and selective reporting.",
        label="Adapted from ROBINS-I — non-randomised studies", instrument="ROBINS-I", adapted=True,
        adaptation=("five domains for ROBINS-I's seven (no classification of interventions or deviations from "
                    "intended interventions), judged low, some concerns, high or unclear on each domain's name, without its signalling questions or algorithm, and not on ROBINS-I's scale of low, moderate, "
                    "serious and critical"),
        citation="Sterne JA, Hernan MA, Reeves BC, et al. ROBINS-I: a tool for "
                 "assessing risk of bias in non-randomised studies of interventions. BMJ 2016;355:i4919."),
    RiskBiasFramework(
        "diagnostic_prediction", "2.0", ("diagnostic accuracy", "diagnostic test", "test accuracy", "diagnostic study"),
        tuple(quadas2.QUESTIONS),
        summary="Diagnostic accuracy studies. Answers QUADAS-2's signalling questions on patient selection, the "
                "index test, the reference standard, and flow and timing; each domain's risk of bias follows from "
                "the answers (all yes: low; any no: high; otherwise unclear). Concerns about applicability to the "
                "review question are judged for the first three.",
        label="QUADAS-2 — diagnostic accuracy", instrument="QUADAS-2",
        levels=quadas2.LEVELS, questions="quadas2",
        citation="Whiting PF, Rutjes AWS, Westwood ME, et al. QUADAS-2: a revised "
                 "tool for the quality assessment of diagnostic accuracy studies. Ann Intern Med "
                 "2011;155(8):529-536."),
    RiskBiasFramework(
        "systematic_reviews", "1.0", ("systematic review", "meta-analysis"),
        ("search", "selection", "synthesis", "reporting"),
        summary="Systematic reviews and meta-analyses. Judges the search, the study selection, the synthesis "
                "and how findings were reported.",
        label="Adapted from ROBIS — systematic reviews", instrument="ROBIS", adapted=True,
        adaptation=("four domains of its own (search, selection, synthesis, reporting) for ROBIS's phase-2 domains "
                    "(eligibility criteria, identification and selection of studies, data collection and appraisal, "
                    "synthesis and findings), judged low, some concerns, high or unclear on each domain's name, without its signalling questions or algorithm"),
        citation="Whiting P, Savovic J, Higgins JPT, et al. ROBIS: a new tool to assess "
                 "risk of bias in systematic reviews was developed. J Clin Epidemiol 2016;69:225-234."),
    RiskBiasFramework(
        "ai_prediction", "1.0",
        ("ai", "artificial intelligence", "machine learning", "deep learning", "prediction model", "prediction",
         "prognostic model"),
        ("data_leakage", "validation", "overfitting", "outcome_definition", "calibration", "generalizability",
         "reporting"),
        summary="Machine-learning prediction models. Judges the failure modes specific to learned models: "
                "leakage between training and test data, the validation strategy, overfitting, how the outcome "
                "was defined, calibration, generalisability beyond the development setting, and reporting.",
        label="Adapted from PROBAST / PROBAST-AI — prediction models", instrument="PROBAST", adapted=True,
        adaptation=("seven domains of its own (data leakage, validation, overfitting, outcome definition, "
                    "calibration, generalisability, reporting) for PROBAST's four (participants, predictors, outcome, "
                    "analysis), judged low, some concerns, high or unclear on each domain's name, without its signalling questions or algorithm, and without its applicability judgements"),
        citation="Wolff RF, Moons KGM, Riley RD, et al. PROBAST: "
                 "a tool to assess the risk of bias and applicability of prediction model studies. Ann Intern "
                 "Med 2019;170(1):51-58; Collins GS, Dhiman P, Andaur Navarro CL, et al. Protocol for "
                 "PROBAST-AI. BMJ Open 2021;11(7):e048008."),
)
FRAMEWORKS_BY_NAME = {framework.name: framework for framework in FRAMEWORKS}


#: The name every review's own checklist is stored under. What it holds differs by review
#: (``risk_of_bias_policy.checklist``); the name says only that it is the review's.
REVIEW_CHECKLIST = "review_checklist"


def review_checklist(entry: Any) -> RiskBiasFramework | None:
    """The appraisal checklist a review wrote for itself, as an instrument; ``None`` where it wrote none.

    Every instrument above was built for a kind of health study. A review of hardware
    prototypes or of benchmark evaluations has questions of its own to ask of each study
    -- was the measurement set-up described, was there a baseline, is the data available
    -- and no published tool that asks them. Its checklist is applied to every included
    report whatever its design, each domain judged on its name as the adapted instruments
    are, and is never presented as a published tool: it has no citation.
    """
    if not isinstance(entry, dict) or not entry.get("domains"):
        return None
    name = " ".join(str(entry.get("name") or "Review checklist").split())
    domains = tuple(re.sub(r"[^a-z0-9]+", "_", str(domain).lower()).strip("_") for domain in entry["domains"])
    return RiskBiasFramework(
        REVIEW_CHECKLIST, "1.0", (), tuple(domain for domain in domains if domain),
        summary=" ".join(str(entry.get("summary") or "").split())
        or "This review's own checklist, written in its protocol; not a published instrument.",
        label=f"{name} — this review's own checklist", instrument=name)


def _has_term(text: str, term: str) -> bool:
    """Whole-word match so that e.g. 'ai' does not match 'pairs' or 'trial'."""
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def designed_for(design: str | None, selected: Sequence[str] = ()) -> list[RiskBiasFramework]:
    """Every instrument whose designs the report's design names; the prediction-model one first.

    A design that says it was not randomised (non-, quasi- or "not
    randomised") is read as such before anything else, so "randomised" inside
    it does not count; "trial" alone names no instrument, since a single-arm or
    non-randomised trial is not RoB 2's. Diagnostic accuracy is QUADAS-2's, a
    prediction model PROBAST's. An opt-in instrument (RoB 1.0) is one only where ``selected`` names it.
    """
    candidate = _NOT_RANDOMISED.sub(f" {NON_RANDOMISED} ", (design or "").lower())
    if not candidate.strip():
        return []
    matches = [framework for framework in FRAMEWORKS if any(_has_term(candidate, term) for term in framework.designs)
               and (not framework.opt_in or framework.name in selected)]
    if _has_term(candidate, NON_RANDOMISED):   # its "randomised" is not RoB 2's, nor RoB 1.0's
        matches = [framework for framework in matches if not framework.name.startswith("randomized_trials")]
    if FRAMEWORKS_BY_NAME["ai_prediction"] in matches and FRAMEWORKS_BY_NAME["diagnostic_prediction"] in matches:
        matches.remove(FRAMEWORKS_BY_NAME["ai_prediction"])
        matches.insert(0, FRAMEWORKS_BY_NAME["ai_prediction"])
    return matches


def applicable_frameworks(design: str | None, configured: str | None = None, *,
                          allowed: Sequence[str] | None = None,
                          fallback: str | None = None,
                          checklist: RiskBiasFramework | None = None) -> list[RiskBiasFramework]:
    """Every instrument a report is assessed under; an empty list means a reviewer must choose.

    An instrument is applied to the designs it was built for. The protocol's
    selection says which instruments the review uses; the report's design says
    which of those fit it. Applying every selected instrument to every report
    whatever its design put cohort studies in RoB 2 tables -- an instrument for
    randomised trials only -- and left ``not_applicable`` always empty.

    * A framework a reviewer set for one report is the whole answer for it.
    * Instruments selected in the protocol: each one the report's design fits.
      With no design to read, a review that selected one instrument uses it.
    * None selected: every instrument the design fits.
    * Nothing fits: the protocol's fallback, else nothing -- the reviewer chooses.
    * The review's own checklist, where it wrote one and selected it, is applied to every
      report beside whichever published instruments fit: it was written for this review's
      studies, not for a design.
    """
    own = [checklist] if checklist is not None and checklist.name in set(allowed or ()) else []
    if configured and configured in FRAMEWORKS_BY_NAME:
        return [FRAMEWORKS_BY_NAME[configured]]
    if configured and checklist is not None and configured == checklist.name:
        return [checklist]
    selected = [framework for framework in FRAMEWORKS if framework.name in set(allowed or ())]
    matches = designed_for(design, [framework.name for framework in selected])
    fitting = ([framework for framework in matches if framework in selected] if selected
               else [] if own and allowed else matches) + own
    if fitting:
        return fitting
    if selected and len(selected) == 1 and not (design or "").strip():
        return selected
    if fallback and fallback in FRAMEWORKS_BY_NAME:
        return [FRAMEWORKS_BY_NAME[fallback]]
    if fallback and checklist is not None and fallback == checklist.name:
        return [checklist]
    return []


class RiskBiasTool:
    name = "risk_of_bias_assessment"

    def __init__(self, assessor: Callable[[str, RiskBiasFramework, str, str], RiskBiasAssessment] | None = None,
                 *, human_required: bool = True, second: Callable[..., RiskBiasAssessment] | None = None,
                 registry: Callable[[str], RegistryRecord | None] | None = None) -> None:
        self.assessor = assessor or assess_report
        #: A second assessor on another model, judging every domain on its own.
        #: Risk of bias is assessed independently by at least two (Cochrane
        #: Handbook ch. 7); where they disagree the worse judgement is kept, both
        #: are recorded, and the domain waits for a reviewer.
        self.second = second
        #: Reads a trial's registry record by its number; ``None`` reads the report alone.
        self.registry = registry
        #: Whether an uncertain assessment waits for a reviewer. False leaves the
        #: uncertainty recorded and visible on the assessment rather than resolved:
        #: running unattended means nobody adjudicated it, which is a different
        #: statement from an adjudication that found nothing to worry about.
        self.human_required = human_required

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        """Assess one report under every instrument that applies to it, each separately.

        The entry keeps each instrument's assessment whole under
        ``assessments`` and repeats the first one's fields at the top, so a
        reader that knows one instrument reads the first. ``not_applicable``
        names the selected instruments that do not fit the report's design,
        so each instrument's table can still list the report and say why it
        has no judgement there.
        """
        report_id = action.input["report_id"]
        allowed = action.input.get("allowed_frameworks") or None
        names = action.input.get("frameworks")
        checklist = review_checklist(action.input.get("checklist"))
        known = {**FRAMEWORKS_BY_NAME, **({checklist.name: checklist} if checklist else {})}
        frameworks = ([known[name] for name in names if name in known] if names
                      else applicable_frameworks(action.input.get("study_design"),
                                                 action.input.get("configured_framework"), allowed=allowed,
                                                 fallback=action.input.get("fallback_framework"), checklist=checklist))
        if not frameworks:
            return Observation(False, message="risk-of-bias framework selection is ambiguous", retryable=False)
        not_applicable = [name for name in (allowed or ()) if name in FRAMEWORKS_BY_NAME
                          and name not in {framework.name for framework in frameworks}]
        retrieval = ReviewState(state).entry(Phase.RETRIEVAL, report_id)
        path = retrieval.artifact_path if retrieval else None
        if not path or not Path(path).is_file():
            # Record an explicit, human-visible "not assessable" entry so the agent
            # does not loop on this report and the gap is reported, not hidden.
            each = {framework.name: {"report_id": report_id, "framework": framework.name,
                                     "framework_version": framework.version, "items": [], "document_hash": None,
                                     "not_assessable": "full text unavailable", "agent": "risk_of_bias_agent",
                                     "final_adjudication": None} for framework in frameworks}
            payload = {**next(iter(each.values())), "assessments": each, "not_applicable": not_applicable}
            return Observation(True, result={"state_update": {Phase.RISK_OF_BIAS.collection: {report_id: payload}},
                                             "assessment": payload, "needs_human": self.human_required},
                               uncertainty="full text unavailable")
        text = read_document(path)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        each, ungrounded, second_ungrounded, disagreements = {}, [], [], []
        outcomes = sought((state.get(StateKey.REVIEW_CONFIG) or {}).get("synthesis_strategy"))
        # RoB 2's 5.1 asks about a plan the report only cites: read the registry
        # record where the report prints its ClinicalTrials.gov number.
        nct = ctgov_registration(text) if self.registry and any(f.name == SIGNALLED for f in frameworks) else None
        record = self.registry(nct) if nct else None
        # RoB 2 has a variant for cluster-randomized and one for crossover trials.
        variant = rob2.variant_for(action.input.get("study_design"))
        for framework in frameworks:
            for slot, assessor in (("evaluator", self.assessor), ("second", self.second)):
                if assessor is None:
                    continue
                try:
                    done = self._assess(assessor, text, framework, report_id, digest, outcomes,
                                        ungrounded if slot == "evaluator" else second_ungrounded, record, variant,
                                        (state.get(StateKey.REVIEW_CONFIG) or {}).get("research_question"))
                except Exception as exc:
                    model = getattr(getattr(assessor, "settings", None), "ref", None)
                    return Observation(False, result={"failed_evaluators": [
                                           {"slot": slot, "model": model, "error": f"{type(exc).__name__}: {exc}"[:500]}]},
                                       message=f"risk-of-bias assessor failed on {framework.name} "
                                               f"({model or 'unknown model'}): {type(exc).__name__}: {exc}",
                                       retryable=getattr(exc, "retryable", True))
                each[framework.name] = done if slot == "evaluator" else _reconciled(
                    each[framework.name], done, framework.name, disagreements)
        each, diffuse = _diffuse_concerns(each)
        each = _keep_adjudications(state, report_id, each)
        payload = {**next(iter(each.values())), "assessments": each, "not_applicable": not_applicable}
        # An instrument a reviewer already adjudicated is not asked about again.
        uncertain = any((entry["judgment"] in {"unclear", "high"} or entry["uncertainty"] != "low")
                        or assessed.get("multiple_some_concerns")
                        for assessed in each.values() if not assessed.get("reassessed_after_adjudication")
                        for entry in assessed["items"])
        return Observation(True, result={"state_update": {Phase.RISK_OF_BIAS.collection: {report_id: payload}},
                                         "assessment": payload,
                                         "needs_human": uncertain and self.human_required},
                           uncertainty="; ".join(part for part in (
                               "unverified evidence: " + ", ".join(ungrounded) if ungrounded else "",
                               "second assessor's unverified evidence: " + ", ".join(second_ungrounded)
                               if second_ungrounded else "",
                               "assessors disagree: " + ", ".join(disagreements) if disagreements else "",
                               diffuse) if part)
                           or ("assessment contains uncertain domains" if uncertain else None),
                           source_references=[path])


    def _assess(self, assessor: Callable[..., RiskBiasAssessment], text: str, framework: RiskBiasFramework,
                report_id: str, digest: str, outcomes: dict[str, str], ungrounded: list[str],
                record: RegistryRecord | None = None, variant: str = rob2.PARALLEL,
                question: str | None = None) -> dict[str, Any]:
        """One instrument's assessment as stored; RoB 2 once per declared outcome the report has a result for.

        RoB 2 judges a result, and a trial's outcomes differ on exactly the
        domains that are the outcome's own -- missing data, blinded assessment,
        the selection of the result -- so an assessment of the trial's primary
        outcome said nothing about the others the review pools. Each declared
        outcome is assessed on its own under ``outcomes``; the report's own
        items are each domain's worst over them, marked with the outcome, so a
        reader that knows one judgement per report never reads a better one
        than an outcome has. Where the review declared none, or the trial
        reports none of them, the trial's primary outcome is assessed, and the
        record names the outcome and result either way.
        """
        # A registry record read beside the report is quoted from too, so its text is what quotes are checked in.
        extra: dict[str, Any] = {"registry": record.text()} if record and framework.name == SIGNALLED else {}
        seen = text + "\n" + extra["registry"] if extra else text
        kept_record = {"registry": record.summary()} if extra and record else {}
        if framework.name == SIGNALLED and variant != rob2.PARALLEL:
            extra["variant"] = variant
        if framework.questions == QUADAS and question:   # applicability is judged against the review question
            extra["question"] = question

        def ask(**target: Any) -> dict[str, Any]:
            return _checked(assessor(text, framework, report_id, digest, **target, **extra), seen, ungrounded)
        if framework.name != SIGNALLED or not outcomes:
            return {**ask(), **kept_record}
        per = [ask(outcome=(name, definition)) for name, definition in outcomes.items()]
        reported = [assessed for assessed in per if assessed.get("reported", True)]
        kept = [{key: assessed.get(key) for key in _PER_OUTCOME} for assessed in per]
        if not reported:
            return {**ask(), "outcomes": kept, **kept_record}
        return {**reported[0], "items": _worst_items(reported, list(rob2.questions(variant))), "outcome": None, "result": None,
                "review_outcome": None, "result_verified": None, "outcomes": kept, **kept_record}


#: The framework asked as RoB 2's signalling questions, the one that judges a result.
SIGNALLED = "randomized_trials"
#: What ``RiskBiasFramework.questions`` names for an instrument asked as QUADAS-2's signalling questions.
QUADAS = "quadas2"
#: What each outcome's assessment keeps under ``outcomes``.
_PER_OUTCOME = ("review_outcome", "reported", "outcome", "result", "result_verified", "items")


def _diffuse_concerns(each: dict[str, dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
    """RoB 2 assessments with some concerns in two or more domains, marked for a reviewer, and the sentence saying so.

    RoB 2's overall judgement is high not only when a domain is, but when the
    trial "is judged to have some concerns for multiple domains in a way that
    substantially lowers confidence in the result" (Cochrane Handbook ch. 8,
    Table 8.2.b). Whether it does is a judgement, so it is not computed: the
    overall read off the domains stays some concerns, and the domains are
    named so that a reviewer who adjudicates is asked the question.
    """
    said = []
    for name, assessed in each.items():
        concerns = [i["domain"] for i in assessed.get("items") or [] if i.get("judgment") == "some_concerns"]
        if name == SIGNALLED and len(concerns) >= 2:
            each[name] = {**assessed, "multiple_some_concerns": concerns}
            said.append(f"{name}: some concerns in {', '.join(concerns)}")
    return each, ("whether some concerns in several domains make the result high is a reviewer's judgement: "
                  + "; ".join(said)) if said else ""


def _keep_adjudications(state: dict[str, Any], report_id: str, each: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each new assessment with the reviewer's adjudication of the one it replaces, where a reviewer gave one.

    A report can be assessed again while its assessment is live -- the phase
    agent retrying it, a run resumed -- and the new entry replaced the old one
    whole, adjudication included: a person's judgement of record, gone without
    a trace that it had been made. The reviewer's adjudication of an
    instrument stands over a newer assessment under that instrument, marked so
    the page can say it was made of an earlier one. A runner's derived
    adjudication is not carried: it is re-derived from the new domains. Nor is
    anything carried past a reset or a change of framework: those are a
    person's decision that the assessment is to be made afresh.
    """
    from kherad.domain.state.document import assessments_by_framework
    previous = (state.get(Phase.RISK_OF_BIAS.collection) or {}).get(report_id) or {}
    if not previous or previous.get("withdrawn") or previous.get("reset"):
        return each
    before = assessments_by_framework(previous)
    kept = {}
    for name, assessed in each.items():
        final = (before.get(name) or {}).get("final_adjudication") or {}
        kept[name] = ({**assessed, "final_adjudication": final, "reassessed_after_adjudication": True}
                      if final and not final.get("automated") else assessed)
    return kept


def _reconciled(first: dict[str, Any], second: dict[str, Any], label: str,
                disagreements: list[str]) -> dict[str, Any]:
    """The first assessor's assessment with each domain set beside the second's.

    Where they agree the judgement stands. Where they do not, the worse is
    kept, both are recorded under ``judgments``, and the domain is uncertain
    so a reviewer who is to adjudicate is asked: two assessors disagreeing is
    what the second one is for, not something to average away. Each outcome
    RoB 2 judged apart is compared with the same outcome's.
    """
    out = {**first, "items": _agree(first.get("items"), second.get("items"), label, disagreements),
           "second_assessment": {key: second.get(key) for key in ("model_version", "items", "outcome", "result")}}
    if first.get("outcomes"):
        theirs = {one.get("review_outcome"): one for one in second.get("outcomes") or []}
        out["outcomes"] = [
            {**one, "items": _agree(one.get("items"), (theirs.get(one.get("review_outcome")) or {}).get("items"),
                                    f"{label} [{one.get('review_outcome')}]", disagreements)}
            if one.get("reported") else one for one in first["outcomes"]]
    return out


def _agree(mine: list[dict[str, Any]] | None, theirs: list[dict[str, Any]] | None, label: str,
           disagreements: list[str]) -> list[dict[str, Any]]:
    """Each domain of the first assessor's, agreed or not with the second's on the same domain."""
    by_domain = {item.get("domain"): item for item in theirs or []}
    out = []
    for item in mine or []:
        other = by_domain.get(item.get("domain"))
        if other is None:   # the second did not judge it: nothing to agree or differ on
            out.append({**item, "agreement": None})
            continue
        first, second = item.get("judgment"), other.get("judgment")
        if first == second:
            out.append({**item, "agreement": True})
            continue
        worse = item if severity(first) >= severity(second) else other
        disagreements.append(f"{label}:{item.get('domain')}")
        out.append({**worse, "agreement": False, "judgments": {"first": first, "second": second},
                    "uncertainty": "assessors disagree"})
    return out


def _worst_items(assessed: list[dict[str, Any]], domains: list[str]) -> list[dict[str, Any]]:
    """Each domain's worst judgement over the outcomes assessed, marked with the outcome it is from."""
    items = []
    for domain in domains:
        candidates = [{**item, "outcome": one.get("review_outcome")} for one in assessed
                      for item in one.get("items") or [] if item.get("domain") == domain]
        if candidates:
            items.append(max(candidates, key=lambda item: severity(item.get("judgment"))))
    return items


def _answer_check(number: str, given: dict[str, Any], text: str, sources: Sequence[str], misplaced: bool) -> str | None:
    """Why one signalling answer is not borne out, or ``None`` when it is."""
    value = given.get("answer")
    needed = rob2.NEEDS_SOURCE.get(number, ())
    if needed and not set(needed) & set(sources) and rob2.needs_quote(number, value):
        return f"no {' or '.join(needed)} was among the sources read"
    if misplaced:
        return "answered not applicable, but the earlier answers say it is to be answered"
    if given.get("unreadable"):
        return f"the answer {given['unreadable']!r} is not one of Y, PY, PN, N, NI, NA"
    quote = given.get("quote")
    if quote is not None:
        return None if is_grounded(quote, text) else "quote not found in the report"
    return "favourable answer not quoted" if rob2.needs_quote(number, value) else None


def _checked_answers(entry: dict[str, Any], text: str, label: str, ungrounded: list[str],
                     sources: Sequence[str] = (), variant: str = "parallel") -> dict[str, Any]:
    """A RoB 2 domain with each answer checked against the paper; a check may raise its level, never lower it.

    An answer is unsupported when its quote is not in the paper, or when it is
    a favourable answer the report must state (``rob2.MUST_QUOTE``) given with
    no quote at all. Its answer is kept as the assessor gave it, marked, and
    the domain is judged by ``rob2.judge_checked``: the worse of the answers as
    given and the unsupported ones read as No information. Replacing them with
    No information outright turned a correct "Yes, the measure was
    inappropriate" with a misquoted passage into a low-risk domain nobody was
    asked to look at. An unsupported answer leaves the domain uncertain, so a
    reviewer who is to adjudicate is asked to.
    """
    answers = {number: dict(given) for number, given in entry["signalling"].items()}
    misplaced = rob2.misplaced_na({n: g.get("answer") for n, g in answers.items()}, variant)
    unsupported: set[str] = set()
    for number, given in answers.items():
        check = _answer_check(number, given, text, sources, number in misplaced)
        given["verified"] = check is None
        if check:
            given["check"] = check
            ungrounded.append(f"{label} {number} ({check})")
            unsupported.add(number)
    span = next((given["quote"] for given in answers.values() if given.get("quote") and given["verified"]), None)
    judgment = rob2.judge_checked(entry["domain"], {n: g["answer"] for n, g in answers.items()}, unsupported, variant)
    return {**entry, "signalling": answers, "evidence_span": span, "reported_information": span,
            "judgment": judgment, "verification": {"valid": not unsupported},
            "uncertainty": "unverified evidence" if unsupported else entry.get("uncertainty")}


def _checked(assessment: RiskBiasAssessment, text: str, ungrounded: list[str]) -> dict[str, Any]:
    """One instrument's assessment as stored, each domain's quote checked against the paper."""
    payload = assessment.__dict__.copy()
    payload["items"] = []
    if assessment.framework == SIGNALLED:
        # The result RoB 2 judged is a quotation too: a result the paper does not print is not the one assessed.
        payload["result_verified"] = is_grounded(assessment.result, text) if assessment.result else None
    else:   # only RoB 2 judges a result; the others have no outcome to name
        for key in ("outcome", "result", "reported", "review_outcome", "variant"):
            payload.pop(key, None)
    by_questions = getattr(FRAMEWORKS_BY_NAME.get(assessment.framework), "questions", "") == QUADAS
    for item in assessment.items:
        entry = item.__dict__.copy()
        label = f"{assessment.framework}:{item.domain}"
        if entry.get("signalling") and by_questions:
            payload["items"].append(quadas2.checked_answers(entry, text, label, ungrounded))
        elif entry.get("signalling"):
            payload["items"].append(_checked_answers(entry, text, label, ungrounded,
                                                     assessment.sources or (), assessment.variant or rob2.PARALLEL))
        else:
            payload["items"].append(_checked_level(entry, text, label, ungrounded))
    if by_questions:   # QUADAS-2's applicability concerns are levels, checked as any level is
        payload["applicability"] = [_checked_level(item.__dict__.copy(), text, f"{assessment.framework}:{item.domain}",
                                                   ungrounded) for item in assessment.applicability or []]
    else:
        payload.pop("applicability", None)
    return payload


def _checked_level(entry: dict[str, Any], text: str, label: str, ungrounded: list[str]) -> dict[str, Any]:
    """A domain asked for its level, its quote checked against the paper."""
    entry.pop("signalling", None)  # a domain asked for a level has no answers to keep
    # Same rule as screening and full text: a quote wrapped in quote marks
    # or spanning a line break is still a quote. A raw substring test here
    # rejected correct evidence for its punctuation, exactly as it did there.
    grounded = entry.get("evidence_span") is None or is_grounded(entry["evidence_span"], text)
    entry["verification"] = {"valid": grounded}
    if not grounded:
        ungrounded.append(f"{label} (quote not found in the report)")
        # Unclear, unless the assessor found high risk: a check that failed on
        # the quote may raise a judgement, never lower it.
        entry["judgment"] = entry["judgment"] if entry["judgment"] == "high" else "unclear"
        entry["uncertainty"] = "ungrounded evidence"
    return entry


def assess_report(text: str, framework: RiskBiasFramework, report_id: str, digest: str,
                  question: str | None = None) -> RiskBiasAssessment:
    """Heuristic placeholder: reports whether each domain is *mentioned*, never that it is low risk."""
    items: list[RiskBiasItem] = []
    for domain in framework.domains:
        match = re.search(rf".{{0,80}}{re.escape(domain.replace('_', ' '))}.{{0,120}}", text, re.IGNORECASE)
        if match:
            span = match.group(0)
            items.append(RiskBiasItem(domain, "some_concerns", span, "full text",
                                      f"The report mentions {domain.replace('_', ' ')}; a reviewer must judge adequacy.", "moderate", span))
        else:
            items.append(RiskBiasItem(domain, "unclear", None, None, f"{domain.replace('_', ' ')} was not reported.", "high", None))
    return RiskBiasAssessment(report_id, framework.name, framework.version, items, digest, sources=["journal article"])
