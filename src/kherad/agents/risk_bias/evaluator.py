"""The risk-of-bias assessor, against the framework chosen for the design.

RoB 2 is asked as its signalling questions and its domains are judged from the
answers by the published algorithm (``rob2``). QUADAS-2 is asked as its
signalling questions too, its domains judged from the answers by one fixed rule
(``quadas2``) and its applicability concerns asked as levels. Every other
framework is asked for a level per domain.
"""
from __future__ import annotations

from typing import Any

from kherad.agents.risk_bias import quadas2, rob2
from kherad.agents.risk_bias.tool import QUADAS, SIGNALLED, RiskBiasAssessment, RiskBiasFramework, RiskBiasItem
from kherad.infrastructure.llm import (
    OUTPUT_RULE,
    PROMPT_VERSION,
    TRUNCATED_NOTE,
    UNTRUSTED_RULE,
    LLMSettings,
    OpenAICompatibleClient,
    sanitize_untrusted,
)
from kherad.infrastructure.prompts import prompts

#: The text is in ``risk_bias.prompt.yaml`` beside this module; its version is recorded
#: beside the shared one, as the other phases' are.
PROMPTS = prompts("risk_bias")
RISK_BIAS_PROMPT_VERSION = PROMPTS.version
#: What an instrument with its own criteria adds, by ``RiskBiasFramework.criteria``: Cochrane RoB 1.0's rules and
#: the Handbook's criteria. Its version is recorded after the assessor's own on that instrument's assessments.
ROB1 = prompts("risk_bias_rob1")
#: QUADAS-2's rules, signalling questions and applicability judgements, for the instrument asked by them.
QUADAS2 = prompts("risk_bias_quadas2")
ROB1_PROMPT_VERSION = ROB1.version
CRITERIA = {"rob1": ROB1}


def _quote(value: Any) -> str | None:
    return str(value) if value not in (None, "", "null") else None


def _uncertainty(item: dict[str, Any]) -> str:
    uncertainty = str(item.get("uncertainty", "high")).lower()
    return uncertainty if uncertainty in {"low", "moderate", "high"} else "high"


def signalling(item: dict[str, Any], domain: str, variant: str = rob2.PARALLEL) -> dict[str, dict[str, Any]]:
    """Each of the domain's questions, its answer and the quote it rests on; unanswered is No information.

    The answers may come keyed by question number, or as a list of objects naming
    the question; both are read.
    """
    raw = item.get("answers")
    if isinstance(raw, list):
        raw = {str(entry.get("question")): entry for entry in raw if isinstance(entry, dict)}
    raw = raw if isinstance(raw, dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for number in rob2.questions(variant)[domain]:
        given = raw.get(number)
        given = given if isinstance(given, dict) else {"answer": given}
        out[number] = {"answer": rob2.answer(given.get("answer")), "quote": _quote(given.get("quote"))}
        if rob2.unreadable(given.get("answer")):   # kept, so the check can say what was given
            out[number]["unreadable"] = str(given.get("answer"))[:80]
    return out


def signalled_item(item: dict[str, Any], domain: str, variant: str = rob2.PARALLEL) -> RiskBiasItem:
    """One RoB 2 domain from the model's answers: the level is the algorithm's, never the model's."""
    if not item.get("answers"):
        return RiskBiasItem(domain, "unclear", None, item.get("location"), "The domain was not assessed.", "high",
                            None)
    answers = signalling(item, domain, variant)
    span = next((entry["quote"] for entry in answers.values() if entry["quote"]), None)
    return RiskBiasItem(domain, rob2.judge(domain, {n: e["answer"] for n, e in answers.items()}, variant), span,
                        item.get("location"), str(item.get("rationale", ""))[:1000], _uncertainty(item), span,
                        signalling=answers)


def answered(item: dict[str, Any], domain: str) -> dict[str, dict[str, Any]]:
    """Each of a QUADAS-2 domain's questions, its answer and the quote it rests on; unanswered is unclear."""
    raw = item.get("answers")
    if isinstance(raw, list):
        raw = {str(entry.get("question")): entry for entry in raw if isinstance(entry, dict)}
    raw = raw if isinstance(raw, dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for number in quadas2.QUESTIONS[domain]:
        given = raw.get(number)
        given = given if isinstance(given, dict) else {"answer": given}
        out[number] = {"answer": quadas2.answer(given.get("answer")), "quote": _quote(given.get("quote"))}
        if quadas2.unreadable(given.get("answer")):   # kept, so the check can say what was given
            out[number]["unreadable"] = str(given.get("answer"))[:80]
    return out


def answered_item(item: dict[str, Any], domain: str) -> RiskBiasItem:
    """One QUADAS-2 domain from the model's answers: the level is the rule's (``quadas2.judge``), never the model's."""
    if not item.get("answers"):
        return RiskBiasItem(domain, "unclear", None, item.get("location"), "The domain was not assessed.", "high",
                            None)
    answers = answered(item, domain)
    span = next((entry["quote"] for entry in answers.values() if entry["quote"]), None)
    return RiskBiasItem(domain, quadas2.judge(domain, {n: e["answer"] for n, e in answers.items()}), span,
                        item.get("location"), str(item.get("rationale", ""))[:1000], _uncertainty(item), span,
                        signalling=answers)


def levelled_item(item: dict[str, Any], domain: str,
                  levels: tuple[str, ...] = ("low", "some_concerns", "high", "unclear")) -> RiskBiasItem:
    """One domain of a framework asked for its level directly. Nothing quoted is unclear, unless it is high.

    A judgement with nothing quoted is the assessor's reading of a silence, and
    the guidance's answer to a silence is unclear; but a missing quote is never
    a reason to report less risk than the assessor found. A level outside the instrument's own (RoB 1.0 has
    no "some concerns") is unclear.
    """
    judgment = str(item.get("judgment", "unclear")).lower().replace(" ", "_")
    if judgment not in levels:
        judgment = "unclear"
    span = _quote(item.get("evidence_span"))
    if span is None and judgment != "high":
        judgment = "unclear"
    return RiskBiasItem(domain, judgment, span, item.get("location"), str(item.get("rationale", ""))[:1000],
                        "high" if span is None else _uncertainty(item), span)


#: Each RoB 2 variant's signalling questions, as the pieces that hold them, in the order its domains are asked.
#: A variant reuses the main tool's piece for a domain it leaves as it is.
QUESTION_PIECES = {
    rob2.PARALLEL: ("q_header", "q_randomization", "q_deviations", "q_missing_outcome", "q_measurement", "q_reporting"),
    rob2.CLUSTER: ("q_header_cluster", "q_randomization_cluster", "q_recruitment_cluster", "q_deviations_cluster",
                   "q_missing_outcome_cluster", "q_measurement_cluster", "q_reporting"),
    rob2.CROSSOVER: ("q_header_crossover", "q_randomization", "q_period_carryover_crossover", "q_deviations",
                     "q_deviations_crossover", "q_missing_outcome", "q_measurement", "q_reporting",
                     "q_reporting_crossover"),
}


def signalling_questions(variant: str, plan_rule: str) -> str:
    """The variant's signalling questions as the assessor reads them, with 5.1's rule for what it was given."""
    return "\n".join(PROMPTS.text(piece, plan_rule=plan_rule) if piece == "q_reporting" else PROMPTS.text(piece)
                     for piece in QUESTION_PIECES[variant])


class LLMRiskBiasAssessor:
    """Domain-level risk-of-bias assessment; callable as ``assessor(text, framework, report_id, digest)``.

    RoB 2 judges one result: given ``outcome`` (a declared outcome's name and
    definition) it assesses the result for that outcome, else the trial's
    primary outcome, and records which outcome and result it assessed.
    """

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.settings = settings
        self.client = client or OpenAICompatibleClient(settings)
        self.identity = settings.identity
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{RISK_BIAS_PROMPT_VERSION}"

    def _by_questions(self, text: str, framework: RiskBiasFramework, report_id: str, digest: str,
                      question: str | None) -> RiskBiasAssessment:
        """QUADAS-2: its signalling questions answered and its applicability judged against the review question."""
        document, truncated = sanitize_untrusted(text)
        system = "\n".join([PROMPTS.text("role", framework=framework.name, version=framework.version), UNTRUSTED_RULE,
                            QUADAS2.text("rules"), QUADAS2.text("schema"), OUTPUT_RULE])
        user = "\n".join([
            QUADAS2.text("questions"), QUADAS2.text("applicability"),
            QUADAS2.text("review_question", question=sanitize_untrusted(question)[0]) if question
            else QUADAS2.text("no_review_question"), "",
            "<untrusted_document>", document + ("\n" + TRUNCATED_NOTE if truncated else ""), "</untrusted_document>"])
        raw = self.client.complete_json(system, user)
        by_domain = {str(item.get("domain")): item for item in raw.get("domains", []) or [] if isinstance(item, dict)}
        concerns = {str(item.get("domain")): item for item in raw.get("applicability", []) or [] if isinstance(item, dict)}
        return RiskBiasAssessment(
            report_id, framework.name, framework.version,
            [answered_item(by_domain.get(domain) or {}, domain) for domain in quadas2.QUESTIONS], digest,
            model_version=f"{self.model_version}+{QUADAS2.version}", sources=[rob2.JOURNAL_ARTICLE], truncated=truncated,
            applicability=[levelled_item(concerns.get(domain) or {}, domain, quadas2.LEVELS)
                           for domain in quadas2.APPLICABILITY])

    def __call__(self, text: str, framework: RiskBiasFramework, report_id: str, digest: str,
                 outcome: tuple[str, str] | None = None, registry: str | None = None,
                 variant: str = rob2.PARALLEL, question: str | None = None) -> RiskBiasAssessment:
        if framework.questions == QUADAS:
            return self._by_questions(text, framework, report_id, digest, question)
        document, truncated = sanitize_untrusted(text)
        signalled = framework.name == SIGNALLED
        domains = list(rob2.questions(variant)) if signalled else list(framework.domains)
        target = (PROMPTS.text("target_outcome", outcome=outcome[0], definition=f" ({outcome[1]})" if outcome[1] else "")
                  if outcome else PROMPTS.text("target_primary"))
        system = "\n".join([
            PROMPTS.text("role", framework=framework.name, version=framework.version),
            UNTRUSTED_RULE,
            PROMPTS.text("signalling_rules", target=target, must_quote=rob2.must_quote_text(variant)) if signalled
            else CRITERIA[framework.criteria].text("rules") if framework.criteria else PROMPTS.text("rules"),
            PROMPTS.text("signalling_schema" if signalled else "schema"),
            OUTPUT_RULE,
        ])
        user = "\n".join([
            signalling_questions(variant, PROMPTS.text("plan_registry" if registry else "plan_report_only"))
            if signalled else PROMPTS.text("domains", domains=", ".join(framework.domains)),
            *([CRITERIA[framework.criteria].text("criteria")] if framework.criteria and not signalled else []), "",
            "<untrusted_document>", document + ("\n" + TRUNCATED_NOTE if truncated else ""), "</untrusted_document>",
            *([PROMPTS.text("registry_label"), "<untrusted_document>", sanitize_untrusted(registry)[0],
               "</untrusted_document>"] if registry else []),
        ])
        raw = self.client.complete_json(system, user)
        by_domain = {str(item.get("domain")): item for item in raw.get("domains", []) or [] if isinstance(item, dict)}
        # "Not reported" is an answer about a declared outcome the trial may not have; the trial's own
        # primary outcome is reported by definition, and taking the model's "false" there stored an
        # assessment with no domains that no reviewer was asked about.
        reported = not signalled or outcome is None or raw.get("reported") is not False
        items = ([signalled_item(by_domain.get(domain) or {}, domain, variant) if signalled
                  else levelled_item(by_domain.get(domain) or {}, domain, framework.levels) for domain in domains]
                 if reported else [])
        return RiskBiasAssessment(report_id, framework.name, framework.version, items, digest,
                                  model_version=self.model_version + (f"+{CRITERIA[framework.criteria].version}"
                                                                      if framework.criteria else ""),
                                  outcome=_quote(raw.get("outcome")) if signalled else None,
                                  result=_quote(raw.get("result")) if signalled else None,
                                  reported=reported, review_outcome=outcome[0] if outcome else None,
                                  sources=[rob2.JOURNAL_ARTICLE, *([rob2.TRIAL_REGISTRY] if registry else [])],
                                  truncated=truncated, variant=variant if signalled else None)
