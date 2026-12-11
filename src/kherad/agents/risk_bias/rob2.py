"""RoB 2's judgement algorithms: a domain's level from the answers to its signalling questions.

RoB 2 is not five impressions. Each domain is a set of signalling questions,
each answered Yes, Probably yes, Probably no, No or No information, and the
published algorithm maps the answers to low, some concerns or high (Higgins JPT,
Savovic J, Page MJ, Sterne JAC. *Revised Cochrane risk-of-bias tool for
randomized trials (RoB 2)*, full guidance, 22 August 2019; Sterne et al. BMJ
2019;366:l4898). An assessor asked only for a level, with nothing but the
domain's name, judged 91 of 150 MedSR-Bench domains "some concerns" or
"unclear" where the Cochrane authors judged 21 so: it called a trial with a
random sequence and sealed opaque envelopes "some concerns" for not naming a
block size, and 188 of 198 followed "some concerns" for using last observation
carried forward. The algorithm says low to both.

So the model answers the questions, quoting what each answer rests on, and the
level is derived here, as eligibility is derived from criteria. The mapping is
mechanical and has one right answer, so it is code, not a prompt.

The questions are those for the effect of assignment to the intervention. What
the model is told about each is in ``risk_bias.prompt.yaml``; the ids are here.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

YES, PROBABLY_YES, PROBABLY_NO, NO, NO_INFORMATION, NOT_APPLICABLE = "Y", "PY", "PN", "N", "NI", "NA"
ANSWERS = (YES, PROBABLY_YES, PROBABLY_NO, NO, NO_INFORMATION, NOT_APPLICABLE)
LOW, SOME_CONCERNS, HIGH = "low", "some_concerns", "high"

#: Each domain's signalling questions, by their numbers in the guidance.
QUESTIONS: dict[str, tuple[str, ...]] = {
    "randomization": ("1.1", "1.2", "1.3"),
    "deviations": ("2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "2.7"),
    "missing_outcome": ("3.1", "3.2", "3.3", "3.4"),
    "measurement": ("4.1", "4.2", "4.3", "4.4", "4.5"),
    "reporting": ("5.1", "5.2", "5.3"),
}

_SPELLED = {"yes": YES, "probably yes": PROBABLY_YES, "probably_yes": PROBABLY_YES, "probably no": PROBABLY_NO,
            "probably_no": PROBABLY_NO, "no": NO, "no information": NO_INFORMATION,
            "no_information": NO_INFORMATION, "not applicable": NOT_APPLICABLE, "not_applicable": NOT_APPLICABLE,
            "n/a": NOT_APPLICABLE}


def _read(value: object) -> str | None:
    """The answer a value gives, or ``None`` where it gives none the guidance has.

    "Yes.", "PY (probably yes)" and "probably_no" are read; a boolean is not,
    since whether True means the favourable answer depends on the question.
    """
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    head = re.split(r"[\s(]", text, maxsplit=1)[0].strip(" .,;:").upper()
    if head in ANSWERS:
        return head
    return _SPELLED.get(text.strip(" .,;:").lower())


def answer(value: object) -> str:
    """An answer in the guidance's abbreviation; anything unreadable is No information."""
    return _read(value) or NO_INFORMATION


def unreadable(value: object) -> bool:
    """Something was answered, and it is not an answer: worth saying, since it is read as No information."""
    return value not in (None, "") and _read(value) is None


def _yes(value: str) -> bool:
    return value in (YES, PROBABLY_YES)


def _no(value: str) -> bool:
    return value in (NO, PROBABLY_NO)


def randomization(a: Mapping[str, str]) -> str:
    """Domain 1. Concealment decides; a random sequence or a baseline problem moves it a step."""
    if _no(a["1.2"]):
        return HIGH
    if a["1.2"] != YES and a["1.2"] != PROBABLY_YES:  # no information on concealment
        return HIGH if _yes(a["1.3"]) else SOME_CONCERNS
    if _yes(a["1.3"]) or _no(a["1.1"]):
        return SOME_CONCERNS
    return LOW


def deviations(a: Mapping[str, str]) -> str:
    """Domain 2, effect of assignment: the deviations part and the analysis part; the worse stands."""
    if _no(a["2.1"]) and _no(a["2.2"]) or _no(a["2.3"]):
        conduct = LOW
    elif not _yes(a["2.3"]) or _no(a["2.4"]) or _yes(a["2.5"]):
        conduct = SOME_CONCERNS
    else:
        conduct = HIGH
    if _yes(a["2.6"]):
        analysis = LOW
    elif _no(a["2.7"]):
        analysis = SOME_CONCERNS
    else:
        analysis = HIGH
    return worst(conduct, analysis)


def missing_outcome(a: Mapping[str, str]) -> str:
    """Domain 3. Nearly complete data, or evidence the result is not biased by what is missing, is low."""
    if _yes(a["3.1"]) or _yes(a["3.2"]) or _no(a["3.3"]):
        return LOW
    return SOME_CONCERNS if _no(a["3.4"]) else HIGH


def measurement(a: Mapping[str, str]) -> str:
    """Domain 4. An inappropriate or unequal measure is high; otherwise blinding and its influence decide."""
    if _yes(a["4.1"]) or _yes(a["4.2"]):
        return HIGH
    clean = LOW if _no(a["4.2"]) else SOME_CONCERNS
    if _no(a["4.3"]) or _no(a["4.4"]):
        return clean
    return SOME_CONCERNS if _no(a["4.5"]) else HIGH


def reporting(a: Mapping[str, str]) -> str:
    """Domain 5. A result picked from several is high; one plainly pre-specified is low."""
    if _yes(a["5.2"]) or _yes(a["5.3"]):
        return HIGH
    if _no(a["5.2"]) and _no(a["5.3"]) and _yes(a["5.1"]):
        return LOW
    return SOME_CONCERNS


ALGORITHMS = {"randomization": randomization, "deviations": deviations, "missing_outcome": missing_outcome,
              "measurement": measurement, "reporting": reporting}
_ORDER = (LOW, SOME_CONCERNS, HIGH)


# ---------------------------------------------------------------- the variants
# RoB 2's main tool is for individually randomized parallel-group trials. Its
# variants for cluster-randomized trials (Eldridge S, Campbell MK, Campbell MJ,
# et al. RoB 2 CRT, 18 March 2021) and crossover trials (Higgins JPT, Li T,
# Sterne JAC, eds. RoB 2 for crossover trials, preliminary version, 18 March
# 2021) add a domain each and change some questions; the algorithms below are
# their cribsheets' flowcharts. Where a variant leaves a domain as it is, the
# main tool's function is used.
PARALLEL, CLUSTER, CROSSOVER = "parallel", "cluster", "crossover"


def randomization_cluster(a: Mapping[str, str]) -> str:
    """Domain 1a: the main tool's algorithm, on the questions about clusters."""
    return randomization({"1.1": a["1a.1"], "1.2": a["1a.2"], "1.3": a["1a.3"]})


def recruitment(a: Mapping[str, str]) -> str:
    """Domain 1b. Everyone identified before randomization is low; a selection the allocation shaped is high."""
    if _yes(a["1b.1"]):
        return LOW
    if _yes(a["1b.2"]):
        return HIGH
    if _no(a["1b.2"]):
        return SOME_CONCERNS if _yes(a["1b.3"]) else LOW
    return HIGH if _yes(a["1b.3"]) else SOME_CONCERNS


def _after_awareness(a: Mapping[str, str]) -> str:
    """Domain 2, part 1 from 2.3 on: the deviations that arose from the trial context."""
    if _no(a["2.3"]):
        return LOW
    if not _yes(a["2.3"]) or _no(a["2.4"]) or _yes(a["2.5"]):
        return SOME_CONCERNS
    return HIGH


def _analysis(a: Mapping[str, str]) -> str:
    """Domain 2, part 2: was the effect of assignment estimated by an appropriate analysis."""
    if _yes(a["2.6"]):
        return LOW
    return SOME_CONCERNS if _no(a["2.7"]) else HIGH


def deviations_cluster(a: Mapping[str, str]) -> str:
    """Domain 2 for clusters: participants who do not know they are in a trial cannot cause its deviations."""
    unaware = _no(a["2.2"]) and (_no(a["2.1a"]) or _no(a["2.1b"]))
    return worst(LOW if unaware else _after_awareness(a), _analysis(a))


def missing_outcome_cluster(a: Mapping[str, str]) -> str:
    """Domain 3 for clusters: complete for every cluster and nearly every participant, else the main tool's path."""
    if _yes(a["3.1a"]) and _yes(a["3.1b"]):
        return LOW
    return missing_outcome({"3.1": NO, "3.2": a["3.2"], "3.3": a["3.3"], "3.4": a["3.4"]})


def measurement_cluster(a: Mapping[str, str]) -> str:
    """Domain 4 for clusters: assessors who do not know a trial is under way are as good as blinded."""
    if _yes(a["4.1"]) or _yes(a["4.2"]):
        return HIGH
    clean = LOW if _no(a["4.2"]) else SOME_CONCERNS
    if _no(a["4.3a"]) or _no(a["4.3b"]) or _no(a["4.4"]):
        return clean
    return SOME_CONCERNS if _no(a["4.5"]) else HIGH


def period_carryover(a: Mapping[str, str]) -> str:
    """Domain S. Carryover not gone is high; periods unbalanced and unmodelled are some concerns."""
    if _no(a["S.3"]):
        return HIGH
    if not _yes(a["S.3"]):
        return SOME_CONCERNS
    return LOW if _yes(a["S.1"]) or _yes(a["S.2"]) else SOME_CONCERNS


def reporting_crossover(a: Mapping[str, str]) -> str:
    """Domain 5 for crossover trials: a result kept to the first period for carryover is one more selection."""
    chosen = (a["5.2"], a["5.3"], a["5.4"])
    if any(_yes(x) for x in chosen):
        return HIGH
    if all(_no(x) for x in chosen) and _yes(a["5.1"]):
        return LOW
    return SOME_CONCERNS


#: Each variant's domains, in order, with their questions and algorithms.
VARIANTS: dict[str, dict[str, tuple[tuple[str, ...], Any]]] = {
    PARALLEL: {domain: (QUESTIONS[domain], ALGORITHMS[domain]) for domain in QUESTIONS},
    CLUSTER: {
        "randomization": (("1a.1", "1a.2", "1a.3"), randomization_cluster),
        "recruitment": (("1b.1", "1b.2", "1b.3"), recruitment),
        "deviations": (("2.1a", "2.1b", "2.2", "2.3", "2.4", "2.5", "2.6", "2.7"), deviations_cluster),
        "missing_outcome": (("3.1a", "3.1b", "3.2", "3.3", "3.4"), missing_outcome_cluster),
        "measurement": (("4.1", "4.2", "4.3a", "4.3b", "4.4", "4.5"), measurement_cluster),
        "reporting": (QUESTIONS["reporting"], reporting),
    },
    CROSSOVER: {
        "randomization": (QUESTIONS["randomization"], randomization),
        "period_carryover": (("S.1", "S.2", "S.3"), period_carryover),
        "deviations": (QUESTIONS["deviations"], deviations),
        "missing_outcome": (QUESTIONS["missing_outcome"], missing_outcome),
        "measurement": (QUESTIONS["measurement"], measurement),
        "reporting": (("5.1", "5.2", "5.3", "5.4"), reporting_crossover),
    },
}
_CLUSTER = re.compile(r"(?<![a-z0-9])(?:cluster|stepped[\s-]?wedge)", re.I)
_CROSSOVER = re.compile(r"(?<![a-z0-9])cross[\s-]?over(?![a-z0-9])", re.I)


_Y, _N = (YES, PROBABLY_YES), (NO, PROBABLY_NO)
_Y_NI, _N_NI = (*_Y, NO_INFORMATION), (*_N, NO_INFORMATION)
#: When each conditional question is asked, from its own "If ..." clause: any (or all) of the earlier
#: questions answered one of these ways. A question not listed is always asked.
_PARALLEL_CONDITIONS: dict[str, tuple[str, tuple[tuple[str, tuple[str, ...]], ...]]] = {
    "2.3": ("any", (("2.1", _Y_NI), ("2.2", _Y_NI))), "2.4": ("any", (("2.3", _Y),)),
    "2.5": ("any", (("2.4", _Y_NI),)), "2.7": ("any", (("2.6", _N_NI),)), "3.2": ("any", (("3.1", _N_NI),)),
    "3.3": ("any", (("3.2", _N),)), "3.4": ("any", (("3.3", _Y_NI),)),
    "4.3": ("all", (("4.1", _N_NI), ("4.2", _N_NI))), "4.4": ("any", (("4.3", _Y_NI),)),
    "4.5": ("any", (("4.4", _Y_NI),)),
}
CONDITIONS = {
    PARALLEL: _PARALLEL_CONDITIONS,
    CLUSTER: {**{n: c for n, c in _PARALLEL_CONDITIONS.items() if n not in {"2.3", "3.2", "4.3", "4.4"}},
              "1b.2": ("any", (("1b.1", _N_NI),)), "2.1b": ("any", (("2.1a", _Y_NI),)),
              "2.3": ("any", (("2.1b", _Y_NI), ("2.2", _Y_NI))), "3.2": ("any", (("3.1a", _N_NI), ("3.1b", _N_NI))),
              "4.3a": ("all", (("4.1", _N_NI), ("4.2", _N_NI))), "4.3b": ("any", (("4.3a", _Y_NI),)),
              "4.4": ("any", (("4.3b", _Y_NI),))},
    CROSSOVER: {**_PARALLEL_CONDITIONS, "S.2": ("any", (("S.1", _N_NI),))},
}


def misplaced_na(answers: Mapping[str, object], variant: str = PARALLEL) -> set[str]:
    """The questions answered NA although they are to be answered: always asked, or their condition met.

    The algorithm reads NA as No information, so the level is the same; what
    is lost is the answer the question was owed, and that is worth a reviewer's
    look rather than passing as a skip the guidance allows.
    """
    read = {number: answer(value) for number, value in answers.items()}
    misplaced = set()
    for number, value in read.items():
        if value != NOT_APPLICABLE:
            continue
        rule = CONDITIONS[variant].get(number)
        if rule is None:
            misplaced.add(number)
            continue
        mode, needs = rule
        met = [read.get(earlier, NO_INFORMATION) in accepted for earlier, accepted in needs]
        if any(met) if mode == "any" else all(met):
            misplaced.add(number)
    return misplaced


def variant_for(design: str | None) -> str:
    """Which RoB 2 a randomized design is assessed with: cluster, crossover, else the main tool.

    A cluster crossover trial is read as cluster-randomized: neither variant is
    written for it, and how individuals came to be in the clusters is the bias
    the cluster variant exists to ask about.
    """
    text = design or ""
    return CLUSTER if _CLUSTER.search(text) else CROSSOVER if _CROSSOVER.search(text) else PARALLEL


def questions(variant: str = PARALLEL) -> dict[str, tuple[str, ...]]:
    """The variant's signalling questions, by domain."""
    return {domain: asked for domain, (asked, _) in VARIANTS[variant].items()}


def worst(*levels: str) -> str:
    return max(levels, key=_ORDER.index)


def judge(domain: str, answers: Mapping[str, object], variant: str = PARALLEL) -> str:
    """The domain's level from its answers, by the variant's algorithm. A question not answered is No information."""
    asked, algorithm = VARIANTS[variant][domain]
    return algorithm({number: answer(answers.get(number)) for number in asked})


#: The favourable answers that assert something the report must say: a random
#: sequence, concealment, blinding of participants, carers and assessors, an
#: intention-to-treat analysis, near-complete outcome data, a pre-specified
#: plan. Given without a quote, such an answer is the assessor's assumption,
#: and the guidance's answer to a report that says nothing is No information.
MUST_QUOTE: dict[str, tuple[str, ...]] = {
    "1.1": (YES, PROBABLY_YES), "1.2": (YES, PROBABLY_YES), "2.1": (NO, PROBABLY_NO), "2.2": (NO, PROBABLY_NO),
    "2.6": (YES, PROBABLY_YES), "3.1": (YES, PROBABLY_YES), "4.3": (NO, PROBABLY_NO), "5.1": (YES, PROBABLY_YES),
    # The variants' own: clusters randomized and concealed, everyone identified
    # before it, participants unaware of a trial, data for every cluster,
    # assessors unaware of a trial; sequences balanced, periods modelled,
    # carryover gone.
    "1a.1": (YES, PROBABLY_YES), "1a.2": (YES, PROBABLY_YES), "1b.1": (YES, PROBABLY_YES),
    "2.1a": (NO, PROBABLY_NO), "2.1b": (NO, PROBABLY_NO), "3.1a": (YES, PROBABLY_YES), "3.1b": (YES, PROBABLY_YES),
    "4.3a": (NO, PROBABLY_NO), "4.3b": (NO, PROBABLY_NO),
    "S.1": (YES, PROBABLY_YES), "S.2": (YES, PROBABLY_YES), "S.3": (YES, PROBABLY_YES),
}


#: The sources an assessment can read, by the names the guidance's preliminary
#: considerations give them. Only the report is supplied today: retrieval finds a
#: trial's registration number but does not fetch its record or protocol.
JOURNAL_ARTICLE, ANALYSIS_PLAN = "journal article", "trial protocol or statistical analysis plan"
TRIAL_REGISTRY = "trial registry record"
#: Answers that cannot be given from the report alone. 5.1 asks whether the
#: result was analysed as a plan finalised beforehand said; whether the reported
#: outcomes and analyses match the plan can only be seen with the plan. A report
#: that cites a protocol or registration does not show it, and the Handbook's
#: answer when the intentions are not available is insufficient information.
#: Any one of the sources listed for a question will do: a registry record says
#: what was to be measured, and when it said so.
NEEDS_SOURCE: dict[str, tuple[str, ...]] = {"5.1": (ANALYSIS_PLAN, TRIAL_REGISTRY)}


def needs_quote(number: str, value: object) -> bool:
    """Whether this answer to this question asserts what the report must be quoted as saying."""
    return answer(value) in MUST_QUOTE.get(number, ())


def must_quote_text(variant: str = PARALLEL) -> str:
    """The rule as the assessor is told it, from :data:`MUST_QUOTE`, for the questions the variant asks."""
    asked = {number for numbers in questions(variant).values() for number in numbers}
    by_answer: dict[tuple[str, ...], list[str]] = {}
    for number, answers in MUST_QUOTE.items():
        if number in asked:
            by_answer.setdefault(answers, []).append(number)
    return " and ".join(f"{'/'.join(answers)} to {', '.join(numbers)}" for answers, numbers in by_answer.items())


def judge_checked(domain: str, answers: Mapping[str, object], unsupported: set[str], variant: str = PARALLEL) -> str:
    """The domain's level when some answers are not borne out by the report.

    The worse of two readings: the answers as given, and the unsupported ones
    read as No information. Reading them as No information alone is not safe:
    on a question whose unfavourable answer is Yes (4.1, an inappropriate
    measure), No information is the *better* answer, so a correct finding of
    bias whose quote missed by a comma came out low. The worse of the two can
    only raise the level the assessor's answers give, never lower it.
    """
    as_given = judge(domain, answers, variant)
    if not unsupported:
        return as_given
    as_silence = judge(domain, {n: (NO_INFORMATION if n in unsupported else v) for n, v in answers.items()}, variant)
    return worst(as_given, as_silence)
