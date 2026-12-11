"""QUADAS-2: a domain's risk of bias from the answers to its signalling questions.

QUADAS-2 (Whiting PF, Rutjes AWS, Westwood ME, et al. *QUADAS-2: a revised tool
for the quality assessment of diagnostic accuracy studies*. Ann Intern Med
2011;155(8):529-536) judges a diagnostic accuracy study on four domains --
patient selection, index test, reference standard, flow and timing -- each by
signalling questions answered yes, no or unclear, and judges concerns about
applicability on the first three, against the review question.

The tool gives no algorithm for a domain's level. It says that a domain whose
questions are all answered "yes" may be judged low, that any "no" flags the
potential for bias, and that review authors fix their own rule beforehand. The
rule fixed here is the tool's own reading taken to its end, so that it is the
same for every study and can be stated in a methods section:

* every question "yes": low;
* any question "no": high;
* otherwise: unclear.

A reviewer who adjudicates may overrule it, as with every instrument. The model
answers the questions, quoting what each answer rests on, and the level is
derived here; applicability is asked as a level, since the tool gives it no
questions. What the model is told is in ``risk_bias_quadas2.prompt.yaml``.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from kherad.domain.grounding import is_grounded
from kherad.domain.risk_judgement import severity

YES, NO, UNCLEAR, NOT_APPLICABLE = "yes", "no", "unclear", "na"
ANSWERS = (YES, NO, UNCLEAR, NOT_APPLICABLE)
LOW, HIGH = "low", "high"
LEVELS = (LOW, HIGH, UNCLEAR)

#: Each risk-of-bias domain's signalling questions, by the tool's numbering.
QUESTIONS: dict[str, tuple[str, ...]] = {
    "patient_selection": ("1.1", "1.2", "1.3"),
    "index_test": ("2.1", "2.2"),
    "reference_standard": ("3.1", "3.2"),
    "flow_timing": ("4.1", "4.2", "4.3", "4.4"),
}
#: Questions with a condition: "if a threshold was used, was it pre-specified?" has no answer where none was.
CONDITIONAL = frozenset({"2.2"})
#: The three domains the tool also judges for concerns about applicability, as they are stored.
APPLICABILITY = ("applicability_patient_selection", "applicability_index_test", "applicability_reference_standard")

_SPELLED = {"y": YES, "yes": YES, "n": NO, "no": NO, "u": UNCLEAR, "unclear": UNCLEAR, "ni": UNCLEAR,
            "no information": UNCLEAR, "na": NOT_APPLICABLE, "n/a": NOT_APPLICABLE, "not applicable": NOT_APPLICABLE}


def _read(value: object) -> str | None:
    return _SPELLED.get(str(value).strip().lower()) if value is not None else None


def answer(value: object) -> str:
    """One answer as the tool spells it; anything else, or none, is unclear."""
    return _read(value) or UNCLEAR


def unreadable(value: object) -> bool:
    """Whether something was given that is not one of the tool's answers."""
    return value not in (None, "") and _read(value) is None


def judge(domain: str, answers: Mapping[str, object]) -> str:
    """The domain's risk of bias: low when every question is yes, high when any is no, else unclear.

    A conditional question answered not applicable is left out; not applicable
    to any other question is no answer, and is read as unclear.
    """
    given = []
    for number in QUESTIONS[domain]:
        value = answer(answers.get(number))
        if value == NOT_APPLICABLE:
            if number in CONDITIONAL:
                continue
            value = UNCLEAR
        given.append(value)
    if NO in given:
        return HIGH
    return LOW if given and all(value == YES for value in given) else UNCLEAR


def judge_checked(domain: str, answers: Mapping[str, object], unsupported: set[str]) -> str:
    """The worse of the level as answered and the level with each unsupported answer read as unclear.

    A check may raise a level and never lower it: a "no" whose quote missed by a
    comma is still a "no", and a "yes" with nothing behind it is not a "yes".
    """
    doubted = {number: UNCLEAR if number in unsupported else value for number, value in answers.items()}
    return max(judge(domain, answers), judge(domain, doubted), key=severity)


def needs_quote(value: object) -> bool:
    """A "yes" says what the study did, so the report must say it."""
    return answer(value) == YES


def _answer_check(number: str, given: dict[str, Any], text: str) -> str | None:
    """Why one answer is not borne out, or ``None`` when it is."""
    if given.get("unreadable"):
        return f"the answer {given['unreadable']!r} is not one of yes, no, unclear"
    if given.get("answer") == NOT_APPLICABLE and number not in CONDITIONAL:
        return "answered not applicable, but the question is asked of every study"
    quote = given.get("quote")
    if quote is not None:
        return None if is_grounded(quote, text) else "quote not found in the report"
    return "a yes not quoted" if needs_quote(given.get("answer")) else None


def checked_answers(entry: dict[str, Any], text: str, label: str, ungrounded: list[str]) -> dict[str, Any]:
    """A QUADAS-2 domain with each answer checked against the paper, and its level judged on what stands.

    An answer is unsupported when its quote is not in the paper, or when it is a
    "yes" given with no quote. It is kept as given and marked, the domain is
    judged by :func:`judge_checked`, and it is left uncertain, so a reviewer who
    is to adjudicate is asked.
    """
    answers = {number: dict(given) for number, given in entry["signalling"].items()}
    unsupported: set[str] = set()
    for number, given in answers.items():
        check = _answer_check(number, given, text)
        given["verified"] = check is None
        if check:
            given["check"] = check
            ungrounded.append(f"{label} {number} ({check})")
            unsupported.add(number)
    span = next((given["quote"] for given in answers.values() if given.get("quote") and given["verified"]), None)
    judgment = judge_checked(entry["domain"], {n: g["answer"] for n, g in answers.items()}, unsupported)
    return {**entry, "signalling": answers, "evidence_span": span, "reported_information": span,
            "judgment": judgment, "verification": {"valid": not unsupported},
            "uncertainty": "unverified evidence" if unsupported else entry.get("uncertainty")}
