"""Checking that a written paragraph states its facts, all of them, and no number of its own.

The rules a draft must pass before anyone reads it, each mechanical. A writer
names a fact as ``[[f1]]`` and a study as ``[[s1]]``; the number and the
citation are put in by the code. So a draft is refused when it names something
the paragraph does not have, types a number itself, opens a sentence with a
number or a citation, leaves out a fact or a study the code's paragraph
states, or drops one of the code's own words for a stage of selection or a
statistic. Whether the words around the numbers say
more than the facts do is not a rule: a reviewing model reads for that.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from kherad.agents.reporting.paragraphs import HANDLE, Paragraph

#: The most sentences one paragraph may be.
MAX_SENTENCES = 12
#: Numbers that are a sentence's own words and not a finding: the confidence level, the figure it points at.
OWN_WORDS = ("95%", "Figure 1")
#: A quantity spelled out is still a quantity the writer typed.
NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand|"
    r"dozen|half|twice|double|triple)\b", re.I)
#: The code's words for a stage of study selection, for being counted and for a statistic (the "summary" is its
#: name for a pooled estimate), each with the forms of
#: it a draft may use. Where the code's paragraph uses one, a draft that has none of its forms has replaced it:
#: "tallied" or "included with" for "counted", "typical" for "median". An interval and heterogeneity are not here:
#: "CI" and a statistic's symbol are how an article writes them.
KEPT_TERMS = {
    "identified": r"identif\w+", "screened": r"screen\w*", "sought": r"sought|seek\w*", "retrieved": r"retriev\w+",
    "assessed": r"assess\w*", "excluded": r"exclu\w+", "included": r"inclu\w+", "counted": r"count(?:ed|s|ing)?",
    "median": r"medians?", "interquartile range": r"interquartile ranges?", "range": r"ranges?|ranged|ranging",
    "summary": r"summary",
}
_KEPT = {term: re.compile(rf"\b(?:{forms})\b", re.I) for term, forms in KEPT_TERMS.items()}
_TYPED = re.compile(r"\S*\d\S*")
_BRACKETS = re.compile(r"\[\[[^\]]*\]?\]?|\]\]")


@dataclass(frozen=True)
class Problem:
    """One thing wrong with a draft: which rule, which sentence (counted from one), and what was found."""

    kind: str
    sentence: int | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def sentences_of(raw: Any) -> list[str] | None:
    """A model's answer as sentences, or ``None`` when it is not a short list of non-empty strings."""
    items = raw.get("sentences") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not 0 < len(items) <= MAX_SENTENCES:
        return None
    texts = [item.get("text") if isinstance(item, dict) else item for item in items]
    if not all(isinstance(text, str) and text.strip() for text in texts):
        return None
    return [" ".join(text.split()) for text in texts]


def check(sentences: list[str] | None, paragraph: Paragraph) -> list[Problem]:
    """What is wrong with a draft; nothing when every fact and study is stated and no number is typed."""
    if sentences is None:
        return [Problem("not_sentences")]
    facts, studies = paragraph.fact_handles, paragraph.study_handles
    problems, named = [], set()
    for number, sentence in enumerate(sentences, 1):
        for handle in HANDLE.findall(sentence):
            if handle in facts or handle in studies:
                named.add(handle)
            else:
                problems.append(Problem("unknown_handle", number, f"[[{handle}]]"))
        rest = HANDLE.sub(" ", sentence)
        for broken in _BRACKETS.findall(rest):
            problems.append(Problem("unknown_handle", number, broken))
        for words in (*OWN_WORDS, *paragraph.terms):
            rest = rest.replace(words, " ")
        for typed in _TYPED.findall(_BRACKETS.sub(" ", rest)) + NUMBER_WORDS.findall(rest):
            problems.append(Problem("typed_number", number, typed))
        if HANDLE.match(sentence):   # a sentence that would open with a number or a citation
            problems.append(Problem("opens_with_handle", number))
    problems += [Problem("fact_missing", None, f"[[{handle}]]") for handle in facts if handle not in named]
    problems += [Problem("study_missing", None, f"[[{handle}]]") for handle in studies if handle not in named]
    reads = " ".join(paragraph.filled(sentence) for sentence in sentences)
    problems += [Problem("term_missing", None, term) for term, forms in _KEPT.items()
                 if forms.search(paragraph.reference) and not forms.search(reads)]
    return problems
