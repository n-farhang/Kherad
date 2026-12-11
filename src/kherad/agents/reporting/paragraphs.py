"""The paragraphs of the results that agents may write, and where each one is put.

A paragraph is what the code's narrative states at one place: its facts, the
studies it cites and the code's own wording. A writer is given exactly that and
refers to a fact as ``[[f1]]`` and to a study as ``[[s1]]``; it never types a
number or a citation, and what the reader sees in their place is the ledger's
text and the report's own numbered reference.

`Paragraphs` is handed to the narrative. At each writable place it records the
paragraph, and puts the agents' text there only where one is stored, was
accepted, and was written from the facts the paragraph has now: a review whose
records moved on reads the code's paragraph until the agents write it again.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from kherad.domain.report_facts import Fact

Run = dict[str, str]

#: A fact or a study as a writer names it.
HANDLE = re.compile(r"\[\[([fs]\d+)\]\]")
#: A paragraph the agents wrote and every check passed; anything else is the code's.
ACCEPTED = "agents"


@dataclass(frozen=True)
class Paragraph:
    """One writable place in the results: what may be stated there, and how the code states it."""

    key: str
    section: str
    facts: tuple[Fact, ...]
    #: ``(study, label)`` for each study the code's paragraph cites, in its order.
    studies: tuple[tuple[str, str], ...]
    reference: str
    #: Names the paragraph uses that a writer types as they are, though one may hold a digit: an instrument's.
    terms: tuple[str, ...] = ()

    @property
    def fact_handles(self) -> dict[str, Fact]:
        return {f"f{index}": fact for index, fact in enumerate(self.facts, 1)}

    @property
    def study_handles(self) -> dict[str, str]:
        return {f"s{index}": study for index, (study, _label) in enumerate(self.studies, 1)}

    @property
    def fingerprint(self) -> str:
        """What the paragraph was written from: it changes when a fact, its printed value or a cited study does."""
        stated = [[fact.id, fact.text] for fact in self.facts] + [study for study, _label in self.studies]
        return hashlib.sha256(json.dumps(stated, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def filled(self, sentence: str) -> str:
        """A sentence as it reads, each handle replaced by the value or the study's label; an unknown one is left."""
        facts, labels = self.fact_handles, dict(zip(self.study_handles, (label for _study, label in self.studies)))

        def said(match: re.Match[str]) -> str:
            handle = match.group(1)
            return facts[handle].text if handle in facts else labels.get(handle, match.group(0))

        return HANDLE.sub(said, sentence)


def standing(written: Any) -> dict[str, Any]:
    """The stored paragraphs that count: one withdrawn by a reset of the phase is as if never written."""
    return {key: stored for key, stored in (written if isinstance(written, Mapping) else {}).items()
            if isinstance(stored, dict) and not stored.get("withdrawn")}


def stands(stored: Any, paragraph: Paragraph) -> bool:
    """Whether a stored paragraph is the agents', accepted, and written from the facts the paragraph has now."""
    return (isinstance(stored, dict) and stored.get("status") == ACCEPTED
            and stored.get("fingerprint") == paragraph.fingerprint and bool(stored.get("sentences")))


def rendered(sentences: Sequence[str], paragraph: Paragraph, cite: Callable[[str], list[Run]]) -> list[Run] | None:
    """The agents' sentences as runs: each fact its ledger text, each study the report's citation of it.

    ``None`` when a handle names nothing, which a stored paragraph that passed its checks cannot do.
    """
    facts, studies = paragraph.fact_handles, paragraph.study_handles
    runs: list[Run] = []
    for index, sentence in enumerate(sentences):
        parts = HANDLE.split(("" if index == 0 else " ") + str(sentence).strip())
        for position, part in enumerate(parts):
            if position % 2 == 0:
                runs.extend([{"text": part}] if part else [])
            elif part in facts:
                runs.append({"text": facts[part].text})
            elif part in studies:
                runs.extend(cite(studies[part]))
            else:
                return None
    return runs


def found(problem: Mapping[str, Any], paragraph: Paragraph) -> str:
    """One thing found in a draft, as the page says it to a person."""
    kind, where, detail = problem.get("kind"), f"sentence {problem.get('sentence')}", str(problem.get("detail") or "")
    handle = detail.strip("[]")
    if kind == "typed_number":
        return f"{where} typed {detail} itself instead of naming its fact"
    if kind == "unknown_handle":
        return f"{where} named {detail}, which this paragraph has no fact or study for"
    if kind == "opens_with_handle":
        return f"{where} opened with a number or a citation"
    if kind == "fact_missing":
        fact = paragraph.fact_handles.get(handle)
        return "left out: " + (f"{fact.id} ({fact.text})" if fact else detail)
    if kind == "study_missing":
        return "not cited: " + dict(zip(paragraph.study_handles, (label for _s, label in paragraph.studies))).get(handle, detail)
    if kind == "term_missing":
        return f"replaced the software's word \"{detail}\" with another"
    if kind == "reviewer":
        return f"reviewing model, {where}: {detail}"
    if kind == "not_reviewed":
        return f"reviewing model gave no verdict on {where}"
    return "the answer was not sentences in the form asked for"


def writing_record(paragraph: Paragraph, stored: Any) -> dict[str, Any]:
    """How one writable paragraph came to read as it does, for the page: whose text, and every draft with what was found.

    ``state`` is ``agents`` (their text stands), ``code`` (they wrote, it did not
    pass, the code's stands), ``stale`` (written from facts that have since
    changed) or ``unwritten``.
    """
    record: dict[str, Any] = {"key": paragraph.key, "state": "unwritten"}
    if not isinstance(stored, dict):
        return record
    if stored.get("fingerprint") != paragraph.fingerprint:
        return {**record, "state": "stale"}
    rounds = [r for r in stored.get("rounds") or [] if isinstance(r, dict)]
    return {
        **record, "state": ACCEPTED if stands(stored, paragraph) else "code",
        "reason": None if stands(stored, paragraph) else stored.get("reason"),
        "writer": stored.get("writer"), "reviewer": stored.get("reviewer"),
        "independent_review": bool(stored.get("independent_review")),
        "drafts": [{"text": " ".join(paragraph.filled(str(s)) for s in r.get("sentences") or []),
                    "found": [found(p, paragraph) for p in r.get("problems") or [] if isinstance(p, dict)]}
                   for r in rounds],
    }


class Paragraphs:
    """The writable paragraphs of one narrative, and the stored ones that stand in them."""

    def __init__(self, written: Mapping[str, Any] | None = None) -> None:
        self.written = standing(written)
        #: Every writable paragraph, in the order the narrative reaches it.
        self.plan: list[Paragraph] = []
        #: The keys of the paragraphs whose text is the agents'.
        self.used: list[str] = []
        #: Each placed paragraph's runs with how it came to read so, for the page to mark it.
        self.placed: list[tuple[list[Run], dict[str, Any]]] = []

    def place(self, paragraph: Paragraph, baseline: list[Run], cite: Callable[[str], list[Run]]) -> list[Run]:
        """The runs to print for a paragraph: the agents' where theirs stands, else the code's."""
        self.plan.append(paragraph)
        stored = self.written.get(paragraph.key)
        runs = rendered(stored["sentences"], paragraph, cite) if stands(stored, paragraph) else None
        if runs is not None:
            self.used.append(paragraph.key)
        self.placed.append((runs if runs is not None else baseline, writing_record(paragraph, stored)))
        return self.placed[-1][0]

    def record_of(self, runs: list[Run]) -> dict[str, Any] | None:
        """The writing record of a paragraph of the report, found by the very runs that were placed there."""
        return next((record for placed, record in self.placed if placed is runs), None)
