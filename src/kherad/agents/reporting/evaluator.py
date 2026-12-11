"""The model calls that write a paragraph of the results and that review one.

Two roles, kept apart. The writer turns a paragraph's facts into prose and
names every fact and study by its handle. The reviewer reads the draft and
says, sentence by sentence, whether its words state more than the facts do. The
writer is then shown what was found and writes the paragraph again. Neither
decides what is printed: `writing.ReportWritingTool` does, from the checks in
`verification` and the reviewer's verdicts.

What a paragraph carries was extracted from third-party papers -- a study's
population, an outcome's name -- so it is passed as untrusted data.
"""
from __future__ import annotations

import json
from typing import Any

from kherad.agents.reporting.paragraphs import Paragraph
from kherad.agents.reporting.verification import MAX_SENTENCES, Problem
from kherad.infrastructure.llm import (
    OUTPUT_RULE,
    PROMPT_VERSION,
    UNTRUSTED_RULE,
    LLMSettings,
    OpenAICompatibleClient,
    sanitize_untrusted,
)
from kherad.infrastructure.prompts import prompts

#: The text is beside this module, one file per role.
WRITE = prompts("report_writer")
REVIEW = prompts("report_reviewer")

#: What a reviewer may say of a sentence; anything else is no verdict.
VERDICTS = ("supported", "overstated", "unsupported")


def _given(paragraph: Paragraph, **more: Any) -> str:
    """The paragraph as a model is shown it: its facts and studies by handle, and the code's own wording."""
    labels = dict(paragraph.studies)
    shown = {"facts": [{"handle": f"[[{handle}]]", "what": fact.id, "value": fact.text}
                       for handle, fact in paragraph.fact_handles.items()],
             "studies": [{"handle": f"[[{handle}]]", "study": labels[study]}
                         for handle, study in paragraph.study_handles.items()],
             **({"terms": list(paragraph.terms)} if paragraph.terms else {}),
             "software_paragraph": paragraph.reference, **more}
    payload, _ = sanitize_untrusted(json.dumps(shown, ensure_ascii=False, indent=1))
    return "\n".join(["<untrusted_document>", payload, "</untrusted_document>"])


#: What each kind of problem is told with: a piece takes exactly the values it names.
_TOLD_WITH = {"not_sentences": ("most",), "unknown_handle": ("n", "detail"), "typed_number": ("n", "detail"),
              "opens_with_handle": ("n",),
              "fact_missing": ("detail",), "study_missing": ("detail",), "term_missing": ("detail",),
              "reviewer": ("n", "detail"),
              "not_reviewed": ("n",)}


def _said(problem: Problem) -> str:
    """One problem as the writer is told it."""
    values = {"n": str(problem.sentence or ""), "detail": problem.detail, "most": str(MAX_SENTENCES)}
    return WRITE.text(f"problem_{problem.kind}", **{name: values[name] for name in _TOLD_WITH[problem.kind]})


class LLMReportWriter:
    """Writes one paragraph from its facts, and writes it again when shown what was wrong with it."""

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.client = client or OpenAICompatibleClient(settings)
        self.model = settings.ref
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{WRITE.version}"

    def _system(self) -> str:
        return "\n".join([WRITE.text("role"), UNTRUSTED_RULE, WRITE.text("handles"), WRITE.text("rules"),
                          WRITE.text("style"), WRITE.text("schema"), OUTPUT_RULE])

    def write(self, paragraph: Paragraph) -> dict[str, Any]:
        user = "\n".join([WRITE.text("section", section=paragraph.section), _given(paragraph)])
        return self.client.complete_json(self._system(), user)

    def revise(self, paragraph: Paragraph, draft: list[str] | None, problems: list[Problem]) -> dict[str, Any]:
        user = "\n".join([WRITE.text("section", section=paragraph.section), _given(paragraph, your_draft=draft or []),
                          WRITE.text("revise"), *[_said(problem) for problem in problems]])
        return self.client.complete_json(self._system(), user)


class LLMReportReviewer:
    """Reads a draft whose numbers are already bound and says which sentences state more than the facts."""

    def __init__(self, settings: LLMSettings, client: OpenAICompatibleClient | None = None) -> None:
        self.client = client or OpenAICompatibleClient(settings)
        self.model = settings.ref
        self.model_version = f"{settings.ref}/{PROMPT_VERSION}/{REVIEW.version}"

    def review(self, paragraph: Paragraph, sentences: list[str]) -> list[Problem]:
        """A problem for each sentence not found supported, and for each the reviewer gave no verdict on."""
        system = "\n".join([REVIEW.text("role"), UNTRUSTED_RULE, REVIEW.text("judge"), REVIEW.text("schema"),
                            OUTPUT_RULE])
        draft = [{"n": number, "written": sentence, "reads": paragraph.filled(sentence)}
                 for number, sentence in enumerate(sentences, 1)]
        raw = self.client.complete_json(system, _given(paragraph, draft=draft))
        return verdicts(raw, len(sentences))


def verdicts(raw: Any, count: int) -> list[Problem]:
    """A reviewer's answer as problems. A sentence it did not judge, or judged in words of its own, is not passed."""
    judged: dict[int, tuple[str, str]] = {}
    for entry in (raw.get("sentences") if isinstance(raw, dict) else None) or []:
        if isinstance(entry, dict) and isinstance(entry.get("n"), int) and not isinstance(entry["n"], bool):
            verdict = str(entry.get("verdict") or "").strip().lower()
            if verdict in VERDICTS:
                judged.setdefault(entry["n"], (verdict, " ".join(str(entry.get("reason") or "").split())))
    problems = []
    for number in range(1, count + 1):
        if number not in judged:
            problems.append(Problem("not_reviewed", number))
        elif judged[number][0] != "supported":
            problems.append(Problem("reviewer", number, f"{judged[number][0]}: {judged[number][1]}"))
    return problems
