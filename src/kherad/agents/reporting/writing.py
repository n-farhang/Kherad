"""Writing one paragraph of the results with agents: write, review, revise, and decide what stands.

One call writes one paragraph. The writer drafts it; the draft is checked
mechanically (`verification.check`); a draft that passes is read by the
reviewer; the writer is shown everything found and writes again, up to
`MAX_REVISIONS` times. The paragraph is the agents' only when its last draft
passes every check and the reviewer finds every sentence supported. Otherwise
it is the code's, and the stored record says why: a model that fails, a draft
that keeps typing a number, a sentence that keeps saying more than the facts.

An answer that cannot be read -- not JSON, not the schema -- is a draft that
failed, not a model that cannot be used: the writer is told and writes again,
and a reviewer whose answer cannot be read has reviewed nothing. Only a model
that cannot be reached at all ends the paragraph at once.

Every draft and what was found in it is kept, so a reviewer of the report can
see what the agents wrote before what stands.
"""
from __future__ import annotations

from typing import Any

from kherad.agents.reporting.narrative import report_paragraphs
from kherad.agents.reporting.paragraphs import ACCEPTED, Paragraph
from kherad.agents.reporting.verification import Problem, check, sentences_of
from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import StateKey
from kherad.infrastructure.llm import LLMOutputError

#: How many times a writer is shown what was wrong and writes again.
MAX_REVISIONS = 2
#: A paragraph left as the code wrote it.
CODE = "code"


class ReportWritingTool:
    name = "report_writing"

    def __init__(self, writer: Any, reviewer: Any) -> None:
        self.writer, self.reviewer = writer, reviewer

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        key = str(action.input.get("paragraph") or "")
        paragraph = next((p for p in report_paragraphs(state) if p.key == key), None)
        if paragraph is None:
            return Observation(False, message=f"the report has no writable paragraph {key!r}", retryable=False)
        written = self.write(paragraph)
        return Observation(True, result={"state_update": {StateKey.REPORT_NARRATIVE: {key: written}},
                                         "paragraph": written},
                           uncertainty=written.get("reason"), source_references=[f.source for f in paragraph.facts])

    def write(self, paragraph: Paragraph) -> dict[str, Any]:
        """The stored record of one paragraph: its drafts, what was found in each, and whose text stands."""
        rounds: list[dict[str, Any]] = []
        draft: list[str] | None = None
        problems: list[Problem] = []
        failure = None
        try:
            for attempt in range(1 + MAX_REVISIONS):
                try:
                    raw = self.writer.write(paragraph) if attempt == 0 else self.writer.revise(paragraph, draft, problems)
                except RuntimeError as exc:
                    if not _unreadable(exc):
                        raise
                    raw = None
                draft = sentences_of(raw)
                problems = check(draft, paragraph)
                if not problems and draft is not None:
                    # Only a draft whose numbers are bound is worth a reviewer's reading.
                    try:
                        problems = self.reviewer.review(paragraph, draft)
                    except RuntimeError as exc:
                        if not _unreadable(exc):
                            raise
                        problems = [Problem("not_reviewed", number) for number in range(1, len(draft) + 1)]
                rounds.append({"sentences": draft or [], "problems": [p.as_dict() for p in problems]})
                if not problems:
                    break
        except Exception as exc:   # a model that cannot be used leaves the code's paragraph, and says so
            failure = f"{type(exc).__name__}: {exc}"
        accepted = failure is None and bool(rounds) and not rounds[-1]["problems"]
        writer, reviewer = getattr(self.writer, "model", None), getattr(self.reviewer, "model", None)
        return {
            "status": ACCEPTED if accepted else CODE, "section": paragraph.section,
            "fingerprint": paragraph.fingerprint, "sentences": (draft or []) if accepted else [],
            "rounds": rounds, "reason": None if accepted else _reason(failure, rounds),
            "writer": getattr(self.writer, "model_version", None),
            "reviewer": getattr(self.reviewer, "model_version", None),
            # The same model reading its own draft is one opinion: said, not hidden.
            "independent_review": bool(writer and reviewer and writer != reviewer),
        }


def _unreadable(exc: BaseException) -> bool:
    """Whether a model answered and the answer could not be read, as opposed to not answering."""
    return isinstance(exc, LLMOutputError) or isinstance(exc.__cause__, LLMOutputError)


def _reason(failure: str | None, rounds: list[dict[str, Any]]) -> str:
    """Why the code's paragraph stands, for the record and the page."""
    if failure:
        return f"a model could not be used ({failure})"
    kinds = sorted({problem["kind"] for problem in rounds[-1]["problems"]}) if rounds else []
    return (f"after {len(rounds)} draft(s) the paragraph still failed: " + ", ".join(kinds)) if kinds else "no draft"
