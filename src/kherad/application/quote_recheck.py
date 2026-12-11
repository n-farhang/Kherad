"""Check a review's stored extraction quotes again, under the current rule.

The quote check has grown: it reads a table row quoted without its cell bars,
and it notices a result that cites another study. An extraction made
before that keeps the verdicts it was given, so its faithful quotes still read
as unverified and a number from another paper's related-work table still reads
as this study's. Re-extracting to fix a verdict would spend model time and could
change the values themselves.

This re-reads the evidence only: for each extracted report, the document it was
extracted from, read exactly as extraction read it (a cached vision
transcription included, never a new one), and the quotes checked again. A
report whose verdicts change gets one provenance event carrying the new record,
as the tools write it, a per-record delta. The values, the spans and the
model's record of its own run are untouched. A report whose document has
changed since it was extracted is skipped: its quotes were taken from something
else.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

from kherad.agents.extraction.verification import recheck_entry
from kherad.domain.state import new_event_id
from kherad.domain.state.keys import Phase
from kherad.infrastructure.documents import extraction_text

ACTION = "extraction_quotes_rechecked"
AGENT = "quote_verifier"


def _read(path: str) -> tuple[str, str | None]:
    read = extraction_text(path, transcribe=False)
    return read.text, (read.text[:read.visual_from] if read.visual_from is not None else None)


def _ungrounded(entry: dict[str, Any]) -> list[str]:
    fields = [str(f.get("field")) for f in entry.get("fields") or []
              if (f.get("verification") or {}).get("valid") is False]
    return fields + list(((entry.get("structured") or {}).get("verification") or {}).get("ungrounded") or [])


def _cited(entry: dict[str, Any]) -> list[str]:
    return list(((entry.get("structured") or {}).get("verification") or {}).get("cites_other_study") or [])


def recheck_extraction_quotes(store: Any, review_id: str, *, dry_run: bool = False,
                              read: Callable[[str], tuple[str, str | None]] = _read) -> list[dict[str, Any]]:
    """One line per extracted report: what it was, what it is now, and whether it changed."""
    state = store.get_state(review_id)
    retrieval = state.get(Phase.RETRIEVAL.collection) or {}
    report: list[dict[str, Any]] = []
    for report_id, entry in sorted((state.get(Phase.EXTRACTION.collection) or {}).items()):
        if not isinstance(entry, dict):
            continue
        line: dict[str, Any] = {"report_id": report_id, "before": _ungrounded(entry), "changed": False}
        if entry.get("withdrawn") or entry.get("reset"):
            # Superseded by a reset: the next extraction replaces it, under the current rule.
            report.append({**line, "skipped": "it was withdrawn by a reset and will be extracted again"})
            continue
        path = (retrieval.get(report_id) or {}).get("artifact_path")
        if not path or not Path(path).is_file():
            report.append({**line, "skipped": "its document is not on disk"})
            continue
        digest = entry.get("document_hash")
        if digest and hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            report.append({**line, "skipped": "its document changed after it was extracted"})
            continue
        text, layer = read(path)
        updated = recheck_entry(entry, text, layer)
        if updated is None:
            report.append({**line, "after": line["before"], "cites_other_study": _cited(entry)})
            continue
        line.update(after=_ungrounded(updated), cites_other_study=_cited(updated), changed=True)
        if not dry_run:
            store.record_event(
                review_id, event_id=new_event_id(review_id, "quote-recheck"), action=ACTION, agent=AGENT,
                input={"report_id": report_id, "document_hash": digest},
                output={"ungrounded_before": line["before"], "ungrounded_after": line["after"],
                        "cites_other_study": line["cites_other_study"],
                        "note": "quotes re-checked against the same document; no value was re-extracted"},
                state_update={Phase.EXTRACTION.collection: {report_id: updated}})
        report.append(line)
    return report
