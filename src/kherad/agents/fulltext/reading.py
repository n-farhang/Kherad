"""What of a full text the eligibility assessors read: all of it.

Full-text review is where a report's eligibility is decided, so the assessors
read the whole paper -- introduction, methods, results, discussion, tables,
appendices and declarations. The text used to be fitted to one request by
shortening the framing sections and then cutting the remainder, and a cut
paper had lost exactly what eligibility turns on: one real report was excluded
because all three assessors found "no quantitative performance measure", every
one of which lay beyond the cut.

The one thing left out is the reference list. It is not the paper's account of
itself, and it is dangerous to a verifier: the title of a cited study is a
verbatim quote that "shows" a criterion is met by a paper that only cites it.

A paper longer than one request allows is read in parts, split at its section
headings (a section longer than a part is split at paragraphs). Every part is
read; the assessor judges the criteria on each, and the judgements are combined
per criterion (:func:`kherad.domain.eligibility.aggregate`). Nothing is cut.
"""
from __future__ import annotations

import re
from typing import Any

from kherad.infrastructure.config import config, settings

#: About 25k tokens per request: room for the protocol and a careful answer in a 64k context.
DEFAULT_MAX_CHARS = config().runtime.fulltext.eligibility_max_chars

#: Where the paper itself begins in what the assessors read; before it, what the paper says it is.
FULL_TEXT_MARKER = "\n\n--- Full text ---\n"

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$", re.M)
_REFERENCES = re.compile(r"^(\d+(\.\d+)*\.?\s*)?(references?|bibliography|literature cited|works cited)\b", re.I)


def max_chars() -> int:
    """How much of the paper one request carries."""
    return settings().fulltext.eligibility_max_chars


def _sections(text: str) -> list[tuple[str, str]]:
    """``[(heading, body), ...]``; the text before the first heading has heading ""."""
    marks = list(_HEADING.finditer(text))
    if not marks:
        return [("", text)]
    parts = [("", text[:marks[0].start()])]
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
        parts.append((mark.group(2).strip("*# ").strip(), text[mark.start():end]))
    return parts


def for_eligibility(text: str) -> tuple[str, dict[str, Any]]:
    """The paper as the assessors read it -- all of it but the reference list -- and an account of that.

    A reference list is recognised by its heading and ends at the next one, so
    an appendix printed after the references is still read.
    """
    coverage: dict[str, Any] = {"chars_total": len(text), "left_out": [], "complete": True}
    kept = []
    for heading, body in _sections(text):
        if heading and _REFERENCES.match(heading):
            coverage["left_out"].append(heading)
        else:
            kept.append(body)
    reading = "".join(kept)
    coverage["chars_read"] = len(reading)
    coverage["parts"] = len(parts(reading))
    return reading, coverage


def _paragraph_pieces(body: str, limit: int) -> list[str]:
    """A section too long for one part, split at paragraphs; a paragraph longer still, at the limit."""
    pieces, current = [], ""
    for paragraph in re.split(r"(?<=\n\n)", body):
        while len(paragraph) > limit:
            if current:
                pieces.append(current); current = ""
            pieces.append(paragraph[:limit]); paragraph = paragraph[limit:]
        if current and len(current) + len(paragraph) > limit:
            pieces.append(current); current = ""
        current += paragraph
    if current:
        pieces.append(current)
    return pieces


def parts(text: str, limit: int | None = None) -> list[str]:
    """The text in consecutive parts of at most ``limit`` characters, together all of it.

    A header before :data:`FULL_TEXT_MARKER` -- what the paper says it is -- is
    repeated at the head of every part, so each part is read knowing which
    paper it belongs to. ``"".join`` of the parts without their headers is the text.
    """
    limit = limit or max_chars()
    header, marker, body = text.partition(FULL_TEXT_MARKER)
    if not marker:
        header, body = "", text
    lead = header + marker
    room = max(1_000, limit - len(lead))
    if len(body) <= room:
        return [text]
    chunks: list[str] = []
    current = ""
    for _, section in _sections(body):
        for piece in (_paragraph_pieces(section, room) if len(section) > room else [section]):
            if current and len(current) + len(piece) > room:
                chunks.append(current); current = ""
            current += piece
    if current:
        chunks.append(current)
    return [lead + chunk for chunk in chunks]
