"""Running heads, page numbers and licence footers, taken out of a PDF's text.

A PDF's text layer carries the furniture of every page -- the journal's running
head, the authors' names, the page number, "Authorized licensed use limited
to ... Downloaded on ... from IEEE Xplore" -- and the Markdown conversion puts
it where the page breaks: in the middle of whatever sentence crosses the
break. A faithful quote of that sentence is then not in the text ("each day,
with 1308 Authorized licensed use ... a sequence length of 840"), and the
verifier, rightly strict, refuses it. On one real re-extraction two of eight
refused quotes were exactly this.

The layout model that ships with the converter (pymupdf-layout) labels boxes
``page-header`` and ``page-footer`` and says where each sits in the page's
text. It is not trusted outright: measured on 27 real PDFs it also labelled a
paper's title, section headings (ABSTRACT, REFERENCES) and a footnote naming
a dataset. So a labelled box is removed only when it is plainly furniture --
a page number, text that recurs in the margins of at least three pages, or
licence and download boilerplate. A box that appears once and is none of
those is kept: losing a heading costs more than keeping a running head.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

FURNITURE = ("page-header", "page-footer")
#: A margin that recurs on this many pages is a running head or foot.
MIN_REPEATS = 3

_PAGE_NUMBER = re.compile(r"^(?:page\s*)?(?:\d{1,5}|[ivxlc]{1,7})(?:\s*(?:of|/)\s*\d{1,5})?$", re.I)
_BOILERPLATE = re.compile(
    r"authori[sz]ed licensed use limited to|downloaded (?:on|from)|all rights reserved|"
    r"this article has been accepted for publication|restrictions apply|©|\bcopyright\b", re.I)


def _plain(text: str) -> str:
    """The box's words: Markdown emphasis and markup gone, whitespace folded."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?<!\w)[*_]+|[*_]+(?!\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _shape(text: str) -> str:
    """What a running head is across pages: its words, with every number made one."""
    return re.sub(r"\d+", "#", _plain(text)).casefold()


def _boxes(chunk: dict[str, Any]) -> list[tuple[int, int]]:
    text = chunk.get("text") or ""
    spans = []
    for box in chunk.get("page_boxes") or []:
        pos = box.get("pos")
        if box.get("class") in FURNITURE and pos and 0 <= pos[0] < pos[1] <= len(text):
            spans.append((int(pos[0]), int(pos[1])))
    return sorted(spans)


def strip_furniture(chunks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """The joined page texts with their furniture removed, and what was removed."""
    pages, removed = strip_furniture_pages(chunks)
    return "".join(pages), removed


def strip_furniture_pages(chunks: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Each page's text with its furniture removed, and what was removed."""
    shapes: Counter[str] = Counter()
    for chunk in chunks:
        text = chunk.get("text") or ""
        shapes.update({_shape(text[a:b]) for a, b in _boxes(chunk)})
    pages, removed = [], []
    for chunk in chunks:
        text = chunk.get("text") or ""
        kept, last = [], 0
        for a, b in _boxes(chunk):
            if a < last:
                continue
            words = _plain(text[a:b])
            if not words or _PAGE_NUMBER.match(words) or _BOILERPLATE.search(words) \
                    or shapes[_shape(text[a:b])] >= MIN_REPEATS:
                kept.append(text[last:a])
                if words:
                    removed.append(words)
                last = b
        kept.append(text[last:])
        pages.append("".join(kept))
    return pages, removed
