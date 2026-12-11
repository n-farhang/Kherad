"""Whether a quoted evidence span really occurs in the text it claims to quote.

Every agent decision in this system has to cite a span of the source, and the
citation is checked rather than trusted. The check was a raw case-insensitive
substring test, which asks a stricter question than the one that matters: not
"did the model quote the source" but "did the model reproduce the source
byte for byte, including the whitespace it arrived with". Models fail the
second while passing the first constantly — they wrap the quote in quote marks,
prefix it with ``Title:`` to say where it came from, add a full stop, echo a
curly quote where the source had a straight one, or join a line break that only
exists because an abstract was stored with one.

Measured against a local model, four of six correct decisions were rejected
this way. None was a hallucination. That is worse than it sounds: a fabricated
span and a correct span with an added full stop produced the identical verdict,
identical ``requires_human``, identical reason — so the flag could not
distinguish invention from punctuation, and a reviewer who learns the flag is
usually wrong stops reading it, which is exactly when a real fabrication passes.

So this module folds away *presentation* and nothing else. Words, their order
and their adjacency all survive, and a span must still be found whole and
contiguous in the source. A fabricated quote fails every normalisation here.
What is deliberately NOT done is fuzzy matching, partial matching, or any
similarity threshold: each of those would trade the guarantee away, and the
guarantee is the point.

One further level, tried only after the first two fail and recorded as itself:
**layout**. A table row is quoted as the model read it -- ``Full Day 0.9370
  0.9545`` -- and stored as the PDF conversion wrote it -- ``|Full Day|0.9370|
  0.9545|``, a cell broken with ``<br>``, a decimal point wrapped in emphasis.
  Compared with the cell bars and every space set aside, the characters, their
  order and their adjacency still have to match; a row spliced from two rows,
  or cells put in another order, still fails. A trailing closing bracket may be
  set aside, since a model closes a parenthesis the source continues past.

An interior cut is still not accepted: ``A ... B`` claims two fragments, and
what a cut removes can reverse what the fragments say.

The last level, **cells**, is one cut and only one: a table row quoted as its
label and some of its cells, others left out -- ``Intraventricular haemorrhage
> grade II, n (%) 4 (4)`` for the row ``|Intraventricular haemorrhage > grade
II, n (%)|7 (7)|4 (4)|0.03|``. A model quoting one arm's number leaves the
other arm's cell out, and 98 of 209 result quotes in ten MedSR runs failed this
way or on the next point alone. Every cell kept is whole, in its row's order,
after that row's own label, and from one line of the source; a cell spliced
from two rows, a cell cut in two, or cells without their row's label still
fail. What a left-out cell holds is another column of the same row, never
words that change what a kept cell says. A ``<sup>`` or ``<sub>`` tag the
conversion put round a character (``70<sup>±</sup>21``) is presentation and is
set aside at every level.
"""
from __future__ import annotations

import re
import unicodedata

#: A model naming where its quote came from. The label is the model speaking
#: about the source, not text belonging to it.
_FIELD_LABEL = re.compile(
    r"^\s*(title|abstract|background|introduction|methods?|results?|"
    r"discussion|conclusions?|findings?|quote|evidence|span)\s*[:\-–—]\s*", re.I)

#: Quote marks a model wraps a span in, in every dialect it might reach for.
_WRAPPING_QUOTES = "\"'`‘’“”«»‚„"

#: Punctuation at either edge: a trailing full stop the model supplied, or an
#: ellipsis marking a trim. Interior ellipses are deliberately left alone —
#: "A … B" asserts two separate fragments, and splicing them would let a span
#: match text that never appeared contiguously.
_EDGE_PUNCTUATION = re.compile(r"^[\s.,;:!?…]+|[\s.,;:!?…]+$")

#: Characters a model substitutes when echoing text back.
_EQUIVALENT_CHARS = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", "​": "",
}

#: What ``span_grounding`` reports.
EXACT = "exact"
NORMALISED = "normalised"
LAYOUT = "layout"
CELLS = "cells"

#: Below this many characters (spaces and cell bars aside) a layout match says
#: nothing: "0.82" is in every results section. A quote that short
#: still passes when it is found as written.
MIN_LAYOUT_CHARS = 12
#: A closing bracket at the end of a quote, which a model adds to close a
#: parenthesis the source continues past the point it stopped quoting.
_TRAILING_CLOSERS = re.compile(r"[)\]]+$")


#: Markdown emphasis at the edge of a word: ``_±_``, ``**Method**``. A PDF's
#: conversion adds it; a model quoting the sentence does not. An underscore
#: inside a word (``time_horizon``) is left alone.
_EMPHASIS = re.compile(r"(?<!\w)[*_]+|[*_]+(?!\w)")
#: Spacing around a table's column bars, which a model echoing a row drops or adds.
_CELL_BAR = re.compile(r"\s*\|\s*")
#: A raised or lowered character as the PDF conversion marks it up: ``70<sup>±</sup>21``.
_SCRIPT_TAG = re.compile(r"</?su[pb]\b[^>]*>", re.I)
#: A line break inside a table cell, as the PDF conversion writes it.
_CELL_BREAK = re.compile(r"<br\s*/?>", re.I)
#: The end of one table row and the start of the next -- two bars with a line
#: break between -- which a model quoting consecutive rows writes as one bar.
#: An empty cell is two bars on the same line and is not folded.
_ROW_BOUNDARY = re.compile(r"\|[ \t]*\r?\n\s*\|")


def canonical(text: str) -> str:
    """Fold away differences in presentation, keeping differences in content."""
    text = unicodedata.normalize("NFKC", _SCRIPT_TAG.sub("", text))
    text = "".join(_EQUIVALENT_CHARS.get(character, character) for character in text)
    text = _ROW_BOUNDARY.sub("|", _CELL_BREAK.sub(" ", text))
    text = _CELL_BAR.sub("|", _EMPHASIS.sub("", text))
    return re.sub(r"\s+", " ", text).strip().casefold()


def unwrap(span: str) -> str:
    """Strip the packaging a model puts around a quote, leaving the quote."""
    previous = None
    while span != previous:
        previous = span
        span = _FIELD_LABEL.sub("", span)
        span = _EDGE_PUNCTUATION.sub("", span)
        if len(span) >= 2 and span[0] in _WRAPPING_QUOTES and span[-1] in _WRAPPING_QUOTES:
            span = span[1:-1]
        span = span.strip()
    return span


def _compact(text: str) -> str:
    """``canonical`` with the cell bars and all spacing removed: the characters in order."""
    return re.sub(r"[\s|]+", "", canonical(text))


def _layout_match(span: str, source: str) -> bool:
    """Whether ``span`` is in ``source`` once cell bars and spacing are set aside.

    A trailing closing bracket is tried with and without: it may be the model
    closing a parenthesis the source continues.
    """
    compact_source = _compact(source)
    compact_span = _compact(span)
    return any(len(candidate) >= MIN_LAYOUT_CHARS and candidate in compact_source
               for candidate in (compact_span, _TRAILING_CLOSERS.sub("", compact_span)))


def _cells_match(span: str, source: str) -> bool:
    """Whether ``span`` is one table row's label followed by some of its other cells, each whole, in order.

    A row is a line of the source with cell bars; its first cell that holds a
    letter is its label, and the quote must start with it.
    """
    wanted = _compact(span)
    if len(wanted) < MIN_LAYOUT_CHARS:
        return False
    for line in _SCRIPT_TAG.sub("", source).splitlines():
        if line.count("|") < 2:
            continue
        cells = [cell for cell in (_compact(part) for part in line.split("|")) if cell]
        if not cells or not re.search(r"[^\W\d_]", cells[0]) or not wanted.startswith(cells[0]):
            continue
        reach = {len(cells[0])}
        for cell in cells[1:]:
            reach |= {end + len(cell) for end in reach if wanted.startswith(cell, end)}
        if len(wanted) in reach:
            return True
    return False


def span_grounding(span: str | None, source: str) -> str | None:
    """``EXACT``, ``NORMALISED``, ``LAYOUT``, ``CELLS``, or ``None`` when the span is not in the source.

    They are kept apart so the ledger records which one happened. Collapsing
    them is what made the old flag uninformative.
    """
    if not span or not span.strip():
        return None
    if span.lower() in source.lower():
        return EXACT
    # An empty result here was pure packaging — quote marks or a bare label with
    # nothing inside. That cites nothing, so it is ungrounded rather than passing
    # on the technicality that "" is a substring of every string.
    stripped = unwrap(span)
    if not stripped:
        return None
    if canonical(stripped) in canonical(source):
        return NORMALISED
    # An interior cut is not a layout difference: the pieces never ran together.
    if re.search(r"…|\.{3}", stripped):
        return None
    if _layout_match(stripped, source):
        return LAYOUT
    return CELLS if _cells_match(stripped, source) else None


def is_grounded(span: str | None, source: str) -> bool:
    return span_grounding(span, source) is not None


def _folded(text: str) -> str:
    """``canonical`` with hyphens read as spaces, so "wrist-worn" and "wrist worn" are one term."""
    return re.sub(r"[\s-]+", " ", canonical(text)).strip()


def terms_present(terms: list[str], source: str) -> list[str]:
    """Which of a concept's terms occur in the source, each at the start of a word.

    The counterpart of a quote check, for a claim that something is *not*
    there. A model saying a record never mentions the review's core exposure is
    checked by looking for the exposure, not trusted. The match leans towards
    finding a term, because a term found keeps the record in: a term matches
    as the start of any word ("actigraph" finds "actigraphy" and
    "actigraphic"), case, quote marks, hyphens and spacing are folded away, and
    a trailing ``*`` is read as the truncation it means in a search string.
    Nothing fuzzy beyond that: "accelerometer" is not "acceleration".
    """
    text = " " + _folded(source)
    found = []
    for term in terms:
        folded = _folded(str(term).rstrip("*"))
        if folded and re.search(r"(?<!\w)" + re.escape(folded), text):
            found.append(str(term))
    return found


#: A number as a table or a sentence prints it: a sign, digits, a decimal part.
_NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*")


def numbers_in(text: str) -> list[str]:
    """The numbers in ``text`` with at least two digits, in canonical form.

    One-digit numbers are left out: "1", "2" and "3" are on every page, so a
    check that they are is a check of nothing.
    """
    found = []
    for match in _NUMBER.finditer(canonical(text or "")):
        value = match.group(0).lstrip("+")
        if sum(character.isdigit() for character in value) >= 2:
            found.append(value)
    return found


def uncorroborated_numbers(text: str, reference: str) -> list[str]:
    """Numbers in ``text`` that ``reference`` does not print, in order, once each.

    A vision model's transcription of a page is checked this way against the
    page's own text layer. A born-digital PDF carries every printed digit in
    that layer, even where a table is flattened into a run of numbers, so a
    number the model read that the layer does not hold was either drawn -- a
    chart's tick label, a value inside a raster figure -- or misread. Either way
    it is the model's reading alone, and is marked as such.
    """
    known = set(numbers_in(reference))
    compact = re.sub(r"\s+", "", canonical(reference or ""))
    missing: list[str] = []
    for value in numbers_in(text):
        if value not in known and value not in compact and value not in missing:
            missing.append(value)
    return missing


#: A citation of another work, as a results table or sentence prints one:
#: "Smith et al.", "Kulam [12]", "Kulam [3, 7]". A bracketed number counts only
#: after a name: "5 [3-7]" is a median with its interquartile range.
_CITATION = re.compile(r"\bet\s+al\b|[^\W\d_]\s?\[\s*\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*\s*\]", re.I)


#: What a result citing another study is marked with, in the extraction's
#: conflicts and in the synthesis's reason for setting it aside.
CITES_ANOTHER_STUDY = "its quote cites another study: a result from prior work, not this one"


def cites_another_study(quote: str | None) -> bool:
    """Whether a quote given for a result cites another work.

    A paper's comparison with prior work -- "Sharanan Kulam [12] LSTM 82.00" --
    is a table of other studies' results. Extracted as this study's result, a
    number from it enters the synthesis under the wrong study. The quote says
    whose result it is, so the quote is what is read; a result sentence that
    cites a reference in passing is set aside too, which errs toward keeping a
    number out of the pooling rather than in.
    """
    return bool(quote) and _CITATION.search(str(quote)) is not None
