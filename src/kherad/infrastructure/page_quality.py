"""Whether a converted page reads well enough to be the evidence, or should be read by OCR.

The converter reads a PDF's text layer, and on almost every page that is the
better reading: on the Lassa benchmark, the eight PDFs read wholly by OCR scored
no higher than their text layers.
So OCR is not a second opinion on every page. It replaces the converter's
reading of one page when that reading has plainly failed, in one of two ways:

* **Text lost.** The PDF shows far more text on the page than the conversion
  holds: the layout model dropped a column, a box or the page's body.
* **Glyphs unreadable.** The text layer is there but does not spell words: a
  font without a Unicode map yields ``(cid:12)``, private-use characters or
  U+FFFD -- equations set in a symbol font, a table's plus and minus signs, a
  chart's labels.

Measured on the 474 PDFs stored under ``data/`` (5,407 pages), the two tests
flag 67 pages in 29 PDFs, and each page read was a real failure: model
equations the converter dropped, a results table whose signs were lost, a
font that lost a letter. A third test, words without vowels, flagged one page
the glyph test already caught, and was left out.

A page with no text layer at all is a picture, and ``vision.image_only_pages``
finds it; this module judges the pages that do have text.
"""
from __future__ import annotations

import re
from pathlib import Path

#: Below this many visible characters a page is too short to judge: a title page, a figure.
MIN_VISIBLE = 400
#: The conversion holds less than this share of the text the page shows.
MIN_KEPT = 0.5
#: More than this share of the conversion's characters are unreadable glyphs.
MAX_UNREADABLE = 0.02

_UNREADABLE = re.compile(r"\ufffd|\(cid:\d+\)|[\ue000-\uf8ff]|[\x00-\x08\x0b\x0c\x0e-\x1f]")


def weakness(text: str, visible: int) -> str | None:
    """Why a converted page reads poorly, in a few words, or None if it reads well.

    ``text`` is the conversion of the page and ``visible`` the number of
    characters the PDF draws on it.
    """
    if visible < MIN_VISIBLE:
        return None
    kept = len(text.strip())
    if kept < MIN_KEPT * visible:
        return f"the conversion holds {kept} of the {visible} characters the page shows"
    # A "(cid:12)" is one glyph the font could not name, not eight characters.
    glyphs = len(_UNREADABLE.sub("\ufffd", text).strip())
    unreadable = len(_UNREADABLE.findall(text))
    if unreadable > MAX_UNREADABLE * max(glyphs, 1):
        return f"{unreadable} of its {glyphs} characters are unreadable glyphs"
    return None


def visible_characters(pdf_path: Path) -> list[int]:
    """How many characters each page of a PDF draws, its invisible text left out."""
    import pymupdf
    counts = []
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            counts.append(sum(len(trace["chars"]) for trace in page.get_texttrace()
                              if not (trace["type"] == 3 or trace["opacity"] == 0)))
    return counts
