"""The text of a retrieved document — what an agent is allowed to read.

A full text arrives as a PDF more often than not. Reading that file with
``read_text(errors="replace")`` does not fail: it yields the PDF's binary
structure decoded as if it were prose, and an evaluator handed that will still
return a decision, a rationale and quoted "evidence". Four reports on a real
review were included 3/3 on exactly that. So no agent reads an artifact
directly any more: it asks here, and a PDF is converted to Markdown first —
written beside the artifact as ``<name>.md`` so the conversion is done once, is
inspectable, and is what every later reader (eligibility, extraction, risk of
bias, and the span verifiers) sees. If the text cannot be produced, that is an
error the ledger records, never a document silently made of noise.

A scan has no text layer to convert. Where the reviewer has named an OCR
backend the image is read instead, and the result is marked as OCR all the way
through, because text a machine read off a picture is weaker evidence than text
a PDF carried.

The reviewer may also have every PDF read that way, its text layer set aside
(``KHERAD_OCR_ALL=1``). That conversion is cached apart, as ``<name>.ocr.md``,
so turning the setting on or off never serves the other reading.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kherad.infrastructure.config import settings
from kherad.infrastructure.markup import is_markup, markup_to_text
from kherad.infrastructure.ocr import (
    MINIMUM_CHARACTERS,
    OCRUnavailable,
    marker_safe,
    ocr_pages,
    ocr_pdf,
    ocr_whole,
)

TEXT_SUFFIXES = {".txt", ".md", ".xml", ".html", ".htm"}
PDF_SUFFIX = ".pdf"

#: First line of a conversion that came from OCR rather than from the PDF's own
#: text. It rides in the cached Markdown so the provenance survives the cache
#: and is visible to anyone who opens the file.
OCR_MARKER = "<!-- kherad: text recovered by OCR; quoted spans are weaker evidence -->\n"
#: The line under it: what read the text, the backend and the model it used. A
#: conversion cached before this line existed has none, and its reader is unknown.
OCR_READER_MARKER = "<!-- kherad: OCR by {reader} -->\n"
_OCR_READER = re.compile(r"<!-- kherad: OCR by (.+) -->")


class DocumentTextUnavailable(RuntimeError):
    """The artifact exists but its text cannot be produced."""


def _converter():
    try:
        import pymupdf4llm  # noqa: WPS433 — optional at import time, required at use
        return pymupdf4llm
    except Exception:  # pragma: no cover — exercised by the "converter missing" test via monkeypatch
        return None


def _convert(converter: Any, pdf_path: Path) -> str:
    """The PDF as Markdown, its running heads, page numbers and licence footers taken out."""
    return "".join(_convert_pages(converter, pdf_path))


def _convert_pages(converter: Any, pdf_path: Path) -> list[str]:
    """The PDF as Markdown, one string a page, its running heads, page numbers and licence footers taken out.

    Page by page, so the layout model's header and footer boxes can be cut
    where they are (see infrastructure/page_furniture). A converter that cannot
    give pages gives the whole text as one string, as before.
    """
    from kherad.infrastructure.page_furniture import strip_furniture_pages
    try:
        chunks = converter.to_markdown(str(pdf_path), page_chunks=True)
    except TypeError:
        return [converter.to_markdown(str(pdf_path))]
    if isinstance(chunks, str):
        return [chunks]
    chunks = list(chunks)
    for number, layer in _ocr_layer_pages(pdf_path).items():
        if number < len(chunks) and 2 * len((chunks[number].get("text") or "").strip()) < len(layer.strip()):
            # Furniture boxes point into the converter's text, which this replaces.
            chunks[number] = {**chunks[number], "page_boxes": [],
                              "text": OCR_LAYER_MARKER.format(page=number + 1) + "\n" + layer.strip() + "\n\n"}
    return strip_furniture_pages(chunks)[0]


#: Heads a page whose conversion read poorly (infrastructure/page_quality), and what was done about it.
WEAK_PAGE_MARKER = "<!-- kherad: page {page} converted poorly ({why}) and {what} -->"


def _with_weak_pages_read(pdf_path: Path, pages: list[str]) -> str:
    """The pages joined, each that converted poorly replaced in its place by its OCR reading.

    The OCR backend is the reviewer's choice, as for a scan; without one the
    conversion is kept and the page says it reads poorly, so a reader knows.
    """
    from kherad.infrastructure.page_quality import visible_characters, weakness
    if len(pages) < 2:
        return "".join(pages)
    try:
        visible = visible_characters(pdf_path)
    except Exception:
        return "".join(pages)
    out = list(pages)
    for number, (text, shown) in enumerate(zip(pages, visible)):
        why = weakness(text, shown)
        if why is None:
            continue
        why = marker_safe(why)
        try:
            read = ocr_pages(pdf_path, [number])
        except OCRUnavailable as exc:
            note = WEAK_PAGE_MARKER.format(page=number + 1, why=why,
                                           what=f"was not read by OCR: {marker_safe(str(exc)[:160])}")
            out[number] = "\n\n" + note + "\n" + text
            continue
        what = "was read by OCR in its place; quoted spans are weaker evidence"
        out[number] = "\n\n" + WEAK_PAGE_MARKER.format(page=number + 1, why=why, what=what) + "\n" + read + "\n\n"
    return "".join(out)


#: Heads a scanned page whose text is the invisible layer another reader's OCR left in the PDF.
OCR_LAYER_MARKER = ("<!-- kherad: page {page} is a scanned image; its text is the PDF's invisible OCR layer, "
                    "read as given; quoted spans are weaker evidence -->")
#: The share of a page one image must cover for the page to be a scan.
SCAN_COVER = 0.9


def _ocr_layer_pages(pdf_path: Path) -> dict[int, str]:
    """0-based pages that are a scan carrying an invisible OCR text layer, each with that layer's text.

    An archive's scanned article keeps its text as invisible glyphs over the
    page image. The converter's layout path keeps visible text only, so a 1983
    BMJ article whose pages also carry a visible download stamp was read as
    1,692 characters of about 23,000 on the Lassa benchmark.
    Hidden text is taken only where it is plainly a scan's layer -- one image
    covers the page and the hidden text outweighs the visible -- because hidden
    text on a born-digital page is not what a reader sees and may be planted.
    """
    import pymupdf
    found: dict[int, str] = {}
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            for number, page in enumerate(doc):
                hidden = shown = 0
                for trace in page.get_texttrace():
                    if trace["type"] == 3 or trace["opacity"] == 0:
                        hidden += len(trace["chars"])
                    else:
                        shown += len(trace["chars"])
                area = page.rect.get_area() or 1
                if hidden > shown and any((pymupdf.Rect(info["bbox"]) & page.rect).get_area() >= SCAN_COVER * area
                                          for info in page.get_image_info()):
                    found[number] = page.get_text()
    except Exception:
        return {}
    return found


def pdf_to_markdown(pdf_path: Path) -> str:
    """Convert a PDF to Markdown. Raises ``DocumentTextUnavailable`` if it cannot."""
    if settings().ocr.whole:
        return _whole_by_ocr(pdf_path)
    converter = _converter()
    if converter is None:
        raise DocumentTextUnavailable(
            f"{pdf_path.name} is a PDF and no converter is installed (pip install pymupdf4llm); "
            "the document was not read")
    try:
        pages = _convert_pages(converter, pdf_path)
    except Exception as exc:
        raise DocumentTextUnavailable(f"{pdf_path.name} could not be converted to text: {exc}") from exc
    markdown = "".join(pages)
    if len(markdown.strip()) >= MINIMUM_CHARACTERS:
        return _with_weak_pages_read(pdf_path, pages) + _pages_without_text(pdf_path)
    # No text layer: a scan, or an empty file. Refusing here was right and left
    # the report unread; reading the image is the recovery. It happens only if
    # the reviewer named a backend, because an OCR service is a third party and
    # sending it a paper is their decision, not a consequence of the PDF.
    try:
        read = ocr_pdf(pdf_path)
    except OCRUnavailable as exc:
        raise DocumentTextUnavailable(
            f"{pdf_path.name} yielded only {len(markdown.strip())} characters of text — a scanned image "
            f"or an empty file, not a readable full text; {exc}") from exc
    return OCR_MARKER + OCR_READER_MARKER.format(reader=marker_safe(read.reader)) + read.text


def _whole_by_ocr(pdf_path: Path) -> str:
    """Every page read by OCR, page by page, marked as OCR. The text layer is not a fallback:
    the reviewer asked for OCR, and a text that silently came from elsewhere would say it did."""
    try:
        read = ocr_whole(pdf_path)
    except OCRUnavailable as exc:
        raise DocumentTextUnavailable(
            f"{pdf_path.name} was to be read wholly by OCR (KHERAD_OCR_ALL=1) and could not be: {exc}; "
            "unset KHERAD_OCR_ALL to read its text layer") from exc
    return OCR_MARKER + OCR_READER_MARKER.format(reader=marker_safe(read.reader)) + read.text


#: Heads the pages of a text PDF that were pictures, read (or not) apart from the rest.
IMAGE_PAGES_MARKER = "<!-- kherad: pages {pages} carry no text layer (page images) and {what} -->"


def _pages_without_text(pdf_path: Path) -> str:
    """The pages of a text PDF that are pictures, read by OCR if the reviewer named a backend.

    OCR used to run only when the whole document yielded no text, so a paper
    with one scanned page -- or a results table pasted as an image -- was read
    as complete without it, and nothing said so. Now those pages are found
    one by one. Read, they are appended, marked as OCR; unread, the text says
    so in plain words, so an assessor knows the document it has is incomplete.
    """
    from kherad.infrastructure.vision import image_only_pages
    try:
        pages = image_only_pages(pdf_path)
    except Exception:
        return ""
    if not pages:
        return ""
    named = ", ".join(str(n + 1) for n in pages)
    try:
        read = ocr_pages(pdf_path, pages)
    except OCRUnavailable as exc:
        return ("\n\n" + IMAGE_PAGES_MARKER.format(pages=named, what="were not read") + "\n"
                f"[Pages {named} of this document are images without a text layer and were not read "
                f"({str(exc)[:160]}). This text is incomplete.]\n")
    return ("\n\n" + IMAGE_PAGES_MARKER.format(pages=named, what="were read by OCR; quoted spans are weaker evidence")
            + "\n" + read + "\n")


def markdown_path_for(artifact_path: Path) -> Path:
    return artifact_path.with_suffix(".md")


def ocr_markdown_path_for(artifact_path: Path) -> Path:
    """Where a PDF read wholly by OCR (``KHERAD_OCR_ALL``) is cached, apart from its text-layer conversion."""
    return artifact_path.with_suffix(".ocr.md")


@dataclass(frozen=True)
class DocumentText:
    artifact_path: Path
    text_path: Path         #: the file whose contents ``text`` is — the artifact itself, or its Markdown
    text: str
    text_sha256: str
    converted: bool         #: True when the text is a conversion of a PDF
    #: True when that conversion is OCR of a scan rather than the PDF's own
    #: text. A character OCR misread is a quotation a verifier will not find,
    #: and one it invented is a quotation it might, so a reader that weighs
    #: evidence needs to know which it has.
    ocr: bool = False
    #: What read it, when ``ocr``: the backend and its model, or None for a
    #: conversion cached before that was recorded.
    ocr_reader: str | None = None


def ocr_reader(text: str) -> str | None:
    """What read an OCR conversion, from the line under its marker; None if it does not say."""
    if not text.startswith(OCR_MARKER):
        return None
    match = _OCR_READER.fullmatch(text[len(OCR_MARKER):].split("\n", 1)[0])
    return match.group(1) if match else None


def document_text(artifact_path: str | Path, *, refresh: bool = False) -> DocumentText:
    """The readable text of an artifact, converting a PDF to Markdown once.

    The Markdown is cached beside the PDF and reused while it is newer than the
    PDF; ``refresh`` forces a new conversion. A JATS or HTML file is converted on
    every read, because that is cheap, so its text is always the current reader's.
    """
    path = Path(artifact_path)
    if not path.is_file():
        raise DocumentTextUnavailable(f"{path} does not exist")
    suffix = path.suffix.lower()
    if suffix == PDF_SUFFIX or path.read_bytes()[:5] == b"%PDF-":
        target = ocr_markdown_path_for(path) if settings().ocr.whole else markdown_path_for(path)
        if refresh or not target.is_file() or target.stat().st_mtime < path.stat().st_mtime:
            target.write_text(pdf_to_markdown(path), encoding="utf-8")
        text = target.read_text(encoding="utf-8")
        return DocumentText(path, target, text, hashlib.sha256(text.encode("utf-8")).hexdigest(), True,
                            ocr=text.startswith(OCR_MARKER), ocr_reader=ocr_reader(text))
    if suffix not in TEXT_SUFFIXES and b"\x00" in path.read_bytes()[:4096]:
        raise DocumentTextUnavailable(f"{path.name} is a binary file of an unsupported kind; it was not read as text")
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".xml", ".html", ".htm"} and is_markup(text):
        # JATS or HTML: read as the text it marks up, written beside it like a PDF's
        # conversion so it can be inspected. The assessor and the verifier see the same
        # words because both come through here. Converting markup takes milliseconds, so
        # it is done on every read and the file rewritten when it differs: a text cached
        # by an older reader -- one that dropped PMC's tables, say -- is never served.
        target = path.with_name(path.name + ".md")
        converted = markup_to_text(text)
        if refresh or not target.is_file() or target.read_text(encoding="utf-8") != converted:
            target.write_text(converted, encoding="utf-8")
        return DocumentText(path, target, converted, hashlib.sha256(converted.encode("utf-8")).hexdigest(), True)
    return DocumentText(path, path, text, hashlib.sha256(text.encode("utf-8")).hexdigest(), False)


def read_document(artifact_path: str | Path) -> str:
    """The text alone — what the tools and verifiers pass to an evaluator."""
    return document_text(artifact_path).text


#: Heads the section of an extraction text that a vision model transcribed from
#: page images. Everything after it is weaker evidence than the text layer above.
VISUAL_MARKER = ("<!-- kherad: the tables and figures below were transcribed by a vision model from the "
                 "PDF's page images; values quoted from them are weaker evidence -->")


@dataclass(frozen=True)
class ExtractionText:
    text: str
    #: Where the vision transcription starts in ``text``, or None when there is none.
    visual_from: int | None = None
    visual_pages: int = 0


def extraction_text(artifact_path: str | Path, *, transcribe: bool = True) -> ExtractionText:
    """What extraction reads: the document's text, and its tables and figures read as images.

    The second part exists only when ``KHERAD_VISION_TABLES=1`` and the
    artifact is a PDF with a text layer (a scan read by OCR is already all
    image). It is cached beside the PDF as ``<name>.visual.md``, so a report is
    sent to the model once. If the model cannot read it, extraction goes on
    from the text layer alone, as it did before the option existed.

    ``transcribe=False`` uses a transcription only if one is already cached,
    and never calls the model: for re-reading what an extraction read.
    """
    from kherad.infrastructure import vision
    path = Path(artifact_path)
    doc = document_text(path)
    # Page images exist only for a PDF. A JATS or HTML full text is "converted"
    # too, and PyMuPDF will open it as text and paginate it -- which sent plain
    # text to the vision model and marked it weaker evidence than it is.
    is_pdf = path.suffix.lower() == PDF_SUFFIX or path.read_bytes()[:5] == b"%PDF-"
    if not vision.tables_enabled() or not doc.converted or doc.ocr or not is_pdf:
        return ExtractionText(doc.text)
    cache = path.with_suffix(".visual.md")
    if not cache.is_file() or cache.stat().st_mtime < path.stat().st_mtime:
        if not transcribe:
            return ExtractionText(doc.text)
        try:
            pages, left = vision.visual_plan(path)
            read = vision.reader_factory().read_pages(path, pages) if pages else ""
            if read and left:
                read += (f"\n\n<!-- kherad: pages {', '.join(str(n + 1) for n in left)} also hold tables or "
                         "figures and were not transcribed (KHERAD_VISION_MAX_PAGES) -->")
            cache.write_text(read, encoding="utf-8")
        except vision.VisionUnavailable:
            return ExtractionText(doc.text)
    visual = cache.read_text(encoding="utf-8")
    if not visual.strip():
        return ExtractionText(doc.text)
    head = doc.text + "\n\n" + VISUAL_MARKER + "\n"
    return ExtractionText(head + visual, len(head), visual.count("<!-- kherad: page "))


def read_for_extraction(artifact_path: str | Path) -> str:
    return extraction_text(artifact_path).text
