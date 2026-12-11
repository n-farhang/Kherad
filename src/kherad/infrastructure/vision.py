"""Reading PDF pages as images with a vision-language model.

Two uses, both opt-in. As an OCR backend (``KHERAD_OCR=vision``) it reads a
scanned PDF that has no text layer. For extraction (``KHERAD_VISION_TABLES=1``)
it reads only the pages that hold tables or figures, because a PDF's text layer
flattens a table into a run of numbers and carries nothing of a figure but its
caption, and those are where the values an extraction form asks for are.

The model is the reviewer's to choose: ``KHERAD_VISION_LLM_MODEL`` and its
``_BASE_URL``/``_API_KEY``, or the review's own model when those are unset. A
model served on this machine keeps the paper here; one served elsewhere is a
third party, which is why nothing runs without the setting being made.

A transcription is weaker evidence than a text layer. A digit the model misread
is a value no verifier will catch, and one it invented is a quotation a verifier
might find. Every page it produced is marked as such where the text is stored,
and a field whose evidence was found only there says so.
"""
from __future__ import annotations

import base64
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from kherad.infrastructure.config import config
from kherad.infrastructure.config import settings as runtime_settings
from kherad.infrastructure.llm import LLMSettings
from kherad.infrastructure.prompts import prompts

#: Pages a single read may send. A long appendix is not worth an hour of a local GPU.
MAX_PAGES = 40
#: Pages with tables or figures that extraction may send per report, tables
#: first. Six, chosen first-pages-first, left most results tables unread on
#: real reports; ``KHERAD_VISION_MAX_PAGES`` changes it.
MAX_VISUAL_PAGES = config().runtime.vision.max_pages
#: About 1750 px on the long edge of an A4 page: within what current vision
#: models take (olmOCR renders 1024-2048 px), and a rotated results table read
#: at it came back with every one of its 295 numbers right.
DPI = 150
#: Which model, asked with which prompt: a transcription is cached beside the
#: PDF, and the marker is the only record of how it was made that travels with it.
PAGE_MARKER = ("<!-- kherad: page {page} transcribed by a vision model ({model}, {prompt}); "
               "quoted values are weaker evidence -->")
#: Beside PAGE_MARKER: how the transcription's numbers compare with the page's text layer.
NUMBERS_NOTE = "<!-- kherad: numbers on page {page}: {note} -->"
FAILED_MARKER = "<!-- kherad: page {page} could not be transcribed: {reason} -->"
#: A page whose text layer is richer than this is anchored: its text goes with the image.
#: The least a page's transcription is allowed, whatever the deployment's budget for an answer: a page of
#: tables runs to a few thousand tokens where a screening answer runs to a few hundred.
MIN_OUTPUT_TOKENS = 4000
#: The most a page is allowed when its reply is cut off and asked for again. A model that drafts a page in its
#: reasoning before it writes it needs the page twice over; what runs past this is a loop, not a page.
MAX_PAGE_TOKENS = 16_000
ANCHOR_MIN_CHARS = 50
ANCHOR_MAX_CHARS = 8000

#: What the vision model is asked, from ``vision.prompt.yaml`` beside this module.
PROMPTS = prompts("vision")
PROMPT = PROMPTS.text("transcribe")
ANCHOR = PROMPTS.text("anchor")
#: Added to PROMPT when the whole document is read page by page (``KHERAD_OCR_ALL``).
WHOLE_PAGE = PROMPTS.text("whole_page")


class VisionUnavailable(RuntimeError):
    """No vision model is configured, or it could not read the page."""


class VisionCutOff(VisionUnavailable):
    """The reply ran into its output budget. With more room the same page may be read."""

    def __init__(self, message: str, text: str = "") -> None:
        super().__init__(message)
        #: What had been written when the budget ran out: nothing, where it all went on reasoning.
        self.text = text


def vision_settings() -> LLMSettings | None:
    settings = LLMSettings.from_env(persona="vision", prefix="KHERAD_VISION") or LLMSettings.from_env()
    return replace(settings, persona="vision") if settings else None


class VisionReader:
    """Transcribes rendered PDF pages through an OpenAI-compatible chat endpoint."""

    def __init__(self, settings: LLMSettings, client: Any = None, whole_document: bool = False) -> None:
        self.settings = settings
        self._client = client
        #: Each page is part of the document's whole text, not a table appended to its text layer:
        #: the model is asked for the headings too, and to leave out the running heads.
        self.whole_document = whole_document

    @classmethod
    def from_env(cls, whole_document: bool = False) -> "VisionReader":
        settings = vision_settings()
        if settings is None:
            raise VisionUnavailable("no vision model is configured; set KHERAD_VISION_LLM_MODEL "
                                    "or the review's KHERAD_LLM_MODEL")
        return cls(settings, whole_document=whole_document)

    def _chat(self) -> Any:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.settings.base_url, api_key=self.settings.api_key,
                                  max_retries=self.settings.max_retries)
        return self._client

    def budget(self) -> int:
        """The output tokens a page is first allowed: the deployment's, and never fewer than a page needs."""
        return max(self.settings.max_output_tokens, MIN_OUTPUT_TOKENS)

    def transcribe(self, png: bytes, anchor: str | None = None, temperature: float = 0,
                   max_tokens: int | None = None) -> str:
        """One page image as text; ``anchor`` is the page's own text layer, when it has one.

        ``max_tokens`` is the room the reply is given, ``budget()`` unless said. A call
        given more room is given the time in proportion: the deployment's timeout is
        for a reply of the first size.

        Anchoring is olmOCR's "document anchoring" (arXiv 2502.18443): given the
        characters the PDF already carries, a model copies them instead of
        guessing at small type, and is less inclined to complete a sentence it
        cannot see.
        """
        from kherad.infrastructure.llm import sanitize_untrusted
        image = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        text = PROMPT + ("\n\n" + WHOLE_PAGE if self.whole_document else "")
        if anchor and len(anchor.strip()) >= ANCHOR_MIN_CHARS:
            layer, _ = sanitize_untrusted(anchor, ANCHOR_MAX_CHARS)
            text += "\n\n" + ANCHOR + "\n<page_text_layer>\n" + layer + "\n</page_text_layer>"
        room = max_tokens or self.budget()
        try:
            response = self._chat().chat.completions.create(
                model=self.settings.model, temperature=temperature,
                max_tokens=room, timeout=self.settings.timeout * room / self.budget(),
                messages=[{"role": "user", "content": [{"type": "text", "text": text},
                                                        {"type": "image_url", "image_url": {"url": image}}]}],
                # Sent only where the deployment set one, as for the evaluators (chat_request).
                **({"reasoning_effort": self.settings.reasoning_effort} if self.settings.reasoning_effort else {}),
                **(self.settings.extra or {}))
        except Exception as exc:
            raise VisionUnavailable(f"the vision model could not read the page: {type(exc).__name__}: {exc}") from exc
        choice = response.choices[0] if response.choices else None
        # No finish reason at all is a reply the server may have cut off without
        # saying so (Ollama, when its runner stops early), or a server that does
        # not follow the response format; either way the page is not trusted.
        if choice is None:
            raise VisionUnavailable("the vision model's reply was empty")
        if choice.finish_reason == "length":
            raise VisionCutOff(f"the vision model's transcription was cut off at its output budget of {room} tokens",
                               choice.message.content or "")
        if choice.finish_reason is None:
            raise VisionUnavailable("the vision model's reply has no finish reason: it may have been cut off, "
                                    "or the model server does not follow the OpenAI response format")
        return (choice.message.content or "").strip()

    def _read_page(self, png: bytes, layer: str) -> str:
        """A page's transcription, asked again before the page is given up.

        A reply cut off at its budget is asked for again with twice the room, up to
        ``MAX_PAGE_TOKENS``. A model that drafts the page in its reasoning before it
        writes it spends the first budget there and returns nothing, on every page
        with a table, and at the same budget it does so again. A reply cut off while
        repeating itself is a loop, and more room only lengthens it.

        Otherwise the second attempt is at a small temperature, as olmOCR retries: a
        model stuck in a loop at 0 tends to take the same path again.
        """
        last = "no attempt"
        room = self.budget()
        for temperature in (0, 0.2):
            while True:
                try:
                    text = self.transcribe(png, layer, temperature, room)
                except VisionCutOff as exc:
                    last = str(exc)
                    if room >= MAX_PAGE_TOKENS or degenerate(exc.text):
                        break
                    room = min(room * 2, MAX_PAGE_TOKENS)
                    continue
                except VisionUnavailable as exc:
                    last = str(exc)
                    break
                if not text.strip():
                    last = "the transcription was empty"
                elif degenerate(text):
                    last = "the transcription repeated itself"
                else:
                    return text
                break
        raise VisionUnavailable(last)

    def read_pages(self, path: Path, pages: list[int], limit: int | None = None) -> str:
        """The marked transcription of the given 0-based pages, in order.

        A page the model cannot read is marked and skipped, not allowed to cost
        the others theirs. Every page read from a text layer is checked number
        by number against that layer, and the note says which it could not find.
        """
        import pymupdf
        limit = MAX_PAGES if limit is None else limit
        parts, failures = [], []
        with pymupdf.open(str(path)) as doc:
            for number in pages[:limit]:
                page = doc[number]
                layer = page.get_text()
                png = page.get_pixmap(dpi=DPI).tobytes("png")
                try:
                    text = self._read_page(png, layer)
                except VisionUnavailable as exc:
                    failures.append(str(exc))
                    parts.append(FAILED_MARKER.format(page=number + 1, reason=str(exc)[:200]))
                    continue
                parts.append("\n".join([PAGE_MARKER.format(page=number + 1, model=self.settings.ref,
                                                            prompt=PROMPTS.version),
                                         NUMBERS_NOTE.format(page=number + 1, note=numbers_note(text, layer)),
                                         text]))
            skipped = [n + 1 for n in pages[limit:]]
        if failures and len(failures) == len(pages[:limit]):
            raise VisionUnavailable(f"no page could be read: {failures[0]}")
        if skipped:
            parts.append(f"<!-- kherad: pages {', '.join(map(str, skipped))} were not read: "
                         f"the limit is {limit} pages per document -->")
        return "\n\n".join(parts)


def numbers_note(text: str, layer: str) -> str:
    """What the page's text layer says about the numbers a model read off its image."""
    from kherad.domain.grounding import numbers_in, uncorroborated_numbers
    if len(layer.strip()) < ANCHOR_MIN_CHARS:
        return "the page has no text layer to check them against"
    read = numbers_in(text)
    missing = uncorroborated_numbers(text, layer)
    note = f"{len(set(read)) - len(missing)} of {len(set(read))} also in the PDF's text layer"
    if missing:
        shown = ", ".join(missing[:40]) + (" …" if len(missing) > 40 else "")
        note += f"; read from the image alone (a chart, or a misreading): {shown}"
    return note.replace("--", "-")


def degenerate(text: str) -> bool:
    """Whether a transcription has fallen into a loop, as VLM OCR does (olmOCR tests for it)."""
    import re
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 20:
        from collections import Counter
        line, count = Counter(lines).most_common(1)[0]
        if count > len(lines) / 2 and len(line) > 3:
            return True
    return bool(re.search(r"(.{12,200}?)\1{7,}\s*$", text[-6000:], re.S))


_TABLE_CAPTION = r"^\s*(?:table|tab\.)\s*(?:[\dIVX]+|S\d+)[a-z]?\b"
_FIGURE_CAPTION = r"^\s*(?:fig\.?|figure)\s*(?:[\dIVX]+|S\d+)[a-z]?\b"


def page_kind(page: Any) -> str | None:
    """``"table"``, ``"figure"`` or None for one PyMuPDF page.

    A table page is one whose text starts a line with a table caption, or where
    PyMuPDF finds a ruled table of some size, or whose text runs sideways (a
    rotated table -- the layout the text layer garbles worst). A box the size
    of a page number is not a table. A figure page carries a figure caption and
    an image or a drawing; a logo on a title page is an image without one.
    """
    import re
    text = page.get_text()
    area = page.rect.width * page.rect.height or 1
    try:
        ruled = [t for t in page.find_tables().tables
                 if (t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1]) >= 0.03 * area and t.row_count >= 2]
    except Exception:
        ruled = []
    sideways = False
    try:
        lines = [line for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])]
        sideways = sum(1 for line in lines if abs(line["dir"][0]) < 0.5) > max(10, len(lines) // 3)
    except Exception:
        pass
    if ruled or sideways or re.search(_TABLE_CAPTION, text, re.I | re.M):
        return "table"
    if re.search(_FIGURE_CAPTION, text, re.I | re.M) and (page.get_images() or len(page.get_drawings()) >= 20):
        return "figure"
    return None


def max_visual_pages() -> int:
    return runtime_settings().vision.max_pages


def visual_plan(path: Path, limit: int | None = None) -> tuple[list[int], list[int]]:
    """``(chosen, left)``: the 0-based pages to read, tables before figures, and those over the limit."""
    import pymupdf
    limit = limit or max_visual_pages()
    tables, figures = [], []
    with pymupdf.open(str(path)) as doc:
        for number, page in enumerate(doc):
            kind = page_kind(page)
            (tables if kind == "table" else figures if kind == "figure" else []).append(number)
    ranked = tables + figures
    return sorted(ranked[:limit]), sorted(ranked[limit:])


def visual_pages(path: Path, limit: int | None = None) -> list[int]:
    """Pages that hold a table or a figure, tables first, in page order."""
    return visual_plan(path, limit)[0]


def image_only_pages(path: Path, min_chars: int = 80) -> list[int]:
    """0-based pages that are a picture with (almost) no text layer: a scanned page, a raster table.

    A blank page has no picture and is not one. Deciding OCR for the whole
    document on its total length missed these: a text PDF with one scanned
    page read as complete, without that page.
    """
    import pymupdf
    found = []
    with pymupdf.open(str(path)) as doc:
        for number, page in enumerate(doc):
            if len(page.get_text().strip()) >= min_chars:
                continue
            area = page.rect.width * page.rect.height or 1
            covered = sum((i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) for i in page.get_image_info())
            if covered >= 0.3 * area:
                found.append(number)
    return found


def read_scanned_pdf(path: Path) -> str:
    """The OCR backend ``KHERAD_OCR=vision``: every page, up to ``MAX_PAGES``."""
    import pymupdf
    with pymupdf.open(str(path)) as doc:
        count = doc.page_count
    # Every page is passed, so the pages over the limit are named as unread.
    return VisionReader.from_env().read_pages(Path(path), list(range(count)))


def read_whole_pdf(path: Path, limit: int | None = None) -> str:
    """Every page of a PDF, text layer or not, one page at a time: ``KHERAD_OCR_ALL`` with ``KHERAD_OCR=vision``.

    Each page is sent with its own text layer as the anchor, where it has one, and the
    model is asked to keep the headings; each comes back under its own page marker.
    """
    import pymupdf
    with pymupdf.open(str(path)) as doc:
        count = doc.page_count
    return VisionReader.from_env(whole_document=True).read_pages(Path(path), list(range(count)), limit)


def tables_enabled() -> bool:
    return runtime_settings().vision.tables


#: Replaced in tests; the reader extraction uses for its visual pages.
reader_factory: Callable[[], VisionReader] = VisionReader.from_env
