"""Reading a PDF that carries no text layer.

A scanned paper converts to nothing. The document reader already refuses that
rather than handing an evaluator a page of noise, which is the right refusal
and leaves the report unread. This is the recovery step: recognise the image
and read it.

Nothing here runs unless a backend is named. That is deliberate and it is not
only about dependency weight. An OCR service is a third party, and sending it
a paper means sending someone else's copyrighted full text out of this machine
-- a decision for the person running the review, taken once and visibly, never
a default that happens because a PDF happened to be scanned. ``KHERAD_OCR``
is that decision:

    KHERAD_OCR=paddle          # local, no document leaves the machine
    KHERAD_OCR=mistral         # sends the PDF to Mistral; needs MISTRAL_API_KEY
    KHERAD_OCR=vision          # a vision-language model reads the page images;
                                 # local when KHERAD_VISION_LLM_BASE_URL (or the
                                 # review's model) is served on this machine
    KHERAD_OCR=my.module:read  # anything callable as (Path) -> str

By default OCR reads only what the text layer cannot give: a scanned PDF, the
pages of a text PDF that are pictures, and the pages whose conversion plainly
failed (``page_quality``: text lost, or glyphs that do not spell words), each
read in its place while the other pages keep the converter's text. ``KHERAD_OCR_ALL=1`` reads every page of every PDF
with the backend, one page at a time, and sets the text layer aside -- as
AgentSLR reads full texts. The result is OCR text and is marked as such.

Text that came from OCR is not the same evidence as text extracted from a PDF.
A character the model misread is a quotation a verifier will not find, and a
character it invented is one it might. Every reader is told which it has, so a
span verified against OCR output can be weighed as the weaker guarantee it is.

And by what. Each backend names what read the text -- for Mistral the model
the service reports using, since ``mistral-ocr-latest`` is an alias that moves
-- and the name is written into the cached conversion and the retrieval entry.
"""
from __future__ import annotations

import functools
import importlib
import threading
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

from kherad.infrastructure.config import config, settings

#: Below this a conversion has produced no usable prose. Shared with the PDF
#: reader so "did extraction work" and "did OCR work" ask the same question.
MINIMUM_CHARACTERS = 200


class OCRUnavailable(RuntimeError):
    """No OCR backend is configured, or the configured one cannot run."""


class OcrRead(NamedTuple):
    """Text read off a page image, and what read it.

    ``reader`` names the backend and, where it has one, the model and its
    version -- the model a service says it used, not only the alias it was
    asked for, because ``mistral-ocr-latest`` names a different model from
    one month to the next and a misread character is that model's.
    """

    text: str
    reader: str


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "version unknown"


@functools.cache
def _paddle_engine():
    """One engine per process: loading the models takes seconds, and
    ``ocr_pages`` calls the backend once per page."""
    from paddleocr import PaddleOCR  # noqa: WPS433 — optional, heavy, imported on use
    return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)


#: A Paddle predictor is not safe to call from two threads at once, and two
#: reviews' runs can each reach a scanned PDF.
_PADDLE_LOCK = threading.Lock()


def _paddle(path: Path) -> OcrRead:
    with _PADDLE_LOCK:
        pages = _paddle_engine().ocr(str(path)) or []
    lines: list[str] = []
    for page in pages:
        for entry in page or []:
            text = (entry[1] or [None])[0] if len(entry) > 1 else None
            if text:
                lines.append(str(text))
    return OcrRead("\n".join(lines), f"paddle, paddleocr {_version('paddleocr')}")


def _mistral(path: Path) -> OcrRead:
    try:  # mistralai 2+ moved the client; 1.x exported it at the top level
        from mistralai.client import Mistral  # noqa: WPS433 — optional, imported on use
    except ImportError:
        from mistralai import Mistral  # type: ignore[no-redef,attr-defined]  # noqa: WPS433

    key = settings().ocr.mistral_key
    if not key:
        raise OCRUnavailable("KHERAD_OCR=mistral needs MISTRAL_API_KEY")
    client = Mistral(api_key=key)
    asked = config().runtime.ocr.mistral_model
    # Visible to this key's user only, not the whole Mistral workspace, where
    # the client can say so (mistralai 2+); deleted again below either way.
    import inspect
    private = {"visibility": "user"} if "visibility" in inspect.signature(client.files.upload).parameters else {}
    uploaded = client.files.upload(file={"file_name": path.name, "content": path.read_bytes()}, purpose="ocr",
                                   **private)
    try:
        signed = client.files.get_signed_url(file_id=uploaded.id, expiry=1)
        response = client.ocr.process(model=asked,
                                      document={"type": "document_url", "document_url": signed.url})
    finally:
        # The paper was sent to be read, not stored: left there, every scanned
        # full text the review ever OCR'd would sit in the Mistral account.
        try:
            client.files.delete(file_id=uploaded.id)
        except Exception:  # a failed clean-up must not lose the text just read
            pass
    text = "\n\n".join(page.markdown for page in getattr(response, "pages", []) if getattr(page, "markdown", None))
    # The model the service used, which an alias does not say; the alias too when they differ.
    used = str(getattr(response, "model", None) or asked)
    return OcrRead(text, f"mistral, model {used}" + (f" (asked for {asked})" if used != asked else ""))


def _vision(path: Path) -> OcrRead:
    # A vision-language model reading the page images; see infrastructure/vision.py.
    # Each page it reads is marked with the model and prompt as well (vision.PAGE_MARKER).
    from kherad.infrastructure.vision import PROMPTS, VisionUnavailable, read_scanned_pdf, vision_settings
    try:
        text = read_scanned_pdf(path)
    except VisionUnavailable as exc:
        raise OCRUnavailable(str(exc)) from exc
    model = vision_settings()
    return OcrRead(text, f"vision, model {model.ref if model else 'unknown'}, prompt {PROMPTS.version}")


#: The built-in backends, each saying what read the text. A ``module:function``
#: backend returns the text alone and is named by what ``KHERAD_OCR`` says.
BACKENDS: dict[str, Callable[[Path], OcrRead]] = {"paddle": _paddle, "mistral": _mistral, "vision": _vision}


def configured_backend() -> Callable[[Path], OcrRead | str] | None:
    """The backend ``KHERAD_OCR`` names, or None when the reviewer named none."""
    name = settings().ocr.backend or ""
    if not name:
        return None
    if name in BACKENDS:
        return BACKENDS[name]
    module_name, separator, attribute = name.partition(":")
    if not separator:
        raise OCRUnavailable(
            f"unknown OCR backend {name!r}; use one of {sorted(BACKENDS)} or module:function")
    try:
        return getattr(importlib.import_module(module_name), attribute)
    except Exception as exc:
        raise OCRUnavailable(f"OCR backend {name!r} could not be loaded: {exc}") from exc


def _read(backend: Callable[[Path], OcrRead | str], path: Path) -> OcrRead:
    """What ``backend`` read from ``path``, named. A plain string is a ``module:function`` backend's."""
    result = backend(path)
    if isinstance(result, OcrRead):
        return result
    return OcrRead(result, settings().ocr.backend or "unnamed backend")


def ocr_pdf(path: Path) -> OcrRead:
    """The text of a scanned PDF, and what read it. Raises ``OCRUnavailable`` if it cannot read it."""
    backend = configured_backend()
    if backend is None:
        raise OCRUnavailable(
            "no OCR backend is configured; set KHERAD_OCR to read scanned PDFs "
            f"(one of {sorted(BACKENDS)}, or module:function)")
    try:
        read = _read(backend, Path(path))
    except OCRUnavailable:
        raise
    except Exception as exc:
        raise OCRUnavailable(f"OCR failed on {Path(path).name}: {type(exc).__name__}: {exc}") from exc
    text = read.text
    if len((text or "").strip()) < MINIMUM_CHARACTERS:
        raise OCRUnavailable(
            f"OCR read only {len((text or '').strip())} characters from {Path(path).name}; "
            "not a readable full text")
    return read


def ocr_whole(path: Path) -> OcrRead:
    """Every page of a PDF read by the backend, one page at a time, its text layer set aside (``KHERAD_OCR_ALL``).

    The vision backend is asked for the article's headings as Markdown headings, and
    gives each page under its own marker; any other backend is given one page at a
    time, as for pages without a text layer. Raises ``OCRUnavailable`` if it cannot.
    """
    backend = configured_backend()
    if backend is None:
        raise OCRUnavailable("KHERAD_OCR_ALL=1 reads every page by OCR and no OCR backend is configured; "
                             f"set KHERAD_OCR as well (one of {sorted(BACKENDS)}, or module:function)")
    path = Path(path)
    if backend is _vision:
        from kherad.infrastructure.vision import PROMPTS, VisionUnavailable, read_whole_pdf, vision_settings
        try:
            text = read_whole_pdf(path)
        except VisionUnavailable as exc:
            raise OCRUnavailable(str(exc)) from exc
        model = vision_settings()
        reader = f"vision, model {model.ref if model else 'unknown'}, prompt {PROMPTS.version}, every page"
    else:
        import pymupdf
        with pymupdf.open(str(path)) as doc:
            count = doc.page_count
        text = ocr_pages(path, list(range(count)))
        reader = f"{settings().ocr.backend}, every page"
    if len(text.strip()) < MINIMUM_CHARACTERS:
        raise OCRUnavailable(f"OCR read only {len(text.strip())} characters from {path.name}; "
                             "not a readable full text")
    return OcrRead(text, reader)


def marker_safe(reader: str) -> str:
    """``reader`` as it may sit inside an HTML comment on one line.

    A model name comes from a third-party service's answer; one that closed the
    comment or broke the line would put text into the document an assessor reads.
    """
    return " ".join(reader.replace("-->", "").split())


def ocr_pages(path: Path, pages: list[int]) -> str:
    """The text of some pages of a PDF (0-based), each headed by its page number.

    For a text PDF with a few pages that are pictures -- a scanned page, a table
    pasted as an image. The vision backend reads them in place, checking what
    it can; any other backend is given a one-page PDF per page.
    """
    backend = configured_backend()
    if backend is None:
        raise OCRUnavailable("no OCR backend is configured; set KHERAD_OCR to read pages without a text layer")
    if backend is _vision:
        from kherad.infrastructure.vision import VisionReader, VisionUnavailable
        try:
            return VisionReader.from_env().read_pages(Path(path), pages)
        except VisionUnavailable as exc:
            raise OCRUnavailable(str(exc)) from exc
    import tempfile

    import pymupdf
    parts = []
    with pymupdf.open(str(path)) as doc, tempfile.TemporaryDirectory() as tmp:
        for number in pages:
            single = pymupdf.open()
            single.insert_pdf(doc, from_page=number, to_page=number)
            target = Path(tmp) / f"page-{number + 1}.pdf"
            single.save(str(target))
            try:
                read = _read(backend, target)
            except Exception as exc:
                raise OCRUnavailable(f"OCR failed on page {number + 1} of {Path(path).name}: {exc}") from exc
            parts.append(f"<!-- kherad: page {number + 1} recovered by OCR ({marker_safe(read.reader)}) -->\n"
                         f"{read.text}")
    return "\n\n".join(parts)
