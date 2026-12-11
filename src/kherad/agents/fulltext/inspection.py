"""Whether what arrived is a readable copy of the record's paper.

Content sniffing and identity matching: what kind of document the bytes are, a
publisher's paywall page saved as a PDF, a truncated download, too little text
to assess, or another article altogether. Mechanical checks with correct
answers, so no model; a copy the reviewer supplied is flagged rather than
thrown away, because their choice is itself evidence.
"""
from __future__ import annotations

import re
from typing import Any

PDF_MAGIC = b"%PDF-"
MIN_PDF_BYTES = 8_000
MIN_TEXT_CHARS = 1_500

# A publisher interstitial is usually HTML that says one of these.
PAYWALL_MARKERS = (
    "institutional login", "purchase pdf", "get access", "subscribe to",
    "sign in to read", "access through your institution", "buy article",
    "this content is only available", "paywall", "rent this article",
)


def classify(data: bytes, content_type: str | None = None) -> str:
    if not data:
        return "empty"
    head = data[:2048].lstrip()
    if data.startswith(PDF_MAGIC) or b"%PDF-" in data[:1024]:
        return "pdf"
    lowered = head[:512].lower()
    if lowered.startswith(b"<!doctype html") or lowered.startswith(b"<html") or b"<html" in lowered:
        return "html"
    if lowered.startswith(b"<?xml") or lowered.startswith(b"<"):
        return "xml"
    try:
        data[:4096].decode("utf-8")
    except UnicodeDecodeError:
        return "binary"
    return "text"


def _text_of(data: bytes, kind: str) -> str:
    if kind == "binary":
        return ""
    if kind == "pdf":
        # The PDF's text layer, so a PDF can be checked against the record like
        # any other document; a scanned image yields nothing and says so.
        try:
            import pymupdf
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                return "\n".join(page.get_text() for page in doc)
        except Exception:
            return ""
    try:
        return data.decode("utf-8", errors="replace")
    except Exception:
        return ""


def identity_matches(text: str, record: dict[str, Any]) -> bool | None:
    """Whether the document is plausibly the record's paper. ``None`` if undecidable."""
    if not text:
        return None
    lowered = text.lower()
    doi = (record.get("doi") or "").lower().strip()
    if doi and doi in lowered:
        return True
    title = re.sub(r"[^a-z0-9 ]", " ", (record.get("title") or "").lower())
    title = re.sub(r"\s+", " ", title).strip()
    if len(title) >= 25:
        head = " ".join(title.split()[:8])
        if head and head in re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", lowered)):
            return True
        return False if doi or len(title) >= 40 else None
    return None


def inspect(data: bytes, content_type: str | None, record: dict[str, Any]) -> tuple[str, str, str]:
    """Classify what arrived.

    Returns ``(outcome, reason, severity)``. ``severity`` is ``fatal`` when the
    content cannot be a full text whoever supplied it, and ``suspect`` when it
    is merely doubtful, which a reviewer's own file is allowed to be.
    """
    outcome, reason, severity, _, _ = examine(data, content_type, record)
    return outcome, reason, severity


def examine(data: bytes, content_type: str | None, record: dict[str, Any]
            ) -> tuple[str, str, str, dict[str, Any] | None, dict[str, Any] | None]:
    """``inspect``, plus what the document says it is and whether that is the record.

    The last two are ``None`` for anything that is not a readable full text.
    """
    from kherad.agents.fulltext.details import document_details, identity
    kind = classify(data, content_type)
    size = len(data)
    if kind == "empty":
        return "unusable", "the response was empty", "fatal", None, None
    if kind == "html":
        text = _text_of(data, kind).lower()
        if any(marker in text for marker in PAYWALL_MARKERS):
            return "access_denied", "the response is a publisher access page, not the full text", "fatal", None, None
        return "unusable", "the response is an HTML page, not a full-text document", "fatal", None, None
    if kind == "pdf" and size < MIN_PDF_BYTES:
        return "unusable", f"the PDF is only {size} bytes, too small to be a full text", "suspect", None, None
    text = _text_of(data, kind)
    if kind == "pdf" and len(text.strip()) < MIN_TEXT_CHARS:
        return "unusable", (f"the PDF has {len(text.strip())} characters of extractable text — a scanned image "
                            "or an empty file; the agents cannot read it"), "suspect", None, None
    if len(text.strip()) < MIN_TEXT_CHARS:
        return ("unusable", f"only {len(text.strip())} characters of text, shorter than a full text usually is",
                "suspect", None, None)
    details = document_details(data, text)
    match = identity(details, record, data, text)
    if match["status"] == "mismatch":
        return "wrong_document", f"not this record's paper: {match['reason']}", "suspect", details, match
    return ("obtained", "text" if match["status"] == "unconfirmed" else "text, identity confirmed",
            "ok", details, match)
