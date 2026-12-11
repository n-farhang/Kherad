"""KHERAD_OCR_ALL: every page of a PDF read by OCR, page by page, even where it carries text.

The default is unchanged -- a PDF with a text layer is read from it -- and text
read this way is OCR text, marked as such, because quotation verification
weighs it as the weaker guarantee. No network: every reader is injected.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

from kherad.infrastructure import documents, ocr, vision
from kherad.infrastructure.config import settings
from kherad.infrastructure.llm import LLMSettings

LAYER = "The text layer of page {n}: participants wore a wrist accelerometer for seven days. " * 4


def text_pdf(path: Path, pages: int) -> Path:
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        doc.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 780), LAYER.format(n=n), fontsize=9)
    doc.save(str(path))
    return path


class Chat:
    """A chat endpoint that answers every page with a transcription naming it, and keeps what it was sent."""

    def __init__(self):
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.prompts.append(request["messages"][0]["content"][0]["text"])
        page = len(self.prompts)
        reply = f"## Results\n\nPage {page} as the image shows it: 376 confirmed cases were reported in this outbreak."
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=reply))])


def _page_reader(path):
    """A module:function backend: one page in, its text out."""
    return f"OCR of a single page ({pymupdf.open(str(path)).page_count} page): 376 confirmed cases. " * 3


def _explode(path):
    raise AssertionError("OCR must not run unless KHERAD_OCR_ALL or a missing text layer asks for it")


class WholeDocumentOCR(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.pdf = text_pdf(Path(self.tmp.name) / "paper.pdf", 3)
        environment = patch.dict(os.environ, {"KHERAD_OCR": "", "KHERAD_OCR_ALL": ""})
        environment.start(); self.addCleanup(environment.stop)

    def test_off_by_default_and_a_text_pdf_never_reaches_ocr(self):
        self.assertFalse(settings().ocr.whole)
        os.environ["KHERAD_OCR"] = f"{__name__}:_explode"
        document = documents.document_text(self.pdf)
        self.assertFalse(document.ocr)
        self.assertIn("The text layer of page 2", document.text)
        self.assertEqual(document.text_path, self.pdf.with_suffix(".md"))

    def test_the_switch_is_a_switch(self):
        from kherad.infrastructure.config import ConfigError
        os.environ["KHERAD_OCR_ALL"] = "yes"
        with self.assertRaises(ConfigError):
            settings()

    def test_every_page_is_read_by_the_vision_model_one_at_a_time_with_its_headings(self):
        os.environ.update(KHERAD_OCR="vision", KHERAD_OCR_ALL="1")
        chat = Chat()
        model = LLMSettings(model="local-vision", base_url="http://127.0.0.1:1/v1", api_key="k")
        with patch.object(vision, "vision_settings", lambda: model), \
                patch.object(vision.VisionReader, "_chat", lambda self: chat):
            document = documents.document_text(self.pdf)
        self.assertEqual(len(chat.prompts), 3, "one call per page")
        self.assertTrue(all(vision.WHOLE_PAGE in prompt for prompt in chat.prompts))
        self.assertTrue(all("<page_text_layer>" in prompt for prompt in chat.prompts), "each page is anchored")
        self.assertTrue(document.ocr, "text read by OCR must say so: its quotes are the weaker guarantee")
        self.assertEqual(document.ocr_reader,
                         f"vision, model {model.ref}, prompt {vision.PROMPTS.version}, every page")
        self.assertTrue(document.text.startswith(documents.OCR_MARKER))
        for page in (1, 2, 3):
            self.assertIn(f"<!-- kherad: page {page} transcribed by a vision model", document.text)
        self.assertEqual(document.text.count("## Results"), 3, "the headings the model gives are kept")
        self.assertNotIn("The text layer of page", document.text.split("-->\n## Results", 1)[1],
                         "the text layer is an anchor for the model, not part of the text")

    def test_another_backend_is_given_one_page_at_a_time(self):
        os.environ.update(KHERAD_OCR=f"{__name__}:_page_reader", KHERAD_OCR_ALL="1")
        document = documents.document_text(self.pdf)
        self.assertTrue(document.ocr)
        self.assertEqual(document.ocr_reader, f"{__name__}:_page_reader, every page")
        for page in (1, 2, 3):
            self.assertIn(f"<!-- kherad: page {page} recovered by OCR ({__name__}:_page_reader) -->", document.text)
        self.assertEqual(document.text.count("(1 page)"), 9)

    def test_the_two_readings_are_cached_apart(self):
        plain = documents.document_text(self.pdf)
        os.environ.update(KHERAD_OCR=f"{__name__}:_page_reader", KHERAD_OCR_ALL="1")
        whole = documents.document_text(self.pdf)
        self.assertEqual(whole.text_path, self.pdf.with_suffix(".ocr.md"))
        self.assertNotEqual(plain.text_path, whole.text_path)
        os.environ["KHERAD_OCR_ALL"] = "0"
        again = documents.document_text(self.pdf)
        self.assertFalse(again.ocr)
        self.assertEqual(again.text, plain.text)

    def test_extraction_adds_no_table_transcription_to_text_that_is_already_all_ocr(self):
        os.environ.update(KHERAD_OCR=f"{__name__}:_page_reader", KHERAD_OCR_ALL="1", KHERAD_VISION_TABLES="1")
        with patch.object(vision, "visual_plan", side_effect=AssertionError("no second transcription")):
            read = documents.extraction_text(self.pdf)
        self.assertIsNone(read.visual_from)

    def test_without_a_backend_it_refuses_rather_than_read_the_text_layer(self):
        os.environ["KHERAD_OCR_ALL"] = "1"
        with self.assertRaises(documents.DocumentTextUnavailable) as caught:
            documents.document_text(self.pdf)
        self.assertIn("KHERAD_OCR_ALL=1", str(caught.exception))
        self.assertIn("no OCR backend is configured", str(caught.exception))

    def test_the_page_limit_can_be_raised_for_a_long_document(self):
        os.environ.update(KHERAD_OCR="vision", KHERAD_OCR_ALL="1")
        chat = Chat()
        model = LLMSettings(model="local-vision", base_url="http://127.0.0.1:1/v1", api_key="k")
        with patch.object(vision, "vision_settings", lambda: model), \
                patch.object(vision.VisionReader, "_chat", lambda self: chat), \
                patch.object(vision, "MAX_PAGES", 2):
            limited = ocr.ocr_whole(self.pdf)
        self.assertIn("pages 3 were not read: the limit is 2 pages per document", limited.text)
        with patch.object(vision, "vision_settings", lambda: model), \
                patch.object(vision.VisionReader, "_chat", lambda self: chat):
            self.assertNotIn("were not read", vision.read_whole_pdf(self.pdf, limit=3))


if __name__ == "__main__":
    unittest.main()
