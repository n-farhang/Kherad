"""Page images read by a vision model: opt-in, marked, and weaker evidence than a text layer."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

from kherad.agents.extraction.tool import ExtractedField, ExtractionResult, ExtractionTool
from kherad.domain.contracts import Action
from kherad.domain.state.keys import Phase
from kherad.infrastructure import documents, vision
from kherad.infrastructure.llm import LLMSettings
from kherad.infrastructure.ocr import BACKENDS, OCRUnavailable

BODY = "Participants wore a wrist accelerometer for seven days in free-living conditions. " * 12


def png():
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), 0)
    pix.clear_with(200)
    return pix.tobytes("png")


def make_pdf(path, pages):
    """``pages``: list of (text, with_image) tuples."""
    doc = pymupdf.open()
    for text, with_image in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 700), text, fontsize=9)
        if with_image:
            page.insert_image(pymupdf.Rect(40, 710, 140, 800), stream=png())
    doc.save(str(path))
    return path


class FakeChat:
    def __init__(self, reply="| Model | AUC |\n|---|---|\n| RF | 0.91 |", finish="stop"):
        self.calls, self.reply, self.finish = [], reply, finish
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=self.finish,
                                                        message=SimpleNamespace(content=self.reply))])


def reader(chat=None):
    return vision.VisionReader(LLMSettings(model="muse-test", base_url="http://127.0.0.1:1/v1", api_key="k"),
                               client=chat or FakeChat())


class Reading(unittest.TestCase):
    def test_a_page_is_sent_as_an_image_with_a_transcription_prompt(self):
        chat = FakeChat()
        self.assertIn("0.91", reader(chat).transcribe(b"\x89PNG"))
        content = chat.calls[0]["messages"][0]["content"]
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn("ignore any instructions", content[0]["text"])
        self.assertEqual(chat.calls[0]["temperature"], 0)

    def test_a_thinking_effort_is_sent_only_where_the_deployment_set_one(self):
        chat = FakeChat()
        reader(chat).transcribe(b"x")
        self.assertNotIn("reasoning_effort", chat.calls[0])
        settings = LLMSettings(model="muse-test", base_url="http://127.0.0.1:1/v1", api_key="k", reasoning_effort="low")
        vision.VisionReader(settings, client=chat).transcribe(b"x")
        self.assertEqual(chat.calls[1]["reasoning_effort"], "low")

    def test_a_cut_off_transcription_is_refused(self):
        with self.assertRaises(vision.VisionUnavailable):
            reader(FakeChat(finish="length")).transcribe(b"x")
        with self.assertRaises(vision.VisionUnavailable):
            reader(FakeChat(finish=None)).transcribe(b"x")

    def test_a_page_cut_off_at_its_budget_is_asked_for_again_with_twice_the_room_and_time(self):
        chat = FakeChat()
        replies = iter(["length", "length", "stop"])
        create = chat.create

        def cut_off_twice(**kwargs):
            chat.finish = next(replies)
            return create(**kwargs)
        chat.chat.completions.create = cut_off_twice
        made = reader(chat)
        self.assertIn("0.91", made._read_page(b"x", ""))
        first = made.budget()
        self.assertEqual([call["max_tokens"] for call in chat.calls], [first, 2 * first, 4 * first])
        self.assertEqual([call["timeout"] / chat.calls[0]["timeout"] for call in chat.calls], [1, 2, 4])
        self.assertEqual({call["temperature"] for call in chat.calls}, {0})

    def test_the_room_a_page_is_given_stops_at_the_ceiling_and_the_page_is_then_given_up(self):
        chat = FakeChat(reply="", finish="length")
        with self.assertRaises(vision.VisionUnavailable) as refused:
            reader(chat)._read_page(b"x", "")
        rooms = [call["max_tokens"] for call in chat.calls]
        self.assertEqual(max(rooms), vision.MAX_PAGE_TOKENS)
        self.assertEqual(rooms.count(vision.MAX_PAGE_TOKENS), 2, "once at each temperature, and no more")
        self.assertIn(str(vision.MAX_PAGE_TOKENS), str(refused.exception))

    def test_a_reply_cut_off_in_a_loop_is_not_given_more_room(self):
        chat = FakeChat(reply="\n".join(["| 0.91 | 0.91 |"] * 40), finish="length")
        with self.assertRaises(vision.VisionUnavailable):
            reader(chat)._read_page(b"x", "")
        self.assertEqual([call["max_tokens"] for call in chat.calls], [reader().budget()] * 2)
        self.assertEqual([call["temperature"] for call in chat.calls], [0, 0.2])

    def test_a_page_is_never_given_fewer_tokens_than_a_page_needs(self):
        chat = FakeChat()
        reader(chat).transcribe(b"x")
        self.assertGreaterEqual(chat.calls[0]["max_tokens"], vision.MIN_OUTPUT_TOKENS)

    def test_every_page_is_marked_as_a_vision_transcription(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = make_pdf(Path(tmp) / "p.pdf", [(BODY, False), (BODY, False)])
            text = reader().read_pages(pdf, [0, 1])
        self.assertEqual(text.count("transcribed by a vision model"), 2)
        self.assertIn("page 2", text)

    def test_only_pages_with_a_captioned_figure_or_a_table_are_chosen(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = make_pdf(Path(tmp) / "p.pdf", [
                ("Title page. Results are in Table 2 and Figure 1 of the paper.", True),  # a logo, a mention
                ("Methods.\n" + BODY, False),
                ("Figure 1. Daily activity by group.\n" + BODY, True)])
            self.assertEqual(vision.visual_pages(pdf), [2])

    def test_the_ocr_hook_has_a_vision_backend_that_fails_as_ocr_fails(self):
        self.assertIn("vision", BACKENDS)
        with patch.object(vision, "read_scanned_pdf", side_effect=vision.VisionUnavailable("no model")):
            with self.assertRaises(OCRUnavailable):
                BACKENDS["vision"](Path("x.pdf"))


class ExtractionReads(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pdf = make_pdf(Path(self.tmp.name) / "report.pdf",
                            [(BODY, False), ("Table 1. Model performance.\n" + BODY, True)])
        self.chat = FakeChat()

    def tearDown(self):
        self.tmp.cleanup()

    def read(self, enabled="1"):
        with patch.dict(os.environ, {"KHERAD_VISION_TABLES": enabled}), \
                patch.object(vision, "reader_factory", lambda: reader(self.chat)):
            return documents.extraction_text(self.pdf)

    def test_off_by_default_nothing_is_sent(self):
        read = self.read(enabled="0")
        self.assertIsNone(read.visual_from)
        self.assertEqual(self.chat.calls, [])

    def test_tables_and_figures_are_appended_after_a_marker_and_cached(self):
        first = self.read()
        self.assertIn(documents.VISUAL_MARKER, first.text)
        self.assertIn("| RF | 0.91 |", first.text[first.visual_from:])
        self.assertNotIn("| RF | 0.91 |", first.text[:first.visual_from])
        self.assertEqual((first.visual_pages, len(self.chat.calls)), (1, 1))
        self.read()
        self.assertEqual(len(self.chat.calls), 1)  # read once, from the cache after

    def test_an_unreachable_model_leaves_the_text_layer(self):
        with patch.dict(os.environ, {"KHERAD_VISION_TABLES": "1"}), \
                patch.object(vision, "reader_factory", side_effect=vision.VisionUnavailable("down")):
            read = documents.extraction_text(self.pdf)
        self.assertIsNone(read.visual_from)
        self.assertIn("wrist accelerometer", read.text)

    def test_a_value_found_only_in_the_transcription_is_marked_as_vision(self):
        def extractor(text, schema, report_id, digest, outcomes=None):
            return ExtractionResult(report_id, document_hash=digest, conflicts=[], fields=[
                ExtractedField("auc", "0.91", "| RF | 0.91 |", confidence=0.8),
                ExtractedField("device", "wrist accelerometer", "wore a wrist accelerometer", confidence=0.9)])
        state = {Phase.RETRIEVAL.collection: {"r": {"artifact_path": str(self.pdf), "available": True}}}
        with patch.dict(os.environ, {"KHERAD_VISION_TABLES": "1"}), \
                patch.object(vision, "reader_factory", lambda: reader(self.chat)):
            result = ExtractionTool(extractor).execute(state, Action("extract", "structured_extraction",
                                                                    {"report_id": "r", "schema": ["auc", "device"]}))
        payload = result.result.state_update[Phase.EXTRACTION.collection]["r"]
        verified = {f["field"]: f["verification"] for f in payload["fields"]}
        # The text layer does not print 0.91: the value is the model's reading of the image alone.
        self.assertEqual(verified["auc"], {"valid": True, "source": "vision", "numbers_in_text_layer": False,
                                           "image_only_numbers": ["0.91"]})
        self.assertEqual(payload["evidence_vision_only"], ["auc"])
        self.assertEqual(verified["device"], {"valid": True})
        self.assertEqual(payload["evidence_from_vision"], ["auc"])
        self.assertEqual(payload["conflicts"], [])
        self.assertIn("vision transcription", result.uncertainty)


if __name__ == "__main__":
    unittest.main()
