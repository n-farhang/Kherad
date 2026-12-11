"""What the OCR and vision review of 27 September 2026 found, each held shut.

A scanned page inside a text PDF was dropped without a word; borderless tables
were never sent to the vision model while page-number boxes were; one page the
model could not read cost every other page its transcription; a looping
transcription was accepted; and a number read off an image carried the same
standing as one the PDF prints.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf

from kherad.domain.grounding import numbers_in, uncorroborated_numbers
from kherad.infrastructure import documents, vision
from kherad.infrastructure.llm import LLMSettings

BODY = "Participants wore a wrist accelerometer for seven days in free-living conditions. " * 12


def picture_of(text: str) -> bytes:
    page = pymupdf.open().new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 560, 300), text, fontsize=16)
    return page.get_pixmap(dpi=100).tobytes("png")


def pdf(path: Path, pages: list) -> Path:
    doc = pymupdf.open()
    for item in pages:
        page = doc.new_page()
        if isinstance(item, bytes):
            page.insert_image(page.rect, stream=item)
        else:
            page.insert_textbox(pymupdf.Rect(40, 40, 560, 780), item, fontsize=9)
    doc.save(str(path))
    return path


class Replies:
    """A chat endpoint answering each page in turn; an Exception entry fails that call."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=reply))])


def reader(chat):
    return vision.VisionReader(LLMSettings(model="m", base_url="http://127.0.0.1:1/v1", api_key="k"), client=chat)


class Numbers(unittest.TestCase):
    def test_numbers_are_read_as_printed_and_one_digit_ones_are_left_out(self):
        self.assertEqual(numbers_in("AUC 0.7086 (0.6885‐0.7288), n = 3, −0.52"), ["0.7086", "0.6885", "0.7288", "-0.52"])

    def test_a_number_the_text_layer_does_not_print_is_named(self):
        self.assertEqual(uncorroborated_numbers("| QDA | 0.7086 | 0.999 |", "QDA\n0.7086\n0.570"), ["0.999"])


class QuotesOfConvertedText(unittest.TestCase):
    """Faithful quotes that a raw substring test rejected in real extractions."""

    def test_markdown_emphasis_and_table_bars_are_presentation(self):
        from kherad.domain.grounding import is_grounded
        self.assertTrue(is_grounded("age: 38.5 ± 8.1 years", "(9 males; age: 38.5 _±_ 8.1 years, age range"))
        self.assertTrue(is_grounded("H-SCZ|100.0|0.0", "| H-SCZ | 100.0 | 0.0 |"))
        self.assertTrue(is_grounded("the Method column", "the **Method** column"))

    def test_consecutive_rows_and_a_break_inside_a_cell_are_presentation(self):
        from kherad.domain.grounding import is_grounded
        table = "|Schizophrenia|22|2.4|\n|Mood<br>disorders|23|8.7|\n"
        self.assertTrue(is_grounded("schizophrenia|22|2.4|mood disorders|23|8.7", table))

    def test_an_empty_cell_is_not_folded_away(self):
        from kherad.domain.grounding import is_grounded
        self.assertFalse(is_grounded("|22|2.4|", "|22||2.4|"))

    def test_a_row_spliced_from_two_rows_is_still_refused(self):
        from kherad.domain.grounding import is_grounded
        self.assertFalse(is_grounded("H-SCZ|SCZ|100.0|0.0|1.1|98.9", "| H-SCZ | 100.0 | 0.0 |\n| SCZ | 1.1 | 98.9 |"))

    def test_an_underscore_inside_a_word_is_kept(self):
        from kherad.domain.grounding import is_grounded
        self.assertFalse(is_grounded("timehorizon", "the time_horizon field"))


class ScannedPages(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = pdf(Path(self.tmp.name) / "p.pdf", [BODY, BODY, picture_of("Table 2. AUROC 0.873"), BODY])

    def test_a_picture_page_in_a_text_pdf_is_found(self):
        self.assertEqual(vision.image_only_pages(self.path), [2])

    def test_without_a_backend_the_text_says_the_page_was_not_read(self):
        with patch.dict(os.environ, {"KHERAD_OCR": ""}):
            text = documents.pdf_to_markdown(self.path)
        self.assertIn("Pages 3 of this document are images without a text layer and were not read", text)

    def test_with_a_backend_the_page_is_read_and_marked(self):
        chat = Replies("Table 2. AUROC 0.873")
        with patch.dict(os.environ, {"KHERAD_OCR": "vision"}), \
                patch.object(vision.VisionReader, "from_env", classmethod(lambda cls: reader(chat))):
            text = documents.pdf_to_markdown(self.path)
        self.assertIn("AUROC 0.873", text)
        self.assertIn("were read by OCR", text)
        self.assertIn("no text layer to check them against", text)

    def test_a_page_read_by_another_backend_names_it(self):
        with patch.dict(os.environ, {"KHERAD_OCR": f"{__name__}:_read_page"}):
            text = documents.pdf_to_markdown(self.path)
        self.assertIn(f"<!-- kherad: page 3 recovered by OCR ({__name__}:_read_page) -->\nTable 2. AUROC 0.873",
                      text)


def _read_page(path):
    return "Table 2. AUROC 0.873"


class ChoosingPages(unittest.TestCase):
    def test_a_borderless_captioned_table_is_chosen_and_tables_come_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pdf(Path(tmp) / "p.pdf", ["Methods.\n" + BODY, "Table 1 Characteristics\nAge 54.2 12.1\n" + BODY])
            self.assertEqual(vision.visual_pages(path), [1])

    def test_a_page_number_box_does_not_make_a_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = pymupdf.open(); page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(40, 40, 560, 780), BODY, fontsize=9)
            page.draw_rect(pymupdf.Rect(500, 800, 541, 810))
            doc.save(str(Path(tmp) / "p.pdf"))
            self.assertEqual(vision.visual_pages(Path(tmp) / "p.pdf"), [])

    def test_pages_over_the_limit_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pdf(Path(tmp) / "p.pdf", [f"Table {n} Results\n" + BODY for n in range(1, 5)])
            self.assertEqual(vision.visual_plan(path, limit=2), ([0, 1], [2, 3]))


class OnlyPdfsHavePages(unittest.TestCase):
    def test_a_jats_full_text_is_not_sent_to_the_vision_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.xml"
            path.write_text("<article><body><sec><title>Results</title><p>Table 1 AUC 0.81</p></sec></body></article>",
                            encoding="utf-8")
            chat = Replies()
            with patch.dict(os.environ, {"KHERAD_VISION_TABLES": "1"}), \
                    patch.object(vision, "reader_factory", lambda: reader(chat)):
                read = documents.extraction_text(path)
        self.assertIsNone(read.visual_from)
        self.assertEqual(chat.calls, [])


class Transcribing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = pdf(Path(self.tmp.name) / "p.pdf", [f"Table {n}\nAUC 0.81 0.77\n" + BODY for n in range(1, 4)])

    def test_the_page_text_layer_goes_with_the_image(self):
        chat = Replies("| AUC | 0.81 |")
        reader(chat).read_pages(self.path, [0])
        prompt = chat.calls[0]["messages"][0]["content"][0]["text"]
        self.assertIn("<page_text_layer>", prompt)
        self.assertIn("AUC 0.81 0.77", prompt)

    def test_one_page_that_fails_costs_only_itself(self):
        down = vision.VisionUnavailable("cut off")
        text = reader(Replies("| AUC | 0.81 |", down, down, "| AUC | 0.77 |")).read_pages(self.path, [0, 1, 2])
        self.assertEqual(text.count("transcribed by a vision model"), 2)
        self.assertIn("page 2 could not be transcribed", text)

    def test_a_looping_transcription_is_retried_then_given_up(self):
        loop = "| 0.1 | 0.1 |\n" * 300
        chat = Replies(loop, "| AUC | 0.81 |")
        text = reader(chat).read_pages(self.path, [0])
        self.assertEqual(len(chat.calls), 2)
        self.assertEqual(chat.calls[1]["temperature"], 0.2)
        self.assertNotIn("| 0.1 | 0.1 |\n| 0.1", text)

    def test_numbers_are_checked_against_the_text_layer(self):
        text = reader(Replies("| AUC | 0.81 | 0.99 |")).read_pages(self.path, [0])
        self.assertIn("1 of 2 also in the PDF's text layer", text)
        self.assertIn("read from the image alone (a chart, or a misreading): 0.99", text)


if __name__ == "__main__":
    unittest.main()
