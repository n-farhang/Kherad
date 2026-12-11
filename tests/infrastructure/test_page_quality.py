"""A page that converted poorly is read by OCR in its place; the rest keep the converter's text."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from kherad.infrastructure import documents as doctext
from kherad.infrastructure import page_quality
from kherad.infrastructure.ocr import OCRUnavailable

PROSE = ("The basic reproduction number was estimated from the outbreak data and the serial interval "
         "of the cases reported in the district hospital during the first season. ") * 6


class WeaknessTest(unittest.TestCase):
    def test_a_page_that_converted_well_is_not_weak(self):
        self.assertIsNone(page_quality.weakness(PROSE, len(PROSE)))

    def test_a_short_page_is_not_judged(self):
        self.assertIsNone(page_quality.weakness("", page_quality.MIN_VISIBLE - 1))

    def test_text_the_conversion_lost_makes_the_page_weak(self):
        why = page_quality.weakness("Now for the eigen value computation, we have;", 627)
        self.assertIn("of the 627 characters the page shows", why)

    def test_unreadable_glyphs_make_the_page_weak(self):
        text = PROSE + "\uf028\uf029\uf03d " * 20
        self.assertIn("unreadable glyphs", page_quality.weakness(text, len(text)))
        cid = PROSE + "(cid:12) " * 40
        self.assertIn("unreadable glyphs", page_quality.weakness(cid, len(cid)))


class WeakPagesReadTest(unittest.TestCase):
    pages = [PROSE, "\uf028\uf029" * 300, PROSE]
    pdf = Path("paper.pdf")

    def _read(self, ocr):
        with mock.patch.object(page_quality, "visible_characters", return_value=[len(PROSE), 600, len(PROSE)]), \
                mock.patch.object(doctext, "ocr_pages", side_effect=ocr) as reader:
            return doctext._with_weak_pages_read(self.pdf, self.pages), reader

    def test_only_the_weak_page_is_read_and_it_stays_in_its_place(self):
        text, reader = self._read(lambda path, pages: "<!-- page 2 by OCR -->\nS(t) + E(t) = N")
        reader.assert_called_once_with(self.pdf, [1])
        first, second = text.index("reproduction number"), text.index("S(t) + E(t) = N")
        self.assertLess(first, second)
        self.assertLess(second, text.rindex("reproduction number"))
        self.assertIn("page 2 converted poorly", text)
        self.assertIn("was read by OCR in its place; quoted spans are weaker evidence", text)
        self.assertNotIn("\uf028", text)

    def test_without_a_backend_the_conversion_is_kept_and_says_it_reads_poorly(self):
        def refuse(path, pages):
            raise OCRUnavailable("no OCR backend is configured")
        text, _ = self._read(refuse)
        self.assertIn("page 2 converted poorly", text)
        self.assertIn("was not read by OCR: no OCR backend is configured", text)
        self.assertIn("\uf028", text)

    def test_a_document_with_no_weak_page_is_unchanged_and_nothing_is_sent(self):
        self.pages = [PROSE, PROSE]
        text, reader = self._read(lambda path, pages: "never")
        self.assertEqual(text, PROSE + PROSE)
        reader.assert_not_called()

    def test_a_converter_that_gives_no_pages_is_not_judged(self):
        with mock.patch.object(doctext, "ocr_pages") as reader:
            self.assertEqual(doctext._with_weak_pages_read(self.pdf, ["\uf028" * 900]), "\uf028" * 900)
        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
