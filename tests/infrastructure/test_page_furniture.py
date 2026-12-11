"""Page furniture out of a PDF's text: only what is plainly furniture.

The layout model's header and footer labels are used, not trusted: on real
PDFs it also labelled a title, section headings and a dataset footnote.
"""
from __future__ import annotations

import unittest

from kherad.domain.grounding import is_grounded
from kherad.infrastructure.page_furniture import strip_furniture

LICENCE = "Authorized licensed use limited to: UNIVERSITATSBIBLIOTHEK. Downloaded on July 22,2025 from IEEE Xplore."


def page(body_before: str, furniture: list[tuple[str, str]], body_after: str = "") -> dict:
    """A chunk whose boxes sit between two runs of body text."""
    text, boxes = body_before, []
    for kind, words in furniture:
        start = len(text); text += words + "\n"
        boxes.append({"class": kind, "pos": (start, start + len(words))})
    return {"text": text + body_after, "page_boxes": boxes}


class Furniture(unittest.TestCase):
    def test_a_sentence_across_a_page_break_reads_whole_again(self):
        chunks = [page("instances from 7:00 to 21:00 each day, with \n", [("page-footer", "1308"), ("page-footer", LICENCE)]),
                  page("", [("page-header", "Nguyen et al. 8")], "a sequence length of 840 data points.\n"),
                  page("More body.\n", [("page-header", "Nguyen et al. 9")]),
                  page("Still more.\n", [("page-header", "Nguyen et al. 10")])]
        text, removed = strip_furniture(chunks)
        self.assertTrue(is_grounded("each day, with a sequence length of 840 data points", text))
        self.assertEqual(removed[:2], ["1308", LICENCE])

    def test_a_running_head_on_three_pages_goes_and_a_one_off_label_stays(self):
        chunks = [page(f"Body {n}.\n", [("page-header", f"Preventive Medicine 12{n} (2024) 10{n}")]) for n in range(3)]
        chunks.append(page("Body 3.\n", [("page-header", "Daily accelerometer-measured physical activity patterns")]))
        chunks.append(page("Body 4.\n", [("page-footer", "REFERENCES")]))
        text, removed = strip_furniture(chunks)
        self.assertNotIn("Preventive Medicine", text)
        self.assertIn("Daily accelerometer-measured physical activity patterns", text)   # a title, labelled as a header
        self.assertIn("REFERENCES", text)   # a heading, labelled as a footer
        self.assertEqual(len(removed), 3)

    def test_roman_page_numbers_and_n_of_m_are_page_numbers(self):
        text, removed = strip_furniture([page("A.\n", [("page-footer", "xiv")]), page("B.\n", [("page-footer", "2 of 9")])])
        self.assertEqual(removed, ["xiv", "2 of 9"])
        self.assertEqual(text.split(), ["A.", "B."])

    def test_body_text_is_never_touched(self):
        chunks = [page("Table 1\n12\n14\n", [])]
        self.assertEqual(strip_furniture(chunks)[0], "Table 1\n12\n14\n")


if __name__ == "__main__":
    unittest.main()
