"""A document's DOI, title and abstract are read where it prints them, not only on page 1.

A repository's cover sheet, a journal banner or a long author list pushes the
paper's own first page to page 2 or 3, and an abstract can run on past the
foot of page 1. Reading page 1 alone left uploads with no DOI, a cover sheet
for a title, or half an abstract.
"""
from __future__ import annotations

import unittest

import pymupdf

from kherad.agents.fulltext.details import document_details, head_of

TITLE = "Early mobilisation after hip fracture surgery: a randomised controlled trial"
DOI = "10.1234/jot.2021.0042"
ABSTRACT = ("Background: older adults who were mobilised early after surgery recovered sooner. "
            "Methods: a randomised trial in twelve hospitals. Results: walking at thirty days improved. ") * 2
BODY = "Methods and results of the trial in detail. " * 40


def lines(page, y, text, size=9, width=90):
    for chunk in [text[i:i + width] for i in range(0, len(text), width)]:
        y += size + 4
        page.insert_text((72, y), chunk, fontsize=size)
    return y


def cover(doc, text="This is the author's accepted manuscript, deposited in a university repository. "
                    "Terms of use apply. Please cite the published version."):
    page = doc.new_page()
    page.insert_text((72, 80), "University Repository", fontsize=14)
    lines(page, 100, text)


def article_page(doc, *, doi=True, abstract=True, intro=True):
    page = doc.new_page()
    y = 60
    page.insert_text((72, y), "Journal of Things 2021;12:1-9", fontsize=8)
    for line in (TITLE[:46], TITLE[46:]):
        y += 24
        page.insert_text((72, y), line, fontsize=18)
    if doi:
        y += 24
        page.insert_text((72, y), f"https://doi.org/{DOI}", fontsize=9)
    if abstract:
        y += 24
        page.insert_text((72, y), "Abstract", fontsize=11)
        y = lines(page, y, ABSTRACT)
        y += 20
        page.insert_text((72, y), "Keywords: hip fracture; mobilisation", fontsize=9)
    if intro:
        y += 30
        page.insert_text((72, y), "1. Introduction", fontsize=11)
        lines(page, y, BODY)
    return page


def references(doc):
    page = doc.new_page()
    page.insert_text((72, 72), "References", fontsize=11)
    page.insert_text((72, 90), "1. Smith J. Another trial. doi:10.9999/other.paper", fontsize=9)


class ThePapersOwnFirstPageAfterACoverSheet(unittest.TestCase):
    def setUp(self):
        doc = pymupdf.open()
        cover(doc)
        article_page(doc)
        references(doc)
        self.details = document_details(doc.tobytes())

    def test_the_doi_title_and_abstract_are_read_from_page_two(self):
        d = self.details
        self.assertEqual((d["doi"], d["found_in"]["doi"]), (DOI, "page 2"))
        self.assertEqual((d["title"], d["found_in"]["title"]), (TITLE, "page 2"),
                         "the page with the abstract, not the cover sheet's large type")
        self.assertTrue(d["abstract"].startswith("Background: older adults"))


class EverythingOnPageThree(unittest.TestCase):
    def test_a_cover_and_a_banner_page_come_first(self):
        doc = pymupdf.open()
        cover(doc)
        banner = doc.new_page()
        banner.insert_text((72, 80), "Open access under a Creative Commons licence", fontsize=12)
        lines(banner, 100, "This article is distributed under the terms of the licence, which permits use and "
                           "distribution in any medium, provided the original work is properly cited.")
        article_page(doc)
        references(doc)
        d = document_details(doc.tobytes())
        self.assertEqual((d["doi"], d["found_in"]["doi"]), (DOI, "page 3"))
        self.assertEqual((d["title"], d["found_in"]["title"]), (TITLE, "page 3"))
        self.assertTrue(d["abstract"].startswith("Background"))

    def test_the_model_reader_is_given_page_three(self):
        doc = pymupdf.open()
        cover(doc)
        cover(doc, "A second page of licence text, long enough to look like a page of its own. " * 3)
        article_page(doc)
        self.assertIn(DOI, head_of(doc.tobytes(), ""))


class AnAbstractAcrossAPageBreak(unittest.TestCase):
    def make(self, footer=True):
        doc = pymupdf.open()
        first = doc.new_page()
        first.insert_text((72, 40), "Smith et al.", fontsize=8)
        y = 60
        for line in (TITLE[:46], TITLE[46:]):
            y += 24
            first.insert_text((72, y), line, fontsize=18)
        y += 24
        first.insert_text((72, y), f"https://doi.org/{DOI}", fontsize=9)
        y += 24
        first.insert_text((72, y), "Abstract", fontsize=11)
        lines(first, y, ABSTRACT[:120])            # ends mid-sentence at the foot of the page
        if footer:
            first.insert_text((72, 780), "Received 1 March 2021; accepted 2 June 2021", fontsize=7)
            first.insert_text((72, 790), "© 2021 The Authors. Published by Things Press.", fontsize=7)
        second = doc.new_page()
        second.insert_text((72, 40), "Smith et al.", fontsize=8)
        second.insert_text((540, 40), "2", fontsize=8)
        y = lines(second, 60, ABSTRACT[120:])
        y += 20
        second.insert_text((72, y), "Keywords: hip fracture; mobilisation", fontsize=9)
        y += 30
        second.insert_text((72, y), "1. Introduction", fontsize=11)
        lines(second, y, BODY)
        return document_details(doc.tobytes())

    def test_it_is_read_whole_past_the_footer_and_the_running_head(self):
        abstract = self.make()["abstract"]
        self.assertTrue(abstract.endswith("walking at thirty days improved."), abstract[-80:])
        for furniture in ("Received", "©", "Smith et al", "Keywords"):
            self.assertNotIn(furniture, abstract)
        joined = " ".join(ABSTRACT.split())
        self.assertEqual(" ".join(abstract.split()).replace(" ", ""), joined.replace(" ", ""))

    def test_without_a_footer_too(self):
        self.assertTrue(self.make(footer=False)["abstract"].endswith("improved."))

    def test_an_abstract_that_finished_its_sentence_ends_at_the_footer(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 60), "Abstract", fontsize=11)
        lines(page, 60, ABSTRACT)
        page.insert_text((72, 790), "© 2021 The Authors.", fontsize=7)
        nxt = doc.new_page()
        lines(nxt, 60, "A paragraph of something else entirely, which is not the abstract. " * 3)
        abstract = document_details(doc.tobytes())["abstract"]
        self.assertNotIn("something else", abstract)


class TheBodyIsNotFrontMatter(unittest.TestCase):
    def test_a_doi_cited_in_the_body_is_not_the_papers(self):
        doc = pymupdf.open()
        article_page(doc, doi=False)
        body = doc.new_page()
        lines(body, 60, "The data are available at https://doi.org/10.5281/zenodo.123456 for reuse. " * 2)
        references(doc)
        self.assertIsNone(document_details(doc.tobytes())["doi"])

    def test_a_doi_after_a_cover_sheet_but_in_the_body_is_not_taken_either(self):
        doc = pymupdf.open()
        cover(doc)
        article_page(doc, doi=False)
        body = doc.new_page()
        lines(body, 60, "Code is at doi:10.5281/zenodo.999 for anyone. " * 2)
        self.assertIsNone(document_details(doc.tobytes())["doi"])

    def test_the_first_pages_doi_still_wins(self):
        doc = pymupdf.open()
        article_page(doc, intro=False)
        later = doc.new_page()
        lines(later, 60, "See also https://doi.org/10.5555/related.one in this issue.")
        self.assertEqual(document_details(doc.tobytes())["doi"], DOI)


PROSE = ("The presentation of the disorder varies widely between people. Prior work detected it from movement "
         "data at a disorder level. This study asked which single symptoms the same data detect. A network read "
         "wrist-worn activity in a large national sample. Fatigue was detected best, and sleep and appetite less "
         "well. Mood and psychomotor items fell between the two, with moderate agreement in the clinical group. "
         "Individual symptoms can be detected from passively collected activity data, which bears on diagnosis.")
AFFILIATIONS = ("a Department of Epidemiology, McGill University, Montreal, Canada b School of Public Health, "
                "University of Montreal, Canada c Institute of Health Research, University College Dublin, Ireland "
                "d Faculty of Medicine, University of Toronto, Toronto, Canada")


def box(page, rect, text, size=8):
    page.insert_textbox(pymupdf.Rect(*rect), text, fontsize=size)


class LayoutsWithoutAnAbstractHeadingInTheText(unittest.TestCase):
    """The abstract's place is found from the page layout where no line says "Abstract"."""

    def test_an_apa_cover_sheet_and_an_unheaded_abstract_above_the_keywords(self):
        """On a stored review: the journal's name was read as the title, and no abstract was found."""
        doc = pymupdf.open()
        cover = doc.new_page()
        cover.insert_text((72, 60), "Journal of Psychopathology and Clinical Science", fontsize=18)
        cover.insert_text((72, 90), TITLE[:46], fontsize=12)
        cover.insert_text((72, 104), TITLE[46:], fontsize=12)
        cover.insert_text((72, 130), f"Online First Publication, 2024. https://dx.doi.org/{DOI}", fontsize=9)
        first = doc.new_page()
        first.insert_text((72, 100), TITLE[:46], fontsize=16)
        first.insert_text((72, 120), TITLE[46:], fontsize=16)
        first.insert_text((90, 150), "George D. Price, Amanda C. Collins", fontsize=11)
        box(first, (130, 240, 470, 420), PROSE)
        box(first, (135, 440, 460, 520), "General Scientific Summary " + PROSE)
        first.insert_text((130, 540), "Keywords: depression, actigraphy, deep learning", fontsize=8)
        d = document_details(doc.tobytes())
        self.assertEqual((d["title"], d["found_in"]["title"]), (TITLE, "page 2"))
        self.assertEqual(" ".join(d["abstract"].split()), PROSE)
        self.assertEqual(d["found_in"]["abstract"], "above its keywords")
        self.assertEqual(d["doi"], DOI)

    def test_a_letter_spaced_heading_with_the_keywords_in_a_column_beside_it(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((38, 170), TITLE, fontsize=12)
        box(page, (38, 238, 490, 296), AFFILIATIONS)
        page.insert_text((38, 326), "A R T I C L E I N F O", fontsize=8)
        page.insert_text((202, 326), "A B S T R A C T", fontsize=8)
        box(page, (38, 335, 150, 390), "Keywords: Physical activity Cancer incidence Inflammation")
        box(page, (202, 335, 560, 500), PROSE)
        d = document_details(doc.tobytes())
        self.assertEqual(" ".join(d["abstract"].split()), PROSE, "not the affiliations, not the keywords")
        self.assertEqual(d["found_in"]["abstract"], "under its heading")

    def test_a_structured_abstract_without_its_heading_is_read_from_its_opening_section(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((55, 120), TITLE, fontsize=14)
        sections = [("BACKGROUND: ", PROSE[:150]), ("METHODS AND RESULTS: ", PROSE[150:300]),
                    ("CONCLUSIONS: ", PROSE[300:])]
        y = 250
        for label, text in sections:
            box(page, (55, y, 543, y + 50), label + text)
            y += 60
        page.insert_text((134, y + 10), "Key Words: cardiovascular diseases; exercise; workers", fontsize=8)
        abstract = document_details(doc.tobytes())["abstract"]
        self.assertTrue(abstract.startswith("BACKGROUND:"), abstract[:60])
        self.assertIn("CONCLUSIONS:", abstract)

    def test_affiliations_above_the_keywords_are_not_an_abstract(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((38, 170), TITLE, fontsize=12)
        box(page, (38, 238, 490, 300), AFFILIATIONS)
        page.insert_text((38, 320), "Keywords: Physical activity; Cancer incidence", fontsize=8)
        self.assertIsNone(document_details(doc.tobytes())["abstract"])

    def test_without_a_heading_or_keywords_nothing_is_guessed(self):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 100), TITLE, fontsize=14)
        box(page, (72, 200, 520, 400), PROSE)
        self.assertIsNone(document_details(doc.tobytes())["abstract"], "it could as well be the introduction")


if __name__ == "__main__":
    unittest.main()
