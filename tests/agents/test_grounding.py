"""The evidence-grounding rule: what counts as quoting the source, and what does not."""
import unittest

from kherad.agents.fulltext import verify_evidence_spans
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.verification import verify_decision
from kherad.domain.grounding import EXACT, NORMALISED, span_grounding

TITLE = "Wrist-worn accelerometry in adults with type 2 diabetes"
ABSTRACT = ("We enrolled 120 patients newly diagnosed with the condition\nand followed them for a year. "
            "Sensitivity was 0.81 (95% CI 0.74-0.88).")
SOURCE = f"{TITLE} {ABSTRACT}"


class SpanGrounding(unittest.TestCase):
    def test_a_verbatim_quote_is_exact(self):
        self.assertEqual(span_grounding("adults with type 2 diabetes", SOURCE), EXACT)

    def test_presentation_differences_are_still_grounded(self):
        """Each of these is the model quoting correctly and formatting its quote."""
        for label, span in [
            ("straight quotes", '"adults with type 2 diabetes"'),
            ("curly quotes", "“adults with type 2 diabetes”"),
            ("field label", "Title: Wrist-worn accelerometry in adults"),
            ("label and quotes", 'Abstract: "followed them for a year"'),
            ("trimmed at both ends", "...newly diagnosed with the condition..."),
            ("line break inside the quote", "newly diagnosed with the condition and followed them"),
            ("curly apostrophe for straight", "Sensitivity was 0.81 (95% CI 0.74–0.88)"),
        ]:
            with self.subTest(label):
                self.assertEqual(span_grounding(span, SOURCE), NORMALISED)

    def test_a_fabricated_span_is_not_grounded(self):
        self.assertIsNone(span_grounding("participants were randomised to a sham arm", SOURCE))

    def test_an_interior_ellipsis_is_not_spliced(self):
        """"A ... B" claims two fragments; accepting it would ground text that never ran together."""
        self.assertIsNone(span_grounding("accelerometry ... followed them", SOURCE))

    def test_the_same_words_in_a_different_order_are_not_grounded(self):
        """Whole-and-contiguous implies this; pinning it is what separates the rule
        from a similarity threshold, which would happily accept it."""
        self.assertIsNone(span_grounding("type 2 diabetes in adults with accelerometry", SOURCE))

    def test_pure_packaging_cites_nothing(self):
        for span in ['""', "Title:", "   ", "...", None]:
            with self.subTest(repr(span)):
                self.assertIsNone(span_grounding(span, SOURCE))


class ScreeningVerification(unittest.TestCase):
    record = {"title": TITLE, "abstract": ABSTRACT}

    def decide(self, span):
        return verify_decision(self.record, ScreeningDecision(
            record_key="k", decision="exclude", rationale="r", evidence_span=span,
            criteria_evaluated=["I1"], uncertainty="none", agent="screening_agent",
            model_version="test"))

    def test_a_reformatted_quote_no_longer_demands_a_human(self):
        result = self.decide('"adults with type 2 diabetes"')
        self.assertTrue(result.valid)
        self.assertFalse(result.requires_human)

    def test_it_records_that_the_quote_was_reformatted(self):
        """A hallucination and a stray full stop must not read the same in the ledger."""
        self.assertIn("normalis", self.decide("Title: adults with type 2 diabetes").reason)
        self.assertNotIn("normalis", self.decide("adults with type 2 diabetes").reason)

    def test_a_fabricated_quote_is_still_refused(self):
        result = self.decide("participants were randomised to a sham arm")
        self.assertFalse(result.valid)
        self.assertTrue(result.requires_human)

    def test_an_exclusion_still_needs_evidence(self):
        result = self.decide(None)
        self.assertFalse(result.valid)
        self.assertTrue(result.requires_human)


class FullTextVerification(unittest.TestCase):
    def spans(self, *pairs):
        from kherad.agents.fulltext import Evidence
        return [Evidence(criterion=c, value="v", span=s) for c, s in pairs]

    def test_reformatted_spans_pass_and_are_named(self):
        result = verify_evidence_spans(SOURCE, self.spans(("I1", '"followed them for a year"')))
        self.assertTrue(result["valid"])
        self.assertEqual(result["ungrounded_criteria"], [])
        self.assertEqual(result["normalised_criteria"], ["I1"])

    def test_a_fabricated_span_still_fails(self):
        result = verify_evidence_spans(SOURCE, self.spans(("I2", "a sham comparator arm")))
        self.assertFalse(result["valid"])
        self.assertEqual(result["ungrounded_criteria"], ["I2"])


#: Two rows of a results table, as a PDF conversion writes them.
ROWS = ("|Spontaneous intestinal perforation, n (%)|1 (1)|0 (0)|0.01|−0.01 to 0.03|0.32|\n"
        "|Intraventricular haemorrhage > grade II, n (%)|7 (7)|4 (4)|0.03|−0.03 to 0.09|0.35|\n"
        "|LOS, mean<sup>±</sup>s.d., days|70<sup>±</sup>21|71<sup>±</sup>28|0.512|")


class TableCells(unittest.TestCase):
    """A row quoted as its label and some of its cells: one arm's number, the other arm's cell left out."""

    def test_a_label_and_one_arms_cell_are_grounded_as_cells(self):
        from kherad.domain.grounding import CELLS
        self.assertEqual(span_grounding("Intraventricular haemorrhage > grade II, n (%) 4 (4)", ROWS), CELLS)
        self.assertEqual(span_grounding("Intraventricular haemorrhage > grade II, n (%)|7 (7)|0.35", ROWS), CELLS)

    def test_a_cell_of_another_row_is_not(self):
        self.assertIsNone(span_grounding("Intraventricular haemorrhage > grade II, n (%) 1 (1)", ROWS))

    def test_a_cell_cut_in_two_is_not(self):
        self.assertIsNone(span_grounding("Intraventricular haemorrhage > grade II, n (%) (4)", ROWS))

    def test_cells_without_their_rows_label_are_not(self):
        self.assertIsNone(span_grounding("7 (7) 0.03 0.35 4 (4) 0.03", ROWS))

    def test_a_raised_character_is_presentation(self):
        self.assertEqual(span_grounding("LOS, mean±s.d., days|70±21|71±28|0.512", ROWS), NORMALISED)
