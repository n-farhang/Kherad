"""A faithful quote of a table row is found, another study's result is set aside, and stored verdicts can be re-checked."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from kherad.agents.extraction.verification import check_relational_quotes, recheck_entry
from kherad.agents.synthesis.analysis import blocking_reasons
from kherad.agents.synthesis.results import relational_measures
from kherad.application.quote_recheck import ACTION, recheck_extraction_quotes
from kherad.domain.grounding import (
    CITES_ANOTHER_STUDY,
    EXACT,
    LAYOUT,
    NORMALISED,
    cites_another_study,
    span_grounding,
)
from kherad.infrastructure.store import ReviewStateStore

TABLE = ("**Table 6** Various metrics\n\n||Accuracy|Sensitivity|Specificity|TN|FP|FN|TP|\n|---|---|---|---|---|---|---|---|\n"
         "|Night Time|0.8950|0.9173|0.8561|222|20|20|119|\n|Full Day|0.9370|0.9545|0.9064|231|11|13|126|\n\n"
         "|**Sensor**|**Accuracy**<br>**in %**|\n|---|---|\n|Glucose+ECG+<br>ACC|98_._2%|\n\n"
         "Multiple criteria, based on linked primary care records, were used to identify 3103 individuals with T2D. "
         "Models trained with impaired controls did worse (AUC 0.75-0.77; 95% CI 0.74-0.78; F1 0.76).\n")


class Grounding(unittest.TestCase):
    def test_the_first_two_levels_are_unchanged(self):
        self.assertEqual(span_grounding("|Full Day|0.9370|0.9545|", TABLE), EXACT)
        self.assertEqual(span_grounding('"Full Day | 0.9370 | 0.9545."', TABLE), NORMALISED)

    def test_a_table_row_quoted_without_its_cell_bars_is_found(self):
        self.assertEqual(span_grounding("Full Day 0.9370 0.9545 0.9064 231 11 13 126", TABLE), LAYOUT)
        self.assertEqual(span_grounding("Glucose+ECG+ACC | 98.2%", TABLE), LAYOUT, "a cell broken with <br>")

    def test_a_row_spliced_or_reordered_is_still_not_a_quote(self):
        self.assertIsNone(span_grounding("Night Time 0.8950 0.9545 0.9064", TABLE), "cells from two rows")
        self.assertIsNone(span_grounding("Full Day 0.9545 0.9370 0.9064", TABLE), "cells in another order")
        self.assertIsNone(span_grounding("Full Day 0.9370 0.9545 0.9999", TABLE), "a changed number")

    def test_a_short_quote_gets_no_layout_leniency(self):
        self.assertIsNone(span_grounding("Day 0.9370|0.95", TABLE.replace("|", "#")))

    def test_a_quote_with_a_cut_is_still_not_accepted(self):
        # What a cut removes can reverse what the pieces say.
        self.assertIsNone(span_grounding("Multiple criteria... were used to identify 3103 individuals with T2D", TABLE))

    def test_a_bracket_closed_where_the_source_goes_on_is_forgiven(self):
        self.assertEqual(span_grounding("Models trained with impaired controls did worse (AUC 0.75-0.77; 95% CI 0.74-0.78)",
                                        TABLE), LAYOUT)


class CitesAnotherStudy(unittest.TestCase):
    def test_rows_of_a_related_work_table(self):
        for quote in ("Sharanan Kulam [12] LSTM High-level 82.00", "Garcia-Ceja et al. [29] SVM 72.7",
                      "|Frogner et al. [32]|CNN|71.00|", "as in prior work [3, 7], accuracy was 0.9"):
            self.assertTrue(cites_another_study(quote), quote)

    def test_intervals_and_ranges_are_not_citations(self):
        for quote in ("median 5 [3–7]", "age 54 [47-61] years", "HR 1.2 [1.0-1.4]", "AUC 0.85 (95% CI 0.80-0.90)", ""):
            self.assertFalse(cites_another_study(quote), quote)


def _structured(*quotes: str, ungrounded: list[str] | None = None) -> dict:
    return {"outcomes": [{"outcome_id": "o1", "name": "depression", "kind": "diagnostic"}],
            "results": [{"outcome_id": "o1", "effect": {"metric": "accuracy", "value": 0.9}, "evidence_span": q}
                        for q in quotes],
            "verification": {"spans": len(quotes), "ungrounded": ungrounded or [], "valid": not ungrounded}}


class RecheckEntry(unittest.TestCase):
    def test_new_verdicts_replace_the_old_and_only_upwards(self):
        structured = _structured("Full Day 0.9370 0.9545 0.9064 231 11 13 126", "Kulam [12] LSTM 0.9370",
                                 "Night Time 0.8950 0.9545", ungrounded=["result 1", "result 2", "result 3"])
        entry = {"structured": structured, "fields": [
            {"field": "n", "evidence_span": "Full Day 0.9370 0.9545", "verification": {"valid": False}},
            {"field": "age", "evidence_span": "not in the paper at all", "verification": {"valid": False}},
            {"field": "kept", "evidence_span": "absent too", "verification": {"valid": True}}],
            "conflicts": ["result 1: evidence span not found in document", "result 3: evidence span not found in document",
                          "n: evidence span not found in document", "age: evidence span not found in document",
                          "AUROC: not reported"]}
        updated = recheck_entry(entry, TABLE)
        check = updated["structured"]["verification"]
        self.assertEqual(check["ungrounded"], ["result 2", "result 3"])
        self.assertEqual(check["cites_other_study"], ["result 2"])
        self.assertEqual([f["verification"]["valid"] for f in updated["fields"]], [True, False, True],
                         "a verdict that passed is never taken back, even when its quote is not found now")
        self.assertTrue(updated["fields"][0]["verification"]["rechecked"])
        self.assertIn("AUROC: not reported", updated["conflicts"])
        self.assertIn(f"result 2: {CITES_ANOTHER_STUDY}", updated["conflicts"])
        self.assertNotIn("result 1: evidence span not found in document", updated["conflicts"])
        self.assertNotIn("n: evidence span not found in document", updated["conflicts"])
        self.assertIsNone(recheck_entry(updated, TABLE), "a second pass changes nothing")
        self.assertEqual(entry["structured"]["verification"]["ungrounded"], ["result 1", "result 2", "result 3"],
                         "the stored entry is not modified in place")

    def test_a_quote_that_passed_is_not_failed_by_a_different_reading(self):
        entry = {"structured": _structured("only in the vision transcription of this table")}
        self.assertIsNone(recheck_entry(entry, TABLE))

    def test_new_extractions_use_the_same_check(self):
        verification, conflicts = check_relational_quotes(_structured("Kulam [12] LSTM 0.9370"), TABLE)
        self.assertEqual((verification["ungrounded"], verification["cites_other_study"]), (["result 1"], ["result 1"]))
        self.assertEqual(len(conflicts), 2)


class SynthesisSetsItAside(unittest.TestCase):
    def test_a_result_citing_another_study_is_not_pooled(self):
        structured = _structured("Full Day 0.9370", "Kulam [12] LSTM 0.9370")
        structured["verification"]["cites_other_study"] = ["result 2"]
        measures, _ = relational_measures(structured, "r1")
        own, cited = measures[0], measures[1]
        self.assertNotIn(CITES_ANOTHER_STUDY, blocking_reasons(own, set()))
        self.assertIn(CITES_ANOTHER_STUDY, blocking_reasons(cited, set()))


class RecheckAReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.doc = Path(tmp.name) / "paper.md"; self.doc.write_text(TABLE, encoding="utf-8")
        digest = hashlib.sha256(self.doc.read_bytes()).hexdigest()
        self.store = ReviewStateStore(":memory:"); self.addCleanup(self.store.close)
        entry = {"document_hash": digest, "conflicts": ["result 1: evidence span not found in document"],
                 "structured": _structured("Full Day 0.9370 0.9545 0.9064 231 11 13 126", ungrounded=["result 1"])}
        self.store.create("rv", 1, {"retrieval": {"a": {"artifact_path": str(self.doc)},
                                                  "b": {"artifact_path": str(self.doc)},
                                                  "c": {"artifact_path": str(self.doc)}},
                                    "extraction": {"a": entry, "b": {**entry, "document_hash": "0" * 64},
                                                   "c": {**entry, "reset": True, "withdrawn": True}}})
        self.read = lambda path: (Path(path).read_text(encoding="utf-8"), None)

    def events(self) -> list:
        return [e for e in self.store.events("rv") if e.get("action") == ACTION]

    def test_a_dry_run_records_nothing(self):
        lines = recheck_extraction_quotes(self.store, "rv", dry_run=True, read=self.read)
        self.assertEqual([(line["report_id"], line["changed"]) for line in lines], [("a", True), ("b", False), ("c", False)])
        self.assertEqual(self.events(), [])

    def test_each_changed_report_gets_one_event_and_a_changed_document_is_skipped(self):
        lines = recheck_extraction_quotes(self.store, "rv", read=self.read)
        self.assertIn("changed after it was extracted", lines[1]["skipped"])
        self.assertIn("withdrawn by a reset", lines[2]["skipped"], "a superseded extraction is left alone")
        self.assertEqual(len(self.events()), 1)
        state = self.store.get_state("rv")
        self.assertEqual(state["extraction"]["a"]["structured"]["verification"]["ungrounded"], [])
        self.assertEqual(state["extraction"]["b"]["structured"]["verification"]["ungrounded"], ["result 1"])
        self.assertFalse(any(line["changed"] for line in recheck_extraction_quotes(self.store, "rv", read=self.read)))


if __name__ == "__main__":
    unittest.main()
