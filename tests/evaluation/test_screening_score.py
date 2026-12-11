"""Scoring screening against the reference set: the measures, the weights, the split, the baseline and the replay."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tests.support.evaluation_scripts import load

scoring = load("screening_score")
#: The scoring script's own copy, so what a test patches is what the script reads.
reference = scoring.reference

DESIGN = {"S1_fulltext_included": {"population": 2}, "S4_excluded_unanimously": {"population": 40}}


def item(key: str, stratum: str, decision: str | None, **votes: str) -> dict:
    return {"record_key": key, "title": key, "stratum": stratum,
            "reference": {"decision": decision} if decision else None,
            "labels": {name: {"decision": vote} for name, vote in votes.items()}}


LABELS = {"design": DESIGN, "items": [
    item("in1", "S1_fulltext_included", "include", a="include", b="include"),
    item("in2", "S1_fulltext_included", "uncertain", a="uncertain", b="include"),
    item("ex1", "S4_excluded_unanimously", "exclude", a="exclude", b="exclude"),
    item("ex2", "S4_excluded_unanimously", "exclude", a="exclude", b="uncertain"),
    item("open", "S4_excluded_unanimously", None, a="exclude")]}


def run(**decisions: str) -> dict:
    return {"name": "r", "records": {key: {"decision": value, "votes": []} for key, value in decisions.items()}}


class TheMeasures(unittest.TestCase):
    def test_recall_specificity_precision_and_wss_from_the_table(self):
        found = scoring.measures({"tp": 8, "fn": 2, "fp": 10, "tn": 80})
        self.assertEqual((found["recall"], found["specificity"], found["forwarded"]), (0.8, 80 / 90, 0.18))
        self.assertAlmostEqual(found["wss"], (80 + 2) / 100 - 0.2)
        self.assertIsNone(scoring.measures({"tp": 0, "fn": 0, "fp": 1, "tn": 1})["recall"])

    def test_wilson_and_kappa_match_worked_values(self):
        self.assertEqual(scoring.wilson(38, 40), (0.835, 0.986))
        self.assertEqual(scoring.kappa([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]), 0.5)

    def test_the_split_is_fixed_by_its_seed_and_halves_every_stratum(self):
        items = [{"record_key": f"k{n}", "stratum": "S2" if n < 10 else "S4"} for n in range(30)]
        first, again = scoring.split(items), scoring.split(list(reversed(items)))
        self.assertEqual(first, again)
        for stratum, size in (("S2", 10), ("S4", 20)):
            sides = [first[i["record_key"]] for i in items if i["stratum"] == stratum]
            self.assertEqual(sides.count("dev"), size // 2)


class AgainstTheReference(unittest.TestCase):
    def test_uncertain_is_a_positive_and_a_missing_reference_is_not_scored(self):
        result = scoring.score(LABELS, run(in1="include", in2="exclude", ex1="exclude", ex2="include", open="include"),
                               part="all")
        self.assertEqual(result["scored"], 4)
        self.assertEqual(result["table"], {"tp": 1, "fn": 1, "fp": 1, "tn": 1})
        self.assertEqual([item["record_key"] for item in result["false_exclusions"]], ["in2"])

    def test_estimates_are_weighted_back_by_the_records_actually_scored(self):
        result = scoring.score(LABELS, run(in1="include", in2="include", ex1="exclude", ex2="include"), part="all")
        # Each S4 row stands for 40 / 2 = 20 records: one forwarded, one not.
        self.assertEqual(result["weighted"]["forwarded"], round((2 + 20) / 42, 3))
        self.assertEqual(result["full_text_reads_in_frame"], 22)
        self.assertEqual(result["weighted"]["recall"], 1.0)

    def test_one_labellers_votes_are_scored_only_as_an_interim_reference(self):
        result = scoring.score(LABELS, run(open="include"), reference_from="a", part="all")
        self.assertEqual((result["scored"], result["table"]["fp"]), (1, 1))
        self.assertIn("INTERIM", scoring.report([result], scoring.agreement(LABELS)))

    def test_the_labellers_agreement_is_kappa_over_what_both_labelled(self):
        agreed = scoring.agreement(LABELS)
        self.assertEqual((agreed["labellers"], agreed["both"]), (["a", "b"], 4))
        self.assertEqual(agreed["kappa_forward"], 0.5)


class ComparedOnTheSameRecords(unittest.TestCase):
    def test_runs_are_cut_to_the_records_all_of_them_decided(self):
        first, second = scoring.paired_runs([run(in1="include", in2="include"), run(in2="exclude", ex1="exclude")])
        self.assertEqual((list(first["records"]), list(second["records"])), (["in2"], ["in2"]))

    def test_recall_differences_are_tested_on_the_discordant_positives(self):
        first = scoring.score(LABELS, run(in1="include", in2="include", ex1="include", ex2="include"), part="all")
        second = scoring.score(LABELS, run(in1="exclude", in2="exclude", ex1="include", ex2="include"), part="all")
        test = scoring.mcnemar(first, second)
        self.assertEqual((test["forwarded_only_by_first"], test["forwarded_only_by_second"], test["p_exact"]),
                         (2, 0, 0.5))
        self.assertIn("exact McNemar p = 0.5", scoring.report([first, second], scoring.agreement(LABELS)))


class TheBaseline(unittest.TestCase):
    def test_the_stored_votes_on_the_reference_protocol_decide_by_the_automated_rule(self):
        same = {"inclusion_criteria": ["Adults"], "exclusion_criteria": []}
        other = {"inclusion_criteria": ["Children"], "exclusion_criteria": []}
        first, second, third = "review-1", "review-2", "review-3"
        states = {first: other, second: same, third: same}
        manifest = {"protocol_from": third, "items": [
            {"record_key": "split", "seen": [{"review": second,
                                              "votes": ["exclude", "include", "uncertain"]}]},
            {"record_key": "out", "seen": [{"review": second, "votes": ["exclude"] * 3}]},
            {"record_key": "elsewhere", "seen": [{"review": first, "votes": ["include"] * 3}]}]}
        records = scoring.baseline(manifest, states)["records"]
        self.assertEqual(records["split"]["decision"], "include")
        self.assertEqual(records["out"]["decision"], "exclude")
        self.assertNotIn("elsewhere", records)


class TheReplay(unittest.TestCase):
    def test_it_resumes_where_it_stopped_and_refuses_another_configuration(self):
        from kherad.agents.screening.models import ScreeningDecision

        class Screener:
            def __init__(self, n: int) -> None:
                self.identity, self.model_version = f"m{n}", "fake/screening-criteria-v2"

            def __call__(self, record, state):
                return ScreeningDecision(record["record_key"], "include", [], record["abstract"], "", "low",
                                         "screening_agent", self.model_version)
        with tempfile.TemporaryDirectory() as tmp:
            saved = reference.OUT, scoring.RUNS, reference._read_state
            reference.OUT, scoring.RUNS = Path(tmp), Path(tmp) / "runs"
            records = {f"k{n}": {"record_key": f"k{n}", "title": "T", "abstract": f"abstract {n}"} for n in range(3)}
            reference._read_state = lambda _review: {
                "review_config": {"research_question": "q"}, "inclusion_criteria": ["Adults"],
                "exclusion_criteria": [], "records": records}
            (Path(tmp) / "manifest.json").write_text(json.dumps({"items": [{"record_key": k} for k in records]}))
            try:
                screeners = [Screener(n) for n in range(3)]
                with contextlib.redirect_stdout(io.StringIO()):
                    scoring.replay("r1", {}, False, screeners, limit=2)
                    finished = scoring.replay("r1", {}, False, screeners)
                self.assertEqual(sorted(finished["records"]), ["k0", "k1", "k2"])
                self.assertEqual(finished["records"]["k0"]["decision"], "include")
                with self.assertRaises(SystemExit):
                    scoring.replay("r1", {"fulltext_only_criteria": ["Adults"]}, False, screeners)
                with self.assertRaises(ValueError):
                    scoring.replay_state(reference._read_state(""), {"inclusion_criteria": []})
            finally:
                reference.OUT, scoring.RUNS, reference._read_state = saved


if __name__ == "__main__":
    unittest.main()
