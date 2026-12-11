"""Known-item validation: the one error agreement metrics cannot see.

Every other measure in this system uses the reviewer as the reference, so a
record all three agents and the reviewer wrongly excluded scores perfectly.
These tests pin the behaviour that catches it.
"""
from __future__ import annotations

import unittest

from kherad.agents.reporting import build_prisma_report
from kherad.domain.derivations import derive_workflow
from kherad.domain.recall import recall_warnings, trace_seeds, validate_recall


def _state(seeds, *, screening=None, eligibility=None, records=None):
    return {
        "status": "running",
        "review_config": {"validation": {"known_relevant": seeds}},
        "records": records if records is not None else {
            "10.1/a": {"title": "A wearable model of readmission", "doi": "10.1/a"},
            "10.1/b": {"title": "Actigraphy and Parkinson's", "doi": "10.1/b", "pmid": "999"},
        },
        "screening": screening or {},
        "fulltext_eligibility": eligibility or {},
    }


def _decided(decision):
    return {"human_final_decision": {"decision": decision, "reviewer": "r"}}


class SeedTracingTests(unittest.TestCase):
    def test_no_seed_set_means_recall_is_unmeasured_not_perfect(self):
        result = validate_recall(_state([]))
        self.assertFalse(result["measured"])
        self.assertNotIn("screening_recall", result)
        self.assertIn("makes no claim", result["note"])

    def test_a_seed_the_search_never_found_is_a_search_failure(self):
        result = validate_recall(_state(["10.1/missing"]))
        self.assertEqual(result["outcomes"], {"not_retrieved": 1})
        self.assertEqual(result["search_coverage"], 0.0)
        # Nothing reached a reviewer, so screening recall is undefined rather than 0.
        self.assertIsNone(result["screening_recall"])
        self.assertEqual(result["false_exclusions"], 0)

    def test_a_seed_a_reviewer_excluded_is_a_false_exclusion(self):
        result = validate_recall(_state(["10.1/a"], screening={"10.1/a": _decided("exclude")}))
        self.assertEqual(result["false_exclusions"], 1)
        self.assertEqual(result["screening_recall"], 0.0)
        self.assertEqual(result["misses"][0]["outcome"], "excluded_screening")

    def test_a_seed_that_survived_counts_as_recalled(self):
        result = validate_recall(_state(
            ["10.1/a"], screening={"10.1/a": _decided("include")},
            eligibility={"10.1/a": _decided("include")}))
        self.assertEqual(result["screening_recall"], 1.0)
        self.assertEqual(result["search_coverage"], 1.0)
        self.assertEqual(result["misses"], [])

    def test_a_seed_still_awaiting_a_decision_is_neither(self):
        result = validate_recall(_state(["10.1/a"]))
        self.assertEqual(result["pending"], 1)
        self.assertIsNone(result["screening_recall"])
        self.assertEqual(result["misses"], [])

    def test_seeds_match_on_pmid_and_on_a_bare_identifier(self):
        result = validate_recall(_state(["999"], screening={"10.1/b": _decided("include")},
                                        eligibility={"10.1/b": _decided("include")}))
        self.assertEqual(result["outcomes"], {"included": 1})

    def test_a_doi_url_matches_the_same_record(self):
        traced = trace_seeds(_state(["https://doi.org/10.1/A"]))
        self.assertEqual(traced[0]["record_key"], "10.1/a")

    def test_a_withdrawn_decision_does_not_count_as_a_decision(self):
        state = _state(["10.1/a"], screening={"10.1/a": {**_decided("exclude"), "withdrawn": True}})
        self.assertEqual(validate_recall(state)["outcomes"], {"pending": 1})


class SurfacingTests(unittest.TestCase):
    def test_the_screening_stage_warns_about_a_false_exclusion(self):
        state = _state(["10.1/a"], screening={"10.1/a": _decided("exclude")})
        stages = {s["key"]: s for s in derive_workflow(state)["stages"]}
        self.assertTrue(any("false exclusion" in w for w in stages["screening"]["warnings"]),
                        stages["screening"]["warnings"])

    def test_a_search_miss_is_named_as_a_search_problem_not_a_screening_one(self):
        warnings = recall_warnings(_state(["10.1/missing"]))
        self.assertTrue(any("search strategy, not screening" in w for w in warnings), warnings)

    def test_an_unvalidated_review_says_so_in_the_report(self):
        report = build_prisma_report(_report_state([]), _events())
        self.assertTrue(any("no known-relevant records were declared" in f
                            for f in report["missing_fields"]), report["missing_fields"])
        self.assertFalse(report["recall_validation"]["measured"])

    def test_a_validated_review_reports_its_recall(self):
        report = build_prisma_report(_report_state(["10.1/a"]), _events())
        self.assertTrue(report["recall_validation"]["measured"])
        self.assertEqual(report["recall_validation"]["screening_recall"], 1.0)
        self.assertFalse([f for f in report["missing_fields"] if "recall validation" in f])


def _events():
    return [{"agent": "a", "tool": "t", "model_version": "m", "prompt_version": "p", "timestamp": "t"}]


def _report_state(seeds):
    return {
        "review_config": {"validation": {"known_relevant": seeds}},
        "records": {"10.1/a": {"title": "A wearable model of readmission", "doi": "10.1/a"}},
        "screening": {"10.1/a": _decided("include")},
        "fulltext_eligibility": {"10.1/a": _decided("include")},
        "extraction": {}, "risk_of_bias": {}, "synthesis": {"result": {}},
        "prisma": {}, "searched_sources": ["pubmed"], "last_query": "q",
        "criteria_approved": True, "search_sufficient": True, "deduplicated": True,
        "screening_complete": True, "fulltext_complete": True, "risk_bias_complete": True,
        "synthesis_approved": True,
    }


if __name__ == "__main__":
    unittest.main()
