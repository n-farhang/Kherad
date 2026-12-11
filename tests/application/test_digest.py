"""The digest is bounded by construction and derived from the same functions as the UI."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import RECORDS, OfflineAdapter, build_review
from kherad.agents.planning import LENS_TOOLS, DigestLimits, ReviewLens, render_digest, state_digest
from kherad.application import HumanReviewService
from kherad.application.composition import build_default_orchestrator
from kherad.domain.derivations import prisma_counts

REVIEW_ID = "demo-readmission-review"


def synthetic_state(record_count: int) -> dict:
    """A review large enough that nobody would put its records in a prompt."""
    records, screening = {}, {}
    for index in range(record_count):
        key = f"10.1000/rec.{index}"
        records[key] = {"title": f"Wearable accelerometry and chronic disease cohort study {index}",
                        "abstract": "A" * 1200, "year": 2020 + index % 5}
        screening[key] = {
            "record_key": key, "record_snapshot": records[key],
            "automated_consensus": {"agreement": "unanimous", "decision": "include"},
            "human_final_decision": {"decision": "include" if index % 3 else "exclude",
                                     "standardized_reason": None if index % 3 else "wrong_population"},
        }
    return {
        "review_id": "big", "status": "running", "workflow_version": 1,
        "review_config": {"title": "A large review", "research_question": "Does it scale?",
                          "search_sources": ["pubmed", "scopus", "ieee_xplore"]},
        "inclusion_criteria": [f"Inclusion criterion number {i} " + "x" * 400 for i in range(20)],
        "exclusion_criteria": [f"Exclusion criterion number {i} " + "y" * 400 for i in range(20)],
        "records": records, "screening": screening, "fulltext_eligibility": {},
        "retrieval": {}, "extraction": {}, "risk_of_bias": {}, "prisma": {},
        "criteria_approved": True, "search_approved": True, "deduplicated": True,
        "searched_sources": ["pubmed", "scopus"],
    }


class BoundednessTests(unittest.TestCase):
    def test_a_ten_thousand_record_review_still_fits_in_a_prompt(self):
        digest = state_digest(synthetic_state(10_000))
        brief = render_digest(digest)
        self.assertLess(len(brief), DigestLimits().max_chars,
                        "the brief outgrew its ceiling; a bigger review would break the planner")

    def test_the_brief_barely_grows_between_ten_and_ten_thousand_records(self):
        small = len(render_digest(state_digest(synthetic_state(10))))
        large = len(render_digest(state_digest(synthetic_state(10_000))))
        self.assertLess(abs(large - small), 200,
                        f"the brief scales with review size ({small} vs {large} chars)")

    def test_no_record_is_listed_in_the_brief(self):
        brief = render_digest(state_digest(synthetic_state(500)))
        self.assertNotIn("10.1000/rec.", brief, "records leaked into the brief; that is what the lens is for")
        self.assertIn("500 record(s) held", brief)

    def test_criteria_are_capped_and_carry_their_identifiers(self):
        digest = state_digest(synthetic_state(10))
        self.assertLessEqual(len(digest["inclusion_criteria"]), DigestLimits().max_criteria + 1)
        self.assertTrue(digest["inclusion_criteria"][0].startswith("I1: "))
        self.assertTrue(digest["exclusion_criteria"][0].startswith("E1: "))
        self.assertIn("more)", digest["inclusion_criteria"][-1])


class PhaseCriticalFactsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store, _ = build_review(Path(self.tmp.name))
        self.service = HumanReviewService(self.store, REVIEW_ID, "tester",
                                          build_default_orchestrator(REVIEW_ID, self.store),
                                          adapters={"pubmed": OfflineAdapter(RECORDS)})
        self.service.search_metadata({"query": "ml AND readmission", "sources": ["pubmed"]})
        self.service.run()

    def _lens(self) -> ReviewLens:
        state = self.store.get_state(REVIEW_ID)
        return ReviewLens(state, self.store.events(REVIEW_ID))

    def test_it_carries_the_facts_a_planner_cannot_act_without(self):
        digest = self._lens().digest()
        for key in ("status", "active_stage", "pending_gate", "stages", "counts",
                    "inclusion_criteria", "open_checkpoints"):
            self.assertIn(key, digest)
        self.assertTrue(digest["stages"], "no stage status reached the digest")
        self.assertEqual(digest["status"], self.store.get_state(REVIEW_ID)["status"])

    def test_counts_are_the_same_numbers_the_prisma_report_uses(self):
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(self._lens().digest()["counts"], prisma_counts(state)["counts"],
                         "the digest recomputed counts instead of deriving them")

    def test_an_open_checkpoint_is_visible(self):
        digest = self._lens().digest()
        self.assertEqual(digest["pending_gate"], "approve_criteria")
        self.assertIn("approve_criteria", [item["gate"] for item in digest["open_checkpoints"]])

    def test_the_brief_renders_without_placeholders(self):
        brief = self._lens().brief()
        self.assertIn("REVIEW demo-readmission-review", brief)
        self.assertIn("STAGES", brief)
        self.assertNotIn("None", brief.replace("no records", ""))


class LensTests(unittest.TestCase):
    def setUp(self):
        self.lens = ReviewLens(synthetic_state(100))

    def test_find_records_pages_and_never_exceeds_its_cap(self):
        page = self.lens.find_records(limit=500)
        self.assertEqual(page["total"], 100)
        self.assertLessEqual(len(page["records"]), DigestLimits().max_records_page)

    def test_find_records_filters_by_decision(self):
        excluded = self.lens.find_records(phase="screening", decision="exclude", limit=25)
        self.assertTrue(excluded["records"])
        self.assertTrue(all(row["decision"] == "exclude" for row in excluded["records"]))
        self.assertLess(excluded["total"], 100)

    def test_find_records_filters_by_title(self):
        page = self.lens.find_records(query="cohort study 42")
        self.assertEqual(page["total"], 1)
        self.assertEqual(page["records"][0]["record_id"], "10.1000/rec.42")

    def test_an_unknown_phase_is_refused_rather_than_silently_ignored(self):
        with self.assertRaises(ValueError):
            self.lens.find_records(phase="synthesis")

    def test_offset_walks_the_whole_collection_without_repeats(self):
        seen = []
        for offset in range(0, 100, 25):
            seen += [row["record_id"] for row in self.lens.find_records(limit=25, offset=offset)["records"]]
        self.assertEqual(len(seen), 100)
        self.assertEqual(len(set(seen)), 100)

    def test_tool_schemas_describe_every_lens_method(self):
        self.assertEqual({tool["name"] for tool in LENS_TOOLS},
                         {"review_digest", "find_records", "record_detail"})
        for tool in LENS_TOOLS:
            self.assertEqual(tool["parameters"]["type"], "object")


if __name__ == "__main__":
    unittest.main()
