"""A review counts studies; a search returns references. They are not the same.

One trial is often published more than once. Until reports were linked to
studies, the review counted each publication as a study, and the synthesis
guard that refuses to pool two reports of one trial could never fire because
nothing ever recorded that they were one trial.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.agents.study import (
    STRONG,
    WEAK,
    StudyLinkingTool,
    link_candidates,
    merged_links,
    registrations_in,
    studies_of,
    study_of,
    unresolved_candidates,
)
from kherad.agents.synthesis.tool import shared_study_reports
from kherad.domain.contracts import Action
from kherad.domain.derivations import derive_prisma_counts
from kherad.domain.execution import included_keys
from tests.support.demo_review import REVIEW_ID, demo_service

TRIAL = "Registered with ClinicalTrials.gov, NCT01234567, before enrolment began."


def review(mode="automated", **records):
    """A state with included reports and nothing linked yet."""
    base = {"review_config": {"execution_policy": {"mode": mode, "human_checkpoints":
                                                   [] if mode == "automated" else ["extraction"]}},
            "records": {}, "extraction": {}, "retrieval": {}, "fulltext_eligibility": {}}
    for key, record in records.items():
        rid = record.pop("id")
        base["records"][rid] = record
        base["fulltext_eligibility"][rid] = {"full_text_available": True,
                                             "automated_final_decision": {"decision": "include", "automated": True}}
    return base


class Identity(unittest.TestCase):
    def test_a_report_with_no_link_is_its_own_study(self):
        state = {"report_study_links": {}}
        self.assertEqual(study_of(state, "10.1/a"), "10.1/a")
        self.assertEqual(studies_of(state, ["10.1/a", "10.1/b"]), {"10.1/a": ["10.1/a"], "10.1/b": ["10.1/b"]})

    def test_registration_identifiers_are_recognised(self):
        found = registrations_in("NCT01234567 and ISRCTN12345678 and ACTRN12615000001234 and CRD42020123456")
        self.assertEqual(sorted(found), ["anzctr:ACTRN12615000001234", "clinicaltrials.gov:NCT01234567",
                                         "isrctn:ISRCTN12345678", "prospero:CRD42020123456"])
        self.assertEqual(registrations_in("no identifiers here"), set())

    def test_a_chain_of_links_lands_on_one_study(self):
        links = merged_links({"report_study_links": {"c": "b"}}, [("b", "a")])
        self.assertEqual({"b": "a", "c": "a"}, links)
        state = {"report_study_links": links}
        self.assertEqual(studies_of(state, ["a", "b", "c"]), {"a": ["a", "b", "c"]})


class Linking(unittest.TestCase):
    def setUp(self):
        self.state = review(
            preprint={"id": "10.1/preprint", "title": "Actigraphy and readmission", "abstract": TRIAL,
                      "authors": ["Ito K"], "publication_date": "2024-01-01"},
            journal={"id": "10.1/journal", "title": "Actigraphy and readmission risk in adults",
                     "abstract": "Trial registration: NCT01234567.", "authors": ["Ito K"],
                     "publication_date": "2025-06-01"},
            other={"id": "10.1/other", "title": "A different question about sleep", "abstract": "None.",
                   "authors": ["Lee B"], "publication_date": "2024-03-01"},
            twin_a={"id": "10.1/twin_a", "title": "One title, two records", "authors": ["Sun Q"],
                    "publication_date": "2023-01-01"},
            twin_b={"id": "10.1/twin_b", "title": "One title, two records.", "authors": ["Sun Q"],
                    "publication_date": "2023-01-01"})
        self.reports = sorted(self.state["records"])

    def run_tool(self, state=None):
        state = state or self.state
        obs = StudyLinkingTool().execute(state, Action("link_studies", "study_linking", {"reports": self.reports}))
        self.assertTrue(obs.success)
        update = obs.result["state_update"]
        return {**state, **update}, obs

    def test_a_shared_registration_number_is_strong_evidence(self):
        candidates = link_candidates(self.state, self.reports)
        strong = [c for c in candidates if c["method"] == STRONG]
        self.assertEqual(len(strong), 1)
        self.assertEqual({strong[0]["report_id"], strong[0]["matched_report"]}, {"10.1/preprint", "10.1/journal"})
        self.assertEqual(strong[0]["evidence"], ["clinicaltrials.gov:NCT01234567"])
        self.assertFalse(strong[0]["human_required"])

    def test_bibliographic_similarity_is_weak_evidence_and_asks_a_person(self):
        weak = [c for c in link_candidates(self.state, self.reports) if c["method"] == WEAK]
        self.assertEqual(len(weak), 1)
        self.assertEqual({weak[0]["report_id"], weak[0]["matched_report"]}, {"10.1/twin_a", "10.1/twin_b"})
        self.assertTrue(weak[0]["human_required"])

    def test_automated_links_on_registration_and_keeps_the_rest_apart_saying_so(self):
        state, obs = self.run_tool()
        self.assertEqual((obs.result["linked"], obs.result["awaiting_review"]), (1, 0))
        grouped = studies_of(state, self.reports)
        self.assertEqual(len(grouped), 4, "five reports, four studies")
        self.assertEqual(sorted(grouped["10.1/journal"]), ["10.1/journal", "10.1/preprint"])
        weak = next(c for c in state["study_link_candidates"] if c["method"] == WEAK)
        self.assertEqual(weak["resolved"], "distinct")
        self.assertTrue(weak["automated"])
        self.assertIn("not adjudicated by a reviewer", weak["note"])

    def test_with_a_person_at_extraction_the_weak_pair_waits(self):
        state, obs = self.run_tool(review(
            mode="human_in_loop",
            twin_a={"id": "10.1/twin_a", "title": "One title, two records", "authors": ["Sun Q"],
                    "publication_date": "2023-01-01"},
            twin_b={"id": "10.1/twin_b", "title": "One title, two records.", "authors": ["Sun Q"],
                    "publication_date": "2023-01-01"}))
        self.assertEqual(obs.result["awaiting_review"], 1)
        self.assertEqual(len(unresolved_candidates(state)), 1)
        self.assertIsNotNone(obs.uncertainty)

    def test_the_synthesis_guard_can_now_fire(self):
        state, _ = self.run_tool()
        shared = shared_study_reports(state["report_study_links"], self.reports)
        self.assertEqual(list(shared), ["10.1/journal"])
        self.assertEqual(sorted(shared["10.1/journal"]), ["10.1/journal", "10.1/preprint"])

    def test_prisma_counts_studies_apart_from_reports(self):
        state, _ = self.run_tool()
        counts = derive_prisma_counts(state)
        self.assertEqual(counts["reports_included"], 5)
        self.assertEqual(counts["studies_included"], 4)


class ReviewerOverride(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])
        self.service.update_configuration({"execution_policy": {"mode": "automated", "human_checkpoints": []}})
        for phase in ("criteria", "search", "deduplication", "ai_screening", "retrieval"):
            self.service.run_phase(phase)
        state = self.store.get_state(REVIEW_ID)
        self.included = included_keys(state, "fulltext_eligibility")
        # The link is a statement about any two records in the review; the demo
        # includes one report at full text, so the pair here is drawn from the pool.
        self.pair = sorted(state["records"])[:2]

    def test_a_reviewer_can_link_and_unlink_and_both_are_recorded(self):
        a, b = self.pair
        self.service.resolve_study_link(a, b, "same_study", "same cohort, follow-up paper")
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(study_of(state, a), study_of(state, b))
        # Reversible: the reviewer looked again and they are different trials.
        self.service.resolve_study_link(a, b, "distinct", "different trials; the registration was miscited")
        state = self.store.get_state(REVIEW_ID)
        self.assertNotEqual(study_of(state, a), study_of(state, b))
        view = self.service.study_links()
        self.assertEqual(view["studies_included"], view["reports_included"], "nothing linked among the included set")
        actions = [e["action"] for e in self.store.events(REVIEW_ID)]
        self.assertEqual(actions.count("study_link_resolved"), 2, "both statements are in the ledger")
        self.assertEqual(self.store.reconstruct_state(REVIEW_ID), state)

    def test_a_link_needs_a_reason_and_two_real_records(self):
        a, b = self.pair
        with self.assertRaises(ValueError):
            self.service.resolve_study_link(a, b, "same_study", "")
        with self.assertRaises(ValueError):
            self.service.resolve_study_link(a, a, "same_study", "itself")
        with self.assertRaises(ValueError):
            self.service.resolve_study_link(a, b, "merge", "wrong resolution")
        with self.assertRaises(KeyError):
            self.service.resolve_study_link(a, "10.9/nonexistent", "same_study", "no such record")

    def test_decisions_and_provenance_survive_a_link(self):
        a, b = self.pair
        before = {k: dict(v) for k, v in self.store.get_state(REVIEW_ID)["screening"].items()}
        eligibility = {k: dict(v) for k, v in self.store.get_state(REVIEW_ID)["fulltext_eligibility"].items()}
        self.service.resolve_study_link(a, b, "same_study", "one trial, two papers")
        state = self.store.get_state(REVIEW_ID)
        self.assertEqual(state["screening"], before, "linking is not a merge of the records")
        self.assertEqual(state["fulltext_eligibility"], eligibility)
        self.assertIn(a, state["records"]); self.assertIn(b, state["records"])
