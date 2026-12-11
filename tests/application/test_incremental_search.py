"""Searching the same review again, months later, without losing what it knows.

A review is not finished when its first search is. The tests here run a second
and third search over a review that has already screened and assessed papers,
and check the two halves of the promise: everything already decided is left
exactly as it was, and only what is genuinely new enters the workflow.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from examples.research_demo_review import RECORDS, OfflineAdapter
from kherad.agents.search.models import BibliographicRecord
from kherad.application.service import ingest as service_module
from tests.support.demo_review import DECISIONS, REVIEW_ID, demo_service, statuses

#: A later search finds one genuinely new paper, one it already had, and the
#: new one twice — the three things a repeat search actually returns.
NEW_PAPER = BibliographicRecord(
    "Gradient boosting for readmission after elective surgery", "pubmed", ["Nakamura T"],
    "J Surg Inform", "2025-02-01", doi="10.1000/demo.5", pmid="1005",
    abstract="Adults undergoing elective surgery; gradient boosting predicted 30-day readmission with an AUROC of 0.78.")
ALREADY_HELD = RECORDS[0]          # 10.1000/demo.1, found by the first search


def batch_rows(service):
    return service.search_batches()["batches"]


class Fixture(unittest.TestCase):
    """A demo review whose first search has already run. No cases of its own."""

    mode = "automated"
    checkpoints: list = []

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), self.checkpoints)
        self.service.update_configuration(
            {"execution_policy": {"mode": self.mode, "human_checkpoints": self.checkpoints}})

    def state(self):
        return self.store.get_state(REVIEW_ID)

    def search_again(self, records, *, update=True):
        """A later run of the protocol query, returning ``records``."""
        self.service.adapters["pubmed"] = OfflineAdapter(records)
        return self.service.new_search({"kind": "systematic", "sources": ["pubmed"],
                                        "query": "readmission", "update": update,
                                        "note": "annual update of the database search"})

class IncrementalSearch(Fixture):
    """Fully automated: the default for these cases."""

    # ---------------------------------------------------------------- 1, 2, 3
    def test_a_new_unique_paper_enters_the_pool_and_the_workflow(self):
        result = self.search_again([NEW_PAPER])
        summary = result["summary"]
        self.assertEqual((summary["previous_records"], summary["retrieved"], summary["new_unique"]), (4, 1, 1))
        self.assertEqual((summary["duplicates"], summary["already_known"], summary["already_processed"]), (0, 0, 0))
        self.assertEqual(summary["new_requiring_screening"], 1)
        self.assertIn("10.1000/demo.5", self.state()["records"])
        self.assertEqual(len(batch_rows(self.service)), 2)

    def test_a_duplicate_within_the_new_search_is_retrieved_once(self):
        summary = self.search_again([NEW_PAPER, NEW_PAPER])["summary"]
        self.assertEqual((summary["retrieved"], summary["new_unique"], summary["duplicates"]), (2, 1, 1))
        self.assertEqual(len(self.state()["records"]), 5)

    def test_a_paper_a_previous_search_already_found_is_not_new(self):
        summary = self.search_again([ALREADY_HELD, NEW_PAPER])["summary"]
        self.assertEqual((summary["retrieved"], summary["new_unique"], summary["already_known"]), (2, 1, 1))
        found = self.service._repository().batches_for("10.1000/demo.1")
        self.assertEqual(sorted({b["seq"] for b in found}), [1, 2], "both searches are recorded against the record")
        self.assertEqual(len(found), 3, "two databases in the first search, one in the second")
        self.assertEqual(len(self.state()["records"]), 5, "the record was not duplicated in the pool")

    # ------------------------------------------------------------------- 4, 5
    def test_a_previously_screened_paper_keeps_its_decision(self):
        self.service.run_phase("criteria"); self.service.run_phase("search")
        self.service.run_phase("deduplication"); self.service.run_phase("ai_screening")
        before = {k: dict(v) for k, v in self.state()["screening"].items()}
        events_before = len([e for e in self.store.events(REVIEW_ID) if e["action"] == "screen_title_abstract"])
        summary = self.search_again([ALREADY_HELD, NEW_PAPER])["summary"]
        self.assertEqual(summary["already_processed"], 1, "the returning paper was already decided")
        after = self.state()["screening"]
        for key, item in before.items():
            self.assertEqual(after[key], item, f"{key} was touched by the new search")
        self.assertEqual(
            len([e for e in self.store.events(REVIEW_ID) if e["action"] == "screen_title_abstract"]),
            events_before, "nothing was screened again by the search itself")
        self.assertIsNone(self.state().get("screening_complete"), "screening re-opens for the new paper")
        self.assertIsNone(self.state().get("deduplicated"), "deduplication runs again over the combined pool")

    def test_a_previously_assessed_paper_keeps_its_full_text_work(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening", "retrieval"):
            self.service.run_phase(phase)
        state = self.state()
        eligibility = {k: dict(v) for k, v in (state.get("fulltext_eligibility") or {}).items()}
        retrieval = {k: dict(v) for k, v in (state.get("retrieval") or {}).items()}
        extraction = {k: dict(v) for k, v in (state.get("extraction") or {}).items()}
        self.assertTrue(eligibility, "the fixture must have assessed something to make this meaningful")
        self.search_again([ALREADY_HELD, NEW_PAPER])
        after = self.state()
        self.assertEqual(after["fulltext_eligibility"], eligibility)
        self.assertEqual(after["retrieval"], retrieval)
        self.assertEqual(after.get("extraction") or {}, extraction)
        # The set changed, so what described the set is no longer done — and says why.
        self.assertIsNone(after.get("fulltext_complete"))
        changed = after["evidence_base_changed"]
        self.assertEqual(changed["new_records"], 1)
        self.assertIn("evidence base", changed["note"])

    # ---------------------------------------------------------------------- 6
    def test_three_batches_are_kept_apart_and_in_order(self):
        self.search_again([NEW_PAPER])
        self.search_again([ALREADY_HELD])
        rows = batch_rows(self.service)
        self.assertEqual([r["seq"] for r in rows], [1, 2, 3])
        self.assertEqual([r["retrieved"] for r in rows], [5, 1, 1])
        self.assertEqual([r["new_records"] for r in rows], [4, 1, 0])
        self.assertTrue(all(r["kind"] == "systematic" and r["status"] == "completed" for r in rows))
        self.assertEqual(rows[2]["updates_batch"], rows[1]["batch_id"], "a repeat names the batch it updates")
        self.assertEqual(rows[1]["introduced"], 1)

    # ------------------------------------------------------------------- 7, 8
    def test_a_manual_search_is_its_own_kind_of_batch(self):
        record = BibliographicRecord("Found in a reference list", "hand_search", ["Ito K"], "J Rev", "2024-05-01",
                                     doi="10.1000/demo.9")
        with mock.patch.object(service_module, "resolve", return_value=record):
            result = self.service.new_search({"kind": "manual", "identifiers": ["10.1000/demo.9"],
                                              "method": "citation_chasing",
                                              "note": "reference list of Alvarez 2023"})
        self.assertEqual(result["kind"], "manual")
        self.assertEqual(result["summary"]["new_unique"], 1)
        manual = [r for r in batch_rows(self.service) if r["kind"] == "manual"]
        self.assertEqual(len(manual), 1)
        self.assertEqual(manual[0]["source"], "citation_chasing")
        self.assertEqual(manual[0]["query"], "reference list of Alvarez 2023")
        counts = self.service._repository().identification_summary()
        self.assertEqual(counts["identified_from_hand_search"], 1)
        self.assertEqual(counts["identified_from_databases"], 5)

    def test_a_systematic_search_records_its_query_dates_and_configuration(self):
        self.service.adapters["pubmed"] = OfflineAdapter([NEW_PAPER])
        self.service.new_search({"kind": "systematic", "sources": ["pubmed"], "query": "readmission 2025",
                                 "date_from": "2025-01-01", "date_to": "2025-12-31", "update": True,
                                 "note": "date-limited update"})
        batch = batch_rows(self.service)[-1]
        self.assertEqual((batch["kind"], batch["method"], batch["source"]), ("systematic", "api", "pubmed"))
        self.assertTrue(batch["query"].startswith("(readmission 2025)"), batch["query"])
        self.assertEqual((batch["date_from"], batch["date_to"]), ("2025-01-01", "2025-12-31"))
        self.assertEqual(batch["note"], "date-limited update")
        self.assertIn("workflow_version", batch["config"])
        self.assertTrue(batch["searched_at"])

    # ---------------------------------------------------------------------- 9
    def test_a_confirmed_search_refuses_a_quiet_addition_and_accepts_a_declared_update(self):
        self.service.run_phase("criteria"); self.service.run_phase("search")
        self.assertEqual(self.state().get("search_sufficiency_basis"), "human_approval")
        self.service.adapters["pubmed"] = OfflineAdapter([NEW_PAPER])
        with self.assertRaises(RuntimeError):
            self.service.new_search({"kind": "systematic", "sources": ["pubmed"], "query": "readmission"})
        self.search_again([NEW_PAPER])       # update=True
        state = self.state()
        self.assertIsNone(state.get("search_approved"), "the confirmation is asked again over the search as it now is")
        self.assertIsNone(state.get("search_sufficiency_basis"))

    def test_restart_and_resume_after_an_update_search(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        self.search_again([ALREADY_HELD, NEW_PAPER])
        from kherad.application import HumanReviewService
        from kherad.application.composition import build_default_orchestrator
        fresh = HumanReviewService(self.store, REVIEW_ID, "researcher",
                                   build_default_orchestrator(REVIEW_ID, self.store),
                                   adapters={"pubmed": OfflineAdapter([NEW_PAPER])},
                                   orchestrator_factory=lambda: build_default_orchestrator(REVIEW_ID, self.store))
        self.assertEqual([r["seq"] for r in batch_rows(fresh)], [1, 2], "the batches survive the restart")
        started = fresh.start_run(); self.assertTrue(started.get("started"), started)
        fresh._run_thread.join(180)
        self.assertIsNone(fresh._run_error)
        state = self.store.get_state(REVIEW_ID)
        self.assertIn("10.1000/demo.5", state["screening"], "the new paper was screened after the restart")
        self.assertEqual(self.store.reconstruct_state(REVIEW_ID), state)


class AutomatedMode(Fixture):
    def test_the_runner_screens_only_the_new_paper_and_carries_on(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening", "retrieval",
                      "ai_eligibility", "extraction", "risk_bias", "synthesis", "prisma"):
            if statuses(self.service.phases())[phase] != "COMPLETED":
                self.service.run_phase(phase)
        before = {k: dict(v) for k, v in self.state()["screening"].items()}
        self.assertTrue(self.state().get("report_approved"))
        self.search_again([ALREADY_HELD, NEW_PAPER])
        self.assertIsNone(self.state().get("report_approved"), "the report described a set that has changed")
        started = self.service.start_run(); self.assertTrue(started.get("started"), started)
        self.service._run_thread.join(180)
        self.assertIsNone(self.service._run_error)
        state = self.state()
        for key, item in before.items():
            self.assertEqual(state["screening"][key], item, f"{key} was re-decided")
        self.assertIn("10.1000/demo.5", state["screening"])
        self.assertTrue(state.get("report_approved"), "the report was regenerated over the new set")


class HumanInTheLoop(Fixture):
    mode = "human_in_loop"
    checkpoints = ["screening", "final"]

    def test_only_the_new_paper_reaches_the_reviewer(self):
        self.service.run_phase("criteria"); self.service.run_phase("search")
        self.service.run_phase("deduplication"); self.service.run_phase("ai_screening")
        for _ in range(8):
            actions = [a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision"]
            if not actions:
                break
            rid = actions[0]["target_id"]; decision, reason = DECISIONS[rid]
            self.service.submit(rid, decision, reason, note="first pass"); self.service.run()
        decided = {k: v["human_final_decision"]["decision"] for k, v in self.state()["screening"].items()
                   if v.get("human_final_decision")}
        self.assertEqual(len(decided), 4)
        self.search_again([ALREADY_HELD, NEW_PAPER])
        started = self.service.start_run(); self.assertTrue(started.get("started"), started)
        self.service._run_thread.join(180)
        state = self.state()
        self.assertEqual(state.get("pending_gate"), "evidence_human_review")
        waiting = [a for a in self.service.queue()["actions"] if a["kind"] == "evidence_decision"]
        self.assertEqual([a["target_id"] for a in waiting], ["10.1000/demo.5"],
                         "only the paper nobody has judged is put to the reviewer")
        for key, decision in decided.items():
            self.assertEqual(state["screening"][key]["human_final_decision"]["decision"], decision)


class StepByStep(Fixture):
    mode = "step_by_step"

    def test_each_phase_of_the_update_runs_on_its_own(self):
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        self.search_again([ALREADY_HELD, NEW_PAPER])
        s = statuses(self.service.phases())
        self.assertEqual(s["search"], "READY", s)          # the confirmation is asked again
        self.service.run_phase("search")
        s = statuses(self.service.phases())
        self.assertEqual(s["deduplication"], "READY", s)
        self.service.run_phase("deduplication")
        s = statuses(self.service.phases())
        self.assertEqual(s["ai_screening"], "READY", s)
        self.service.run_phase("ai_screening")
        state = self.state()
        self.assertIn("10.1000/demo.5", state["screening"])
        self.assertEqual(len([e for e in self.store.events(REVIEW_ID) if e["action"] == "screen_title_abstract"]), 5,
                         "four from the first pass, one for the new paper")
        self.assertFalse(self.state().get("retrieval"), "nothing downstream ran on its own")


class ImportRecordsTheQueryThatProducedThem(Fixture):
    """The query is what you ran; the file is what it returned. They are stored apart."""

    RIS = ("TY  - JOUR\nTI  - Wearable sensors for readmission prediction\n"
           "AU  - Nakamura, T\nPY  - 2025\nDO  - 10.1000/demo.7\n"
           "AB  - Adults after surgery; gradient boosting predicted readmission.\nER  -\n")

    def test_the_batch_holds_the_query_as_run_not_the_protocol_one(self):
        adapted = '("wearable"[tiab] OR actigraphy[tiab]) AND readmission[tiab]'
        result = self.service.import_records({
            "source": "embase", "content": self.RIS, "filename": "embase-export.ris",
            "query": adapted, "searched_at": "2026-02-01", "note": "query adapted to this database's syntax"})
        self.assertEqual(result["parsed"], 1)
        batch = next(b for b in self.service.search_batches()["batches"] if b["batch_id"] == result["batch_id"])
        self.assertEqual(batch["query"], adapted, "the batch records the query that produced the file")
        self.assertEqual(batch["source"], "embase")
        self.assertEqual(batch["method"], "file_import")
        self.assertEqual(batch["config"]["filename"], "embase-export.ris")
        self.assertIn("adapted", batch["note"])
        self.assertEqual(batch["retrieved"], 1)
        self.assertIn("10.1000/demo.7", self.state()["records"])

    def test_an_import_without_a_query_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.service.import_records({"source": "embase", "content": self.RIS, "query": "   "})
        self.assertIn("query", str(caught.exception))


class PubMedExports(unittest.TestCase):
    """What PubMed actually hands you: MEDLINE, as .nbib or as .txt."""

    MEDLINE = ("PMID- 39123456\nOWN - NLM\nDP  - 2025 Mar\n"
               "TI  - Wearable accelerometry and machine learning for chronic\n"
               "      disease prediction.\n"
               "AB  - Gradient boosting on wrist accelerometry from 4,000 adults.\n"
               "FAU - Nakamura, Taro\nAU  - Nakamura T\nFAU - Okafor, Blessing\nAU  - Okafor B\n"
               "TA  - J Med Internet Res\nJT  - Journal of medical Internet research\n"
               "LID - S1234-5678(24)00123-4 [pii]\nLID - 10.2196/12345 [doi]\n"
               "PMC - PMC1234567\n\n"
               "PMID- 39123457\nDP  - 2024\nTI  - A second paper.\nAB  - Another abstract.\n"
               "FAU - Ito, Kenji\nTA  - Sensors\nAID - 10.3390/s24010001 [doi]\n")

    def test_both_pubmed_export_filenames_are_read_as_medline(self):
        from kherad.agents.search.importers import detect_format, parse_records
        for filename in ("pubmed-39123456.txt", "citations.nbib", "csv-export", None):
            self.assertEqual(detect_format(self.MEDLINE, filename), "medline", filename)
            records, used = parse_records(self.MEDLINE, "pubmed", "auto", filename)
            self.assertEqual((used, len(records)), ("medline", 2), filename)

    def test_the_identifiers_that_deduplication_depends_on_survive(self):
        from kherad.agents.search.importers import parse_records
        first, second = parse_records(self.MEDLINE, "pubmed", "auto", "x.nbib")[0]
        self.assertEqual(first.doi, "10.2196/12345", "the pii must not be taken for the DOI")
        self.assertEqual(first.pmid, "39123456")
        self.assertEqual(first.identifiers.get("pmcid"), "PMC1234567")
        self.assertEqual(first.authors, ["Nakamura, Taro", "Okafor, Blessing"], "each author once")
        self.assertIn("chronic disease prediction", first.title)
        self.assertIn("4,000 adults", first.abstract)
        self.assertEqual(first.journal, "J Med Internet Res")
        self.assertEqual((second.doi, second.pmid), ("10.3390/s24010001", "39123457"))

    def test_ris_and_bibtex_still_take_their_own_paths(self):
        from kherad.agents.search.importers import parse_records
        ris = "TY  - JOUR\nTI  - A RIS record\nAU  - Smith, J\nPY  - 2023\nDO  - 10.1/ris\nER  -\n"
        self.assertEqual(parse_records(ris, "embase", "auto", "export.ris")[1], "ris")
        bib = "@article{k, title={A BibTeX record}, author={Smith, J}, year={2023}, doi={10.1/bib}}\n"
        self.assertEqual(parse_records(bib, "embase", "auto", "export.bib")[1], "bibtex")
        csv = "title,doi\nA delimited record,10.1/csv\n"
        self.assertEqual(parse_records(csv, "embase", "auto", "export.csv")[1], "delimited")

    def test_a_pubmed_export_imports_into_a_review(self):
        import tempfile
        from pathlib import Path

        from tests.support.demo_review import REVIEW_ID, demo_service
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, service = demo_service(Path(tmp.name), [])
        result = service.import_records({"source": "pubmed", "content": self.MEDLINE,
                                         "filename": "pubmed-export.txt", "query": "actigraphy[tiab]",
                                         "searched_at": "2026-03-01"})
        self.assertEqual((result["format"], result["parsed"]), ("medline", 2))
        records = store.get_state(REVIEW_ID)["records"]
        self.assertIn("10.2196/12345", records, "keyed by DOI, so deduplication can work")
        self.assertIn("10.3390/s24010001", records)
