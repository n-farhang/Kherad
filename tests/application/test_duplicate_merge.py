"""The same paper entered twice -- once with its DOI, once from a reference list -- is one record."""
import itertools
import tempfile
import unittest
from pathlib import Path

from kherad.agents.dedup.tool import DeduplicationTool
from kherad.application.service import HumanReviewService
from kherad.domain.audits import validate_completion
from kherad.domain.contracts import Action
from kherad.domain.derivations import derive_prisma_counts
from kherad.domain.execution import CHECKPOINTS, MODES
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.store import ReviewStateStore

TITLE = "Geriatric depression and anxiety screening via deep learning using activity tracking"
RECORDS = {"10.1002/gps.6071": {"title": TITLE, "doi": "10.1002/gps.6071"},
           "bib:copy": {"title": TITLE},
           "10.1/a": {"title": "A study with a long enough title", "doi": "10.1/a"},
           "10.1/b": {"title": "A study with a long enough title", "doi": "10.1/b"}}
AUTOMATED = {"execution_policy": {"mode": "automated", "human_checkpoints": []}}


def dedup(policy):
    state = {StateKey.RECORDS: RECORDS, "review_config": policy}
    obs = DeduplicationTool().execute(state, Action("deduplicate_records", "deduplication"))
    return {c["record_key"]: c for c in obs.result.state_update[StateKey.DEDUPLICATION_CANDIDATES]}


class TheRule(unittest.TestCase):
    def test_an_unidentified_copy_is_the_duplicate_and_the_identified_record_is_kept(self):
        found = dedup(AUTOMATED)
        copy = found["bib:copy"]
        self.assertEqual((copy["matched_key"], copy["resolved"]), ("10.1002/gps.6071", "duplicate"))
        # Different identifiers are still two records for a person to call; automation keeps both.
        self.assertEqual(found["10.1/b"]["resolved"], "distinct")

    def test_with_a_reviewer_nothing_is_resolved_for_them(self):
        found = dedup({"execution_policy": {"mode": "human_in_loop"}})
        self.assertFalse(found["bib:copy"]["resolved"])
        self.assertEqual(found["bib:copy"]["method"], "normalized_title_unidentified")

    def test_a_human_in_loop_review_that_hands_screening_to_the_runner_is_not_left_waiting(self):
        found = dedup({"execution_policy": {"mode": "human_in_loop", "human_checkpoints": []}})
        self.assertEqual(found["10.1/b"]["resolved"], "distinct")
        self.assertTrue(found["10.1/b"]["automated"])


class ToolAndAuditAgree(unittest.TestCase):
    """The tool settles a candidate by rule exactly when the audit would not wait for a person.

    Were they to disagree, either a candidate nobody will answer blocks
    completion, or one a person was asked to call is decided for them.
    """

    def test_for_every_mode_and_checkpoint_list(self):
        lists = [None] + [list(c) for n in range(len(CHECKPOINTS) + 1)
                          for c in itertools.combinations(CHECKPOINTS, n)]
        for mode, listed in itertools.product(MODES, lists):
            policy = {"mode": mode, **({} if listed is None else {"human_checkpoints": listed})}
            config = {"execution_policy": policy}
            candidates = list(dedup(config).values())
            left = sorted(c["record_key"] for c in candidates if not c.get("resolved"))
            audit = validate_completion({"review_config": config, StateKey.DEDUPLICATION_CANDIDATES: candidates},
                                        require_status=False)
            blocking = sorted(u.rsplit(": ", 1)[1] for u in audit.unresolved
                              if u.startswith("unresolved possible duplicate"))
            with self.subTest(mode=mode, human_checkpoints=listed):
                self.assertEqual(blocking, left)
                # And the audit, given the same candidates unresolved, waits exactly where the tool would have.
                raw = [{**c, "resolved": False} for c in candidates]
                waits = any(u.startswith("unresolved possible duplicate") for u in validate_completion(
                    {"review_config": config, StateKey.DEDUPLICATION_CANDIDATES: raw}, require_status=False).unresolved)
                self.assertEqual(waits, bool(left))


class MergedPairsAreCounted(unittest.TestCase):
    """A pair resolved as one paper is a duplicate removed, on every run of the step."""

    def _prisma(self, state):
        obs = DeduplicationTool().execute(state, Action("deduplicate_records", "deduplication"))
        return obs.result["state_update"][StateKey.PRISMA]

    def test_the_automated_rule_counts_the_copy_it_drops(self):
        prisma = self._prisma({StateKey.RECORDS: RECORDS, "review_config": AUTOMATED})
        self.assertEqual((prisma["records_identified"], prisma["unique_records"], prisma["duplicate_occurrences"]),
                         (len(RECORDS), len(RECORDS) - 1, 1))

    def test_a_reviewers_merge_survives_a_later_run(self):
        first = {StateKey.RECORDS: RECORDS, "review_config": {}}
        obs = DeduplicationTool().execute(first, Action("deduplicate_records", "deduplication"))
        update = obs.result["state_update"]
        self.assertEqual(update[StateKey.PRISMA]["unique_records"], len(RECORDS))
        candidates = [dict(c, resolved="duplicate", reviewer="me") if c["record_key"] == "10.1/b" else c
                      for c in update[StateKey.DEDUPLICATION_CANDIDATES]]
        # What resolve_duplicate leaves behind: the pair merged and the stored counts moved by one.
        stored = {"records_identified": len(RECORDS), "unique_records": len(RECORDS) - 1, "duplicate_occurrences": 1}
        again = {**first, StateKey.DEDUPLICATION_CANDIDATES: candidates, StateKey.PRISMA: stored}
        self.assertEqual(self._prisma(again), stored)
        self.assertEqual(self._prisma({**again, StateKey.PRISMA: self._prisma(again)}), stored)


class CountedOneWay(unittest.TestCase):
    """Every writer of the counters counts merged pairs the same way."""

    MERGED = [{"record_key": "10.1/b", "matched_key": "10.1/a", "resolved": "duplicate", "reviewer": "me"}]

    def _prisma(self, state):
        obs = DeduplicationTool().execute(state, Action("deduplicate_records", "deduplication"))
        return obs.result["state_update"][StateKey.PRISMA]

    def test_without_a_repository_a_merge_already_in_the_stored_figure_is_not_counted_twice(self):
        state = {StateKey.RECORDS: RECORDS, "review_config": {}, StateKey.DEDUPLICATION_CANDIDATES: self.MERGED,
                 StateKey.PRISMA: {"unique_records": 3, "duplicate_occurrences": 1}}
        self.assertEqual(self._prisma(state),
                         {"records_identified": 4, "unique_records": 3, "duplicate_occurrences": 1})

    def test_without_a_repository_a_record_added_since_is_identified(self):
        records = {**RECORDS, "10.1/new": {"title": "Another study, with a different long title", "doi": "10.1/new"}}
        state = {StateKey.RECORDS: records, "review_config": {}, StateKey.DEDUPLICATION_CANDIDATES: self.MERGED,
                 StateKey.PRISMA: {"records_identified": 4, "unique_records": 3, "duplicate_occurrences": 1}}
        self.assertEqual(self._prisma(state),
                         {"records_identified": 5, "unique_records": 4, "duplicate_occurrences": 1})

    def test_a_resolution_is_counted_from_the_repository_not_moved_by_one(self):
        """A merge made before the step counted its own was never taken off; taking it back adds nothing."""
        from kherad.application.service.decisions import _counts_after

        class Repository:
            count_records, count_occurrences = (lambda self: 100), (lambda self: 105)

        class Service:
            def _repository(self):
                return Repository()
        legacy = {StateKey.PRISMA: {"unique_records": 100, "duplicate_occurrences": 5}}
        distinct = [{"record_key": "bib:copy", "resolved": "distinct"}]
        self.assertEqual(_counts_after(Service(), legacy, distinct, "distinct", "duplicate"),
                         {"records_identified": 105, "unique_records": 100, "duplicate_occurrences": 5})
        self.assertEqual(_counts_after(Service(), legacy, self.MERGED, "duplicate", None),
                         {"records_identified": 105, "unique_records": 99, "duplicate_occurrences": 6})


class MergingInPlace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        store = ReviewStateStore(str(Path(self.tmp.name) / "review.sqlite3"))
        entry = {StateKey.AUTOMATED_FINAL_DECISION: {"decision": "include", "automated": True}}
        store.create("r", 1, {
            "status": "running", "review_config": AUTOMATED, StateKey.RECORDS: RECORDS,
            StateKey.PRISMA: {"unique_records": 4, "duplicate_occurrences": 0},
            Phase.SCREENING.collection: {k: dict(entry) for k in RECORDS},
            Phase.RETRIEVAL.collection: {"bib:copy": {"available": False}},
            Phase.ELIGIBILITY.collection: {"bib:copy": {"report_id": "bib:copy", "full_text_available": False,
                                                        StateKey.AUTOMATED_FINAL_DECISION: {"decision": "not_retrieved"}}},
            StateKey.DEDUPLICATION_CANDIDATES: [
                {"record_key": "bib:copy", "matched_key": "10.1002/gps.6071", "resolved": "distinct", "automated": True},
                {"record_key": "10.1/b", "matched_key": "10.1/a", "resolved": "distinct", "reviewer": "me"}]})
        self.svc = HumanReviewService(store=store, review_id="r", default_reviewer="me")

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_automated_distinct_can_be_revised_and_the_copy_stops_counting(self):
        before = derive_prisma_counts(self.svc._state())
        with self.assertRaisesRegex(ValueError, "requires a note"):
            self.svc.resolve_duplicate("bib:copy", "duplicate", "")
        self.svc.resolve_duplicate("bib:copy", "duplicate", "same paper; the copy came from a reference list")
        state = self.svc._state()
        for phase in (Phase.SCREENING, Phase.RETRIEVAL, Phase.ELIGIBILITY):
            entry = state[phase.collection]["bib:copy"]
            self.assertTrue(entry["withdrawn"], phase)
            self.assertEqual(entry["withdrawn_reason"], "duplicate of 10.1002/gps.6071")
        self.assertFalse(state[Phase.SCREENING.collection]["10.1002/gps.6071"].get("withdrawn"))
        after = derive_prisma_counts(state)
        self.assertEqual(after["records_screened"], before["records_screened"] - 1)
        self.assertEqual(after["reports_not_retrieved"], before["reports_not_retrieved"] - 1)
        self.assertEqual(after["unique_records"], 3)
        candidate = next(c for c in state[StateKey.DEDUPLICATION_CANDIDATES] if c["record_key"] == "bib:copy")
        self.assertEqual((candidate["resolved"], candidate["revised_from"]), ("duplicate", "distinct"))

    def test_taking_back_an_automated_merge_of_an_unscreened_copy_reopens_screening(self):
        state = self.svc._state()
        candidates = [dict(c, resolved="duplicate") if c["record_key"] == "bib:copy" else c
                      for c in state[StateKey.DEDUPLICATION_CANDIDATES]]
        self.svc.store.record_event("r", event_id="merged", action="deduplicate_records", agent="a", state_update={
            StateKey.DEDUPLICATION_CANDIDATES: candidates, StateKey.SCREENING_COMPLETE: True, StateKey.DEDUPLICATED: True,
            Phase.SCREENING.collection: {"bib:copy": {"withdrawn": True}}})
        state = self.svc.resolve_duplicate("bib:copy", "distinct", "an erratum, not a copy")
        self.assertFalse(state[StateKey.SCREENING_COMPLETE])
        self.assertFalse(state[StateKey.DEDUPLICATED])
        self.assertIn("bib:copy", state["screening_reopened_for"])

    def test_taking_back_an_automated_merge_counts_the_record_again(self):
        state = self.svc._state()
        candidates = [dict(c, resolved="duplicate") if c["record_key"] == "bib:copy" else c
                      for c in state[StateKey.DEDUPLICATION_CANDIDATES]]
        self.svc.store.record_event("r", event_id="merged", action="deduplicate_records", agent="a", state_update={
            StateKey.DEDUPLICATION_CANDIDATES: candidates,
            StateKey.PRISMA: {"unique_records": 3, "duplicate_occurrences": 1}})
        state = self.svc.resolve_duplicate("bib:copy", "distinct", "an erratum, not a copy")
        prisma = state[StateKey.PRISMA]
        self.assertEqual((prisma["unique_records"], prisma["duplicate_occurrences"]), (4, 0))
        self.assertNotIn("screening_reopened_for", state, "it was screened before the rule dropped it")

    def test_a_reviewer_may_overrule_an_automated_screening_decision(self):
        self.svc.resolve_duplicate("bib:copy", "duplicate", "same paper")
        self.svc.store.record_event("r", event_id="x", action="seed", state_update={Phase.SCREENING.collection: {
            "10.1002/gps.6071": {StateKey.AUTOMATED_FINAL_DECISION: {"decision": "exclude", "automated": True}}}})
        self.svc.revise("10.1002/gps.6071", "screening", "include", None, "its duplicate copy was included")
        entry = self.svc._state()[Phase.SCREENING.collection]["10.1002/gps.6071"]
        self.assertEqual(entry[StateKey.HUMAN_FINAL_DECISION]["decision"], "include")
        self.assertEqual(entry["decision_history"][-1]["decision"], "exclude")
        self.assertTrue(entry["decision_history"][-1]["automated"])

    def test_the_phase_table_and_the_planner_agree_that_screening_is_done(self):
        # Traced on a stored review: 38 confirmed duplicates, their screening entries
        # withdrawn, showed as "38 pending" in the AI screening row -- which never
        # completed, so full text had no Run button -- while the planner had finished.
        from kherad.agents.screening.planner import ScreeningAgent
        from kherad.application.orchestration.table import phase_table
        from kherad.domain.execution import ExecutionPolicy
        self.svc.resolve_duplicate("bib:copy", "duplicate", "same paper")
        state = self.svc._state()
        row = next(r for r in phase_table(state, None, ExecutionPolicy.from_state(state))["phases"]
                   if r["key"] == "ai_screening")
        self.assertEqual(row["counts"], {"input": 3, "output": 3, "pending": 0, "failed": 0})
        self.assertEqual(row["status"], "COMPLETED")
        action = ScreeningAgent(records=None, human_required=False).choose_action(state)
        self.assertEqual(action.name, StateKey.SCREENING_COMPLETE, "the planner screens no duplicate either")

    def test_a_reviewers_own_resolution_stands(self):
        with self.assertRaises(KeyError):
            self.svc.resolve_duplicate("10.1/b", "duplicate", "changed my mind")


if __name__ == "__main__":
    unittest.main()
