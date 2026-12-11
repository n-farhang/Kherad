"""Title/abstract screening through the orchestrator: three votes, grounding, consensus and the checkpoint."""
import unittest

from kherad.agents.fulltext.retrieval import FullTextRetriever
from kherad.agents.screening.mock import conservative_mock_evaluator
from kherad.agents.screening.planner import ScreeningAgent
from kherad.agents.screening.tool import ScreeningTool
from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import SearchRepository
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import HumanDecision
from kherad.infrastructure.store import ReviewStateStore


class ScreeningTests(unittest.TestCase):
    def test_conservative_human_override_and_prisma(self):
        store = ReviewStateStore(":memory:")
        store.create("screen", 1, {"status": "running", "screening": {}, "next_record_index": 0, "prisma": {"records_identified": 3, "duplicate_occurrences": 1}})
        repo = SearchRepository(store.connection)
        records = [
            BibliographicRecord("eligible AI study", "pubmed", abstract="human patients outcome", doi="10.3/a"),
            BibliographicRecord("animal study", "pubmed", abstract="animal model", doi="10.3/b"),
            BibliographicRecord("missing abstract", "pubmed", abstract=None, doi="10.3/c"),
        ]
        repo.ingest(records, "q")
        rows = [(key, {**raw, "record_key": key}) for key, raw in repo.records()]
        orchestrator = Orchestrator("screen", store, ScreeningAgent(rows, conservative_mock_evaluator), {"title_abstract_screening": ScreeningTool(conservative_mock_evaluator)}, max_retries=1)
        self.assertEqual(orchestrator.run()["status"], "awaiting_human")
        self.assertEqual(store.get_state("screen")["screening"][rows[0][0]]["automated_consensus"]["recommendation"], "include")
        orchestrator.approve_human(HumanDecision(True, "reviewer", "missing abstract requires inclusion review", decision="include"))
        orchestrator.run()
        orchestrator.approve_human(HumanDecision(True, "reviewer", "exclude animal study", decision="exclude"))
        orchestrator.run()
        orchestrator.approve_human(HumanDecision(True, "reviewer", "include after review", decision="include"))
        self.assertEqual(store.get_state("screen")["screening"][rows[2][0]]["human_final_decision"]["decision"], "include")
        self.assertEqual(orchestrator.run()["status"], "awaiting_human")
        orchestrator.approve_human(HumanDecision(True, "reviewer", "approved", decision=None))
        self.assertEqual(store.get_state("screen")["status"], "completed")
        self.assertEqual(store.reconstruct_state("screen"), store.get_state("screen"))

    def test_retrieval_failure_is_not_exclusion(self):
        store = ReviewStateStore(":memory:")
        store.create("retrieve", 1, {"status": "running", "prisma": {}})
        observation = FullTextRetriever({}, "/tmp/kherad-retrieval-test").execute(
            store.get_state("retrieve"), type("Action", (), {"input": {"record_key": "missing"}})()
        )
        self.assertTrue(observation.success)
        self.assertFalse(observation.result["available"])
        self.assertNotIn("screening", observation.result["state_update"])

    def test_three_independent_recommendations_require_human(self):
        from kherad.agents.screening.models import ScreeningDecision
        record = {"record_key": "r", "title": "study", "abstract": "human outcome"}
        evaluators = [
            lambda r, s: ScreeningDecision("r", "include", ["population"], "human", "eligible", "low", "a", "1"),
            lambda r, s: ScreeningDecision("r", "exclude", ["population"], "human", "not eligible", "low", "b", "1"),
            lambda r, s: ScreeningDecision("r", "uncertain", ["population"], None, "unclear", "high", "c", "1"),
        ]
        observation = ScreeningTool(evaluators).execute({}, type("Action", (), {"input": {"record_key": "r", "record": record}})())
        payload = observation.result["decision"]
        self.assertEqual(payload["automated_consensus"]["agreement"], "complete disagreement")
        self.assertIsNone(payload["human_final_decision"], "the tool must never decide inclusion")
        # The reviewer is still required; the request is now raised by the agent once
        # the corpus is assessed, rather than stopping the run after every record.
        self.assertFalse(observation.result["needs_human"])
        self.assertTrue(ScreeningTool(evaluators, gate_each_record=True)
                        .execute({}, type("Action", (), {"input": {"record_key": "r", "record": record}})())
                        .result["needs_human"])


if __name__ == "__main__":
    unittest.main()


class ScreeningSequenceTests(unittest.TestCase):
    """The evaluators assess the corpus, then the reviewer works the queue."""

    def _state(self, screened=None):
        return {"status": "running", "records": {"a": {"title": "A"}, "b": {"title": "B"}},
                "screening": screened or {}}

    def _agent(self, **kwargs):
        from kherad.agents.screening.planner import ScreeningAgent
        return ScreeningAgent(None, **kwargs)

    def test_it_assesses_every_record_before_asking_for_a_decision(self):
        agent = self._agent()
        first = agent.choose_action(self._state())
        self.assertEqual(first.name, "screen_title_abstract")
        self.assertFalse(first.requires_human, "the run stopped before the corpus was assessed")
        # one record assessed, the other not: still assessing, still no checkpoint
        part = agent.choose_action(self._state({"a": {"human_final_decision": None}}))
        self.assertEqual(part.name, "screen_title_abstract")
        self.assertEqual(part.input["record_key"], "b")

    def test_once_assessed_it_opens_one_decision_at_a_time(self):
        screened = {"a": {"human_final_decision": None}, "b": {"human_final_decision": None}}
        action = self._agent().choose_action(self._state(screened))
        self.assertEqual(action.name, "evidence_human_review")
        self.assertTrue(action.requires_human)
        self.assertEqual(action.input["target"], "screening")
        self.assertEqual(action.input["target_id"], "a")

    def test_it_moves_to_the_next_undecided_record(self):
        screened = {"a": {"human_final_decision": {"decision": "exclude"}},
                    "b": {"human_final_decision": None}}
        self.assertEqual(self._agent().choose_action(self._state(screened)).input["target_id"], "b")

    def test_a_withdrawn_entry_is_not_put_to_the_reviewer_again(self):
        screened = {"a": {"human_final_decision": None, "withdrawn": True},
                    "b": {"human_final_decision": {"decision": "include"}}}
        self.assertEqual(self._agent().choose_action(self._state(screened)).name, "screening_complete")

    def test_the_phase_completes_only_when_every_record_is_decided(self):
        screened = {"a": {"human_final_decision": {"decision": "include"}},
                    "b": {"human_final_decision": {"decision": "exclude"}}}
        action = self._agent().choose_action(self._state(screened))
        self.assertEqual(action.name, "screening_complete")
        self.assertTrue(action.requires_human)

    def test_without_a_human_requirement_it_does_not_queue_human_decisions(self):
        """Unattended, an undecided record gets the protocol's automated decision —
        it is not put in front of a reviewer, and it is not skipped either.

        This previously asserted screening_complete, which encoded a real bug:
        records screened before the review was switched to unattended had neither
        decision, were passed over, and left the review counted nowhere.
        """
        screened = {"a": {"human_final_decision": None}, "b": {"human_final_decision": None}}
        action = self._agent(human_required=False).choose_action(self._state(screened))
        self.assertEqual(action.name, "apply_automated_screening")
        self.assertFalse(action.requires_human)
        self.assertEqual(sorted(action.input["record_keys"]), ["a", "b"])

    def test_unattended_a_record_set_aside_waits_for_a_person_not_the_rule(self):
        """No model assessed it; the rule would read its empty consensus as an include."""
        from kherad.agents.screening.tool import AutomatedScreeningDecisionTool
        from kherad.domain.contracts import Action
        aside = {"human_final_decision": None, "assessment_set_aside": "no model answered",
                 "automated_consensus": {"recommendation": "no consensus"}}
        screened = {"a": {"human_final_decision": None}, "b": aside}
        action = self._agent(human_required=False).choose_action(self._state(screened))
        self.assertEqual(action.input["record_keys"], ["a"])
        alone = self._agent(human_required=False).choose_action(self._state({"a": {"automated_final_decision": {
            "decision": "include"}}, "b": aside}))
        self.assertEqual((alone.name, alone.input["target_id"]), ("evidence_human_review", "b"))
        applied = AutomatedScreeningDecisionTool().execute(self._state(screened), Action(
            "apply_automated_screening", "automated_screening_decision", {"record_keys": ["b"]}))
        self.assertEqual(applied.result["applied"], 0, "the tool refuses it too")

    def test_the_phase_completes_once_automated_decisions_exist(self):
        screened = {"a": {"automated_final_decision": {"decision": "include"}},
                    "b": {"automated_final_decision": {"decision": "exclude"}}}
        action = self._agent(human_required=False).choose_action(self._state(screened))
        self.assertEqual(action.name, "screening_complete")


class ScreeningWithoutAReviewerTests(unittest.TestCase):
    """An opt-in mode. It must never be mistakable for a reviewed screen."""

    def _tool(self, votes, human_required=False):
        from kherad.agents.screening.models import ScreeningDecision
        evaluators = [(lambda v: (lambda r, s: ScreeningDecision("r", v, ["p"], "human", "why", "low", n, "1")))(v)
                      for n, v in zip("abc", votes)]
        return ScreeningTool(evaluators, human_required=human_required)

    def _run(self, votes, human_required=False):
        record = {"record_key": "r", "title": "study", "abstract": "human outcome"}
        action = type("Action", (), {"input": {"record_key": "r", "record": record}})()
        return self._tool(votes, human_required).execute({}, action).result["decision"]

    def test_by_default_nothing_is_decided_automatically(self):
        payload = self._run(["include"] * 3, human_required=True)
        self.assertIsNone(payload["human_final_decision"])
        self.assertNotIn("automated_final_decision", payload)

    def test_a_consensus_becomes_the_decision_in_its_own_field(self):
        payload = self._run(["exclude"] * 3)
        self.assertIsNone(payload["human_final_decision"], "an automated decision must never pose as a human one")
        auto = payload["automated_final_decision"]
        self.assertEqual(auto["decision"], "exclude")
        self.assertTrue(auto["automated"])
        self.assertIsNone(auto["reviewer"])
        self.assertEqual(auto["resolution_rule"], "consensus")

    def test_disagreement_resolves_towards_the_recoverable_error(self):
        auto = self._run(["include", "exclude", "uncertain"])["automated_final_decision"]
        self.assertEqual(auto["decision"], "include")
        self.assertEqual(auto["resolution_rule"], "no consensus resolves to include")

    def test_three_who_are_all_unsure_are_not_called_a_disagreement(self):
        """A converter review showed "3/3 agreement" beside "no consensus resolves to include"."""
        auto = self._run(["uncertain"] * 3)["automated_final_decision"]
        self.assertEqual((auto["decision"], auto["agreement"]), ("include", "3/3 agreement"))
        self.assertEqual(auto["resolution_rule"], "uncertain resolves to include")

    def _run_with_exclusion(self, span, votes=("include", "include", "exclude")):
        """The exclusion vote names a criterion and a reason and quotes ``span``."""
        from kherad.agents.screening.models import ScreeningDecision

        def make(name, vote):
            if vote == "exclude":
                return lambda r, s: ScreeningDecision("r", "exclude", ["E2"], span, "E2 is met", "low", name, "1",
                                                      exclusion_reason="wrong_population")
            return lambda r, s: ScreeningDecision("r", vote, ["I1"], "human", "fine", "low", name, "1")
        tool = ScreeningTool([make(n, v) for n, v in zip("abc", votes)], human_required=False)
        record = {"record_key": "r", "title": "study", "abstract": "human outcome"}
        action = type("Action", (), {"input": {"record_key": "r", "record": record}})()
        return tool.execute({}, action).result["decision"]["automated_final_decision"]

    def test_an_include_over_a_grounded_exclusion_is_flagged_for_a_person(self):
        """One exclusion criterion met is the whole answer on eligibility. A majority
        may still include over it, and the count is honoured, but the record is
        not closed as a clean include: that vote observed something."""
        auto = self._run_with_exclusion("outcome")
        self.assertEqual(auto["decision"], "include")
        self.assertEqual(auto["resolution_rule"], "consensus")
        self.assertTrue(auto["needs_verification"])
        self.assertEqual(auto["dissenting_exclusion"]["exclusion_reason"], "wrong_population")
        self.assertEqual(auto["dissenting_exclusion"]["criteria_evaluated"], ["E2"])
        self.assertIsNone(auto["unverified_evidence"], "the flag is the dissent, not a citation defect")

    def test_an_exclusion_that_quotes_nothing_in_the_record_observed_nothing(self):
        auto = self._run_with_exclusion("a sentence the abstract does not contain")
        self.assertEqual(auto["decision"], "include")
        self.assertIsNone(auto["dissenting_exclusion"])
        self.assertTrue(auto["needs_verification"], "still flagged, for the ungrounded citation")
        self.assertEqual(auto["unverified_evidence"], 1)

    def test_a_grounded_exclusion_that_carried_is_not_a_dissent(self):
        auto = self._run_with_exclusion("outcome", votes=("exclude", "exclude", "include"))
        self.assertEqual(auto["decision"], "exclude")
        self.assertIsNone(auto["dissenting_exclusion"])
        self.assertFalse(auto["needs_verification"])

    def test_the_counts_ignore_it_unless_the_protocol_authorised_it(self):
        from kherad.domain.derivations import derive_prisma_counts
        item = {"automated_final_decision": {"decision": "exclude"}, "human_final_decision": None}
        state = {"screening": {"r": item}, "prisma": {}, "fulltext_eligibility": {}}
        self.assertEqual(derive_prisma_counts(state)["records_screened"], 0)
        state["review_config"] = {"screening_policy": {"human_required": False}}
        self.assertEqual(derive_prisma_counts(state)["records_screened"], 1)
        self.assertEqual(derive_prisma_counts(state)["title_abstract_excluded"], 1)

    def test_a_reviewer_decision_always_outranks_an_automated_one(self):
        from kherad.domain.derivations import final_decision
        item = {"human_final_decision": {"decision": "include"},
                "automated_final_decision": {"decision": "exclude"}}
        state = {"review_config": {"screening_policy": {"human_required": False}}}
        self.assertEqual(final_decision(item, state)["decision"], "include")

    def test_a_record_decided_on_its_title_is_marked_and_counted(self):
        from kherad.agents.reporting import build_prisma_report
        from kherad.agents.screening.models import ScreeningDecision
        title_only = lambda r, s: ScreeningDecision("r", "exclude", ["E1"], "mice", "title says mice", "high", "a", "1",
                                                    exclusion_reason="wrong_population", title_only=True)
        record = {"record_key": "r", "title": "Glucose in mice", "abstract": ""}
        action = type("Action", (), {"input": {"record_key": "r", "record": record}})()
        payload = ScreeningTool([title_only] * 3, human_required=False).execute({}, action).result["decision"]
        self.assertTrue(payload["title_only"])
        self.assertTrue(payload["agent_decision_a"]["title_only"])
        state = {"screening": {"r": payload, "s": {"title_only": False, "automated_final_decision": {"decision": "include"}}},
                 "fulltext_eligibility": {}, "prisma": {}, "records": {"r": {}, "s": {}},
                 "review_config": {"screening_policy": {"human_required": False}}}
        report = build_prisma_report(state, [])
        self.assertEqual(report["title_only_screened"], 1)
        self.assertTrue(any("title alone" in field for field in report["missing_fields"]))

    def test_the_report_says_no_person_screened(self):
        from kherad.agents.reporting import build_prisma_report
        state = {"screening": {"r": {"automated_final_decision": {"decision": "include"}}},
                 "fulltext_eligibility": {}, "prisma": {}, "records": {"r": {}},
                 "review_config": {"screening_policy": {"human_required": False}}}
        report = build_prisma_report(state, [])
        self.assertTrue(any("unvalidated automated screen" in field for field in report["missing_fields"]),
                        f"the report did not disclose it: {report['missing_fields']}")

    def test_the_phase_can_actually_complete_without_a_reviewer(self):
        """The mode is useless if the completion gate refuses what the counts accept."""
        from kherad.application import undecided_records
        from kherad.domain.derivations import derive_prisma_counts
        state = {
            "review_config": {"screening_policy": {"human_required": False}},
            "screening": {"r1": {"human_final_decision": None,
                                 "automated_final_decision": {"decision": "include", "automated": True}}},
            "fulltext_eligibility": {}, "prisma": {},
        }
        self.assertEqual(undecided_records(state, "screening"), [],
                         "the completion gate would refuse a phase the counts call complete")
        self.assertEqual(derive_prisma_counts(state)["records_screened"], 1)

    def test_an_unauthorised_automated_decision_still_blocks_completion(self):
        from kherad.application import undecided_records
        state = {"screening": {"r1": {"human_final_decision": None,
                                      "automated_final_decision": {"decision": "include"}}}}
        self.assertEqual(undecided_records(state, "screening"), ["r1"],
                         "an automated decision the protocol never authorised was treated as final")
