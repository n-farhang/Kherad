"""The screening priority orders the reviewer's queue and the full-text phase, and decides nothing."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext.agent import FullTextAgent
from kherad.domain.derivations.priority import by_priority, screening_priority, vote_priority

INCLUSION = ["Adults", "A wearable accelerometer was used", "Published in a peer-reviewed journal"]
EXCLUSION = ["Animal studies"]
SNAPSHOT = {"inclusion": INCLUSION, "exclusion": EXCLUSION, "fulltext_only": [INCLUSION[2]],
            "core": [{"criterion": INCLUSION[1], "terms": ["accelerometer"], "reason": None}]}


def vote(*judgements: tuple[str, str, bool | None], decision: str = "uncertain") -> dict:
    return {"decision": decision,
            "criterion_judgements": [{"id": key, "judgement": value, "grounded": grounded}
                                     for key, value, grounded in judgements]}


def entry(*votes: dict) -> dict:
    return {"criteria_snapshot": SNAPSHOT, **dict(zip(("agent_decision_a", "agent_decision_b", "agent_decision_c"), votes))}


class TheScore(unittest.TestCase):
    def test_only_checked_evidence_counts_and_a_core_criterion_counts_double(self):
        core = {"I2"}
        self.assertEqual(vote_priority(vote(("I1", "met", True), ("I2", "met", True)), core), 3.0)
        self.assertEqual(vote_priority(vote(("I1", "met", False), ("I2", "met", None)), core), 0.0)
        self.assertEqual(vote_priority(vote(("I1", "not_met", True)), core), -2.0)
        self.assertEqual(vote_priority(vote(("E1", "met", True)), core), -2.0)
        self.assertEqual(vote_priority(vote(("E1", "not_met", None)), core), 0.0)
        self.assertEqual(vote_priority(vote(("I2", "absent", None), ("I1", "absent", None)), core), -1.0)

    def test_a_holistic_vote_scores_by_its_decision(self):
        self.assertEqual([vote_priority({"decision": d}, set()) for d in ("include", "uncertain", "exclude")],
                         [2.0, 0.0, -2.0])

    def test_a_record_scores_the_mean_of_its_independent_votes_with_core_read_from_its_snapshot(self):
        record = entry(vote(("I1", "met", True), ("I2", "met", True)), vote(("I2", "absent", None)),
                       {"decision": "include"})
        record["deliberation"] = {"positions": [{"decision": "exclude"}] * 3}
        self.assertEqual(screening_priority(record), round((3 - 1 + 2) / 3, 2))
        self.assertIsNone(screening_priority({}))
        self.assertIsNone(screening_priority(None))

    def test_the_order_is_highest_first_unscored_last_and_ties_keep_their_place(self):
        screening = {"low": entry({"decision": "exclude"}), "tie1": entry({"decision": "uncertain"}),
                     "high": entry({"decision": "include"}), "tie2": entry({"decision": "uncertain"})}
        self.assertEqual(by_priority(["none", "low", "tie1", "high", "tie2"], screening),
                         ["high", "tie1", "tie2", "low", "none"])


class WhatItOrders(unittest.TestCase):
    def test_the_full_text_phase_takes_up_the_likeliest_include_first_and_still_takes_up_all(self):
        screening = {"weak": {**entry(vote(("I1", "met", True))), "automated_final_decision": {"decision": "include"}},
                     "strong": {**entry(vote(("I1", "met", True), ("I2", "met", True))),
                                "automated_final_decision": {"decision": "include"}}}
        state = {"screening": screening, "records": {"weak": {}, "strong": {}},
                 "review_config": {"screening_policy": {"human_required": False},
                                   "execution_policy": {"mode": "automated", "human_checkpoints": []}}}
        agent = FullTextAgent(None, INCLUSION, [])
        self.assertEqual(agent._reports(state), ["strong", "weak"])
        self.assertEqual(agent.choose_action(state).input["record_key"], "strong")

    def test_the_reviewer_queue_puts_the_likeliest_include_first_and_shows_the_score(self):
        from kherad.application.registry import ReviewRegistry
        with tempfile.TemporaryDirectory() as tmp:
            registry = ReviewRegistry(data_dir=Path(tmp), reviewer="me")
            registry.create({"title": "t", "research_question": "q", "search_sources": ["pubmed"], "version": 1,
                             "inclusion_criteria": INCLUSION, "exclusion_criteria": EXCLUSION,
                             "human_approval_gates": ["criteria", "search", "screening", "final"]}, "r")
            service = registry.service("r")
            screening = {"first_in": entry({"decision": "exclude"}), "second_in": entry({"decision": "include"})}
            service.store.record_event("r", event_id="screened", action="seed", state_update={
                "screening": screening, "records": {"first_in": {"title": "A"}, "second_in": {"title": "B"}}})
            queue = service.queue("screening")
            self.assertEqual([item["record_id"] for item in queue["items"]], ["second_in", "first_in"])
            self.assertEqual([item["priority"] for item in queue["items"]], [2.0, -2.0])
            self.assertEqual({item["record_id"]: item["priority"] for item in queue["all_items"]},
                             {"first_in": -2.0, "second_in": 2.0})


if __name__ == "__main__":
    unittest.main()
