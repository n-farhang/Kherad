"""Up to two named reviewers, screening independently where a person decides."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.application.service import reviewers
from kherad.domain.config import normalise_reviewers
from kherad.domain.derivations import derive_workflow
from kherad.domain.state.keys import StateKey
from tests.support.demo_review import REVIEW_ID, demo_service


class NamingReviewers(unittest.TestCase):
    def test_names_or_name_objects_up_to_two_distinct(self):
        self.assertEqual(normalise_reviewers(["Ada", {"name": "Grace"}]), ["Ada", "Grace"])
        self.assertEqual(normalise_reviewers(None), []); self.assertEqual(normalise_reviewers([]), [])
        for bad in (["Ada", "ada"], [""], ["a", "b", "c"], "Ada"):
            with self.assertRaises(ValueError):
                normalise_reviewers(bad)

    def test_the_protocol_field_is_validated_on_load(self):
        from kherad.domain.config import ReviewConfig
        config = ReviewConfig(review_id="r", version=1, research_question="q", search_sources=["pubmed"],
                              human_approval_gates=["final"], reviewers=[{"name": "Ada"}, "Grace"])
        self.assertEqual(config.reviewers, ["Ada", "Grace"])
        with self.assertRaises(ValueError):
            ReviewConfig(review_id="r", version=1, research_question="q", search_sources=["pubmed"],
                         human_approval_gates=["final"], reviewers=["a", "b", "c", "d"])


class Base(unittest.TestCase):
    """The demo review at screening, with the named reviewers set on the protocol."""
    panel = ["Ada", "Grace"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), ["screening", "eligibility", "final"])
        if self.panel:
            self.service.update_configuration({"reviewers": self.panel})
        for phase in ("criteria", "search", "deduplication", "ai_screening"):
            self.service.run_phase(phase)
        self.active = self.service.queue("screening")["actions"][0]["target_id"]
        self.pending = [item["record_id"] for item in self.service.queue("screening")["items"]]

    def vote(self, who, record, decision, reason=None, **kw):
        with self.service.acting_as(who):
            return self.service.submit(record, decision, reason, "", **kw)

    def entry(self, record):
        return self.store.get_state(REVIEW_ID)["screening"][record]


class IndependentScreening(Base):
    def test_one_vote_is_not_a_decision_and_stays_hidden_from_the_other_reviewer(self):
        self.vote("Ada", self.active, "include")
        entry = self.entry(self.active)
        self.assertIsNone(entry.get(StateKey.HUMAN_FINAL_DECISION))
        self.assertEqual(list(entry["human_decisions"]), ["Ada"])
        with self.service.acting_as("Grace"):
            item = next(i for i in self.service.queue("screening")["items"] if i["record_id"] == self.active)
            self.assertEqual(item["review"]["human_decisions"], {}, "Grace has not voted; Ada's vote is hidden")
            self.assertEqual(item["review"]["votes_hidden"], 1)
            self.assertEqual(item["waiting_for"], ["Grace"])
            detail = self.service.record_detail(self.active)
            self.assertEqual(detail["screening"]["human_decisions"], {})
        with self.service.acting_as("Ada"):
            item = next(i for i in self.service.queue("screening")["items"] if i["record_id"] == self.active)
            self.assertEqual(item["your_vote"]["decision"], "include", "a reviewer always sees their own vote")

    def test_the_ledger_hides_the_other_reviewer_s_vote_until_yours_is_in(self):
        self.vote("Ada", self.active, "include")
        with self.service.acting_as("Grace"):
            events = self.service.events(50)["events"]
            vote = next(e for e in events if e["action"] == "human_vote_recorded")
            self.assertIsNone(vote["decision"]); self.assertTrue(vote["human"]["hidden"])
            listed = next(i for i in self.service.queue("screening")["all_items"] if i["record_id"] == self.active)
            self.assertIsNone(listed["your_vote"]); self.assertEqual(listed["waiting_for"], ["Grace"])
        with self.service.acting_as("Ada"):
            vote = next(e for e in self.service.events(50)["events"] if e["action"] == "human_vote_recorded")
            self.assertEqual(vote["decision"]["decision"], "include")

    def test_no_other_reading_of_the_ledger_shows_the_vote_either(self):
        """The overview's recent events, the record's own history, and the event
        opened on its own each showed Ada's vote to Grace before she had voted."""
        import json
        self.vote("Ada", self.active, "include")
        with self.service.acting_as("Grace"):
            overview = self.service.overview()
            history = self.service.record_detail(self.active)["events"]
            vote = next(e for e in history if e["action"] == "human_vote_recorded")
            detail = self.service.event_detail(vote["event_id"])
        for where, events in (("overview", overview["recent_events"] + [overview["last_event"]]),
                              ("record history", history)):
            votes = [e for e in events if e and e["action"] == "human_vote_recorded"]
            self.assertTrue(votes, where)
            self.assertTrue(all(e["decision"] is None for e in votes), where)
        self.assertNotIn("include", json.dumps({k: v for k, v in detail.items() if k != "input"}),
                         "the event opened on its own carries neither the vote nor the state it wrote")
        self.assertIn("hidden", detail)
        with self.service.acting_as("Ada"):
            mine = self.service.event_detail(vote["event_id"])
            self.assertEqual(mine["summary"]["decision"]["decision"], "include", "Ada sees her own vote")

    def test_agreement_by_everyone_is_the_decision_of_record(self):
        self.vote("Ada", self.active, "include"); self.vote("Grace", self.active, "include")
        final = self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]
        self.assertEqual(final["decision"], "include")
        self.assertEqual(final["reviewers"], ["Ada", "Grace"]); self.assertEqual(final["reviewer"], "Ada, Grace")
        self.assertEqual(final["how"], "reviewer_consensus"); self.assertFalse(final["resolved_conflict"])
        # the gate was open on this record, so it is resolved: nothing waits on it any more
        self.assertFalse(any(a["target_id"] == self.active for a in self.service.queue("screening")["actions"]))
        actions = [e["action"] for e in self.store.events(REVIEW_ID)]
        self.assertIn("human_vote_recorded", actions); self.assertIn("human_decision_attributed", actions)

    def test_a_disagreement_is_a_conflict_that_one_of_them_resolves(self):
        self.vote("Ada", self.active, "include"); self.vote("Grace", self.active, "exclude", "wrong_population")
        entry = self.entry(self.active)
        self.assertIsNone(entry.get(StateKey.HUMAN_FINAL_DECISION))
        self.assertEqual(set(entry["human_conflict"]["votes"]), {"Ada", "Grace"})
        q = self.service.queue("screening")
        self.assertEqual(q["conflicts"], [self.active])
        with self.service.acting_as("Grace"):
            # everyone has voted, so the conflict is visible to both, votes and all
            item = next(i for i in self.service.queue("screening")["items"] if i["record_id"] == self.active)
            self.assertEqual(item["review"]["human_decisions"]["Ada"]["decision"], "include")
        stages = {s["key"]: s for s in derive_workflow(self.store.get_state(REVIEW_ID), [], {})["stages"]}
        self.assertTrue(any("reviewers disagree" in w for w in stages["screening"]["warnings"]))
        with self.assertRaises(RuntimeError):
            self.vote("Ada", self.active, "include")   # already voted; not a resolution
        self.vote("Ada", self.active, "exclude", "wrong_population", resolution=True)
        final = self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]
        self.assertEqual((final["decision"], final["reviewer"], final["how"]), ("exclude", "Ada", "conflict_resolution"))
        self.assertTrue(final["resolved_conflict"])
        self.assertEqual(self.entry(self.active)["resolved_conflict"]["resolved_by"], "Ada")
        self.assertNotIn("human_conflict", self.entry(self.active))

    def test_a_reviewer_may_vote_on_any_pending_record_not_only_the_open_one(self):
        other = next(r for r in self.pending if r != self.active)
        self.vote("Grace", other, "include"); self.vote("Ada", other, "include")
        final = self.entry(other)[StateKey.HUMAN_FINAL_DECISION]
        self.assertEqual(final["decision"], "include")
        self.assertEqual(self.service.queue("screening")["actions"][0]["target_id"], self.active,
                         "the open gate is untouched; the finalised record is written directly")
        counts = self.store.get_state(REVIEW_ID)["prisma"]
        self.assertEqual(counts["records_screened"], 1)

    def test_a_name_the_protocol_does_not_know_cannot_vote(self):
        with self.assertRaises(RuntimeError):
            self.vote("Mallory", self.active, "include")
        with self.assertRaises(RuntimeError):
            self.service.submit(self.active, "include")   # the server's default reviewer is not on the panel
        self.assertEqual(self.service.set_session_reviewer("ada")["reviewer"], "Ada")
        with self.assertRaises(ValueError):
            self.service.set_session_reviewer("Mallory")

    def test_a_name_that_is_not_a_string_is_refused_as_such(self):
        with self.assertRaisesRegex(ValueError, "by name, a string"):
            self.service.set_session_reviewer({"choice": "Ada", "note": ""})

    def test_screening_completes_only_once_every_record_has_a_decision_of_record(self):
        rows = lambda: {r["key"]: r["status"] for r in self.service.phases()["phases"]}
        for record in self.pending:
            self.vote("Ada", record, "include")
        self.assertNotEqual(rows()["human_screening"], "COMPLETED", "one reviewer's votes are not decisions")
        self.assertEqual(len(self.service.queue("screening")["items"]), len(self.pending))
        for record in self.pending:
            self.vote("Grace", record, "include")
        self.assertEqual(self.service.queue("screening")["items"], [], "every record now has a decision of record")
        self.assertTrue(all(self.entry(r)[StateKey.HUMAN_FINAL_DECISION]["reviewers"] == ["Ada", "Grace"] for r in self.pending))


class AllVotedWithoutTheAgents(Base):
    """Two reviewers can vote every record before the agents run again; the
    review must then offer the step that confirms screening, not stall."""

    def test_screening_voted_through_offers_its_confirmation_and_then_retrieval(self):
        from tests.support.demo_review import statuses
        for record in self.pending:
            self.vote("Ada", record, "include"); self.vote("Grace", record, "include")
        table = self.service.phases()
        self.assertEqual(statuses(table)["human_screening"], "READY", "decided is not confirmed")
        self.assertEqual(table["next_action"], {"phase": "human_screening", "action": "RUN"})
        self.service.run_phase("human_screening")
        table = self.service.phases()
        self.assertEqual(statuses(table)["human_screening"], "COMPLETED")
        self.assertEqual(table["next_action"], {"phase": "retrieval", "action": "RUN"})


class OneReviewerOrNoPerson(Base):
    panel = []

    def test_a_single_reviewer_decides_as_before(self):
        self.service.submit(self.active, "include")
        final = self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]
        self.assertEqual(final["reviewer"], "researcher"); self.assertNotIn("reviewers", final)
        self.assertNotIn("human_decisions", self.entry(self.active))
        self.assertFalse(self.service.queue("screening")["multi_reviewer"])

    def test_names_without_a_human_checkpoint_change_nothing(self):
        self.service.update_configuration({"reviewers": ["Ada", "Grace"],
                                           "execution_policy": {"mode": "automated", "human_checkpoints": []}})
        state = self.store.get_state(REVIEW_ID)
        self.assertFalse(reviewers.is_multi(self.service, state, "screening"))


def _acting(service, name):
    """The service as a request from ``name`` sees it, outside a ``with`` block."""
    import types
    return types.SimpleNamespace(reviewer=name, reviewer_chosen=True)


class WithAccounts(Base):
    """Where the workspace has accounts, the protocol names accounts: 0, 1 or 2."""
    panel = []

    def setUp(self):
        super().setUp()
        from kherad.infrastructure.accounts import AccountStore
        self.service.accounts = AccountStore(Path(self.tmp.name) / "accounts.json")
        for name in ("ada", "grace", "alan"):
            self.service.accounts.add(name, f"{name} password 1")

    def name(self, *panel):
        self.service.update_configuration({"reviewers": list(panel)})

    def test_a_reviewer_must_be_an_account_and_is_stored_as_its_username(self):
        with self.assertRaises(ValueError) as refused:
            self.name("Ada", "Charles")
        self.assertIn("no account named 'Charles'", str(refused.exception))
        self.name("Ada", "GRACE")
        self.assertEqual(self.service.reviewers(), ["ada", "grace"])
        with self.assertRaises(ValueError):
            self.name("ada", "grace", "alan")

    def test_no_human_named_lets_any_account_decide_under_its_own_name(self):
        self.vote("alan", self.active, "include")
        self.assertEqual(self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]["reviewer"], "alan")

    def test_one_human_named_decides_alone(self):
        self.name("ada")
        with self.assertRaises(RuntimeError) as refused:
            self.vote("grace", self.active, "include")
        self.assertIn("Reviewer 1 is ada", str(refused.exception))
        self.vote("ada", self.active, "include")
        self.assertEqual(self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]["reviewer"], "ada")

    def test_two_humans_named_vote_and_a_third_account_cannot(self):
        self.name("ada", "grace")
        with self.assertRaises(RuntimeError) as refused:
            self.vote("alan", self.active, "include")
        self.assertIn("Reviewer 1 is ada, Reviewer 2 is grace", str(refused.exception))
        self.vote("ada", self.active, "include")
        self.vote("grace", self.active, "exclude", "wrong_population")
        self.assertIn(self.active, reviewers.conflicts(self.store.get_state(REVIEW_ID), "screening"))
        self.vote("grace", self.active, "include", resolution=True)
        final = self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]
        self.assertEqual((final["decision"], final["reviewer"]), ("include", "grace"))

    def test_a_name_saved_in_other_letters_says_how_to_link_it(self):
        state = self.store.get_state(REVIEW_ID)
        config = dict(state["review_config"]); config["reviewers"] = ["Ada"]
        with self.assertRaises(RuntimeError) as refused:
            reviewers.require_named(_acting(self.service, "ada"), {**state, "review_config": config})
        self.assertIn("save the reviewers on the protocol page again", str(refused.exception))

    def test_a_review_saved_with_three_reviewers_still_opens(self):
        state = self.store.get_state(REVIEW_ID)
        config = {**state["review_config"], "reviewers": ["ada", "grace", "alan"]}
        legacy = {**state, "review_config": config}
        self.assertEqual(reviewers.names(self.service, legacy), ["ada", "grace", "alan"])
        reviewers.require_named(_acting(self.service, "alan"), legacy)  # named, so allowed
        with self.assertRaises(ValueError):
            self.name("ada", "grace", "alan")  # but three cannot be set any more

    def test_both_reviewers_voting_at_the_same_instant_record_each_vote_once(self):
        import threading
        self.name("ada", "grace")
        records, errors = self.pending[:6], []

        def cast(who, record, decision):
            try:
                self.vote(who, record, decision, "wrong_population" if decision == "exclude" else None)
            except Exception as exc:  # noqa: BLE001 -- collected, asserted below
                errors.append(exc)
        threads = [threading.Thread(target=cast, args=(who, record, "include" if who == "ada" or k % 2 == 0
                                                       else "exclude"))
                   for k, record in enumerate(records) for who in ("ada", "grace")]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual(errors, [])
        state = self.store.get_state(REVIEW_ID)
        for k, record in enumerate(records):
            entry = state["screening"][record]
            self.assertEqual(sorted(entry["human_decisions"]), ["ada", "grace"])
            if k % 2 == 0:
                self.assertEqual(entry[StateKey.HUMAN_FINAL_DECISION]["decision"], "include")
            else:
                self.assertIn(record, reviewers.conflicts(state, "screening"))

    def test_a_script_on_the_token_still_acts_as_the_server_reviewer(self):
        self.name("ada")
        self.service.submit(self.active, "include")
        self.assertEqual(self.entry(self.active)[StateKey.HUMAN_FINAL_DECISION]["reviewer"], "researcher")


if __name__ == "__main__":
    unittest.main()
