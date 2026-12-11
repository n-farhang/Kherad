"""Screeners arguing: what it records, and what it must never let a converged vote claim."""
import unittest

from kherad.agents.screening.deliberation import (
    needs_deliberation,
    peer_briefs,
    position_change,
    summarize_deliberation,
)
from kherad.agents.screening.models import ScreeningDecision
from kherad.agents.screening.tool import ScreeningTool
from kherad.domain.contracts import Action
from kherad.infrastructure.llm import PERSONAS

TITLE = "Wrist accelerometry and incident type 2 diabetes in adults"
ABSTRACT = "We followed 1200 adults wearing wrist accelerometers and modelled incident diabetes."
RECORD = {"record_key": "r1", "title": TITLE, "abstract": ABSTRACT}
STATE = {"inclusion_criteria": ["adults"], "exclusion_criteria": ["animals"], "next_record_index": 0}


def decision(vote, span=ABSTRACT[:30], why="because"):
    return ScreeningDecision("r1", vote, ["I1"], span, why, "low", "screening_agent", "m@f/v3")


class Evaluator:
    """A screener that votes one way independently and another after deliberation."""
    def __init__(self, first, second=None, persona="eligibility", explode=False):
        self.first, self.second, self.explode = first, second or first, explode
        self.settings = type("S", (), {"persona": persona})()
        self.identity = f"model|{persona}|v3"

    def __call__(self, record, state):
        return decision(self.first)

    def deliberate(self, record, state, own, peers):
        if self.explode:
            raise RuntimeError("model timed out")
        self.saw = peers
        return decision(self.second, why="after reading the others")


class PureHelpers(unittest.TestCase):
    def test_unanimity_is_left_alone(self):
        """Asking three agreeing screeners to reconsider invites an invented dispute."""
        self.assertFalse(needs_deliberation({"unanimous": True}))
        self.assertTrue(needs_deliberation({"unanimous": False}))

    def test_a_screener_is_not_shown_its_own_opinion(self):
        briefs = peer_briefs([{"decision": "include"}, {"decision": "exclude"}, {"decision": "uncertain"}], 0)
        self.assertEqual([b["decision"] for b in briefs], ["exclude", "uncertain"])

    def test_position_change_names_what_happened(self):
        self.assertEqual(position_change({"decision": "include"}, {"decision": "include"}), "held")
        self.assertEqual(position_change({"decision": "include"}, {"decision": "exclude"}), "moved")
        self.assertEqual(position_change({"decision": "exclude"}, {"decision": "uncertain"}), "withdrew")

    def test_convergence_is_reported_but_not_scored(self):
        before = [{"decision": d} for d in ("include", "exclude", "uncertain")]
        after = [{"decision": "include"} for _ in range(3)]
        summary = summarize_deliberation(before, after)
        self.assertTrue(summary["converged"])
        self.assertFalse(summary["persisted_disagreement"])
        self.assertEqual(summary["moved"], 2)
        self.assertIn("not independent agreement", summary["note"])

    def test_disagreement_that_survives_is_reported_as_such(self):
        before = [{"decision": d} for d in ("include", "exclude", "exclude")]
        summary = summarize_deliberation(before, before)
        self.assertFalse(summary["converged"])
        self.assertTrue(summary["persisted_disagreement"])
        self.assertEqual(summary["changes"], ["held", "held", "held"])


class ToolIntegration(unittest.TestCase):
    def run_tool(self, evaluators, **kw):
        tool = ScreeningTool(evaluators, **{"human_required": True, **kw})
        obs = tool.execute(STATE, Action("screen", "s", {"record_key": "r1", "record": RECORD}))
        self.assertTrue(obs.success, getattr(obs, "message", ""))
        return obs.result["decision"]

    def test_the_independent_round_survives_deliberation(self):
        """The whole design rests on this: what they said before talking is the evidence."""
        payload = self.run_tool([Evaluator("include", "exclude", "eligibility"),
                                 Evaluator("exclude", "exclude", "methodology"),
                                 Evaluator("uncertain", "exclude", "relevance")])
        self.assertEqual([payload[f"agent_decision_{k}"]["decision"] for k in "abc"],
                         ["include", "exclude", "uncertain"])
        self.assertEqual([p["decision"] for p in payload["deliberation"]["positions"]],
                         ["exclude", "exclude", "exclude"])

    def test_a_converged_vote_is_kept_apart_from_the_independent_one(self):
        payload = self.run_tool([Evaluator("include", "exclude"), Evaluator("exclude", "exclude"),
                                 Evaluator("uncertain", "exclude")])
        self.assertEqual(payload["automated_consensus"]["agreement"], "complete disagreement")
        self.assertFalse(payload["automated_consensus"]["unanimous"])
        self.assertEqual(payload["deliberated_consensus"]["agreement"], "3/3 agreement")
        self.assertTrue(payload["deliberated_consensus"]["converged"])

    def test_agreeing_screeners_are_not_made_to_argue(self):
        payload = self.run_tool([Evaluator("include"), Evaluator("include"), Evaluator("include")])
        self.assertNotIn("deliberation", payload)

    def test_screeners_see_each_other_s_evidence_and_focus(self):
        a = Evaluator("include", "include", "eligibility")
        self.run_tool([a, Evaluator("exclude", "exclude", "methodology"),
                       Evaluator("exclude", "exclude", "relevance")])
        self.assertEqual([p["focus"] for p in a.saw], ["methodology", "relevance"])
        self.assertTrue(all("evidence_span" in p and "rationale" in p for p in a.saw))

    def test_a_failed_deliberation_does_not_lose_the_record(self):
        """The independent round already stands; a timeout costs the argument, not the screen."""
        payload = self.run_tool([Evaluator("include", explode=True), Evaluator("exclude", "exclude"),
                                 Evaluator("exclude", "exclude")])
        positions = payload["deliberation"]["positions"]
        self.assertEqual(positions[0]["decision"], "include")
        self.assertEqual(positions[0]["position"], "held")
        self.assertIn("RuntimeError", positions[0]["deliberation_error"])
        self.assertIn("errors", payload["deliberated_consensus"])

    def test_evaluators_that_cannot_argue_are_left_alone(self):
        """Mock and heuristic evaluators have no deliberate(); screening is unchanged."""
        payload = self.run_tool([lambda r, s: decision("include"), lambda r, s: decision("exclude"),
                                 lambda r, s: decision("exclude")])
        self.assertNotIn("deliberation", payload)

    def test_deliberation_can_be_switched_off(self):
        payload = self.run_tool([Evaluator("include", "exclude"), Evaluator("exclude", "exclude"),
                                 Evaluator("uncertain", "exclude")], deliberate=False)
        self.assertNotIn("deliberation", payload)

    def test_without_a_reviewer_the_rule_counts_the_votes_after_the_argument(self):
        """One exclusion of three sends the record on; two after the argument stop it."""
        payload = self.run_tool([Evaluator("include", "exclude"), Evaluator("exclude"), Evaluator("uncertain")],
                                human_required=False)
        decided = payload["automated_final_decision"]
        self.assertEqual((decided["decision"], decided["after_deliberation"]), ("exclude", True))
        self.assertEqual(decided["agreement"], "2/3 agreement")
        self.assertFalse(decided["independent"], "votes cast after reading each other are not independent")
        self.assertEqual([payload[f"agent_decision_{k}"]["decision"] for k in "abc"], ["include", "exclude", "uncertain"],
                         "the first round is stored as it was")
        self.assertEqual(payload["automated_consensus"]["recommendation"], "no consensus")

    def test_without_an_argument_the_rule_counts_the_first_round(self):
        for assessors, kw in (([Evaluator("include", "exclude"), Evaluator("exclude"), Evaluator("uncertain")],
                               {"deliberate": False}),
                              ([Evaluator("exclude"), Evaluator("exclude"), Evaluator("exclude")], {})):
            decided = self.run_tool(assessors, human_required=False, **kw)["automated_final_decision"]
            self.assertFalse(decided["after_deliberation"])
        self.assertEqual(decided["decision"], "exclude")

    def test_an_argument_that_was_not_completed_is_not_counted(self):
        from kherad.domain.consensus import summarize_votes, votes_of_record
        first = summarize_votes(["include", "exclude", "uncertain"])
        for argument in (None, {}, {"positions": [{"decision": "exclude"}] * 2},
                         {"positions": [{"decision": "exclude"}, {"decision": "exclude"}, {"decision": None}]}):
            self.assertEqual(votes_of_record(first, ["a", "b", "c"], argument), (first, ["a", "b", "c"], False))

    def test_a_quote_invented_during_the_argument_is_still_refused(self):
        """A fabrication does not become grounded by being asserted to peers."""
        liar = Evaluator("include", "exclude")
        liar.deliberate = lambda r, s, own, peers: decision("exclude", span="participants were randomised")
        payload = self.run_tool([liar, Evaluator("exclude", "exclude"), Evaluator("uncertain", "exclude")])
        first = payload["deliberation"]["positions"][0]
        self.assertFalse(first["verification"]["valid"])
        self.assertEqual(first["uncertainty"], "ungrounded evidence")


class Personas(unittest.TestCase):
    def test_three_distinct_focuses_exist(self):
        self.assertEqual(set(PERSONAS), {"eligibility", "methodology", "relevance"})

    def test_every_focus_still_demands_the_whole_protocol(self):
        """A focus decides what a screener looks hardest at, never what it may skip."""
        for name, text in PERSONAS.items():
            with self.subTest(name):
                self.assertIn("focus", text.lower())
                self.assertGreater(len(text), 200)


DOC = ("Participants were 120 adults aged 40-69 wearing a wrist accelerometer for seven days. "
       "A random forest predicted incident type 2 diabetes; AUROC was 0.81.")


class Assessor:
    """A full-text assessor that votes one way independently and another after deliberation."""
    def __init__(self, first, second=None, persona="eligibility", explode=False, span="120 adults aged 40-69"):
        self.first, self.second, self.explode, self.span = first, second or first, explode, span
        self.settings = type("S", (), {"persona": persona})()
        self.identity = f"model|{persona}|v4"
        self.saw = None

    def _decision(self, vote, report_id, digest, why):
        from kherad.agents.fulltext import EligibilityDecision, Evidence
        return EligibilityDecision(report_id, vote, ["adults"], [Evidence("adults", self.span, self.span)], why, "low",
                                   "wrong_population" if vote == "exclude" else None, digest)

    def __call__(self, document, criteria, report_id, digest):
        return self._decision(self.first, report_id, digest, "independently")

    def deliberate(self, document, criteria, report_id, digest, own, peers):
        if self.explode:
            raise RuntimeError("model timed out")
        self.saw = peers
        return self._decision(self.second, report_id, digest, "after reading the others")


class FullTextDeliberation(unittest.TestCase):
    """The same argument at full text: kept apart from the independent round, deciding only where no reviewer does."""

    def run_tool(self, assessors, **kw):
        import tempfile
        from pathlib import Path

        from kherad.agents.fulltext.tool import FullTextEligibilityTool
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "10.1000_x.txt"; txt.write_text(DOC, encoding="utf-8")
            state = {"retrieval": {"10.1000/x": {"artifact_path": str(txt), "available": True}}, "records": {"10.1000/x": {}},
                     "fulltext_eligibility": {}, "screening": {"10.1000/x": {"human_final_decision": {"decision": "include"}}},
                     "review_config": {}, "prisma": {}}
            tool = FullTextEligibilityTool(evaluator=assessors, **{"human_required": True, **kw})
            obs = tool.execute(state, Action("assess_fulltext_eligibility", "fulltext_eligibility",
                                             {"report_id": "10.1000/x", "criteria": ["adults"]}))
        self.assertTrue(obs.success, getattr(obs, "message", ""))
        return obs.result["decision"]

    def test_the_independent_round_survives_and_the_argument_is_recorded_beside_it(self):
        payload = self.run_tool([Assessor("include", "exclude", "eligibility"),
                                 Assessor("exclude", "exclude", "methodology"),
                                 Assessor("uncertain", "exclude", "relevance")])
        # An assessor's "uncertain" is recorded as what it is at full text: it showed no
        # criterion failing, so it keeps the report, with what it did not establish.
        self.assertEqual([payload[f"agent_decision_{k}"]["decision"] for k in "abc"], ["include", "exclude", "include"])
        self.assertTrue(payload["agent_decision_c"]["not_established"])
        self.assertEqual([p["decision"] for p in payload["deliberation"]["positions"]], ["exclude", "exclude", "exclude"])
        self.assertEqual([p["position"] for p in payload["deliberation"]["positions"]], ["moved", "held", "moved"])
        self.assertEqual(payload["automated_consensus"]["agreement"], "2/3 agreement")
        self.assertEqual(payload["deliberated_consensus"]["agreement"], "3/3 agreement")
        self.assertTrue(payload["deliberated_consensus"]["converged"])
        self.assertIsNone(payload["human_final_decision"], "the argument never decides the report")

    def test_assessors_see_each_other_s_quotes_and_focus(self):
        a = Assessor("include", persona="eligibility"); b = Assessor("exclude", persona="methodology")
        self.run_tool([a, b, Assessor("uncertain", persona="relevance")])
        self.assertEqual(len(a.saw), 2)
        self.assertIn("methodology", [peer["focus"] for peer in a.saw])
        self.assertIn("120 adults aged 40-69", next(peer["evidence_span"] for peer in a.saw if peer["decision"] == "exclude"))

    def test_agreeing_assessors_are_not_made_to_argue(self):
        payload = self.run_tool([Assessor("include"), Assessor("include"), Assessor("include")])
        self.assertNotIn("deliberation", payload)

    def test_it_can_be_switched_off_by_the_protocol(self):
        payload = self.run_tool([Assessor("include"), Assessor("exclude"), Assessor("uncertain")], deliberate=False)
        self.assertNotIn("deliberation", payload)

    def test_without_a_reviewer_the_rule_counts_the_votes_after_the_argument(self):
        """One exclusion of three keeps the report; two after the argument, each on a quote in the paper, exclude it."""
        assessors = [Assessor("include", "exclude"), Assessor("exclude"), Assessor("include")]
        decided = self.run_tool(assessors, human_required=False)["automated_final_decision"]
        self.assertEqual((decided["decision"], decided["after_deliberation"]), ("exclude", True))
        self.assertTrue(decided["needs_verification"], "an exclusion one assessor did not join is flagged")
        self.assertFalse(decided["independent"])
        kept = self.run_tool(assessors, human_required=False, deliberate=False)["automated_final_decision"]
        self.assertEqual((kept["decision"], kept["after_deliberation"]), ("include", False))

    def test_a_failed_deliberation_holds_the_independent_position(self):
        payload = self.run_tool([Assessor("include", "exclude", explode=True), Assessor("exclude"), Assessor("uncertain")])
        first = payload["deliberation"]["positions"][0]
        self.assertEqual(first["decision"], "include"); self.assertEqual(first["position"], "held")
        self.assertIn("model timed out", first["deliberation_error"])
        self.assertIn("errors", payload["deliberated_consensus"])

    def test_a_quote_invented_during_the_argument_is_still_refused(self):
        from kherad.agents.fulltext import EligibilityDecision, Evidence
        liar = Assessor("include", "exclude")
        liar.deliberate = lambda document, criteria, report_id, digest, own, peers: EligibilityDecision(
            report_id, "exclude", ["adults"], [Evidence("adults", "participants were randomised", "participants were randomised")],
            "made up", "low", "wrong_population", digest)
        payload = self.run_tool([liar, Assessor("exclude"), Assessor("uncertain")])
        revised = payload["deliberation"]["positions"][0]
        # Voided: an exclusion on a quote not in the paper cannot exclude, so the vote keeps the report.
        self.assertEqual((revised["decision"], revised["exclusion_reason"]), ("include", None),
                         "an exclusion on a quote not in the paper is voided")
        self.assertFalse(revised["verification"]["valid"])
        self.assertEqual(payload["agent_decision_a"]["decision"], "include", "the independent vote is untouched")

    def test_evaluators_that_cannot_argue_are_left_alone(self):
        from kherad.agents.fulltext.tool import conservative_eligibility_evaluator
        payload = self.run_tool([conservative_eligibility_evaluator] * 3)
        self.assertNotIn("deliberation", payload)


class Briefs(unittest.TestCase):
    def test_a_full_text_vote_s_quotes_are_joined_for_the_brief(self):
        from kherad.agents.screening.deliberation import joined_evidence
        self.assertEqual(joined_evidence([{"criterion": "adults", "span": "120 adults"}, {"criterion": "device", "span": "wrist"}]),
                         "adults: \u201c120 adults\u201d; device: \u201cwrist\u201d")
        self.assertIsNone(joined_evidence([])); self.assertIsNone(joined_evidence(None))
        briefs = peer_briefs([{"decision": "include", "evidence": [{"criterion": "c", "span": "s"}]},
                              {"decision": "exclude", "evidence_span": "plain"}, {"decision": "uncertain"}], 2)
        self.assertEqual([b["evidence_span"] for b in briefs], ["c: \u201cs\u201d", "plain"])
