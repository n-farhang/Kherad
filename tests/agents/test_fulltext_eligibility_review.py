"""The defects the full-text eligibility review found, each held shut.

the full-text eligibility review of 27 September 2026: the wrong paper was judged,
"could not tell" became an exclusion, the exclusion criteria never reached
the assessors, and the text they read was markup cut off before the results.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext.evaluator import LLMEligibilityEvaluator, protocol_block
from kherad.agents.fulltext.reading import FULL_TEXT_MARKER, for_eligibility, parts
from kherad.agents.fulltext.tool import FullTextEligibilityTool, eligibility_protocol
from kherad.domain.consensus import automated_decision, summarize_votes
from kherad.domain.contracts import Action
from kherad.domain.eligibility import aggregate, structure_criteria
from kherad.domain.grounding import span_grounding
from kherad.infrastructure.documents import read_document
from kherad.infrastructure.llm import LLMSettings

PROTOCOL = {"research_question": "Does wrist actigraphy detect depression?",
            "inclusion": ["1. Adults", "2. Wrist actigraphy"], "exclusion": ["- Laboratory-only recording"], "notes": []}
PAPER = "We enrolled 120 adults. Participants wore a wrist actigraph for 7 days at home. AUROC was 0.81."


class Scripted:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        return self.answers.pop(0)


def judged(*items):
    return {"criteria": [dict(zip(("id", "judgement", "quote"), item)) for item in items],
            "exclusion_reason": None, "rationale": "", "uncertainty": "low"}


class TheCriteriaAsPresented(unittest.TestCase):
    def test_headings_and_rules_are_not_criteria(self):
        s = structure_criteria(["### Inclusion Criteria", "A study is eligible if it meets all of the following:",
                                "1. Adults", "2. Actigraphy", "- Unclear / human review when it cannot be told"],
                               ["- Lab only", "- Unclear / human review when it cannot be told"])
        self.assertEqual(s["inclusion"], ["1. Adults", "2. Actigraphy"])
        self.assertEqual(s["exclusion"], ["- Lab only"])
        self.assertEqual(s["notes"], ["- Unclear / human review when it cannot be told"])

    def test_the_assessor_is_shown_the_question_and_the_exclusion_criteria(self):
        state = {"review_config": {"research_question": "Q?", "inclusion_criteria": ["Adults"],
                                   "exclusion_criteria": ["Lab only"]}}
        block = protocol_block(eligibility_protocol(state))
        self.assertIn("Review question: Q?", block)
        self.assertIn("E1. Lab only", block)


class TheRule(unittest.TestCase):
    def test_one_grounded_exclusion_excludes_and_names_its_criterion(self):
        out = aggregate([{"id": "I1", "judgement": "met", "grounded": True},
                         {"id": "E1", "judgement": "met", "grounded": True}], PROTOCOL)
        self.assertEqual((out["decision"], out["deciding_criterion"]), ("exclude", "E1"))

    def test_an_unfound_quote_cannot_exclude_and_a_paper_that_settles_nothing_is_kept(self):
        out = aggregate([{"id": "I1", "judgement": "not_met", "grounded": False}], PROTOCOL)
        self.assertEqual((out["decision"], out["not_established"]), ("include", ["I1", "I2"]))

    def test_parts_of_a_paper_are_combined_per_criterion(self):
        parts = [{"id": "I1", "judgement": "not_reported", "grounded": None},
                 {"id": "I2", "judgement": "met", "grounded": True},
                 {"id": "I1", "judgement": "met", "grounded": True},       # a later part shows it
                 {"id": "E1", "judgement": "not_met", "grounded": None}]
        self.assertEqual(aggregate(parts, PROTOCOL)["decision"], "include")
        shown_anywhere = parts + [{"id": "E1", "judgement": "met", "grounded": True}]
        self.assertEqual(aggregate(shown_anywhere, PROTOCOL)["deciding_criterion"], "E1")

    def test_every_inclusion_met_and_no_exclusion_includes(self):
        out = aggregate([{"id": "I1", "judgement": "met", "grounded": True},
                         {"id": "I2", "judgement": "met", "grounded": True},
                         {"id": "E1", "judgement": "not_met", "grounded": None}], PROTOCOL)
        self.assertEqual(out["decision"], "include")

    def test_full_text_excludes_only_when_a_majority_of_assessors_show_a_criterion_failing(self):
        def made(votes, agents=None):
            return automated_decision(summarize_votes(votes), "m", agents or [{"decision": v} for v in votes],
                                      phase="eligibility")
        # Anything short of two exclusions keeps the report, flagged for a person.
        for votes in (["uncertain"] * 3, ["exclude", "uncertain", "uncertain"], ["include", "uncertain", "uncertain"],
                      ["include", "exclude", "uncertain"], ["exclude", "include", "include"]):
            decided = made(votes)
            self.assertEqual((decided["decision"], decided["standardized_reason"]), ("include", None), votes)
            self.assertTrue(decided["needs_verification"], votes)
            self.assertNotIn("awaiting_classification", decided)
        whole = made(["exclude"] * 3)
        self.assertEqual((whole["decision"], whole["needs_verification"]), ("exclude", False))
        # Two exclusions carry it, and the one assessor who did not join them has it shown to a person.
        split = made(["exclude", "exclude", "include"])
        self.assertEqual((split["decision"], split["needs_verification"]), ("exclude", True))
        self.assertEqual(split["resolution_rule"], "a majority of the assessors excluded it on a criterion shown to fail")
        invented = {"decision": "exclude", "verification": {"valid": False}}
        one = made(["exclude"] * 3, [invented] + [{"decision": "exclude"}] * 2)
        self.assertEqual((one["decision"], one["needs_verification"]), ("exclude", True), "two shown exclusions remain")
        two = made(["exclude"] * 3, [invented] * 2 + [{"decision": "exclude"}])
        self.assertEqual(two["decision"], "include", "an invented quote counts towards no majority")
        clean = made(["include"] * 3)
        self.assertEqual((clean["decision"], clean["needs_verification"]), ("include", False))
        kept = made(["include"] * 3, [{"decision": "include", "not_established": ["I2"]}] + [{"decision": "include"}] * 2)
        self.assertEqual((kept["decision"], kept["not_established"], kept["needs_verification"]), ("include", ["I2"], True))


class WhatIsRead(unittest.TestCase):
    def test_jats_is_read_as_text_and_a_plain_quote_of_it_is_grounded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.xml"
            path.write_text("<article><front><article-meta><title-group><article-title>T</article-title>"
                            "</title-group></article-meta></front><body><sec><title>Methods</title>"
                            "<p>We used <italic>k</italic>-means.</p></sec></body><back><ref-list><ref>Cited 2020"
                            "</ref></ref-list></back></article>", encoding="utf-8")
            text = read_document(path)
        self.assertNotIn("<", text)
        self.assertIn("## Methods", text)
        self.assertNotIn("Cited 2020", text)
        self.assertIsNotNone(span_grounding("We used k-means.", text))

    def test_the_whole_paper_is_read_but_its_reference_list(self):
        text = ("# Introduction\n" + "Background. " * 9000 + "\n# Methods\nWe did X.\n# Results\nAUROC was 0.81.\n"
                "# Discussion\n" + "We discuss. " * 9000 + "\n# References\n" + "Ref. " * 5000
                + "\n# Appendix\nSupplementary table S1.\n")
        reading, coverage = for_eligibility(text)
        for kept in ("Background. " * 9000, "AUROC was 0.81.", "We discuss. " * 9000, "Supplementary table S1."):
            self.assertIn(kept, reading)
        self.assertNotIn("Ref. Ref.", reading)
        self.assertEqual(coverage["left_out"], ["References"])
        self.assertEqual(coverage["chars_read"], len(reading))

    def test_a_paper_longer_than_one_request_is_read_in_parts_and_none_is_cut(self):
        body = "".join(f"# Section {i}\n" + f"Finding {i}. " * 3000 + "\n\n" for i in range(8))
        text = "Title: T" + FULL_TEXT_MARKER + body
        pieces = parts(text, 30_000)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(piece) <= 30_000 and piece.startswith("Title: T" + FULL_TEXT_MARKER) for piece in pieces))
        self.assertEqual("".join(piece.partition(FULL_TEXT_MARKER)[2] for piece in pieces), body)

    def test_every_part_is_put_to_the_assessor_and_the_answers_combined(self):
        body = "# Methods\n" + "We enrolled 120 adults. " * 2000 + "\n\n# Results\n" + "Participants wore a wrist actigraph. " * 1200
        answers = [judged(("I1", "met", "We enrolled 120 adults."), ("I2", "not_reported", None), ("E1", "not_met", None)),
                   judged(("I1", "not_reported", None), ("I2", "met", "Participants wore a wrist actigraph."),
                          ("E1", "not_met", None))]
        client = Scripted(answers)
        decision = LLMEligibilityEvaluator(LLMSettings(model="m"), client, max_chars=50_000)(body, PROTOCOL, "r", "h")
        self.assertEqual(len(client.calls), 2)
        self.assertIn("this is part 1 of 2", client.calls[0][1]); self.assertIn("this is part 2 of 2", client.calls[1][1])
        self.assertEqual(decision.decision, "include")

    def test_the_assessor_is_told_to_read_it_all_and_given_room_to_reason(self):
        client = Scripted([judged(("I1", "met", "adults"))])
        evaluator = LLMEligibilityEvaluator(LLMSettings(model="m"), client)
        evaluator("120 adults", PROTOCOL, "r", "h")
        system = client.calls[0][0]
        self.assertIn("Read the WHOLE document", system)
        # Reading carefully is not a threat: an unsettled criterion still leaves the report awaiting classification.
        self.assertNotIn("insufficient information", system)
        self.assertIn("\"analysis\"", system)
        self.assertGreaterEqual(evaluator.settings.max_output_tokens, 6000)
        self.assertGreaterEqual(evaluator.settings.timeout, 300)
        self.assertTrue(evaluator.model_version.endswith("fulltext-eligibility-v7"))

    def test_a_part_that_settles_nothing_keeps_the_paper_with_what_it_did_not_show(self):
        body = "# Methods\n" + "We enrolled 120 adults. " * 2000 + "\n\n# Results\n" + "AUROC was 0.81. " * 2000
        # Each part is judged on every criterion, the exclusion included: a part's
        # answer that leaves it out is asked for it (the second answer of each pair).
        answers = [judged(("I1", "met", "We enrolled 120 adults."), ("I2", "not_reported", None)),
                   judged(("E1", "not_reported", None)),
                   judged(("I1", "not_reported", None), ("I2", "not_reported", None)),
                   judged(("E1", "not_reported", None))]
        decision = LLMEligibilityEvaluator(LLMSettings(model="m"), Scripted(answers), max_chars=50_000)(
            body, PROTOCOL, "r", "h")
        self.assertEqual((decision.decision, decision.not_established), ("include", ["I2"]))


class ARepairedAnswer(unittest.TestCase):
    def test_an_answer_without_judgements_is_asked_again_with_what_was_wrong(self):
        client = Scripted([{"decision": "include"}, judged(("I1", "met", "adults")),
                           judged(("I2", "not_reported", None), ("E1", "not_reported", None))])
        decision = LLMEligibilityEvaluator(LLMSettings(model="m"), client)("120 adults", PROTOCOL, "r", "h")
        self.assertEqual(len(client.calls), 3)
        self.assertIn("could not be used", client.calls[1][1])
        self.assertIn("left these out: I2, E1", client.calls[2][1], "the repaired answer is completed too")
        self.assertEqual(decision.criterion_judgements[0]["id"], "I1")


class TheToolEndToEnd(unittest.TestCase):
    def run_tool(self, identity, answers):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "p.txt"; path.write_text(PAPER, encoding="utf-8")
        state = {"review_config": {"research_question": PROTOCOL["research_question"],
                                   "inclusion_criteria": PROTOCOL["inclusion"], "exclusion_criteria": PROTOCOL["exclusion"]},
                 "retrieval": {"r": {"available": True, "artifact_path": str(path), "identity": identity}},
                 "fulltext_eligibility": {}}
        clients = [Scripted([a]) for a in answers]
        evaluators = [LLMEligibilityEvaluator(LLMSettings(model="m", persona=p), c)
                      for p, c in zip(("eligibility", "methodology", "relevance"), clients)]
        tool = FullTextEligibilityTool(evaluators, human_required=False, deliberate=False)
        obs = tool.execute(state, Action("assess_fulltext_eligibility", tool.name, {"report_id": "r", "criteria": []}))
        return obs.result["decision"], clients

    def test_a_copy_naming_another_paper_is_not_assessed_and_not_decided(self):
        decision, clients = self.run_tool({"status": "mismatch", "names_another_paper": True,
                                           "reason": "the document's DOI is 10.1/other"}, [{}, {}, {}])
        self.assertFalse(decision["full_text_available"])
        self.assertEqual(decision["automated_final_decision"]["decision"], "not_retrieved")
        self.assertEqual([c.calls for c in clients], [[], [], []])

    def test_the_assessors_see_the_whole_protocol_and_their_judgements_decide(self):
        answer = judged(("I1", "met", "We enrolled 120 adults."),
                        ("I2", "met", "Participants wore a wrist actigraph for 7 days at home."), ("E1", "not_met", None))
        decision, clients = self.run_tool({"status": "confirmed"}, [answer] * 3)
        system, user = clients[0].calls[0]
        self.assertIn("E1. - Laboratory-only recording", user)
        self.assertIn("Review question:", user)
        self.assertEqual(decision["automated_final_decision"]["decision"], "include")
        self.assertEqual(json.loads(json.dumps(decision["text_coverage"]))["complete"], True)

    def test_a_judgement_quoting_text_not_in_the_paper_cannot_exclude(self):
        answer = judged(("I1", "met", "We enrolled 120 adults."), ("I2", "not_met", "No actigraphy was used."))
        decision, _ = self.run_tool({"status": "confirmed"}, [answer] * 3)
        made = decision["automated_final_decision"]
        self.assertEqual((made["decision"], made["not_established"], made["needs_verification"]), ("include", ["I2"], True))

    def test_two_shown_exclusions_exclude_over_one_assessor_who_finds_it_eligible(self):
        exclude = judged(("I1", "met", "We enrolled 120 adults."),
                         ("E1", "met", "Participants wore a wrist actigraph for 7 days at home."))
        include = judged(("I1", "met", "We enrolled 120 adults."),
                         ("I2", "met", "Participants wore a wrist actigraph for 7 days at home."), ("E1", "not_met", None))
        decision, _ = self.run_tool({"status": "confirmed"}, [exclude, exclude, include])
        made = decision["automated_final_decision"]
        self.assertEqual([decision[f"agent_decision_{k}"]["decision"] for k in "abc"], ["exclude", "exclude", "include"])
        self.assertEqual((made["decision"], made["deciding_criterion"], made["needs_verification"]),
                         ("exclude", "E1", True))
        decision, _ = self.run_tool({"status": "confirmed"}, [exclude, include, include])
        made = decision["automated_final_decision"]
        self.assertEqual((made["decision"], made["needs_verification"]), ("include", True))
        self.assertIsNotNone(made["dissenting_exclusion"], "the verified exclusion is shown to the person who checks it")
        decision, _ = self.run_tool({"status": "confirmed"}, [exclude] * 3)
        self.assertEqual(decision["automated_final_decision"]["decision"], "exclude")

    def test_an_exclusion_is_judged_by_the_quote_it_rests_on_not_by_every_quote_the_vote_gave(self):
        # Traced on a stored review: all three assessors excluded on a criterion shown to
        # fail, each with its quote in the paper, but two had also quoted something not in
        # the paper about another criterion -- and the report was kept.
        stray = judged(("I1", "met", "We enrolled 120 adults."), ("I2", "met", "Every participant wore a ring."),
                       ("E1", "met", "Participants wore a wrist actigraph for 7 days at home."))
        clean = judged(("I1", "met", "We enrolled 120 adults."),
                       ("E1", "met", "Participants wore a wrist actigraph for 7 days at home."))
        decision, _ = self.run_tool({"status": "confirmed"}, [stray, stray, clean])
        self.assertFalse(decision["agent_decision_a"]["verification"]["valid"], "the stray quote is still reported")
        made = decision["automated_final_decision"]
        self.assertEqual((made["decision"], made["deciding_criterion"]), ("exclude", "E1"))
        self.assertTrue(made["needs_verification"], "a vote citing text not in the paper is still shown to a person")

    def test_an_exclusion_whose_own_quote_is_not_in_the_paper_excludes_nothing(self):
        def vote(grounded):
            return {"decision": "exclude", "deciding_criterion": "I2", "verification": {"valid": grounded},
                    "criterion_judgements": [{"id": "I1", "judgement": "met", "grounded": True},
                                             {"id": "I2", "judgement": "not_met", "grounded": grounded}]}
        votes = summarize_votes(["exclude"] * 3)
        self.assertEqual(automated_decision(votes, "m", [vote(True)] * 3, phase="eligibility")["decision"], "exclude")
        made = automated_decision(votes, "m", [vote(True), vote(True), vote(False)], phase="eligibility")
        self.assertEqual((made["decision"], made["needs_verification"]), ("exclude", True))
        made = automated_decision(votes, "m", [vote(True), vote(False), vote(False)], phase="eligibility")
        self.assertEqual((made["decision"], made["needs_verification"]), ("include", True))


if __name__ == "__main__":
    unittest.main()
