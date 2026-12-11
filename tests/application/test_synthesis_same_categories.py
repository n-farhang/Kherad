"""Two reviewer categories that are one thing: a result under one is a candidate under each.

A review may analyse one comparison, or one outcome, twice under two names --
"NIPPV versus NCPAP" and, stratified by country, "NIPPV versus CPAP"; "CLD"
beside "Chronic lung disease". The harmoniser placed each trial's result under
one name, and every analysis under the other lost it: no group of either name
held two trials, so a review of twelve trials pooled nothing.
"""
from __future__ import annotations

import unittest

from kherad.agents.synthesis.evaluator import LLMHarmoniser
from kherad.agents.synthesis.harmonisation import DECLARED, LexicalHarmoniser, same_as, same_categories, with_declared
from kherad.agents.synthesis.tool import under_same
from kherad.application.policy import normalise_synthesis_strategy
from kherad.domain.derivations import derive_workflow
from kherad.infrastructure.llm import LLMSettings
from tests.support.synthesis import groups, run, trial

CATEGORIES = {"comparison": ["Drug versus placebo", "Drug versus sham", "Drug versus surgery"],
              "outcome": ["Chronic lung disease", "CLD", "Mortality"]}


class Saying(LexicalHarmoniser):
    """The lexical grouping, with a harmoniser's "same" beside it."""

    def __init__(self, same: dict) -> None:
        self.same = same

    def __call__(self, values, **kwargs):
        return {**super().__call__(values, **kwargs), "same": self.same}


def strategy() -> dict:
    return {"group_by": ["comparison"], "categories": {"comparison": CATEGORIES["comparison"]},
            "outcomes": [{"name": name, "definition": f"{name}, as the review defines it"} for name in CATEGORIES["outcome"]],
            "outcome_selection": "reviewer"}


class WhatTheReviewerDeclares(unittest.TestCase):
    """The rule given to the harmoniser leaves some pairs apart; the reviewer may say they are one."""

    PAIR = {"comparison": [["Drug versus placebo", "Drug versus sham"]]}

    def test_trials_under_either_declared_name_are_pooled_under_both_with_no_model(self):
        measures = [trial("a", 0.80, "Drug versus placebo"), trial("b", 0.70, "Drug versus sham")]
        payload = run(measures, strategy={**strategy(), "same_categories": self.PAIR})
        together = groups(payload)
        self.assertEqual(together[("Mortality", "Drug versus placebo")], ["a", "b"])
        self.assertEqual(together[("Mortality", "Drug versus sham")], ["a", "b"])
        said = payload["harmonisation"]["same"]["comparison"]
        self.assertEqual(said, [{"categories": self.PAIR["comparison"][0], "rationale": DECLARED}])
        self.assertTrue(any("the reviewer declared" in note for note in payload["notes"]))

    def test_a_carried_result_says_who_said_the_two_are_one(self):
        placed = {"comparison": "Drug versus placebo"}
        for same, who in ((with_declared(None, self.PAIR, CATEGORIES), "the reviewer declared"),
                          ({"comparison": [{"categories": self.PAIR["comparison"][0], "rationale": "r"}]}, "the harmoniser read as")):
            [_, (there, copy)] = under_same(trial("a", 0.80, "Drug versus placebo"), placed, same)
            self.assertEqual(there, {"comparison": "Drug versus sham"})
            self.assertIn(f"which {who} one thing with 'Drug versus placebo'", copy["assumptions"][-1])

    def test_a_declared_set_and_a_read_set_that_share_a_name_are_one_set(self):
        read = {"comparison": [{"categories": ["Drug versus sham", "Drug versus surgery"], "rationale": "one contrast"}]}
        joined = with_declared(read, self.PAIR, CATEGORIES)["comparison"]
        self.assertEqual(joined, [{"categories": CATEGORIES["comparison"], "rationale": f"{DECLARED}; one contrast"}])
        self.assertEqual(with_declared(read, None, CATEGORIES), read)

    def test_only_declared_categories_two_or_more_may_be_named(self):
        base = {"categories": {"comparison": CATEGORIES["comparison"]}, "outcomes": [{"name": "CLD"}, {"name": "Mortality"}]}
        kept = normalise_synthesis_strategy({**base, "same_categories": {**self.PAIR, "outcome": [["CLD", "Mortality"]]}})
        self.assertEqual(kept["same_categories"], {**self.PAIR, "outcome": [["CLD", "Mortality"]]})
        for wrong in ({"comparison": [["Drug versus placebo", "Drug versus nothing"]]},
                      {"comparison": [["Drug versus placebo"]]}, {"comparison": ["Drug versus placebo"]}, ["x"]):
            with self.assertRaises(ValueError, msg=wrong):
                normalise_synthesis_strategy({**base, "same_categories": wrong})


class WhatTheModelMaySay(unittest.TestCase):
    def test_only_the_reviewers_own_names_two_or_more_of_one_dimension(self):
        said = same_categories({"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"], "rationale": "one contrast"},
                                               {"categories": ["Drug versus surgery", "drug vs knife"], "rationale": "x"},
                                               {"categories": ["Drug versus placebo"]}, "not an entry"],
                                "population": [{"categories": ["adults", "grown-ups"]}],
                                "outcome": "not a list"}, CATEGORIES)
        self.assertEqual(said, {"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"],
                                                "rationale": "one contrast"}]})

    def test_a_name_in_two_pairs_joins_them(self):
        said = same_categories({"outcome": [{"categories": ["CLD", "Chronic lung disease"], "rationale": "an abbreviation"},
                                            {"categories": ["CLD", "Mortality"], "rationale": "b"}]}, CATEGORIES)
        self.assertEqual(said["outcome"], [{"categories": ["Chronic lung disease", "CLD", "Mortality"],
                                            "rationale": "an abbreviation; b"}])
        self.assertEqual(same_as(said, "outcome")["CLD"], ("Chronic lung disease", "Mortality"))

    def test_an_answer_with_none_or_nonsense_says_nothing(self):
        for answer in (None, {}, [], "same", {"comparison": {}}, {"comparison": [{"categories": "Drug versus placebo"}]}):
            self.assertEqual(same_categories(answer, CATEGORIES), {}, answer)


class CountedUnderEach(unittest.TestCase):
    def test_trials_placed_under_either_name_of_one_comparison_are_pooled_under_both(self):
        measures = [trial("a", 0.80, "Drug versus placebo"), trial("b", 0.70, "Drug versus sham")]
        apart = groups(run(measures, strategy=strategy()))
        self.assertEqual(apart[("Mortality", "Drug versus placebo")], ["a"])
        self.assertEqual(apart[("Mortality", "Drug versus sham")], ["b"])
        same = {"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"], "rationale": "one contrast"}]}
        payload = run(measures, strategy=strategy(), harmoniser=Saying(same))
        together = groups(payload)
        self.assertEqual(together[("Mortality", "Drug versus placebo")], ["a", "b"])
        self.assertEqual(together[("Mortality", "Drug versus sham")], ["a", "b"])
        pooled = [g for g in payload["groups"] if g["comparable"]]
        self.assertEqual(len(pooled), 2, "each name's analysis has both trials")

    def test_a_carried_result_says_where_it_was_placed_and_why_it_is_here(self):
        same = {"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"], "rationale": "r"}]}
        payload = run([trial("a", 0.80, "Drug versus placebo"), trial("b", 0.70, "Drug versus sham")],
                      strategy=strategy(), harmoniser=Saying(same))
        sham = next(g for g in payload["groups"] if g["dimensions"]["comparison"] == "Drug versus sham")
        carried = [row for row in sham["analysis"]["forest"] if row["report_id"] == "a"]
        self.assertEqual(len(carried), 1, "one estimate a study, carried or not")
        self.assertEqual(payload["harmonisation"]["same"], same)

    def test_a_category_not_named_as_the_same_is_left_alone(self):
        same = {"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"], "rationale": "r"}]}
        payload = run([trial("a", 0.80, "Drug versus placebo"), trial("c", 0.60, "Drug versus surgery")],
                      strategy=strategy(), harmoniser=Saying(same))
        self.assertEqual(groups(payload)[("Mortality", "Drug versus surgery")], ["c"])

    def test_two_names_of_one_outcome_and_of_one_comparison_together(self):
        same = {"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"], "rationale": "r"}],
                "outcome": [{"categories": ["Chronic lung disease", "CLD"], "rationale": "an abbreviation"}]}
        payload = run([trial("a", 0.80, "Drug versus placebo", "CLD"), trial("b", 0.70, "Drug versus sham", "Chronic lung disease")],
                      strategy=strategy(), harmoniser=Saying(same))
        found = groups(payload)
        for outcome in ("Chronic lung disease", "CLD"):
            for comparison in ("Drug versus placebo", "Drug versus sham"):
                self.assertEqual(found[(outcome, comparison)], ["a", "b"], (outcome, comparison))

    def test_a_study_still_enters_a_group_once(self):
        """A study with a result under each name gives the group one estimate, not two."""
        same = {"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"], "rationale": "r"}]}
        twice = trial("a2", 0.75, "Drug versus sham")
        twice["study_id"] = "a"
        payload = run([trial("a", 0.80, "Drug versus placebo"), twice, trial("b", 0.70, "Drug versus sham")],
                      strategy=strategy(), harmoniser=Saying(same), report_study_links={"a2": "a"})
        placebo = next(g for g in payload["groups"] if g["dimensions"]["comparison"] == "Drug versus placebo")
        self.assertEqual(placebo["analysis"]["k_studies"], 2)


class TheModelsAnswer(unittest.TestCase):
    def harmoniser(self, same):
        class Client:
            def complete_json(self, system, user):
                self.system = system
                return {"dimensions": {"comparison": [
                    {"category": "Drug versus placebo", "members": ["drug v placebo"], "rationale": "r"},
                    {"category": "Drug versus sham", "members": ["drug v sham"], "rationale": "r"}]}, "same": same}
        client = Client()
        return LLMHarmoniser(LLMSettings(model="test-model"), client=client), client

    def test_the_pair_is_recorded_noted_and_reaches_the_stage(self):
        harmoniser, client = self.harmoniser({"comparison": [{"categories": ["Drug versus placebo", "Drug versus sham"],
                                                              "rationale": "one contrast, split by country"}]})
        payload = run([trial("a", 0.80, "drug v placebo"), trial("b", 0.70, "drug v sham")], strategy=strategy(),
                      harmoniser=harmoniser)
        self.assertIn('"same"', client.system)
        self.assertEqual(groups(payload)[("Mortality", "Drug versus sham")], ["a", "b"])
        self.assertTrue(any("as one thing" in note and "split by country" in note for note in payload["notes"]), payload["notes"])
        stage = next(s for s in derive_workflow({"synthesis": payload}, [])["stages"] if s["key"] == "synthesis")
        self.assertEqual(stage["metrics"]["harmonisation"]["same"]["comparison"][0]["categories"],
                         ["Drug versus placebo", "Drug versus sham"])

    def test_an_answer_naming_no_pair_groups_as_before_and_records_nothing(self):
        for answer in ({}, None):
            harmoniser, _ = self.harmoniser(answer)
            payload = run([trial("a", 0.80, "drug v placebo"), trial("b", 0.70, "drug v sham")], strategy=strategy(),
                          harmoniser=harmoniser)
            self.assertEqual(groups(payload)[("Mortality", "Drug versus sham")], ["b"])
            self.assertNotIn("same", payload["harmonisation"])


if __name__ == "__main__":
    unittest.main()
