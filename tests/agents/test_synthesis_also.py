"""A result that meets two of the reviewer's categories is a candidate under each.

A review counts one result under every outcome it meets: a trial's myocardial
infarctions under cardiovascular events and under serious adverse events. The
harmoniser could name one category per value, and its rule sent a value that
could be two to "other:", where neither analysis had it.
"""
from __future__ import annotations

import unittest

from kherad.agents.synthesis.evaluator import LLMHarmoniser
from kherad.agents.synthesis.harmonisation import LexicalHarmoniser, also_categories, placed_by_also
from kherad.infrastructure.llm import LLMSettings
from tests.support.synthesis import groups, run, trial

OUTCOMES = ["Cardiovascular events", "Serious adverse events", "Mortality"]
COMPARISONS = ["Drug versus placebo", "Drug versus sham"]
CATEGORIES = {"outcome": OUTCOMES, "comparison": COMPARISONS}


def strategy() -> dict:
    return {"group_by": ["comparison"], "categories": {"comparison": COMPARISONS},
            "outcomes": [{"name": name, "definition": f"{name}, as the review defines it"} for name in OUTCOMES],
            "outcome_selection": "reviewer"}


class Saying(LexicalHarmoniser):
    """The lexical grouping with given placements and a harmoniser's "also" beside it."""

    def __init__(self, mapping: dict, also: dict) -> None:
        self.mapping, self.also = mapping, also

    def __call__(self, values, **kwargs):
        result = super().__call__(values, **kwargs)
        for dimension, placed in self.mapping.items():
            result["mapping"][dimension].update(placed)
        return {**result, "also": self.also}


class WhatTheModelMaySay(unittest.TestCase):
    VALUES = {"outcome": ["myocardial infarction", "deaths"]}

    def test_only_values_given_and_the_reviewers_names_other_than_the_one_it_is_under(self):
        mapping = {"outcome": {"myocardial infarction": "Cardiovascular events", "deaths": "Mortality"}}
        said = also_categories({"outcome": [
            {"value": "myocardial infarction", "categories": ["Cardiovascular events", "Serious adverse events", "Strokes"]},
            {"value": "a value nobody gave", "categories": ["Mortality"]},
            {"value": "deaths", "categories": ["Mortality"]}, "not an entry"], "population": "not a list"},
            self.VALUES, CATEGORIES, mapping)
        self.assertEqual(said, {"outcome": {"myocardial infarction": ["Serious adverse events"]}})

    def test_an_answer_with_none_or_nonsense_says_nothing(self):
        for answer in (None, {}, [], "also", {"outcome": {}}, {"outcome": [{"value": "deaths", "categories": "Mortality"}]}):
            self.assertEqual(also_categories(answer, self.VALUES, CATEGORIES, {}), {}, answer)

    def test_a_value_put_under_other_is_placed_under_the_first_it_meets(self):
        result = {"mapping": {"outcome": {"myocardial infarction": "other: MI", "deaths": "Mortality"}},
                  "categories": {"outcome": []},
                  "also": {"outcome": {"myocardial infarction": ["Cardiovascular events", "Serious adverse events"]}}}
        placed_by_also(result, CATEGORIES)
        self.assertEqual(result["mapping"]["outcome"]["myocardial infarction"], "Cardiovascular events")
        self.assertEqual(result["also"], {"outcome": {"myocardial infarction": ["Serious adverse events"]}})
        alone = {"mapping": {"outcome": {"deaths": "other: deaths"}}, "categories": {},
                 "also": {"outcome": {"deaths": ["Mortality"]}}}
        placed_by_also(alone, CATEGORIES)
        self.assertEqual(alone["mapping"]["outcome"]["deaths"], "Mortality")
        self.assertNotIn("also", alone)


class CountedUnderEach(unittest.TestCase):
    MAPPING = {"outcome": {"myocardial infarction": "Cardiovascular events"}}
    ALSO = {"outcome": {"myocardial infarction": ["Serious adverse events"]}}

    def test_a_result_that_meets_two_outcomes_is_pooled_under_both(self):
        measures = [trial("a", 0.80, "Drug versus placebo", "myocardial infarction"),
                    trial("b", 0.70, "Drug versus placebo", "Serious adverse events"),
                    trial("c", 0.75, "Drug versus placebo", "Cardiovascular events")]
        payload = run(measures, strategy=strategy(), harmoniser=Saying(self.MAPPING, self.ALSO))
        found = groups(payload)
        self.assertEqual(found[("Cardiovascular events", "Drug versus placebo")], ["a", "c"])
        self.assertEqual(found[("Serious adverse events", "Drug versus placebo")], ["a", "b"])
        carried = next(g for g in payload["groups"] if g["dimensions"]["outcome"] == "Serious adverse events")
        row = next(r for r in carried["analysis"]["forest"] if r["report_id"] == "a")
        self.assertTrue(row["labels"]["outcome"] == "myocardial infarction")

    def test_without_also_it_stays_under_the_one(self):
        measures = [trial("a", 0.80, "Drug versus placebo", "myocardial infarction"),
                    trial("b", 0.70, "Drug versus placebo", "Serious adverse events")]
        found = groups(run(measures, strategy=strategy(), harmoniser=Saying(self.MAPPING, {})))
        self.assertEqual(found[("Serious adverse events", "Drug versus placebo")], ["b"])

    def test_a_comparison_value_is_counted_under_each_it_meets(self):
        also = {"comparison": {"drug v control": ["Drug versus sham"]}}
        mapping = {"comparison": {"drug v control": "Drug versus placebo"}}
        measures = [trial("a", 0.80, "drug v control"), trial("b", 0.70, "Drug versus sham")]
        found = groups(run(measures, strategy=strategy(), harmoniser=Saying(mapping, also)))
        self.assertEqual(found[("Mortality", "Drug versus sham")], ["a", "b"])
        self.assertEqual(found[("Mortality", "Drug versus placebo")], ["a"])

    def test_a_studys_own_result_comes_before_one_carried_there(self):
        own = trial("a2", 0.60, "Drug versus placebo", "Serious adverse events")
        own["study_id"] = "a"
        measures = [trial("a", 0.80, "Drug versus placebo", "myocardial infarction"), own,
                    trial("b", 0.70, "Drug versus placebo", "Serious adverse events")]
        payload = run(measures, strategy=strategy(), harmoniser=Saying(self.MAPPING, self.ALSO),
                      report_study_links={"a2": "a"})
        serious = next(g for g in payload["groups"] if g["dimensions"]["outcome"] == "Serious adverse events")
        self.assertEqual({r["report_id"] for r in serious["analysis"]["forest"]}, {"a2", "b"})


class TheModelsAnswer(unittest.TestCase):
    def test_also_is_asked_for_read_and_noted(self):
        class Client:
            def complete_json(self, system, user):
                self.system = system
                return {"dimensions": {"outcome": [
                    {"category": "other: MI", "members": ["myocardial infarction"], "rationale": "r"},
                    {"category": "Serious adverse events", "members": ["Serious adverse events"], "rationale": "r"}]},
                        "also": {"outcome": [{"value": "myocardial infarction",
                                              "categories": ["Cardiovascular events", "Serious adverse events"],
                                              "rationale": "an MI is both"}]}}
        client = Client()
        harmoniser = LLMHarmoniser(LLMSettings(model="test-model"), client=client)
        payload = run([trial("a", 0.80, "Drug versus placebo", "myocardial infarction"),
                       trial("b", 0.70, "Drug versus placebo", "Serious adverse events")],
                      strategy=strategy(), harmoniser=harmoniser)
        self.assertIn('"also"', client.system)
        found = groups(payload)
        self.assertEqual(found[("Cardiovascular events", "Drug versus placebo")], ["a"])
        self.assertEqual(found[("Serious adverse events", "Drug versus placebo")], ["a", "b"])
        self.assertTrue(any("as meeting" in note for note in payload["notes"]), payload["notes"])


if __name__ == "__main__":
    unittest.main()
