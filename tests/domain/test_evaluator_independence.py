"""Three assessments are independent evidence only when three different models made them.

A focus prompt changes what a model is asked to look at, not what it can see,
and the evidence on role prompts is that their effect on accuracy is about
random (Zheng et al., Findings of EMNLP 2024). The rule used to count a
persona as independence, and four of the local reviews recorded one model run
three times as three independent assessors on every decision of record.
"""
from __future__ import annotations

import unittest

from kherad.domain.consensus import (
    INDEPENDENT,
    REPLICATED,
    independence_of,
    model_of,
    recorded_independence,
)
from kherad.domain.derivations import derive_workflow


def entry(*models, stored=INDEPENDENT, prompt="screening-criteria-v2"):
    personas = ("eligibility", "methodology", "relevance")
    slots = ("agent_decision_a", "agent_decision_b", "agent_decision_c")
    return {"evaluator_independence": stored,
            **{slot: {"decision": "include", "model_version": f"{model}@{persona}/{prompt}" if model else None}
               for slot, model, persona in zip(slots, models, personas)}}


class TheRule(unittest.TestCase):
    def test_three_different_models_and_nothing_else(self):
        self.assertEqual(independence_of(["a", "b", "c"]), INDEPENDENT)
        self.assertEqual(independence_of(["a", "a", "a"]), REPLICATED)
        self.assertEqual(independence_of(["a", "b", "a"]), REPLICATED)
        self.assertEqual(independence_of(["a", "b", None]), REPLICATED)

    def test_the_model_is_read_from_the_stored_model_version(self):
        self.assertEqual(model_of("muse-glimmer-spec:latest@methodology/agentic-prompts-v4"), "muse-glimmer-spec:latest")
        self.assertEqual(model_of("openai:gpt-5@relevance/fulltext-eligibility-v5"), "openai:gpt-5")
        self.assertEqual(model_of("heuristic-placeholder"), "heuristic-placeholder")
        self.assertIsNone(model_of(None))


class EntriesStoredBeforeTheRule(unittest.TestCase):
    def test_one_model_stored_as_independent_reads_as_replicated(self):
        self.assertEqual(recorded_independence(entry("muse-glimmer-spec:latest", "muse-glimmer-spec:latest",
                                                     "muse-glimmer-spec:latest")), REPLICATED)

    def test_three_models_stay_independent(self):
        self.assertEqual(recorded_independence(entry("muse-glimmer-spec:latest", "qwen3.5:latest", "gemma4:latest")),
                         INDEPENDENT)

    def test_an_entry_without_three_model_versions_keeps_its_label(self):
        self.assertEqual(recorded_independence(entry("a", None, None, stored=REPLICATED)), REPLICATED)
        self.assertEqual(recorded_independence({"evaluator_independence": INDEPENDENT}), INDEPENDENT)

    def test_both_stages_warn_from_the_models_not_the_label(self):
        one = entry("m", "m", "m")
        state = {"records": {"r1": {"title": "t"}}, "screening": {"r1": one},
                 "fulltext_eligibility": {"r1": entry("m", "m", "m", prompt="fulltext-eligibility-v5")}}
        stages = {s["key"]: s for s in derive_workflow(state, [])["stages"]}
        for key in ("screening", "eligibility"):
            with self.subTest(stage=key):
                self.assertTrue(any("by one model three times" in w for w in stages[key]["warnings"]))
                self.assertEqual(stages[key]["metrics"]["non_independent"], 1)


if __name__ == "__main__":
    unittest.main()
