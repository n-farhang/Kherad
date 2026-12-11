"""A model's one answer in prose is repaired, not fatal, even where retries are off.

The agentic evidence clients set max_retries=0, so a timeout is never retried
behind the agent's time budget. That also took away the one request that
tells a model its answer was not the JSON asked for: a free model behind
9router answered one screening record in prose, twice, and a review
blocked on it. A malformed answer now always gets one repair; timeouts and
refused connections are still not retried where retries are off.
"""
from __future__ import annotations

import unittest
from unittest import mock

from kherad.application.agentic.assessment import EvidenceClient
from kherad.infrastructure.llm import LLMEmptyResponseError, LLMSettings, LLMTruncatedError, OpenAICompatibleClient


def client(replies, retries):
    sent = []

    def transport(messages, settings):
        sent.append(messages)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return OpenAICompatibleClient(LLMSettings(model="m", max_retries=retries), transport=transport), sent


class OneRepair(unittest.TestCase):
    def test_with_retries_off_a_prose_answer_is_asked_again_with_what_was_wrong(self):
        llm, sent = client(["I would exclude this record.", '{"decision": "exclude"}'], retries=0)
        self.assertEqual(llm.complete_json("system", "user"), {"decision": "exclude"})
        self.assertEqual(len(sent), 2)
        self.assertIn("was not valid JSON", sent[1][-1]["content"])

    def test_a_second_prose_answer_still_fails_and_says_how_many_attempts_it_took(self):
        llm, sent = client(["prose", "more prose"], retries=0)
        with self.assertRaisesRegex(RuntimeError, "failed after 2 attempts: model output is not a JSON object"):
            llm.complete_json("system", "user")

    def test_a_timeout_is_still_not_retried_where_retries_are_off(self):
        llm, sent = client([TimeoutError("slow"), '{"a": 1}'], retries=0)
        with self.assertRaisesRegex(RuntimeError, "failed after 1 attempts: slow"):
            llm.complete_json("system", "user")
        self.assertEqual(len(sent), 1)

    def test_with_retries_on_the_retries_are_the_repairs(self):
        llm, sent = client(["p", "p", "p", '{"a": 1}'], retries=2)
        with self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
            llm.complete_json("system", "user")
        self.assertEqual(len(sent), 3)

    def test_through_the_agentic_evidence_client_that_blocked_the_review(self):
        llm, sent = client(["Exclude: not about actigraphy.", '{"decision": "exclude"}'], retries=2)
        evidence = EvidenceClient(llm, {}, seconds=60)
        self.assertEqual(evidence.settings.max_retries, 0)       # no hidden retries of a timeout
        self.assertEqual(evidence.complete_json("system", "user"), {"decision": "exclude"})
        self.assertEqual(len(sent), 2)


class TheOtherBadAnswersGetTheirRepairToo(unittest.TestCase):
    """A stored review blocked on an empty answer and a cut-off one, each failing "after 1 attempts"."""

    def test_an_empty_answer_is_asked_again_after_a_pause(self):
        llm, sent = client([LLMEmptyResponseError(LLMSettings(model="m"), "in_progress"), '{"a": 1}'], retries=0)
        with mock.patch("time.sleep") as slept:
            self.assertEqual(llm.complete_json("system", "user"), {"a": 1})
        self.assertEqual((len(sent), slept.call_count), (2, 1))

    def test_a_cut_off_answer_is_asked_again_with_twice_the_room(self):
        budgets = []

        def transport(messages, settings):
            budgets.append(settings.max_output_tokens)
            if len(budgets) == 1:
                raise LLMTruncatedError("cut off")
            return '{"a": 1}'
        llm = OpenAICompatibleClient(LLMSettings(model="m", max_retries=0, max_output_tokens=8000), transport=transport)
        self.assertEqual(llm.complete_json("system", "user"), {"a": 1})
        self.assertEqual(budgets, [8000, 16000])

    def test_the_room_has_a_ceiling(self):
        from kherad.infrastructure.llm import TRUNCATION_CEILING
        budgets = []

        def transport(messages, settings):
            budgets.append(settings.max_output_tokens)
            raise LLMTruncatedError("cut off")
        llm = OpenAICompatibleClient(LLMSettings(model="m", max_retries=0, max_output_tokens=30000), transport=transport)
        with self.assertRaisesRegex(RuntimeError, "failed after 2 attempts: cut off"):
            llm.complete_json("system", "user")
        self.assertEqual(budgets, [30000, TRUNCATION_CEILING])

    def test_the_room_is_raised_once_even_with_retries_on(self):
        budgets = []

        def transport(messages, settings):
            budgets.append(settings.max_output_tokens)
            raise LLMTruncatedError("cut off")
        llm = OpenAICompatibleClient(LLMSettings(model="m", max_retries=2, max_output_tokens=4000), transport=transport)
        with self.assertRaises(RuntimeError):
            llm.complete_json("system", "user")
        self.assertEqual(budgets, [4000, 8000, 8000])

    def test_each_kind_is_repaired_once(self):
        empty = LLMEmptyResponseError(LLMSettings(model="m"), None)
        llm, sent = client([empty, "prose", empty], retries=0)
        with mock.patch("time.sleep"), self.assertRaisesRegex(RuntimeError, "failed after 3 attempts"):
            llm.complete_json("system", "user")
        self.assertEqual(len(sent), 3, "a second empty answer is not repaired again")


if __name__ == "__main__":
    unittest.main()
