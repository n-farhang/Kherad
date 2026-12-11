"""Telling "the answer was too long" apart from "the answer was malformed"."""
import unittest

from kherad.infrastructure.llm import LLMOutputError, LLMSettings, LLMTruncatedError, OpenAICompatibleClient

SETTINGS = LLMSettings(model="m", api_key="k", max_output_tokens=100, max_retries=2)


class Recovery(unittest.TestCase):
    def client(self, outcomes):
        seen = []
        def transport(messages, settings):
            seen.append(messages[-1]["content"])
            result = outcomes.pop(0)
            if isinstance(result, Exception):
                raise result
            return result
        client = OpenAICompatibleClient(SETTINGS, transport=transport)
        return client, seen

    def test_a_truncated_answer_is_asked_to_be_shorter_not_to_be_json(self):
        """The answer was well formed; there was just more of it than would fit.
        Telling the model its JSON was invalid describes a fault it did not have."""
        client, seen = self.client([LLMTruncatedError("cut off"), '{"decision": "include"}'])
        self.assertEqual(client.complete_json("sys", "user"), {"decision": "include"})
        self.assertIn("shorter", seen[1])
        self.assertNotIn("not valid JSON", seen[1])

    def test_malformed_output_is_still_asked_for_valid_json(self):
        client, seen = self.client(["not json at all", '{"decision": "exclude"}'])
        self.assertEqual(client.complete_json("sys", "user"), {"decision": "exclude"})
        self.assertIn("valid JSON", seen[1])

    def test_the_final_error_names_the_budget_rather_than_the_schema(self):
        """The operator has to know which knob to turn; "invalid JSON" points at
        the model, and the budget is the thing that was actually wrong."""
        client, _ = self.client([LLMTruncatedError(
            "the model reached its output budget of 100 tokens (100 generated) and its answer "
            "was cut off. Raise it with KHERAD_LLM_MAX_OUTPUT_TOKENS.")] * 3)
        with self.assertRaises(RuntimeError) as caught:
            client.complete_json("sys", "user")
        message = str(caught.exception)
        self.assertIn("output budget", message)
        self.assertIn("KHERAD_LLM_MAX_OUTPUT_TOKENS", message)

    def test_truncation_is_a_kind_of_output_error(self):
        """Callers that already catch LLMOutputError keep catching this one:
        truncated JSON is invalid JSON, it is just invalid for a knowable reason."""
        self.assertTrue(issubclass(LLMTruncatedError, LLMOutputError))


class BackslashesCopiedFromTheRecord(unittest.TestCase):
    """A quote of a record with TeX or symbols carries a backslash JSON has no escape for."""

    def answer(self, raw):
        calls = []
        def transport(messages, settings):
            calls.append(1)
            return raw
        return OpenAICompatibleClient(SETTINGS, transport=transport).complete_json("sys", "user"), calls

    def test_a_backslash_that_starts_no_escape_is_read_as_itself_on_the_first_answer(self):
        value, calls = self.answer(r'{"quote": "p \leq 0.05 in 50\% of \"cases\"\n", "path": "C:\\data"}')
        self.assertEqual(value, {"quote": 'p \\leq 0.05 in 50\\% of "cases"\n', "path": "C:\\data"})
        self.assertEqual(len(calls), 1, "not asked again for a character that was in the record")

    def test_valid_escapes_and_an_escaped_backslash_before_a_letter_are_untouched(self):
        value, _ = self.answer(r'{"a": "\u00e9\t\\x", "b": "\/"}')
        self.assertEqual(value, {"a": "\u00e9\t\\x", "b": "/"})

    def test_a_control_character_copied_from_a_pdf_is_read_as_itself_on_the_first_answer(self):
        value, calls = self.answer('{"quote": "varenicline 1\x01mg twice daily", "also": "50\\% of"}')
        self.assertEqual(value, {"quote": "varenicline 1\x01mg twice daily", "also": "50\\% of"})
        self.assertEqual(len(calls), 1, "not asked again for a character that was in the document")

    def test_other_malformed_json_is_still_malformed(self):
        with self.assertRaises(RuntimeError) as refused:
            OpenAICompatibleClient(LLMSettings(model="m", api_key="k", max_retries=0),
                                   transport=lambda m, s: r'{"quote": "50\% of}').complete_json("sys", "user")
        self.assertIsInstance(refused.exception.__cause__, LLMOutputError)
        self.assertIn("not valid JSON", str(refused.exception))
