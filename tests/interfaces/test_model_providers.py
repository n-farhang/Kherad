"""Every role of a review can run on its own model, from its own provider."""
from __future__ import annotations

import os
import unittest
from dataclasses import replace as replace_settings
from types import SimpleNamespace
from unittest import mock

from kherad.application.composition import build_evaluators
from kherad.application.policy import apply_run_settings
from kherad.application.service.config import refuse_unreachable_models
from kherad.domain.model_slots import parse_model_ref, resolve_slots
from kherad.infrastructure import anthropic_messages
from kherad.infrastructure.llm import (
    LLMClient,
    LLMRefusedError,
    LLMSettings,
    LLMTruncatedError,
    ProviderUnavailableError,
    chat_request,
)
from kherad.infrastructure.providers import catalogue_payload, provider_available, settings_for

NO_KEYS = {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "GEMINI_API_KEY": "", "OPENROUTER_API_KEY": "", "NINEROUTER_API_KEY": "",
           "KHERAD_LLM_API_KEY": "", "KHERAD_LLM_BASE_URL": "", "KHERAD_LLM_MODEL": "", "OPENAI_BASE_URL": ""}
LOCAL = LLMSettings(model="muse-glimmer-spec:latest", base_url="http://127.0.0.1:11434/v1", api_key="ollama",
                    max_output_tokens=3000, timeout=600.0, extra={"extra_body": {"keep_alive": "30m"}})


class ModelReferences(unittest.TestCase):
    def test_a_provider_prefix_names_the_provider(self):
        self.assertEqual(parse_model_ref("anthropic:claude-opus-5"), ("anthropic", "claude-opus-5"))
        self.assertEqual(parse_model_ref(" OpenAI:gpt-5.5 "), ("openai", "gpt-5.5"))
        self.assertEqual(parse_model_ref("openrouter:deepseek/deepseek-r1"), ("openrouter", "deepseek/deepseek-r1"))

    def test_an_ollama_tag_is_a_bare_local_name_not_a_provider(self):
        # Every review saved before providers existed must read the same way.
        self.assertEqual(parse_model_ref("muse-glimmer-spec:latest"), ("local", "muse-glimmer-spec:latest"))
        self.assertEqual(parse_model_ref("gpt-oss:120b"), ("local", "gpt-oss:120b"))
        self.assertEqual(parse_model_ref("local:qwen3:32b"), ("local", "qwen3:32b"))


class LocalEndpointKey(unittest.TestCase):
    """A server on this machine usually has no key, and not setting one must not cost the model."""

    OLLAMA = {**NO_KEYS, "KHERAD_LLM_MODEL": "qwen3:8b", "KHERAD_LLM_BASE_URL": "http://127.0.0.1:11434/v1"}

    def test_an_address_and_a_model_are_enough(self):
        with mock.patch.dict(os.environ, self.OLLAMA):
            settings = LLMSettings.from_env()
            self.assertTrue(provider_available("local"))
            evaluators = build_evaluators({}, settings)
        self.assertIsNotNone(settings, "no key for a local server fell back to heuristic placeholders")
        self.assertEqual((settings.model, settings.base_url, settings.api_key),
                         ("qwen3:8b", "http://127.0.0.1:11434/v1", "not-needed"))
        self.assertFalse(evaluators.heuristic)

    def test_a_key_that_is_set_is_the_one_sent(self):
        with mock.patch.dict(os.environ, {**self.OLLAMA, "KHERAD_LLM_API_KEY": "secret"}):
            self.assertEqual(LLMSettings.from_env().api_key, "secret")

    def test_the_thinking_effort_the_deployment_sets_is_sent_with_every_local_call(self):
        messages = [{"role": "user", "content": "U"}]
        with mock.patch.dict(os.environ, self.OLLAMA):
            self.assertNotIn("reasoning_effort", chat_request(messages, LLMSettings.from_env()), "unset: the model's own default")
        with mock.patch.dict(os.environ, {**self.OLLAMA, "KHERAD_LLM_REASONING_EFFORT": " Low "}):
            base = LLMSettings.from_env()
            self.assertEqual(chat_request(messages, base)["reasoning_effort"], "low")
            for other in (settings_for("gemma4:latest", base), settings_for("gemma4:latest", None)):
                self.assertEqual(chat_request(messages, other)["reasoning_effort"], "low", "another local model, same server")
            self.assertNotIn("reasoning_effort", chat_request(messages, settings_for("anthropic:claude-haiku-4-5", base)),
                             "a hosted model is not the local endpoint's to tune")

    def test_with_no_address_and_no_key_nothing_is_configured(self):
        with mock.patch.dict(os.environ, {**NO_KEYS, "KHERAD_LLM_MODEL": "qwen3:8b"}):
            self.assertIsNone(LLMSettings.from_env())
            self.assertFalse(provider_available("local"))


class Slots(unittest.TestCase):
    def test_three_screeners_can_be_three_providers(self):
        slots = resolve_slots({"models": ["anthropic:claude-sonnet-5", "openai:gpt-5.4", "gpt-oss:120b"]}, "m")
        self.assertEqual(slots.screening, ("anthropic:claude-sonnet-5", "openai:gpt-5.4", "gpt-oss:120b"))
        self.assertEqual(slots.eligibility, slots.screening, "eligibility runs on the screening models unless set")
        self.assertEqual(slots.extraction, "anthropic:claude-sonnet-5", "unset roles keep the first screener")
        self.assertIsNone(slots.planner)

    def test_the_review_default_fills_every_unset_role(self):
        slots = resolve_slots({"default_model": "anthropic:claude-opus-5", "risk_bias_model": "openai:gpt-5.5"}, "m")
        self.assertEqual(slots.screening, ("anthropic:claude-opus-5",) * 3)
        self.assertEqual((slots.extraction, slots.risk_bias, slots.search),
                         ("anthropic:claude-opus-5", "openai:gpt-5.5", "anthropic:claude-opus-5"))

    def test_with_nothing_named_the_deployment_model_runs_everything(self):
        slots = resolve_slots({}, "m")
        self.assertEqual((slots.screening, slots.extraction), (("m",) * 3, "m"))
        self.assertIsNone(resolve_slots({}, None).screening)


class ProviderSettings(unittest.TestCase):
    def test_a_local_model_borrows_the_deployment_settings(self):
        s = settings_for("gpt-oss:120b", LOCAL, persona="methodology")
        self.assertEqual((s.provider, s.model, s.base_url, s.timeout, s.extra),
                         ("local", "gpt-oss:120b", LOCAL.base_url, 600.0, LOCAL.extra))
        self.assertEqual(s.ref, "gpt-oss:120b")

    def test_a_hosted_model_gets_its_own_key_and_room_to_think(self):
        with mock.patch.dict(os.environ, {**NO_KEYS, "ANTHROPIC_API_KEY": "sk-test"}):
            s = settings_for("anthropic:claude-opus-5", LOCAL, persona="relevance")
        self.assertEqual((s.provider, s.model, s.api_key, s.persona), ("anthropic", "claude-opus-5", "sk-test", "relevance"))
        self.assertTrue(s.reasoning)
        self.assertGreaterEqual(s.max_output_tokens, 16_000)
        self.assertEqual(s.extra, {}, "the local server's passthrough is not sent to another provider")
        self.assertEqual(s.identity.split("|")[0], "anthropic:claude-opus-5")

    def test_a_missing_key_is_refused_at_the_first_call_without_retrying(self):
        with mock.patch.dict(os.environ, NO_KEYS):
            s = settings_for("openai:gpt-5.5", None)
        client = LLMClient(s)
        with mock.patch("time.sleep") as slept, self.assertRaises(ProviderUnavailableError) as caught:
            client.complete_json("sys", "user")
        self.assertIn("OPENAI_API_KEY", str(caught.exception))
        slept.assert_not_called()


class RequestShape(unittest.TestCase):
    MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]

    def test_the_local_endpoint_gets_what_it_always_got(self):
        kwargs = chat_request(self.MESSAGES, LOCAL)
        self.assertEqual((kwargs["max_tokens"], kwargs["temperature"]), (3000, 0.0))
        self.assertEqual(kwargs["extra_body"], {"keep_alive": "30m"})

    def test_an_openai_reasoning_model_gets_no_temperature(self):
        s = LLMSettings(model="gpt-5.5", provider="openai", api_key="k", reasoning=True, reasoning_effort="high",
                        max_output_tokens=16000)
        kwargs = chat_request(self.MESSAGES, s)
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("max_tokens", kwargs)
        self.assertEqual((kwargs["max_completion_tokens"], kwargs["reasoning_effort"]), (16000, "high"))

    def test_openrouter_takes_effort_as_a_reasoning_object(self):
        s = LLMSettings(model="deepseek/deepseek-r1", provider="openrouter", api_key="k", reasoning=True,
                        reasoning_effort="medium")
        self.assertEqual(chat_request(self.MESSAGES, s)["extra_body"], {"reasoning": {"effort": "medium"}})

    def test_a_claude_reasoning_model_thinks_adaptively_without_temperature(self):
        s = LLMSettings(model="claude-opus-5", provider="anthropic", api_key="k", reasoning=True,
                        reasoning_effort="high", max_output_tokens=16000)
        retry = self.MESSAGES + [{"role": "user", "content": "again"}]
        kwargs = anthropic_messages.request(retry, s)
        self.assertEqual(kwargs["system"], "S")
        self.assertEqual([m["role"] for m in kwargs["messages"]], ["user", "user"])
        self.assertEqual((kwargs["thinking"], kwargs["output_config"]), ({"type": "adaptive"}, {"effort": "high"}))
        self.assertNotIn("temperature", kwargs)

    def test_a_claude_model_without_thinking_keeps_its_temperature(self):
        s = LLMSettings(model="claude-haiku-4-5", provider="anthropic", api_key="k", reasoning=False)
        kwargs = anthropic_messages.request(self.MESSAGES, s)
        self.assertNotIn("thinking", kwargs)
        self.assertEqual(kwargs["temperature"], 0.0)

    def test_claude_haiku_5_5_is_listed_and_is_sent_no_temperature(self):
        # It refuses a temperature other than its default, and a protocol's is 0.
        s = settings_for("anthropic:claude-haiku-5-5", None, temperature=0.0)
        self.assertTrue(s.reasoning, "listed as thinking, not taken for an unknown model")
        kwargs = anthropic_messages.request(self.MESSAGES, s)
        self.assertEqual(kwargs["thinking"], {"type": "adaptive"})
        self.assertNotIn("temperature", kwargs)


def _claude_response(text: str, stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop, stop_details=SimpleNamespace(category="bio") if stop == "refusal" else None,
        model="claude-opus-5", usage=SimpleNamespace(input_tokens=120, output_tokens=40))


class ClaudeCalls(unittest.TestCase):
    SETTINGS = LLMSettings(model="claude-opus-5", provider="anthropic", api_key="k", reasoning=True, max_retries=0)

    def client_answering(self, *responses: SimpleNamespace) -> tuple[LLMClient, mock.Mock]:
        create = mock.Mock(side_effect=list(responses))
        client = LLMClient(self.SETTINGS)
        client._client = SimpleNamespace(messages=SimpleNamespace(create=create))
        return client, create

    def test_the_answer_is_the_text_and_the_usage_is_recorded(self):
        client, create = self.client_answering(_claude_response('{"decision": "include"}'))
        self.assertEqual(client.complete_json("sys", "user"), {"decision": "include"})
        self.assertEqual(create.call_args.kwargs["model"], "claude-opus-5")
        usage = client.last_usage
        self.assertEqual((usage.prompt_tokens, usage.completion_tokens, usage.finish_reason), (120, 40, "end_turn"))
        self.assertFalse(usage.model_substituted)

    def test_a_refusal_and_a_cut_off_answer_are_reported_as_such(self):
        with self.assertRaises(LLMRefusedError) as caught:
            anthropic_messages.complete(self.client_answering(_claude_response("", "refusal"))[0]._client,
                                        [{"role": "user", "content": "u"}], self.SETTINGS)
        self.assertIn("declined", str(caught.exception))
        with self.assertRaises(LLMTruncatedError):
            anthropic_messages.complete(self.client_answering(_claude_response("", "max_tokens"))[0]._client,
                                        [{"role": "user", "content": "u"}], self.SETTINGS)

    def test_a_refusal_is_asked_once_whatever_the_retries_allow(self):
        client, create = self.client_answering(_claude_response("", "refusal"), _claude_response('{"decision": "exclude"}'))
        client.settings = replace_settings(self.SETTINGS, max_retries=2)
        with self.assertRaises(LLMRefusedError):
            client.complete_json("sys", "user")
        self.assertEqual(create.call_count, 1, "asking again can get through, and that is retrying around the refusal")


class Composition(unittest.TestCase):
    def test_each_screener_runs_on_the_model_its_slot_names(self):
        config = {"screening_policy": {"models": ["anthropic:claude-sonnet-5", "openai:gpt-5.4", "gpt-oss:120b"],
                                       "eligibility_models": ["anthropic:claude-opus-5", "google:gemini-3.8-flash",
                                                              "openrouter:deepseek/deepseek-r1"],
                                       "extraction_model": "anthropic:claude-opus-5", "planner_model": "openai:gpt-5.5"}}
        with mock.patch.dict(os.environ, {**NO_KEYS, "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o"}):
            ev = build_evaluators(config, LOCAL)
        self.assertEqual([(e.settings.provider, e.settings.model) for e in ev.screening],
                         [("anthropic", "claude-sonnet-5"), ("openai", "gpt-5.4"), ("local", "gpt-oss:120b")])
        self.assertEqual([e.settings.persona for e in ev.screening], ["eligibility", "methodology", "relevance"])
        self.assertEqual([e.settings.provider for e in ev.eligibility], ["anthropic", "google", "openrouter"])
        self.assertEqual(ev.extractor.settings.ref, "anthropic:claude-opus-5")
        self.assertTrue(ev.screening[0].model_version.startswith("anthropic:claude-sonnet-5@"))
        self.assertEqual((ev.planner.ref, ev.planner.persona), ("openai:gpt-5.5", "planner"))
        self.assertFalse(ev.heuristic)

    def test_a_hosted_model_needs_no_local_endpoint(self):
        with mock.patch.dict(os.environ, {**NO_KEYS, "ANTHROPIC_API_KEY": "a"}):
            ev = build_evaluators({"screening_policy": {"default_model": "anthropic:claude-opus-5"}}, None)
        self.assertFalse(ev.heuristic)
        self.assertEqual(ev.model_version, "anthropic:claude-opus-5")

    def test_nothing_configured_is_still_the_labelled_placeholder(self):
        ev = build_evaluators({"screening_policy": {"models": ["a", "b", "c"]}}, None)
        self.assertTrue(ev.heuristic)
        self.assertIn("heuristic-placeholder", ev.model_version)


class RunSettings(unittest.TestCase):
    def test_every_role_is_a_run_setting_and_is_normalised(self):
        p = apply_run_settings({}, {"default_model": " Anthropic:claude-opus-5 ", "search_model": "openai:gpt-5.4",
                                    "planner_model": "gpt-oss:20b", "synthesis_model": ""})
        self.assertEqual((p["default_model"], p["search_model"], p["planner_model"]),
                         ("anthropic:claude-opus-5", "openai:gpt-5.4", "gpt-oss:20b"))
        self.assertNotIn("synthesis_model", p)

    def test_null_screening_models_fall_back_to_the_default(self):
        self.assertNotIn("models", apply_run_settings({"models": ["a", "b", "c"]}, {"models": None}))

    def test_a_newly_chosen_model_without_a_key_is_refused(self):
        with mock.patch.dict(os.environ, NO_KEYS):
            with self.assertRaises(ValueError) as caught:
                refuse_unreachable_models({}, {"models": ["anthropic:claude-opus-5", "a", "b"]})
            self.assertIn("ANTHROPIC_API_KEY", str(caught.exception))
            # A model saved earlier is not re-checked on an unrelated save, and a
            # local name is never checked: the endpoint may come up later.
            kept = {"extraction_model": "openai:gpt-5.5"}
            refuse_unreachable_models(kept, {**kept, "models": ["a", "b", "c"]})
        with mock.patch.dict(os.environ, {**NO_KEYS, "ANTHROPIC_API_KEY": "k"}):
            refuse_unreachable_models({}, {"models": ["anthropic:claude-opus-5", "a", "b"]})


class Catalogue(unittest.TestCase):
    def test_it_offers_reasoning_models_from_every_provider_and_no_key_values(self):
        with mock.patch.dict(os.environ, {**NO_KEYS, "ANTHROPIC_API_KEY": "sk-secret"}):
            payload = catalogue_payload("my-local-model")
            self.assertTrue(provider_available("anthropic"))
            self.assertFalse(provider_available("openai"))
        self.assertNotIn("sk-secret", repr(payload))
        available = {p["name"]: p["available"] for p in payload["providers"]}
        self.assertEqual((available["anthropic"], available["openai"]), (True, False))
        providers = {m["provider"] for m in payload["models"] if m["reasoning"]}
        self.assertEqual(providers, {"local", "openai", "anthropic", "google", "openrouter"})
        self.assertEqual(payload["models"][0]["ref"], "my-local-model", "the deployment's model is listed first")
        self.assertIn("muse-glimmer-spec:latest", {m["ref"] for m in payload["models"]})

    def test_the_route_is_served(self):
        from kherad.interfaces.http.server import get_route
        service = SimpleNamespace(**{name: (lambda: None) for name in (
            "overview", "status", "phases", "configuration", "export_protocol", "prisma", "credentials",
            "study_links", "search_batches", "sources", "synthesis_tables", "risk_of_bias_tables", "uploads")},
            model_catalogue=lambda: {"ok": True}, queue=None, records=None, events=None)
        self.assertEqual(get_route(service, "/api/models", {})(), {"ok": True})


if __name__ == "__main__":
    unittest.main()


class ModelsTheEndpointDoesNotServe(unittest.TestCase):
    """Three screeners were chosen from the menu; the endpoint served one of them.

    The other two answered 404, each call was retried, the phase agent retried
    the assessment until its token budget ran out, and the review was blocked
    on "token budget exhausted" -- a message naming nothing anyone could fix.
    """

    def test_a_404_names_the_model_the_endpoint_and_the_fix(self):
        from kherad.infrastructure.llm import ModelUnavailableError, model_unavailable
        s = LLMSettings(model="qwen3:32b", base_url="http://127.0.0.1:11434/v1", api_key="ollama")
        error = model_unavailable(s, SimpleNamespace(status_code=404))
        self.assertIsInstance(error, ModelUnavailableError)
        for part in ("'qwen3:32b'", "127.0.0.1:11434", "ollama pull qwen3:32b", "Run settings"):
            self.assertIn(part, str(error))
        self.assertFalse(error.retryable)
        self.assertIsNone(model_unavailable(s, SimpleNamespace(status_code=500)), "a server error is not a missing model")

    def test_a_missing_model_is_not_retried(self):
        from kherad.infrastructure.llm import ModelUnavailableError
        calls = []

        def transport(messages, settings):
            calls.append(1)
            raise ModelUnavailableError("model 'qwen3:32b' is not available")
        with mock.patch("time.sleep"), self.assertRaises(ModelUnavailableError):
            LLMClient(LOCAL, transport=transport).complete_json("sys", "user")
        self.assertEqual(len(calls), 1)

    def test_the_tool_reports_it_as_final_so_the_phase_stops_on_the_cause(self):
        from kherad.agents.screening.tool import ScreeningTool
        from kherad.domain.contracts import Action
        from kherad.infrastructure.llm import ModelUnavailableError

        def missing(record, state):
            raise ModelUnavailableError("model 'deepseek-r1:70b' is not available at http://127.0.0.1:11434/v1")
        tool = ScreeningTool([missing, missing, missing])
        observation = tool.execute({}, Action("screen", "title_abstract_screening", {"record_key": "r", "record": {"title": "t"}}))
        self.assertFalse(observation.success)
        self.assertFalse(observation.retryable)
        self.assertIn("deepseek-r1:70b", observation.message)

    def test_the_endpoint_is_asked_what_it_serves(self):
        from kherad.infrastructure.providers import local_models

        def get(url, headers, timeout):
            self.assertEqual(url, "http://127.0.0.1:11434/v1/models")
            return SimpleNamespace(status_code=200, json=lambda: {"data": [{"id": "gemma4:latest"}, {"id": "qwen3.5:latest"}]})
        self.assertEqual(local_models("http://127.0.0.1:11434/v1", "k", get=get), ["gemma4:latest", "qwen3.5:latest"])

        def down(url, headers, timeout):
            raise ConnectionError("refused")
        self.assertIsNone(local_models("http://127.0.0.1:11434/v1", "k", get=down), "unknown, not 'none installed'")
        with mock.patch.dict(os.environ, NO_KEYS):
            self.assertIsNone(local_models(get=get), "no endpoint configured")

    def test_the_menu_marks_what_is_installed_and_offers_what_is_not_listed(self):
        with mock.patch.dict(os.environ, NO_KEYS):
            payload = catalogue_payload("muse-glimmer-spec:latest", ["muse-glimmer-spec:latest", "gemma4:latest"])
        local = {m["model"]: m["installed"] for m in payload["models"] if m["provider"] == "local"}
        self.assertTrue(local["muse-glimmer-spec:latest"])
        self.assertFalse(local["qwen3:32b"])
        self.assertTrue(local["gemma4:latest"], "an installed model the catalogue does not list is offered")
        self.assertTrue(payload["installed_known"])
        with mock.patch.dict(os.environ, NO_KEYS):
            unknown = catalogue_payload("muse-glimmer-spec:latest")
        self.assertIsNone(next(m for m in unknown["models"] if m["model"] == "qwen3:32b")["installed"])

    def test_saving_a_newly_chosen_model_the_endpoint_does_not_serve_is_refused(self):
        installed = ["muse-glimmer-spec:latest", "qwen3.5:latest"]
        with self.assertRaises(ValueError) as caught:
            refuse_unreachable_models({}, {"models": ["muse-glimmer-spec:latest", "qwen3:32b", "deepseek-r1:70b"]}, installed)
        self.assertIn("'deepseek-r1:70b', 'qwen3:32b' are not installed", str(caught.exception))
        self.assertIn("qwen3.5:latest", str(caught.exception), "it says what the endpoint does serve")
        refuse_unreachable_models({}, {"models": ["muse-glimmer-spec:latest", "qwen3.5:latest", "muse-glimmer-spec:latest"]},
                                  installed)
        refuse_unreachable_models({}, {"models": ["qwen3:32b", "a", "b"]}, None)   # endpoint unknown: accepted as before
        kept = {"models": ["qwen3:32b", "a", "b"]}
        refuse_unreachable_models(kept, {**kept, "reviewers": ["Ada"]}, installed)  # not re-checked on an unrelated save


class ThinkingThatUsesTheWholeBudget(unittest.TestCase):
    """qwen3.5 thought for 8,000 tokens on a full text and began no answer; asking for a shorter one cannot help."""

    def test_the_local_model_is_asked_again_to_think_less_and_the_effort_is_recorded(self):
        seen = []

        def transport(messages, settings):
            seen.append((settings.reasoning_effort, len(messages)))
            if len(seen) == 1:
                raise LLMTruncatedError("qwen3.5:latest reached its output budget", no_output=True)
            return '{"decision": "include"}'
        client = LLMClient(replace_settings(LOCAL, model="qwen3.5:latest"), transport=transport)
        self.assertEqual(client.complete_json("sys", "user"), {"decision": "include"})
        self.assertEqual(seen, [(None, 2), ("low", 2)], "the same question, with less thinking")
        self.assertEqual(client.last_usage.to_dict()["reasoning_effort"], "low")
        self.assertEqual(client.last_usage.attempts, 2)

    def _refusing_transport(self, seen, answers):
        """An endpoint that refuses any effort, as Ollama does for Muse Glimmer."""
        def transport(messages, settings):
            seen.append((settings.reasoning_effort, settings.max_output_tokens))
            if settings.reasoning_effort:
                raise RuntimeError("Error code: 400 - \"muse-glimmer-spec:latest\" does not support thinking")
            answer = answers.pop(0)
            if answer is None:
                raise LLMTruncatedError("muse-glimmer-spec:latest reached its output budget", no_output=True)
            return answer
        return transport

    def test_a_model_that_refuses_an_effort_gets_the_doubled_room_without_it(self):
        seen = []
        settings = replace_settings(LOCAL, model="muse-glimmer-spec:latest", max_output_tokens=8000, max_retries=0)
        client = LLMClient(settings, transport=self._refusing_transport(seen, [None, '{"decision": "include"}']))
        self.assertEqual(client.complete_json("sys", "user"), {"decision": "include"})
        self.assertEqual(seen, [(None, 8000), ("low", 16000), (None, 16000)])
        self.assertIsNone(client.last_usage.to_dict().get("reasoning_effort"), "it answered with no effort set")
        self.assertEqual(client.last_usage.attempts, 2, "the refused request generated nothing and is not an attempt")

    def test_a_refused_effort_is_not_tried_again_and_the_cut_off_is_what_is_reported(self):
        seen = []
        settings = replace_settings(LOCAL, model="muse-glimmer-spec:latest", max_output_tokens=8000, max_retries=2)
        client = LLMClient(settings, transport=self._refusing_transport(seen, [None, None, None]))
        with self.assertRaisesRegex(RuntimeError, "output budget"):
            client.complete_json("sys", "user")
        self.assertEqual([effort for effort, _ in seen].count("low"), 1)

    def test_another_failure_with_an_effort_set_is_still_a_failure(self):
        seen = []

        def transport(messages, settings):
            seen.append(settings.reasoning_effort)
            raise RuntimeError("Error code: 400 - some other refusal")
        settings = replace_settings(LOCAL, reasoning_effort="low", max_retries=0)
        with self.assertRaisesRegex(RuntimeError, "some other refusal"):
            LLMClient(settings, transport=transport).complete_json("sys", "user")
        self.assertEqual(seen, ["low"])

    def test_it_steps_down_to_no_thinking_and_then_stops(self):
        from kherad.infrastructure.llm import _less_thinking
        s = replace_settings(LOCAL, model="qwen3.5:latest")
        steps = []
        while s is not None:
            steps.append(s.reasoning_effort)
            s = _less_thinking(s)
        self.assertEqual(steps, [None, "low", "none"])
        self.assertIsNone(_less_thinking(replace_settings(LOCAL, provider="openai")), "a hosted model's budget is sized for it")

    def test_a_cut_off_answer_still_asks_for_a_shorter_one(self):
        seen = []

        def transport(messages, settings):
            seen.append((settings.reasoning_effort, len(messages)))
            if len(seen) == 1:
                raise LLMTruncatedError("cut off mid-answer", no_output=False)
            return "{}"
        LLMClient(LOCAL, transport=transport).complete_json("sys", "user")
        self.assertEqual(seen, [(None, 2), (None, 3)])

    def test_the_local_endpoint_is_sent_an_effort_only_when_one_is_set(self):
        messages = [{"role": "user", "content": "U"}]
        self.assertNotIn("reasoning_effort", chat_request(messages, LOCAL))
        self.assertEqual(chat_request(messages, replace_settings(LOCAL, reasoning_effort="low"))["reasoning_effort"], "low")

    def test_the_truncation_names_its_model(self):
        from kherad.infrastructure.llm import LLMClient as Client
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))],
                                   usage=SimpleNamespace(completion_tokens=8000))
        client = Client(replace_settings(LOCAL, model="qwen3.5:latest"))
        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
        with self.assertRaises(LLMTruncatedError) as caught:
            client._default_transport([{"role": "user", "content": "U"}], client.settings)
        self.assertIn("qwen3.5:latest reached its output budget", str(caught.exception))
        self.assertTrue(caught.exception.no_output)


class EmptyAnswers(unittest.TestCase):
    """A model that says nothing is unavailable for now, not badly formatted."""

    ROUTER = replace_settings(LOCAL, model="oc/muse-spark-free", provider="9router")

    def test_an_empty_answer_is_retried_without_a_request_for_json(self):
        answers = iter(["", "  ", '{"decision": "include"}'])
        seen = []

        def transport(messages, settings):
            seen.append([m["content"] for m in messages])
            return next(answers)

        with mock.patch("time.sleep") as slept:
            result = LLMClient(self.ROUTER, transport=transport).complete_json("sys", "user")
        self.assertEqual(result, {"decision": "include"})
        self.assertEqual(slept.call_count, 2, "an empty answer backs off like a transport failure")
        self.assertTrue(all(len(sent) == 2 for sent in seen), "nobody asked an empty stream for valid JSON")

    def test_when_every_attempt_is_empty_the_message_says_so(self):
        calls = []

        def transport(messages, settings):
            calls.append(1)
            return ""

        with mock.patch("time.sleep"), self.assertRaises(RuntimeError) as caught:
            LLMClient(self.ROUTER, transport=transport).complete_json("sys", "user")
        message = str(caught.exception)
        self.assertIn("9router:oc/muse-spark-free returned an empty answer", message)
        self.assertIn("upstream is overloaded", message)
        self.assertNotIn("JSON", message)
        self.assertEqual(len(calls), self.ROUTER.max_retries + 1, "no extra repair attempt for an empty answer")

    def test_no_choice_at_all_and_no_text_are_both_empty(self):
        from kherad.infrastructure.llm import LLMEmptyResponseError
        for response in (SimpleNamespace(choices=[]),
                         SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                                                  message=SimpleNamespace(content=None))])):
            client = LLMClient(LOCAL)
            client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))
            with self.subTest(choices=len(response.choices)), self.assertRaises(LLMEmptyResponseError):
                client._default_transport([{"role": "user", "content": "U"}], client.settings)


class TwoServersOnThisMachine(unittest.TestCase):
    """Ollama and a 9router gateway are both run here, side by side.

    Either can be stopped. Its models must then be off in the menu, refused on
    save, and a call that finds nothing listening must stop on that cause
    rather than retry.
    """

    ROUTER = {**NO_KEYS, "NINEROUTER_API_KEY": "k", "NINEROUTER_BASE_URL": "http://localhost:20128/v1",
              "KHERAD_LLM_API_KEY": "ollama", "KHERAD_LLM_BASE_URL": "http://127.0.0.1:11434/v1"}

    def test_a_prefixed_name_goes_to_the_gateway_and_a_bare_one_to_the_local_endpoint(self):
        self.assertEqual(parse_model_ref("9router:oc/mimo-v2.6-flash-free"), ("9router", "oc/mimo-v2.6-flash-free"))
        self.assertEqual(parse_model_ref("oc/mimo-v2.6-flash-free"), ("local", "oc/mimo-v2.6-flash-free"))
        with mock.patch.dict(os.environ, self.ROUTER):
            s = settings_for("9router:oc/mimo-v2.6-flash-free", LOCAL)
        self.assertEqual((s.provider, s.base_url, s.api_key, s.model),
                         ("9router", "http://localhost:20128/v1", "k", "oc/mimo-v2.6-flash-free"))
        self.assertEqual(s.ref, "9router:oc/mimo-v2.6-flash-free")

    def test_each_server_is_asked_and_a_refused_connection_is_down(self):
        from kherad.infrastructure.providers import DOWN, UNKNOWN, UP, endpoint_states

        def get(url, headers, timeout):
            if "20128" in url:
                raise ConnectionError("refused")
            if "11434" in url:
                return SimpleNamespace(status_code=200, json=lambda: {"data": [{"id": "gemma4:latest"}]})
            raise AssertionError(url)
        with mock.patch.dict(os.environ, self.ROUTER):
            states = endpoint_states(get=get)
        self.assertEqual((states["local"].status, states["local"].models), (UP, ["gemma4:latest"]))
        self.assertEqual(states["9router"].status, DOWN)
        self.assertNotIn("openai", states, "a hosted provider is never asked")

        def odd(url, headers, timeout):
            return SimpleNamespace(status_code=500, json=lambda: {})
        with mock.patch.dict(os.environ, self.ROUTER):
            self.assertEqual(endpoint_states(get=odd)["9router"].status, UNKNOWN, "an odd answer is not 'down'")
        with mock.patch.dict(os.environ, NO_KEYS):
            self.assertEqual(endpoint_states(get=get), {}, "an unconfigured server is not asked")

    def test_the_menu_turns_a_stopped_server_off_and_lists_what_a_running_gateway_serves(self):
        from kherad.infrastructure.providers import DOWN, UP, EndpointState
        up = {"local": EndpointState(UP, ["gemma4:latest"]),
              "9router": EndpointState(UP, ["oc/mimo-v2.6-flash-free", "oc/muse-spark-1.3-contributor-free"])}
        with mock.patch.dict(os.environ, self.ROUTER):
            payload = catalogue_payload("gemma4:latest", states=up)
            stopped = catalogue_payload("gemma4:latest", states={"local": EndpointState(DOWN), "9router": EndpointState(DOWN)})
        providers = {p["name"]: p for p in payload["providers"]}
        self.assertTrue(providers["local"]["available"] and providers["9router"]["available"])
        routed = {m["ref"]: m["installed"] for m in payload["models"] if m["provider"] == "9router"}
        self.assertEqual(routed, {"9router:oc/mimo-v2.6-flash-free": True, "9router:oc/muse-spark-1.3-contributor-free": True})
        self.assertTrue(next(m for m in payload["models"] if m["ref"] == "gemma4:latest")["installed"])
        off = {p["name"]: p for p in stopped["providers"]}
        for name in ("local", "9router"):
            self.assertFalse(off[name]["available"])
            self.assertTrue(off[name]["configured"], "configured, just not running")
            self.assertEqual(off[name]["status"], "down")
        self.assertEqual(off["9router"]["endpoint"], "http://localhost:20128")
        self.assertNotIn("\"k\"", repr(stopped))

    def test_saving_a_model_on_a_stopped_server_is_refused(self):
        from kherad.infrastructure.providers import DOWN, UP, EndpointState
        router_down = {"9router": EndpointState(DOWN), "local": EndpointState(UP, ["a"])}
        with mock.patch.dict(os.environ, self.ROUTER):
            with self.assertRaises(ValueError) as caught:
                refuse_unreachable_models({}, {"models": ["9router:oc/mimo-v2.6-flash-free", "a", "a"]}, ["a"], router_down)
            self.assertIn("not answering at http://localhost:20128", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                refuse_unreachable_models({}, {"models": ["a", "a", "a"]}, None, {"local": EndpointState(DOWN)})
            self.assertIn("not answering", str(caught.exception))
            served = {"9router": EndpointState(UP, ["oc/mimo-v2.6-flash-free"])}
            refuse_unreachable_models({}, {"models": ["9router:oc/mimo-v2.6-flash-free", "a", "a"]}, None, served)
            with self.assertRaises(ValueError) as caught:
                refuse_unreachable_models({}, {"models": ["9router:oc/nope", "a", "a"]}, None, served)
            self.assertIn("oc/mimo-v2.6-flash-free", str(caught.exception), "it says what the gateway does serve")
            kept = {"models": ["9router:oc/mimo-v2.6-flash-free", "a", "a"]}
            refuse_unreachable_models(kept, {**kept, "reviewers": ["Ada"]}, None, router_down)  # unrelated save

    def test_a_call_that_finds_nothing_listening_stops_instead_of_retrying(self):
        import httpx
        from openai import APIConnectionError, APITimeoutError

        from kherad.infrastructure.llm import endpoint_down
        request = httpx.Request("POST", "http://localhost:20128/v1/chat/completions")
        with mock.patch.dict(os.environ, self.ROUTER):
            s = settings_for("9router:oc/mimo-v2.6-flash-free", LOCAL)
            error = endpoint_down(s, APIConnectionError(request=request))
            self.assertIsInstance(error, ProviderUnavailableError)
            self.assertIn("9router", str(error))
            self.assertIsNone(endpoint_down(s, APITimeoutError(request=request)), "slow is not stopped")
            hosted = settings_for("openai:gpt-5.5", LOCAL)
            self.assertIsNone(endpoint_down(hosted, APIConnectionError(request=request)), "a hosted blip is retried")


class WhatTheGatewayOffers(unittest.TestCase):
    """9router lists its whole catalogue, 773 models, most unusable without an account behind them."""

    SERVED = ["oc/muse-spark-1.3-contributor-free", "kgw/nvidia/nemotron-3-super-120b-a12b:free",
              "ocz/gpt-5.4-mini", "alicode-intl/qwen3.5-plus", "openrouter/typesafe/jev-1.13"]

    def get(self, url, headers, timeout):
        if "20128" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"data": [{"id": m} for m in self.SERVED]})
        raise ConnectionError("refused")

    def test_its_free_models_are_offered_unless_the_deployment_says_otherwise(self):
        from kherad.infrastructure.providers import endpoint_states
        env = {**NO_KEYS, "NINEROUTER_API_KEY": "k", "NINEROUTER_MODELS": ""}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(endpoint_states(get=self.get)["9router"].models,
                             ["kgw/nvidia/nemotron-3-super-120b-a12b:free", "oc/muse-spark-1.3-contributor-free"])
        with mock.patch.dict(os.environ, {**env, "NINEROUTER_MODELS": "oc/*, *QWEN*"}):
            self.assertEqual(endpoint_states(get=self.get)["9router"].models,
                             ["alicode-intl/qwen3.5-plus", "oc/muse-spark-1.3-contributor-free"])
        with mock.patch.dict(os.environ, {**env, "NINEROUTER_MODELS": "*"}):
            self.assertEqual(len(endpoint_states(get=self.get)["9router"].models), len(self.SERVED))

    def test_a_404_carries_the_reason_the_gateway_gave(self):
        from kherad.infrastructure.llm import model_unavailable
        s = LLMSettings(model="ocz/mimo-v2.6-flash-free", provider="9router", base_url="http://localhost:20128/v1")
        exc = SimpleNamespace(status_code=404, body={"message": "No active credentials for provider: opencode-zen"})
        self.assertIn("No active credentials for provider: opencode-zen", str(model_unavailable(s, exc)))


class ALocalModelLoadedOnTheCpu(unittest.TestCase):
    """It answers, many times slower, and nothing fails: so it has to be said."""

    class Reply:
        def __init__(self, status: int, body: dict) -> None:
            self.status_code, self._body = status, body

        def json(self) -> dict:
            return self._body

    def ask(self, reply):
        from kherad.infrastructure.providers import local_models_on_cpu
        seen = {}

        def get(url, headers=None, timeout=None):
            seen["url"] = url
            if isinstance(reply, Exception):
                raise reply
            return reply
        return local_models_on_cpu("http://127.0.0.1:11434/v1", get=get), seen

    def test_only_the_models_not_wholly_on_the_gpu_are_named_with_their_share(self):
        found, seen = self.ask(self.Reply(200, {"models": [
            {"name": "on-gpu:latest", "size": 20_000, "size_vram": 20_000},
            {"name": "on-cpu:latest", "size": 20_000, "size_vram": 0},
            {"name": "split:latest", "size": 20_000, "size_vram": 5_000}]}))
        self.assertEqual(found, [{"model": "on-cpu:latest", "gpu_percent": 0},
                                 {"model": "split:latest", "gpu_percent": 25}])
        self.assertEqual(seen["url"], "http://127.0.0.1:11434/api/ps", "Ollama's own API, beside /v1")

    def test_nothing_loaded_or_everything_on_the_gpu_is_an_empty_answer(self):
        self.assertEqual(self.ask(self.Reply(200, {"models": []}))[0], [])
        self.assertEqual(self.ask(self.Reply(200, {"models": [{"name": "m", "size": 9, "size_vram": 9}]}))[0], [])

    def test_a_server_that_cannot_say_is_unknown_not_fine(self):
        self.assertIsNone(self.ask(self.Reply(404, {}))[0], "vLLM and LM Studio have no such listing")
        self.assertIsNone(self.ask(self.Reply(200, {"models": "?"}))[0])
        self.assertIsNone(self.ask(ConnectionError("refused"))[0])

    def test_the_workspace_asks_at_most_once_in_a_while_and_says_so_in_the_log(self):
        import tempfile
        from pathlib import Path

        from kherad.application.registry import ReviewRegistry
        calls = []

        def prober():
            calls.append(1)
            return [{"model": "on-cpu:latest", "gpu_percent": 0}]
        with tempfile.TemporaryDirectory() as tmp:
            registry = ReviewRegistry(data_dir=Path(tmp), reviewer="r", placement_prober=prober)
            with self.assertLogs("kherad.application.registry", level="WARNING") as logged:
                first = registry.models_on_cpu()
            self.assertEqual(registry.models_on_cpu(), first)
            self.assertEqual(len(calls), 1, "every poll of every open page would otherwise ask the model server")
            self.assertIn("on-cpu:latest (0% on GPU)", logged.output[0])
            self.assertIsNone(ReviewRegistry(data_dir=Path(tmp), reviewer="r").models_on_cpu(), "no prober: unknown")

    def test_the_overview_carries_it_only_when_there_is_something_to_say(self):
        import sys
        import tempfile
        from pathlib import Path

        from kherad.application import HumanReviewService
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "golden"))
        import make_fixtures as fixtures
        with tempfile.TemporaryDirectory() as tmp:
            store, review_id = fixtures.build_demo(Path(tmp))
            service = HumanReviewService(store, review_id, "r", None)
            self.assertNotIn("local_models_on_cpu", service.overview()["capabilities"])
            service.models_on_cpu = lambda: []
            self.assertNotIn("local_models_on_cpu", service.overview()["capabilities"])
            service.models_on_cpu = lambda: [{"model": "on-cpu:latest", "gpu_percent": 0}]
            self.assertEqual(service.overview()["capabilities"]["local_models_on_cpu"],
                             [{"model": "on-cpu:latest", "gpu_percent": 0}])
