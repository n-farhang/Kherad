"""``kherad doctor`` names what a model needs and the command that supplies it."""
from __future__ import annotations

import argparse
import contextlib
import io
import unittest
from unittest import mock

from kherad.interfaces.cli.doctor import cmd_doctor, findings

LOCAL = {"KHERAD_LLM_MODEL": "qwen3:32b", "KHERAD_LLM_BASE_URL": "http://127.0.0.1:11434/v1"}


def _environment(**values: str):
    return mock.patch.dict("os.environ", values, clear=True)


def _serving(*models: str):
    def get(url, headers=None, timeout=None):
        response = mock.Mock(status_code=200)
        response.json.return_value = {"data": [{"id": name} for name in models]}
        return response
    return get


def _refusing(url, headers=None, timeout=None):
    raise ConnectionError("nothing listening")


def _texts(**kwargs) -> list[tuple[bool, str]]:
    return [(finding.ok, finding.text) for finding in findings(**kwargs)]


class TheDoctorSaysWhatIsMissing(unittest.TestCase):
    def test_no_model_at_all_is_a_fix_that_names_the_file(self):
        with _environment():
            (ok, text), = _texts(get=_refusing)
        self.assertFalse(ok)
        self.assertIn(".env", text)
        self.assertIn("KHERAD_LLM_MODEL", text)

    def test_a_server_that_does_not_answer_says_how_to_start_it(self):
        with _environment(**LOCAL):
            (ok, text), = _texts(get=_refusing)
            (_, in_container), = _texts(get=_refusing, container=True)
        self.assertFalse(ok)
        self.assertIn("ollama serve", text)
        self.assertNotIn("host.docker.internal", text)
        self.assertIn("compose.host.yaml", in_container)

    def test_a_model_that_is_not_installed_says_how_to_pull_it(self):
        with _environment(**LOCAL):
            (ok, text), = _texts(get=_serving("llama3:latest"))
        self.assertFalse(ok)
        self.assertIn("ollama pull qwen3:32b", text)
        self.assertIn("llama3:latest", text)

    def test_an_installed_model_is_ok_and_a_bare_name_matches_its_latest_tag(self):
        with _environment(**LOCAL):
            self.assertEqual([ok for ok, _ in _texts(get=_serving("qwen3:32b"))], [True])
        with _environment(**{**LOCAL, "KHERAD_LLM_MODEL": "llama3"}):
            self.assertEqual([ok for ok, _ in _texts(get=_serving("llama3:latest"))], [True])

    def test_a_server_with_no_model_named_lists_what_it_has(self):
        with _environment(KHERAD_LLM_BASE_URL=LOCAL["KHERAD_LLM_BASE_URL"]):
            (ok, text), = _texts(get=_serving("llama3:latest"))
        self.assertFalse(ok)
        self.assertIn("llama3:latest", text)

    def test_a_hosted_key_is_reported_by_name_and_never_by_value(self):
        with _environment(ANTHROPIC_API_KEY="sk-secret-value"):
            (ok, text), = _texts(get=_refusing)
        self.assertTrue(ok)
        self.assertIn("ANTHROPIC_API_KEY", text)
        self.assertNotIn("sk-secret-value", text)

    def test_a_gateway_with_a_key_and_no_server_is_a_fix(self):
        with _environment(NINEROUTER_API_KEY="k"):
            (ok, text), = _texts(get=_refusing)
        self.assertFalse(ok)
        self.assertIn("9router", text)

    def test_the_command_exits_nonzero_only_when_something_needs_fixing(self):
        args = argparse.Namespace(container=False)
        with _environment(**LOCAL), contextlib.redirect_stdout(io.StringIO()) as out:
            cmd_doctor(args, get=_serving("qwen3:32b"))
            self.assertTrue(out.getvalue().startswith("ok "))
            with self.assertRaises(SystemExit) as stopped:
                cmd_doctor(args, get=_refusing)
        self.assertEqual(stopped.exception.code, 1)
        self.assertIn("fix", out.getvalue())


if __name__ == "__main__":
    unittest.main()
