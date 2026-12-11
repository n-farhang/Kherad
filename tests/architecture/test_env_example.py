"""The committed settings template names what the code reads, and holds no secret."""
from __future__ import annotations

import unittest
from pathlib import Path

from kherad.infrastructure.env import CREDENTIALS, parse_env

TEMPLATE = Path(__file__).resolve().parents[2] / ".env.example"


class EnvTemplate(unittest.TestCase):
    def test_every_credential_the_workspace_reports_is_in_the_template(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        missing = [name for name, _, _ in CREDENTIALS if f"{name}=" not in text]
        self.assertEqual(missing, [], "a newcomer copying .env.example would never learn these exist")

    def test_every_variable_the_settings_read_is_in_the_template(self):
        """``infrastructure/config/settings.py`` is the one reader of the environment; what it reads is documented."""
        import re
        source = (Path(__file__).resolve().parents[2] / "src/kherad/infrastructure/config/settings.py").read_text(
            encoding="utf-8")
        names = set(re.findall(r'"((?:KHERAD|OPENAI|UNPAYWALL|MISTRAL)_[A-Z0-9_]+)"', source))
        names -= set(re.findall(r'prefix: str = "([A-Z_]+)"', source))   # a prefix is not a variable
        # The two endpoints are read under a prefix: the evaluators', the vision reader's, and the planner's.
        names |= {prefix + suffix for prefix in ("KHERAD", "KHERAD_VISION")
                  for suffix in re.findall(r'f"\{prefix\}(_LLM_[A-Z0-9_]+)"', source)}
        names |= {"KHERAD_PLANNER" + suffix for suffix in re.findall(r'f"\{prefix\}(_[A-Z0-9_]+)"', source)
                  if not suffix.startswith("_LLM_")}
        self.assertGreater(len(names), 30)
        text = TEMPLATE.read_text(encoding="utf-8")
        missing = sorted(name for name in names if f"{name}=" not in text)
        self.assertEqual(missing, [], "a setting nobody can find out about")

    def test_no_key_or_token_has_a_value(self):
        values = parse_env(TEMPLATE.read_text(encoding="utf-8"))
        filled = [name for name, value in values.items()
                  if value and any(word in name for word in ("KEY", "TOKEN", "SECRET", "EMAIL"))]
        self.assertEqual(filled, [], "the template is committed; a value in it is published")


if __name__ == "__main__":
    unittest.main()
