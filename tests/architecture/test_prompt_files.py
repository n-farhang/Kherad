"""Every prompt is its own YAML file beside the code that sends it, read one way; a review may word five pieces.

Three things are held here:

* **Nothing a model is sent changed.** Everything every component sends, for
  fixed inputs, is in tests/golden/prompts.json. A deliberate change to a
  prompt shows there as a diff to read, beside the version it bumps.
  Regenerate it only for that:

      PYTHONPATH=src .venv/bin/python -m tests.support.prompt_capture > tests/golden/prompts.json

* **One structure.** A prompt is one file, ``<name>.prompt.yaml``, in the
  directory of the component that sends it, in one schema; ``prompts("<name>")``
  is the only reader; a module reads only the prompts of its own directory; no
  text is written twice; a version is spelled only in its file.

* **No prompt in code.** No string in the package's Python is part of
  anything a model is sent, and every piece in a file is sent by something.
"""
from __future__ import annotations

import ast
import json
import re
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from kherad.domain.config import EDITABLE_PROMPTS, normalise_prompt_overrides
from kherad.infrastructure.prompts import PACKAGE_ROOT, SUFFIX, all_prompts, parse, prompt_files, prompts

ROOT = Path(__file__).resolve().parents[2]
LOADER = PACKAGE_ROOT / "infrastructure" / "prompts.py"
#: The package's one other YAML file and its reader: the configuration, which holds no prompt.
CONFIG = PACKAGE_ROOT / "infrastructure" / "config"
PLACEHOLDER = re.compile(r"\{\{\w+\}\}")
#: Words in a row that make a string prose rather than a name or a label.
PROSE = 3
#: Strings in the code that also occur in a prompt and are not prompt text: a
#: database's name, a phase's label or a report section's heading sent as data, a
#: clause of an error message.
#: Add to it only for that; a sentence a model is told belongs in a prompt file.
NOT_PROMPT_TEXT = {"Web of Science", "Risk of bias", "by the reviewer", "Results of syntheses"}
#: How a module asks a model for something. A directory with one of these has a prompt file.
MODEL_CALLS = re.compile(r"\.complete_json\(|\.turn\(|\.chat\.completions\.create\(|\.messages\.create\(")


def _sources() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def _strings(value: Any) -> Iterator[str]:
    """Every string in a captured scenario, and every string inside one that is itself JSON."""
    if isinstance(value, str):
        yield value
        if value[:1] in "[{":
            try:
                yield from _strings(json.loads(value))
            except ValueError:
                pass
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _sent() -> str:
    """Everything the capture sends, as one text with its whitespace collapsed."""
    from tests.support.prompt_capture import capture
    return "\n".join(" ".join(text.split()) for text in _strings(json.loads(json.dumps(capture(), default=str))))


def _literals(path: Path) -> Iterator[tuple[int, str]]:
    """Every string a module writes out, f-string parts included; docstrings are not sent anywhere."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.lineno, node.value


def _reads(path: Path) -> Iterator[tuple[int, ast.expr | None]]:
    """Each ``prompts(...)`` call in a module, with its argument."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "prompts":
            yield node.lineno, node.args[0] if len(node.args) == 1 and not node.keywords else None


class NothingTheModelsAreSentChanged(unittest.TestCase):
    def test_every_prompt_matches_the_recorded_one(self):
        from tests.support.prompt_capture import capture
        recorded = json.loads((ROOT / "tests/golden/prompts.json").read_text(encoding="utf-8"))
        fresh = json.loads(json.dumps(capture(), default=str))
        self.assertEqual(sorted(fresh), sorted(recorded))
        for scenario in recorded:
            with self.subTest(scenario=scenario):
                self.assertEqual(fresh[scenario], recorded[scenario])


class TheFormat(unittest.TestCase):
    def test_a_folded_piece_is_its_lines_joined_and_a_literal_one_is_as_written(self):
        parsed = parse("t", "version: t-v1\npieces:\n"
                            "  # not sent\n  a: >-\n    One long\n    sentence.\n\n    A second line.\n"
                            "  b: |-\n    - kept\n      as written\n"
                            "  c: \"{{x}} and {{y}}\"\n")
        self.assertEqual((parsed.name, parsed.version), ("t", "t-v1"))
        self.assertEqual(parsed.text("a"), "One long sentence.\nA second line.")
        self.assertEqual(parsed.text("b"), "- kept\n  as written")
        self.assertEqual(parsed.text("c", x="1", y="2"), "1 and 2")

    def test_placeholders_are_filled_exactly_and_never_left_in(self):
        parsed = parse("t", "version: t-v1\npieces:\n  b: \"{{x}} and {{y}}\"\n")
        for values in ({"x": "1"}, {"x": "1", "y": "2", "z": "3"}, {}):
            with self.subTest(values=values), self.assertRaises(KeyError):
                parsed.text("b", **values)
        with self.assertRaises(KeyError):
            parsed.text("missing")
        self.assertEqual(parsed.text("b", x="{{y}}", y="2"), "{{y}} and 2", "a value is never filled in turn")

    def test_a_file_that_is_not_in_the_one_schema_is_refused(self):
        good = "version: v\npieces:\n  a: text\n"
        self.assertEqual(parse("t", good).pieces, {"a": "text"})
        for why, source in {
            "no version": "pieces:\n  a: text\n",
            "an empty version": "version: ''\npieces:\n  a: text\n",
            "no pieces": "version: v\npieces: {}\n",
            "a key the schema does not have": "version: v\ndescription: d\npieces:\n  a: text\n",
            "a piece given twice": "version: v\npieces:\n  a: x\n  a: y\n",
            "a version given twice": "version: v\n" + good,
            "two prompts in one file": "one:\n  version: v\n  pieces:\n    a: x\ntwo:\n  version: v\n  pieces:\n    a: x\n",
            "a piece that is not text": "version: v\npieces:\n  a: [x]\n",
            "an empty piece": "version: v\npieces:\n  a: ''\n",
            "a piece named in another case": "version: v\npieces:\n  Role: x\n",
            "a list": "- a\n- b\n",
            "not YAML": "version: [unclosed\n",
        }.items():
            with self.subTest(why=why), self.assertRaises(ValueError):
                parse("t", source)
        with self.assertRaises(ValueError):
            parse("Two Words", good)

    def test_a_prompt_that_does_not_exist_is_an_error_that_names_the_ones_that_do(self):
        with self.assertRaises(KeyError) as missing:
            prompts("no_such_prompt")
        self.assertIn("screening", str(missing.exception))


class OneStructure(unittest.TestCase):
    def test_a_prompt_is_one_file_beside_the_code_and_nothing_else_holds_prompts(self):
        self.assertFalse((PACKAGE_ROOT / "prompts").exists(), "prompts live beside the code that sends them")
        files = prompt_files()
        self.assertTrue(files)
        other = [path.relative_to(PACKAGE_ROOT).as_posix() for path in PACKAGE_ROOT.rglob("*")
                 if path.is_file() and path.suffix in {".yaml", ".yml", ".md", ".txt", ".prompt", ".j2", ".jinja", ".tmpl"}
                 and not path.name.endswith(SUFFIX) and path.name != "README.md"
                 and path != CONFIG / "defaults.yaml"]
        self.assertEqual(other, [], f"text files in the package that are neither a *{SUFFIX}, a README nor the configuration")
        self.assertNotRegex((CONFIG / "defaults.yaml").read_text(encoding="utf-8"), r"(?m)^\s*(pieces|prompt\w*):",
                            "the configuration holds no prompt")
        for path in files:
            with self.subTest(file=path.relative_to(PACKAGE_ROOT).as_posix()):
                self.assertTrue(list(path.parent.glob("*.py")), "a prompt file sits in a directory of code")
                readme = path.parent / "README.md"
                if readme.is_file():
                    self.assertIn(path.name, readme.read_text(encoding="utf-8"), "the folder's README names its prompt files")

    def test_a_directory_that_calls_a_model_has_a_prompt_file(self):
        owners = {path.parent for path in prompt_files()}
        for path in _sources():
            if MODEL_CALLS.search(path.read_text(encoding="utf-8")):
                with self.subTest(module=path.relative_to(PACKAGE_ROOT).as_posix()):
                    self.assertIn(path.parent, owners, f"{path.parent.name}/ calls a model and has no *{SUFFIX}")

    def test_a_module_reads_only_the_prompts_of_its_own_directory_and_by_name(self):
        read: set[str] = set()
        for path in _sources():
            if path == LOADER:
                continue
            for line, argument in _reads(path):
                where = f"{path.relative_to(PACKAGE_ROOT).as_posix()}:{line}"
                with self.subTest(read=where):
                    self.assertIsInstance(argument, ast.Constant, 'a prompt is read as prompts("<name>"), by a literal name')
                    owner = (PACKAGE_ROOT / all_prompts()[argument.value].source).parent
                    self.assertEqual(owner, path.parent, f"{where} reads {argument.value!r}, which is {owner.name}/'s: "
                                     "import the text from the module that owns it")
                    read.add(argument.value)
        self.assertEqual(read, set(all_prompts()), "a prompt file no module reads, or a prompt read that has no file")

    def test_only_the_loader_reads_prompt_files(self):
        for path in _sources():
            if path in (LOADER, CONFIG / "loader.py"):
                continue
            source = path.read_text(encoding="utf-8")
            with self.subTest(module=path.relative_to(PACKAGE_ROOT).as_posix()):
                self.assertNotRegex(source, r"(?m)^\s*(import yaml|from yaml\b)", "only the two loaders parse YAML")
                self.assertNotRegex(source, r"\.prompt\.ya?ml[\"']|prompt_files\(|all_prompts\(",
                                    "a prompt file is read through prompts(), not opened")

    def test_a_version_is_spelled_only_in_its_file(self):
        code = {path: path.read_text(encoding="utf-8") for path in _sources()}
        for name, prompt in all_prompts().items():
            with self.subTest(prompt=name):
                spelled = [path.relative_to(PACKAGE_ROOT).as_posix() for path, source in code.items()
                           if re.search(rf"[\"']{re.escape(prompt.version)}[\"']", source)]
                self.assertEqual(spelled, [], f"{prompt.version} is read from {prompt.source}, never retyped")
        versions = [prompt.version for prompt in all_prompts().values()]
        self.assertEqual(len(versions), len(set(versions)), "two prompts cannot share a version: provenance could not tell them apart")

    def test_no_text_is_written_twice(self):
        seen: dict[str, str] = {}
        for name, prompt in all_prompts().items():
            for piece, text in prompt.pieces.items():
                if len(text.split()) <= PROSE:
                    continue        # "unknown", "Title: {{title}}": a label, not a sentence to keep in one place
                with self.subTest(piece=f"{name}.{piece}"):
                    self.assertNotIn(text, seen, f"the same text as {seen.get(text)}: keep it once, in the shared prompt")
                seen[text] = f"{name}.{piece}"

    def test_the_package_ships_the_prompt_files_and_what_reads_them(self):
        project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(f'kherad = ["**/*{SUFFIX}", "infrastructure/config/defaults.yaml"]', project)
        dependencies = project.split("dependencies = [", 1)[1].split("]", 1)[0]
        self.assertIn('"pyyaml"', dependencies, "the package parses YAML at import; it is not a dev dependency")


class NoPromptInCode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sent = _sent()

    def test_no_string_in_the_code_is_part_of_anything_a_model_is_sent(self):
        for path in _sources():
            for line, value in _literals(path):
                text = " ".join(value.split())
                if text in NOT_PROMPT_TEXT or len([word for word in text.split() if re.search("[A-Za-z]", word)]) < PROSE:
                    continue
                with self.subTest(string=f"{path.relative_to(PACKAGE_ROOT).as_posix()}:{line}"):
                    self.assertNotIn(text, self.sent, f"{text[:80]!r} is sent to a model: it belongs in a *{SUFFIX}")

    def test_every_piece_in_every_file_is_sent_by_something(self):
        """So a piece nothing sends cannot sit in a file, and the recorded prompts cover every piece there is."""
        for name, prompt in all_prompts().items():
            for piece, text in prompt.pieces.items():
                with self.subTest(piece=f"{name}.{piece}"):
                    for fragment in PLACEHOLDER.split(text):
                        fragment = " ".join(fragment.split())
                        self.assertIn(fragment, self.sent, f"{prompt.source}: nothing recorded sends {name}.{piece}; "
                                      "remove it, or add the scenario that sends it to tests/support/prompt_capture.py")


class AReviewsOwnWording(unittest.TestCase):
    def test_only_the_five_pieces_may_be_replaced_and_an_empty_one_restores_the_default(self):
        self.assertEqual(normalise_prompt_overrides({"shared.focus_relevance": "  Look  at the outcome. ",
                                                     "fulltext.results_rule": ""}),
                         {"shared.focus_relevance": "Look at the outcome."})
        for bad in ({"screening.judgement_rules": "x"}, {"shared.output_rule": "x"}, ["x"],
                    {"shared.focus_relevance": "x" * 2001}, {"shared.focus_relevance": "{{x}}"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalise_prompt_overrides(bad)
        self.assertEqual(len(EDITABLE_PROMPTS), 5)
        for key in EDITABLE_PROMPTS:
            name, piece = key.split(".")
            self.assertIn(piece, prompts(name).pieces, key)

    def test_a_screener_is_sent_the_reviews_focus_and_its_decision_says_so(self):
        from kherad.agents.screening.evaluator import LLMScreeningEvaluator
        from kherad.infrastructure.llm import LLMSettings, three_settings
        from tests.support.prompt_capture import PARTIAL, RECORD, STATE, Recording
        state = {"review_config": {**STATE["review_config"],
                                   "prompt_overrides": {"shared.focus_relevance": "Look hardest at disease outcomes."}}}
        sent = {}
        for settings in three_settings(LLMSettings(model="m")):
            client = Recording([PARTIAL, PARTIAL])
            decision = LLMScreeningEvaluator(settings, client)(RECORD, state)
            sent[settings.persona] = (client.sent[0]["system"], decision.model_version)
        self.assertIn("Look hardest at disease outcomes.", sent["relevance"][0])
        self.assertRegex(sent["relevance"][1], r"screening-criteria-v\d+\+custom-[0-9a-f]{8}$")
        self.assertNotIn("Look hardest at disease outcomes.", sent["eligibility"][0], "only that screener's focus")
        self.assertNotIn("+custom", sent["eligibility"][1], "a screener sent the default records the default")

    def test_a_full_text_assessor_is_sent_the_reviews_results_rule(self):
        from kherad.agents.fulltext.evaluator import RESULTS_RULE, LLMEligibilityEvaluator
        from kherad.infrastructure.llm import LLMSettings
        from tests.support.prompt_capture import FULLTEXT_PROTOCOL, PAPER, PARTIAL, Recording
        protocol = {**FULLTEXT_PROTOCOL, "prompt_overrides": {"fulltext.results_rule": "An outcome counts when a figure is given."}}
        client = Recording([PARTIAL, PARTIAL])
        decision = LLMEligibilityEvaluator(LLMSettings(model="m"), client)(PAPER, protocol, "r1", "h")
        self.assertIn("An outcome counts when a figure is given.", client.sent[0]["system"])
        self.assertNotIn(RESULTS_RULE, client.sent[0]["system"])
        self.assertIn("+custom-", decision.model_version)

    def test_the_page_lists_the_pieces_and_the_wording_freezes_with_the_criteria(self):
        from tests.support.demo_review import demo_service
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        _, service = demo_service(Path(tmp.name), ["screening", "eligibility", "final"])
        pieces = {p["key"]: p for p in service.prompt_pieces()["pieces"]}
        self.assertEqual(set(pieces), set(EDITABLE_PROMPTS))
        self.assertEqual(pieces["shared.focus_relevance"]["default"], prompts("shared").text("focus_relevance"))
        self.assertIsNone(pieces["shared.focus_relevance"]["current"])
        service.update_configuration({"prompt_overrides": {"shared.focus_relevance": "Our wording."}})
        self.assertEqual({p["key"]: p["current"] for p in service.prompt_pieces()["pieces"]}["shared.focus_relevance"],
                         "Our wording.")
        service.run_phase("criteria")
        with self.assertRaises(RuntimeError) as frozen:
            service.update_configuration({"prompt_overrides": {}})
        self.assertIn("prompt_overrides", str(frozen.exception))
        from kherad.domain.protocol_template import TEMPLATE_FIELDS
        self.assertIn("prompt_overrides", TEMPLATE_FIELDS)


if __name__ == "__main__":
    unittest.main()
