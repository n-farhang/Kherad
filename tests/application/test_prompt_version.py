"""The prompt version an event is stamped with is the one the evaluators send.

The composition once stamped a literal that the prompts had moved past, so every
event named a prompt set no evaluator used any more.
"""
from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import build_review
from kherad.application.composition import build_default_orchestrator
from kherad.infrastructure.llm import PROMPT_VERSION, LLMSettings

REVIEW_ID = "demo-readmission-review"
SRC = Path(__file__).resolve().parents[2] / "src" / "kherad"


class EventPromptVersion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store, _ = build_review(Path(tmp.name))

    def test_a_model_backed_run_stamps_the_shared_prompt_version(self):
        orchestrator = build_default_orchestrator(REVIEW_ID, self.store, llm=LLMSettings(model="m"))
        self.assertFalse(orchestrator.heuristic_evaluators)
        self.assertEqual(orchestrator.prompt_version, PROMPT_VERSION)

    def test_a_heuristic_run_says_so_rather_than_naming_prompts_it_never_sent(self):
        orchestrator = build_default_orchestrator(REVIEW_ID, self.store)
        self.assertTrue(orchestrator.heuristic_evaluators)
        self.assertEqual(orchestrator.prompt_version, "heuristic")

    def test_the_shared_version_is_spelled_in_one_place(self):
        """A second literal is the one that goes stale when the constant is bumped."""
        pattern = re.compile(r"[\"']agentic-prompts-v\d+[\"']")
        spelled = [str(path.relative_to(SRC)) for path in SRC.rglob("*.py") if pattern.search(path.read_text())]
        # The one place is the prompt file the version names (infrastructure/shared.prompt.yaml).
        self.assertEqual(spelled, [])
        self.assertRegex((SRC / "infrastructure" / "shared.prompt.yaml").read_text(), r"(?m)^version: agentic-prompts-v\d+$")


class EveryPromptedJudgementNamesItsPrompt(unittest.TestCase):
    """A prompt's version is worth having only where something records it."""

    def test_a_strategists_proposal_carries_the_prompt_it_was_reasoned_under(self):
        from kherad.agents.search.strategist import SearchStrategyTool
        from kherad.domain.contracts import Action
        from kherad.infrastructure.prompts import prompts
        from tests.support.prompt_capture import QUERIES, SEARCH_STATE, SOURCES, Recording
        action = Action("search_strategy", "search_strategy", {"sources": SOURCES, "queries": QUERIES})
        reasoned = SearchStrategyTool(Recording([{"action": "conclude", "rationale": "r"}]), sources=SOURCES,
                                      model_version="m").execute(SEARCH_STATE, action).result["proposal"]
        self.assertEqual(reasoned["prompt_version"], prompts("search_strategy").version)
        unreasoned = SearchStrategyTool(None, sources=SOURCES).execute(SEARCH_STATE, action).result["proposal"]
        self.assertIsNone(unreasoned["prompt_version"], "no model was asked, so no prompt is named")

    def test_a_planners_verdict_carries_its_prompt(self):
        from kherad.agents.planning.llm_planner import validate_verdict
        from kherad.infrastructure.prompts import prompts
        recorded = validate_verdict({"decision": "flag", "rationale": "r", "concern": "c"}, "m").as_provenance()
        self.assertEqual((recorded["model_version"], recorded["prompt_version"]), ("m", prompts("planner").version))

    def test_a_transcribed_page_says_which_model_read_it_and_with_which_prompt(self):
        import pymupdf

        from kherad.infrastructure.prompts import prompts
        from kherad.infrastructure.vision import VisionReader
        from tests.support.prompt_capture import _VisionChat
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "paper.pdf"
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), "Table 1. Sensitivity 0.81")
            document.save(str(path))
        text = VisionReader(LLMSettings(model="seer", provider="openai"), _VisionChat()).read_pages(path, [0])
        self.assertIn(f"transcribed by a vision model (openai:seer, {prompts('vision').version})", text)

    def test_no_prompt_has_a_version_that_nothing_reads(self):
        """A prompt file's version is read by the code of its own directory, which is what records it."""
        from kherad.infrastructure.prompts import PACKAGE_ROOT, all_prompts
        for name, prompt in all_prompts().items():
            directory = (PACKAGE_ROOT / prompt.source).parent
            read = False
            for module in directory.glob("*.py"):
                source = module.read_text(encoding="utf-8")
                for variable in re.findall(rf'(\w+) = prompts\("{name}"\)', source):
                    read = read or f"{variable}.version" in source
            with self.subTest(prompt=name):
                self.assertTrue(read, f"{prompt.source}: nothing in {directory.name}/ reads its version")


if __name__ == "__main__":
    unittest.main()
