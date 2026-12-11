"""A human checkpoint is named by its Gate member, never by its spelling.

A gate's name is stored -- as ``pending_gate``, in the review queue and as the
action of its events -- and a dozen tables and branches key on it. Spelled out
at each, a typo was a gate no table knew: a checkpoint with no title, no stage,
no flag set on approval, and nothing to say so.
"""
from __future__ import annotations

import ast
import re
import unittest
from pathlib import Path

from kherad.domain.state.keys import Gate, Phase, evidence_gate

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "kherad"
KEYS = PACKAGE / "domain" / "state" / "keys.py"


class TheNamesAreTheStoredStrings(unittest.TestCase):
    def test_every_member_is_the_string_a_review_on_disk_holds(self) -> None:
        # Changing one of these renames a gate in every review already stored.
        self.assertEqual([gate.value for gate in Gate], [
            "approve_criteria", "search_complete", "search_sufficiency_escalation", "approve_search_revision",
            "evidence_human_review", "screening_complete", "fulltext_extraction_complete",
            "select_risk_framework", "risk_bias_human_review", "risk_of_bias_complete", "synthesis_complete",
            "report_complete", "complete_review", "planner_escalation"])

    def test_an_evidence_decision_is_listed_by_its_collection(self) -> None:
        self.assertEqual(evidence_gate(Phase.SCREENING), "evidence_human_review:screening")
        self.assertEqual(evidence_gate(Phase.ELIGIBILITY), "evidence_human_review:fulltext_eligibility")


class EveryTableIsKeyedByMembers(unittest.TestCase):
    """A table keyed by a spelling can name a gate that does not exist."""

    def assertMembers(self, names, where: str) -> None:
        for name in names:
            with self.subTest(table=where, name=name):
                self.assertIsInstance(name, Gate)

    def test_every_gate_has_a_title_and_nothing_else_does(self) -> None:
        from kherad.domain.derivations.summary import GATE_TITLES
        self.assertEqual(set(GATE_TITLES), set(Gate))
        self.assertMembers(GATE_TITLES, "GATE_TITLES")

    def test_the_tables_name_only_gates(self) -> None:
        from kherad.application.automation import HUMAN_ONLY_GATES
        from kherad.application.orchestrator import HUMAN_STATES
        from kherad.application.policy import APPROVAL_GATES, PHASE_COMPLETION_GATES
        from kherad.application.service import HumanReviewService
        from kherad.domain.derivations.summary import GATE_STAGES
        from kherad.domain.execution import PHASE_GATE
        from kherad.domain.state.policy import GATE_CHECKPOINT
        evidence = {evidence_gate(Phase.SCREENING), evidence_gate(Phase.ELIGIBILITY)}
        self.assertMembers(set(GATE_CHECKPOINT) - evidence, "GATE_CHECKPOINT")
        self.assertMembers(set(HUMAN_STATES) - evidence, "orchestrator.HUMAN_STATES")
        self.assertMembers(GATE_STAGES, "GATE_STAGES")
        self.assertMembers(APPROVAL_GATES, "APPROVAL_GATES")
        self.assertMembers(PHASE_COMPLETION_GATES, "PHASE_COMPLETION_GATES")
        self.assertMembers(HUMAN_ONLY_GATES, "HUMAN_ONLY_GATES")
        self.assertMembers([gate for gate, _ in PHASE_GATE.values()], "PHASE_GATE")
        self.assertMembers([gate for gates in HumanReviewService.GATES_FROM.values() for gate in gates],
                           "GATES_FROM")


class NoBranchOnASpelling(unittest.TestCase):
    def test_code_compares_a_gate_with_its_member_never_its_spelling(self) -> None:
        """``gate == Gate.COMPLETE_REVIEW``, never ``gate == "complete_review"``.

        Comparisons only: the protocol's checkpoint aliases share some of these
        words and are not gates, and ``StateKey.SCREENING_COMPLETE`` is a flag.
        """
        spelled = {gate.value for gate in Gate}
        for path in sorted(PACKAGE.rglob("*.py")):
            if path == KEYS:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Compare):
                    continue
                operands = [node.left, *node.comparators]
                operands += [item for operand in operands if isinstance(operand, (ast.Tuple, ast.List, ast.Set))
                             for item in operand.elts]
                for operand in operands:
                    if isinstance(operand, ast.Constant) and operand.value in spelled:
                        with self.subTest(at=f"{path.relative_to(PACKAGE).as_posix()}:{node.lineno}"):
                            self.fail(f"compared with {operand.value!r}: use Gate.{Gate(operand.value).name}")


class ThePageNamesTheSameGates(unittest.TestCase):
    """The page branches on a gate's name too, and cannot import the enum.

    So ``ui/js/components/cards.js`` keeps one copy, ``GATE``, and every
    comparison reads it. Held equal here, a gate renamed or added on one side
    fails the suite rather than leaving the reviewer a card with no body.
    """

    UI = PACKAGE.parents[1] / "ui" / "js"
    DECLARATION = re.compile(r"const GATE = Object\.freeze\(\{(.*?)\}\);", re.S)

    def test_the_page_s_copy_is_the_enum(self) -> None:
        cards = (self.UI / "components" / "cards.js").read_text(encoding="utf-8")
        declared = self.DECLARATION.search(cards)
        self.assertIsNotNone(declared, "cards.js declares const GATE = Object.freeze({...});")
        self.assertEqual(dict(re.findall(r'(\w+): "([^"]+)"', declared.group(1))),
                         {gate.name: gate.value for gate in Gate})

    def test_no_other_line_of_the_page_spells_a_gate(self) -> None:
        spelled = re.compile(r"""["'`](%s)["'`]""" % "|".join(gate.value for gate in Gate))
        for path in sorted(self.UI.rglob("*.js")):
            source = self.DECLARATION.sub("", path.read_text(encoding="utf-8"))
            for found in spelled.finditer(source):
                with self.subTest(at=f"{path.relative_to(self.UI).as_posix()}: {found.group(1)}"):
                    self.fail(f"spelled {found.group(0)}: use GATE.{Gate(found.group(1)).name} from cards.js")


if __name__ == "__main__":
    unittest.main()
