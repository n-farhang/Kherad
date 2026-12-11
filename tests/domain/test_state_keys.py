"""keys.py has to mirror the code, not merely resemble it.

The constants added in phase 2.1 are a second copy of names the code already
holds -- in ``execution.PHASES``, in ``execution._ALIASES``, in what
``derive_workflow`` emits, and in ``state_json`` itself. A second copy that
can drift from the first is worse than no copy at all, so each of these
asserts the two agree.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from kherad.domain import execution
from kherad.domain.derivations.stages import BUILDERS, STAGES
from kherad.domain.state.keys import CHECKPOINT_ALIASES, RECORD_COLLECTIONS, Phase, StateKey

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "kherad"
DEMO = json.loads((ROOT / "tests" / "golden" / "demo.json").read_text(encoding="utf-8"))


def state_key_constants() -> dict[str, str]:
    return {name: value for name, value in vars(StateKey).items()
            if not name.startswith("_") and isinstance(value, str)}


class PhaseMirrorsExecution(unittest.TestCase):
    def test_every_phase_table_row_belongs_to_exactly_one_phase(self) -> None:
        rows = [row for phase in Phase for row in phase.rows]
        self.assertEqual(sorted(rows), sorted(key for key, _label, _stage in execution.PHASES))
        self.assertEqual(len(rows), len(set(rows)), "a row is claimed by two phases")

    def test_each_row_carries_the_stage_execution_gives_it(self) -> None:
        stage_of_row = {key: stage for key, _label, stage in execution.PHASES}
        for phase in Phase:
            for row in phase.rows:
                with self.subTest(row=row):
                    self.assertEqual(phase.stage, stage_of_row[row])

    def test_the_checkpoints_are_the_ones_gates_map_onto(self) -> None:
        declared = {phase.checkpoint for phase in Phase if phase.checkpoint}
        self.assertTrue(declared <= set(execution.GATE_CHECKPOINT.values()),
                        f"not a checkpoint the code knows: {declared - set(execution.GATE_CHECKPOINT.values())}")

    def test_the_aliases_are_the_code_s_aliases(self) -> None:
        self.assertEqual(CHECKPOINT_ALIASES, execution._ALIASES)


class PhaseMirrorsTheWorkflow(unittest.TestCase):
    """The stage keys and labels a researcher sees come from derive_workflow."""

    def setUp(self) -> None:
        self.stages = {stage["key"]: stage for stage in DEMO["workflow"]["stages"]}

    def test_the_stage_keys_are_the_stages_the_workflow_emits(self) -> None:
        self.assertEqual(sorted(phase.stage for phase in Phase), sorted(self.stages))

    def test_the_labels_are_the_labels_the_workflow_emits(self) -> None:
        for phase in Phase:
            with self.subTest(stage=phase.stage):
                self.assertEqual(phase.label, self.stages[phase.stage]["label"])


class TheRailAgreesWithThePhases(unittest.TestCase):
    """STAGES drives both the UI rail and the order the builders run in."""

    def test_the_rail_is_the_phases_in_order(self) -> None:
        self.assertEqual(list(STAGES), [(phase.stage, phase.label) for phase in Phase])

    def test_every_stage_has_a_builder_and_nothing_else_does(self) -> None:
        self.assertEqual(sorted(BUILDERS), sorted(key for key, _label in STAGES))


class CollectionsAreRealStateKeys(unittest.TestCase):
    def test_the_five_record_collections_are_the_phases_that_have_one(self) -> None:
        self.assertEqual(set(RECORD_COLLECTIONS), {p for p in Phase if p.collection})
        self.assertEqual(len(RECORD_COLLECTIONS), 5)

    def test_every_constant_names_something_the_package_uses(self) -> None:
        """A constant nothing refers to is a typo, not a key.

        Either spelling counts: a key that has been migrated appears as
        ``StateKey.NAME`` or ``Phase.X.collection``, one that has not appears
        as the bare literal. Phase 2.4 adds the complementary guard -- that a
        migrated key does *not* appear as a literal any more.
        """
        sources = "\n".join(p.read_text(encoding="utf-8") for p in PACKAGE.rglob("*.py")
                            if p.name != "keys.py")
        missing = []
        for name, value in state_key_constants().items():
            if f"StateKey.{name}" not in sources and f'"{value}"' not in sources:
                missing.append(f"StateKey.{name} = {value!r}")
        for phase in RECORD_COLLECTIONS:
            if f"Phase.{phase.name}.collection" not in sources and f'"{phase.collection}"' not in sources:
                missing.append(f"Phase.{phase.name}.collection = {phase.collection!r}")
        self.assertEqual(missing, [], "constants no module refers to")


class WhatLeavesTheReviewQueue(unittest.TestCase):
    """A per-record gate that is over and that no runner answered; everything a reader looks for stays."""

    def test_which_items_leave(self):
        from kherad.domain.state.keys import settled_by_a_person
        leaves = [{"gate": gate, "status": status}
                  for gate in ("evidence_human_review", "risk_bias_human_review", "select_risk_framework")
                  for status in ("resolved", "rejected", "withdrawn")]
        stays = [{"gate": "evidence_human_review", "status": "open"},
                 {"gate": "risk_bias_human_review", "status": "resolved", "automated": True},
                 {"gate": "approve_search_revision", "status": "rejected"},
                 {"gate": "screening_complete", "status": "resolved"},
                 {"gate": "screening_complete", "status": "withdrawn"}]
        self.assertTrue(all(settled_by_a_person(item) for item in leaves))
        self.assertFalse(any(settled_by_a_person(item) for item in stays))


if __name__ == "__main__":
    unittest.main()
