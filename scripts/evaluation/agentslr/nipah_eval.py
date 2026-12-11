"""Run the Lassa evaluation's three scripts on the Nipah split of AgentSLR.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/nipah_eval.py dataset fetch
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/nipah_eval.py dataset draw small|full|supplied|supplied-excluded
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/nipah_eval.py run NAME --sample SAMPLE --condition ai|perg|direct [...]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/nipah_eval.py score RUN [RUN ...] [--json FILE]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/nipah_eval.py score-supplied RUN SUPPLIED_RUN [SUPPLIED_RUN ...] [--json FILE]

Nothing is written again for a third pathogen. This is ``marburg_eval.py`` with
the four things it points elsewhere pointed at Nipah: the split, the directory
(data/reference/nipah-v1/), the criteria (examples/nipah_eval_protocol.json)
and the published scores. AgentSLR released no extraction labels for Nipah
either: PERG's extraction was still in progress.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import marburg_eval as base  # noqa: E402

OUT = base.dataset.ROOT / "data" / "reference" / "nipah-v1"
PROTOCOL = base.dataset.ROOT / "examples" / "nipah_eval_protocol.json"
#: What the dataset script is given in place of its Lassa values. No extraction table: the dataset has none.
PLACE: dict[str, Any] = {"SPLIT": "nipah", "OUT": OUT, "SUPPLIED": OUT / "supplied", "EXTRACTIONS": {}}
#: What AgentSLR published for Nipah, as macro F1 (arXiv 2603.22327v2, Tables 13, 14 and 24). gpt-oss-120b,
#: then the best of the five models; Table 24 reports the last two strategies for gpt-oss-120b only.
PUBLISHED = {"screening": {"gpt-oss-120b": 0.70, "best (kimi-k2.5)": 0.72},
             "fulltext_expert_conditioned": {"gpt-oss-120b": 0.90},
             "two_stage": {"gpt-oss-120b": 0.85, "best (gpt-oss-120b)": 0.85},
             "direct_fulltext": {"gpt-oss-120b": 0.79}}


def point_at_nipah() -> None:
    """The Marburg script's four places, set to Nipah's. Call once, in a process of its own."""
    base.OUT, base.PROTOCOL, base.PLACE, base.PUBLISHED = OUT, PROTOCOL, PLACE, PUBLISHED


def main() -> None:
    point_at_nipah()
    base.main()


if __name__ == "__main__":
    main()
