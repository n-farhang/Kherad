"""Run the Lassa evaluation's three scripts on the SARS split of AgentSLR.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/sars_eval.py dataset fetch
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/sars_eval.py dataset draw small|full|supplied|supplied-excluded|forwarded
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/sars_eval.py run NAME --sample SAMPLE --condition ai|perg|direct [...]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/sars_eval.py score RUN [RUN ...] [--json FILE]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/sars_eval.py score-supplied RUN SUPPLIED_RUN [SUPPLIED_RUN ...] [--json FILE]

Nothing is written again for a fourth pathogen. This is ``marburg_eval.py`` with
the four things it points elsewhere pointed at SARS: the split, the directory
(data/reference/sars-v1/), the criteria (examples/sars_eval_protocol.json) and
the published scores. Unlike Marburg and Nipah, AgentSLR released extraction
labels for SARS: parameters and transmission models, and no outbreaks, which
PERG's SARS review did not extract.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import marburg_eval as base  # noqa: E402

OUT = base.dataset.ROOT / "data" / "reference" / "sars-v1"
PROTOCOL = base.dataset.ROOT / "examples" / "sars_eval_protocol.json"
#: What the dataset script is given in place of its Lassa values: the two extraction tables the dataset holds for SARS.
PLACE: dict[str, Any] = {"SPLIT": "sars", "OUT": OUT, "SUPPLIED": OUT / "supplied",
                         "EXTRACTIONS": {"parameter": "Parameter Extraction - SARS",
                                         "model": "Transmission Model Extraction - SARS"}}
#: What AgentSLR published for SARS, as macro F1 (arXiv 2603.22327v2, Tables 13, 14 and 24). gpt-oss-120b,
#: then the best of the five models; Table 24 reports the last two strategies for gpt-oss-120b only.
PUBLISHED = {"screening": {"gpt-oss-120b": 0.77, "best (kimi-k2.5)": 0.79},
             "fulltext_expert_conditioned": {"gpt-oss-120b": 0.86},
             "two_stage": {"gpt-oss-120b": 0.76, "best (gpt-oss-120b)": 0.76},
             "direct_fulltext": {"gpt-oss-120b": 0.68}}


def point_at_sars() -> None:
    """The Marburg script's four places, set to SARS's. Call once, in a process of its own."""
    base.OUT, base.PROTOCOL, base.PLACE, base.PUBLISHED = OUT, PROTOCOL, PLACE, PUBLISHED


def main() -> None:
    point_at_sars()
    base.main()


if __name__ == "__main__":
    main()
