"""A supplied full text, and a review run through every phase to use it."""
from __future__ import annotations

from tests.support.demo_review import statuses

PHASES = ("criteria", "search", "deduplication", "ai_screening", "retrieval", "ai_eligibility",
          "extraction", "risk_bias", "synthesis", "prisma")


def run_all(service):
    for _ in range(3):
        for phase in PHASES:
            if statuses(service.phases()).get(phase) != "COMPLETED":
                service.run_phase(phase)


def paper(doi: str, title: str, tag: str) -> bytes:
    return (f"doi: {doi}\n# {title}\n\n" + f"Adults readmitted within 30 days after discharge ({tag}). " * 12
            + "\n\nMethods. Adults readmitted within 30 days were followed. " * 60).encode()
