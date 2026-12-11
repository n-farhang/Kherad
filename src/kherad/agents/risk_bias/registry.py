"""A trial's registry record, for the question only it can answer: was this result planned?

RoB 2's question 5.1 asks whether a result was analysed as a plan finalised
before the data were unblinded said, and 5.2 whether it was picked from several
measurements of the outcome. The report alone cannot show either: it can cite
a registration, but what the registration said is elsewhere. The Cochrane
Handbook (ch. 8) names trial registry records among the sources to read for
exactly this.

ClinicalTrials.gov serves a record's current version, not the one first
registered, so the dates go with it: when it was first posted against when the
trial started (registered prospectively or not), and when it was last updated
against the primary completion date (outcomes may have been edited after the
results were known). The record is third-party text and reaches the model as
untrusted content, as a paper does.

Only ClinicalTrials.gov is read. The other registries a report may cite (ISRCTN,
ANZCTR, ...) are found by ``agents.study`` and left unread here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

import requests

from kherad.agents.study import registrations_in
from kherad.domain.services import ExternalService
from kherad.infrastructure import web
from kherad.infrastructure.config import config

#: The registry this module reads, as ``agents.study`` names it.
CTGOV = "clinicaltrials.gov"
#: How much of the outcome list is given to the model: a vaccine trial can register
#: ninety-five outcome measures, and the domain is about the one being assessed.
MAX_OUTCOMES = 40


@dataclass(frozen=True)
class RegistryRecord:
    """What a registry said a trial would measure, and the dates that say how much that is worth."""

    registration: str
    url: str
    title: str
    first_submitted: str | None
    first_posted: str | None
    start: str | None
    primary_completion: str | None
    last_update: str | None
    results_first_posted: str | None
    primary_outcomes: list[str] = field(default_factory=list)
    secondary_outcomes: list[str] = field(default_factory=list)
    #: Documents posted with the record (a protocol, a statistical analysis plan): named, not read.
    documents: list[str] = field(default_factory=list)
    retrieved: str = ""

    @property
    def prospective(self) -> bool | None:
        """Registered before the trial started, where both dates are known."""
        if not (self.first_posted and self.start):
            return None
        return self.first_posted[:10] <= self.start[:10]

    @property
    def updated_after_completion(self) -> bool | None:
        """Edited after the primary completion date, when the outcomes it lists may no longer be the planned ones."""
        if not (self.last_update and self.primary_completion):
            return None
        return self.last_update[:10] > self.primary_completion[:10]

    def text(self) -> str:
        """The record as the assessor reads it: dates first, then what it said it would measure."""
        lines = [f"Registry record {self.registration} ({self.url}), current version, retrieved {self.retrieved}.",
                 f"Title: {self.title}",
                 f"First submitted: {self.first_submitted or 'not given'}; first posted: "
                 f"{self.first_posted or 'not given'}; study start: {self.start or 'not given'}; primary completion: "
                 f"{self.primary_completion or 'not given'}; last updated: {self.last_update or 'not given'}; "
                 f"results first posted: {self.results_first_posted or 'none'}."]
        for label, outcomes in (("Primary outcome measures", self.primary_outcomes),
                                ("Secondary outcome measures", self.secondary_outcomes)):
            shown = outcomes[:MAX_OUTCOMES]
            lines.append(f"{label} ({len(outcomes)}):" if outcomes else f"{label}: none listed.")
            lines += [f"- {outcome}" for outcome in shown]
            if len(outcomes) > len(shown):
                lines.append(f"- ... and {len(outcomes) - len(shown)} more, not shown")
        if self.documents:
            lines.append("Documents posted with the record, not read here: " + "; ".join(self.documents) + ".")
        return "\n".join(lines)

    def summary(self) -> dict[str, Any]:
        """What the assessment keeps of the record: enough to find it again and to judge its timing."""
        kept = {k: v for k, v in asdict(self).items() if k not in {"primary_outcomes", "secondary_outcomes"}}
        return {**kept, "prospective": self.prospective, "updated_after_completion": self.updated_after_completion,
                "primary_outcome_count": len(self.primary_outcomes),
                "secondary_outcome_count": len(self.secondary_outcomes)}


def ctgov_registration(text: str) -> str | None:
    """The ClinicalTrials.gov number a report prints, where it prints exactly one.

    A report that names two (an extension study, a companion trial) is not
    guessed between: which of them is this trial is a reader's question.
    """
    numbers = sorted(r.split(":", 1)[1] for r in registrations_in(text) if r.startswith(CTGOV + ":"))
    return numbers[0] if len(numbers) == 1 else None


def _outcome(item: dict[str, Any]) -> str:
    measure = str(item.get("measure") or "").strip()
    frame = str(item.get("timeFrame") or "").strip()
    return measure + (f" [time frame: {frame}]" if frame else "")


def record_from(study: dict[str, Any], nct: str, url: str, retrieved: str) -> RegistryRecord:
    """A record from the API's JSON (``protocolSection``, ``documentSection``)."""
    protocol = study.get("protocolSection") or {}
    status = protocol.get("statusModule") or {}
    outcomes = protocol.get("outcomesModule") or {}
    ident = protocol.get("identificationModule") or {}

    def when(key: str) -> str | None:
        value = status.get(key)
        return str((value or {}).get("date")) if isinstance(value, dict) and value.get("date") else (
            str(value) if isinstance(value, str) else None)
    docs = ((study.get("documentSection") or {}).get("largeDocumentModule") or {}).get("largeDocs") or []
    return RegistryRecord(
        registration=nct, url=url, title=str(ident.get("officialTitle") or ident.get("briefTitle") or ""),
        first_submitted=when("studyFirstSubmitDate"), first_posted=when("studyFirstPostDateStruct"),
        start=when("startDateStruct"), primary_completion=when("primaryCompletionDateStruct"),
        last_update=when("lastUpdatePostDateStruct"), results_first_posted=when("resultsFirstPostDateStruct"),
        primary_outcomes=[_outcome(o) for o in outcomes.get("primaryOutcomes") or [] if isinstance(o, dict)],
        secondary_outcomes=[_outcome(o) for o in outcomes.get("secondaryOutcomes") or [] if isinstance(o, dict)],
        documents=[f"{d.get('label') or d.get('typeAbbrev')} ({d.get('date') or 'undated'})"
                   for d in docs if isinstance(d, dict)],
        retrieved=retrieved)


def fetch_ctgov(nct: str, *, session: requests.Session | None = None) -> RegistryRecord | None:
    """The record for ``nct`` from ClinicalTrials.gov, or ``None`` when it cannot be had.

    A record that is not there, a refusal or an outage is ``None``: the
    assessment then reads the report alone, and says so, as it did before.
    """
    url = config().service(ExternalService.CLINICALTRIALS_GOV).endpoint("study", nct=nct)
    try:
        response = (session or web.session()).get(url, timeout=config().http.timeout,
                                                   headers={"Accept": "application/json"})
        if not response.ok:
            return None
        return record_from(response.json(), nct, url, date.today().isoformat())
    except (requests.RequestException, ValueError):
        return None
