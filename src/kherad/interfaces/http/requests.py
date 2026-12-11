"""What a request body is allowed to say, and what each field means.

``app.js`` builds these bodies by hand and the server read them with
``str(payload.get("record_id", ""))`` -- twenty-odd coercions that turn a
missing field into an empty string and a wrong type into whatever ``str``
makes of it. A decision submitted with no record id became a decision about
the record whose key is the empty string.

These models are that contract, and they are where the UI's field names are
written down. Unknown fields are ignored rather than refused: the browser may
be a version ahead or behind the server, and a request that carries one extra
key is not a request to reject.

Body *size* limits stay in the transport, deliberately. A validator runs after
the body has been read into memory, and the point of a 1 MB ceiling is not to
read 40 MB first.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: A browser one version out of step should not get a 400.
LENIENT = ConfigDict(extra="ignore")


class Request(BaseModel):
    model_config = LENIENT


class RecordDecision(Request):
    """A reviewer's include/exclude on one record."""

    record_id: str = Field(min_length=1)
    decision: str = Field(min_length=1)
    reason: str | None = None
    note: str = ""
    evidence_reference: str | None = None
    #: A vote on a record the named reviewers disagree on, which then becomes
    #: the decision of record. Ignored where one person decides.
    resolution: bool = False


class Revision(Request):
    """Changing a decision already recorded, which withdraws what stood on it."""

    record_id: str = Field(min_length=1)
    decision: str = Field(min_length=1)
    phase: str = "screening"
    reason: str | None = None
    note: str = ""


class GateResolution(Request):
    """An answer to an open checkpoint."""

    approved: bool = False
    note: str = ""
    decision: str | None = None
    gate_id: str | None = None
    payload: dict[str, Any] | None = None


class PhaseAction(Request):
    """Run, reset, pause, stop, resume or rerun one phase."""

    phase: str = Field(min_length=1)
    note: str = ""


class Note(Request):
    """A control over the run as a whole; the note is why."""

    note: str = ""


class RecordNote(Request):
    """An action on one record, with a reason."""

    record_id: str = Field(min_length=1)
    note: str = ""


class DuplicateResolution(Request):
    """Whether two records are the same paper."""

    record_key: str = Field(min_length=1)
    resolution: str = Field(min_length=1)
    note: str = ""


class RiskFrameworkChange(Request):
    """Re-choose the risk-of-bias framework for one already-assessed report."""

    report_id: str
    framework: str
    note: str = ""


class ConfigurationVersion(Request):
    """Reopen a review under the next protocol version."""

    payload: dict[str, Any] = {}
    note: str = ""
