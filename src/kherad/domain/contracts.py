"""What an agent asks for, what a tool answers, and what a person decides.

These three cross every boundary in the system: an agent returns an Action,
a tool returns an Observation, a reviewer's answer arrives as a HumanDecision,
and all three are serialised into the provenance ledger. They are validated
models rather than plain dataclasses because the ledger is the record of what
happened -- a field with the wrong type, or a field nobody meant to set, is
written once and read for the life of the review.

Frozen, and ``extra="forbid"``: an Action or Observation is a statement, not
a scratchpad. A typo in a keyword now fails at the call site rather than
becoming a field the reader never sees. (The dictionaries *inside* them --
``Action.input``, ``Observation.result`` -- are ordinary mutable dicts, which
is what lets the orchestrator stamp a gate id onto an action it is about to
record.)
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import field
from typing import Annotated, Any, Protocol

from pydantic import BeforeValidator, ConfigDict
from pydantic.dataclasses import dataclass

#: Refuse an unexpected keyword rather than silently keeping it.
STRICT = ConfigDict(extra="forbid")


class ToolResult(Mapping[str, Any]):
    """What a tool answers with, and what the ledger stores under ``output_json``.

    One key is a contract: ``state_update``, which the store folds into the
    state document. The rest is the tool's own -- the decision it made, how
    many records it applied, the report it built -- and is deliberately open,
    because a tool's payload is what a person reads out of provenance later
    and closing it would mean editing this file to record anything new.

    A mapping, not a model, for that reason: it is validated where it has a
    contract and lossless where it does not. Read-only, so the answer a tool
    gave cannot be edited after the fact by whoever received it.
    """

    __slots__ = ("_data",)

    _data: dict[str, Any]

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        object.__setattr__(self, "_data", dict(data or {}))

    @classmethod
    def coerce(cls, value: Any) -> "ToolResult":
        return value if isinstance(value, cls) else cls(value)

    @property
    def state_update(self) -> dict[str, Any]:
        """The part the store folds into the state document."""
        return self._data.get("state_update") or {}

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "ToolResult":
        return cls(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"ToolResult({self._data!r})"


#: Accepts the plain dict every tool already returns.
Result = Annotated[ToolResult, BeforeValidator(ToolResult.coerce)]


@dataclass(frozen=True, config=STRICT)
class Action:
    name: str
    tool: str | None = None
    input: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    requires_human: bool = False
    retryable: bool = True


@dataclass(frozen=True, config=ConfigDict(extra="forbid", arbitrary_types_allowed=True))
class Observation:
    success: bool
    result: Result = field(default_factory=ToolResult)
    message: str = ""
    confidence: float | None = None
    uncertainty: str | None = None
    source_references: list[str] = field(default_factory=list)
    retryable: bool = True


class Tool(Protocol):
    name: str

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        ...


class Agent(Protocol):
    name: str

    def choose_action(self, state: dict[str, Any]) -> Action | None:
        ...


@dataclass(frozen=True, config=STRICT)
class HumanDecision:
    """An authoritative reviewer action on a pending checkpoint.

    ``decision`` carries include/exclude/uncertain for evidence gates, a
    framework name for framework selection, or an overall judgment for
    risk-of-bias adjudication.  ``payload`` holds optional structured extras
    (for example per-domain risk-of-bias judgments).
    """

    approved: bool
    reviewer: str
    note: str = ""
    decision: str | None = None
    evidence_reference: str | None = None
    workflow_version: int | None = None
    standardized_reason: str | None = None
    free_text_reason: str | None = None
    #: True when a runner resolved this checkpoint rather than a person. It is
    #: structural, not a note, because everything downstream — the workspace, the
    #: PRISMA disclosure, the completion audit — has to be able to tell an
    #: automated approval from a reviewer's judgment without reading prose.
    automated: bool = False
    payload: dict[str, Any] | None = None
