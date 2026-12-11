"""A fact, the ledger that holds a report's facts, and how a number is printed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Sequence


def fmt(value: Any) -> str:
    """A number as a results section prints it; anything else as it is."""
    if not isinstance(value, (int, float)):
        return str(value)
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.3g}" if abs(value) < 1 else f"{value:.2f}".rstrip("0").rstrip(".")


def interval(pair: Any) -> str | None:
    """``low to high``, or nothing when the pair is not two numbers."""
    if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(v, (int, float)) for v in pair):
        return f"{fmt(pair[0])} to {fmt(pair[1])}"
    return None


@dataclass(frozen=True)
class Fact:
    """One number of the review: what it is called, what it is, and where it came from."""

    id: str
    value: Any
    text: str
    #: The studies the number rests on, in the order the record lists them. Empty
    #: for a count of the flow, which is about records and not about a study.
    studies: tuple[str, ...] = ()
    #: Where in the review's records it was read, as a path a person can follow.
    source: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "value": self.value, "text": self.text, "studies": list(self.studies),
                "source": self.source}


class Ledger:
    """The facts of one report, by identifier. An identifier is stated once."""

    def __init__(self, facts: Sequence[Fact] = ()) -> None:
        self._facts: dict[str, Fact] = {}
        #: The identifiers a renderer has printed, in the order it first did:
        #: what a paragraph states, as opposed to what it could have.
        self._printed: dict[str, None] = {}
        for fact in facts:
            self.add(fact)

    def add(self, fact: Fact) -> None:
        if fact.id in self._facts:
            raise ValueError(f"the fact {fact.id!r} is stated twice")
        self._facts[fact.id] = fact

    def __contains__(self, fact_id: object) -> bool:
        return fact_id in self._facts

    def __getitem__(self, fact_id: str) -> Fact:
        """A fact taken to be printed. Asking whether one exists (``in``) or for its `value` prints nothing."""
        fact = self._facts[fact_id]
        self._printed[fact_id] = None
        return fact

    def printed(self, stem: str = "") -> list[Fact]:
        """The facts a renderer took or asked the text of, in that order, optionally those under a stem."""
        return [self._facts[fact_id] for fact_id in self._printed if fact_id.startswith(stem)]

    def __iter__(self) -> Iterator[Fact]:
        return iter(self._facts.values())

    def __len__(self) -> int:
        return len(self._facts)

    def text(self, fact_id: str) -> str:
        return self[fact_id].text

    def value(self, fact_id: str) -> Any:
        return self._facts[fact_id].value

    def as_dicts(self) -> list[dict[str, Any]]:
        return [fact.as_dict() for fact in self]

    def extend(self, facts: Iterable[Fact]) -> "Ledger":
        for fact in facts:
            self.add(fact)
        return self

    def under(self, stem: str) -> list[Fact]:
        """The facts whose identifier opens with a stem, in the order they were stated, taken to be printed.

        A renderer asks for these to print each one -- the designs, the exclusion
        reasons -- so they count as printed as much as one asked for by name.
        """
        found = [fact for fact in self if fact.id.startswith(stem)]
        self._printed.update(dict.fromkeys(fact.id for fact in found))
        return found
