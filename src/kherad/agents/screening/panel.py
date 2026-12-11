"""Asking three evaluators at once.

The three assessments of a record are independent by construction: each is
its own model call with its own persona, and none sees another's answer.
Nothing about that requires the calls to happen one after another, and with a
reasoning model that spends two minutes on each, making them wait for each
other triples the time a record takes for no gain in independence.

So they are made concurrently, and the results come back in evaluator order,
as if they had been sequential. A failure in one is returned beside the other
two rather than raised, so the caller decides what a failed panel means: for
the independent round it is a retryable tool failure, for deliberation it is
a screener that held its position.

Whether the calls actually overlap is the model server's business. Ollama
serves one request at a time unless started with ``OLLAMA_NUM_PARALLEL`` of
three or more; without that, three concurrent calls queue and take as long as
three sequential ones.

An external model is another matter. A hosted or gateway model is limited per
model -- the free gateway model this workspace used refused calls with "output
token rate limit exceeded" when one of its answers followed another too soon --
and a refused call is a failed vote. So two panel slots on the same external
model take turns: at most ``KHERAD_EXTERNAL_CONCURRENCY`` calls to one model at
once (one unless set), counted across every panel in the process. Different
models, and the local endpoint, still run together. "Local" is the
deployment's own endpoint (``KHERAD_LLM_BASE_URL``), wherever it points. The
results are the same either way -- no evaluator sees another's answer -- only
the time differs. A turn is waited for no longer than the evaluator's own
timeout, so one hung call cannot hold every other panel indefinitely.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, Callable, ContextManager, Sequence, TypeVar

from kherad.domain.model_slots import LOCAL
from kherad.infrastructure.config import settings as runtime_settings

T = TypeVar("T")

#: One evaluator's outcome: ``(result, None)`` or ``(None, exception)``.
Outcome = tuple[T | None, BaseException | None]


#: One gate per external model (``provider:model``), shared by every panel in the process.
_GATES: dict[str, threading.BoundedSemaphore] = {}
_GATES_LOCK = threading.Lock()


def external_concurrency() -> int:
    """How many calls one external provider gets at once (``KHERAD_EXTERNAL_CONCURRENCY``, one by default)."""
    return runtime_settings().panel.external_concurrency


class _Turn:
    """Hold one of a model's turns, or give up after ``wait`` seconds saying so."""

    def __init__(self, gate: threading.BoundedSemaphore, model: str, wait: float) -> None:
        self.gate, self.model, self.wait = gate, model, wait

    def __enter__(self) -> None:
        if not self.gate.acquire(timeout=self.wait):
            raise TimeoutError(f"waited {self.wait:.0f}s for {self.model}'s turn; another call to it did not finish")

    def __exit__(self, *_: Any) -> None:
        self.gate.release()


def provider_gate(evaluator: Any) -> ContextManager[Any]:
    """What a call by ``evaluator`` waits on: its external model's turn, or nothing for the local endpoint."""
    settings = getattr(evaluator, "settings", None)
    provider = getattr(settings, "provider", None)
    if not provider or provider == LOCAL:
        return nullcontext()
    model = str(getattr(settings, "ref", None) or provider)
    with _GATES_LOCK:
        gate = _GATES.get(model)
        if gate is None:
            gate = _GATES[model] = threading.BoundedSemaphore(external_concurrency())
    return _Turn(gate, model, float(getattr(settings, "timeout", None) or 300))


def ask_all(evaluators: Sequence[Any], call: Callable[[Any, int], T]) -> list[Outcome[T]]:
    """Call ``call(evaluator, position)`` for every evaluator at once.

    Returns one outcome per evaluator, in the order the evaluators were given.
    An exception in one call is captured as that evaluator's outcome and does
    not interrupt the others. A call to an external model waits for that
    model's turn (``provider_gate``); local ones do not.
    """
    def one(position: int, evaluator: Any) -> Outcome[T]:
        try:
            with provider_gate(evaluator):
                return call(evaluator, position), None
        except Exception as exc:  # the caller decides what a failed vote means
            return None, exc

    if not evaluators:
        return []
    with ThreadPoolExecutor(max_workers=len(evaluators), thread_name_prefix="evaluator") as pool:
        return list(pool.map(one, range(len(evaluators)), evaluators))


def first_failure(outcomes: Sequence[Outcome[T]]) -> BaseException | None:
    """The first exception among the outcomes, in evaluator order, or ``None``."""
    return next((exc for _, exc in outcomes if exc is not None), None)


def failed_evaluators(outcomes: Sequence[Outcome[T]], evaluators: Sequence[Any]) -> list[dict[str, Any]]:
    """Which evaluators failed -- slot, model, what went wrong -- so a recovery can aim at one.

    "The evaluator failed" named nothing: not which of the three, not which
    model. A review blocked on one model that kept answering in prose could
    not be told apart from an outage of all of them.
    """
    failed = []
    for position, (_, exc) in enumerate(outcomes):
        if exc is not None:
            settings = getattr(evaluators[position], "settings", None) if position < len(evaluators) else None
            failed.append({"slot": "abc"[position] if position < 3 else str(position),
                           "model": getattr(settings, "ref", None), "error": f"{type(exc).__name__}: {exc}"[:500]})
    return failed


def describe_failures(failed: list[dict[str, Any]], who: str = "assessor") -> str:
    """The failures as a reviewer reads them: ``screener b (model): what went wrong``."""
    return "; ".join(f"{who} {f['slot']} ({f['model'] or 'unknown model'}): {f['error']}" for f in failed)
