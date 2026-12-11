"""The next records assessed while this one is being written.

Screening is one record per step: the planner names a record, the tool asks its
three screeners, and the step is one provenance event. That stays. What takes
the time is the asking, and a model server with spare slots sits idle while one
record's three calls run. So when ``KHERAD_SCREENING_PARALLEL_RECORDS`` is more
than one, the tool also starts the calls for the records the planner will name
next -- their three screeners, the quote check and, where they disagree, their
round of argument -- and finds the assessment waiting when it is asked for it.

Nothing else moves. Each record is still grounded, summarised and written by its
own step, in the planner's order, so the ledger, the checkpoints and a restart
read exactly as before; answers held here and never used are simply asked for
again. A pause or a stop lets only the record in flight be written, and halts
the rest (``halt``): nothing more is asked ahead, calls not yet sent are
cancelled, and a record asked ahead starts no further round (its argument)
once the model has answered the round it is in. Answers already in wait here
for a resume instead of being recorded.

A model server needs three slots per record: Ollama's ``OLLAMA_NUM_PARALLEL``
at three times this setting, or the calls queue there and nothing is gained.
Calls to an external provider still take that provider's turns (``panel``).
"""
from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from kherad.infrastructure.config import settings as runtime_settings

Record = dict[str, Any]
#: ``ask(key, record, go_on)``: ``go_on()`` turns false when the run is paused or
#: stopped, and work done ahead checks it before each further round of calls.
Ask = Callable[[str, Record, Callable[[], bool]], Any]


class Halted(Exception):
    """Work asked ahead that a pause or a stop told to start nothing more."""


def parallel_records() -> int:
    """How many records' screeners are asked at once (``KHERAD_SCREENING_PARALLEL_RECORDS``, one by default)."""
    return runtime_settings().panel.parallel_records


class Lookahead:
    """Answers asked for ahead of the step that will use them, keyed by record."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        #: record key -> (what the protocol was when it was asked, the answers on their way)
        self._asked: dict[str, tuple[str, Future[Any]]] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._pool_width = 0
        #: Set by a pause or a stop: nothing more is asked ahead, and what was
        #: asked starts no further round of calls. Cleared when a run starts.
        self._halted = threading.Event()

    def halt(self, forget: bool = False) -> None:
        """Start nothing more ahead. What is already with the model finishes; nothing after it starts.

        Calls not yet sent are cancelled. Answers already in are kept for a
        resume unless ``forget`` -- a reset or a new protocol, where they no
        longer describe what will be asked.
        """
        self._halted.set()
        with self._lock:
            for key, (_, future) in list(self._asked.items()):
                if forget or future.cancel():
                    del self._asked[key]

    def resume(self) -> None:
        self._halted.clear()

    def _go_on(self) -> bool:
        return not self._halted.is_set()

    def _ahead(self, ask: Ask, key: str, record: Record) -> Any:
        if self._halted.is_set():
            raise Halted(key)
        return ask(key, record, self._go_on)

    def _executor(self, width: int) -> ThreadPoolExecutor:
        if self._pool is None or self._pool_width != width:
            self._pool, self._pool_width = ThreadPoolExecutor(max_workers=width, thread_name_prefix="lookahead"), width
        return self._pool

    def outcomes(self, key: str, record: Record, protocol: str, ask: Ask,
                 upcoming: Callable[[], list[tuple[str, Record]]]) -> Any:
        """``ask(key, record)``, from the assessment already made where there is one.

        ``protocol`` is a fingerprint of what the screeners are told: answers
        asked under another one are not this record's assessment and are
        dropped. ``upcoming`` lists the records after this one, in the
        planner's order; it is read only when more than one record runs at once.
        """
        width = parallel_records()
        with self._lock:
            mine = self._asked.pop(key, None)
            if width > 1 and not self._halted.is_set():
                ahead = upcoming()[: width - 1]
                wanted = {other for other, _ in ahead}
                # What the planner no longer has next was decided some other way.
                for stale in [other for other in self._asked if other not in wanted]:
                    del self._asked[stale]
                for other, other_record in ahead:
                    held = self._asked.get(other)
                    if held is None or held[0] != protocol:
                        self._asked[other] = (protocol, self._executor(width - 1).submit(self._ahead, ask, other, other_record))
            elif width <= 1:
                self._asked.clear()
        if mine is not None and mine[0] == protocol:
            try:
                return mine[1].result()
            except Exception:  # asked ahead and lost, or halted: ask again, now, where a failure is this step's
                pass
        # The record of this step is finished whatever happens meanwhile: a
        # pause lets the item in flight complete.
        return ask(key, record, lambda: True)
