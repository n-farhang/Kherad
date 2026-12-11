"""A supervisor's sign of life, where the workspace server can read it.

``kherad live`` advances a review from its own process. The server beside it
knows only its own run thread, so while the supervisor worked the page said
"Not running" and offered a Run button for the phase it was in the middle of.
What is executing is a fact about a process, not about the review, so it is
not in the state document or the ledger: it is a small file in the review's
directory, rewritten every few seconds and believed only while it is fresh. A
supervisor that is killed outright leaves the file behind, and it goes stale.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kherad.domain.state import utc_now
from kherad.infrastructure.private_json import read_private_json, write_private_json

FILE = "supervisor.json"
#: How often the supervisor rewrites the file, and how old it may be before a
#: reader takes the supervisor for gone: three missed beats and a margin.
BEAT_SECONDS = 5.0
STALE_SECONDS = 20.0


def read(directory: Path, *, now: float | None = None) -> dict[str, Any] | None:
    """The supervisor attached to the review in ``directory``, or None: no file, an unreadable one, a stale one."""
    try:
        beat = read_private_json(Path(directory) / FILE)
        age = (time.time() if now is None else now) - float((beat or {})["beat"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(beat, dict) or age > STALE_SECONDS:
        return None
    return {"working": bool(beat.get("working")), "action": beat.get("action"),
            "reviewer": beat.get("reviewer"), "started_at": beat.get("started_at")}


class Heartbeat:
    """Keeps the file fresh from a thread of its own, since one supervisor step can run for hours."""

    def __init__(self, directory: Path, reviewer: str, *, current_action: Callable[[], str | None] | None = None,
                 interval: float = BEAT_SECONDS) -> None:
        self.path = Path(directory) / FILE
        self.reviewer = reviewer
        self.current_action = current_action or (lambda: None)
        self.interval = interval
        self.working = False
        self.started_at = utc_now()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def write(self) -> None:
        action = self.current_action() if self.working else None
        try:
            write_private_json(self.path, {"beat": time.time(), "working": self.working, "action": action,
                                           "reviewer": self.reviewer, "started_at": self.started_at})
        except OSError:
            pass  # the page loses a label; the review loses nothing

    def set_working(self, working: bool) -> None:
        self.working = working
        self.write()

    def start(self) -> None:
        self.write()

        def beat() -> None:
            while not self._stop.wait(self.interval):
                self.write()
        self._thread = threading.Thread(target=beat, name="supervisor-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self.interval + 1)
        try:
            write_private_json(self.path, None)
        except OSError:
            pass
