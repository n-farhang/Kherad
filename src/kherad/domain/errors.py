"""The review's own failure conditions, by name.

Services raised KeyError, ValueError and RuntimeError, and the HTTP layer
mapped those to 404, 400 and 400. It worked, and nothing named the *review's*
conditions -- so a KeyError from a genuine bug was indistinguishable from
"no such record". These subclass the builtins, so every existing handler and
every test that asserts on a status code keeps working, and a reader can now
tell a refusal from a defect.
"""
from __future__ import annotations


class ReviewError(Exception):
    """Base of everything the review refuses to do, as opposed to cannot."""


class NotFound(ReviewError, KeyError):
    """A review, record or event that does not exist."""

    def __str__(self) -> str:  # KeyError quotes its message; a reader does not want that
        return str(self.args[0]) if self.args else ""


class InvalidRequest(ReviewError, ValueError):
    """A request the review understood and refuses on its terms."""


class Busy(ReviewError, RuntimeError):
    """The agents are running, or another operation holds the review."""
