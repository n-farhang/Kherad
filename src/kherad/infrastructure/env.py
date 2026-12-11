"""Local credentials, read from a file the repository never sees.

Publisher APIs, the LLM endpoint and Unpaywall all want a key, and a key typed
into a shell is a key that is lost on the next reboot and pasted into a chat on
the one after. ``.env`` beside the review data is the ordinary answer: it is
gitignored, it is read once at start-up, and nothing in the review ever records
its contents.

Existing environment variables always win. Exporting a key for one command must
keep working, and a file that silently overrode the shell would make that
impossible to reason about.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from kherad.domain.services import RouteAccess
from kherad.infrastructure.config import config, present, settings
from kherad.infrastructure.config.settings import provide

#: What the system will use if it is present, as ``(name, purpose, description)``.
#: Names only: the values live in ``.env`` and are never logged, echoed or
#: written into a review. The list itself is in ``config/defaults.yaml``.
CREDENTIALS: tuple[tuple[str, str, str], ...] = tuple(
    (entry.name, entry.purpose, entry.description) for entry in config().credentials)

DEFAULT_ENV_FILE = config().runtime.paths.env_file


def parse_env(text: str) -> dict[str, str]:
    """``KEY=value`` per line. ``#`` comments, blank lines and quotes are handled."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def load_env(path: str | Path = DEFAULT_ENV_FILE) -> list[str]:
    """Load ``path`` into the environment without overriding what is already set.

    Returns the names it supplied, never the values, so a caller can say what it
    picked up without putting a credential in a log line.
    """
    file = Path(path)
    if not file.is_file():
        return []
    supplied = [key for key, value in parse_env(file.read_text(encoding="utf-8")).items()
                if value and provide(key, value)]
    return sorted(supplied)


def credential_status(names: Iterable[tuple[str, str, str]] = CREDENTIALS) -> list[dict[str, object]]:
    """Which credentials are present. Booleans only: a value never leaves here."""
    return [{"name": name, "purpose": purpose, "description": description, "present": present(name)}
            for name, purpose, description in names]


def retrieval_routes_available() -> dict[str, bool]:
    """The full-text routes that can actually be tried with what is configured.

    The reviewer's own files always; a network route when retrieval over the
    network is allowed and, where the route needs a credential, it is set.
    """
    network = settings().fulltext.network
    return {name.value: route.access is RouteAccess.SUPPLIED
            or bool(network and (present(route.credential) if route.credential else True))
            for name, route in config().fulltext.routes.items()}
