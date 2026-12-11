"""The HTTP session every request to an external service is made with.

One place, so every website this package reaches is told the same thing
about who is asking (``http.user_agent`` in the configuration). NCBI,
Crossref and OpenAlex ask a tool to identify itself; a default
``python-requests`` agent is the first to be throttled.
"""
from __future__ import annotations

import requests

from kherad.infrastructure.config import config


def session() -> requests.Session:
    """A new session that names KHERAD in every request it makes."""
    made = requests.Session()
    made.headers.update({"User-Agent": config().http.user_agent})
    return made
