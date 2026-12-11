"""Who may act on the review, and the checks that decide it.

Kept apart from the request handler deliberately. Session issue and expiry, the
same-origin test behind CSRF rejection, and the loopback rule that decides
whether a token may travel without TLS are the security surface of the whole
workspace; buried among route dispatch they are read as plumbing.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SESSION_COOKIE = "kherad_session"
SESSION_IDLE_SECONDS = 12 * 3600


class SessionStore:
    """Browser sessions: opened by a login, or by the access link where there are no accounts.

    A session is a random id in an HttpOnly cookie. The store keeps only its
    SHA-256, so the ids are not sitting in memory or on disk in a form that
    could be replayed. Given ``path``, the sessions logged in to an account are
    remembered across a restart in that file (mode 600), so restarting the
    workspace does not log every reviewer out; a session opened with the access
    link is never written down, as the link itself is the way back in.
    """

    #: How stale a session's last-seen time may get on disk before it is
    #: rewritten: every request touches a session, and a file write per poll
    #: is a lot of writing to keep a twelve-hour idle window accurate.
    PERSIST_EVERY = 300.0

    def __init__(self, token: str, *, idle_seconds: int = SESSION_IDLE_SECONDS,
                 still_valid: Callable[[tuple[str, str] | None], bool] | None = None,
                 path: str | Path | None = None) -> None:
        if not token:
            raise ValueError("an access token is required")
        self.token = token
        self.idle_seconds = idle_seconds
        #: Last seen, wall clock, by hashed session id.
        self._sessions: dict[str, float] = {}
        #: The reviewer name a session chose, where the protocol names several
        #: and the workspace has no accounts.
        self._reviewers: dict[str, str] = {}
        #: The account a session logged in as, and a fingerprint of the
        #: credential it logged in with. Who is at the browser, and nothing
        #: more: no run, gate or decision is tied to a session.
        self._accounts: dict[str, tuple[str, str]] = {}
        #: Whether a session's (username, credential) -- None for one opened
        #: with the access token -- is still good. Asked on every request, so
        #: removing an account or changing its password ends the sessions it
        #: had, and adding the first account ends every token session, rather
        #: than leaving them open until they idle out.
        self.still_valid = still_valid
        self.throttle = LoginThrottle()
        self.path = Path(path) if path else None
        self._persisted_at = 0.0
        self._lock = threading.Lock()
        self._load()

    @staticmethod
    def _key(session_id: str) -> str:
        return hashlib.sha256(session_id.encode()).hexdigest()

    def matches_token(self, candidate: str | None) -> bool:
        # Constant time: a length- or prefix-dependent comparison leaks the
        # token one character at a time to anyone who can time the response.
        # As bytes: compare_digest raises on text outside ASCII, so a pasted
        # link with one such character was an unhandled error, not a refusal.
        return bool(candidate) and hmac.compare_digest(candidate.encode(), self.token.encode())

    def open(self, account: str | None = None, credential: str = "") -> str:
        session_id = secrets.token_urlsafe(32)
        key = self._key(session_id)
        with self._lock:
            self._prune()
            self._sessions[key] = time.time()
            if account:
                self._accounts[key] = (account, credential)
            self._save(force=bool(account))
        return session_id

    def account_of(self, session_id: str | None) -> str | None:
        """The account this session logged in as, or None (a token session, or none)."""
        if not session_id:
            return None
        with self._lock:
            entry = self._accounts.get(self._key(session_id))
        return entry[0] if entry else None

    def touch(self, session_id: str | None) -> bool:
        """Whether the session is valid, extending its idle window if so."""
        if not session_id:
            return False
        key = self._key(session_id)
        with self._lock:
            self._prune()
            if key not in self._sessions:
                return False
            self._sessions[key] = time.time()
            account = self._accounts.get(key)
            self._save()
        # Outside the lock: the check reads the account file.
        if self.still_valid is not None and not self.still_valid(account):
            self.close(session_id)
            return False
        return True

    def set_reviewer(self, session_id: str | None, name: str) -> None:
        if session_id and self.touch(session_id):
            with self._lock:
                self._reviewers[self._key(session_id)] = name

    def reviewer_of(self, session_id: str | None) -> str | None:
        if not session_id:
            return None
        with self._lock:
            return self._reviewers.get(self._key(session_id))

    def close(self, session_id: str | None) -> None:
        if not session_id:
            return
        key = self._key(session_id)
        with self._lock:
            self._sessions.pop(key, None)
            self._reviewers.pop(key, None)
            if self._accounts.pop(key, None) is not None:
                self._save(force=True)

    def close_account(self, username: str, keep: str | None = None) -> None:
        """End every session of one account, except ``keep``: after its password changes."""
        kept = self._key(keep) if keep else None
        with self._lock:
            for key in [k for k, (name, _) in self._accounts.items() if name == username and k != kept]:
                self._sessions.pop(key, None)
                self._accounts.pop(key, None)
            self._save(force=True)

    def _prune(self) -> None:
        now = time.time()
        expired = [key for key, last_seen in self._sessions.items() if now - last_seen > self.idle_seconds]
        for key in expired:
            del self._sessions[key]
            self._reviewers.pop(key, None)
            self._accounts.pop(key, None)

    # ------------------------------------------------------------ remembering
    def _load(self) -> None:
        if self.path is None:
            return
        from kherad.infrastructure.private_json import read_private_json
        try:
            stored = read_private_json(self.path) or {}
        except (OSError, ValueError):
            stored = {}  # an unreadable file costs everyone one login, nothing more
        for key, entry in (stored.get("sessions") or {}).items():
            try:
                self._sessions[key] = float(entry["last_seen"])
                self._accounts[key] = (str(entry["account"]), str(entry["credential"]))
            except (KeyError, TypeError, ValueError):
                continue
        self._prune()

    def _save(self, force: bool = False) -> None:
        """Write the account sessions down; called with the lock held."""
        if self.path is None or (not force and time.time() - self._persisted_at < self.PERSIST_EVERY):
            return
        from kherad.infrastructure.private_json import write_private_json
        sessions = {key: {"account": name, "credential": credential, "last_seen": self._sessions[key]}
                    for key, (name, credential) in self._accounts.items() if key in self._sessions}
        write_private_json(self.path, {"sessions": sessions} if sessions else None)
        self._persisted_at = time.time()

    @property
    def active(self) -> int:
        with self._lock:
            self._prune()
            return len(self._sessions)


class LoginThrottle:
    """Slow down guessing: a username with too many recent failures waits.

    Per username rather than per address, because behind a port forward or a
    proxy every browser arrives from the same address. A success clears it.
    """

    def __init__(self, failures: int = 5, window_seconds: float = 300.0, wait_seconds: float = 30.0) -> None:
        self.failures, self.window, self.wait = failures, window_seconds, wait_seconds
        self._recent: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def attempt(self, username: str) -> float:
        """Seconds to wait, or 0 having counted this attempt as a failure.

        Check and count in one hold of the lock: checked and counted apart, two
        attempts in flight at once both pass on the fourth failure and a sixth
        password is tried. A right password clears the count (``succeeded``).
        """
        with self._lock:
            now = time.monotonic()
            recent = [t for t in self._recent.get(username, []) if now - t < self.window]
            # Past the limit, each further try waits out ``wait`` after the last.
            if len(recent) >= self.failures and now < recent[-1] + self.wait:
                self._recent[username] = recent
                return recent[-1] + self.wait - now
            for name in [n for n, times in self._recent.items() if now - times[-1] >= self.window]:
                del self._recent[name]
            self._recent[username] = [*recent, now]
            return 0.0

    def succeeded(self, username: str) -> None:
        with self._lock:
            self._recent.pop(username, None)


def _same_origin(origin: str, host_header: str, host: str, port: int) -> bool:
    """Whether ``origin`` is this server talking to itself.

    The address to compare against is the ``Host`` header -- what the browser
    believes it is talking to -- not the socket this process happens to have
    bound. Behind a port forward or a reverse proxy the two differ, and
    comparing against the bound port refused the workspace's own page: Origin,
    Host and Sec-Fetch-Site all agreed the request was same-origin on 8081
    while the server listened on 8080, and every decision the reviewer tried to
    record came back as cross-origin.

    Origin matching Host is the property that rules out a cross-site post, and
    a browser sets both: a page on another origin cannot forge either. The
    bound port is the fallback for a request that arrived without a usable Host
    header, which is the only case where there is nothing better to check.
    """
    if not origin or origin == "null":
        return False
    parsed = urlparse(origin)
    if parsed.scheme not in {"http", "https"}:
        return False
    expected_hosts = {host, host_header.split(":")[0]} - {""}
    if host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}:
        expected_hosts |= {"127.0.0.1", "localhost", "[::1]"}
    _, _, addressed_port = host_header.rpartition(":")
    expected_port = int(addressed_port) if addressed_port.isdigit() else port
    return (parsed.hostname in expected_hosts
            and (parsed.port or (443 if parsed.scheme == "https" else 80)) == expected_port)


#: What a refusal reports, so the reason is findable rather than guessed at.
CSRF_HEADERS = ("Origin", "Host", "Sec-Fetch-Site", "Referer")


def cross_site_refusal(headers: Any, host: str, port: int) -> str | None:
    """Why this request is not this workspace talking to itself, or None.

    Two signals, and they are not equals. ``Origin`` names an exact origin;
    ``Sec-Fetch-Site`` describes a relationship, and on loopback it describes it
    coarsely -- the site of an IP address ignores the port, so a browser can
    call this workspace ``same-site`` while sending an Origin that is exactly
    this server. Refusing on the coarse signal alone turned the reviewer's own
    decisions away. So Origin decides whenever the browser sends one, and
    Sec-Fetch-Site is what is left to go on when it does not.

    An Origin that fails :func:`_same_origin` is refused whatever the other
    header says, which is what still turns away a post from another port.
    """
    origin = headers.get("Origin", "")
    if origin and not _same_origin(origin, headers.get("Host", ""), host, port):
        return "the Origin header is not this workspace"
    fetch_site = headers.get("Sec-Fetch-Site")
    if fetch_site == "cross-site" or (fetch_site == "same-site" and not origin):
        return f"Sec-Fetch-Site was {fetch_site}"
    return None


UNAUTHORIZED_PAGE = """<!doctype html><meta charset="utf-8">
<title>KHERAD — access token required</title>
<style>body{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
background:#eceff4;color:#101828;margin:0;display:grid;place-items:center;min-height:100vh}
main{background:#fff;border:1px solid #dde3ec;border-radius:10px;padding:1.6rem 1.8rem;max-width:32rem;
box-shadow:0 2px 4px rgba(16,24,40,.05),0 8px 20px -6px rgba(16,24,40,.12)}
h1{font-size:1.05rem;margin:0 0 .6rem}p{margin:0 0 .6rem;color:#55637a}
code{font-family:ui-monospace,Menlo,Consolas,monospace;background:#eef2f7;padding:.1em .35em;border-radius:4px}</style>
<main><h1>This review workspace needs its access token</h1>
<p>Open the full link the <code>serve</code> command printed, including its
<code>?t=&hellip;</code> &mdash; that part is the token. The address on its own will always land
here, so bookmark the link rather than the bare address.</p>
<p>Lost it? Look at the terminal running the workspace, or restart it: it prints the link on
startup. A token given with <code>--token</code> or <code>KHERAD_TOKEN</code> stays the same
across restarts; one generated for you does not.</p></main>"""


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", ""})
