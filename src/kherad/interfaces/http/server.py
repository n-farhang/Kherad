"""The HTTP surface: routes, guards, and static assets.

Every route here is a thin call into :class:`HumanReviewService`. The handler
decides who is asking and in what shape; it never decides what the answer is.
"""
from __future__ import annotations

import base64
import hmac
import json
import logging
import re
import secrets
import ssl
import threading
from collections.abc import Callable
from contextlib import nullcontext
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from kherad.application.service import HumanReviewService
from kherad.infrastructure.accounts import fingerprint
from kherad.infrastructure.config import config, settings
from kherad.interfaces.http import requests
from kherad.interfaces.http.auth import (
    CSRF_HEADERS,
    LOOPBACK_HOSTS,
    SESSION_COOKIE,
    SESSION_IDLE_SECONDS,
    UNAUTHORIZED_PAGE,
    SessionStore,
    cross_site_refusal,
)

logger = logging.getLogger(__name__)
#: Where the workspace listens unless told otherwise, from the configuration.
WORKSPACE = config().runtime.workspace

def default_ui_dir(here: Path | None = None) -> Path | None:
    """Where the presentation layer is, when nobody said.

    The UI is not part of this package's code: it is a separate directory at
    the repository root, served by this layer and imported by nothing. Four
    ways to find it, in order -- an explicit ``ui_dir`` to :func:`create_server`,
    the ``KHERAD_UI_DIR`` environment variable, the checkout's own ``ui/`` when
    running from source, or the copy a wheel carries as ``kherad/ui`` (put
    there by ``setup.py``). None of them means the API is served without a page.
    ``here`` stands in for this file's location, for a test.
    """
    configured = settings().paths.ui_dir
    if configured:
        return configured
    here = here or Path(__file__).resolve()
    for candidate in (here.parents[4] / "ui", here.parents[2] / "ui"):
        if (candidate / "index.html").is_file():
            return candidate
    return None


#: Kept as a name for the two callers that read it; resolved once at import.
UI_DIR = default_ui_dir()

#: /static/js/<name>.js and nothing else. Matched rather than joined: a static
#: handler that accepts a path is the classic way to serve /etc/passwd.
_MODULE_PATH = re.compile(r"/static/js/(?:pages/|components/)?[a-z0-9_-]+\.js")


#: The images the page shows, by exact path: the logo, also the tab icon.
_IMAGES = {"/static/kherad.gif": ("kherad.gif", "image/gif")}


def _read_ui(name: str, ui_dir: Path | None = UI_DIR) -> bytes:
    if ui_dir is None:
        raise FileNotFoundError("no UI directory is configured; set KHERAD_UI_DIR or pass ui_dir")
    return (ui_dir / name).read_bytes()

def static_asset(path: str) -> tuple[str, str] | None:
    """The file and content type a static path serves, or None.

    Names are matched, never joined onto a directory: a static handler that
    accepts a path is the classic way to serve /etc/passwd.
    """
    if path == "/":
        return "index.html", "text/html; charset=utf-8"
    if path == "/password":  # a logged-in reviewer changing their own password
        return "password.html", "text/html; charset=utf-8"
    if path == "/static/styles.css":
        return "styles.css", "text/css; charset=utf-8"
    if _MODULE_PATH.fullmatch(path):
        return path[len("/static/"):], "application/javascript; charset=utf-8"
    return _IMAGES.get(path)


#: What only a reviewer the protocol names may do, where it names any: a
#: human judgment (a gate, a revision, a duplicate, a risk-of-bias framework,
#: a study link), a change to the protocol -- which includes who the reviewers
#: are -- and resetting or re-running a phase, which withdraws its decisions.
#: Screening and eligibility votes check the same rule where they are cast.
#: Anyone logged in may still read, run the agents, search and upload.
REVIEWER_ROUTES = frozenset({
    "/api/gate", "/api/revise", "/api/duplicates", "/api/risk-framework", "/api/study-link",
    "/api/config", "/api/config/version", "/api/protocol/import", "/api/phase/reset", "/api/phase/rerun",
    "/api/extraction-form/propose",
})


def _checked(service: Any, path: str, fn: Callable[[], Any]) -> Callable[[], Any]:
    """``fn``, run for a judgment only once this request's account may make it.
    A service without the check (a test double) is served as it is."""
    require = getattr(service, "require_reviewer", None)
    if require is None or path not in REVIEWER_ROUTES:
        return fn

    def checked() -> Any:
        require()
        return fn()
    return checked


def post_routes(service: Any, payload: dict[str, Any]) -> dict[str, Callable[[], Any]]:
    """What each POST path does, given a validated body.

    A table rather than a chain of branches, and out here rather than inside
    the handler, because it is the list of everything a reviewer can change --
    the most useful twenty lines in the file to be able to read at once.
    """
    routes: dict[str, Callable[[], Any]] = {
        # Validated bodies: the field names are the contract app.js is
        # written against, and a missing record id is a 400 rather than
        # a decision about the record whose key is the empty string.
        "/api/decisions": lambda: service.submit(**requests.RecordDecision(**payload).model_dump()),
        "/api/gate": lambda: service.resolve_gate(**requests.GateResolution(**payload).model_dump()),
        "/api/config/version": lambda: service.new_configuration_version(
            **requests.ConfigurationVersion(**payload).model_dump()),
        "/api/risk-framework": lambda: service.set_risk_framework(
            **requests.RiskFrameworkChange(**payload).model_dump()),
        # The page's Resume: clear the block and start the agents, as Run would.
        "/api/resume": lambda: service.resume(requests.Note(**payload).note, start_run=True),
        "/api/revise": lambda: (lambda r: service.revise(
            r.record_id, r.phase, r.decision, r.reason, r.note))(requests.Revision(**payload)),
        "/api/retrieve": lambda: (lambda r: service.retry_retrieval(r.record_id, r.note))(
            requests.RecordNote(**payload)),
        "/api/duplicates": lambda: (lambda r: service.resolve_duplicate(
            r.record_key, r.resolution, r.note))(requests.DuplicateResolution(**payload)),
        "/api/run": lambda: service.run() if payload.get("wait") else service.start_run(),
        "/api/phase/run": lambda: service.start_phase(requests.PhaseAction(**payload).phase),
        "/api/phase/reset": lambda: (lambda r: service.reset_phase(r.phase, r.note))(
            requests.PhaseAction(**payload)),
        "/api/run/pause": lambda: service.pause_run(requests.Note(**payload).note),
        "/api/run/stop": lambda: service.stop_run(requests.Note(**payload).note),
        "/api/run/resume": lambda: service.resume_run(),
        "/api/phase/pause": lambda: service.pause_phase(requests.PhaseAction(**payload).phase),
        "/api/phase/stop": lambda: service.stop_phase(requests.PhaseAction(**payload).phase),
        "/api/phase/resume": lambda: service.resume_phase(requests.PhaseAction(**payload).phase),
        "/api/phase/rerun": lambda: (lambda r: service.rerun_phase(r.phase, r.note))(
            requests.PhaseAction(**payload)),
        "/api/config": lambda: service.update_configuration(payload),
        "/api/extraction-form/propose": lambda: service.propose_extraction_form(),
        "/api/protocol/import": lambda: service.import_protocol(payload.get("template")),
        "/api/search": lambda: service.search_metadata(payload),
        "/api/import": lambda: service.import_records(payload),
        "/api/hand-search": lambda: service.hand_search(payload),
        "/api/citation-chasing/preview": lambda: service.preview_citations(payload),
        "/api/citation-chasing/import": lambda: service.import_citations(payload),
        "/api/new-search": lambda: service.new_search(payload),
        "/api/study-link": lambda: service.resolve_study_link(
            str(payload.get("report_id", "")), str(payload.get("matched_report", "")),
            str(payload.get("resolution", "")), str(payload.get("note", ""))),
        # The document travels base64 inside the JSON body rather than as a
        # multipart upload: every other route here is JSON, and one binary
        # route would mean a second parser and a second set of guards for
        # the sake of a few percent of size.
        "/api/fulltext": lambda: service.upload_fulltext(
            str(payload.get("record_id", "")),
            base64.b64decode(str(payload.get("content_base64", "")), validate=True),
            filename=payload.get("filename"), content_type=payload.get("content_type"),
            note=str(payload.get("note", "")), matched_by=payload.get("matched_by") or None),
        # A file of any size, in pieces: each chunk is one request, and the
        # upload is finished -- stored, read, rechecked -- once all have come.
        "/api/upload-chunk": lambda: service.receive_chunk(
            str(payload.get("upload_id", "")), int(payload.get("index", -1)),
            base64.b64decode(str(payload.get("content_base64", "")), validate=True)),
        "/api/fulltext-upload": lambda: service.finish_upload(
            str(payload.get("upload_id", "")), filename=str(payload.get("filename", "")),
            content_type=payload.get("content_type"), note=str(payload.get("note", "")),
            record_id=payload.get("record_id") or None),
        "/api/fulltext-add-record": lambda: service.add_upload_as_record(str(payload.get("sha256", ""))),
        # A batch is added against a preview the server holds: the page confirms
        # exactly what the preview listed, and the add refuses anything else.
        "/api/fulltext-add-records/preview": lambda: service.preview_adding_records(),
        "/api/fulltext-add-records": lambda: service.add_previewed_records(payload),
        "/api/fulltext-assign": lambda: service.assign_upload(
            str(payload.get("sha256", "")), str(payload.get("record_id", "")), str(payload.get("note", ""))),
    }
    return {path: _checked(service, path, fn) for path, fn in routes.items()}



def guard(handler: Any, fn: Callable[[], Any]) -> None:
    """Answer with what ``fn`` returns, or with the reason it refused, as JSON."""
    try:
        handler._json(fn())
    except KeyError as exc:
        handler._json({"error": str(exc).strip("'")}, HTTPStatus.NOT_FOUND)
    except PermissionError as exc:
        logger.warning("refused %s %s: %s", handler.command, urlparse(handler.path).path, str(exc)[:300])
        handler._json({"error": str(exc)}, HTTPStatus.FORBIDDEN)
    except (ValueError, RuntimeError, TypeError, json.JSONDecodeError) as exc:
        _refuse(handler, exc)
    except Exception:
        # Anything else is a defect here, not bad input. Log it whole and
        # answer with JSON: an unhandled error would otherwise reach the
        # browser as an HTML traceback the page cannot read.
        logger.exception("unhandled error serving %s", handler.path)
        handler._json({"error": "the server failed to handle this request; see the server log"},
                      HTTPStatus.INTERNAL_SERVER_ERROR)


def _refuse(handler: Any, exc: Exception) -> None:
    """Answer 400 with the reason, and log it.

    Logged because "an action did nothing" is otherwise untraceable: the reason
    reached only the page that asked. The path only, never the query string,
    which can carry the access token.
    """
    logger.warning("refused %s %s: %s", handler.command, urlparse(handler.path).path, str(exc)[:300])
    handler._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

def create_server(target: "HumanReviewService | Any", host: str = WORKSPACE.host, port: int = WORKSPACE.port,
                  token: str | None = None, *, idle_seconds: int = SESSION_IDLE_SECONDS,
                  certfile: str | Path | None = None, keyfile: str | Path | None = None,
                  allow_insecure_remote: bool = False, accounts: Any = None,
                  session_file: str | Path | None = None):
    """Serve the workspace, gated on an access token.

    ``token`` defaults to a freshly generated one, published as
    ``server.auth_token`` and meant to be handed to the reviewer in the launch
    URL. There is deliberately no way to disable the gate: the workspace records
    irreversible decisions in a provenance ledger under one reviewer's name, and
    anything that can reach the port can otherwise make them.

    Give ``certfile``/``keyfile`` to serve over TLS. On loopback plain HTTP is
    fine — nothing leaves the machine — but on any other interface the access
    token and the session cookie would cross a network in clear, and that token
    is the whole of the authorisation. Binding a routable interface without TLS
    is therefore refused rather than warned about; ``allow_insecure_remote``
    exists for the case where something else already terminates TLS in front,
    and means what it says otherwise.
    """
    # One review or many. A registry serves a workspace with a project dashboard;
    # a bare service keeps the single-review form the CLI and the tests use;
    # WorkspaceServer.resolve gives every request one shape either way.
    registry = target if hasattr(target, "service") and hasattr(target, "listing") else None
    single = None if registry is not None else target
    is_loopback = host in LOOPBACK_HOSTS
    use_tls = bool(certfile and keyfile)
    if not is_loopback and not use_tls and not allow_insecure_remote:
        raise ValueError(
            f"refusing to serve on {host} without TLS: the access token and session cookie "
            "would cross the network in clear, and the token is the only credential. "
            "Pass a certificate and key, put a TLS proxy in front and set "
            "allow_insecure_remote, or bind 127.0.0.1.")
    if bool(certfile) != bool(keyfile):
        raise ValueError("TLS needs both a certificate and a key")
    sessions = SessionStore(token or secrets.token_urlsafe(32), idle_seconds=idle_seconds,
                            still_valid=account_checker(accounts), path=session_file)
    server = WorkspaceServer((host, port), WorkspaceHandler)
    server.registry, server.single, server.accounts = registry, single, accounts
    server.workspace_host, server.use_tls = host, use_tls
    if use_tls:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))
        server.socket = context.wrap_socket(server.socket, server_side=True)
    server.auth_token = sessions.token
    server.sessions = sessions
    server.scheme = "https" if use_tls else "http"
    return server


def reject_cross_site(handler: Any, host: str) -> bool:
    """Refuse, and answer, a write that is not this workspace talking to itself.

    A workspace that records irreversible screening decisions is reachable
    from any page the reviewer has open: a cross-site form POST needs no
    preflight and would otherwise be accepted as a decision. Require the JSON
    content type a form cannot send, and refuse a foreign Origin.
    """
    why = cross_site_refusal(handler.headers, host, handler.server.server_address[1])
    if why is not None:
        logger.warning("refused %s %s: %s (%s)", handler.command, handler.path, why,
                       " ".join(f"{h}={handler.headers.get(h, '')!r}" for h in CSRF_HEADERS))
        handler._json({"error": f"cross-origin request refused ({why})"}, HTTPStatus.FORBIDDEN)
        return True
    content_type = (handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if content_type != "application/json":
        handler._json({"error": "requests must be sent as application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        return True
    return False


def read_body(handler: Any, limit: int = 1_000_000) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", "0"))
    if length < 0 or length > limit:
        # Say what the limit was and what arrived: "invalid length" sends
        # someone looking at their file rather than at the ceiling.
        raise ValueError(f"request body is {length} bytes, over the {limit} byte limit for this endpoint")
    if length == 0:
        return {}
    payload = json.loads(handler.rfile.read(length))
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    return payload


def presented_token(authorization: str, params: dict[str, str]) -> str | None:
    """The access token a script sent: a bearer header, or ``?t=``."""
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return params.get("t")


def _cookies(header: str) -> dict[str, str]:
    jar: SimpleCookie = SimpleCookie()
    try:
        jar.load(header)
    except CookieError:
        return {}
    return {key: morsel.value for key, morsel in jar.items()}


def session_cookie(session_id: str, *, secure: bool, clear: bool = False) -> str:
    """The Set-Cookie value for a session; ``clear`` expires it in the browser."""
    cookie: SimpleCookie = SimpleCookie()
    cookie[SESSION_COOKIE] = session_id
    cookie[SESSION_COOKIE]["path"] = "/"
    cookie[SESSION_COOKIE]["httponly"] = True
    cookie[SESSION_COOKIE]["samesite"] = "Strict"
    if clear:
        cookie[SESSION_COOKIE]["max-age"] = 0
    if secure:
        # Only over TLS: on plain-HTTP loopback the flag would stop the
        # cookie being sent at all.
        cookie[SESSION_COOKIE]["secure"] = True
    return cookie[SESSION_COOKIE].OutputString()


def logins_required(accounts: Any) -> bool:
    """Whether the workspace asks for a username and password: once any account exists."""
    return accounts is not None and accounts.exists()


def session_summary(sessions: SessionStore, accounts: Any, session_id: str | None) -> dict[str, Any]:
    """Who this browser is logged in as, for the page's header."""
    username = sessions.account_of(session_id)
    account = accounts.get(username) if accounts is not None and username else None
    return {"logins": logins_required(accounts), "account": account.public() if account else None}


def account_checker(accounts: Any) -> Callable[[tuple[str, str] | None], bool] | None:
    """Whether a session is still good: its account still opens with the
    credential it logged in with, or -- for a session opened with the access
    link -- the workspace still has no accounts. A link session left over from
    before the first account was added could otherwise pick any reviewer's
    name without a password."""
    if accounts is None:
        return None

    def still_valid(entry: tuple[str, str] | None) -> bool:
        if entry is None:
            return not accounts.exists()
        account = accounts.get(entry[0])
        return account is not None and hmac.compare_digest(fingerprint(account.password), entry[1])
    return still_valid


#: scrypt costs 16 MiB a try. Bounding how many run at once bounds what a
#: flood of login attempts can take, and makes the five-try limit hold.
_VERIFYING = threading.BoundedSemaphore(2)


#: The account a page believes it is acting as, sent with every write.
ACCOUNT_HEADER = "X-Kherad-Account"


def account_mismatch(actual: str | None, headers: Any) -> str | None:
    """Why this write must be refused because the page and the browser disagree.

    A browser holds one session cookie for all its tabs. A second reviewer
    logging in on the same browser replaces it, and a tab still showing the
    first reviewer would otherwise record its next vote under the second.
    """
    claimed = (headers.get(ACCOUNT_HEADER) or "").strip()
    if not claimed or claimed == actual:
        return None
    return (f"this page is open as {claimed}, but this browser is now logged in as {actual or 'nobody'}; "
            "reload the page. Nothing was recorded.")


def login(accounts: Any, sessions: SessionStore, read_body: Callable[[], dict[str, Any]],
          *, secure: bool, previous: str | None = None) -> tuple[dict[str, Any], int, str | None]:
    """Check a username and password; on success, a new session for that account.

    It opens a session and nothing else: no run, gate or decision changes. The
    same answer for an unknown user and a wrong password, so the page does not
    say which usernames exist.
    """
    if not logins_required(accounts):
        return {"error": "this workspace has no accounts; open it with its access link"}, HTTPStatus.NOT_FOUND, None
    try:
        payload = read_body()
    except (ValueError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}, HTTPStatus.BAD_REQUEST, None
    username = str(payload.get("username") or "").strip().lower()
    throttle = sessions.throttle
    wait = throttle.attempt(username)
    if wait:
        return {"error": f"too many failed attempts; try again in {int(wait) + 1} seconds"}, \
            HTTPStatus.TOO_MANY_REQUESTS, None
    with _VERIFYING:
        account = accounts.verify(username, str(payload.get("password") or ""))
    if account is None:
        logger.warning("refused login for %r", username[:40])
        return {"error": "wrong username or password"}, HTTPStatus.UNAUTHORIZED, None
    throttle.succeeded(username)
    return _logged_in(account, sessions, previous, secure)


def _logged_in(account: Any, sessions: SessionStore, previous: str | None,
               secure: bool) -> tuple[dict[str, Any], int, str | None]:
    """A new session for ``account``, replacing whoever was logged in on this browser."""
    sessions.close(previous)
    session_id = sessions.open(account.username, fingerprint(account.password))
    return {"account": account.public()}, HTTPStatus.OK, session_cookie(session_id, secure=secure)


def _new_password(payload: dict[str, Any]) -> str:
    password = str(payload.get("password") or "")
    if password != str(payload.get("repeat", password)):
        raise ValueError("the two new passwords differ")
    return password


def redeem_reset(accounts: Any, sessions: SessionStore, read_body: Callable[[], dict[str, Any]],
                 *, secure: bool, previous: str | None = None) -> tuple[dict[str, Any], int, str | None]:
    """Set a new password with a one-time code from ``kherad user reset``, and log in.

    The code is the whole of the authority, as the access link once was: 32
    random bytes, stored only as a hash, spent on use and dead after an hour.
    Every session the account had ends, since its password has changed.
    """
    if not logins_required(accounts):
        return {"error": "this workspace has no accounts"}, HTTPStatus.NOT_FOUND, None
    try:
        payload = read_body()
        account = accounts.redeem_reset(str(payload.get("code") or ""), _new_password(payload))
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        logger.warning("refused password reset: %s", str(exc)[:200])
        return {"error": str(exc).strip("'")}, HTTPStatus.BAD_REQUEST, None
    sessions.close_account(account.username)
    return _logged_in(account, sessions, previous, secure)


def change_password(accounts: Any, sessions: SessionStore, read_body: Callable[[], dict[str, Any]],
                    *, secure: bool, previous: str | None = None) -> tuple[dict[str, Any], int, str | None]:
    """A logged-in reviewer's new password, given their current one.

    Checked like a login -- throttled, at most two at once -- because a browser
    left open is otherwise a way to take the account over. The other sessions
    of the account end; this one is replaced by one on the new password.
    """
    username = sessions.account_of(previous)
    if username is None:
        return {"error": "log in with an account to change its password"}, HTTPStatus.BAD_REQUEST, None
    try:
        payload = read_body()
        password = _new_password(payload)
    except (ValueError, json.JSONDecodeError) as exc:
        return {"error": str(exc)}, HTTPStatus.BAD_REQUEST, None
    wait = sessions.throttle.attempt(username)
    if wait:
        return {"error": f"too many failed attempts; try again in {int(wait) + 1} seconds"}, \
            HTTPStatus.TOO_MANY_REQUESTS, None
    with _VERIFYING:
        if accounts.verify(username, str(payload.get("current") or "")) is None:
            return {"error": "the current password is wrong"}, HTTPStatus.UNAUTHORIZED, None
    sessions.throttle.succeeded(username)
    try:
        account = accounts.set_password(username, password)
    except (ValueError, KeyError) as exc:
        return {"error": str(exc).strip("'")}, HTTPStatus.BAD_REQUEST, None
    sessions.close_account(username)
    return _logged_in(account, sessions, previous, secure)



class WorkspaceServer(ThreadingHTTPServer):
    """The standard threading server, with room for a burst of connections.

    The standard library queues five connections waiting to be accepted. Two
    reviewers working while their pages poll overflow that, and the overflow
    is reset rather than queued: a vote fails with "connection reset by peer"
    and nothing was recorded. 128 is the usual listen backlog.
    """

    request_queue_size = 128

    #: What a request is served from, set by :func:`create_server`: a project
    #: registry or a single review, the accounts and sessions that gate them,
    #: and the host and scheme the cross-site check and the cookies are for.
    registry: Any = None
    single: Any = None
    accounts: Any = None
    sessions: SessionStore
    workspace_host: str
    use_tls: bool = False

    def resolve(self, path: str) -> tuple[Any, str]:
        """(service, path-without-the-project-prefix).

        A project-scoped request names its review in the URL rather than relying
        on a selection held somewhere on the server. Isolation is then a property
        of the address: two browser tabs on two reviews cannot be confused for
        each other, and nothing has to be remembered between requests.
        """
        if path.startswith("/api/r/"):
            rest = path[len("/api/r/"):]
            review_id, _, tail = rest.partition("/")
            if self.registry is None:
                if self.single is None or unquote(review_id) != self.single.review_id:
                    raise KeyError(review_id)
                return self.single, "/api/" + tail
            return self.registry.service(unquote(review_id)), "/api/" + tail
        return self.single, path


class WorkspaceHandler(BaseHTTPRequestHandler):
    """One request to the workspace. What it serves from -- the session store, the
    accounts, the review or registry -- is its server's (:class:`WorkspaceServer`)."""

    # ------------------------------------------------------------- auth
    def _cookies(self) -> dict[str, str]:
        return _cookies(self.headers.get("Cookie", ""))

    def _authenticated(self, params: dict[str, str] | None = None) -> bool:
        if self.server.sessions.touch(self._cookies().get(SESSION_COOKIE)):
            return True
        # A token authenticates scripts too; once there are accounts, only in
        # the header, so a link cannot stand in for a login.
        query = {} if logins_required(self.server.accounts) else params or {}
        return self.server.sessions.matches_token(presented_token(self.headers.get("Authorization", ""), query))

    def _deny(self, path: str) -> None:
        if logins_required(self.server.accounts) and not path.startswith("/api/"):
            self._redirect("/login")
            return
        if path.startswith("/api/"):
            self._json({"error": "authentication required"}, HTTPStatus.UNAUTHORIZED)
            return
        body = UNAUTHORIZED_PAGE.encode()
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _start_session(self) -> None:
        """Trade the token in the URL for a cookie, then drop it from the URL.

        Redirecting is what keeps the token out of the address bar, the
        browser history and any Referer the page later sends.
        """
        self._redirect("/", session_cookie(self.server.sessions.open(), secure=self.server.use_tls))

    def _redirect(self, location: str, cookie: str | None = None) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Length", "0")
        self._security_headers()
        self.end_headers()

    def _security_headers(self) -> None:
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")

    # A workspace that records irreversible screening decisions is reachable
    # from any page the reviewer has open: a cross-site form POST needs no
    # preflight and would otherwise be accepted as a decision. Require the
    # JSON content type a form cannot send, and refuse a foreign Origin.
    def _reject_cross_site(self) -> bool:
        return reject_cross_site(self, self.server.workspace_host)

    def _account(self) -> str | None:
        return self.server.sessions.account_of(self._cookies().get(SESSION_COOKIE))

    def _json(self, payload: Any, status: int = 200, cookie: str | None = None):
        body = json.dumps(payload).encode()
        self.send_response(status)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _static(self, name: str, content_type: str):
        try:
            body = _read_ui(name)
        except OSError:
            self._json({"error": "ui asset missing"}, HTTPStatus.NOT_FOUND)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _acting(self, service: Any):
        """The request served as the reviewer this session chose, if any."""
        session_id = self._cookies().get(SESSION_COOKIE)
        name = self.server.sessions.account_of(session_id) or self.server.sessions.reviewer_of(session_id)
        return service.acting_as(name) if hasattr(service, "acting_as") else nullcontext()

    def _guard(self, fn: Callable[[], Any]) -> None:
        guard(self, fn)

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        params = {key: values[0] for key, values in parse_qs(url.query).items()}
        # The launch URL carries the token; exchange it for a session cookie
        # and redirect so it does not linger anywhere the browser keeps URLs.
        if path == "/" and "t" in params and self.server.sessions.matches_token(params["t"]) and not logins_required(self.server.accounts):
            self._start_session()
            return
        if path in {"/login", "/reset"}:  # the pages that open a session, so need none
            self._static(path[1:] + ".html", "text/html; charset=utf-8")
            return
        if not self._authenticated(params):
            self._deny(path)
            return
        # Project-scoped endpoints carry their review in the path; the
        # dashboard's own do not belong to any review.
        if path == "/api/session":
            self._json(session_summary(self.server.sessions, self.server.accounts, self._cookies().get(SESSION_COOKIE)))
            return
        if path == "/api/reviews/deleted":
            self._json({"deleted": self.server.registry.deleted() if self.server.registry is not None else []})
            return
        if path == "/api/reviews":
            if self.server.registry is None:
                self._json({"reviews": [{"review_id": self.server.single.review_id,
                                         "title": self.server.single.review_id, "status": "unknown",
                                         "archived": False}], "single": True})
            else:
                self._json({"reviews": self.server.registry.listing(
                    include_archived=params.get("archived") == "true"), "single": False})
            return
        try:
            service, path = self.server.resolve(path)
        except KeyError as exc:
            self._json({"error": str(exc.args[0])}, HTTPStatus.NOT_FOUND)
            return
        asset = static_asset(path)
        if asset:
            self._static(*asset)
            return
        if service is None or not path.startswith("/api/"):  # the route table is built from the service
            self._json({"error": "open a review first" if path.startswith("/api/") else "not found"}, 404)
            return
        with self._acting(service):
            self._get_api(service, path, params)

    def _get_api(self, service: Any, path: str, params: dict[str, str]) -> None:
        handler = get_route(service, path, params)
        if handler is None:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self._guard(handler)

    def _body(self, limit: int = 1_000_000) -> dict[str, Any]:
        return read_body(self, limit)

    def do_POST(self):
        path = urlparse(self.path).path
        opens = SESSION_POSTS.get(path)  # the writes that need no session: how one starts
        if opens is not None:
            return None if self._reject_cross_site() else self._json(*opens(
                self.server.accounts, self.server.sessions, self._body, secure=self.server.use_tls, previous=self._cookies().get(SESSION_COOKIE)))
        if not self._authenticated():
            self._deny(path)
            return
        if self._reject_cross_site():
            return
        if path == "/api/logout":
            self.server.sessions.close(self._cookies().get(SESSION_COOKIE))
            self._json({"signed_out": True}, cookie=session_cookie("", secure=self.server.use_tls, clear=True))
            return
        why = account_mismatch(self._account(), self.headers)
        if why:
            return self._json({"error": why}, HTTPStatus.CONFLICT)
        if path == "/api/password":
            return self._json(*change_password(
                self.server.accounts, self.server.sessions, self._body, secure=self.server.use_tls, previous=self._cookies().get(SESSION_COOKIE)))
        try:
            # Match on the endpoint, not the whole path: a project-scoped
            # upload arrives as /api/r/<review-id>/fulltext, so anything that
            # keys off the unprefixed path silently reverts to the small
            # limit and rejects every real document as a malformed request.
            endpoint = path.rsplit("/", 1)[-1]
            payload = self._body(90_000_000 if endpoint in {"import", "fulltext", "upload-chunk"} else 1_000_000)
        except (ValueError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        if path in {"/api/reviews", "/api/reviews/archive", "/api/reviews/delete"} and self.server.registry is not None:
            status, body = _registry_post(self.server.registry, path, payload, self._acting)
            self._json(body, status)
            return
        try:
            service, path = self.server.resolve(path)
        except KeyError as exc:
            self._json({"error": str(exc.args[0])}, HTTPStatus.NOT_FOUND)
            return
        if service is None:
            self._json({"error": "open a review first"}, HTTPStatus.NOT_FOUND)
            return
        if path == "/api/session/reviewer":
            self._guard(lambda: _choose_reviewer(service, self.server.sessions, self._cookies().get(SESSION_COOKIE), payload))
            return
        routes = post_routes(service, payload)
        handler = routes.get(path)
        if handler is None:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        with self._acting(service):
            self._guard(handler)

    def log_message(self, *_):
        return


def get_route(service: Any, path: str, params: dict[str, str]) -> Callable[[], Any] | None:
    """What each GET path reads, or None. A table, for the same reason as post_routes."""
    exact: dict[str, Callable[[], Any]] = {
        "/api/overview": service.overview,
        "/api/queue": lambda: service.queue(params.get("phase")),
        "/api/status": service.status,
        "/api/phases": service.phases,
        "/api/config": service.configuration,
        "/api/protocol/export": service.export_protocol,
        "/api/prompts": lambda: service.prompt_pieces(),
        "/api/prisma": service.prisma,
        "/api/credentials": service.credentials,
        "/api/models": service.model_catalogue,
        "/api/study-links": service.study_links,
        "/api/search-batches": service.search_batches,
        "/api/sources": service.sources,
        "/api/synthesis/tables": service.synthesis_tables,
        "/api/risk-of-bias/tables": service.risk_of_bias_tables,
        "/api/uploads": lambda: service.uploads(params.get("reports_only") == "1"),
        "/api/records": lambda: service.records(params.get("stage"), params.get("decision"), params.get("q")),
        "/api/events": lambda: service.events(int(params.get("limit", 200)), params.get("kind"), params.get("stage")),
    }
    # Reads are open to every account: REVIEWER_ROUTES names writes, and
    # /api/config is both -- reading the protocol, and changing it.
    if path in exact:
        return exact[path]
    prefixed: dict[str, Callable[[str], Any]] = {
        "/api/records/": service.record_detail,
        "/api/provenance/": service.record_detail,
        "/api/document/": service.document,
        "/api/events/": service.event_detail,
    }
    for prefix, fn in prefixed.items():
        if path.startswith(prefix):
            rest = unquote(path[len(prefix):])
            return lambda fn=fn, rest=rest: fn(rest)
    return None


def _registry_post(registry: Any, path: str, payload: dict[str, Any],
                   acting: Callable[[Any], Any] | None = None) -> tuple[HTTPStatus, dict[str, Any]]:
    """The dashboard's own writes: create, archive or delete a review.

    Anyone logged in creates one. Archiving or deleting one is for its named
    reviewers, as editing its protocol is: ``acting`` serves the check as
    this request's account.
    """
    try:
        if path != "/api/reviews" and acting is not None:
            service = registry.service(str(payload.get("review_id", "")))
            with acting(service):
                service.require_reviewer()
        if path == "/api/reviews":
            return HTTPStatus.OK, registry.create(payload.get("protocol") or payload, payload.get("review_id"),
                                                  payload.get("template"))
        if path == "/api/reviews/delete":
            return HTTPStatus.OK, registry.delete(str(payload.get("review_id", "")),
                                                  confirmation=str(payload.get("confirmation", "")),
                                                  note=str(payload.get("note", "")))
        return HTTPStatus.OK, registry.set_archived(str(payload.get("review_id", "")),
                                                    bool(payload.get("archived", True)),
                                                    str(payload.get("note", "")))
    except (ValueError, KeyError, TypeError) as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
    except RuntimeError as exc:
        return HTTPStatus.CONFLICT, {"error": str(exc)}


def _choose_reviewer(service: Any, sessions: SessionStore, session_id: str | None,
                     payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the chosen name against the protocol and remember it on the session.

    Every later request from that browser is served as this reviewer. Only
    where the workspace has no accounts: a logged-in account is who it is.
    """
    account = sessions.account_of(session_id)
    if account:
        raise ValueError(f"you are logged in as {account}; log out to work as someone else")
    chosen = service.set_session_reviewer(payload.get("name", ""))
    sessions.set_reviewer(session_id, chosen["reviewer"])
    return chosen


def workspace_url(server, host: str = WORKSPACE.host) -> str:
    """The launch URL, token included — what the reviewer needs to open."""
    # 0.0.0.0 is a bind address, not somewhere a browser can go.
    reachable = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    scheme = getattr(server, "scheme", "http")
    return f"{scheme}://{reachable}:{server.server_address[1]}/?t={server.auth_token}"


#: The writes that need no session, because they are how one starts: a
#: password, or a one-time reset code. Read by the handler at request time.
SESSION_POSTS: dict[str, Callable[..., tuple[dict[str, Any], int, str | None]]] = {
    "/api/login": login, "/api/reset": redeem_reset}
