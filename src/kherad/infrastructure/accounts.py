"""Who may log in to the workspace: usernames and password hashes, in one file.

Accounts belong to the workspace, not to a review: one person logs in once and
reaches every review that names them. The file is ``<data_dir>/accounts.json``,
readable by its owner only, replaced whole on every write so a crash leaves the
old file or the new one and never half of each.

A password is never stored. What is stored is an scrypt hash with its own
random salt and the cost it was made with, so the cost can be raised later and
old hashes still verify.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from kherad.domain.state import utc_now
from kherad.infrastructure.private_json import read_private_json, write_private_json

ACCOUNTS_FILE = "accounts.json"
#: Low on purpose: the workspace runs on one machine, and securing it is not
#: this project's aim. The login limit still applies.
MIN_PASSWORD_LENGTH = 6
_USERNAME = re.compile(r"[a-z0-9][a-z0-9._-]{1,31}")
#: scrypt cost: 2**14 rounds, 16 MiB of memory, a few tens of milliseconds.
_N, _R, _P = 2 ** 14, 8, 1


def normalise_username(value: object) -> str:
    """A username as stored: lowercase, 2-32 of letters, digits, '.', '-', '_'."""
    name = str(value or "").strip().lower()
    if not _USERNAME.fullmatch(name):
        raise ValueError("a username is 2-32 lowercase letters, digits, '.', '-' or '_', starting with a letter or digit")
    return name


def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"a password needs at least {MIN_PASSWORD_LENGTH} characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P)
    return "$".join(["scrypt", str(_N), str(_R), str(_P),
                     base64.b64encode(salt).decode(), base64.b64encode(digest).decode()])


def check_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest)
        actual = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                                dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def fingerprint(stored_hash: str) -> str:
    """What a session remembers of the password it logged in with.

    Not the hash itself: the sessions file would then be a second copy of
    every password hash. A changed password changes this, which is what ends
    the sessions opened with the old one.
    """
    return hashlib.sha256(stored_hash.encode()).hexdigest()


def _code_hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


#: How long a reset link works.
RESET_SECONDS = 3600


@dataclass(frozen=True)
class Account:
    username: str
    display_name: str
    password: str
    created_at: str
    #: SHA-256 of a one-time reset code, and when it stops working (epoch).
    reset_hash: str | None = None
    reset_expires: float | None = None

    def public(self) -> dict[str, Any]:
        """What may leave the server: never the hash."""
        return {"username": self.username, "display_name": self.display_name}


class AccountStore:
    """The workspace's accounts, read from and written to one JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        # Re-entrant: redeeming a reset code reads, checks and changes the
        # account under one hold, so the code is spent exactly once.
        self._lock = threading.RLock()
        # A wrong password costs a full scrypt; so does an unknown user, against
        # this hash, so the answer time does not say which usernames exist.
        self._decoy = hash_password(secrets.token_urlsafe(16))

    @classmethod
    def for_data_dir(cls, data_dir: str | Path) -> AccountStore:
        return cls(Path(data_dir) / ACCOUNTS_FILE)

    def _read(self) -> dict[str, Account]:
        raw = read_private_json(self.path) or {}
        # Only the fields an Account has: a file written by a version with more
        # (an admin flag, since removed) still loads.
        known = {f.name for f in fields(Account)}
        return {entry["username"]: Account(**{k: v for k, v in entry.items() if k in known})
                for entry in raw.get("accounts", [])}

    def _write(self, accounts: dict[str, Account]) -> None:
        # No file, not an empty one: "is there an accounts file" is what
        # run-workspace.sh asks to decide which link to print.
        write_private_json(self.path, {"accounts": [asdict(a) for a in sorted(
            accounts.values(), key=lambda a: a.username)]} if accounts else None)

    def _change(self, username: str, **fields: Any) -> Account:
        name = normalise_username(username)
        with self._lock:
            accounts = self._read()
            if name not in accounts:
                raise KeyError(f"no account named {name!r}")
            accounts[name] = replace(accounts[name], **fields)
            self._write(accounts)
        return accounts[name]

    def list(self) -> list[Account]:
        return sorted(self._read().values(), key=lambda a: a.username)

    def get(self, username: str) -> Account | None:
        try:
            return self._read().get(normalise_username(username))
        except ValueError:
            return None

    def exists(self) -> bool:
        """Whether any account has been made: the workspace then asks for a login."""
        return bool(self._read())

    def add(self, username: str, password: str, display_name: str = "") -> Account:
        name = normalise_username(username)
        with self._lock:
            accounts = self._read()
            if name in accounts:
                raise ValueError(f"an account named {name!r} already exists")
            account = Account(name, display_name.strip() or name, hash_password(password), utc_now())
            accounts[name] = account
            self._write(accounts)
        return account

    def set_password(self, username: str, password: str) -> Account:
        """A new password; any reset link outstanding stops working with the old one."""
        return self._change(username, password=hash_password(password), reset_hash=None, reset_expires=None)

    def remove(self, username: str) -> None:
        name = normalise_username(username)
        with self._lock:
            accounts = self._read()
            if accounts.pop(name, None) is None:
                raise KeyError(f"no account named {name!r}")
            self._write(accounts)

    def verify(self, username: str, password: str) -> Account | None:
        """The account these credentials open, or None. Same cost whichever part is wrong."""
        account = self.get(username)
        matched = check_password(password, account.password if account else self._decoy)
        return account if account is not None and matched else None

    def issue_reset(self, username: str, seconds: int = RESET_SECONDS) -> str:
        """A one-time code that sets a new password for this account, once, within ``seconds``.

        Only its hash is stored: the code is shown once, to whoever ran the
        command, and is the whole of the authority to reset. Issuing another
        replaces it.
        """
        code = secrets.token_urlsafe(24)
        self._change(username, reset_hash=_code_hash(code), reset_expires=time.time() + seconds)
        return code

    def redeem_reset(self, code: str, password: str) -> Account:
        """Set the password a reset code was issued for, and spend the code."""
        hashed = _code_hash(str(code or ""))
        with self._lock:
            account = next((a for a in self._read().values()
                            if a.reset_hash and hmac.compare_digest(a.reset_hash, hashed)), None)
            if account is None or (account.reset_expires or 0) < time.time():
                raise ValueError("this reset link is not valid: it was used, replaced, or has expired")
            return self.set_password(account.username, password)
