# Security policy

## Reporting a vulnerability

Please report security problems privately, through GitHub's private
vulnerability reporting: on the repository page, open the **Security** tab and
choose **Report a vulnerability**. Do not open a public issue, pull request or
discussion for a vulnerability until it has been fixed.

A useful report says what an attacker can do, from where (the same machine,
the local network, a retrieved document), the version or commit, and the steps
to reproduce it.

## Supported versions

Fixes are made on `main` and released in the next version. Only the latest
release is supported.

## What the workspace is designed to defend

These are the boundaries the code relies on. A way around any of them is a
vulnerability.

- **The access token.** Without accounts, the workspace link carries a token
  that is its only credential; anyone holding it can record decisions as the
  configured reviewer. `.workspace-token` is created with mode 600 and
  gitignored. With accounts, the token is accepted only in an
  `Authorization` header, for scripts.
- **Reviewer accounts.** Passwords are stored only as salted scrypt hashes in
  `accounts.json` (mode 600). A login answers the same for an unknown user and
  a wrong password, a username with repeated failures waits, and the login
  request passes the same cross-origin check as every other write. An account
  records judgments (votes, gates, revisions, protocol and reviewer changes,
  phase resets) only on a review whose protocol names it, or names nobody.
  Removing an account or changing its password ends its sessions; adding the
  first account ends every session opened with the access link. Remembered
  logins (`sessions.json`, mode 600) hold SHA-256 hashes of the session ids and
  of the password hash, so the file cannot be replayed as a cookie. A reset code
  is stored as a hash, works once and expires in an hour. A write from a
  page open as one account is refused once the browser is logged in as another.
- **Loopback by default.** The server binds `127.0.0.1` and refuses to serve any
  other interface without TLS, unless `--insecure-allow-remote` says something
  else in front terminates it. Requests from another origin are refused.
- **Credentials stay local.** API keys are read from `.env` or the environment,
  reported only as present or absent, and never written into a review, its
  ledger, the log, or an HTTP response.
- **Retrieved documents are untrusted.** Titles, abstracts and full texts are
  third-party content. They reach a model inside a delimited block with an
  instruction to ignore directives in it, and every evidence quote a model
  returns is checked against the source before it is kept. A document that
  steers a decision or smuggles a quote past that check is in scope.
- **Static files.** The server serves the UI's own modules by exact name only,
  and never joins a request path onto the filesystem.
- **Publisher access controls.** A 401 or 403 from a publisher ends that route
  and is never retried or worked around.
- **Nothing leaves the machine by default.** Full-text downloading is off
  until the person running the review sets `KHERAD_FULLTEXT_NETWORK=1` or gives
  an Unpaywall contact address (`UNPAYWALL_EMAIL`), and OCR by a third party is
  off until `KHERAD_OCR` names one.

## Out of scope

- Someone holding a reset link before it is used or expires: it is a password
  until then. `kherad user reset` shows it once, to whoever ran the command.
- The access token deciding as the server's `--reviewer`. It is the
  credential for scripts and is not bound to an account; whoever holds it can
  act as that reviewer on any review, including one whose protocol names
  other people. Keep `.workspace-token` as private as a password.
- Someone who can reach the login page making a username wait, by failing five
  times. The wait is per username, because behind a port forward or a proxy
  every browser arrives from one address.
- Anything that needs the access token, the `.env` file or a shell on the
  machine already.
- Running with `--insecure-allow-remote` and nothing terminating TLS in front.
- What a model provider or gateway you configure does with the text you send
  it -- retention, logging, or training on it, which free models in particular
  may do. That is the choice of whoever runs the review; see
  [DISCLAIMER.md](DISCLAIMER.md). Choosing a local model keeps review
  documents on the machine.
