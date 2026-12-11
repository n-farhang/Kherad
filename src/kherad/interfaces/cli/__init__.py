"""The KHERAD command line.

    init   create a persisted review from a JSON protocol
    state  print the persisted state document
    serve  start the review workspace (UI + API) for an existing review
    auto   advance a review unattended, stopping at the reviewer's decisions
    live   run the supervisor: keep advancing the review on its own clock
    recheck-quotes   check stored extraction quotes again under the current rule
    user   add, remove and list the accounts that log in to the workspace
    doctor   say whether the configured models can be reached, and what to install if not

One module per command, and the two things they share here: where a review's
files live, and how the orchestrator that drives it is built.

``serve`` attaches the default orchestrator
(:mod:`kherad.application.composition`) unless ``--factory module:function``
names another builder or ``--no-agent`` is given. LLM evaluators are used when
``KHERAD_LLM_MODEL`` names a model and either ``KHERAD_LLM_BASE_URL`` (a local
endpoint, no key needed) or a provider key is set; otherwise heuristic
placeholder evaluators are used, labelled as such in provenance, and every
command that runs a review says so on start (:func:`warn_if_placeholders`).
"""
from __future__ import annotations

import argparse
import importlib
import logging
import sys
from pathlib import Path

from kherad.application.composition import build_default_orchestrator
from kherad.infrastructure.config import config, settings
from kherad.infrastructure.config.settings import provide
from kherad.infrastructure.env import load_env
from kherad.infrastructure.store import ReviewStateStore


def paths(data_dir: Path, review_id: str) -> tuple[Path, Path]:
    root = data_dir / review_id
    return root, root / "review.sqlite3"


def build_orchestrator(args: argparse.Namespace, store: ReviewStateStore):
    if args.no_agent:
        return None
    if args.factory:
        module_name, separator, function_name = args.factory.partition(":")
        if not separator or not module_name or not function_name:
            raise ValueError("--factory must use module:function syntax")
        factory = getattr(importlib.import_module(module_name), function_name)
        return factory(args.review_id, store)
    return build_default_orchestrator(args.review_id, store)


PLACEHOLDER_WARNING = (
    "WARNING: no language model is configured, so screening, eligibility and extraction run on "
    "rule-based stand-ins (no AI model set up). Their outputs are labelled as stand-ins "
    "and a review cannot be completed on them. Set KHERAD_LLM_MODEL and KHERAD_LLM_BASE_URL "
    "(or a provider key) in .env -- see .env.example -- and start again.")


def warn_if_placeholders(orchestrator: object) -> bool:
    """Say on start, not at sign-off, that no model is doing the judging.

    Without one the review still runs, on regex placeholders, and the only
    refusal comes when it is completed (``domain/audits.py``) -- after a
    reviewer may have worked through every record on them.
    """
    if not getattr(orchestrator, "heuristic_evaluators", False):
        return False
    print(PLACEHOLDER_WARNING, file=sys.stderr, flush=True)
    return True


def main() -> int:
    # Imported here, not at module level: each command module imports paths
    # and build_orchestrator back from this package, which would be circular
    # if this package imported them first.
    from kherad.interfaces.cli.auto import cmd_auto
    from kherad.interfaces.cli.doctor import cmd_doctor
    from kherad.interfaces.cli.init import cmd_init
    from kherad.interfaces.cli.live import cmd_live
    from kherad.interfaces.cli.recheck import cmd_recheck_quotes
    from kherad.interfaces.cli.serve import cmd_serve
    from kherad.interfaces.cli.state import cmd_state
    from kherad.interfaces.cli.user import add_parser as add_user_parser

    # Refusals and failures are the only things this logs, and they are worth
    # a timestamp: they are read long after the request that caused them.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # A title or a status line can hold a character the output's encoding lacks
    # -- a Windows code page, when the output is redirected to a file -- and a
    # command must not die on printing what it did.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="kherad", description="Run an KHERAD research review")
    # Local credentials, before anything asks for one. An exported variable wins.
    load_env()
    # Record which weights a local model name meant (infrastructure/environment.py).
    # Set here, for every real run, and not in library code: the tests compose
    # reviews against a local endpoint address and must not reach what answers there.
    provide("KHERAD_RECORD_MODEL_DIGESTS", "1")
    # Every setting is read once here, so a value that does not fit stops the
    # command with the variable's name, before anything runs on a default.
    data_dir = settings().paths.data_dir
    # KHERAD_DATA_DIR is where the container keeps its reviews (and accounts):
    # `docker compose exec workspace kherad user add ...` must write there.
    parser.add_argument("--data-dir", default=data_dir)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="create a new persisted review")
    init.add_argument("--data-dir", default=argparse.SUPPRESS)
    init.add_argument("--config", required=True)
    init.add_argument("--review-id")
    init.set_defaults(func=cmd_init)
    state = sub.add_parser("state", help="print persisted review state")
    state.add_argument("--data-dir", default=argparse.SUPPRESS)
    state.add_argument("review_id")
    state.set_defaults(func=cmd_state)
    auto = sub.add_parser("auto", help="advance a review unattended from its protocol file")
    auto.add_argument("--data-dir", default=argparse.SUPPRESS)
    auto.add_argument("--config", required=True, help="protocol JSON; creates the review if it does not exist")
    auto.add_argument("--review-id", help="override the review id in the protocol")
    auto.add_argument("--reviewer", default="unattended-runner",
                      help="identity recorded against automatically resolved approval points")
    auto.add_argument("--max-gates", type=int, default=200, help="safety stop on resolved approval points")
    auto.add_argument("--factory", help="Python module:function that builds the orchestrator")
    auto.add_argument("--no-agent", action="store_true", help=argparse.SUPPRESS)
    auto.set_defaults(func=cmd_auto)
    live = sub.add_parser("live", help="keep advancing a review on its own clock")
    live.add_argument("--data-dir", default=argparse.SUPPRESS)
    live.add_argument("review_id")
    live.add_argument("--reviewer", default="unattended-runner",
                      help="identity recorded against automatically resolved approval points")
    live.add_argument("--poll", type=float, default=2.0, help="seconds between looks while it has work")
    live.add_argument("--idle-poll", type=float, default=15.0, help="seconds between looks while waiting on a decision")
    live.add_argument("--factory", help="Python module:function that builds the orchestrator")
    live.add_argument("--no-agent", action="store_true", help=argparse.SUPPRESS)
    live.set_defaults(func=cmd_live)
    recheck = sub.add_parser("recheck-quotes", help="check stored extraction quotes again under the current rule")
    recheck.add_argument("--data-dir", default=argparse.SUPPRESS)
    recheck.add_argument("review_id")
    recheck.add_argument("--dry-run", action="store_true", help="report what would change and record nothing")
    recheck.set_defaults(func=cmd_recheck_quotes)
    serve = sub.add_parser("serve", help="serve the review workspace for an existing review")
    serve.add_argument("--data-dir", default=argparse.SUPPRESS)
    serve.add_argument("review_id")
    serve.add_argument("--reviewer", default="local-reviewer")
    serve.add_argument("--phase", choices=("screening", "eligibility"), default="screening",
                       help="fallback phase when no approval point is open (normally auto-detected)")
    serve.add_argument("--host", default=config().runtime.workspace.host)
    serve.add_argument("--port", type=int, default=config().runtime.workspace.port)
    serve.add_argument("--factory", help="Python module:function that builds the orchestrator")
    serve.add_argument("--no-agent", action="store_true", help="serve the workspace without automatic running")
    serve.add_argument("--token", help="access token to require (default: generate one and print it; "
                                       "KHERAD_TOKEN is used when neither is given)")
    serve.add_argument("--tls-cert", help="PEM certificate; serve over HTTPS (needs --tls-key)")
    serve.add_argument("--tls-key", help="PEM private key for --tls-cert")
    serve.add_argument("--insecure-allow-remote", action="store_true",
                       help="bind a non-loopback interface without TLS. Only when something else "
                            "terminates TLS in front: otherwise the access token crosses the network in clear")
    serve.set_defaults(func=cmd_serve)
    add_user_parser(sub)
    doctor = sub.add_parser("doctor", help="check that the configured models can be reached, and say what is missing")
    doctor.add_argument("--container", action="store_true", help="word the advice for the Docker container")
    doctor.set_defaults(func=cmd_doctor)
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
