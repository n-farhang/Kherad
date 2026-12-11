"""Start the review workspace: UI and API, for every review in the data directory."""
from __future__ import annotations

import argparse
import errno
import logging
import sys
from pathlib import Path

from kherad.application.composition import public_adapters
from kherad.application.registry import ReviewRegistry
from kherad.infrastructure.accounts import AccountStore
from kherad.infrastructure.config import settings
from kherad.infrastructure.providers import endpoint_states, local_models, local_models_on_cpu
from kherad.interfaces.cli import build_orchestrator, paths, warn_if_placeholders
from kherad.interfaces.http import create_server, workspace_url

logger = logging.getLogger(__name__)


def cmd_serve(args: argparse.Namespace) -> None:
    _, database = paths(Path(args.data_dir), args.review_id)
    if not database.exists():
        raise SystemExit(f"review not found: {database} (run init first)")
    # Serve every review under the data directory, not just the one named. The
    # named review is still where the launch URL points; the others are reachable
    # from the dashboard, each with its own database, agents and provenance.
    accounts = AccountStore.for_data_dir(Path(args.data_dir))
    registry = ReviewRegistry(
        data_dir=Path(args.data_dir), reviewer=args.reviewer, phase=args.phase, accounts=accounts,
        adapters=public_adapters(), model_lister=local_models, endpoint_prober=endpoint_states,
        placement_prober=local_models_on_cpu,
        orchestrator_builder=lambda review_id, store: build_orchestrator(
            argparse.Namespace(**{**vars(args), "review_id": review_id}), store))
    try:
        server = create_server(registry, host=args.host, port=args.port,
                               token=args.token or settings().server.token,
                               certfile=args.tls_cert, keyfile=args.tls_key,
                               allow_insecure_remote=args.insecure_allow_remote, accounts=accounts,
                               # Logins outlive a restart; the file holds hashes only.
                               session_file=Path(args.data_dir) / "sessions.json")
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        # A traceback here reads as a crash; it is another workspace on the
        # same port -- typically ./run-workspace.sh beside a container that
        # shares the host's network.
        sys.exit(f"port {args.port} on {args.host} is already in use: another workspace is probably running "
                 f"there. Stop it (Linux: fuser -k {args.port}/tcp; macOS: lsof -ti tcp:{args.port} | xargs kill; "
                 f"Windows: Ctrl-C in its terminal) "
                 f"or serve this one on another port (--port, or KHERAD_PORT for the container).")
    if accounts.exists():
        # Accounts make the link a login page: each person signs in as themselves.
        login_url = workspace_url(server, args.host).split("?", 1)[0] + "login"
        print(f"KHERAD review workspace: {login_url}", flush=True)
        print(f"  log in with an account ({len(accounts.list())} configured; `kherad user list`). "
              f"The access token still serves scripts, as {args.reviewer!r}", flush=True)
    else:
        # No accounts: the token is the only credential, so the launch URL is the way in.
        print(f"KHERAD review workspace: {workspace_url(server, args.host)}", flush=True)
        print("  this link carries the access token for this session; anyone with it can "
              f"record decisions as {args.reviewer!r}. Add accounts with `kherad user add <name>` "
              "to have each reviewer log in as themselves.", flush=True)
    print(f"reviews available: {', '.join(registry.ids()) or 'none'}", flush=True)
    # Composing the named review now, rather than on the first request, is what
    # lets the start-up banner say whether a model is doing the judging. A
    # review that will not compose is the page's to report, not the banner's.
    # run-workspace.sh waits for the `evaluators:` line to echo both to the
    # terminal, since everything else here goes only to the log.
    try:
        orchestrator = registry.service(args.review_id).orchestrator
    except Exception as error:
        logger.warning("could not compose %s at start-up: %s", args.review_id, error)
    else:
        warn_if_placeholders(orchestrator)
        if orchestrator is not None:
            print(f"evaluators: {getattr(orchestrator, 'model_version', 'unknown')}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
