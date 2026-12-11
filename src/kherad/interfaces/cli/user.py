"""Manage the workspace's accounts: add, change a password, remove, list.

Here and not on a web page: whoever can run this already owns the data
directory, so it grants no authority they did not have.
"""
from __future__ import annotations

import argparse
import getpass
from collections.abc import Callable
from pathlib import Path

from kherad.infrastructure.accounts import AccountStore
from kherad.infrastructure.config import config


def _new_password(ask: Callable[[str], str]) -> str:
    first = ask("Password: ")
    if first != ask("Repeat password: "):
        raise SystemExit("the two passwords differ; nothing changed")
    return first


def cmd_user(args: argparse.Namespace, ask: Callable[[str], str] = getpass.getpass) -> None:
    store = AccountStore.for_data_dir(Path(args.data_dir))
    try:
        if args.action == "list":
            accounts = store.list()
            for account in accounts:
                print(f"{account.username}\t{account.display_name}\t{account.created_at}")
            if not accounts:
                print("no accounts; the workspace opens with its access link")
        elif args.action == "add":
            account = store.add(args.username, _new_password(ask), args.name or "")
            print(f"added {account.username}; the workspace now asks for a login")
        elif args.action == "passwd":
            store.set_password(args.username, _new_password(ask))
            print(f"password changed for {args.username}")
        elif args.action == "remove":
            store.remove(args.username)
            print(f"removed {args.username}")
        elif args.action == "reset":
            code = store.issue_reset(args.username)
            # Shown once, here: only its hash is kept. Whoever has the link can
            # set this account's password within the hour, so hand it over as
            # you would the password itself.
            print(f"{args.url.rstrip('/')}/reset?code={code}")
            print(f"  one-time link for {args.username}, valid for one hour; it sets a new password and logs in")
    except (ValueError, KeyError) as exc:
        raise SystemExit(str(exc).strip("'\"")) from exc


def add_parser(sub: argparse._SubParsersAction) -> None:
    user = sub.add_parser("user", help="manage the accounts that log in to the workspace")
    user.add_argument("--data-dir", default=argparse.SUPPRESS)
    actions = user.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="add an account (asks for its password)")
    add.add_argument("username")
    add.add_argument("--name", help="the name shown on the page and on decisions' display")
    actions.add_parser("passwd", help="change an account's password").add_argument("username")
    actions.add_parser("remove", help="remove an account").add_argument("username")
    actions.add_parser("list", help="list the accounts")
    reset = actions.add_parser("reset", help="print a one-time link that sets a new password (valid one hour)")
    reset.add_argument("username")
    reset.add_argument("--url", default=config().runtime.workspace.url, help="the workspace address the link starts with")
    user.set_defaults(func=cmd_user)
