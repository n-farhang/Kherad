"""Workspace accounts: usernames and password hashes in one file."""
from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path

from kherad.infrastructure.accounts import AccountStore, check_password, hash_password, normalise_username


class Passwords(unittest.TestCase):
    def test_a_hash_verifies_its_password_and_nothing_else(self):
        stored = hash_password("correct horse battery")
        self.assertTrue(check_password("correct horse battery", stored))
        self.assertFalse(check_password("correct horse batterY", stored))
        self.assertNotIn("correct horse", stored)

    def test_two_hashes_of_one_password_differ(self):
        self.assertNotEqual(hash_password("same password!"), hash_password("same password!"))

    def test_a_short_password_is_refused(self):
        with self.assertRaises(ValueError):
            hash_password("short")

    def test_a_malformed_hash_never_verifies(self):
        for stored in ("", "plain", "md5$1$2$3$4$5", "scrypt$x$8$1$AAAA$AAAA"):
            self.assertFalse(check_password("anything at all", stored))


class Usernames(unittest.TestCase):
    def test_usernames_are_lowercased_and_restricted(self):
        self.assertEqual(normalise_username("  Ada.L "), "ada.l")
        for bad in ("", "a", "-ada", "ada lovelace", "ada/x", "x" * 33, None):
            with self.assertRaises(ValueError):
                normalise_username(bad)


class Store(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.store = AccountStore.for_data_dir(tmp.name)

    def test_no_file_means_no_accounts(self):
        self.assertFalse(self.store.exists()); self.assertEqual(self.store.list(), [])

    def test_add_then_verify(self):
        self.store.add("Ada", "analytical engine", "Ada Lovelace")
        self.assertTrue(self.store.exists())
        account = self.store.verify("ada", "analytical engine")
        self.assertEqual(account.public(), {"username": "ada", "display_name": "Ada Lovelace"})
        self.assertIsNone(self.store.verify("ada", "difference engine"))
        self.assertIsNone(self.store.verify("grace", "analytical engine"))
        self.assertIsNone(self.store.verify("not a name", "analytical engine"))

    def test_the_file_is_owner_only_and_holds_no_password(self):
        self.store.add("ada", "analytical engine")
        self.assertEqual(stat.S_IMODE(self.store.path.stat().st_mode), 0o600)
        self.assertNotIn("analytical", self.store.path.read_text())
        self.assertEqual(json.loads(self.store.path.read_text())["accounts"][0]["username"], "ada")
        self.assertEqual([p.name for p in self.store.path.parent.iterdir()], ["accounts.json"], "no temp file left")

    def test_a_username_is_taken_once(self):
        self.store.add("ada", "analytical engine")
        with self.assertRaises(ValueError):
            self.store.add("ADA", "another password")

    def test_change_password_and_remove(self):
        self.store.add("ada", "analytical engine")
        self.store.set_password("ada", "difference engine")
        self.assertIsNone(self.store.verify("ada", "analytical engine"))
        self.assertIsNotNone(self.store.verify("ada", "difference engine"))
        self.store.remove("ada")
        self.assertFalse(self.store.exists())
        with self.assertRaises(KeyError):
            self.store.remove("ada")
        with self.assertRaises(KeyError):
            self.store.set_password("ada", "difference engine")

    def test_removing_the_last_account_removes_the_file(self):
        self.store.add("ada", "analytical engine")
        self.store.remove("ada")
        self.assertFalse(self.store.path.exists(), "run-workspace.sh reads the file's presence as 'logins on'")

    def test_a_file_with_fields_since_removed_still_loads(self):
        self.store.add("ada", "analytical engine")
        raw = json.loads(self.store.path.read_text()); raw["accounts"][0]["admin"] = True
        self.store.path.write_text(json.dumps(raw))
        self.assertIsNotNone(self.store.verify("ada", "analytical engine"))

    def test_a_second_store_on_the_same_file_sees_the_same_accounts(self):
        self.store.add("ada", "analytical engine")
        self.assertIsNotNone(AccountStore(Path(self.store.path)).verify("ada", "analytical engine"))


class Command(unittest.TestCase):
    """``kherad user``, with the password prompt injected."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.data_dir = tmp.name

    def run_user(self, action, username=None, answers=(), name=None):
        import argparse
        import contextlib
        import io

        from kherad.interfaces.cli.user import cmd_user
        replies = iter(answers)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_user(argparse.Namespace(data_dir=self.data_dir, action=action, username=username, name=name),
                     ask=lambda _prompt: next(replies))
        return out.getvalue()

    def test_add_list_passwd_remove(self):
        self.assertIn("no accounts", self.run_user("list"))
        self.run_user("add", "ada", ["analytical engine"] * 2, name="Ada Lovelace")
        self.assertIn("ada\tAda Lovelace", self.run_user("list"))
        self.run_user("passwd", "ada", ["difference engine"] * 2)
        self.assertIsNotNone(AccountStore.for_data_dir(self.data_dir).verify("ada", "difference engine"))
        self.run_user("remove", "ada")
        self.assertFalse(AccountStore.for_data_dir(self.data_dir).exists())

    def test_mistyped_repeat_and_bad_input_change_nothing(self):
        with self.assertRaises(SystemExit):
            self.run_user("add", "ada", ["analytical engine", "analytical engin"])
        with self.assertRaises(SystemExit):
            self.run_user("add", "ada", ["short", "short"])
        with self.assertRaises(SystemExit):
            self.run_user("remove", "grace")
        self.assertFalse(AccountStore.for_data_dir(self.data_dir).exists())


class _NoRedirect(__import__("urllib.request").request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class HttpCase(unittest.TestCase):
    """A served demo review with an empty account store beside it."""

    def setUp(self):
        import threading

        from examples.research_demo_review import build_review
        from kherad.application import HumanReviewService
        from kherad.interfaces.http import create_server
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, _ = build_review(Path(tmp.name))
        self.service = HumanReviewService(store, "demo-readmission-review", "token-runner")
        self.accounts = AccountStore.for_data_dir(Path(tmp.name) / "data")
        self.server = create_server(self.service, port=0, accounts=self.accounts)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def request(self, path, body=None, cookie=None, headers=None):
        import urllib.request
        from urllib.error import HTTPError
        headers = dict(headers or {})
        if cookie:
            headers["Cookie"] = cookie
        data = None
        if body is not None:
            data = json.dumps(body).encode(); headers["Content-Type"] = "application/json"
        request = urllib.request.Request(f"http://127.0.0.1:{self.server.server_address[1]}{path}",
                                         data=data, headers=headers)
        try:
            with urllib.request.build_opener(_NoRedirect()).open(request) as response:
                return response.status, response.read(), response.headers
        except HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def log_in(self, username, password):
        status, body, headers = self.request("/api/login", {"username": username, "password": password})
        cookie = (headers.get("Set-Cookie") or "").split(";")[0] or None
        return status, json.loads(body), cookie


class ServerTakesABurst(HttpCase):
    def test_twenty_simultaneous_writes_are_all_answered_none_reset(self):
        """The standard library queues five waiting connections and resets the
        rest; two reviewers voting while their pages poll overflowed it."""
        import threading
        self.assertGreaterEqual(self.server.request_queue_size, 64)
        self.accounts.add("ada", "analytical engine")
        _, _, cookie = self.log_in("ada", "analytical engine")
        answers = []

        def write():
            try:
                answers.append(self.request("/api/run/pause", {"note": "burst"}, cookie=cookie)[0])
            except OSError as exc:
                answers.append(type(exc).__name__)
        threads = [threading.Thread(target=write) for _ in range(20)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual([a for a in answers if not isinstance(a, int)], [])


class LoginOverHttp(HttpCase):
    """Password login once accounts exist; the token link as before until then."""

    def test_without_accounts_the_token_link_still_opens_the_page(self):
        token = self.server.auth_token
        status, _, headers = self.request(f"/?t={token}")
        self.assertEqual((status, headers["Location"]), (302, "/"))
        self.assertEqual(self.log_in("ada", "analytical engine")[0], 404)

    def test_with_accounts_the_page_asks_for_a_login_and_the_link_no_longer_opens_it(self):
        self.accounts.add("ada", "analytical engine")
        status, _, headers = self.request("/")
        self.assertEqual((status, headers["Location"]), (302, "/login"))
        status, _, headers = self.request(f"/?t={self.server.auth_token}")
        self.assertEqual((status, headers["Location"]), (302, "/login"), "no session from the link")
        status, body, _ = self.request("/login")
        self.assertEqual(status, 200); self.assertIn(b"/api/login", body)
        status, _, _ = self.request("/api/overview", headers={"Authorization": f"Bearer {self.server.auth_token}"})
        self.assertEqual(status, 200, "the token still serves scripts")

    def test_a_wrong_password_and_an_unknown_user_get_the_same_answer(self):
        self.accounts.add("ada", "analytical engine")
        wrong = self.log_in("ada", "difference engine")
        unknown = self.log_in("grace", "analytical engine")
        self.assertEqual(wrong[:2], (401, {"error": "wrong username or password"}))
        self.assertEqual(unknown[:2], wrong[:2])
        self.assertIsNone(wrong[2])

    def test_log_in_see_who_you_are_and_log_out(self):
        self.accounts.add("ada", "analytical engine", "Ada Lovelace")
        status, body, cookie = self.log_in("ADA", "analytical engine")
        self.assertEqual(status, 200); self.assertEqual(body["account"]["username"], "ada")
        status, body, _ = self.request("/api/session", cookie=cookie)
        self.assertEqual(json.loads(body), {"logins": True, "account": {
            "username": "ada", "display_name": "Ada Lovelace"}})
        self.assertEqual(self.request("/api/overview", cookie=cookie)[0], 200)
        status, _, headers = self.request("/api/logout", {}, cookie=cookie)
        self.assertEqual(status, 200); self.assertIn("Max-Age=0", headers["Set-Cookie"])
        self.assertEqual(self.request("/api/overview", cookie=cookie)[0], 401)

    def test_two_accounts_are_logged_in_at_once_as_themselves(self):
        self.accounts.add("ada", "analytical engine"); self.accounts.add("grace", "compiler first")
        _, _, ada = self.log_in("ada", "analytical engine")
        _, _, grace = self.log_in("grace", "compiler first")
        self.assertNotEqual(ada, grace)
        who = lambda cookie: json.loads(self.request("/api/session", cookie=cookie)[1])["account"]["username"]
        self.assertEqual((who(ada), who(grace)), ("ada", "grace"))
        self.request("/api/logout", {}, cookie=ada)
        self.assertEqual(who(grace), "grace", "one logging out leaves the other logged in")

    def test_repeated_failures_make_the_username_wait(self):
        self.accounts.add("ada", "analytical engine")
        for _ in range(5):
            self.log_in("ada", "wrong password")
        self.assertEqual(self.log_in("ada", "analytical engine")[0], 429)
        self.assertEqual(self.log_in("grace", "anything at all")[0], 401, "only that username waits")

    def test_a_cross_site_login_is_refused(self):
        self.accounts.add("ada", "analytical engine")
        status, _, _ = self.request("/api/login", {"username": "ada", "password": "analytical engine"},
                                    headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)


class IdentityReachesTheReviewAndNothingElse(HttpCase):
    """The account is who the review's requests act as; it never owns a run."""

    def test_a_logged_in_request_acts_as_its_account(self):
        self.accounts.add("ada", "analytical engine")
        _, _, cookie = self.log_in("ada", "analytical engine")
        overview = json.loads(self.request("/api/overview", cookie=cookie)[1])
        self.assertEqual(overview["reviewer"], "ada")
        self.assertTrue(overview["reviewer_chosen"])
        bearer = json.loads(self.request("/api/overview", headers={
            "Authorization": f"Bearer {self.server.auth_token}"})[1])
        self.assertEqual(bearer["reviewer"], "token-runner", "a script acts as the server's reviewer")

    def test_a_logged_in_account_cannot_pick_another_name(self):
        self.accounts.add("ada", "analytical engine")
        _, _, cookie = self.log_in("ada", "analytical engine")
        status, body, _ = self.request("/api/session/reviewer", {"name": "grace"}, cookie=cookie)
        self.assertEqual(status, 400); self.assertIn("logged in as ada", json.loads(body)["error"])

    def test_logging_out_during_a_run_leaves_the_run_running(self):
        import threading
        self.accounts.add("ada", "analytical engine")
        _, _, cookie = self.log_in("ada", "analytical engine")
        release, seen = threading.Event(), {}

        def work():
            seen["reviewer"] = self.service.reviewer
            release.wait(10)

        self.service._launch_thread(work)
        events_before = len(self.service.events(500)["events"])
        self.request("/api/logout", {}, cookie=cookie)
        self.assertEqual(self.request("/api/overview", cookie=cookie)[0], 401, "the browser is logged out")
        self.assertTrue(self.service.agent_running, "the run is not")
        self.assertEqual(len(self.service.events(500)["events"]), events_before, "and nothing was recorded")
        release.set()
        self.service._run_thread.join(10)
        self.assertEqual(seen["reviewer"], "token-runner", "a run acts as the server, never as an account")


class SessionsFollowTheirAccount(HttpCase):
    """A session lasts only as long as the account and password it opened with."""

    def test_removing_an_account_ends_its_sessions(self):
        self.accounts.add("ada", "analytical engine")
        _, _, cookie = self.log_in("ada", "analytical engine")
        self.accounts.remove("ada"); self.accounts.add("grace", "compiler first")
        self.assertEqual(self.request("/api/overview", cookie=cookie)[0], 401)

    def test_changing_a_password_ends_the_sessions_opened_with_the_old_one(self):
        self.accounts.add("ada", "analytical engine")
        _, _, old = self.log_in("ada", "analytical engine")
        self.accounts.set_password("ada", "difference engine")
        self.assertEqual(self.request("/api/overview", cookie=old)[0], 401)
        _, _, new = self.log_in("ada", "difference engine")
        self.assertEqual(self.request("/api/overview", cookie=new)[0], 200)

    def test_a_tab_open_as_one_account_cannot_write_as_the_one_logged_in_since(self):
        self.accounts.add("ada", "analytical engine")
        _, _, cookie = self.log_in("ada", "analytical engine")
        status, body, _ = self.request("/api/run/pause", {"note": "x"}, cookie=cookie,
                                       headers={"X-Kherad-Account": "grace"})
        self.assertEqual(status, 409)
        self.assertIn("now logged in as ada", json.loads(body)["error"])
        status, _, _ = self.request("/api/run/pause", {"note": "x"}, cookie=cookie,
                                    headers={"X-Kherad-Account": "ada"})
        self.assertNotEqual(status, 409, "the page and the browser agree")

    def test_adding_the_first_account_ends_the_sessions_the_link_opened(self):
        status, _, headers = self.request(f"/?t={self.server.auth_token}")
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertEqual(self.request("/api/overview", cookie=cookie)[0], 200)
        self.accounts.add("ada", "analytical engine")
        self.assertEqual(self.request("/api/overview", cookie=cookie)[0], 401,
                         "a link session could otherwise pick any reviewer's name without a password")

    def test_logging_in_replaces_whoever_was_logged_in_on_this_browser(self):
        self.accounts.add("ada", "analytical engine"); self.accounts.add("grace", "compiler first")
        _, _, ada = self.log_in("ada", "analytical engine")
        status, _, headers = self.request("/api/login", {"username": "grace", "password": "compiler first"},
                                          cookie=ada)
        self.assertEqual(status, 200)
        self.assertEqual(self.request("/api/overview", cookie=ada)[0], 401, "ada's session on this browser ended")

    def test_failed_names_are_not_kept_once_they_have_no_failures(self):
        from kherad.interfaces.http.auth import LoginThrottle
        throttle = LoginThrottle(window_seconds=0)
        for name in ("a", "b", "c"):
            throttle.attempt(name)
        self.assertEqual(list(throttle._recent), ["c"], "each attempt sweeps out the names that aged out")
        throttle.succeeded("c")
        self.assertEqual(throttle._recent, {})

    def test_simultaneous_attempts_never_try_a_sixth_password(self):
        import threading

        from kherad.interfaces.http.auth import LoginThrottle
        throttle, waits = LoginThrottle(), []
        threads = [threading.Thread(target=lambda: waits.append(throttle.attempt("ada"))) for _ in range(40)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual(waits.count(0.0), 5)

    def test_after_the_wait_one_more_try_is_allowed_not_a_lockout(self):
        import time

        from kherad.interfaces.http.auth import LoginThrottle
        throttle = LoginThrottle(wait_seconds=0.05)
        for _ in range(5):
            self.assertEqual(throttle.attempt("ada"), 0.0)
        self.assertGreater(throttle.attempt("ada"), 0.0)
        time.sleep(0.06)
        self.assertEqual(throttle.attempt("ada"), 0.0, "the wait is thirty seconds, not the whole window")
        self.assertGreater(throttle.attempt("ada"), 0.0, "and the next wrong one waits again")


class OnlyNamedReviewersJudge(HttpCase):
    """Where the protocol names reviewers, another account can read and run, not judge."""

    def setUp(self):
        super().setUp()
        self.service.accounts = self.accounts
        for name in ("ada", "grace", "alan"):
            self.accounts.add(name, f"{name} password 1")
        self.service.update_configuration({"reviewers": ["ada", "grace"]})
        self.cookies = {name: self.log_in(name, f"{name} password 1")[2] for name in ("ada", "grace", "alan")}

    def post(self, who, path, body):
        cookie = self.cookies.get(who)
        headers = {} if cookie else {"Authorization": f"Bearer {self.server.auth_token}"}
        status, raw, _ = self.request(f"/api/r/demo-readmission-review{path}", body, cookie=cookie, headers=headers)
        return status, json.loads(raw)

    def test_an_unnamed_account_cannot_make_itself_a_reviewer(self):
        status, body = self.post("alan", "/config", {"reviewers": ["alan", "grace"]})
        self.assertEqual(status, 400); self.assertIn("not a reviewer on this review", body["error"])
        self.assertEqual(self.service.reviewers(), ["ada", "grace"])

    def test_an_unnamed_account_cannot_judge_revise_or_reset(self):
        for path, body in (("/gate", {"approved": True}),
                           ("/revise", {"record_id": "x", "phase": "screening", "decision": "include", "note": "n"}),
                           ("/phase/reset", {"phase": "screening", "note": "n"})):
            with self.subTest(path=path):
                status, answer = self.post("alan", path, body)
                self.assertEqual(status, 400); self.assertIn("not a reviewer on this review", answer["error"])

    def test_an_unnamed_account_retries_a_failed_retrieval_but_not_over_a_reviewers_decision(self):
        from kherad.application.service import HumanReviewService
        from kherad.infrastructure.store import ReviewStateStore
        store = ReviewStateStore(":memory:"); self.addCleanup(store.close)
        decided = {"full_text_available": False, "human_final_decision": {"decision": "exclude", "reviewer": "ada"}}
        store.create("r", 1, {"status": "running", "review_config": {"reviewers": ["ada", "grace"]}, "prisma": {},
                              "retrieval": {"judged": {"available": False}, "unjudged": {"available": False}},
                              "fulltext_eligibility": {"judged": decided}})
        service = HumanReviewService(store, "r", "server")
        with service.acting_as("alan"):
            with self.assertRaisesRegex(RuntimeError, "not a reviewer on this review"):
                service.retry_retrieval("judged", "n")
            service.retry_retrieval("unjudged", "n")
        state = store.get_state("r")
        self.assertFalse(state["fulltext_eligibility"]["judged"].get("withdrawn"))
        self.assertTrue(state["retrieval"]["unjudged"]["withdrawn"])
        with service.acting_as("ada"):
            service.retry_retrieval("judged", "n")
        self.assertTrue(store.get_state("r")["fulltext_eligibility"]["judged"]["withdrawn"])

    def test_a_named_reviewer_and_a_script_pass_the_check(self):
        for who in ("ada", None):
            with self.subTest(who=who):
                status, body = self.post(who, "/config", {"reviewers": ["ada", "grace"]})
                self.assertEqual(status, 200, body)

    def test_an_unnamed_account_still_reads_and_runs(self):
        for path in ("/overview", "/config", "/queue?phase=screening", "/events?limit=5"):
            with self.subTest(path=path):
                self.assertEqual(self.request(f"/api/r/demo-readmission-review{path}", cookie=self.cookies["alan"])[0],
                                 200, "reading the protocol is not changing it")
        status, body = self.post("alan", "/run/pause", {"note": "not a judgment"})
        self.assertNotIn("not a reviewer", str(body))


class RememberedLogins(unittest.TestCase):
    """Logins outlive a restart, in a file that could not be replayed if read."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.accounts = AccountStore(self.dir / "accounts.json")
        self.ada = self.accounts.add("ada", "analytical engine")

    def store(self):
        from kherad.interfaces.http.auth import SessionStore
        from kherad.interfaces.http.server import account_checker
        return SessionStore("t" * 32, path=self.dir / "sessions.json", still_valid=account_checker(self.accounts))

    def test_a_login_survives_a_restart_and_the_file_holds_no_secret(self):
        from kherad.infrastructure.accounts import fingerprint
        session = self.store().open("ada", fingerprint(self.ada.password))
        restarted = self.store()
        self.assertTrue(restarted.touch(session)); self.assertEqual(restarted.account_of(session), "ada")
        written = (self.dir / "sessions.json").read_text()
        self.assertNotIn(session, written, "only the session's hash is kept")
        self.assertNotIn(self.ada.password, written, "nor the password hash")
        self.assertEqual(stat.S_IMODE((self.dir / "sessions.json").stat().st_mode), 0o600)

    def test_logging_out_and_link_sessions_are_not_remembered(self):
        from kherad.infrastructure.accounts import fingerprint
        first = self.store()
        session = first.open("ada", fingerprint(self.ada.password))
        first.close(session)
        self.assertFalse(self.store().touch(session))
        self.assertFalse((self.dir / "sessions.json").exists(), "no account sessions, no file")
        self.store().open()  # a link session
        self.assertFalse((self.dir / "sessions.json").exists())

    def test_a_password_changed_while_the_server_was_down_ends_the_remembered_login(self):
        from kherad.infrastructure.accounts import fingerprint
        session = self.store().open("ada", fingerprint(self.ada.password))
        self.accounts.set_password("ada", "difference engine")
        self.assertFalse(self.store().touch(session))

    def test_an_unreadable_file_costs_a_login_and_nothing_else(self):
        (self.dir / "sessions.json").write_text("{not json")
        self.assertEqual(self.store().active, 0)


class ResetAndChangePassword(HttpCase):
    """A one-time link from the command line, and a reviewer changing their own password."""

    def setUp(self):
        super().setUp()
        self.accounts.add("ada", "analytical engine")

    def test_a_reset_link_sets_a_new_password_once_and_logs_in(self):
        _, _, old = self.log_in("ada", "analytical engine")
        code = self.accounts.issue_reset("ada")
        self.assertNotIn(code, self.accounts.path.read_text(), "only the code's hash is kept")
        status, body, headers = self.request("/api/reset", {"code": code, "password": "difference engine",
                                                             "repeat": "difference engine"})
        self.assertEqual(status, 200, body)
        new = headers["Set-Cookie"].split(";")[0]
        self.assertEqual(self.request("/api/overview", cookie=new)[0], 200)
        self.assertEqual(self.request("/api/overview", cookie=old)[0], 401, "the old password's sessions end")
        status, _, _ = self.request("/api/reset", {"code": code, "password": "a third password"})
        self.assertEqual(status, 400, "a code works once")
        self.assertIsNotNone(self.accounts.verify("ada", "difference engine"))

    def test_a_reset_code_is_spent_once_even_when_used_twice_at_once(self):
        import threading
        code = self.accounts.issue_reset("ada")
        outcomes = []

        def redeem(password):
            try:
                self.accounts.redeem_reset(code, password); outcomes.append(password)
            except ValueError:
                outcomes.append(None)
        threads = [threading.Thread(target=redeem, args=(p,)) for p in ("first password!", "second password!")]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertEqual(sorted(o is None for o in outcomes), [False, True])

    def test_an_expired_wrong_or_mistyped_reset_is_refused(self):
        # One at a time: issuing a code replaces the last, so an expired code
        # issued before another would be refused for being replaced instead.
        expired = self.accounts.issue_reset("ada", seconds=-1)
        status, body, _ = self.request("/api/reset", {"code": expired, "password": "difference engine"})
        self.assertEqual(status, 400, "an expired code")
        self.assertIn(b"expired", body)
        self.assertEqual(self.request("/api/reset", {"code": "made-up", "password": "difference engine"})[0], 400)
        fresh = self.accounts.issue_reset("ada")
        self.assertEqual(self.request("/api/reset", {"code": fresh, "password": "difference engine",
                                                     "repeat": "other"})[0], 400, "two different new passwords")
        self.assertIsNotNone(self.accounts.verify("ada", "analytical engine"))
        self.assertEqual(self.request("/reset")[0], 200, "the reset page needs no session")

    def test_changing_your_own_password_keeps_you_and_ends_your_other_sessions(self):
        _, _, here = self.log_in("ada", "analytical engine")
        _, _, elsewhere = self.log_in("ada", "analytical engine")
        status, _, _ = self.request("/api/password", {"current": "wrong", "password": "difference engine"},
                                    cookie=here)
        self.assertEqual(status, 401)
        status, body, headers = self.request("/api/password", {"current": "analytical engine",
                                                                "password": "difference engine"}, cookie=here)
        self.assertEqual(status, 200, body)
        kept = headers["Set-Cookie"].split(";")[0]
        self.assertEqual(self.request("/api/overview", cookie=kept)[0], 200)
        self.assertEqual(self.request("/api/overview", cookie=elsewhere)[0], 401)
        self.assertEqual(self.request("/password", cookie=kept)[0], 200)
        self.assertEqual(self.request("/password")[0], 302, "the page itself needs a login")

    def test_the_command_prints_a_link(self):
        import argparse
        import contextlib
        import io

        from kherad.interfaces.cli.user import cmd_user
        out = io.StringIO()
        data_dir = str(self.accounts.path.parent)
        with contextlib.redirect_stdout(out):
            cmd_user(argparse.Namespace(data_dir=data_dir, action="reset", username="ada", url="http://host:9/"))
        self.assertRegex(out.getvalue(), r"http://host:9/reset\?code=\S+")


class DashboardWritesFollowTheReviewers(unittest.TestCase):
    """Archiving or deleting a review is its named reviewers' to do, as resetting a phase is."""

    def test_an_unnamed_account_cannot_archive_or_delete_and_creating_is_open(self):
        import contextlib
        import types

        from kherad.interfaces.http.server import _registry_post
        changed = []

        def require():
            if who["name"] != "ada":
                raise RuntimeError("you are alan, not a reviewer on this review")

        service = types.SimpleNamespace(require_reviewer=require)
        registry = types.SimpleNamespace(
            service=lambda review_id: service,
            set_archived=lambda *a: changed.append(("archive", a)) or {"ok": True},
            delete=lambda *a, **k: changed.append(("delete", a)) or {"ok": True},
            create=lambda *a: changed.append(("create", a)) or {"ok": True})
        who = {"name": None}

        @contextlib.contextmanager
        def acting(_service):
            yield

        for name, path, expected in (("alan", "/api/reviews/archive", 409), ("alan", "/api/reviews/delete", 409),
                                     ("alan", "/api/reviews", 200), ("ada", "/api/reviews/archive", 200)):
            who["name"] = name
            status, _ = _registry_post(registry, path, {"review_id": "r"}, acting)
            self.assertEqual(status, expected, (name, path))
        self.assertEqual([kind for kind, _ in changed], ["create", "archive"])


if __name__ == "__main__":
    unittest.main()
