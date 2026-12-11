"""A supervisor beside the server is something the page can be told about."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from kherad.infrastructure import heartbeat
from kherad.infrastructure.heartbeat import Heartbeat


class TheSupervisorsSignOfLife(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def test_no_file_is_no_supervisor(self) -> None:
        self.assertIsNone(heartbeat.read(self.directory))

    def test_a_fresh_beat_says_who_and_whether_it_is_working(self) -> None:
        beat = Heartbeat(self.directory, "unattended-runner", current_action=lambda: "screen_title_abstract")
        beat.write()
        attached = heartbeat.read(self.directory)
        self.assertEqual((attached["working"], attached["action"], attached["reviewer"]),
                         (False, None, "unattended-runner"))
        beat.set_working(True)
        attached = heartbeat.read(self.directory)
        self.assertEqual((attached["working"], attached["action"]), (True, "screen_title_abstract"))

    def test_a_supervisor_killed_outright_is_gone_once_its_beat_is_stale(self) -> None:
        Heartbeat(self.directory, "r").set_working(True)
        self.assertIsNotNone(heartbeat.read(self.directory, now=time.time() + heartbeat.STALE_SECONDS - 1))
        self.assertIsNone(heartbeat.read(self.directory, now=time.time() + heartbeat.STALE_SECONDS + 1))

    def test_a_supervisor_that_stops_takes_its_file_with_it(self) -> None:
        beat = Heartbeat(self.directory, "r", interval=0.01)
        beat.start()
        self.assertIsNotNone(heartbeat.read(self.directory))
        beat.stop()
        self.assertFalse((self.directory / heartbeat.FILE).exists())

    def test_a_file_that_is_not_a_beat_is_no_supervisor(self) -> None:
        (self.directory / heartbeat.FILE).write_text("[not a beat")
        self.assertIsNone(heartbeat.read(self.directory))


if __name__ == "__main__":
    unittest.main()
