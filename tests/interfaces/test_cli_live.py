"""``kherad live`` can be stopped, including in the middle of a long step."""
from __future__ import annotations

import contextlib
import io
import threading
import unittest

from kherad.interfaces.cli.live import stopper


class StoppingTheSupervisor(unittest.TestCase):
    def test_the_first_signal_asks_and_the_second_leaves(self) -> None:
        stop, left = threading.Event(), []
        handle = stopper(stop, leave=left.append)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            handle()
            self.assertTrue(stop.is_set())
            self.assertEqual(left, [], "one Ctrl-C lets the step in progress finish")
            self.assertIn("again", said.getvalue())
            handle()
        self.assertEqual(left, [130])


if __name__ == "__main__":
    unittest.main()
