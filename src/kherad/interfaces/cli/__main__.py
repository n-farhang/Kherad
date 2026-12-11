"""``python -m kherad.interfaces.cli`` — the same program as the ``kherad`` command.

Kept so the launcher script works from a checkout without installing the
package first, which is what run-workspace.sh relies on.
"""
from __future__ import annotations

import sys

from kherad.interfaces.cli import main

if __name__ == "__main__":
    sys.exit(main())
