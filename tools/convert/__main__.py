"""Allow `python3 -m tools.convert ...` from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from convert.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
