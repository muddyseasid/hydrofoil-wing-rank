"""Executable entry point for `python3 -m hydrofoil_wing_rank`."""

from __future__ import annotations

import sys
from typing import Sequence

from hydrofoil_wing_rank.cli import main


def run_module(argv: Sequence[str] | None = None) -> int:
    """Invoke the hydrofoil wing rank CLI and return its process exit code."""
    try:
        return int(main(argv))
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(run_module())
