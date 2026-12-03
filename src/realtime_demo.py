#!/usr/bin/env python
"""Launch the real-time BdSL demo (the ``bdsl_app`` package).

Usage:
    python src/realtime_demo.py            # dispatches to the demo CLI when it exists
    python -m bdsl_app.eval.sample_eval    # current capability: checkpoint evaluation

Status (demo plan milestones): M0 complete (inputs, assets, checkpoint gate);
M1-M5 (landmark parity, recognition parity, segmenter + CLI, LLM/TTS, UI) in progress.
This launcher therefore reports the current state instead of pretending the full
pipeline already exists.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python src/realtime_demo.py` without installing the package.
_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

STATUS = """\
BdSL real-time demo - status
  [done]    M0 inputs & setup: labels/demo-vocab assets, checkpoints load, sample eval gate
  [pending] M1 landmark parity, M2 recognition parity, M3 segmenter + CLI,
            M4 LLM + TTS, M5 PySide6 UI (milestones M0-M5 of the demo plan)
  run now:  set PYTHONPATH=src, then: python -m bdsl_app.eval.sample_eval --n 500 --splits val test
  weights:  see models/README.md (checkpoints are not published)
"""


def main(argv: list[str] | None = None) -> int:
    try:
        from bdsl_app.cli import main as cli_main  # type: ignore[attr-defined]
    except ImportError:
        sys.stdout.write(STATUS)
        return 0
    return int(cli_main(argv if argv is not None else sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
