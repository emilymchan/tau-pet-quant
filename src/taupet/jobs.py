"""Helpers for batch jobs started with the cluster template (slurm_direct_run.sh).

The template names its log files and `results` folder after the script, so each new job of the
same script overwrites the previous log, and our scripts never use the `results` folder (they
write to the derived folder instead). `log_to` keeps a copy of a job's output with the run it
belongs to; `remove_empty_results_folder` tidies up the unused folder.
"""

from __future__ import annotations

import sys
from pathlib import Path


class _Tee:
    """Write to the original stream and to a file at the same time."""

    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, "a", buffering=1)

    def write(self, text: str) -> int:
        self.file.write(text)
        return self.stream.write(text)

    def flush(self) -> None:
        self.file.flush()
        self.stream.flush()


def log_to(path: Path) -> None:
    """From now on, also append everything printed to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, path)


def remove_empty_results_folder() -> None:
    """Remove the template's `results` folder (passed as the first argument) if it is empty.
    rmdir only ever removes empty folders, so nothing with files in it can be deleted."""
    if len(sys.argv) > 1 and Path(sys.argv[1]).name == "results":
        try:
            Path(sys.argv[1]).rmdir()
        except OSError:  # not empty, or already gone
            pass
