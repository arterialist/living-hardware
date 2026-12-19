"""Single-arm simulation studies. No hardware interface."""

import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "mirror"


def new_run(prefix: str) -> Path:
    """Keep raw traces local and never reuse a previous run's directory."""
    RUNS.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=RUNS))
