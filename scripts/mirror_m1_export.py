"""Export compact Dyad 0 replay trajectory for the interactive 3D WebGL viewer (mirror-replay/m1.html).

Reads:
  /Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1/dyad0_replay.json
Writes (gitignored local viewer bundle):
  /Users/arterialist/Projects/agi-research/paula-so100/mirror-replay/m1_replay_data.js
"""
from __future__ import annotations

import json
from pathlib import Path

SRC = Path("/Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1/dyad0_replay.json")
DST = Path("/Users/arterialist/Projects/agi-research/paula-so100/mirror-replay/m1_replay_data.js")


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Run scripts/mirror_m1_study.py first; missing {SRC}")
    payload = json.loads(SRC.read_text())
    # Subsample 90s sequence to 5 Hz (every 2nd stored 10 Hz frame) for crisp ~1.2 MB browser playback
    compact = {
        "dyad_id": payload["dyad_id"],
        "seeds": payload["seeds"],
        "cable": payload["cable"],
        "init_swap": payload["init_swap"],
        "width": payload["width"],
        "height": payload["height"],
        "grid_h": payload["grid_h"],
        "grid_w": payload["grid_w"],
        "frames": payload["frames"][::2],
        "mark_clips": payload.get("mark_clips", {}),
    }
    DST.write_text("window.M1_REPLAY = " + json.dumps(compact, separators=(",", ":")) + ";\n")
    size_kb = DST.stat().st_size / 1024.0
    print(f"Exported {len(compact['frames'])} main frames + {len(compact['mark_clips'])} mark clips -> {DST} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
