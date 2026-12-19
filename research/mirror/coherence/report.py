"""Generate a portable local exploration of the three recorded assays."""

import json
import sys
from pathlib import Path


def build(score: Path, cancellation: Path) -> Path:
    def load(path):
        return json.loads((path / "scores.json").read_text())

    c1 = load(score)
    future = load(cancellation.parent)
    replay = load(cancellation)
    if score.parent.resolve() != cancellation.parent.parent.resolve():
        raise ValueError("Use runs from a single lifetime cohort")
    rows = []
    if (len(c1), len(future), len(replay)) != (144, 432, 144):
        raise ValueError("Incomplete cohort")
    for i, (a, b) in enumerate(zip(c1, replay, strict=True)):

        def verify(r, index):
            if (r["seed"], r["t"]) != (
                (11, 23, 44, 77)[index // 36],
                2 * (index % 36 + 1),
            ):
                raise ValueError("Misaligned checkpoint")

        verify(a, i)
        verify(b, i)
        if a["scores"]["both"] != b["scores"]["intact"]:
            raise ValueError("Intact replay mismatch")
        row = {**b, "c1": a["scores"], "coast": []}
        for j, family in enumerate(("isolated", "reversed", "recorded")):
            f = future[3 * i + j]
            verify(f, i)
            if f["family"] != family:
                raise ValueError("Misaligned command family")
            row["coast"].append({**f["scores"], "bands": b["fir_bands"][j]})
        rows.append(row)
    target = cancellation / "index.html"
    source = Path(__file__).with_name("report.html").read_text()
    target.write_text(
        source.replace(
            "__README__", Path(__file__).with_name("README.md").resolve().as_uri()
        ).replace("__RECORDS__", json.dumps(rows, allow_nan=False))
    )
    return target


if __name__ == "__main__":
    print(build(Path(sys.argv[1]), Path(sys.argv[2])))
