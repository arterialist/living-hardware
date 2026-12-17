"""Exploratory motion-only observers, held outside the A6b study and its decisions."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.calibrate_armature import read, write
from scripts.calibrate_indicator import hash_file
from scripts.revisit_record import unpack
from scripts.twin_plan import Case, FRESH, PAIRS
from scripts.twin_study import lock
from src.indicator_body import check


RULES = ("reversals", "entries", "longest", "dwell", "travel", "regularity")
# Threshold, order and first four times from the excluded pilot analysis. The same
# comparisons are shown at the pilot horizon and the full study horizon as well.
SAMPLES = (10, 20, 30, 40, 57.6, 96)


def features(counts):
    """Only the measured pan, subsampled to 25 Hz. No time offsets or fitted directions."""
    observed = np.asarray(counts[::10], np.int64)
    y = (observed >= 73).astype(int)-(observed <= -73).astype(int)
    edges = np.flatnonzero((y != 0) & (y != np.r_[0, y[:-1]]))
    sign = longest = run = changes = 0
    for k in edges:
        if y[k] == -sign:
            changes += 1
            run += 1
        else:
            run = 1
        longest = max(longest, run)
        sign = y[k]
    gaps = np.diff(edges)
    regularity = Fraction(int(gaps.sum())**2, len(gaps)*int(gaps@gaps)) if len(gaps) >= 2 else None
    return (changes, len(edges), longest, int(np.count_nonzero(y)),
            int(np.abs(np.diff(observed)).sum()), regularity)


def compare(a, b):
    """1 for higher live activity, −1 for higher recorded activity and 0 for a tie."""
    return [0 if x is None or y is None or x == y else (1 if x > y else -1)
            for x, y in zip(a, b, strict=True)]


def pan(root, pair, manifest):
    folder = root/pair.name
    lives = {item["name"]: item["file"] for item in manifest["lives"]}

    def measured(job):
        receipt = lives[job.name]
        data = unpack(folder/receipt["path"], receipt["digest"])
        check(data["live"].shape == (24000, 2), "missing encoders")
        return data["live"][:, 0].copy()

    samples = []
    for side in (0, 1):
        job = Case(pair, "oppose", side)
        a = measured(job)
        b = measured(Case(pair, "record", job.donor))
        ticks = [round(t*250) for t in SAMPLES]
        samples.append([compare(features(a[:n]), features(b[:n])) for n in ticks])
    return np.asarray(samples, np.int8)


def aggregate(data):
    check(data.ndim == 4 and data.shape[1:] == (2, len(SAMPLES), len(RULES)), "observer shape")
    answer = {}
    for i, t in enumerate(SAMPLES):
        summary = {}
        for j, key in enumerate(RULES):
            v = data[:, :, i, j]
            mean = v.mean(1)/2+.5
            summary[key] = dict(live=int((v > 0).sum()), tape=int((v < 0).sum()),
                                ties=int((v == 0).sum()), both=int((v > 0).all(1).sum()),
                                neither=int((v < 0).all(1).sum()),
                                mean=float(mean.mean()), sd=float(mean.std(ddof=1)),
                                blocks=mean.reshape(4, 32).mean(1).tolist() if len(v) == 128 else [])
        answer[str(t)] = summary
    return answer


def score(root, analysis, dest):
    # Ensure paired execution and closure of all study scores before inspection.
    primary = read(analysis/"primary.json")
    check("results" in primary and len(PAIRS) == 168, "incomplete study")
    inventory = {}
    for pair in PAIRS:
        summary = read(analysis/(pair.name+".json"))
        check(summary["group"] == pair.name, "wrong summary")
        inventory[pair.name] = lock(root, pair)[0]
    raw = {p.name: pan(root, p, inventory[p.name]) for p in PAIRS}
    samples = {}
    for label in ("fresh", "anchor"):
        chosen = [raw[p.name] for p in PAIRS if (p.seed in FRESH) == (label == "fresh")]
        samples[label] = aggregate(np.stack(chosen))
    write(dest, dict(source=hash_file(analysis/"primary.json"), rules=RULES, seconds=SAMPLES,
                     scores=samples, pairs={k: v.tolist() for k, v in raw.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.root, args.analysis, args.output)
