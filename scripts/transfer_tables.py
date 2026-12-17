"""Post-study tables from a fully regenerated transfer study. No simulation."""
import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from scripts.indicator_record import (
    ANCHORS, CASES, LATE, LENGTH, METRICS, SEEDS, WIRES, digest, load, plan, write,
)
from scripts.indicator_audit import clock, bits
from scripts.indicator_metrics import affordance, decisions, direction, target_maps
from src.indicator_agent import VOTE
from scripts.indicator_score import archive
from src.indicator_body import check


def score(values):
    trials, hits, misses, thirds = values
    check(3*hits-misses == thirds and hits+misses <= trials, "inconsistent counts")
    return (*values, trials-hits-misses, thirds/(3*trials) if trials else "")


def opportunities(cfg, case, directory, reference, emit):
    """Rebuild every action and outcome independently of the summary columns."""
    data = load(directory/(case+".npz"))
    motor, aim = decisions(cfg, data["free_raster"][:-1])
    actual = affordance(cfg, data, "arm", motor, cfg.wire)
    complete = ((data["free_weights"] >= 2) == target_maps(cfg, cfg.wire)).all((-1, -2))
    quiet = (data["arm_counts"][:, -10:, 14] == 0).all(-1)
    previous = np.r_[(data["initial_counts"][-10:, 14] == 0).all(), quiet[:-1]]
    fresh = actual["rise"] & previous
    valid = actual["valid"]
    hit = valid & (aim == actual["result"])
    total = 0
    for part, times in (("early", range(LATE)), ("late", range(LATE, LENGTH))):
        row = reference[part]
        counts = ["hits", "switches", "valid", "fresh", "held", "changed", "uncertain",
                  "fresh_hits", "matches", "key_matches"]
        check(row["hits"] == hit[times].sum() and row["fresh"] == fresh[times].sum()
              and row["n"] == len(times) and sum(row["actions"]) == len(times)
              and row["fresh"]+row["held"]+row["changed"]+row["uncertain"] == row["valid"],
              "action row disagrees")
        emit("free", cfg.seed, cfg.fixture, case, part, len(times), *(row[k] for k in counts),
             *row["actions"], *row["intent"], *row["pads"], *row["effects"], *row["full"])
        for t in times:
            prior_load = "missing"
            if valid[t]:
                prior_load = "uncertain"
                for tag, mask in (("rest", fresh), ("held", actual["held"]),
                                  ("changed", actual["changed"])):
                    if mask[t]:
                        prior_load = tag
            emit("actions", cfg.seed, cfg.fixture, case, t, aim[t], motor[t],
                 actual["axis"][t], actual["pad"][t], actual["result"][t], int(hit[t]),
                 prior_load, *complete[t].astype(int), *data["arm_stats"][t])
            total += 1
    check(total == LENGTH and reference["terminal"] == complete[-1].tolist(), "life length")
    emit("maps", cfg.seed, cfg.fixture, case, *reference["first"],
         *complete[-1].astype(int), reference["margin"], reference["peak"],
         reference["simultaneous"], reference["range_error"])


def choices(cfg, directory, records, emit):
    """Exploratory check of the saturated-memory explanation. Never used to choose."""
    ids = clock(cfg.seed)[0]
    for t, report in zip(ANCHORS, records, strict=True):
        panel = load(directory/f"at-{t}.npz")
        goal = report["original"]
        base = direction(cfg).tolist()
        old = base.index(cfg.wire.index(goal))
        raster = panel["gap_raster"]
        cmd, intent = decisions(cfg, raster[:, :, -1])
        _, throughout = decisions(cfg, raster)
        votes = bits(raster[:, :, -1], ids["movement.drive"], VOTE)
        jitters = votes.reshape(4, 24, 5, 5) @ (1 << np.arange(5))
        supports = bits(raster[:, :, -1], ids["body.support"], 170)
        cut, ignored = decisions(cfg, panel["acute_raster"])
        control, ignored = decisions(cfg, panel["control_raster"][:, :, -1])
        full = panel["twin_stats"]
        for j, wire in enumerate(WIRES):
            new = base.index(wire.index(goal))
            for d in range(4):
                drive = jitters[d, j]
                predicted = (old if d < 2 else new if d == 3 else
                             max({new, old}, key=lambda m: (drive[m], m)))
                matches = d == 2 and old != new and drive[old] == drive[new]
                index = cmd[d, j]
                physical = full[d, j, index]
                emit("choice", cfg.seed, cfg.fixture, t, j, *wire, d, goal, intent[d, j],
                     int((throughout[d, j] != goal).sum()), old, new, index,
                     *drive, *supports[d, j], predicted, int(matches),
                     physical[METRICS.index("key")], physical[METRICS.index("pointer")],
                     physical[METRICS.index("peak_N")], physical[METRICS.index("first_load")],
                     panel["off_stats"][d, j, :, 0].max())
            raw = max(range(5), key=lambda m: (jitters[-1, j, m], m))
            emit("replay", cfg.seed, cfg.fixture, t, j, raw, *control[j], *cut[j])
        del panel, raster


def panels(cfg, records, emit):
    for t, row in zip(ANCHORS, records, strict=True):
        head = cfg.seed, cfg.fixture, t
        k = ANCHORS.index(t)
        check(row["anchor"] == t, "anchor order")
        emit("anchor", *head, *cfg.orders[k], *cfg.donors[k],
             *(row[j] for j in ANCHOR_COLUMNS), *row["commanded"],
             *(row["coupled"][k] for k in JOINT))
        for condition, counts in sorted(row["marks"].items()):
            emit("control", *head, condition, *score(counts))
        for name in ("live", "pre", "recommitted"):
            for j, counts in enumerate(row[name]):
                emit("onward", *head, name, j, *score(counts))
        for dose, (curve, off) in enumerate(zip(row["curve"], row["disconnected"], strict=True)):
            emit("passive", *head, dose, *off["commands"], off["touch"],
                 *off["attempted"], *off["released"],
                 *(curve[q] for q in ("missing", "ambiguous", "old_new", "right_path")))
            for name, counts in sorted(curve.items()):
                if isinstance(counts, list):
                    emit("curve", *head, dose, name, *score(counts))


SCORE = "n hits wrong numerator_thirds missing mean"
ANCHOR_COLUMNS = ("original act old_key post altered retained elective absent lost changed compensation "
                  "latest neutral exchange precise terminal_exact saturated cert_count cert_all "
                  "margin peak simultaneous ranges").split()
JOINT = "choice joint realized gained lost stable neither".split()


def tables(root, dest):
    file = root/"report.json"
    check(digest(file) == digest(root/"check.json"), "score report mismatch")
    report = json.loads(file.read_text())
    for k, v in archive(root, False).items():
        check(report[k] == v, "replay provenance changed")
    dest.mkdir()
    with ExitStack() as stack:
        writers = {}

        def emit(name, *row):
            write_row, length = writers[name]
            check(len(row) == length, "shape "+name)
            write_row(row)

        def open_table(name, cols):
            handle = stack.enter_context((dest/(name+".csv")).open("x", newline=""))
            row = csv.writer(handle).writerow
            header = ["seed", "fixture", *cols.split()]
            check(len(header) == len(set(header)), "duplicate header "+name)
            row(header)
            writers[name] = row, len(header)

        movements = "m0 m1 m2 m3 silent"
        open_table("actions", "case t goal motor axis pad effect hit start body touch transducer "
                   + " ".join(METRICS))
        open_table("free", "case phase n hits switches valid fresh held changed uncertain "
                   "fresh_hits matches key_matches "+movements+
                   " g0 g1 g2 g3 k0 k1 k2 k3 d0 d1 d2 d3 body touch transducer")
        open_table("maps", "case first_body first_touch first_transducer body touch transducer "
                   "margin peak_N simultaneous range_errors")
        open_table("anchor", "t o0 o1 o2 o3 d0 d1 d2 d3 "+" ".join(ANCHOR_COLUMNS)+" "+
                   movements+" "+" ".join("both_changed" if c == "joint" else "joint_"+c for c in JOINT))
        open_table("control", "t condition "+SCORE)
        open_table("onward", "t goal step "+SCORE)
        open_table("curve", "t dose condition "+SCORE)
        open_table("passive", "t dose "+movements+" touch echo stretch key body_cue contact_cue "
                   "effect_cue missing ambiguous both supported")
        open_table("wiring", "c0 c1 k0 k1 k2 k3 d0 d1 d2 d3 w0 w1 w2 w3")
        open_table("choice", "t world w0 w1 w2 w3 dose goal intended changed_intervals "
                   "old_motor required_motor delivered j0 j1 j2 j3 j4 path0 path1 path2 path3 "
                   "analytical tied physical_key physical_dial peak_N first_load prior_peak_N")
        open_table("replay", "t world pacemaker effect_block persistent_cut unpaired "
                   "body_cut contact_cut effect_cut acute_preference")
        open_table("resources", "stage wall_s cpu_s peak peak_units")
        for s in SEEDS:
            for i in range(5):
                cfg = plan(s, i)
                key = f"{s}-{i}"
                item = report["results"][key]
                directory = root/key
                emit("wiring", s, i, *cfg.cable, *cfg.keys, *cfg.dials, *cfg.wire)
                for kind in ("record", "verify"):
                    src = json.loads((directory/(kind+".json")).read_text())["resources"]
                    emit("resources", s, i, kind, src["wall"], src["cpu"], src["peak"], src["peak_units"])
                for case in CASES:
                    opportunities(cfg, case, directory, item["free"][case], emit)
                panels(cfg, item["probes"], emit)
                choices(cfg, directory, item["probes"], emit)
    write(dest/"hashes.json", dict(report=digest(file), exporter=digest(Path(__file__)),
                                  tables={p.name: digest(p) for p in sorted(dest.glob("*.csv"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    tables(args.root, args.dest)
