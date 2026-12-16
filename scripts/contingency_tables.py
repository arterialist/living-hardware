"""Export A3a counts, paired effects and physical measurements from a scored run.

Reads files only. The scorer has already checked exact replay, clipping, isolated
branches and duplicated histories. Preserve those histories in movement.csv and
label which epoch rows contribute to pooled estimates. Probe sums already omit
duplicate epochs. All group estimates should be ratios of additive sums.
"""
import argparse
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(root, name, reference):
    path = root / name
    if digest(path) != reference[name]:
        raise ValueError(f"hash mismatch for {name}")
    return path


def ratio(x, y):
    return float(x / y) if y else ""


def movement_columns(measures):
    out = ["seed", "arm", "family", "world", "epoch", "include", "window"]
    out += [f"{key}_{part}" for key in measures for part in ("hits", "n")]
    out += [f"joint{i}_{part}" for i in range(1, 7) for part in ("hits", "n")]
    out += [f"{which}_{sign}_{part}" for which in ("command", "intended", "actual")
            for sign in ("neg", "quiet", "pos") for part in ("n", "hits", "clipped")]
    out += ["peak_torque", "peak_speed", "contacts", "clearance_m", "absolute_work"]
    out += [f"joint{i}_{limit}" for limit in ("min", "max") for i in range(1, 7)]
    return out


def predictions(section, values):
    """All three sign contrasts contribute once. A null of zero has no skill ratio."""
    if values.shape[-2] not in (1, 3):
        raise ValueError("unexpected threshold panel")
    levels = [8] if values.shape[-2] == 1 else [2, 8, 18]
    for role, group in zip(("direct", "other"), values, strict=True):
        for level, raw in zip(levels, group, strict=True):
            n = int(raw[-1])
            if section.startswith("effect_"):
                loss, null, _ = raw
                skill = 1 - loss / null if null else ""
                yield ("effect", role, level, n, ratio(loss, n), ratio(null, n), skill)
            else:
                loss, errors, ties, _ = raw
                yield ("forecast", role, level, n, ratio(loss, n), int(errors), int(ties))


def export(data, scores, output):
    report = json.loads((scores / "report.json").read_text())
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        def table(name, header):
            target = stack.enter_context((dest / (name + ".csv")).open("x", newline=""))
            write = csv.writer(target).writerow
            write(header)

            def add(*fields):
                if len(fields) != len(header):
                    raise ValueError(f"{name} column mismatch")
                write(fields)
            return add

        base = ["seed", "family", "world"]
        forecast = base + ["window", "panel", "method", "route", "counts", "n"]
        predict = table("predictions", forecast + ["binary_brier", "sign_errors", "ties"])
        effect = table("effects", forecast + ["mean_squared", "null_mean_squared", "skill"])
        progress = table("recovery", base + ["epoch", "include", "method", "end",
                                              "first16", "next16", "early", "late", "total",
                                              "changed_drives", "n"])
        movement = table("movement", movement_columns(report["metrics"]))
        layouts = table("layouts", ["family", "world", "epoch", "load_N"] +
                        [f"route{i}" for i in range(1, 7)] +
                        [f"initial{i}_rad" for i in range(1, 7)])
        usage = table("resources", ["seed", "arm", "verified", "wall_s", "cpu_s", "rss"])
        probes = table("interventions", base + ["window", "procedure", "hits", "n",
                                                "brisk", "different_commands", "clipped",
                                                "direct_hits", "direct_n", "direct_active_hits",
                                                "direct_active_n", "other_delta", "other_event",
                                                "changed_hits", "changed_n", "other_drive_changed"])
        fork = table("forks", base + ["window", "method", "hits", "n", "brisk",
                                      "different_command", "different_delta",
                                      "different_event", "different_brisk"])
        for seed in report["seeds"]:
            pathname = lambda key: checked(scores, f"{seed}-{key}", report["evidence"])
            ledger = json.loads(pathname("manifests.json").read_text())
            for case, pair in ledger.items():
                for i, run in enumerate(pair):
                    usage(seed, case, i, run["wall"], run["cpu"], run["rss"])
            with np.load(pathname("detail.npz"), allow_pickle=False) as z:
                raw = dict(z)
            with np.load(pathname("probe.npz"), allow_pickle=False) as z:
                probe = dict(z)
            for i, family in enumerate(report["families"]):
                for j, world in enumerate(report["worlds"]):
                    labels = [seed, family, world]
                    if seed == report["seeds"][0]:
                        src = checked(data / f"{seed}-intact", f"{family}-{world}.npz",
                                      ledger["intact"][0]["entries"])
                        with np.load(src, allow_pickle=False) as z:
                            for e in range(3):
                                layouts(family, world, e, z["loads"][e], *z["routes"][e], *z["initial"])
                    for e in range(3):
                        use = int(e >= (0 if world == "sham" else 2 if world == "third" else 1))
                        for name, x in probe.items():
                            if name.startswith("recovery/") and x[i, j, e, 0] != -2:
                                progress(*labels, e, use, name.split("/")[1], *x[i, j, e])
                        for c, case in enumerate(report["cases"]):
                            for g, part in enumerate(report["windows"]):
                                ix = (c, i, j, e, g)
                                row = [v for k in ("rates", "axis", "directions", "extrema",
                                                   "position") for v in raw[k][ix].flat]
                                movement(seed, case, family, world, e, use, part, *row)
                    for g, part in enumerate(report["windows"]):
                        for name, x in probe.items():
                            section, _, method = name.partition("/")
                            if section == "acute":
                                probes(*labels, part, method, *x[i, j, g])
                            elif section == "fork":
                                fork(*labels, part, method, *x[i, j, g])
                            elif section in ("executed", "factual", "random",
                                              "effect_factual", "effect_random"):
                                for kind, *values in predictions(section, x[i, j, g]):
                                    write = effect if kind == "effect" else predict
                                    write(*labels, part, section.removeprefix("effect_"), method, *values)
    hashes = {p.name: digest(p) for p in sorted(dest.glob("*.csv"))}
    hashes.update(report=digest(scores / "report.json"), exporter=digest(Path(__file__)))
    (dest / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for folder in ("data", "scores", "output"):
        parser.add_argument(folder, type=Path)
    args = parser.parse_args()
    export(args.data, args.scores, args.output)
