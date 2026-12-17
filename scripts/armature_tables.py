"""Inspect a complete C3 recording after independent simulation and verification."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.armature_trace import identifier
from scripts.calibrate_armature import canonical, levels, read
from src.indicator_body import check


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def flatten(value, prefix=""):
    if isinstance(value, dict):
        for name, item in value.items():
            yield from flatten(item, prefix+"_"+name if prefix else name)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from flatten(item, f"{prefix}_{i}")
    else:
        yield prefix, value


def coincidence(events, wire):
    """Compare in physical key order even on the rotated wiring panel."""
    check(sorted(wire) == list(range(4)), "invalid dial permutation")
    dial = events["dial"][:, wire]
    same = (events["stretch"] == events["key"]) & (events["key"] == dial)
    return same.all(1) & (events["stretch"].sum(1) == 1)


def summarize(root):
    saved, replay = (read(root/f"{k}.json") for k in ("record", "verify"))
    check((saved["operation"], replay["operation"]) == ("record", "verify")
          and digest(root/"record.json") == replay["original"]
          and saved["files"] == replay["files"]
          and digest(root/"assignment.json") == saved["source"] == replay["source"],
          "record and verification disagree")
    assignment = read(root/"assignment.json")
    body = [f"rig{i}" for i in range(5)]+["stiff"]
    check(set(saved["files"]) == set(body), "missing fixture")
    for name in body:
        file = root/f"{name}.json"
        check(digest(file) == saved["files"][name], "summary changed")
        table = read(file)
        check(len(table["cases"]) == (5 if name == "stiff" else 177)
              and digest(root/name/"settling.npz") == table["settling"], "missing record")
        for key, entry in sorted(table["cases"].items()):
            path = root/name/(key+".npz")
            check(digest(path) == entry["file"], "archive changed")
            with np.load(path, allow_pickle=False) as f:
                tape = dict(f)
            check(identifier(tape) == entry["digest"], "incorrect sample identity")
            x = tape["samples"]
            force = x[:, [29, 32]]
            delta = np.diff(np.vstack([x[:, :6], tape["final"][:6]])[:, [0, 3]], axis=0)
            wk = delta*force
            signed = np.sum(force, axis=0)*assignment["step"]
            check(np.allclose(signed, entry["applied_signed"], rtol=0, atol=1e-12)
                  and abs(wk.sum()-entry["net_work"]) < 1e-12
                  and abs(abs(wk).sum()-entry["absolute_work"]) < 1e-12,
                  "inconsistent effort")
            events = levels(x[:, :15])
            joint = coincidence(events, entry["wire"])
            additions = dict(work_net_axis=wk.sum(0).tolist(),
                             work_abs_axis=abs(wk).sum(0).tolist(),
                             impulse_abs_axis=(abs(force).sum(0)*assignment["step"]).tolist(),
                             joint_ticks=int(joint.sum()), joint_179=int(joint[179]),
                             joint_touch=int((joint & events["touch"][:, 0]).sum()))
            yield dict(fixture=name, trial=key, partners_json=canonical(entry["partners"]),
                       **dict(flatten(dict(setup=table["setup"], **additions,
                                           **{k: v for k, v in entry.items() if k != "partners"}))))


def export(root, destination):
    rows = list(summarize(root))
    check(len(rows) == 890, "incomplete study")
    keys = ["fixture", "trial"]
    keys += sorted(set().union(*(r.keys() for r in rows))-set(keys))
    with destination.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(len(rows), len(keys), digest(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    export(args.recording, args.csv)
