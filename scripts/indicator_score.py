"""Validate the complete A3b archive before testing any registered decision."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from src.indicator_body import check
from .indicator_audit import same
from .indicator_metrics import autonomous, test_panel
from .indicator_record import (
    ANCHORS, CASES, DOSES, LATE, LENGTH, SEEDS, canonical, digest, load, plan, write,
)
from .indicator_study import allocations, case_files, config, verify_graph


def receipt(path, kind, parent, cfg, stamp, hashes):
    report = json.loads(path.read_text())
    check(report["operation"] == kind and report["parent"] == parent, "unlinked receipt")
    check(report["freeze"] == stamp and report["files"] == hashes, "failed provenance")
    check(canonical(report["plan"]) == canonical(asdict(cfg)), "different embodiment")
    timing = report["resources"]
    check(timing["jobs"].keys() == hashes.keys(), "unaccounted jobs")
    values = [timing[x] for x in ("wall", "cpu", "peak")] + list(timing["jobs"].values())
    check(all(np.isfinite(v) and v > 0 for v in values), "missing resource measurements")
    check(timing["peak_units"] == ("bytes" if timing["platform"] == "darwin" else "KiB"),
          "peak memory units")
    result = digest(path)
    check(result != parent, "duplicated receipt")
    return result


def archive(root, pilot):
    manifest = config(root, pilot)
    stamp = digest(root/"freeze.json")
    files = {}
    assigned = allocations(pilot)
    check({p.name for p in root.iterdir() if p.is_dir()} ==
          {"graphs"} | {f"{s}-{i}" for s, i in assigned}, "unexpected enrollment")
    for s, i in assigned:
        cfg = plan(s, i)
        key = f"{s}-{i}"
        directory = root/key
        check({x.name for x in directory.iterdir()} ==
              {"record.json", "verify.json", *case_files()}, "missing or extra record")
        for case in CASES:
            verify_graph(root, manifest, cfg, case)
        hashes = {k: digest(directory/k) for k in case_files()}
        receipts = {}
        for kind in ("record", "verify"):
            p = directory/(kind+".json")
            receipts[kind] = receipt(p, kind, receipts.get("record"), cfg, stamp, hashes)
        files[key] = receipts
    return dict(freeze=stamp, files=files)


def evaluate(directory, cfg):
    free = {}
    for case in CASES:
        sample = load(directory/(case+".npz"))
        free[case], state = autonomous(cfg, case, sample)
        if case == "intact":
            tape, original = sample, state
        if case == "frozen":
            motor_zero = sample["arm_physics"]
        if case == "no_return":
            same(sample["arm_physics"], motor_zero, "frozen versus read suppression")
        if case in ("zero", "no_motor", "no_exploration"):
            check(not sample["arm_torque"].any(), "movement without initiation")
    probes = []
    for t in ANCHORS:
        data = load(directory/f"at-{t}.npz")
        probes.append(test_panel(cfg, tape, original, t, data))
        del data
    return dict(free=free, probes=probes)


def sum_rows(rows):
    return np.sum(np.asarray(rows, dtype=np.int64), axis=0).tolist()


def by_seed(items):
    """No repeated-opportunity inference. Strict comparisons use integer thirds."""
    check(len(items) == 5 and all([p["anchor"] for p in row["probes"]] ==
                                 list(ANCHORS) for row in items), "incomplete birth")
    free = [row["free"] for row in items]
    lives = [item["intact"] for item in free]
    hits = {k: sum(v[k]["late"]["hits"] for v in free) for k in CASES}
    late_n = len(items)*(LENGTH-LATE)
    controls = ("no_return", "frozen", "rotate_body", "rotate_contact", "rotate_effect")
    beats = {k: hits["intact"] > hits[k] for k in CASES if k != "intact"}
    renewal = all(sum(x > 0 for x in v["late"]["intent"]) >= 3 and
                  sum(x > 0 for x in v["late"]["pads"]) >= 3 and v["late"]["switches"] >= 4
                  for v in lives)
    use = 2*hits["intact"] > late_n and all(beats[k] for k in controls)
    touch = all(beats[k] for k in ("single", "early", "proprioception"))
    complete = all(all(v["terminal"]) for v in lives)
    sample = [p for row in items for p in row["probes"]]
    marks = {k: sum_rows([p["marks"][k] for p in sample]) for k in sample[0]["marks"]}
    conditions = [{k: sum_rows([p["curve"][dose][k] for p in sample])
                   for k in sample[0]["curve"][dose]} for dose in DOSES]
    paired = marks["paired"]
    check(paired == conditions[3]["agent"] and paired[0] == 360, "target panel")
    check(all(row["agent"][0] == 360 for row in conditions), "short dose panel")
    available = all(p["cert_all"] and p["neutral"] and p["exchange"] and not p["absent"]
                    for p in sample)
    changed = sum(p["changed"] for p in sample)
    retained = sum(p["retained"] for p in sample)
    pursuit = sum(p["elective"] for p in sample)
    def majority(record):
        return 2*record[1] > record[0] > 0
    guards = ("no_info", "donor", "effect_block", "serial", "unpaired", "orient",
              "direct", "repeat", *(f"constant_{i}" for i in range(5)))
    gain = {k: paired[-1] > marks[k][-1] for k in guards}
    keep, move = conditions[-1]["old"], conditions[-1]["moved"]
    coverage = keep[0] == 90 and move[0] == 270
    reuse = (available and coverage and changed > 0 and 5*retained >= 4*len(sample)
             and 2*paired[-1] > 3*paired[0] and majority(keep) and majority(move)
             and all(gain.values()) and majority(marks["displayed"])
             and marks["displayed"][-1] > marks["conflict"][-1])
    recent = marks["recent"][0] == 270 and majority(marks["recent"])
    prefer = (pursuit >= 3 and marks["new_aim"][0] == 24*pursuit
              and majority(marks["new_aim"]) and paired[-1] > marks["no_keep"][-1])
    fast = all(conditions[n]["agent"][-1] > conditions[n]["factored"][-1] for n in (1, 3))
    longer = all(conditions[n]["agent"][-1] > conditions[n]["short"][-1] for n in (1, 3))
    margin = min(min(case["margin"] for item in free for case in item.values()),
                 min(p["margin"] for p in sample))
    nominal = dict(renewal=renewal, use=use, complete=complete, touch=touch, available=available,
                   reuse=reuse, recent=recent, preference=prefer, speed=fast, longer=longer,
                   combined=renewal and use and reuse and recent and prefer)
    # A margin below the specified band requires separate reference checks.
    return dict(gates=nominal, margin=margin, review_required=margin < 1e-11, beats=beats,
                gain=gain, hits=hits, changes=changed, retention=retained, preferences=pursuit,
                marks=marks, doses=conditions)


def cohort(records):
    seeds = {str(s): by_seed([records[f"{s}-{i}"] for i in range(5)]) for s in SEEDS}
    gates = {name: all(row["gates"][name] for row in seeds.values())
             for name in seeds[str(SEEDS[0])]["gates"]}
    return dict(seeds=seeds, passes=gates,
                review_required=any(row["review_required"] for row in seeds.values()))


def score(root, pilot=False, verify=False):
    provenance = archive(root, pilot)
    outcomes = {}
    for s, i in allocations(pilot):
        key = f"{s}-{i}"
        outcomes[key] = evaluate(root/key, plan(s, i))
    combined = None if pilot else cohort(outcomes)
    report = dict(**provenance, pilot=pilot, results=outcomes, cohort=combined)
    target = root/("check.json" if verify else "report.json")
    write(target, report)
    if verify:
        check(digest(target) == digest(root/"report.json"), "score disagreement")
    print(digest(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    score(args.root, args.pilot, args.verify)
