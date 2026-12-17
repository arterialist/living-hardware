"""Mechanical calibration only. Never instantiate a network or a hardware interface."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import resource
import sys
import time

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.armature_trace import (
    ACT, ARM_KEY_COLS, NAMES, decode, equal, identifier, inspect, merge, run, snapshot,
)
from scripts.calibrate_indicator import BLOCKED, hash_file, manifest
from src.controllable_body import AXES, TAU, Armature, Leads, filtered_model, filtered_xml
from src.indicator_body import COUNT, DT, FIXTURES, KEY_UNIT, LOAD_UNIT, MOTOR, SENSOR, WIRE, check

WIDTHS = (1, 4, 8, 16, 32, 48, 64, 80, 96, 112, 120, 128, 144, 160, 180, 200, 240, 300)
CABLES = tuple((a*i, b*j) for a, b in permutations((1, 2)) for i, j in product((-1, 1), repeat=2))
LEADS = (1, 2, 3, 0)
SETUPS = (*FIXTURES, BLOCKED)
N = 600
AT = 75


def pulse(index, width=180):
    x = np.zeros((N, 4), np.uint8)
    x[:width, index] = 1
    return x


def first(x):
    hit = np.flatnonzero(x)
    return int(hit[0]) if len(hit) else None


def onset(y):
    return [first(row) for row in y.T]


def levels(x):
    q = decode(x)
    return dict(stretch=np.stack((-q[:, AXES], q[:, AXES]), 2).reshape(-1, 4) > 32,
                key=q[:, 6:10]*KEY_UNIT > .002, dial=q[:, 10:14]*COUNT > .12,
                touch=(q[:, 14:15]*LOAD_UNIT > .15))


def latencies(values):
    rows = {}
    for key, active in values.items():
        edges = np.diff(active.astype(int), axis=0)
        rows[key] = dict(first=onset(active),
                         last=[int(len(active)-1-np.argmax(x[::-1])) if x.any() else None
                               for x in active.T],
                         rises=((edges > 0).sum(0)+active[0]).tolist(),
                         count=active.sum(0).tolist(), final=active[-50:].sum(0).tolist(),
                         at179=active[179].astype(int).tolist())
    return rows


def evaluation(record, silent, command):
    """Report step indices. The latch to the receptor is one additional tick."""
    s = record["samples"]
    measured = levels(s[:, SENSOR])
    raw = dict(key=first(s[:, 6+command] > .002), dial=first(s[:, 10+command] > .12),
               touch=first(s[:, 14] > .15))
    a = s[:, :6]
    b = silent["samples"][:, :6]
    motion = first((a != b).any(1))
    encoded = first((decode(s[:, SENSOR])[:, :6] !=
                     decode(silent["samples"][:, SENSOR])[:, :6]).any(1))
    correct = np.eye(4, dtype=bool)[command]
    hit = np.logical_and.reduce([(measured[k] == correct).all(1)
                                for k in ("stretch", "key", "dial")])
    return dict(analog=raw, first_moment=first(np.any(s[:, [29, 32]] != 0., axis=1)),
                first_pose=motion, first_count=encoded, first_joint=first(hit),
                loaded_joint=first(hit & measured["touch"][:, 0]),
                loaded_at179=bool(measured["touch"][179, 0]), hit_at179=bool(hit[179]),
                released=not any(x[-50:].any() for k, x in measured.items() if k != "touch"),
                final_any=any(x[-50:].any() for x in measured.values()),
                peak_angle=float(s[:, 10+command].max()), key_any=bool(measured["key"].any()),
                moment_active=bool(s[:, ACT].any()))

def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, data):
    with path.open("x") as f:
        f.write(canonical(data)+"\n")


def read(path):
    return json.loads(path.read_text())


def fingerprint():
    files = ("FREE_MOVEMENT.md", "MECHANICAL_CHECKS.md", "CONTACT_REPORT.md", "src/controllable_body.py",
             "scripts/armature_trace.py", "scripts/calibrate_armature.py",
             "tests/test_armature.py")
    return dict(prior=manifest(), sources={f: hash_file(ROOT/f) for f in files}, samples=NAMES,
                xml=[sha256(filtered_xml(setup).encode()).hexdigest() for setup in SETUPS],
                step=DT, tau=TAU, widths=WIDTHS, cable=CABLES, lead=LEADS, observation=N, fork=AT,
                measured=mj.__version__)


def checked_archive(path, data, save):
    if save:
        with path.open("xb") as f:
            np.savez_compressed(f, **{k: np.asfortranarray(v) if v.ndim == 2 else v
                                      for k, v in data.items()})
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == set(data) and len(archive.files) == len(data), "record fields")
        for key, v in data.items():
            a = archive[key]
            check(a.shape == v.shape and a.dtype == v.dtype and a.tobytes() == v.tobytes(),
                  "changed sample "+key)
    return hash_file(path)


class Recorder:
    def __init__(self, path, body, save):
        self.folder = path
        self.save = save
        if save:
            path.mkdir()
        self.body = body
        self.summary = {}
        self.birth = checked_archive(self.folder/"settling.npz", vars(body.settling), save)

    def add(self, key, d, cable=MOTOR, wire=WIRE, **extra):
        check(key not in self.summary, "collision")
        measures = inspect(self.body, d, cable, wire)
        measures["dose"] = d["motor"].sum(0).tolist()
        measures["events"] = latencies(levels(d["samples"][:, SENSOR]))
        measures.update(extra)
        measures["digest"] = identifier(d)
        measures["file"] = checked_archive(self.folder/f"{key}.npz", d, self.save)
        measures["cable"] = list(cable)
        measures["wire"] = list(wire)
        self.summary[key] = measures
        return measures

    def finish(self):
        check({f.name for f in self.folder.iterdir()} ==
              {"settling.npz", *(k+".npz" for k in self.summary)}, "unexpected tests")
        return dict(settling=self.birth, cases=self.summary)


def same(a, b, reason, *, electrical=True):
    for k in a:
        if electrical or k != "motor":
            equal(a[k], b[k], reason+" "+k)


def contrast(a, b):
    x, y = a["samples"], b["samples"]
    return dict(first_torque=first(np.any(x[:, [29, 32]] != y[:, [29, 32]], axis=1)),
                first_position=first(np.any(x[:, :6] != y[:, :6], axis=1)),
                first_indicator=first(np.any(x[:, 10:14] != y[:, 10:14], axis=1)),
                peak_indicator=float(abs(x[:, 10:14]-y[:, 10:14]).max()),
                difference_at179=(x[179, 10:14]-y[179, 10:14]).tolist())

def switched(body, log):
    stimulus = np.zeros((1200, 4), np.uint8)
    for i in range(4):
        stimulus[i*300:i*300+180, i] = 1
    origin = body.branch()
    origin.leads = Leads(wire=LEADS)
    source = run(origin.branch(), stimulus)
    log.add("source", source, wire=LEADS)
    deflection = np.vstack([source["before"][6:10], source["samples"][:-1, 6:10]])
    off = np.zeros_like(stimulus)
    dark = np.zeros_like(deflection)
    switches = (np.arange(1200)//150 % 2 == 0)[:, None].astype(np.uint8)
    isolated = [(f"lead-{k}", off+row, deflection) for k, row in enumerate(np.eye(4, dtype=np.uint8))]
    panels = {}
    for condition, motor in (("quiet", off), ("active", np.roll(stimulus, 1, 1))):
        for mode, linked, foreign in (("off", off, dark), ("live", 1-off, deflection),
                                      ("external", off, deflection), ("mixed", off+switches, deflection),
                                      *isolated):
            z = run(origin.branch(), motor, linked, foreign)
            if mode == "off":
                reference = z
            else:
                equal(z["external"][0], source["before"][6:10], "donor latch")
                equal(z["external"][1:], source["samples"][:-1, 6:10], "donor delay")
            d = log.add(condition+"-"+mode, z, wire=LEADS)
            d["isolated"] = bool(
                np.array_equal(z["samples"][:, ARM_KEY_COLS], reference["samples"][:, ARM_KEY_COLS])
                and np.array_equal(z["contacts"], reference["contacts"])
                and np.array_equal(z["final"][:10], reference["final"][:10]))
            changed = z["samples"][:, 10:14] != reference["samples"][:, 10:14]
            d["response"] = changed.any(0).tolist()
            if mode == "external":
                panels[condition] = z
            if mode.startswith("lead-"):
                active = int(mode[-1])
                baseline = panels[condition]["samples"][:, 10:14]
                altered = (z["samples"][:, 10:14] != baseline).any(0)
                d["single_effect"] = np.array_equal(altered, np.arange(4) == LEADS[active])
    same_dials = np.r_[10:14, 25:29, 35:43, 52:56]
    log.summary["active-external"]["same_dials"] = np.array_equal(
        panels["quiet"]["samples"][:, same_dials], panels["active"]["samples"][:, same_dials]
    ) and np.array_equal(panels["quiet"]["final"][10:], panels["active"]["final"][10:])


def forks(body, log, command, full):
    base = body.branch()
    train = pulse(command)
    early = run(base, train[:AT])
    equal(early["end"], snapshot(base), "missing fork state")
    check(np.any(base.data.act), "no residual current for comparison")
    for case in ("unchanged", "omit", "delay", "opposite"):
        x = train.copy()
        if case != "unchanged":
            x[AT:AT+60] = 0
        if case == "delay":
            x[180:240, command] = 1
        if case == "opposite":
            x[AT:AT+60, command ^ 1] = 1
        if case in ("delay", "opposite"):
            check(x.sum() == train.sum(), "unmatched dose")
        z = merge(early, run(base.branch(), x[AT:]))
        if case == "unchanged":
            same(full, z, "changed trajectory on intact copy")
        gap = contrast(full, z)
        if case != "unchanged":
            check(gap["first_torque"] == AT+1 and gap["first_position"] == AT+2, "fork timing")
            equal(full["samples"][:AT+1, :15], z["samples"][:AT+1, :15], "early sensory change")
        log.add(f"fork-{command}-{case}", z, compared=gap)
        equal(early["end"], snapshot(base), "mutation of original")
    working = body.branch()
    prefix = run(working, train[:179])
    again = merge(prefix, run(working.branch(), train[179:]))
    same(full, again, "loaded clone")
    log.add(f"loaded-{command}", again, fork_contacts=int(full["samples"][178, 46]))
    up = run(working, train[179:180])
    opposed = train.copy()
    opposed[180:240] = 1
    z = merge(merge(prefix, up), run(working, opposed[180:]))
    same(full, z, "co-contraction", electrical=False)
    log.add(f"opposed-{command}", z)


def trials(base, log):
    quiet = run(base.branch(), pulse(0, 0))
    log.add("quiet", quiet)
    standard = []
    for i in range(4):
        for width in WIDTHS:
            data = run(base.branch(), pulse(i, width))
            log.add(f"single-{i}-{width}", data, single=evaluation(data, quiet, i))
            if width == 120:
                matched = data
            if width == 180:
                standard.append(data)
        sparse = pulse(i, 240)
        sparse[1::2] = 0
        z = run(base.branch(), sparse)
        log.add(f"spaced-{i}", z, single=evaluation(z, quiet, i), compared=contrast(matched, z))
    for pattern in range(1, 16):
        request = np.zeros((N, 4), np.uint8)
        request[:180] = (pattern >> np.arange(4)) & 1
        d = run(base.branch(), request)
        if request[0].sum() == 1:
            same(standard[int(request[0].argmax())], d, "repeated command")
        log.add(f"mix-{pattern}", d)
    for i, j in permutations(range(4), 2):
        request = pulse(i)
        request[180:360, j] = 1
        data = run(base.branch(), request)
        log.add(f"turn-{i}-{j}", data)
    for i, full in enumerate(standard):
        forks(base, log, i, full)
    for k, cable in enumerate(CABLES):
        for j in range(4):
            branch = base.branch()
            branch.leads = Leads(cable)
            observed = run(branch, pulse(j))
            axis = cable[j//2]
            target = 2*(abs(axis)-1)+(j%2 ^ int(axis < 0))
            same(observed, standard[target], "cable mapping", electrical=False)
            log.add(f"motor-{k}-{j}", observed, cable=cable, target=target)
    switched(base, log)

def issues(info):
    """Separate instrumentation checks from three-channel mechanical success."""
    return [k for k, fail in (
        ("collision", info["unexpected"]), ("clearance", info["clearance"] <= 0),
        ("joint", info["arm_limit"]), ("torque", info["moment"] > 3.5),
        ("support", info["support_clipped"]), ("gauge", info["pressure_error"] > 1e-10),
        ("motion", info["motion_error"] > 1e-12)) if fail]


def results(entries, stiff=False):
    """No case exclusion. Separate mechanical validation from observed reachability."""
    boundaries = {}
    errors = {}
    for key, info in entries.items():
        problems = issues(info)
        if "single" in info and any(i != int(key.split("-")[1]) for i in info["partners"]):
            problems.append("other key")
        if "isolated" in info and not info["isolated"]:
            problems.append("coupling")
        if "single_effect" in info and not info["single_effect"]:
            problems.append("isolated lead")
        if "-external" in key and not all(info["response"]):
            problems.append("inert external input")
        if problems:
            errors[key] = problems
    boundaries["failures"] = errors
    if not stiff:
        boundaries["single"] = [entries[f"single-{i}-180"]["single"] for i in range(4)]
        boundaries["brief"] = [entries[f"single-{i}-1"]["single"] for i in range(4)]
        boundaries["dials"] = entries["active-external"]["same_dials"]
        boundaries["passed"] = bool(
            not errors and boundaries["dials"]
            and all(u["hit_at179"] and u["released"] for u in boundaries["single"])
            and all(u["moment_active"] and not u["key_any"] for u in boundaries["brief"]))
    return boundaries


def execute(root, mode):
    start = time.perf_counter(), time.process_time()
    save = mode == "record"
    if save:
        root.mkdir()
        write(root/"assignment.json", fingerprint())
    check(canonical(fingerprint()) == canonical(read(root/"assignment.json")), "source drift")
    out = {}
    for k, setup in enumerate(SETUPS):
        body = Armature(filtered_model(setup))
        stiff = k == len(FIXTURES)
        label = "stiff" if stiff else f"rig{k}"
        log = Recorder(root/label, body, save)
        if stiff:
            quiet = run(body.branch(), pulse(0, 0))
            log.add("quiet", quiet)
            for i in range(4):
                trial = run(body.branch(), pulse(i))
                log.add(f"single-{i}-180", trial, single=evaluation(trial, quiet, i))
        else:
            trials(body, log)
        check(len(log.summary) == (5 if stiff else 177), "unexpected mechanical coverage")
        output = log.finish()
        output["evaluation"] = results(log.summary, stiff)
        output["setup"] = asdict(setup)
        path = root/f"{label}.json"
        if save:
            write(path, output)
        check(canonical(output) == canonical(read(path)), "mechanical summary drift")
        out[label] = hash_file(path)
        print(mode, label, len(log.summary), out[label], flush=True)
    body_hash = hash_file(root/"assignment.json")
    receipt = dict(operation=mode, files=out, source=body_hash, wall=time.perf_counter()-start[0],
                   cpu=time.process_time()-start[1], rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   unit="bytes" if sys.platform == "darwin" else "KiB")
    if not save:
        other = read(root/"record.json")
        check(other["operation"] == "record" and other["files"] == out
              and other["source"] == body_hash, "unverified record")
        receipt["original"] = hash_file(root/"record.json")
    write(root/(mode+".json"), receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("record", "verify"))
    args = parser.parse_args()
    execute(args.root, args.mode)
