"""C1 simulated physical calibration. This driver never creates a brain or opens a device."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import platform
import resource
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.indicator_body import (
    ARM, ASSET, CLEARANCE, COIL, CONTACTS, CONTACT_FIELDS, COUNT, DRIVES, DT, FIELDS,
    FIXTURES, FORCE, GAIN, KEY_UNIT, LOAD_UNIT, POINT, SENSOR, STEPS, WIRE,
    Instrument, Setup, check, encode, instrument_xml, mechanics, plugs,
)

DRIVE = np.eye(5, 4, dtype=np.uint8)  # fifth row silent
ALT = (2, 0, 3, 1)
BLOCKED = Setup(gap=.027, arm_spring=20., key_spring=180.)
ARM_AND_KEYS = np.r_[0:10, 14:25, 29:35, 43:48]


def hash_file(file):
    return sha256(file.read_bytes()).hexdigest()


def manifest():
    files = [Path(__file__).resolve(), ROOT/"src"/"indicator_body.py",
             ROOT/"src"/"somatic_body.py", ROOT/"src"/"contingency_body.py",
             ROOT/"INSTRUMENT.md", ROOT/"tests"/"test_indicator.py",
             ASSET, *sorted((ASSET.parent/"assets").glob("*.stl"))]
    return dict(source={str(f.relative_to(ROOT)): hash_file(f) for f in files},
                python=sys.version, numpy=np.__version__, mujoco=mujoco.__version__,
                platform=platform.platform(), timestep=DT, steps=STEPS, alternate=ALT,
                commands=DRIVE.tolist(), columns=FIELDS, contacts=CONTACT_FIELDS,
                layouts=[asdict(s) for s in (*FIXTURES, BLOCKED)])


def indices(condition):
    return np.flatnonzero(condition).tolist()


def endpoint(q):
    angles = q[list(DRIVES)]
    posture = np.column_stack((-angles, angles)).ravel() > 32
    return dict(posture=indices(posture), key=indices(q[6:10]*KEY_UNIT > .002),
                dial=indices(q[10:14]*COUNT > .12), touch=bool(q[14]*LOAD_UNIT > .15))


def arrival(samples, target, effect):
    def first(x):
        k = indices(x)
        return k[0] if k else None
    return [first(samples[:, 14] > .15), first(samples[:, 6+target] > .002),
            first(samples[:, 10+effect] > .12)]


def correct(value, command, wire):
    on = [] if command == 4 else [command]
    return value == dict(posture=on, key=on, dial=[wire[j] for j in on], touch=bool(on))


def equal_physics(a, b):
    for x, y in ((a.samples[:, ARM_AND_KEYS], b.samples[:, ARM_AND_KEYS]),
                 (a.q_final[:10], b.q_final[:10]), (a.contacts, b.contacts)):
        check(np.array_equal(x, y), "indicator changed arm or key dynamics")


class Recorder:
    """Store all substeps, including silent, unwanted, early and multi-contact cases."""
    def __init__(self, body):
        self.tip, self.keys = body.tip, body.keys
        self.model = body.model
        self.trials, self.summary = [], []
        self.add(body.birth, "birth")

    def add(self, obs, label, wire=WIRE, command=4, prior=None):
        table, contacts = obs.samples, obs.contacts
        check(len(contacts) == int(table[:, CONTACTS].sum()), "missing contact")
        check(np.array_equal(encode(table[-1, SENSOR]), obs.sensors), "transducer clock")
        check(np.array_equal(table[:-1, 6:10][:, plugs(wire)], table[1:, COIL]),
              "wrong transducer lead")
        if prior is not None:
            check(np.array_equal(prior.samples[-1, 6:10][plugs(wire)], table[0, COIL])
                  and np.array_equal(prior.q_final, table[0, :14]), "branch state")
        check(np.max(np.abs(table[:, 35:39]-table[:, COIL])) < 1e-13 and
              np.all(table[:, [29, 32]] == obs.torque), "unexpected clipping or impedance")
        g1, g2 = contacts[:, 1], contacts[:, 2]
        valid = ((g1 == self.tip) & np.isin(g2, self.keys)) | (
                 (g2 == self.tip) & np.isin(g1, self.keys))
        check(np.all(contacts[:, 3] >= 0.), "tensile normal force")
        touched = (g1 == self.tip) | (g2 == self.tip)
        pressure = np.bincount(contacts[touched, 0].astype(int), weights=contacts[touched, 3],
                               minlength=len(table))
        endpoint_state = endpoint(obs.sensors)
        flags = [(int(k), int(j)) for k, j in zip(g1[~valid], g2[~valid])]
        outside = ((table[:, 6:14] < self.model.jnt_range[6:, 0]) |
                   (table[:, 6:14] > self.model.jnt_range[6:, 1]))
        prepared = dict(label=label, wire=wire, command=command, endpoint=endpoint_state,
                        correct=correct(endpoint_state, command, wire), count=len(table),
                        unwanted=len(flags), partners=sorted(set(flags)), outside=int(outside.sum()),
                        force=float(np.max(pressure)), mean=float(pressure.mean()),
                        impulse=float(pressure.sum()*DT), active=int((pressure > 0).sum()),
                        force_error=float(np.max(abs(pressure-table[:, 14]))),
                        overlap=int((table[:, CONTACTS] > 1).sum()),
                        channels=indices((table[:, 6:10] > .002).any(0)),
                        speed=float(abs(table[:, 15:21]).max()),
                        torque=float(abs(table[:, 29:35]).max()),
                        clearance=float(table[:, CLEARANCE].min()),
                        onset=arrival(table, command, wire[command]) if command < 4 else [])
        self.summary.append(prepared)
        self.trials.append(obs)
        return prepared

    def save(self, folder, name, verify):
        path = folder/(name+".npz")
        evidence = {k: np.stack([getattr(s, k) for s in self.trials])
                    for k in ("torque", "tap", "sensors", "q_final")}
        for k in ("samples", "contacts"):
            parts = [getattr(s, k) for s in self.trials]
            # Column-major order keeps repeated sensor channels together.
            evidence[k] = np.asfortranarray(np.concatenate(parts))
            evidence[k+"_ends"] = np.cumsum([len(a) for a in parts])
        if not verify:
            with path.open("xb") as f:
                np.savez_compressed(f, **evidence)
        with np.load(path, allow_pickle=False) as saved:
            check(set(saved) == set(evidence), "missing physical records")
            for key, value in evidence.items():
                check(saved[key].dtype == value.dtype and saved[key].shape == value.shape and
                      saved[key].tobytes() == value.tobytes(), "replay "+key)
        return dict(digest=hash_file(path), tip=self.tip, keys=self.keys, trials=self.summary)


def tree(body, recorder, depth=3):
    def visit(a, b, prefix, pre, pre_alt):
        for i, command in enumerate(DRIVE):
            plain, moved = a.branch(), b.branch()
            x, y = plain.advance(command), moved.advance(command, wire=ALT)
            label = prefix+str(i)
            recorder.add(x, "plain-"+label, command=i, prior=pre)
            recorder.add(y, "moved-"+label, ALT, i, pre_alt)
            equal_physics(x, y)
            check(abs(x.samples[:, 10:14]-y.samples[:, 10:14][:, ALT]).max() < 1e-12,
                  "different mechanical pointer")
            if len(label) < depth:
                visit(plain, moved, label, x, y)
    visit(body, body, "", body.birth, body.birth)


def passive(body, recorder):
    order = (None, None, 0, None, 1, None, 2, None, 3, None, None, None)
    silent = body.branch()
    sham = []
    for j in range(len(order)):
        idle = silent.advance(DRIVE[4])
        recorder.add(idle, f"silent-{j}")
        sham.append(idle)
    baseline = [silent.branch().advance(command) for command in DRIVE[:4]]
    for i, row in enumerate(baseline):
        recorder.add(row, f"silent-probe-{i}", command=i, prior=idle)
    paired = {}
    for wire in permutations(WIRE):
        arm = body.branch()
        old = body.birth
        for j, key in enumerate(order):
            tap = np.zeros(4) if key is None else np.eye(4)[key]
            row = arm.advance(DRIVE[j%4], wire=wire, tap=tap, connected=False)
            check(not row.torque.any() and not len(row.contacts), "active in passive test")
            check(np.array_equal(row.samples[:, :6], sham[j].samples[:, :6])
                  and np.array_equal(row.samples[:, 14:21], sham[j].samples[:, 14:21])
                  and np.array_equal(row.samples[:, POINT], sham[j].samples[:, POINT]),
                  "taps moved the arm")
            entry = recorder.add(row, f"passive-{j}", wire, j%4, old)
            expected = [] if key is None else [key]
            check(entry["endpoint"] == dict(key=expected, posture=[], touch=False,
                                             dial=[wire[k] for k in expected]),
                  "missing or prolonged passive activation")
            if j >= len(order)-2:
                check(np.array_equal(row.sensors, sham[j].sensors), "unequal sensory tail")
            old = row
        for i, command in enumerate(DRIVE[:4]):
            row = arm.branch().advance(command, wire=wire)
            entry = recorder.add(row, f"probe-{i}", wire, i, old)
            equal_physics(paired.setdefault(i, row), row)
            # Against no taps the springs can retain a sub-count tail in
            # continuous state. Compare actual sensors and keep the raw drift.
            entry["tail_peak"] = float(np.max(abs(baseline[i].samples[:, ARM_AND_KEYS]
                                                  - row.samples[:, ARM_AND_KEYS])))
            check(np.array_equal(row.sensors[:10], baseline[i].sensors[:10]) and
                  row.sensors[14] == baseline[i].sensors[14], "altered opportunity")


def main(folder, verify):
    start = time.perf_counter(), time.process_time()
    if not verify:
        folder.mkdir()
    report = dict(manifest=manifest(), results={})
    for i, setup in enumerate((*FIXTURES, BLOCKED)):
        label = str(i) if i < len(FIXTURES) else "blocked"
        arm = Instrument(mechanics(setup))
        rec = Recorder(arm)
        if label == "blocked":
            tree(arm, rec, 1)
            check(any(not t["correct"] for t in rec.summary[1:]), "insensitive failure check")
        else:
            tree(arm, rec)
            passive(arm, rec)
        value = rec.save(folder, label, verify)
        value["xml"] = sha256(instrument_xml(setup).encode()).hexdigest()
        report["results"][label] = value
        print(label, len(rec.summary), value["digest"], flush=True)
    result = folder/("replay.json" if verify else "calibration.json")
    with result.open("x") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if verify:
        check(hash_file(result) == hash_file(folder/"calibration.json"), "changed calibration")
    print(time.perf_counter()-start[0], time.process_time()-start[1],
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, hash_file(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    main(args.out, args.verify)
