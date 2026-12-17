"""Descriptive A6a supplements from completed records. No gates or selection."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_armature import canonical, read
from scripts.mirror_archive import expand
from scripts.mirror_bench import SIDES
from scripts.mirror_effect import bit_equal
from scripts.mirror_topology import compare
from scripts.mirror_plan import LATE, SEEDS, inventory, rig
from scripts.mirror_score import AGES, evaluate, events, rates, trial
from scripts.mirror_study import label, lock
from scripts.revisit_record import unpack
from src.indicator_body import check
from src.mirror import mirror
from src.mirror_body import DT, model


def table(dest, name, rows):
    keys = dict.fromkeys(k for r in rows for k in r)
    with (dest/(name+".csv")).open("x", newline="") as f:
        writer = csv.DictWriter(f, list(keys))
        writer.writeheader()
        writer.writerows(rows)


def breakdown(full, other):
    """Exact symmetric decomposition of net effects per query, movement rate × yield."""
    a, b = rates(full), rates(other)
    d = a["calendar"]-b["calendar"]
    v, w = (x["moves"]/x["queries"] for x in (full, other))
    x, y = a["conditional"], b["conditional"]
    if x is None or y is None:
        return dict(total=d, vigor=None, selection=None)
    amount = (v-w)*(x+y)/2
    allocation = (x-y)*(v+w)/2
    check(abs(d-amount-allocation) < 1.e-13, "rate decomposition")
    return dict(total=d, vigor=amount, selection=allocation)


def physics(id_, life):
    """True moment, work, speed and contacts in each half of the physical clock."""
    f = life.physical
    v = np.vstack([life.birth[-1, 6:12], f[:-1, 6:12]])[:, [0, 4]]
    for j, age in enumerate(AGES):
        sl = slice(j*LATE*2, (j+1)*LATE*2)
        for k, joint in enumerate(("pan", "roll")):
            motor = f[sl, (16, 20)[k]]
            on = f[sl, 14+k]
            speed = v[sl, k]
            physical = f[sl, 22+k]
            y = life.live[sl.start//2:sl.stop//2, k]
            yield dict(**id_, age=age, joint=joint, substeps=len(motor),
                       commanded_positive=int((on > 0).sum()), commanded_negative=int((on < 0).sum()),
                       drive_Nms=DT*abs(on).sum(), moment_Nms=DT*abs(motor).sum(),
                       maximum_moment_Nm=max(abs(motor)), peak_speed_rad_s=max(abs(speed)),
                       work_J=DT*(motor*speed).sum(), absolute_work_J=DT*abs(motor*speed).sum(),
                       low_rad=min(physical), high_rad=max(physical), maximum_count=max(abs(y)),
                       positive=int((y >= 73).sum()), negative=int((y <= -73).sum()),
                       at_limit=int((abs(motor) >= 1.).sum()))


def confidence(id_, job, data):
    """All query opportunities, including empty windows. Always use side A as live."""
    ev = events(job, data)
    net = np.zeros(len(data["ticks"]), int)
    moves = np.zeros_like(net)
    net[ev["idx"]] = ev["net"]
    moves[ev["idx"]] = ev["pulse"]
    gates = (data["previous"] >= 5).astype(int) @ np.array([1, 2])
    for k, age in enumerate(AGES):
        q = data["ticks"]
        for s, case in enumerate(("neither", "live_only", "tape_only", "both")):
            take = (gates == s) & ((q >= LATE) == k) & (q+216 < len(data["live"]))
            yield dict(**id_, age=age, licensed=case, queries=int(take.sum()),
                       movements=int(moves[take].sum()), net=int(net[take].sum()),
                       favorable=int((net[take] > 0).sum()), unfavorable=int((net[take] < 0).sum()))


def measurements(counts):
    """Keep raw error sums distinct from the corresponding mean errors."""
    values = rates(counts)
    row = {("sum_"+k if k in values else k): v for k, v in counts.items()}
    check(len(row) == len(counts) and not row.keys() & values.keys(), "ambiguous columns")
    return dict(**row, **values)


def csvrows(baseline):
    """Independent units remain births. Each row uses one A/B labeling only."""
    for (birth, kind, mode), counts in baseline.items():
        values = measurements(counts)
        fields = {}
        if kind == "free" and mode == "intact":
            for name in SIDES[2:]:
                fields["inverse_"+name] = 1-values["identity_"+name]
        yield dict(birth=birth, kind=kind, mode=mode, **values, **fields)


def confirm(root, analysis, dest):
    # A score file is created only after all lives matched their independent repeats.
    last = read(analysis/"late.json")
    first = read(analysis/"early.json")
    replications = read(analysis/"replications.json")
    raw = {k: [] for k in AGES}
    collapsed = {k: defaultdict(Counter) for k in AGES}
    trajectories, body, states, sensitivity, force, direction = [], [], [], [], [], []
    for seed in SEEDS:
        intact = mirror(seed)
        for code in (0, 1):
            m = model(rig(code))
            name = label(seed, code)
            manifest, receipts = lock(root, seed, code)
            check(canonical(receipts) == canonical(replications[name]), "receipt drift")
            lines = (analysis/(name+".jsonl")).read_text().splitlines()
            pairs = {}
            for job, meta, text in zip(inventory(seed), manifest["lives"], lines, strict=True):
                record = json.loads(text)
                check(record["name"] == job.name and seed == record["seed"] and
                      code == record["code"] and record["mode"] == job.variant and
                      record["kind"] == job.kind and record["wire"] == job.wire and
                      record["side"] == job.side, "job drift")
                if job.kind in ("sender", "root"):
                    continue
                key = (seed, job.kind, job.variant)
                for age in AGES:
                    raw[age].append((*key, record[age]))
                    if not job.side:
                        collapsed[age][key].update(record[age])
                if job.side:
                    prior = pairs[key, job.wire]
                    check(record["raw"]["physical"] == prior["raw"]["physical"],
                          "different relabeled body")
                    for age in AGES:
                        for k, z in record[age].items():
                            check(np.isclose(z, prior[age][k], atol=1.e-11, rtol=1.e-13),
                                  "different relabeled count "+k)
                    continue
                pairs[key, job.wire] = record
                a, b = job.world.cable
                run = dict(birth=seed, posts=code, wire=job.wire, first=a, second=b)
                info = dict(**run, kind=job.kind, mode=job.variant)
                mech = record["mechanics"]
                force.append(dict(**info, hits=mech["contact_steps"], peak_N=mech["contact_peak"],
                                  impulse_Ns=mech["contact_impulse"],
                                  drive_Nms=sum(mech["command_dose"]),
                                  torque_Nms=sum(mech["effort"][::4]),
                                  work_J=sum(mech["absolute_work"][::4]),
                                  saturated=sum(mech["at_limit"]), censored=record["censored"],
                                  clipped=record["unclosed"]))
                for age in AGES:
                    c = record[age]
                    direction.append(dict(**info, age=age, **measurements(c)))
                if job.kind != "free" or job.variant != "intact":
                    continue
                f, dense = meta["file"], meta["dense"]
                data = unpack(root/name/f["path"], f["digest"])
                ready = trial(job, data)
                check(all(canonical(ready[k]) == canonical(record[k]) for k in ready),
                      "changed score")
                life, _, rt = expand(m, job, intact, data)
                fields = unpack(root/name/dense["path"], dense["digest"])
                bit_equal(fields["settling"], life.birth, "settling")
                bit_equal(fields["physical"], life.physical, "physical")
                bit_equal(fields["graded"], rt.trace.reshape(len(life.live), -1), "sentinels")
                checked = compare(intact, life.currents, life.packed)
                trajectories.append(dict(**run, spike_checks=checked,
                                         rational_readouts=sum(record["checks"]),
                                         discrepancies=record["decision_errors"],
                                         smallest_forecast_margin=record["margin"][0],
                                         smallest_reliability_margin=record["margin"][1],
                                         **{"raw_"+k: v for k, v in record["raw"].items()}))
                body.extend(physics(run, life))
                states.extend(confidence(run, job, data))
                del life, fields, data, rt
            print("verified", name, flush=True)
    # JSON object keys are strings on disk. In memory birth IDs are integers.
    # Compare exact structured values after the same conversion on both sides.
    check(json.loads(canonical(evaluate(raw["late"]))) == last and
          canonical(evaluate(raw["early"])["cases"]) == canonical(first), "aggregate drift")
    dest.mkdir()
    for age in AGES:
        table(dest, age, list(csvrows(collapsed[age])))
        for seed in SEEDS:
            full = collapsed[age][seed, "free", "intact"]
            for (s, kind, mode), counts in collapsed[age].items():
                if s == seed and kind == "free" and mode != "intact":
                    sensitivity.append(dict(birth=s, age=age, against=mode,
                                            **breakdown(full, counts)))
    table(dest, "joints", body)
    table(dest, "states", states)
    table(dest, "actuation", force)
    table(dest, "assignment", direction)
    table(dest, "decomposition", sensitivity)
    table(dest, "checks", trajectories)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "analysis", "dest"):
        parser.add_argument(key, type=Path)
    confirm(**vars(parser.parse_args()))
