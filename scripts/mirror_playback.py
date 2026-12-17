"""Write measured A6b data for the offline viewer. No path to any active run."""
import argparse
from base64 import b64encode
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from scripts.calibrate_armature import canonical, read, write
from scripts.calibrate_indicator import hash_file
from scripts.mirror_archive import acquire, expand
from scripts.mirror_effect import bit_equal
from scripts.mirror_exchange import instrument, unaltered
from scripts.mirror_record import Life, digest
from scripts.revisit_record import message, unpack
from scripts.twin_cause import (body_at, continuation, first_diff, inspect, intervention, seal,
                                verify_continuation)
from scripts.twin_plan import Case, DEADLINE, ENDPOINT, FRESH, PAIRS, Pair
from scripts.twin_score import decisions, distribution, facts, first_departure, score_pair
from scripts.twin_study import Twins, lock
from src.indicator_body import check
from src.mirror import mirror
from src.mirror_body import COUNT, Rig, model


def array(a, dtype):
    x = np.ascontiguousarray(a, dtype=dtype)
    check(np.isfinite(x).all() and np.array_equal(x, a), "lossy export")
    return dict(data=b64encode(x).decode(), size=x.shape, dtype=dtype)


def placement(position, quaternion):
    return dict(xyz=position.tolist(), rotation=quaternion[[1, 2, 3, 0]].tolist())


def geometry(m):
    """Exact hinge hierarchy. STL vertices in MuJoCo's own local mesh frames."""
    check(not m.jnt_pos.any() and not m.qpos0.any() and (m.body_jntnum <= 1).all()
          and (m.jnt_type == mj.mjtJoint.mjJNT_HINGE).all(), "unsupported body")
    bodies, shapes = [], []
    for i in range(m.nbody):
        j = int(m.body_jntadr[i])
        bodies.append(dict(name=m.body(i).name, parent=int(m.body_parentid[i]), joint=j,
                           axis=m.jnt_axis[j].tolist() if j >= 0 else None,
                           **placement(m.body_pos[i], m.body_quat[i])))
    for i in range(m.ngeom):
        if m.geom_group[i] == 3:
            continue
        k = int(m.geom_dataid[i])
        g = m.geom(i)
        obj = dict(body=int(m.geom_bodyid[i]), id=i, size=g.size.tolist(),
                   **placement(g.pos, g.quat))
        if k >= 0:
            check(m.geom_group[i] == 2 and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH,
                  "unexpected mesh")
            v, f = m.mesh_vertadr[k], m.mesh_faceadr[k]
            vertices = m.mesh_vert[v:v+m.mesh_vertnum[k]]
            triangles = m.mesh_face[f:f+m.mesh_facenum[k]]
            check(triangles.min() >= 0 and triangles.max() < len(vertices), "mesh index")
            obj.update(kind="servo" if m.geom_matid[i] == m.mat("black").id else "case",
                       name=m.mesh(k).name, vertices=array(vertices, "<f4"),
                       triangles=array(triangles, "<u2"))
        else:
            check(g.name in ("table", "post0", "post1", "stem", "bead"), "unknown apparatus")
            obj.update(name=g.name, kind=g.name.rstrip("01"))
        shapes.append(obj)
    return dict(bodies=bodies, shapes=shapes)


def samples(m, initial, movement, encoders):
    """Align geometry to the physical instant sampled by each input, including tick 0."""
    qpos = np.vstack([initial, movement[:-2:2, :6]])
    bit_equal(np.rint(qpos[:, [0, 4]]/COUNT).astype(np.int32), encoders, "pose alignment")
    d, tests = mj.MjData(m), []
    for t in np.unique(np.linspace(0, len(qpos)-1, 25, dtype=int)):
        d.qpos[:] = qpos[t]
        mj.mj_forward(m, d)
        tests.append(dict(at=int(t), positions=d.geom_xpos.tolist(), axes=d.geom_xmat.tolist()))
    return dict(pose=array(qpos, "<f8"), angle=array(encoders, "<i2"), verify=tests,
                mechanics=digest(movement))


def neural(origin, p, rt, action, instrumented=False):
    """Export measured motor, prediction and trust populations. Never impute first reports."""
    bit_equal(rt.spikes(p.bout), action, "motor")
    n = len(action)
    streams = {}
    for name, cells, phase in (("forecasts", p.forecasts, 5),
                               ("reliability", p.reliability, 10 if instrumented else 8)):
        start = phase if origin == 0 else (phase-origin) % 24
        y = rt.spikes(cells).reshape(n, -1, 8).sum(2)
        check(not y[np.arange(n) % 24 != start].any(), "unexpected report")
        streams[name] = dict(at=start+origin, values=array(y[start::24], "|u1"))
    return dict(origin=origin, action=array(action, "|u1"),
                preference=array(rt.spikes(p.preference), "|u1"),
                match=array(rt.spikes(p.match).reshape(n, 4, 2, 4).sum(3), "|u1"),
                support=array(rt.spikes(p.support), "|u1"),
                triggers=array(rt.spikes(p.proposal), "|u1"),
                fired=array(rt.spikes(p.accepted), "|u1"),
                **streams)


def alternative(m, job, p, z, rt, probe, log, mode):
    """Recover the coupled trajectory from the same state and verify the complete seal."""
    inst = instrument(p)
    raw = unaltered(inst, z.currents, rt)
    start = log["p"]+1
    end = log["start"]+DEADLINE+ENDPOINT
    root = inst.p.graph.compile()
    bit_equal(root.run(z.currents[:start]).packed, raw.packed[:start], "parent spikes")
    b = body_at(m, job, z, start)
    fork = intervention(root, inst, z.currents, start, mode)
    report, r = continuation(inst, job, b.branch(), fork, z, start, end, {})
    verify_continuation(job, z, r, b, start, end, raw, mode)
    key = f"{log['start']}_{mode}_"
    bit_equal(seal(r), probe[key+"seal"], "altered history")
    return dict(**samples(m, z.physical[2*start-2, :6], r["physical"], r["live"]),
                **neural(start, inst.p, report, r["action"], True),
                seal=seal(r).tobytes().hex(), end=end)


def jobs(pair):
    return [Case(pair, scene, side) for scene in ("record", "oppose") for side in (0, 1)]


def pilot():
    # Fixed excluded electrical test from TWINS.md. Never pooled into the study.
    pair = Pair(9064, 0, 0, -1, 1, True)
    rig = Rig(True, 3.123, 1.13, .095)
    m = model(rig)
    bank = Twins()
    data, lines, probes, events = {}, {}, {}, []
    for job in jobs(pair):
        p, pending = mirror(job.seed, job.variant), {}
        trial, _, lineage, _ = acquire(m, p, job, bank, pending, {}, perf_counter, steps=14400)
        data[job.name], lines[job.name] = trial, lineage
        if job.exchange:
            z = Life(**{k: pending[k] for k in Life.__annotations__})
            probe = inspect(m, job, p, z, trial)
            probes[job.name] = probe
            events.extend(facts(job, trial, entry, probe) for entry in message(probe["probes"]))
    before = first_departure(pair, data, lines, events)
    return pair, rig, data, probes, dict(receipts=events, initial=before), {}


def event_key(entry, time):
    # Filter by arm first. The earliest paired opportunity has priority when certified.
    return (int(entry["diagnostic"]), int(entry["discord"]), int(entry["start"] == time),
            -entry["start"])


def export(pair, rig, data, probes, row, proof):
    m = model(rig)
    rec, live = [], []
    before = row["initial"]
    for job in jobs(pair):
        p = mirror(job.seed, job.variant)
        trial = data[job.name]
        z, _, rt = expand(m, job, p, trial)
        subject = dict(id=job.name, wiring=job.world.cable, kind=job.variant,
                       **samples(m, z.birth[-2, :6], z.physical, z.live),
                       **neural(0, p, rt, z.action))
        if job.scene == "record":
            rec.append(subject)
            continue
        tape = data[Case(pair, "record", job.donor).name]
        bit_equal(z.other, tape["live"], "wrong recording")
        departure = first_diff(z.action[:, :4], tape["action"][:, :4], 0)
        check(departure == before["time"], "wrong first departure")
        subject.update(separation=first_diff(z.live, data[
            Case(pair, "record", job.side).name]["live"], 0))
        probe = probes[job.name]
        logs = message(probe["probes"])
        facts_by_time = {entry["start"]: facts(job, trial, entry, probe) for entry in logs}
        wanted = [r for r in row["receipts"] if r["scene"] == "oppose" and r["side"] == job.side]
        check(wanted == list(facts_by_time.values()), "wrong evidence order")
        if logs:
            chosen = max(wanted, key=lambda e: event_key(e, departure))
            log = next(r for r in logs if r["start"] == chosen["start"])
            alternatives = {k: alternative(m, job, p, z, rt, probe, log, k)
                            for k in ("intact", "exchange", "omit")}
            subject.update(event=log, evidence=chosen, branches=alternatives)
        subject.update(count=len(logs), discordant=sum(int(e["disagreement"]) for e in logs))
        live.append(subject)
    lookup = {g["name"]: g for g in geometry(m)["shapes"]}
    return dict(pair=asdict(pair), rig=asdict(rig), initial=before, source=proof,
                indices={n: g["id"] for n, g in lookup.items()},
                posts={n: g["xyz"] for n, g in lookup.items() if g["kind"] == "post"},
                live=live, tape=rec, ticks=len(z.action))


def level(row):
    events = [e for e in row["receipts"] if e["scene"] == "oppose"]
    if row["initial"]["certified"]:
        return 5
    if any(e["diagnostic"] for e in events):
        return 4
    if row["initial"]["both"]:
        return 3
    if any(e["discord"] for e in events):
        return 2
    return int(bool(events))


def select(rows):
    """Illustration only. Keep failures in the panel and in the viewer."""
    first = max(range(len(rows)), key=lambda i: level(rows[i]))
    ceiling = max(3, level(rows[first]))
    other = [i for i, row in enumerate(rows) if i != first and level(row) < ceiling]
    for floor in (2, 1, 0):
        counter = next((i for i in other if level(rows[i]) >= floor), None)
        if counter is not None:
            return [first, counter]
    return [first]


def verified(root, analysis):
    """Verify every receipt and recompute selection, including the negative example."""
    rows = []
    for pair in PAIRS:
        row = score_pair(root, pair)
        check(canonical(row) == canonical(read(analysis/(pair.name+".json"))),
              "modified pair summary")
        if pair.seed in FRESH:
            rows.append(row)
    dist = distribution([r["measures"] for r in rows])
    primary = dict(distribution=dist, **decisions(rows, dist))
    check(canonical(primary) == canonical(read(analysis/"primary.json")), "panel mismatch")
    primary.update(births=len(rows), digest=hash_file(analysis/"primary.json"))
    trials = []
    for i in select(rows):
        pair, entry = PAIRS[i], rows[i]
        folder = root/pair.name
        manifest, _ = lock(root, pair)
        items = {j["name"]: j for j in manifest["lives"]}

        def get(job, key):
            meta = items[job.name][key]
            return unpack(folder/meta["path"], meta["digest"])

        data = {j.name: get(j, "file") for j in jobs(pair)}
        probes = {j.name: get(j, "exchange") for j in jobs(pair) if j.exchange}
        proof = dict(ordinal=i+1, level=level(entry),
                     environment=hash_file(folder/"environment.json"),
                     inventory=hash_file(folder/"inventory.json"),
                     summary=hash_file(analysis/(pair.name+".json")))
        trials.append(export(pair, pair.rig, data, probes, entry, proof))
    return trials, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--analysis", type=Path)
    args = parser.parse_args()
    if args.pilot and args.data is None and args.analysis is None:
        trials, study = [export(*pilot())], None
    elif not args.pilot and args.data is not None and args.analysis is not None:
        trials, study = verified(args.data, args.analysis)
    else:
        parser.error("Choose the excluded --pilot or supply both --data and --analysis.")
    body = geometry(model(Rig(True)))
    write(args.output, dict(geometry=body, trials=trials, study=study))


if __name__ == "__main__":
    main()
