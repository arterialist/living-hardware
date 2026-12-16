"""A2c. Run the preregistered simulated rail cohort or replay one archived case.

This process has no driver for any physical robot.
"""
import argparse
from copy import copy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
from tempfile import TemporaryDirectory
import time

import mujoco
import numpy as np

ARM = Path(__file__).resolve().parents[1]
CORE = ARM.parent/"neuron-model"
sys.path[:0] = [str(ARM), str(CORE)]

from frontier_lab.event_prediction.study import save_graph
from neuron import _paula_rust
from neuron.streams.graph import TRACE
from src.rail_body import ASSET, COLUMNS, RailBody, apparatus
from src.rail_agent import MOTIVE, PERIOD, Agent, receptors
from src.rail_analysis import (ANCHORS, CASES, CUTS, DAMPING, DENSE, FORCES, JAW_STEP, LENGTH,
                               N, PHASES, SEEDS, WORLDS, assess, credit_ports, design, probes,
                               require, same, unpack)


def sources():
    paths = [Path(__file__).resolve(), ARM/"RAIL_STUDY.md", ARM/"src/somatic_body.py",
             *sorted((ARM/"src").glob("rail*.py")), ASSET, *sorted(ASSET.parent.glob("assets/*.stl")),
             CORE/"RESEARCH_PROTOCOL.md", *sorted((CORE/"neuron/streams").glob("*.py")),
             CORE/"rust/src/stream.rs", CORE/"frontier_lab/event_prediction/study.py",
             Path(_paula_rust.__file__)]
    return {str(p.relative_to(ARM.parent)) if p.is_relative_to(ARM.parent) else p.name:
            sha256(p.read_bytes()).hexdigest() for p in paths}


def record(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return np.frombuffer(h.digest(), dtype=np.uint8)


def stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def make(seed, case):
    if case not in CASES:
        raise ValueError(case)
    return Agent(seed, "intact" if case in ("tuple", "arrest", "hold") else case,
                 scheme="tuple" if case == "tuple" else "split")


def transmission(cmd, sign, hold):
    sent = sign*cmd
    if hold:
        sent[1] = 0
    return sent.astype(np.int8)


def work(z):
    # Sum absolute joint-power samples, not net change in potential energy.
    return np.abs(z[:, 18:24]*z[:, 24:30]).sum()*.002


def body_step(b, impulse, push):
    motion = b.advance(impulse, external=push)
    z = motion.substeps
    limits = b.model.jnt_range[:6]
    violation = np.maximum(0., np.maximum(limits[:, 0]-z[:, 12:18], z[:, 12:18]-limits[:, 1]))
    return motion, dict(rail=z[:, 3], dual=(z[:, 5:7] > .1).all(1),
                        work=work(z), peak=z[:, :2].max(), clip=motion.clipped,
                        foreign=z[:, 10].max(), excess=violation.max(axis=0),
                        force=motion.senses.force, delta=motion.senses.delta, physical=digest(z))


def live_step(agent, b, probes_used, sign, hold, push=0.):
    cmd, event, x = agent.step(b.senses, trace=probes_used)
    sent = transmission(cmd, sign, hold)
    motion, row = body_step(b, sent, push)
    goal = event.spikes(agent.anatomy.motive)[MOTIVE]
    row.update(input=x, requested=motion.requested, ctrl=motion.ctrl, proposal=cmd.astype(np.int8),
               sent=sent, direction=int(goal[0])-int(goal[1]), position=motion.senses.position,
               neural=digest(event.packed), graded=digest(event.trace))
    return event, motion, row


def replay_tape(body, sent, push):
    b = body.clone()
    return stack([body_step(b, x, push if not i else 0.)[1] for i, x in enumerate(sent)])


def replay_inputs(after, x, original, sign, hold):
    """A twin receiving the other sign's currents must emit exactly its commands."""
    a = after.anatomy
    z = after.engine.branch().run(x[1:], PERIOD)
    packed = z.packed.reshape(LENGTH-1, PERIOD, -1)
    same(np.stack([digest(row) for row in packed]), original["neural"][1:], "neural yoke")
    m = z.spikes(a.motor).reshape(LENGTH-1, PERIOD, -1).sum(1, dtype=np.int32)
    cmd = m[:, ::2]-m[:, 1::2]
    if after.lesion == "no_motor":
        cmd.fill(0)
    same(np.stack([transmission(row, sign, hold) for row in cmd]), original["sent"][1:],
         "afferent replay changed motor output")


def fork(before, body, sign, hold, cut, probes_used, actual):
    """Use the same physical state and first action for all forces and acute cuts."""
    post = copy(before)
    post.engine = (before.engine.cut_branch(before.anatomy.ports[cut]) if cut == "expectation"
                   else before.engine.branch())
    cmd, event, x = post.step(body.senses, trace=probes_used)
    same(actual["input"], x, "first fork observation")
    same(digest(event.packed), actual["neural"], "premature neural effect")
    same(digest(event.trace), actual["graded"], "premature state effect")
    if cut not in ("sham", "expectation"):
        post.engine = post.engine.cut_branch(before.anatomy.ports[cut])
    sent = transmission(cmd, sign, hold)
    same(sent, actual["sent"], "premature actuator effect")
    trajectories = []
    for push in FORCES:
        a = copy(post)
        a.engine = post.engine.branch()
        b = body.clone()
        m, row = body_step(b, sent, push)
        row.update(input=x, requested=m.requested, ctrl=m.ctrl, proposal=cmd.astype(np.int8),
                   sent=sent, direction=actual["direction"], position=m.senses.position,
                   neural=digest(event.packed), graded=digest(event.trace))
        rows = [row]
        rows.extend(live_step(a, b, probes_used, sign, hold)[2] for _ in range(LENGTH-1))
        trajectories.append(stack(rows))
    live = stack(trajectories)
    # Open-loop experiments are never read by the live trajectory.
    tapes, passive = [], []
    for i, push in enumerate(FORCES[1:]):
        replays = []
        for j, other in enumerate(trajectories[1:]):
            if i != j:
                replay_inputs(post, other["input"], other, sign, hold)
            play = replay_tape(body, other["sent"], push)
            if i == j:
                same(play["physical"], other["physical"], "same-sign mechanical replay")
            replays.append(play)
        tapes.append(stack(replays))
        inactive = np.zeros_like(trajectories[0]["sent"])
        inactive[0] = sent
        passive.append(replay_tape(body, inactive, push))
    def compact(prefix, data):
        # Keep each substep displacement and digest, plus per-interval measurements.
        return {prefix+key: val for key, val in data.items()}
    return {**live, **compact("cross_", stack(tapes)), **compact("idle_", stack(passive))}


def simulate(seed, world, case, *, phases=PHASES, anchors=ANCHORS, dense=DENSE):
    require(phases[0][1] == 0 and all(x[2] == y[1] for x, y in zip(phases, phases[1:])),
            "noncontiguous life")
    require(all(any(lo <= t <= hi-LENGTH for _, lo, hi in phases) for t in anchors),
            "fork crosses a fixture change")
    stiffness, signs = design(world)
    fixtures = {k: apparatus(k, damping=DAMPING) for k in set(stiffness)}
    b = RailBody(fixtures[stiffness[0]], jaw_step=JAW_STEP)
    a = make(seed, case)
    anatomy, g = a.anatomy, a.anatomy.graph
    probe = probes(anatomy)
    initial = b.data.qpos.copy()
    n = phases[-1][2]
    packed = np.empty((n, PERIOD, (len(g.cells)+7)//8), np.uint8)
    rows, branches, states, physics = [], [], [], []
    cuts = CUTS if case == "intact" else CUTS[:1]
    for idx, (_, start, stop) in enumerate(phases):
        # All models have identical topology, actuator and collision parameters.
        # Switch only the spring constant. No reset or extra integration tick.
        b.model = fixtures[stiffness[idx]]
        for t in range(start, stop):
            if case == "arrest" and t == phases[0][2]-1:
                ports = credit_ports(anatomy)
                require(len(ports) == 537, "missing efferent credit path")
                a.engine = a.engine.cut_branch(ports)
            if t in anchors:
                before = copy(a)
                before.engine = a.engine.branch()
                previous = b.clone()
            hold = case == "hold" and idx != 0
            event, motion, row = live_step(a, b, probe, signs[idx], hold)
            packed[t] = event.packed
            if t in dense:
                states.append(event.trace)
                physics.append(motion.substeps)
            if t in anchors:
                branches.append(stack([fork(before, previous, signs[idx], hold, cut, probe, row)
                                       for cut in cuts]))
            row.update(pose=b.data.qpos.copy(), velocity=b.data.qvel.copy(),
                       observed=receptors(motion.senses, False))
            rows.append(row)
    require(a.engine.tick == n*PERIOD and len(states) == len(dense), "unrecorded interval")
    raw = stack(rows)
    raw.update(unpack(anatomy, packed, raw["input"], raw["proposal"], a.lesion,
                      arrest=phases[0][2] if case == "arrest" else None))
    same(raw["direction"], raw["goal"].astype(int) @ [1, -1], "direction")
    raw.update(initial=initial, ports=probe, trace_columns=TRACE, mechanics_columns=COLUMNS,
               dense=dense, traces=np.stack(states), substeps=np.stack(physics), anchors=anchors,
               cuts=cuts, forces=FORCES, signed=signs, stiffness=stiffness, packed=packed)
    forks = stack(branches)
    for i, t in enumerate(anchors):
        for key in ("input", "sent", "graded", "neural", "physical", "direction"):
            same(raw[key][t:t+LENGTH], forks[key][i, 0, 0], "sham mismatch "+key)
    metrics = assess(forks["rail"].reshape(len(anchors), len(cuts), 3, -1),
                     forks["dual"].reshape(len(anchors), len(cuts), 3, -1),
                     forks["idle_rail"].reshape(len(anchors), len(cuts), 2, -1),
                     forks["cross_rail"].reshape(len(anchors), len(cuts), 2, 2, -1),
                     raw["direction"][list(anchors), None])
    raw.update({"fork_"+key: val for key, val in forks.items()})
    raw.update({"effect_"+key: val for key, val in metrics.items()})
    return g, {key: np.asarray(val) for key, val in raw.items()}


def check_wiring(case_dir, graph):
    done = json.loads((case_dir/"done.json").read_text())
    require(done["cells"] == len(graph.cells) and
            done["contacts"] == sum(map(len, graph.inputs)) and done["steps"] == N,
            "wiring size or history length changed")
    data = gzip.decompress((case_dir/"wiring.json.gz").read_bytes())
    require(sha256(data).hexdigest() == done["wiring"], "wiring digest mismatch")
    with TemporaryDirectory() as temp:
        new = Path(temp)/"graph.json.gz"
        require(save_graph(new, graph) == done["wiring"] and
                gzip.decompress(new.read_bytes()) == data, "graph changed on reconstruction")


def execute(dest, world, seed, case, *, verify=False):
    case_dir = dest/f"{world}-{seed}"/case
    if not verify:
        case_dir.mkdir(parents=True, exist_ok=False)
    origin = dict(sources=sources(), python=sys.version, platform=platform.platform(),
                  numpy=np.__version__, mujoco=mujoco.__version__, world=world, seed=seed, case=case)
    file = case_dir/"run.json"
    if verify:
        require(json.loads(file.read_text()) == origin, "source or setting changed")
    else:
        record(file, origin)
    start, cpu = time.perf_counter(), time.process_time()
    g, data = simulate(seed, world, case)
    require(sources() == origin["sources"], "source changed during case")
    if verify:
        check_wiring(case_dir, g)
        with np.load(case_dir/"history.npz", allow_pickle=False) as z:
            require(len(z.files) == len(data) and set(z.files) == set(data), "schema mismatch")
            for key, item in data.items():
                stored = z[key]
                require(stored.dtype == item.dtype and stored.shape == item.shape and
                        digest(item).tobytes() == digest(stored).tobytes(), "divergence "+key)
    else:
        wiring = save_graph(case_dir/"wiring.json.gz", g)
        with (case_dir/"history.npz").open("xb") as stream:
            np.savez_compressed(stream, **data)
        record(case_dir/"done.json", dict(cells=len(g.cells), contacts=sum(map(len, g.inputs)),
               steps=N, wiring=wiring, wall=time.perf_counter()-start, cpu=time.process_time()-cpu,
               rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(world, seed, case, "replayed" if verify else "recorded",
          round(time.perf_counter()-start, 3), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("world", choices=WORLDS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    for case in ((options.case,) if options.case else CASES):
        execute(options.directory, options.world, options.seed, case, verify=options.verify)
