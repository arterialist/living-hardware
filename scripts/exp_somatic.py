"""Simulated development study A1. This module cannot communicate with a robot."""
import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
import time

import mujoco
import numpy as np

ARM = Path(__file__).resolve().parents[1]
CORE = ARM.parent / "neuron-model"
sys.path[:0] = [str(ARM), str(CORE)]

from frontier_lab.event_prediction.study import save_graph
from neuron import _paula_rust
from neuron.streams.graph import TRACE
from src.somatic_agent import (Agent, BINS, TICKS, SENSES, LESIONS, MOTIVE_TICK, MOTOR_TICK,
                               decode, afferents)
from src.somatic_body import ASSET, Body
from src.somatic_analysis import (N, PHASES, ANCHORS, inspect, performance, require,
    response_on_branch, shuffle_controls, test_acute, windows)

SEEDS = (11, 23, 44, 77, 101)
WORLDS = ("free", "plate")
DENSE = tuple(sorted({0, 599, 600, 1399, 1400, 1999, *ANCHORS}))
FORKS = tuple(t+i for t in ANCHORS for i in range(16))


def write(path, obj):
    with path.open("x") as fp:
        json.dump(obj, fp, indent=2, sort_keys=True, allow_nan=False)
        fp.write("\n")


def hashes():
    path = Path(__file__).resolve()
    files = [path, ARM/"SOMATIC_STUDY.md", *sorted((ARM/"src").glob("somatic*.py")),
             ASSET, *sorted(ASSET.parent.glob("assets/*.stl")), CORE/"RESEARCH_PROTOCOL.md",
             *sorted((CORE/"neuron/streams").glob("*.py")), CORE/"rust/src/stream.rs",
             CORE/"frontier_lab/event_prediction/study.py", Path(_paula_rust.__file__)]
    return {str(p.relative_to(ARM.parent)) if p.is_relative_to(ARM.parent) else p.name:
            sha256(p.read_bytes()).hexdigest() for p in files}


def harness(seed, world):
    rng = np.random.default_rng(seed+4000)
    initial = np.eye(6, dtype=np.int32)
    if world == "plate":
        initial = initial[rng.permutation(6)] * rng.choice([-1, 1], size=(6, 1))
    switched = -np.roll(initial, 1, axis=0)
    return np.stack([initial, switched, initial])


def clone(body):
    other = copy(body)
    other.data = copy(body.data)
    other.prev = body.prev.copy()
    return other


def probes(a):
    g = a.graph
    cells = [g.regions[k][0] for k in ("birth", "rhythm", "spindle", "somatic.pace", "somatic.drive",
        "motive.compare", "motive.choice", "concordance", "command.compare", "command.choice",
        "body.model.relay", "body.model.forecast", "body.recall", "body.unexpected", "body.omitted")]
    return [(i, 0) for i in cells] + [(bank[0], p) for bank in a.model.predictor.plastic for p in (0, 1)]


def fork_test(t, agent, body, sensory, cable, result, cmd, branch):
    """Acute intervention on a pre-command neural clone and identical physical states."""
    a = agent.anatomy
    severed = branch.cut_branch(a.return_ports)
    sham = branch.run(sensory[None], TICKS)
    np.testing.assert_array_equal(sham.packed, result.packed)
    cut = severed.run(sensory[None], TICKS)
    np.testing.assert_array_equal(sham.packed[:6], cut.packed[:6])
    choice = decode(cut, a.motor)
    torque = np.eye(6)[t % 6] * (1.6 if (t//6)%2 == 0 else -1.6)
    active = cable @ cmd
    rest = np.zeros(6)
    changes, responses = [], []
    for action, extra in ((active, rest), (rest, rest), (rest, torque), (active, torque)):
        twin = clone(body)
        v = twin.advance(action, extra)
        changes.append(v.counts)
        responses.append(response_on_branch(agent.engine, a, v.counts))
    cut_effect = clone(body).advance(cable @ choice)
    return dict(turn=t, cut_command=choice, cut_counts=cut_effect.counts, torque=torque,
                counts=changes, mismatch=responses)


def simulate(agent, world, seed):
    arm = Body(seed, plate=world == "plate")
    cables = harness(seed, world)
    anatomy = agent.anatomy
    probes_used = probes(anatomy)
    trace = np.empty((N, TICKS, len(probes_used), len(TRACE)))
    packed = np.empty((N, TICKS, (len(anatomy.graph.cells)+7)//8), np.uint8)
    dense = np.empty((len(DENSE), 100, 20))
    rows = []
    interventions = []
    delta = np.zeros(6, np.int32)
    for idx, (_, start, end) in enumerate(PHASES):
        for t in range(start, end):
            fork = agent.lesion == "intact" and t in FORKS
            if fork:
                before = agent.engine.branch()
            attempted, event, sensory = agent.step(delta, trace=probes_used)
            if fork:
                intervention = fork_test(t, agent, arm, sensory, cables[idx], event,
                                         attempted, before)
                interventions.append(intervention)
            sent = cables[idx] @ attempted
            pose = arm.data.qpos.copy()
            extra = dense[DENSE.index(t)] if t in DENSE else None
            motion = arm.advance(sent, record=extra)
            if fork:
                np.testing.assert_array_equal(interventions[-1]["counts"][0], motion.counts)
            if extra is not None:
                np.testing.assert_equal(extra[:, 18].sum(), motion.contacts)
                np.testing.assert_equal(extra[:, 19].sum(), motion.plate_contacts)
            delta = motion.counts
            rows.append(dict(sensory=sensory, pose=pose, attempted=attempted, sent=sent,
                             position=arm.data.qpos.copy(), velocity=arm.data.qvel.copy(),
                             ctrl=arm.data.ctrl.copy(), **vars(motion)))
            packed[t] = event.packed
            trace[t] = event.trace
    require(agent.engine.tick == N*TICKS, "clock mismatch")
    out = {k: np.stack([a[k] for a in rows]) for k in rows[0]}
    out.update(cables=cables, trace=trace, ports=probes_used, columns=TRACE,
               packed=packed, dense=dense, dense_turns=DENSE, limits=arm.limits)
    if interventions:
        for k in interventions[0]:
            out["branch_"+k] = np.stack([v[k] for v in interventions])
    return out


def summarize_branch(a, motive, q):
    times = a["branch_turn"]
    targets = motive[times]
    changed = (a["branch_cut_command"] != a["attempted"][times]).any(axis=1)
    counts = a["branch_counts"]
    effects = np.stack([afferents(delta) for delta in counts.reshape(-1, 6)]).reshape(-1, 4, SENSES) >= 7.5
    cut = np.stack([afferents(delta) for delta in a["branch_cut_counts"]]) >= 7.5
    mismatch = a["branch_mismatch"]
    prediction = q[times, None]
    np.testing.assert_array_equal(mismatch[:, :, 0], np.maximum(0., effects - prediction))
    np.testing.assert_array_equal(mismatch[:, :, 1], np.maximum(0., prediction - effects))
    rot, original = a["shuffle_acute"].transpose(1, 0, 2)
    np.testing.assert_array_equal(original, prediction[:, 0])
    y = effects[:, 0]
    self_only = y & ~effects[:, 2]
    ext_only = effects[:, 2] & ~y
    omissions = y & ~effects[:, 1]
    extra = effects[:, 3] & ~y
    d = dict(samples=len(times), changed=int(changed.sum()),
             intact_hits=int((y*targets).sum()), cut_hits=int((cut*targets).sum()),
             original_mse=float(np.mean((original-y)**2)),
             rotated_mse=float(np.mean((rot-y)**2)))
    for label, mask, kind, sign in (("active", self_only, 0, 0), ("external", ext_only, 2, 0),
                                    ("mixed_extra", extra, 3, 0), ("omitted", omissions, 1, 1)):
        d[label] = dict(n=int(mask.sum()), total=float(mismatch[:, kind, sign][mask].sum()))
    return d


def evaluate(raw, agent, world, seed):
    zero = agent.lesion == "zero"
    anatomy = agent.anatomy
    physical = np.stack([afferents(delta) for delta in raw["counts"]])
    observed = physical >= 7.5
    if not zero:
        np.testing.assert_array_equal(raw["sensory"][1:, :SENSES], physical[:-1])
        np.testing.assert_array_equal(raw["sensory"][:, -1], np.arange(N) == 0)
    else:
        require(not raw["packed"].any(), "silent control generated spikes")
    require(np.isfinite(raw["trace"]).all() and np.isfinite(raw["dense"]).all(), "nonfinite data")
    motive, command, sense, q = inspect(raw["packed"], anatomy, raw["sensory"], zero)
    def forecast_after_last():
        final = np.r_[physical[-1], 0.][None]
        return agent.engine.branch().run(final, TICKS).spikes(anatomy.graph.regions["spindle"])[0]
    if not zero:
        np.testing.assert_array_equal(sense[1:], observed[:-1])
        np.testing.assert_array_equal(forecast_after_last(), observed[-1])
    if agent.lesion in ("frozen", "no_echo", "zero"):
        require(not q.any(), "unexpected acquisition")
    if agent.lesion in ("no_motor", "zero"):
        require(not raw["sent"].any(), "unexpected actuator command")
    details, controls = {}, None
    if agent.lesion == "intact":
        controls = shuffle_controls(sense, command, q, raw["pose"], seed)
        for k, v in controls.items():
            raw["shuffle_"+k] = v
        cuts = test_acute(anatomy, raw["sensory"], raw["packed"])
        raw["paired_cut_packed"] = np.stack([d.pop("cut_packed") for d in cuts])
        details["paired"] = cuts
        details["forks"] = summarize_branch(raw, motive, q)
        # Blindly replay the complete afferent history, once with the same
        # anatomy and once with an independently initialized yoke.
        replay = anatomy.graph.compile().run(raw["sensory"], TICKS)
        np.testing.assert_array_equal(replay.packed.reshape(raw["packed"].shape), raw["packed"])
        other = Agent(SEEDS[(SEEDS.index(seed)+1) % len(SEEDS)])
        yoke = other.engine.run(raw["sensory"], TICKS)
        raw["yoke_packed"] = yoke.packed.reshape(raw["packed"].shape)
        yoke_trace = inspect(raw["yoke_packed"], other.anatomy, raw["sensory"])
        details["yoke"] = performance(*yoke_trace, observed)
    raw.update(observed=observed, motives=motive, command=command, measured=sense, forecast=q)
    perf = performance(motive, command, sense, q, observed, controls)
    for window, r in windows():
        d = perf[window]
        d.update(contacts=int(raw["contacts"][r].sum()),
                 plate_contact_substeps=int(raw["plate_contacts"][r].sum()),
                 touching_steps=int(raw["touching_steps"][r].sum()),
                 clipped_turns=int(raw["clipped"][r].any(axis=1).sum()),
                 work=raw["work"][r].sum(axis=0).tolist())
        for label, i in (("first", 0), ("second", 1)):
            signs = raw["attempted"][r] @ raw["cables"][i].T
            aligned = np.stack((signs > 0, signs < 0), axis=2).reshape(len(signs), SENSES)
            d[label+"_cable_matches"] = int((motive[r]*aligned).sum())
    return dict(windows=perf, **details)


def run_case(dest, seed, world, lesion, source):
    start, cpu = time.perf_counter(), time.process_time()
    name = f"{world}-{seed}-{lesion}"
    path = dest / name
    path.mkdir()
    agent = Agent(seed, lesion)
    graph = agent.anatomy.graph
    wiring = save_graph(path/"graph.json.gz", graph)
    write(path/"manifest.json", dict(sources=source, world=world, seed=seed, lesion=lesion,
        numpy=np.__version__, mujoco=mujoco.__version__, python=sys.version, machine=platform.platform(),
        wiring=wiring, cells=len(graph.cells), contacts=sum(map(len, graph.inputs))))
    raw = simulate(agent, world, seed)
    try:
        summary = evaluate(raw, agent, world, seed)
    finally:
        np.savez_compressed(path/"activity.npz", **raw)
    require(hashes() == source, "source changed mid-run")
    summary.update(wall=time.perf_counter()-start, cpu=time.process_time()-cpu,
                   rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(path/"summary.json", summary)
    print(name, round(summary["wall"], 2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--world", choices=WORLDS)
    args = p.parse_args()
    args.dest.mkdir()
    source = hashes()
    for seed in ((args.seed,) if args.seed else SEEDS):
        for world in ((args.world,) if args.world else WORLDS):
            for lesion in LESIONS:
                run_case(args.dest, seed, world, lesion, source)


if __name__ == "__main__":
    main()
