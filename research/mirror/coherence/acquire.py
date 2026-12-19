"""Record uninterrupted physical lives. No analytic readout steers the network."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from neuron import _paula_rust
from neuron.streams import graph

from .. import REPO, RUNS, new_run
from ..single_arm import SEEDS, TRACE, OneArm, camera, leads, snapshot
from .circuit import drive, live, spindle

HERE = Path(__file__).parent
RECORDINGS = Path(os.environ.get("M1_RECORDINGS", RUNS / "fixtures"))
BLOCK = 500
REGIME = 12
CABLES = ((1, 2), (-2, 1), (-1, -2), (2, -1))


def challenges():
    with np.load(RECORDINGS / "11-experience.npz") as f:
        scores = np.convolve(f["drive"][:, 0], np.ones(40) / 40, "valid")
        start = int(np.flatnonzero(scores >= 0.30)[0])
        motor = np.unpackbits(f["spikes"][start : start + 40], axis=1)[:, 5759:5769]
        result = np.zeros((4, 40, 40), np.uint8)
        for i in range(4):
            result[i, :, i * 10 : (i + 1) * 10] = motor
        if not np.array_equal(
            drive(result[0])[:, 0], f["drive"][start : start + 40, 0]
        ):
            raise ValueError("motor pattern")
    return result


def physics(w, actions):
    branches = []
    for action in actions:
        _, fork = snapshot([], w)
        y = []
        for u in drive(action):
            y.append(fork.data.sensordata.copy())
            fork.step(u)
        branches.append(y)
    return np.stack(branches)


def record(root, seed, cable, actions):
    path = root / str(seed)
    path.mkdir()
    w = OneArm(velocity_sensors=True)
    if w.data.sensordata.size != 2:
        raise ValueError("sensor count")
    cam = camera(w.model)
    base, brain, start, groups, ports = live(seed)
    sample = ports[::192]
    layout = {
        "motor": base._motor_idx.tolist(),
        "start": start,
        "groups": groups.tolist(),
        "sample": sample,
        "ports": ports,
        "trace": TRACE,
        "cable": cable,
    }
    (path / "layout.json").write_text(json.dumps(layout))
    for k in range(REGIME * 3):
        w.coils = leads(cable) * (-1 if k // REGIME == 1 else 1)
        rows = []
        for t in range(BLOCK):
            rgb = cam.expose(w.data)
            y = w.data.sensordata.copy()
            before = np.r_[w.data.qpos, w.data.qvel, w.data.act]
            inputs = np.r_[base.encode_frame(rgb), spindle(y)].astype("f4")
            record_all = t == BLOCK - 1
            out = brain.run(inputs[None, :], trace=ports if record_all else sample)
            spikes = out.spikes()[0]
            u = drive(spikes[base._motor_idx])[0]
            w.step(u)
            trace = out.trace[0]
            rows.append(
                (
                    rgb,
                    y,
                    before,
                    u,
                    w.data.ctrl.copy(),
                    out.packed[0],
                    trace[::192] if record_all else trace,
                )
            )
        arrays = dict(
            zip(
                ("rgb", "speed", "before", "drive", "ctrl", "packed", "trace"),
                map(np.stack, zip(*rows)),
            )
        )
        arrays.update(weights=trace[:, 8], branches=physics(w, actions))
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("nonfinite")
        np.savez_compressed(path / f"{k:02}.npz", **arrays)
        if k % 6 == 5:
            print(seed, k + 1, "of 36", flush=True)


if __name__ == "__main__":
    if not all((RECORDINGS / f"{seed}-experience.npz").is_file() for seed in (11, 23)):
        raise SystemExit(
            "Set M1_RECORDINGS to the directory printed by python -m research.mirror.single_arm"
        )
    root = new_run("c1-")
    print(root, flush=True)
    inputs = [HERE / name for name in ("PROTOCOL.md", "acquire.py", "circuit.py")]
    inputs.extend(
        [
            HERE.parent / "single_arm.py",
            REPO / "src/dynamic_mirror_brain.py",
            REPO / "src/mirror_lab_env.py",
            Path(graph.__file__),
            Path(_paula_rust.__file__),
            RECORDINGS / "11-experience.npz",
            RECORDINGS / "23-experience.npz",
            HERE.parent / "__init__.py",
            REPO / "src/indicator_body.py",
            REPO / "src/contingency_body.py",
            REPO / "src/somatic_body.py",
            REPO / "assets/trs_so_arm100/so_arm100.xml",
            REPO / "src/mirror_body.py",
        ]
    )
    (root / "source.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "numpy": np.__version__,
                "mujoco": mj.__version__,
                "hashes": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
                },
            },
            indent=2,
        )
    )
    for p in inputs[:3]:
        shutil.copy(p, root)
    actions = challenges()
    np.save(root / "commands.npy", actions)
    for seed, cable in zip(SEEDS, CABLES):
        record(root, seed, cable, actions)
