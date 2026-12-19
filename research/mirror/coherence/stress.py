"""Strictly later physical samples on branches isolated from the live experiment."""

import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ..single_arm import SEEDS, OneArm, leads, snapshot
from .acquire import RECORDINGS
from .circuit import drive, isolated, spindle
from .score import metrics, model_control, probe, rates


def recorded():
    with np.load(RECORDINGS / "23-experience.npz") as f:
        u = f["drive"]
        means = np.lib.stride_tricks.sliding_window_view(u, 40, axis=0).mean(2)
        patterns = []
        starts = []
        for i in range(4):
            diff = means[:, i] - np.delete(means, i, axis=1).max(1)
            valid = np.flatnonzero((diff > 0) & (means[:, i] >= 0.30))
            j = int(valid[0] if valid.size else np.argmax(diff))
            starts.append(j)
            a = np.unpackbits(f["spikes"][j : j + 40], axis=1)[:, 5759:5799]
            np.testing.assert_array_equal(drive(a), u[j : j + 40])
            patterns.append(a)
        return np.stack(patterns), starts


def coast(world, pattern):
    _, w = snapshot([], world)
    samples = []
    for u in np.pad(drive(pattern), ((0, 21), (0, 0))):
        samples.append(w.data.sensordata.copy())
        w.step(u)
    return np.array(samples)


def check(folder, seed, actions, output):
    world = OneArm(velocity_sensors=True)
    layout = json.loads((folder / str(seed) / "layout.json").read_text())
    models = {key: isolated(seed, key) for key in ("both", "feedforward", "frozen")}
    tape = np.empty((0, 4))
    speed = np.empty((0, 2))
    for k in range(36):
        world.coils = leads(tuple(layout["cable"])) * (-1 if 12 <= k < 24 else 1)
        with np.load(folder / str(seed) / f"{k:02}.npz") as f:
            tape = np.vstack([tape, f["drive"]])
            speed = np.vstack([speed, f["speed"]])
            replay = []
            for u in f["drive"]:
                replay.append(world.data.sensordata.copy())
                world.step(u)
            np.testing.assert_array_equal(replay, f["speed"])
            y = np.stack([coast(world, a) for a in actions])
            np.testing.assert_array_equal(y[:4, :40], f["branches"])
            spikes = np.unpackbits(f["packed"], axis=1, bitorder="little")
            motor = spikes[:, np.ravel(layout["motor"])]
            data = np.c_[
                motor, np.ones(len(motor)), np.stack([spindle(v) for v in f["speed"]])
            ]
            pred = {}
            logs = {"speed": y}
            for key, (_, stream, groups, ports) in models.items():
                sensory = [
                    (int(cell), p) for cell in groups.flat for p in range(49, 53)
                ]
                sample = ports[::192] + sensory[::32]
                history = stream.run(data[:-1], trace=sample)
                end = stream.run(data[-1:], trace=ports + sensory)
                if key == "both":
                    actual = np.vstack([history.spikes(), end.spikes()])[:, 41:]
                    np.testing.assert_array_equal(
                        actual,
                        spikes[:, layout["start"] : layout["start"] + actual.shape[1]],
                    )
                    np.testing.assert_array_equal(
                        end.trace[0, : len(ports), 8], f["weights"]
                    )
                    logs["sensory_weights"] = end.trace[0, len(ports) :, 8]
                    logs["history"] = history.trace
                trials = [probe(stream, a, sample) for a in actions]
                s = np.stack([r[0] for r in trials])
                logs[key] = np.packbits(s, axis=2)
                if key == "both":
                    logs["sample"] = np.stack([r[1] for r in trials])
                pred[key] = rates(s, groups) * (0.50 / (16 * 7))
            np.savez_compressed(output / f"{seed}-{k:02}.npz", **logs)
            mean, pred["fir"] = model_control(tape, speed, actions, coast=True)
            axis = np.argmax(abs(mean), axis=1)
            sign = np.eye(2)[axis] * np.sign(mean)
            pred["signed"] = np.stack([drive(a).mean(0) for a in actions]) @ sign * 0.50
            pred["persistence"] = np.tile(speed[-1], (len(actions), 1))
            pred["zero"] = np.zeros_like(pred["persistence"])
            for j, name in enumerate(("isolated", "reversed", "recorded")):
                sl = slice(4 * j, 4 * j + 4)
                truth = y[sl, 41:61].mean(1)
                diff = np.flatnonzero(np.ptp(y[sl], axis=0).max(1) > 1e-10)
                scores = {
                    key: [*metrics(p[sl], truth), abs(p[sl] - truth).mean()]
                    for key, p in pred.items()
                }
                yield {
                    "seed": seed,
                    "t": 2 * (k + 1),
                    "family": name,
                    "target": truth.tolist(),
                    "first": int(diff[0]) if diff.size else None,
                    "scores": scores,
                    "forecasts": {key: p[sl].tolist() for key, p in pred.items()},
                }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    output = Path(mkdtemp(dir=folder, prefix="coast-"))
    print(output, flush=True)
    a = np.load(folder / "commands.npy")
    full, starts = recorded()
    print(starts, flush=True)
    actions = np.concatenate([a, a[:, ::-1, :], full])
    np.save(output / "actions.npy", actions)
    rows = []
    for seed in SEEDS:
        rows.extend(check(folder, seed, actions, output))
        print(seed, flush=True)
    (output / "scores.json").write_text(json.dumps(rows, allow_nan=False))
