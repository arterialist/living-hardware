"""Offline paired counterfactual evaluation. No measurements steer a live arm."""

import itertools
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ..single_arm import SEEDS
from .circuit import drive, isolated, spindle

PAIRS = list(itertools.combinations(range(4), 2))


def metrics(h, y):
    dx = np.stack([h[a] - h[b] for a, b in PAIRS])
    dy = np.stack([y[a] - y[b] for a, b in PAIRS])
    dot = (dx * dy).sum(1)
    norm = np.linalg.norm(dx, axis=1) * np.linalg.norm(dy, axis=1)
    cos = dot / np.where(norm == 0, 1.0, norm)

    def code(x):
        return np.argmax(np.c_[x, -x], axis=1)

    chosen = [0, 5]
    correct = (code(dx) == code(dy)) & (norm > 0) & (abs(dx[:, 0]) != abs(dx[:, 1]))
    return [
        cos.mean(),
        0.5 + 0.5 * np.sign(dot).mean(),
        (dot == 0).mean(),
        correct[chosen].mean(),
        (norm == 0).mean(),
    ]


def rates(s, groups):
    count = s[:, 20:, groups].sum(axis=(1, 2, 4)).astype(float)
    return count[:, 1::2] - count[:, ::2]


def model_control(tape, velocity, actions, *, coast=False):
    # A recent per-command average and ridge regression on the last
    # 32 ticks of the four drives. Neither receives the hidden wiring.
    average = np.zeros((4, 2))
    for u, y in zip(tape, velocity):
        average += 0.025 * u[:, None] * (y - average)

    def lagged(u):
        return np.lib.stride_tricks.sliding_window_view(u, 32, axis=0).reshape(-1, 128)

    X = lagged(np.pad(tape, ((32, 0), (0, 0)))[:-1])
    w = np.exp2(-np.arange(len(X) - 1, -1, -1) / 500)
    cross = X.T * w
    coef = np.linalg.solve(cross @ X + 0.1 * np.eye(128), cross @ velocity)
    pred = []
    for a in actions:
        u = np.pad(drive(a), ((0, 20 if coast else 0), (0, 0)))
        z = np.vstack([tape[-32:], u if coast else u[:-1]])
        pred.append((lagged(z) @ coef)[41 if coast else 20 :].mean(0))
    return average, np.stack(pred)


def probe(stream, action, sample):
    x = np.zeros((40, 57), dtype="f4")
    x[:, :40] = action
    x[:, 40] = 1
    trial = stream.branch().run(x, trace=sample)
    return trial.spikes(), trial.trace


def evaluate(folder, seed, save):
    actions = np.load(folder / "commands.npy")
    layout = json.loads((folder / str(seed) / "layout.json").read_text())
    models = {
        key: isolated(seed, key)
        for key in ("both", "fast", "slow", "feedforward", "frozen")
    }
    start = layout["start"]
    rows = []
    tape = np.empty((0, 4))
    velocities = np.empty((0, 2))
    for k in range(36):
        with np.load(folder / str(seed) / f"{k:02}.npz") as f:
            spikes = np.unpackbits(f["packed"], bitorder="little", axis=1)
            motor = spikes[:, np.ravel(layout["motor"])]
            data = np.c_[
                motor, np.ones(len(motor)), np.stack([spindle(v) for v in f["speed"]])
            ]
            truth = f["branches"][:, 20:].mean(1)
            tape = np.vstack((tape, f["drive"]))
            velocities = np.vstack((velocities, f["speed"]))
            pred = {}
            traces = {}
            for key, (graph, stream, groups, ports) in models.items():
                before = stream.run(
                    data[:-1], trace=ports[::192] if key == "both" else ()
                )
                last = stream.run(data[-1:], trace=ports)
                if key == "both":
                    # 40 motor ports and tonic replace original sources.
                    replay = np.vstack([before.spikes(), last.spikes()])[:, 41:]
                    np.testing.assert_array_equal(
                        replay, spikes[:, start : start + replay.shape[1]]
                    )
                    np.testing.assert_array_equal(last.trace[0, :, 8], f["weights"])
                    np.testing.assert_array_equal(before.trace, f["trace"][:-1])

                outcomes = [probe(stream, a, ports[::192]) for a in actions]
                s = np.stack([z[0] for z in outcomes])
                traces[key] = np.packbits(s, axis=2)
                if key == "both":
                    traces["sample"] = np.stack([z[1] for z in outcomes])
                    traces["silent"] = probe(
                        stream, np.zeros_like(actions[0]), ports[::192]
                    )[0]
                pred[key] = rates(s, groups)
            pred["wrong"] = pred["both"][[1, 0, 3, 2]]
            pred["persistence"] = np.repeat(velocities[-1:], 4, axis=0)
            pred["no_command"] = np.repeat(
                rates(traces["silent"][None], groups), 4, axis=0
            )
            pred["ema"], pred["fir"] = model_control(tape, velocities, actions)
            np.savez_compressed(save / f"{seed}-{k:02}.npz", **traces)
            rows.append(
                {
                    "seed": seed,
                    "t": (k + 1) * 2,
                    "target": truth.tolist(),
                    "active": (f["drive"] > 0).sum(0).tolist(),
                    "weights": f["weights"]
                    .reshape(2, 4, 8, 48)
                    .mean(axis=(2, 3))
                    .tolist(),
                    "forecasts": {k: v.tolist() for k, v in pred.items()},
                    "scores": {k: metrics(v, truth) for k, v in pred.items()},
                }
            )
    return rows


def summary(data):
    for variant in data[0]["scores"]:
        v = np.array([r["scores"][variant] for r in data]).reshape(len(SEEDS), 3, 12, 5)
        print(
            variant,
            "early / late cos",
            np.stack([v[:, :, :4, 0].mean((0, 2)), v[:, :, -4:, 0].mean((0, 2))])
            .round(3)
            .tolist(),
            "late",
            v[:, :, -4:].mean((0, 1, 2)).round(3),
            "seed cos",
            v[:, :, -4:, 0].mean((1, 2)).round(3),
        )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    save = Path(mkdtemp(dir=folder, prefix="score-"))
    print(save, flush=True)
    data = []
    for seed in SEEDS:
        data.extend(evaluate(folder, seed, save))
    (save / "scores.json").write_text(json.dumps(data, allow_nan=False))
    summary(data)
