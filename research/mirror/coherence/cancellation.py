"""Post hoc interventions on isolated copy histories. Never used in a controller."""

import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from ..single_arm import SEEDS, leads
from .circuit import drive, isolated, spindle
from .score import metrics, model_control, probe, rates


def edits(motor, rng):
    u = drive(motor)
    cancel = (u[:, ::2] == u[:, 1::2]) & (u[:, ::2] > 0)
    trimmed = motor.copy()
    trimmed.reshape(len(u), 2, 20)[cancel] = 0
    thin = motor.copy()
    for i, n in enumerate((motor - trimmed).sum(0)):
        idx = rng.choice(np.flatnonzero(motor[:, i]), int(n), replace=False)
        thin[idx, i] = 0
    np.testing.assert_array_equal(thin.sum(0), trimmed.sum(0))
    return {"intact": motor, "cancel": trimmed, "thin": thin}


def evaluate(folder, coast, output, seed):
    layout = json.loads((folder / str(seed) / "layout.json").read_text())
    actions = np.load(coast / "actions.npy")
    models = {key: isolated(seed, "both") for key in ("intact", "cancel", "thin")}
    rng = np.random.default_rng(seed + 700)
    tape = np.empty((0, 4))
    bands = np.empty((0, 2))
    start = layout["start"]
    for k in range(36):
        with (
            np.load(folder / str(seed) / f"{k:02}.npz") as f,
            np.load(coast / f"{seed}-{k:02}.npz") as c,
        ):
            sp = np.unpackbits(f["packed"], axis=1, bitorder="little")
            motor = sp[:, np.ravel(layout["motor"])]
            variants = edits(motor, rng)
            coils = leads(tuple(layout["cable"])) * (-1 if 12 <= k < 24 else 1)
            ctrl = (drive(variants["cancel"])[:, :, None] * coils).sum(1).clip(-1, 1)
            np.testing.assert_array_equal(ctrl, f["ctrl"])
            truth = f["branches"][:, 20:].mean(1)
            scores, weights, logs = {}, {}, {}
            for key, history in variants.items():
                _, stream, groups, ports = models[key]
                frames = np.c_[
                    history,
                    np.ones(len(history)),
                    np.stack([spindle(v) for v in f["speed"]]),
                ]
                first = stream.run(frames[:-1], trace=ports[::192])
                last = stream.run(frames[-1:], trace=ports)
                actual = np.vstack([first.spikes(), last.spikes()])
                if key == "intact":
                    np.testing.assert_array_equal(
                        actual[:, 41:], sp[:, start : start + actual.shape[1] - 41]
                    )
                    np.testing.assert_array_equal(last.trace[0, :, 8], f["weights"])
                s = np.stack([probe(stream, a, ports[::192])[0] for a in actions[:4]])
                logs[key] = np.packbits(actual, axis=1)
                logs[key + "_probe"] = np.packbits(s, axis=2)
                logs[key + "_sample"] = first.trace
                logs[key + "_contacts"] = last.trace[0]
                if key == "intact":
                    np.testing.assert_array_equal(logs[key + "_probe"], c["both"][:4])
                weights[key] = last.trace[0, :, 8].reshape(2, -1).mean(1).tolist()
                scores[key] = metrics(rates(s, groups), truth)
            sensors = sp[:, start : start + 16].reshape(len(sp), 4, 2, 2).mean(1)
            bands = np.vstack([bands, 0.5 * (sensors[:, :, 1] - sensors[:, :, 0])])
            tape = np.vstack([tape, f["drive"]])
            _, fir = model_control(tape, bands, actions, coast=True)
            future = c["speed"][:, 41:61].mean(1)
            matched = []
            for j in range(0, 12, 4):
                sl = slice(j, j + 4)
                matched.append(
                    [*metrics(fir[sl], future[sl]), abs(fir[sl] - future[sl]).mean()]
                )
            np.savez_compressed(output / f"{seed}-{k:02}.npz", **logs, fir=fir)
            yield {
                "seed": seed,
                "t": 2 * (k + 1),
                "scores": scores,
                "weights": weights,
                "fir_bands": matched,
                "motor": int(motor.sum()),
                "kept": int(variants["cancel"].sum()),
                "active": int(np.any(ctrl != 0, axis=1).sum()),
                "receptors": int(sp[:, start : start + 16].sum()),
            }


if __name__ == "__main__":
    coast = Path(sys.argv[1])
    output = Path(mkdtemp(dir=coast, prefix="cancel-"))
    print(output, flush=True)
    rows = []
    for seed in SEEDS:
        rows.extend(evaluate(coast.parent, coast, output, seed))
        print(seed, flush=True)
    (output / "scores.json").write_text(json.dumps(rows, allow_nan=False))
