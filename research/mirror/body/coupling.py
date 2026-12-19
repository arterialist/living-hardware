"""01e. Measure consequences missed by a privileged separate-drive control."""

import argparse
import json
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from .. import new_run
from .bench import COUNT, SEEDS, plant
from .exposure import Cable
from .matched import SPEC, state
from .opportunity import (
    CONTEXTS,
    STARTS,
    STEPS,
    differences,
    optics,
    physically_clean,
    sha,
    simulate,
)
from .vision import THRESHOLDS, optical_model, viewer

DESIGNS = (
    ("a", "intact"),
    ("b", "intact"),
    ("c", "intact"),
    ("b", "cut_both"),
    ("c", "cut_both"),
)


def separate(m: mj.MjModel, states: np.ndarray, actions: np.ndarray, real: np.ndarray):
    origins = np.empty((*states.shape[:2], m.nq))
    paths = np.empty((*real.shape[:3], m.nu, *real.shape[3:]))
    isolated = np.eye(m.nu, dtype=np.int32)
    for i, j in np.ndindex(states.shape[:2]):
        d = mj.MjData(m)
        mj.mj_setState(m, d, states[i, j], SPEC)
        np.testing.assert_array_equal(state(d), states[i, j])
        origins[i, j] = d.qpos
        for k, commands in enumerate(actions[i]):
            np.testing.assert_array_equal(simulate(d, commands), real[i, j, k])
            for axis, mask in enumerate(isolated):
                solo = simulate(d, commands * mask)
                np.testing.assert_array_equal(
                    solo[:, 18 + axis], real[i, j, k, :, 18 + axis]
                )
                paths[i, j, k, axis] = solo
    pose = np.diagonal(paths[..., : m.nq], axis1=3, axis2=5).copy()
    if not np.isfinite(paths).all():
        raise ValueError("nonfinite isolated trajectory")
    return origins, paths, pose


def receptors(angles: np.ndarray, origins: np.ndarray, cable: Cable) -> np.ndarray:
    current = np.rint(angles / COUNT).astype(np.int32)
    initial = np.rint(origins / COUNT).astype(np.int32)
    rows = np.empty((*angles.shape[:-1], len(cable.receptors)), np.uint8)
    for pair, context, action in np.ndindex(current.shape[:3]):
        last = initial[pair, context]
        for t, now in enumerate(current[pair, context, action]):
            rows[pair, context, action, t] = cable.encode(now, last)[1:] >= 0.5
            last = now
    return rows


def event_counts(a: np.ndarray, b: np.ndarray, cable: Cable) -> dict:
    same = (a == b).all((-2, -1))
    out = {"identical": same.tolist()}
    for k, mask in (
        ("position", cable.receptors % 8 < 6),
        ("steps", cable.receptors % 8 >= 6),
    ):
        x, y = a[..., mask], b[..., mask]
        out[k] = {
            "differ": (x != y).sum((-2, -1)).tolist(),
            "union": (x | y).sum((-2, -1)).tolist(),
        }
    return out


def sustained(x: np.ndarray, quantized: np.ndarray, margin: int) -> np.ndarray:
    ok = (abs(x) > margin) & (abs(quantized) >= margin + 1) & (x * quantized > 0)
    keep = ok[..., 1:, :] & ok[..., :-1, :] & (x[..., 1:, :] * x[..., :-1, :] > 0)
    return keep.any((-2, -1))


def physical(a: np.ndarray, b: np.ndarray) -> dict:
    def difference(x, y):
        delta = x - y
        return delta[:, :, 0] - delta[:, :, 1]

    def interaction(x):
        return x[:, 0] - x[:, 1]

    r = difference(a / COUNT, b / COUNT)
    q = difference(np.rint(a / COUNT), np.rint(b / COUNT))
    single = sustained(r, q, 2)
    paired = sustained(interaction(r), interaction(q), 4)
    return {
        "single": single.tolist(),
        "interaction": paired.tolist(),
        "joint": (single.all(1) & paired).tolist(),
        "peak": np.max(abs(r), axis=(1, 2, 3)).tolist(),
        "peak_interaction": np.max(abs(interaction(r)), axis=(1, 2)).tolist(),
    }


def optical(a: np.ndarray, b: np.ndarray) -> dict:
    residual = a.astype(np.int16) - b.astype(np.int16)

    def classify(x: np.ndarray, cut: int):
        return differences(x, cut)["both_and_interaction"].tolist()

    return {
        str(cut): {
            "actual": classify(a, cut),
            "surrogate": classify(b, cut),
            "residual": classify(residual, cut),
        }
        for cut in THRESHOLDS
    }


def analyze(m, camera, view, raw, optical_record):
    cable = Cable(raw["receptors"], raw["motors"])
    recorded = np.unpackbits(raw["packed"], axis=1, bitorder="little")[:, 1:97]
    actions = optical_record["actions"]
    np.testing.assert_array_equal(optical_record["starts"], STARTS)
    for pair, k in np.ndindex(STARTS.shape):
        start = STARTS[pair, k]
        np.testing.assert_array_equal(
            actions[pair, k], raw["delta"][start : start + STEPS]
        )
    store = {}
    results = {}
    for name in CONTEXTS:
        source = optical_record[name + "_paths"]
        actual = source[:, :, :2]
        origins, paths, pose = separate(
            m, optical_record[name + "_states"], actions, actual
        )
        clean = physically_clean(source) & physically_clean(
            paths.reshape(len(STARTS), 2, -1, *paths.shape[-2:])
        )
        a, b = actual[..., 1::2, :6], pose[..., 1::2, :]
        real_events = receptors(a, origins, cable)
        isolated_events = receptors(b, origins, cable)
        if name == "visited":
            for pair, k in np.ndindex(STARTS.shape):
                t = STARTS[pair, k]
                np.testing.assert_array_equal(
                    real_events[pair, k, k], recorded[t + 1 : t + 1 + STEPS]
                )
        row = {
            "clean": clean.tolist(),
            "events": event_counts(real_events, isolated_events, cable),
            "physical": physical(a, b),
        }
        store[name + "_isolated"] = paths
        store[name + "_pose"] = pose
        store[name + "_events"] = np.stack([real_events, isolated_events])
        for res, frames in optics(camera, view, pose).items():
            base = optical_record[f"{name}_{res}"][:, :, :2]
            store[name + "_" + res] = frames
            row[res] = optical(base, frames)
        results[name] = row
    return store, results


def run(sources: list[Path], images: Path) -> None:
    root = new_run("coupling-")
    print(root, flush=True)
    camera = viewer(optical_model(), 0.0)
    view = mj.MjData(camera.model)
    m = plant()
    recorded = json.loads((images / "manifest.json").read_bytes())
    paths = dict(zip("abc", sources, strict=True))
    rows = []
    files = [
        Path(__file__).with_name(p)
        for p in (
            "coupling.py",
            "COUPLING.md",
            "opportunity.py",
            "vision.py",
            "matched.py",
            "bench.py",
            "exposure.py",
        )
    ]
    for f in files:
        shutil.copy(f, root)
    meta = {
        "source": {f.name: sha(f) for f in files},
        "optics": images.name,
        "manifest": sha(images / "manifest.json"),
        "traces": {},
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "isolated_axes": [
            "pair",
            "state",
            "action",
            "active servo",
            "substep",
            "channel",
        ],
        "event_axes": [
            "actual or surrogate",
            "pair",
            "state",
            "action",
            "tick",
            "fiber",
        ],
    }
    check = np.zeros((2, 2, 2, 5, 2, 2, 3), dtype=np.uint8)
    check[0, 0, 0] = check[0, 1, 1] = 255
    if any(any(r["residual"]) for r in optical(check, check).values()):
        raise ValueError("identical optics gave nonzero residual")
    for seed in SEEDS:
        for edition in (0, 1):
            for design, condition in DESIGNS:
                label = f"{seed}-{edition}-{condition}.npz"
                path = paths[design] / label
                trace = images / f"{design}-{label}"
                if recorded["recordings"][f"{path.parent.name}/{label}"] != sha(path):
                    raise ValueError("mismatched input archive")
                meta["traces"][trace.name] = sha(trace)
                with np.load(path) as raw, np.load(trace) as archive:
                    store, scores = analyze(m, camera, view, raw, archive)
                np.savez_compressed(root / trace.name, **store)
                rows.append(
                    {
                        "seed": seed,
                        "edition": edition,
                        "design": design,
                        "condition": condition,
                        "scores": scores,
                    }
                )
                print(seed, edition, design, condition, flush=True)
        (root / "manifest.json").write_text(json.dumps(meta, indent=2))
        (root / f"scores-{seed}.json").write_text(
            json.dumps([r for r in rows if r["seed"] == seed], allow_nan=False)
        )
    (root / "scores.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs=3, type=Path, help="01a 01b 01c")
    parser.add_argument("images", type=Path, help="01d")
    run(**vars(parser.parse_args()))
