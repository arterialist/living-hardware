"""B0m. Exact matched physical starts and a separately rendered optical null."""

import hashlib
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from .. import REPO, new_run
from .bench import ASSET, SEEDS, paired_poses, plant, settle
from .calibrate import pulse
from .vision import (
    SAMPLES,
    THRESHOLDS,
    TIMES,
    average,
    detect,
    expose,
    optical_model,
    viewer,
)

SPEC = mj.mjtState.mjSTATE_INTEGRATION


def state(d: mj.MjData) -> np.ndarray:
    s = np.empty(mj.mj_stateSize(d.model, SPEC))
    mj.mj_getState(d.model, d, s, SPEC)
    return s


def transfer(d: mj.MjData, m: mj.MjModel) -> mj.MjData:
    before = state(d)
    other = mj.MjData(m)
    mj.mj_setState(m, other, before, SPEC)
    np.testing.assert_array_equal(state(other), before)
    return other


def mechanics_grid(models, pose):
    first = settle(models[0], pose)
    twin = transfer(first, models[1])
    sham = np.stack([pulse(d, 0, 0, 0) for d in (first, twin)])
    np.testing.assert_array_equal(sham[0], pulse(transfer(first, models[0]), 2, 1, 0))
    trials = []
    for d in (first, twin):
        trials.append(
            np.stack(
                [pulse(d, j, k, 2 * s - 1) for j, k, s in np.ndindex(6, 2, 2)]
            ).reshape(6, 2, 2, *sham.shape[1:])
        )
    real = np.stack(trials)
    np.testing.assert_array_equal(state(first), state(twin))
    for j, k, s in np.ndindex(6, 2, 2):
        np.testing.assert_array_equal(
            real[0, j, k, s], pulse(transfer(first, models[0]), j, k, 2 * s - 1)
        )

    def flags(a):
        m = models[0]
        joint = (a[..., :6] < m.jnt_range[:, 0]) | (a[..., :6] > m.jnt_range[:, 1])
        ctrl = (a[..., 18:24] < m.actuator_ctrlrange[:, 0]) | (
            a[..., 18:24] > m.actuator_ctrlrange[:, 1]
        )
        return np.stack(
            [
                np.any(abs(a[..., 24:30]) >= 3.5 - 1e-9, axis=-1),
                a[..., 36] > 0,
                np.any(joint | ctrl, axis=-1),
            ],
            axis=-1,
        )

    excluded = flags(real).any((0, 3, 4)) | flags(sham).any((0, 1))
    return state(first), real, sham, excluded


def image_grid(cam, d, initial, real, sham):
    frames = real[..., SAMPLES, :6]
    null = sham[1, SAMPLES, :6] + (frames[0] - sham[0, SAMPLES, :6])
    if np.any(null < d.model.jnt_range[:, 0]) or np.any(null > d.model.jnt_range[:, 1]):
        raise ValueError("null outside joint limits")
    positions = np.concatenate((frames, null[None]))
    start = expose(cam, d, initial)
    imgs = {
        i: np.empty((*positions.shape[:-1], 128 // i, 208 // i, 3), dtype=np.uint8)
        for i in (2, 8)
    }
    for ix in np.ndindex(positions.shape[:-1]):
        frame = expose(cam, d, positions[ix])
        for i, out in imgs.items():
            out[ix] = average(frame, i)
    np.testing.assert_array_equal(start, expose(cam, d, initial))
    zero = np.stack([expose(cam, d, q) for q in sham[:, SAMPLES, :6].reshape(-1, 6)])
    return {
        "start": start,
        "positions": positions,
        "zero": zero.reshape(2, 5, 128, 208, 3),
        "coarse": imgs[8],
        "fine": imgs[2],
    }


def contrasts(image: np.ndarray, threshold: int, start: int) -> np.ndarray:
    # bare, loaded, optical control × servo × strength × sign × exposure × y × x × rgb
    dx = image[:, :, :, 1].astype(np.int16) - image[:, :, :, 0]
    present = detect(dx, threshold, start)
    return np.stack(
        [
            present[i] & present[j] & detect(dx[i] - dx[j], threshold, start)
            for i, j in ((1, 0), (2, 0), (1, 2))
        ]
    )


def run(b0: Path) -> None:
    root = new_run("b0m-")
    print(root, flush=True)
    models = [plant(loaded=b) for b in (False, True)]
    optics = optical_model()
    cam = viewer(optics, 0.0)
    d = mj.MjData(optics)
    here = Path(__file__).parent
    files = [
        Path(__file__),
        here / "B0_MATCHED.md",
        here / "calibrate.py",
        here / "bench.py",
        here / "vision.py",
        REPO / "src/mirror_lab_env.py",
        ASSET,
        b0 / "manifest.json",
    ]
    for f in files[:5]:
        (root / f.name).write_bytes(f.read_bytes())
    data = {
        "input": b0.name,
        "sources": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "t_ms": TIMES,
        "thresholds": THRESHOLDS,
        "seed": SEEDS,
        "view": 0,
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "order": ["bare", "loaded", "null"],
        "outcomes": ["total", "passive", "residual"],
        "flags": ["torque", "contact", "limit"],
        "axes": ["world", "joint", "strength", "sign", "time", "row", "column", "rgb"],
    }
    (root / "manifest.json").write_text(json.dumps(data, indent=2))
    scores = []
    for seed in SEEDS:
        with np.load(b0 / f"{seed}.npz") as f:
            before = f["runs"][:, 0, :, :2]
            origin = f["origins"][:, 0]
        for ix, pose in enumerate(paired_poses(seed)):
            init, real, sham, excluded = mechanics_grid(models, pose)
            np.testing.assert_array_equal(real[0, ..., :6], before[ix, ..., :6])
            np.testing.assert_array_equal(real[0, ..., 12:], before[ix, ..., 12:])
            images = image_grid(cam, d, origin[ix, :6], real, sham)
            np.savez_compressed(
                root / f"{seed}-{ix}.npz",
                init=init,
                real=real,
                sham=sham,
                excluded=excluded,
                **images,
            )
            scores.append(
                {
                    "seed": seed,
                    "pose": ix,
                    "flags": excluded.tolist(),
                    "scores": {
                        f"{res}_{v}_{start}": contrasts(images[res], v, start).tolist()
                        for res in ("fine", "coarse")
                        for v in THRESHOLDS
                        for start in (0, 2)
                    },
                }
            )
        print(seed, flush=True)
    (root / "scores.json").write_text(json.dumps(scores, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
