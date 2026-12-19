"""B0. Counterfactual physics copies for the measurement floor, no neural policy."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from .. import new_run
from .bench import (
    ASSET,
    MASS,
    MECHANICS_SOURCE,
    SCALE,
    SEEDS,
    SUBSTEPS,
    TICK,
    fork,
    paired_poses,
    plant,
    settle,
)

TICKS = 40
WIDTH = 16
KINDS = ("small", "strong", "passive")
MAG = (0.025, 0.060, 1.0)
OBS = ["position", "instrument", "velocity", "command", "torque", "external"]
HERE = Path(__file__).parent


def pulse(initial: mj.MjData, axis: int, kind: int, sign: int) -> np.ndarray:
    """Save all 2 ms substeps. Tick t ends at row 2t−1 (one-based ticks)."""
    d = fork(initial)
    model = d.model
    out = np.empty((SUBSTEPS * TICKS, 37))
    value = sign * MAG[kind]
    if kind == 2:
        d.qfrc_applied[axis] = value
    else:
        d.ctrl[axis] += value
    for i, row in enumerate(out):
        if i == WIDTH * SUBSTEPS:
            d.ctrl[:] = initial.ctrl
            d.qfrc_applied[:] = 0
        mj.mj_step(model, d)
        row[:6] = d.qpos
        row[6:12] = d.sensordata if d.sensordata.size else 0.0
        row[12:18] = d.qvel
        row[18:24] = d.ctrl
        row[24:30] = d.actuator_force
        row[30:36] = d.qfrc_applied
        row[36] = d.ncon
    if not np.isfinite(out).all():
        raise ValueError("nonfinite samples")
    return out


def resolved(
    measured: np.ndarray, exact: np.ndarray, *, direct: bool = False
) -> np.ndarray:
    """Last two dimensions are time and channel. Return an indicator per channel."""
    sign = np.sign(measured)
    valid = (abs(measured) >= 3) & (abs(exact) > 2) & (sign == np.sign(exact))
    if direct:
        valid &= sign > 0
    return (
        valid[..., 1:, :] & valid[..., :-1, :] & (sign[..., 1:, :] == sign[..., :-1, :])
    )


def measurements(runs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # pose × load × actuator × kind × sign × substep × feature
    x = runs[..., SUBSTEPS - 1 :: SUBSTEPS, :12] / SCALE
    q = np.rint(x)
    return tuple(v[:, :, :, :, 1] - v[:, :, :, :, 0] for v in (q, x))


def summarize(runs: np.ndarray, origins: np.ndarray, model: mj.MjModel) -> dict:
    q, x = measurements(runs)
    # pose, load, actuator, pulse, time, sensor
    ok = resolved(q, x, direct=True).any(axis=-2)
    direct = np.stack([ok[:, :, i, :, i] for i in range(6)], axis=-1)
    out = {
        "direct": direct.sum(axis=(0, 1)).tolist(),
        "direct_total_per_kind": int(direct.size // 3),
        "max_start_velocity": float(np.max(abs(origins[..., 6:]))),
        "max_torque": float(np.max(abs(runs[..., 24:30]))),
        "torque_limit_samples": int((abs(runs[..., 24:30]) >= 3.5 - 1e-9).sum()),
        "joint_limit_samples": int(
            (
                (runs[..., :6] < model.jnt_range[:, 0])
                | (runs[..., :6] > model.jnt_range[:, 1])
            ).sum()
        ),
        "control_limit_samples": int(
            (
                (runs[..., 18:24] < model.actuator_ctrlrange[:, 0])
                | (runs[..., 18:24] > model.actuator_ctrlrange[:, 1])
            ).sum()
        ),
        "contact_samples": int((runs[..., 36] > 0).sum()),
    }
    for factor in ("posture", "payload"):

        def contrast(z, factor=factor):
            if factor == "posture":
                return (z[::2] - z[1::2]).reshape(-1, *z.shape[2:])
            return z[:, 1] - z[:, 0]

        qi, xi = contrast(q), contrast(x)
        mask = resolved(qi, xi)
        for i in range(6):
            mask[:, i, :, :, i] = False
        out[factor] = {}
        for name, sl in [("encoder", slice(0, 6)), ("inertial", slice(6, 12))]:
            g = mask[..., sl]
            per_channel = g.any(axis=-2)
            visible = per_channel.any(axis=-1)
            counts = visible.sum(axis=0).T
            out[factor][name] = {
                "hits": counts.tolist(),
                "trials_per_axis": len(visible),
                "per_channel": per_channel.sum(axis=0).tolist(),
                "strong_fraction": float(visible[:, :, 1].mean()),
                "strong_continuous_peak_bins": [],
                "strong_first_ms": [],
                "strong_duration_ms": [],
            }
            # Count unique 4 ms samples participating in any qualifying pair.
            for i in range(6):
                raw = abs(xi[:, i, 1, :, sl]).copy()
                if name == "encoder":
                    raw[..., i] = 0
                t = g[:, i, 1].any(axis=-1)
                edges = np.pad(t, ((0, 0), (0, 1))) | np.pad(t, ((0, 0), (1, 0)))
                table = out[factor][name]
                table["strong_continuous_peak_bins"].append(
                    raw.max(axis=(1, 2)).tolist()
                )
                table["strong_first_ms"].append(
                    [
                        int((r.argmax() + 1) * TICK * 1000) if r.any() else None
                        for r in t
                    ]
                )
                table["strong_duration_ms"].append(
                    (edges.sum(1) * TICK * 1000).tolist()
                )
    return out


def acquire(
    root: Path, seed: int, models: list[mj.MjModel], bare: list[mj.MjModel]
) -> dict:
    poses = paired_poses(seed)
    runs = np.empty((len(poses), 2, 6, 3, 2, TICKS * SUBSTEPS, 37))
    origins = np.empty((len(poses), 2, 12))
    sham = np.empty((len(poses), 2, TICKS * SUBSTEPS, 37))
    for j, pose in enumerate(poses):
        for load, m in enumerate(models):
            d = settle(m, pose)
            uninstrumented = settle(bare[load], pose)
            origins[j, load] = np.r_[d.qpos, d.qvel]
            same = sham[j, load] = pulse(d, 0, 0, 0)
            np.testing.assert_array_equal(same, pulse(d, 1, 1, 0))
            for i, kind, s in np.ndindex(6, 3, 2):
                row = pulse(d, i, kind, 2 * s - 1)
                control = pulse(uninstrumented, i, kind, 2 * s - 1)
                np.testing.assert_array_equal(row[:, :6], control[:, :6])
                np.testing.assert_array_equal(row[:, 12:], control[:, 12:])
                runs[j, load, i, kind, s] = row
            np.testing.assert_array_equal(origins[j, load], np.r_[d.qpos, d.qvel])
    np.savez_compressed(
        root / f"{seed}.npz", runs=runs, origins=origins, sham=sham, poses=poses
    )
    return summarize(runs, origins, models[0])


def run() -> Path:
    root = new_run("b0-")
    print(root, flush=True)
    inputs = [
        Path(__file__),
        HERE / "bench.py",
        HERE / "B0.md",
        ASSET,
        MECHANICS_SOURCE / "contingency_body.py",
        MECHANICS_SOURCE / "somatic_body.py",
    ]
    for path in inputs[:3]:
        shutil.copy(path, root)
    models = [plant(loaded=x, instrument=True) for x in (False, True)]
    bare = [plant(loaded=x) for x in (False, True)]
    for name in (
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrllimited",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "jnt_range",
        "dof_damping",
        "dof_armature",
    ):
        np.testing.assert_array_equal(
            getattr(models[0], name), getattr(models[1], name)
        )
    meta = {
        "sources": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},
        "python": sys.version,
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "substep_s": TICK / SUBSTEPS,
        "sample_s": TICK,
        "pulse_ticks": WIDTH,
        "shape": ["pose", "load", "actuator", "pulse", "sign", "substep", "feature"],
        "loads_kg": [0, MASS],
        "kinds": KINDS,
        "magnitudes": MAG,
        "sign": [-1, 1],
        "features": [f"{k}_{j}" for k in OBS for j in range(6)] + ["contacts"],
        "units": ["radian"] * 6
        + ["m/s^2"] * 3
        + ["rad/s"] * 3
        + ["rad/s"] * 6
        + ["radian"] * 6
        + ["N m"] * 12
        + ["count"],
        "bins": SCALE.tolist(),
        "order": [models[0].joint(i).name for i in range(6)],
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    scores = {}
    for seed in SEEDS:
        scores[seed] = acquire(root, seed, models, bare)
        print(seed, scores[seed]["direct"][1], flush=True)
    (root / "scores.json").write_text(json.dumps(scores, allow_nan=False, indent=2))
    return root


if __name__ == "__main__":
    run()
