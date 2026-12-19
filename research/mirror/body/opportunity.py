"""01d. Cross recorded command sequences and physical states, entirely offline."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from .. import REPO, new_run
from .bench import ASSET, COUNT, HOME, SEEDS, SPAN, SUBSTEPS, fork, plant, settle
from .matched import state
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

STEPS = 40
STARTS = np.arange(125, 1500, 250)[:, None] + np.array([0, 1500])
CONDITIONS = ("intact", "cut_sense", "cut_lateral")
CONTEXTS = ("visited", "settled")
SUBSTEP = {
    "q": slice(0, 6),
    "dq": slice(6, 12),
    "force": slice(12, 18),
    "ctrl": slice(18, 24),
    "contact": 24,
    "limit": 25,
    "clip": 26,
}


def simulate(origin: mj.MjData, actions: np.ndarray) -> np.ndarray:
    d = fork(origin)
    m = d.model
    low, high = m.actuator_ctrlrange.T
    data = np.empty((len(actions), SUBSTEPS, 27))
    for step, delta in enumerate(actions):
        target = d.ctrl + delta * COUNT
        d.ctrl[:] = np.clip(target, low, high)
        clipped = (target != d.ctrl).any()
        for k in range(SUBSTEPS):
            mj.mj_step(m, d)
            limit = (d.qpos < m.jnt_range[:, 0]) | (d.qpos > m.jnt_range[:, 1])
            data[step, k] = (
                *d.qpos,
                *d.qvel,
                *d.actuator_force,
                *d.ctrl,
                d.ncon,
                limit.any(),
                clipped,
            )
    return data.reshape(-1, data.shape[-1])


def verify(x: np.ndarray, raw: dict, start: int) -> None:
    block = x.reshape(-1, SUBSTEPS, x.shape[-1])
    segment = slice(start, start + len(block))
    for col in ("q", "dq", "force", "contact"):
        np.testing.assert_array_equal(block[..., SUBSTEP[col]], raw[col][segment])
    np.testing.assert_array_equal(block[:, -1, SUBSTEP["ctrl"]], raw["ctrl"][segment])
    np.testing.assert_array_equal(
        block[..., SUBSTEP["limit"]], raw["limit"][segment].any(-1)
    )
    np.testing.assert_array_equal(
        block[:, -1, SUBSTEP["clip"]], raw["clipped"][segment].any(-1)
    )


def visited(m: mj.MjModel, raw: dict) -> dict[int, mj.MjData]:
    d = settle(m, raw["initial"])
    np.testing.assert_array_equal(d.qpos, raw["initial_q"])
    np.testing.assert_array_equal(
        simulate(d, raw["delta"])[:, :6], raw["q"].reshape(-1, m.nq)
    )
    points = {}
    for i, ctrl in enumerate(raw["ctrl"]):
        if i in STARTS:
            points[i] = fork(d)
        d.ctrl[:] = ctrl
        mj.mj_step(m, d, nstep=SUBSTEPS)
    return points


def renewed(m: mj.MjModel, seed: int) -> list[tuple[mj.MjData, mj.MjData]]:
    offsets = np.random.default_rng(seed + 73000).uniform(-0.75, 0.75, (len(STARTS), 6))
    return [(settle(m, HOME + v * SPAN), settle(m, HOME - v * SPAN)) for v in offsets]


def optics(camera, data: mj.MjData, paths: np.ndarray) -> dict[str, np.ndarray]:
    poses = paths[..., SAMPLES, :6]
    arrays = {
        key: np.empty((*poses.shape[:-1], 128 // f, 208 // f, 3), dtype=np.uint8)
        for key, f in (("fine", 2), ("coarse", 8))
    }
    for idx in np.ndindex(poses.shape[:-1]):
        frame = expose(camera, data, poses[idx])
        arrays["fine"][idx] = average(frame, 2)
        arrays["coarse"][idx] = average(frame, 8)
    return arrays


def differences(frames: np.ndarray, threshold: int) -> dict[str, np.ndarray]:
    # axes: pair, state, action, time, height, width, channel
    x = frames.astype(np.int16)
    d = x[:, :, 0] - x[:, :, 1]
    direct = detect(d, threshold)
    interaction = detect(d[:, 0] - d[:, 1], threshold)
    result = {
        "first": direct[:, 0],
        "second": direct[:, 1],
        "interaction": interaction,
        "both_and_interaction": direct.all(1) & interaction,
    }
    if x.shape[2] == 3:
        actual = np.stack([x[:, 0, 0], x[:, 1, 1]], axis=1)
        result["hold"] = detect(actual - x[:, :, 2], threshold)
    return result


def check_detection() -> None:
    frames = np.zeros((3, 2, 2, 5, 1, 2, 3), np.uint8)
    frames[1, 0, 0, -1] = frames[1, 1, 1, -1] = 255
    frames[2, 0, 0, -2:] = frames[2, 1, 1, -2:] = 255
    scores = differences(frames, 32)
    for item in scores.values():
        np.testing.assert_array_equal(item, [False, False, True])


def physically_clean(paths: np.ndarray) -> np.ndarray:
    torque = (abs(paths[..., SUBSTEP["force"]]) >= 3.5 - 1e-9).any(-1)
    unsafe = (paths[..., 24:] > 0).any(-1)
    return ~(torque | unsafe).any((1, 2, 3))


def study(m, camera, data, fresh, source: Path) -> tuple[dict, dict]:
    with np.load(source) as archive:
        raw = {name: archive[name] for name in archive.files if name != "trace"}
    points = visited(m, raw)
    commands = np.stack([raw["delta"][i : i + STEPS] for i in STARTS.ravel()]).reshape(
        len(STARTS), 2, STEPS, m.nu
    )
    motor = raw["motor"][:, raw["motors"]].sum(-1, dtype=np.int32)
    np.testing.assert_array_equal(motor[:, :, 1] - motor[:, :, 0], raw["delta"])
    record = {"actions": commands, "starts": STARTS}
    scores = {}
    for context in CONTEXTS:
        trials, initials = [], []
        for i, (t1, t2) in enumerate(STARTS):
            states = (points[t1], points[t2]) if context == "visited" else fresh[i]
            initial = np.stack([state(d) for d in states])
            initials.append(initial)
            actions = list(commands[i])
            if context == "visited":
                actions.append(np.zeros_like(actions[0]))
            paths = np.stack(
                [np.stack([simulate(d, a) for a in actions]) for d in states]
            )
            if context == "visited":
                verify(paths[0, 0], raw, t1)
                verify(paths[1, 1], raw, t2)
            np.testing.assert_array_equal(initial, np.stack([state(d) for d in states]))
            trials.append(paths)
        paths = np.stack(trials)
        if not np.isfinite(paths).all():
            raise ValueError("nonfinite physical observation")
        clean = physically_clean(paths)
        record[context + "_states"] = np.stack(initials)
        record[context + "_paths"] = paths
        scores[context] = {"clean": clean.tolist()}
        for resolution, frames in optics(camera, data, paths).items():
            record[f"{context}_{resolution}"] = frames
            scores[context][resolution] = {
                str(cut): {k: v.tolist() for k, v in differences(frames, cut).items()}
                for cut in THRESHOLDS
            }
    return record, scores


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(sources: list[Path]) -> None:
    check_detection()
    root = new_run("opportunity-")
    print(root, flush=True)
    m = plant()
    camera = viewer(optical_model(), 0.0)
    data = mj.MjData(camera.model)
    here = Path(__file__).parent
    files = [
        Path(__file__),
        here / "OPPORTUNITY.md",
        here / "vision.py",
        here / "bench.py",
        here / "matched.py",
        ASSET,
        REPO / "src/mirror_lab_env.py",
        REPO / "src/contingency_body.py",
        REPO / "src/somatic_body.py",
    ]
    for f in files[:5]:
        shutil.copy(f, root)
    archives = []
    for name, path in zip("abc", sources, strict=True):
        meta = json.loads((path / "manifest.json").read_text())
        if (meta["bursts"], meta["balanced"]) != (name != "a", name == "c"):
            raise ValueError("expected 01a, 01b and 01c, in that order")
        cuts = CONDITIONS + (("cut_both",) if name != "a" else ())
        if name == "c":
            cuts += ("cut_adaptation",)
        for seed in SEEDS:
            for edition in (0, 1):
                for condition in cuts:
                    f = path / f"{seed}-{edition}-{condition}.npz"
                    archives.append((seed, edition, name, condition, f))
    manifest = {
        "sources": {f.name: sha(f) for f in files},
        "input": {f"{p.name}/manifest.json": sha(p / "manifest.json") for p in sources},
        "recordings": {f"{f.parent.name}/{f.name}": sha(f) for *_, f in archives},
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "starts": STARTS.tolist(),
        "t_ms": TIMES,
        "thresholds": THRESHOLDS,
        "image_axes": ["pair", "state", "action", "time", "y", "x", "rgb"],
        "actions": ["earlier", "later", "hold (visited only)"],
        "mechanical_channels": [
            "q*6",
            "dq*6",
            "force*6",
            "ctrl*6",
            "ncon",
            "limit",
            "clip",
        ],
        "optics": {
            "eye": camera.eye.tolist(),
            "virtual": camera.virtual.tolist(),
            "axes": camera.axes.tolist(),
            "grid": [208, 128],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    for seed in SEEDS:
        fresh = renewed(m, seed)
        for key, edition, name, condition, f in archives:
            if key != seed:
                continue
            arrays, scores = study(m, camera, data, fresh, f)
            np.savez_compressed(root / f"{name}-{f.name}", **arrays)
            rows.append(
                {
                    "seed": seed,
                    "edition": edition,
                    "design": name,
                    "condition": condition,
                    "scores": scores,
                }
            )
            print(name, seed, edition, condition, flush=True)
        (root / f"scores-{seed}.json").write_text(
            json.dumps([r for r in rows if r["seed"] == seed], allow_nan=False)
        )
    (root / "scores.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs=3, type=Path, help="01a 01b 01c run paths")
    run(parser.parse_args().sources)
