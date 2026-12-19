"""Render the previously observed B0 positions in the M1 virtual viewpoint."""

import hashlib
import json
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from src.mirror_lab_env import EXTENT, GLASS, MirrorLens, RGBMirrorCamera

from .. import REPO, new_run
from .bench import ASSET, SEEDS, plant

TIMES = (32, 64, 96, 128, 160)
SAMPLES = np.array(TIMES) // 2 - 1
VIEWS = (-0.20, 0.0, 0.20)
THRESHOLDS = (16, 32, 64)


def optical_model() -> mj.MjModel:
    """Optical copy only. The noncolliding mirror is outside reflected ray groups."""
    tree = ET.parse(ASSET)
    tree.find("compiler").set("meshdir", str(ASSET.parent / "assets"))
    world = tree.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="bench",
        type="plane",
        pos="0 0 -.004",
        size=".8 .8 .05",
        rgba=".76 .77 .74 1",
        group="1",
    )
    ET.SubElement(
        world,
        "geom",
        name="mirror",
        type="box",
        contype="0",
        conaffinity="0",
        group="4",
        pos=" ".join(map(str, GLASS)),
        size=f"{EXTENT[0]} .001 {EXTENT[1]}",
    )
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    base = plant()
    for field in ("body_pos", "jnt_axis", "jnt_pos", "jnt_range", "body_quat"):
        np.testing.assert_array_equal(getattr(m, field), getattr(base, field))
    return m


def viewer(model: mj.MjModel, offset: float, width: int = 208) -> RGBMirrorCamera:
    depth = MirrorLens().depth
    virtual_y = 2 * GLASS[1] - depth
    pan = np.rad2deg(np.arctan2(-offset, -virtual_y))
    return RGBMirrorCamera(
        model, MirrorLens(lateral=offset, pan=pan), width=width, height=width * 8 // 13
    )


def expose(camera: RGBMirrorCamera, data: mj.MjData, pose: np.ndarray) -> np.ndarray:
    data.qpos[:] = pose
    mj.mj_forward(camera.model, data)
    return camera.expose(data)


def average(rgb: np.ndarray, factor: int) -> np.ndarray:
    h, w, c = rgb.shape
    return np.rint(
        rgb.reshape(h // factor, factor, w // factor, factor, c).mean((1, 3))
    ).astype(np.uint8)


def render(camera: RGBMirrorCamera, origins: np.ndarray, positions: np.ndarray) -> dict:
    d = mj.MjData(camera.model)
    imgs = {
        i: np.empty(positions.shape[:-1] + (128 // i, 208 // i, 3), dtype=np.uint8)
        for i in (2, 8)
    }
    initial = []
    for j in range(len(origins)):
        base = expose(camera, d, origins[j, 0, :6])
        for load in (0, 1):
            first = expose(camera, d, origins[j, load, :6])
            control = expose(camera, d, origins[j, load, :6])
            np.testing.assert_array_equal(first, control)
            initial.append(first)
        for idx in np.ndindex(positions.shape[1:-1]):
            k = (j, *idx)
            frame = expose(camera, d, positions[k])
            for i, rows in imgs.items():
                rows[k] = average(frame, i)
        np.testing.assert_array_equal(base, expose(camera, d, origins[j, 0, :6]))
    return {
        "start": np.stack(initial).reshape(8, 2, 128, 208, 3),
        "fine": imgs[2],
        "coarse": imgs[8],
    }


def detect(difference: np.ndarray, threshold: int, start: int = 0) -> np.ndarray:
    pixels = (abs(difference[..., start:, :, :, :]).max(-1) >= threshold).sum((-1, -2))
    return ((pixels[..., 1:] >= 2) & (pixels[..., :-1] >= 2)).any(-1)


def score(frames: np.ndarray) -> dict:
    # pose, load, actuator, sign, time, height, width, color
    delta = frames[:, :, :, 1].astype(np.int16) - frames[:, :, :, 0]
    out = {}
    for cut in THRESHOLDS:
        for start in (0, 2):
            a = detect(delta, cut, start)
            posture = a[::2] & a[1::2] & detect(delta[::2] - delta[1::2], cut, start)
            payload = a[:, 1] & a[:, 0] & detect(delta[:, 1] - delta[:, 0], cut, start)
            out[f"{cut}_{start}"] = {
                "direct": a.sum((0, 1)).tolist(),
                "posture": posture.sum((0, 1)).tolist(),
                "payload": payload.sum(0).tolist(),
            }
    return out


def run(source: Path) -> None:
    root = new_run("b0v-")
    print(root, flush=True)
    model = optical_model()
    files = [
        Path(__file__),
        Path(__file__).with_name("B0_VISION.md"),
        ASSET,
        REPO / "src/mirror_lab_env.py",
        source / "manifest.json",
        *(source / f"{s}.npz" for s in SEEDS),
    ]
    for f in files[:2]:
        (root / f.name).write_bytes(f.read_bytes())
    meta = {
        "source": source.name,
        "hashes": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "t_ms": TIMES,
        "offsets_m": VIEWS,
        "mirror": GLASS.tolist(),
        "grid": [208, 128],
        "cuts": THRESHOLDS,
        "axes": ["pose", "load", "drive", "sign", "time", "y", "x", "rgb"],
        "numpy": np.__version__,
        "mujoco": mj.__version__,
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    rows = []
    for seed in SEEDS:
        with np.load(source / f"{seed}.npz") as f:
            positions = f["runs"][:, :, :, 1][:, :, :, :, SAMPLES, :6]
            origins = f["origins"]
            if positions.shape != (8, 2, 6, 2, 5, 6):
                raise ValueError("invalid trajectory shape")
        for i, x in enumerate(VIEWS):
            cam = viewer(model, x)
            arrays = render(cam, origins, positions)
            np.savez_compressed(
                root / f"{seed}-{i}.npz",
                **arrays,
                positions=positions,
                eye=cam.eye,
                virtual=cam.virtual,
                axes=cam.axes,
                pixel=cam.pixel_rad,
            )
            for label in ("coarse", "fine"):
                rows.append(
                    {
                        "seed": seed,
                        "offset": x,
                        "label": label,
                        "scores": score(arrays[label]),
                    }
                )
            print(seed, i, flush=True)
    (root / "scores.json").write_text(json.dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
