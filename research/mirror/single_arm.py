"""Exploratory single-arm optical interventions, as specified in SINGLE_ARM.md."""

import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from neuron import _paula_rust
from neuron.streams.graph import TRACE

from src.dynamic_mirror_brain import DynamicMirrorBrain
from src.mirror_lab_env import (
    DT,
    HOME,
    SETTLE,
    SUBSTEPS,
    MirrorPairWorld,
    RGBMirrorCamera,
    build_xml,
    leads,
)

from . import REPO, new_run

HERE = Path(__file__).resolve().parent
TICKS = 1500
SEEDS = (11, 23, 44, 77)


class Scope:
    """Read values in the native execution, with no extra tick."""

    def __init__(self, stream):
        self.source = stream
        self.ports = ()

    def run(self, frames, period=1):
        self.activity = self.source.run(frames, period, trace=self.ports)
        return self.activity

    def branch(self):
        return self.source.branch()


def snapshot(brains, world):
    # Mark visibility is stored on MjModel, so isolate it along with MjData.
    w = copy.copy(world)
    w.data = copy.deepcopy(world.data)
    w.model = w.data.model
    if w.model is world.model:
        raise RuntimeError("Expected independent MjModel")
    twins = []
    for b in brains:
        twin = copy.copy(b)
        twin.stream = b.stream.branch()
        twin._input_buf = b._input_buf.copy()
        twin.last_spikes = b.last_spikes.copy()
        twins.append(twin)
    return twins, w


def camera(model):
    return RGBMirrorCamera(model, width=26, height=16)


class OneArm:
    set_mark = MirrorPairWorld.set_mark

    def __init__(self, *, velocity_sensors: bool = False):
        xml = ET.fromstring(
            build_xml(
                with_distractor=True, colorful_backdrop=True, colored_distractor=True
            )
        )
        for group, key in [
            ("worldbody", "name"),
            ("actuator", "name"),
            ("contact", "body1"),
        ]:
            parent = xml.find(group)
            for child in list(parent):
                if child.get(key, "").startswith("arm1_"):
                    parent.remove(child)
        if velocity_sensors:
            sensors = xml.find("sensor")
            if sensors is None:
                sensors = ET.SubElement(xml, "sensor")
            for joint in ("arm0_Rotation", "arm0_Pitch"):
                ET.SubElement(sensors, "jointvel", joint=joint, name="speed_" + joint)
        self.model = m = mj.MjModel.from_xml_string(
            ET.tostring(xml, encoding="unicode")
        )
        if (m.nu, m.na, m.nq) != (2, 2, 7) or any(
            (m.body(i).name or "").startswith("arm1_") for i in range(m.nbody)
        ):
            raise ValueError("unexpected scene")
        self.data = d = mj.MjData(m)
        self._mark_ids = {
            "arm0": m.geom("mark_arm0").id,
            "wall": m.geom("mark_wall").id,
        }
        self._wall_mark_bid = m.body("wall_mark_body").id
        self.set_mark("none")
        d.qpos[1:] = HOME
        self.step_count = 0
        self.coils = leads((1, 2))
        for _ in range(SETTLE):
            d.qpos[0] = d.qvel[0] = 0
            mj.mj_step(m, d)

    def step(self, drive):
        d = self.data
        d.ctrl[:] = np.clip(
            (np.clip(drive, 0, 1)[:, None] * self.coils).sum(axis=0), -1, 1
        )

        def block(t):
            d.qpos[0] = 0.28 * math.sin(2 * math.pi * 0.65 * (t * (DT * SUBSTEPS)))
            d.qvel[0] = 0

        block(self.step_count)
        mj.mj_step(self.model, d, nstep=SUBSTEPS)
        self.step_count += 1
        block(self.step_count)


def run(folder, name, brain, world, target="none", photo=False, replay=None, n=TICKS):
    world.set_mark(target, "cobalt")
    cam = camera(world.model)
    still = None
    if photo:
        still = cam.expose(world.data).copy()
        world.set_mark("none", "cobalt")
    scope = brain.stream = Scope(brain.stream)
    scope.ports = tuple((i, 0) for i in brain.regions["agency"])
    rows = []
    for t in range(n):
        rgb = (
            replay[t]
            if replay is not None
            else still
            if photo
            else cam.expose(world.data)
        )
        drive = brain.step(rgb)
        world.step(drive)
        d = world.data
        rows.append(
            (
                rgb.copy(),
                drive.copy(),
                d.ctrl.copy(),
                d.qpos.copy(),
                d.qvel.copy(),
                np.packbits(brain.last_spikes),
                scope.activity.trace[0].astype("f4"),
                brain.self_surprise_spikes().sum(),
                brain.probe_axis_spikes().sum(),
            )
        )
    keys = (
        "rgb",
        "drive",
        "ctrl",
        "pose",
        "vel",
        "spikes",
        "agency",
        "surprise",
        "probe",
    )
    a = dict(zip(keys, map(np.stack, zip(*rows))))
    if not all(np.isfinite(v).all() for v in a.values()):
        raise ValueError(name)
    np.savez_compressed(folder / f"{name}.npz", **a)
    return a


def metrics(row, clean):
    delta = np.rad2deg(abs(row["pose"][:, 1:3] - clean["pose"][:, 1:3]))
    pixels = np.any(row["rgb"] != clean["rgb"], axis=3).sum(axis=(1, 2))
    return {
        "firstPixels": int(pixels[0]),
        "differentRGBFrames": int((pixels > 0).sum()),
        "surprise": int(row["surprise"].sum()),
        "probe": int(row["probe"].sum()),
        "drives": int((row["drive"] != clean["drive"]).any(axis=1).sum()),
        "peak": float(delta.max()),
    }


def trial(out, seed):
    brain = DynamicMirrorBrain(seed)
    world = OneArm()

    def branch(key, **kwargs):
        pair, w = snapshot([brain], world)
        return run(out, key, pair[0], w, **kwargs)

    for exposure in [0, 30]:
        key = f"{seed}-{exposure}"
        summary = {}
        for medium in ["live", "photo"]:
            for location, target in [
                ("clean", "none"),
                ("wrist", "arm0"),
                ("wall", "wall_behind_arm0"),
            ]:
                label = f"{medium}-{location}"
                row = branch(f"{key}-{label}", target=target, photo=medium == "photo")
                if location == "clean":
                    clean = row
                    if medium == "live":
                        replay = branch(f"{key}-replay", replay=clean["rgb"])
                        for k in clean:
                            if not np.array_equal(replay[k], clean[k]):
                                raise ValueError(f"replay mismatch {key} {k}")
                if medium == "photo":
                    if not np.all(row["rgb"] == row["rgb"][0]):
                        raise ValueError("photo moved")
                    with np.load(out / f"{key}-live-{location}.npz") as live:
                        if not np.array_equal(row["rgb"][0], live["rgb"][0]):
                            raise ValueError("first image mismatch")
                summary[label] = metrics(row, clean)
        print(key, summary, flush=True)
        (out / f"{key}.json").write_text(json.dumps(summary, indent=2))
        if exposure == 0:
            run(out, f"{seed}-experience", brain, world, n=7500)


if __name__ == "__main__":
    out = new_run("m1-solo-")
    print(out, flush=True)
    files = [
        Path(__file__),
        HERE / "SINGLE_ARM.md",
        HERE / "__init__.py",
        REPO / "src/mirror_body.py",
        REPO / "src/contingency_body.py",
        REPO / "src/indicator_body.py",
        REPO / "src/somatic_body.py",
        REPO / "assets/trs_so_arm100/so_arm100.xml",
        REPO / "src/dynamic_mirror_brain.py",
        REPO / "src/mirror_lab_env.py",
        Path(_paula_rust.__file__),
    ]
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
                },
                "mujoco": mj.__version__,
                "numpy": np.__version__,
                "python": sys.version,
                "seeds": SEEDS,
                "trace": TRACE,
                "ports": "agency 0..83 input 0",
                "spikes": "packed big bit order by cell ID",
            },
            indent=2,
        )
    )
    for seed in SEEDS:
        trial(out, seed)
