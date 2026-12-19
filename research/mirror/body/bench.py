"""Six native SO-ARM100 servos. The optional instrument never drives a motor."""

import xml.etree.ElementTree as ET
from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np

from src.contingency_body import HOME, SPAN, mechanics
from src.somatic_body import ASSET, COUNT

SEEDS = (11, 23, 44, 77)
TICK = 0.004
SUBSTEPS = 2
MASS = 0.120
SCALE = np.array([COUNT] * 6 + [0.10] * 3 + [0.02] * 3)
MECHANICS_SOURCE = Path(__file__).resolve().parents[3] / "src"


def plant(*, loaded: bool = False, instrument: bool = False) -> mj.MjModel:
    original = mechanics()
    if instrument:
        tree = ET.parse(ASSET)
        tree.find("compiler").set("meshdir", str(ASSET.parent / "assets"))
        ET.SubElement(
            tree.find("worldbody"),
            "geom",
            name="bench",
            type="plane",
            pos="0 0 -.004",
            size=".8 .8 .05",
            rgba=".76 .77 .74 1",
        )
        jaw = tree.find(".//body[@name='Fixed_Jaw']")
        ET.SubElement(
            jaw,
            "site",
            name="instrument",
            pos=jaw.find("inertial").get("pos"),
            size=".001",
            rgba="0 0 0 0",
            group="5",
        )
        sensors = ET.SubElement(tree.getroot(), "sensor")
        ET.SubElement(sensors, "accelerometer", site="instrument", name="acc")
        ET.SubElement(sensors, "gyro", site="instrument", name="gyro")
        model = mj.MjModel.from_xml_string(
            ET.tostring(tree.getroot(), encoding="unicode")
        )
        for field in (
            "body_mass",
            "body_inertia",
            "geom_pos",
            "jnt_range",
            "geom_size",
            "actuator_biasprm",
            "actuator_gainprm",
        ):
            np.testing.assert_array_equal(
                getattr(model, field), getattr(original, field)
            )
        if model.nsensordata != 6:
            raise ValueError("missing instrument channels")
    else:
        model = original
    if loaded:
        # Rigid load with isotropic inertia centered at the preexisting COM.
        gains = model.actuator_gainprm.copy()
        bias = model.actuator_biasprm.copy()
        j = model.body("Fixed_Jaw").id
        model.body_mass[j] += MASS
        model.body_inertia[j] += 0.4 * MASS * 0.02**2
        mj.mj_setConst(model, mj.MjData(model))
        np.testing.assert_array_equal(model.actuator_gainprm, gains)
        np.testing.assert_array_equal(model.actuator_biasprm, bias)
    if (
        model.opt.timestep * SUBSTEPS != TICK
        or model.opt.integrator != mj.mjtIntegrator.mjINT_EULER
    ):
        raise ValueError("unexpected timing")
    return model


def paired_poses(seed: int) -> np.ndarray:
    offsets = np.random.default_rng(seed).uniform(-0.75, 0.75, (4, 6)) * SPAN
    return (HOME + offsets[:, None, :] * np.array([1.0, -1.0])[None, :, None]).reshape(
        8, 6
    )


def settle(model: mj.MjModel, setpoint: np.ndarray) -> mj.MjData:
    d = mj.MjData(model)
    d.qpos[:] = d.ctrl[:] = setpoint
    mj.mj_forward(model, d)
    mj.mj_step(model, d, nstep=1000)
    if not np.isfinite(d.qpos).all():
        raise ValueError("nonfinite state")
    return d


def fork(d: mj.MjData) -> mj.MjData:
    """Copy all integration state. No model parameter changes across these forks."""
    out = copy(d)
    if out.model is not d.model or np.shares_memory(out.qpos, d.qpos):
        raise ValueError("unexpected MuJoCo copy semantics")
    return out
