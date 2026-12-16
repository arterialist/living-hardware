"""MuJoCo-only body and independent experimental fixtures. No hardware interface."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ASSET = Path(__file__).resolve().parents[1] / "assets/trs_so_arm100/so_arm100.xml"
TURN = .2  # simulated seconds
STEP = .035  # radians per spike
COUNT = 2*np.pi/4096  # simulated encoder resolution for all joints
LIMIT = .055  # maximum actuator position error at command issue, radians


def load(plate=False):
    if plate:
        tree = ET.parse(ASSET)
        tree.find("compiler").set("meshdir", str(ASSET.parent / "assets"))
        ET.SubElement(tree.find("worldbody"), "geom", name="plate", type="box",
                      size=".01 .12 .15", pos=".055 -.35 .25", rgba=".8 .3 .12 1")
        model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    else:
        model = mujoco.MjModel.from_xml_path(str(ASSET))
    if (model.nq != 6 or model.nv != 6 or model.nu != 6 or
            not np.array_equal(model.actuator_trnid[:, 0], np.arange(6)) or
            not np.allclose(model.actuator_ctrlrange, model.jnt_range) or
            not model.actuator_ctrllimited.all() or not model.jnt_limited.all() or
            not model.actuator_forcelimited.all() or
            not np.allclose(model.actuator_forcerange, [-3.5, 3.5]) or
            not np.isclose(100*model.opt.timestep, TURN)):
        raise ValueError("unexpected SO-ARM100 mechanics")
    return model


@dataclass(frozen=True)
class Motion:
    counts: np.ndarray
    requested: np.ndarray
    clipped: np.ndarray
    force: np.ndarray
    contacts: int
    plate_contacts: int
    touching_steps: int
    work: np.ndarray


class Body:
    """Fixed-rate simulation. Controllers only receive encoder increments."""

    def __init__(self, seed, *, plate=False):
        self.model = load(plate)
        m = self.model
        self.data = mujoco.MjData(m)
        self.limits = m.jnt_range.copy()
        self.surface = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate")
        rng = np.random.default_rng(seed + 8000)
        initial = self.limits.mean(axis=1) + rng.uniform(-.04, .04, size=6)
        self.data.qpos[:] = self.data.ctrl[:] = initial
        mujoco.mj_forward(m, self.data)
        mujoco.mj_step(m, self.data, nstep=1000)  # identical physical settling before birth
        if self.data.ncon:
            raise ValueError("initial contact")
        self.prev = self.encoder()

    def encoder(self):
        return np.rint(self.data.qpos / COUNT).astype(np.int32)

    def advance(self, cmd, torque=None, *, record=None):
        """Hold a joint increment for 200 ms. Return the resulting measured change.

        Optional torque is for passive-motion and perturbation assays only.
        record, if supplied, receives substep motion, force and contact samples.
        """
        m, d = self.model, self.data
        step = np.asarray(cmd, dtype=float)
        if step.shape != (6,) or not np.isfinite(step).all() or np.abs(step).sum() > 1:
            raise ValueError("expected a single bounded twitch or rest")
        requested = d.ctrl + STEP*step
        limited = np.clip(requested, d.qpos-LIMIT, d.qpos+LIMIT)
        d.ctrl[:] = np.clip(limited, self.limits[:, 0], self.limits[:, 1])
        d.qfrc_applied[:] = 0. if torque is None else torque
        work = np.zeros(6)
        force = np.zeros(6)
        contacts = plate_contacts = touching_steps = 0
        for i in range(100):
            mujoco.mj_step(m, d)
            force = np.maximum(force, np.abs(d.actuator_force))
            work += np.abs(d.actuator_force*d.qvel)*m.opt.timestep
            contacts += d.ncon
            touching = 0
            if d.ncon and self.surface >= 0:
                touching = int(np.count_nonzero(d.contact.geom == self.surface))
                plate_contacts += touching
                touching_steps += int(touching > 0)
            if record is not None:
                record[i, :6] = d.qpos
                record[i, 6:12] = d.qvel
                record[i, 12:18] = d.actuator_force
                record[i, 18] = d.ncon
                record[i, 19] = touching
        d.qfrc_applied[:] = 0.
        if not np.isfinite(np.r_[d.qpos, d.qvel, force]).all() or (force > 3.50001).any():
            raise ValueError("invalid simulated motion")
        seen = self.encoder()
        delta = seen-self.prev
        self.prev = seen
        return Motion(delta, requested, requested != d.ctrl, force, contacts, plate_contacts, touching_steps, work)
