"""Instrumented MuJoCo fixture for two-axis manipulation. No hardware access."""
from copy import copy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .somatic_body import ASSET, COUNT

AXES = np.array([0, 5])
TURN = .1
STEPS = 50
GAIN = np.array([.016, .024])
STOPS = np.array([[-.055, .055], [.012, .224]])
SERVO_LIMIT = .055
INITIAL = np.array([0., -1.573, 1.483, 0., 0., .20])
# All fields after normal and axial load are observer data only.
COLUMNS = ("fixed", "moving", "shear", "rail", "velocity", "fixed_handle", "moving_handle",
           "net_x", "rail_constraint", "contacts", "handle_other", "axial_x",
           *(f"position_{j}" for j in range(6)), *(f"speed_{j}" for j in range(6)),
           *(f"torque_{j}" for j in range(6)))


def apparatus(stiffness, *, mass=.045, center=(0., -.396, .268), damping=1.):
    if not all(np.isfinite(v) and v > 0. for v in (stiffness, mass, damping)):
        raise ValueError("expected positive finite mechanical properties")
    tree = ET.parse(ASSET)
    tree.find("compiler").set("meshdir", str(ASSET.parent/"assets"))
    rail = ET.SubElement(tree.find("worldbody"), "body", name="carriage",
                         pos=" ".join(map(str, center)))
    ET.SubElement(rail, "joint", name="rail", type="slide", axis="1 0 0",
                  range="-.05 .05", damping=str(damping), stiffness=str(stiffness))
    ET.SubElement(rail, "geom", name="handle", type="box", size=".022 .008 .009",
                  mass=str(mass), friction="1.1 .005 .0001", rgba=".88 .25 .12 1")
    for key in tree.findall("keyframe/key"):
        key.set("qpos", key.get("qpos")+" 0")
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    if (m.nq != 7 or m.nv != 7 or m.nu != 6 or m.joint("rail").id != 6 or
            not np.array_equal(m.actuator_trnid[:, 0], np.arange(6)) or
            not np.allclose(m.actuator_ctrlrange, m.jnt_range[:6]) or
            not m.actuator_ctrllimited.all() or not m.jnt_limited.all() or
            not m.actuator_forcelimited.all() or
            not np.allclose(m.actuator_forcerange, [-3.5, 3.5]) or
            not np.isclose(m.opt.timestep*STEPS, TURN) or
            (m.jnt_range[AXES, 0] > STOPS[:, 0]).any() or
            (m.jnt_range[AXES, 1] < STOPS[:, 1]).any()):
        raise ValueError("unexpected SO-ARM100 mechanics")
    return m


@dataclass(frozen=True)
class Senses:
    position: np.ndarray
    delta: np.ndarray
    force: np.ndarray


@dataclass(frozen=True)
class Motion:
    senses: Senses
    requested: np.ndarray
    ctrl: np.ndarray
    clipped: np.ndarray
    substeps: np.ndarray


class RailBody:
    """The brain sees two encoders, two normal loads and one hand-axis load."""
    def __init__(self, m, initial=INITIAL, *, jaw_step=GAIN[1]):
        if not np.isfinite(jaw_step) or not 0. < jaw_step <= GAIN[1]:
            raise ValueError("invalid gripper impulse")
        self.gain = np.array([GAIN[0], jaw_step])
        self.model = m
        self.data = d = mj.MjData(m)
        initial = np.array(initial, float)
        if (initial.shape != (6,) or (initial < m.jnt_range[:6, 0]).any() or
                (initial > m.jnt_range[:6, 1]).any() or not np.isfinite(initial).all()):
            raise ValueError("bad initial pose")
        if (initial[AXES] < STOPS[:, 0]).any() or (initial[AXES] > STOPS[:, 1]).any():
            raise ValueError("initial servo command outside test envelope")
        d.qpos[:6] = d.ctrl[:] = initial
        mj.mj_forward(m, d)
        for _ in range(1000):
            mj.mj_step(m, d)
            if d.ncon:
                raise ValueError("initial contact")
        self.hand = m.body("Fixed_Jaw").id
        self.handle = m.geom("handle").id
        self.pads = {m.geom(f"{p}_jaw_pad_{j}").id: i
                     for i, p in enumerate(("fixed", "moving")) for j in range(1, 5)}
        self.prev = self.counts()
        self.senses = Senses(self.prev.copy(), np.zeros(2, np.int32), np.zeros(3))

    def clone(self):
        """Model and geometry are immutable. Copy integration state and encoders."""
        body = copy(self)
        body.gain = self.gain.copy()
        body.data = copy(self.data)
        body.prev = self.prev.copy()
        body.senses = Senses(*(x.copy() for x in (
            self.senses.position, self.senses.delta, self.senses.force)))
        return body

    def counts(self):
        return np.rint(self.data.qpos[AXES]/COUNT).astype(np.int32)

    def measure(self, row):
        """Aggregate normal and vector forces once per physical pad contact.

        A MuJoCo constraint acts on geom 2 along contact.frame axes.
        Both fingers share the hand's +Z mounting direction. The contact
        partner never affects a receptor. Its identity is logged separately.
        """
        m, d = self.model, self.data
        row.fill(0.)
        u = d.xmat[self.hand].reshape(3, 3)[:, 2]
        row[3:5] = d.qpos[6], d.qvel[6]
        row[8:10] = d.qfrc_constraint[6], d.ncon
        row[11] = u[0]
        row[12:18], row[18:24], row[24:30] = d.qpos[:6], d.qvel[:6], d.actuator_force
        if not d.ncon:
            return
        wrench = np.empty(6)
        for i, contact in enumerate(d.contact):
            one, two = map(int, contact.geom)
            mj.mj_contactForce(m, d, i, wrench)
            f = contact.frame.reshape(3, 3).T @ wrench[:3]
            component = float(u @ f)
            for obj, sign in ((one, -1), (two, 1)):
                if obj in self.pads:
                    row[self.pads[obj]] += wrench[0]
                    row[2] += sign*component
            # Diagnostics only. Include reactions from any type of partner.
            if self.handle in (one, two):
                other = two if self.handle == one else one
                row[7] += f[0] if self.handle == two else -f[0]
                if other in self.pads:
                    row[5+self.pads[other]] += wrench[0]
                else:
                    row[10] += wrench[0]

    def advance(self, impulse, *, external=0.):
        """Two independent signed spikes. External force is a test driver in N."""
        step = np.asarray(impulse)
        if step.shape != (2,) or not np.isin(step, [-1, 0, 1]).all() or not np.isfinite(external):
            raise ValueError("invalid drive")
        m, d = self.model, self.data
        requested = d.ctrl[AXES] + step*self.gain
        angle = d.qpos[AXES]
        limited = np.clip(requested, angle-SERVO_LIMIT, angle+SERVO_LIMIT)
        ctrl = np.clip(limited, STOPS[:, 0], STOPS[:, 1])
        if np.any(np.abs(ctrl-angle) > SERVO_LIMIT+1e-12):
            raise ValueError("servo and workspace constraints do not intersect")
        d.ctrl[AXES] = ctrl
        d.qfrc_applied[6] = external
        history = np.empty((STEPS, len(COLUMNS)), np.float64)
        for row in history:
            mj.mj_step(m, d)
            self.measure(row)
        d.qfrc_applied[6] = 0.
        if not np.isfinite(history).all() or np.abs(history[:, 24:]).max() > 3.50001:
            raise ValueError("invalid motion")
        now = self.counts()
        self.senses = Senses(now.copy(), now-self.prev, history[:, :3].mean(axis=0))
        self.prev = now
        return Motion(self.senses, requested, ctrl, requested != ctrl, history)
