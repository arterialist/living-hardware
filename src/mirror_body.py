"""Two-axis SO-ARM100 sensorimotor preparation for a simulated mirror study.

The only measured signals available to an animal are two encoder counts per
bank. Contact forces and all unquantized mechanics are for the observer.
"""
from copy import copy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .contingency_body import HOME
from .indicator_body import ARM, check
from .somatic_body import ASSET, COUNT

AXES = (0, 4)
NAMES = tuple(ARM[i] for i in AXES)
SUBSTEPS = 2
DT = .002
TAU = .024
MOMENT = 1.
SIGNAL = SUBSTEPS*DT


@dataclass(frozen=True)
class Rig:
    posts: bool = False
    spring: float = 3.
    drag: float = 1.16
    spacing: float = .094

    def __post_init__(self):
        check(type(self.posts) is bool and 2.5 <= self.spring <= 4.0 and
              .9 <= self.drag <= 1.45 and .080 <= self.spacing <= .119, "unverified geometry")


def xml(rig):
    root = ET.parse(ASSET).getroot()
    root.find("compiler").set("meshdir", str(ASSET.parent/"assets"))
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size=".8 .8 .03",
                  pos="0 0 -.004", rgba=".28 .30 .31 1")
    # A passive rod on the fixed jaw, present whether or not it can hit the posts.
    jaw = world.find(".//body[@name='Fixed_Jaw']")
    tip = ET.SubElement(jaw, "body", name="wand", pos=".0089 -.17 0")
    ET.SubElement(tip, "geom", name="bead", type="sphere", size=".008", mass=".004",
                  rgba=".96 .36 .13 1", friction=".42 .005 .0001", solref=".012 1")
    ET.SubElement(tip, "geom", name="stem", type="capsule", fromto="0 .005 0 0 .067 0",
                  size=".002", mass=".002", rgba=".12 .24 .29 1")
    if rig.posts:
        for j, s in enumerate((-1, 1)):
            ET.SubElement(world, "geom", name=f"post{j}", type="box", size=".011 .021 .087",
                          pos=f"{s*rig.spacing} -.399 .40", rgba=".25 .56 .65 1",
                          friction=".42 .005 .0001", solref=".012 1")
    sensors = ET.SubElement(root, "sensor")
    for name in NAMES:
        joint = world.find(f".//joint[@name='{name}']")
        joint.attrib.update(stiffness=str(rig.spring), damping=str(rig.drag), springref="0")
        drive = root.find(f"./actuator/position[@name='{name}']")
        drive.tag = "general"
        drive.attrib.clear()
        drive.attrib.update(name=name, joint=name, ctrllimited="true", ctrlrange="-1 1",
                            forcelimited="true", forcerange="-1 1", dyntype="filterexact",
                            dynprm=str(TAU), actearly="false", gaintype="fixed", gainprm="1",
                            biastype="none")
        ET.SubElement(sensors, "jointpos", name=name, joint=name)
    return ET.tostring(root, encoding="unicode")


def model(rig=Rig()):
    m = mj.MjModel.from_xml_string(xml(rig))
    idx = list(AXES)
    check(m.nq == m.nv == m.nu == 6 and m.na == m.nsensordata == 2 and
          m.opt.timestep == DT and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER and
          all(m.joint(i).name == ARM[i] for i in range(6)) and
          np.array_equal(m.actuator_trnid[:, 0], np.arange(6)) and
          np.array_equal(m.actuator_actadr[idx], [0, 1]) and
          (m.actuator_dyntype[idx] == mj.mjtDyn.mjDYN_FILTEREXACT).all() and
          (m.actuator_dynprm[idx, 0] == TAU).all() and not m.actuator_actearly.any() and
          m.actuator_forcelimited.all() and m.actuator_ctrllimited.all() and
          (m.actuator_forcerange[idx] == (-MOMENT, MOMENT)).all() and
          (m.actuator_ctrlrange[idx] == (-MOMENT, MOMENT)).all() and
          (m.jnt_stiffness[idx] == rig.spring).all() and (m.dof_damping[idx] == rig.drag).all() and
          np.array_equal(m.sensor_objid, idx) and (m.sensor_type == mj.mjtSensor.mjSENS_JOINTPOS).all(),
          "unexpected follower")
    return m


def leads(mapping):
    """At birth connect two pairs of antagonist leads to pan and roll."""
    pair = np.asarray(mapping)
    check(pair.shape == (2,) and pair.dtype.kind == "i" and sorted(abs(pair).tolist()) == [1, 2],
          "need a signed permutation of two leads")
    coils = np.zeros((4, 2))
    for i, n in enumerate(pair):
        coils[2*i:2*i+2, abs(n)-1] = np.array([-1., 1.])*np.sign(n)*MOMENT
    coils.flags.writeable = False
    return coils


class Follower:
    def __init__(self, m, wiring=(1, 2)):
        self.model = m
        self.data = d = mj.MjData(m)
        self.coils = leads(wiring)
        d.qpos[:] = HOME
        d.ctrl[:] = HOME
        d.ctrl[0] = d.ctrl[4] = 0.
        mj.mj_forward(m, d)
        self.birth = np.empty((1000, 13))
        for i, row in enumerate(self.birth):
            mj.mj_step(m, d)
            row[:6], row[6:12], row[-1] = d.qpos, d.qvel, d.ncon
        check(not self.birth[:, -1].any() and not d.act.any() and np.isfinite(self.birth).all()
              and np.max(np.abs(d.qvel)) < .005, "invalid starting state")

    def branch(self):
        twin = copy(self)
        twin.data = copy(self.data)
        return twin

    def encoders(self):
        # mj_step computes jointpos before integration. This sample precedes
        # the present mechanical state by exactly one 2 ms integration step.
        return np.rint(self.data.sensordata/COUNT).astype(np.int32)

    def step(self, pulses):
        """Deliver one spike vector through constant signed leads for 4 ms."""
        check(pulses.shape == (4,) and ((pulses == 0) | (pulses == 1)).all() and
              pulses.sum() <= 1, "invalid muscle spikes")
        d = self.data
        d.ctrl[0], d.ctrl[4] = pulses @ self.coils
        mj.mj_step(self.model, d, nstep=SUBSTEPS)
