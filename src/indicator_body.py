"""Spring instrument for a simulated arm. No device interface or neural control here.

All commanded torques and readout units are described in INSTRUMENT.md.
"""
from copy import copy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .contingency_body import HOME
from .somatic_body import ASSET, COUNT

ARM = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw")
DRIVES = (0, 3)
SLIDERS = tuple(f"key_{i}" for i in range(4))
DIALS = tuple(f"dial_{i}" for i in range(4))
SENSE = ARM + SLIDERS + DIALS
WIRE = (0, 1, 2, 3)
MOTOR = (1, 2)
DT = .002
STEPS = 180
SILENCE = (0, 0, 0, 0)
TIP = .007
KEY_UNIT = 1e-5
LOAD_UNIT = .01
MOMENT = (1.84, 2.80)
GAIN = .7
CENTER = (0., -.38525, .39250)
COLOR = ("0.76 0.30 0.14 1", "0.92 0.65 0.20 1", "0.09 0.55 0.52 1", "0.27 0.42 0.73 1")


def _fmt(items):
    return " ".join(str(float(x)) for x in items)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class Setup:
    """Fixed mechanical parameters, in SI units. Nothing is tuned during a life."""
    gap: float = .021
    horizontal: float = 0.
    vertical: float = 0.
    tilt: float = 0.
    arm_spring: float = 14.
    key_spring: float = 75.
    key_mass: float = .024

    def __post_init__(self):
        check(.014 <= self.gap <= .027 and abs(self.horizontal) <= .004 and
              abs(self.vertical) <= .004 and abs(self.tilt) <= .20 and
              10. <= self.arm_spring <= 20. and 40. <= self.key_spring <= 180. and
              .012 <= self.key_mass <= .050, "outside instrument design")


def plane(tilt=0.):
    u = np.array([1., 0., 0.])
    v = np.array([0., -.42774, -.9039])
    v /= np.linalg.norm(v)
    c, s = np.cos(tilt), np.sin(tilt)
    east, down = c*u+s*v, c*v-s*u
    return np.array([-east, east, -down, down])


def _arm(root, setup):
    root.find("compiler").set("meshdir", str(ASSET.parent/"assets"))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="bench", type="plane", pos="0 0 -.004",
                  size=".8 .8 .05", rgba=".76 .77 .74 1")
    jaw = world.find(".//body[@name='Fixed_Jaw']")
    tip = ET.SubElement(jaw, "body", name="finger_sensor", pos=".0089 -.15 0")
    ET.SubElement(tip, "geom", name="stem", type="capsule", size=".0023",
                  fromto="0 .004 0 0 .048 0", mass=".002", rgba=".20 .27 .30 1")
    ET.SubElement(tip, "geom", name="tip", type="sphere", size=str(TIP), mass=".004",
                  rgba=".90 .36 .13 1", friction=".35 .005 .0001", solref=".008 1")
    ET.SubElement(tip, "site", name="tip_gauge", type="sphere",
                  size=str(TIP+.0005), rgba="0 0 0 0")
    for index in DRIVES:
        name = ARM[index]
        joint = world.find(f".//joint[@name='{name}']")
        joint.attrib.update(stiffness=str(setup.arm_spring), damping="2.35",
                            springref=str(float(HOME[index])))
        motor = root.find(f"./actuator/position[@name='{name}']")
        motor.tag = "motor"
        motor.attrib.clear()
        motor.attrib.update(name=name, joint=name, ctrllimited="true",
                            ctrlrange="-3.5 3.5", forcelimited="true", forcerange="-3.5 3.5")
    # The mesh release's six-dimensional keyframes do not apply to this apparatus.
    # Birth is specified independently. Remove keyframes from the in-memory copy.
    root.remove(root.find("keyframe"))


def _keys(root, setup):
    world = root.find("worldbody")
    axes = plane(setup.tilt)
    center = np.array(CENTER)+setup.horizontal*axes[1]+setup.vertical*axes[3]
    for i, name in enumerate(SLIDERS):
        normal = axes[i]
        lateral = axes[(i+2)%4]
        origin = center+(TIP+setup.gap+.003)*normal
        body = ET.SubElement(world, "body", name=name, pos=_fmt(origin), gravcomp="1")
        ET.SubElement(body, "joint", name=name, type="slide", axis=_fmt(normal),
                      limited="true", range="-.001 .032", stiffness=str(setup.key_spring),
                      damping="2.50", armature=".001")
        ET.SubElement(body, "geom", name=name, type="box", size=".003 .017 .012",
                      mass=str(setup.key_mass), xyaxes=_fmt((*normal, *lateral)),
                      contype="2", conaffinity="1", friction=".35 .005 .0001",
                      solref=".008 1", rgba=COLOR[i])


def _indicators(root):
    world, motors = root.find("worldbody"), root.find("actuator")
    for i, name in enumerate(DIALS):
        x = (i-1.5)*.116
        # Independent, counterbalanced pointer. No contact or reaction with the keys.
        body = ET.SubElement(world, "body", name=name, pos=_fmt((x, -.575, .42)), gravcomp="1")
        ET.SubElement(body, "joint", name=name, type="hinge", axis="0 1 0",
                      limited="true", range="-.35 1.75", stiffness=".013",
                      damping=".00055", armature=".000002")
        ET.SubElement(body, "geom", name=name, type="capsule", size=".003",
                      fromto="0 0 0 0 0 .045", mass=".006", contype="0", conaffinity="0",
                      rgba=COLOR[i])
        ET.SubElement(motors, "motor", name=name, joint=name, gear=str(GAIN),
                      ctrllimited="true", ctrlrange="-.004 .036",
                      forcelimited="true", forcerange="-.004 .036")


def instrument_xml(setup=Setup()):
    root = ET.parse(ASSET).getroot()
    # The solver's global warm-start decision can couple otherwise independent
    # bodies at machine precision. Use the same cold start throughout.
    ET.SubElement(root.find("option"), "flag", warmstart="disable")
    _arm(root, setup)
    _keys(root, setup)
    _indicators(root)
    sensor = ET.SubElement(root, "sensor")
    for name in SENSE:
        ET.SubElement(sensor, "jointpos", name=name, joint=name)
    ET.SubElement(sensor, "touch", name="compression", site="tip_gauge")
    return ET.tostring(root, encoding="unicode")


def mechanics(setup=Setup()):
    m = mj.MjModel.from_xml_string(instrument_xml(setup))
    check(m.opt.disableflags & mj.mjtDisableBit.mjDSBL_WARMSTART, "warm-start coupling")
    check(m.nq == m.nv == m.njnt == len(SENSE) and m.nu == 10 and
          m.nsensordata == m.nsensor == len(SENSE)+1 and m.opt.timestep == DT and
          m.jnt_limited.all() and m.actuator_forcelimited.all() and m.actuator_ctrllimited.all(),
          "unexpected degrees of freedom or limits")
    for i, name in enumerate(SENSE):
        check(m.joint(name).id == m.sensor(name).id == i == m.jnt_qposadr[i] ==
              m.jnt_dofadr[i] == m.sensor_adr[i] == m.sensor_objid[i] and
              m.sensor_type[i] == mj.mjtSensor.mjSENS_JOINTPOS, "transducer address")
    for i, name in enumerate(ARM+DIALS):
        check(m.actuator(name).id == i and m.actuator_trnid[i, 0] == m.joint(name).id,
              "drive address")
        driven = i in DRIVES or i >= 6
        check(m.actuator_gainprm[i, 0] == (1. if driven else 50.) and
              (not driven or not np.any(m.actuator_biasprm[i])), "unexpected bias or gain")
    check(m.sensor("compression").id == 14 and m.sensor_adr[14] == 14 and
          m.sensor_type[14] == mj.mjtSensor.mjSENS_TOUCH and
          m.sensor_objid[14] == m.site("tip_gauge").id, "tip address")
    check(np.allclose(m.actuator_forcerange[:6], (-3.5, 3.5), rtol=0., atol=0.) and
          np.all(m.actuator_gear[6:, 0] == GAIN) and
          np.all(m.jnt_stiffness[list(DRIVES)] == setup.arm_spring) and
          np.all(m.jnt_stiffness[6:10] == setup.key_spring), "mechanical constants")
    return m


def muscle(spikes, cable=MOTOR):
    """Pairs of opponent motor axons. A cable is a signed permutation of the two pairs."""
    x, mapping = np.asarray(spikes), np.asarray(cable)
    check(x.shape == (4,) and np.isin(x, (0, 1)).all(), "nonbinary motor activity")
    check(mapping.shape == (2,) and mapping.dtype.kind in "iu" and
          sorted(abs(int(i)) for i in mapping) == [1, 2], "invalid motor connections")
    signal = np.zeros(2)
    signal[np.abs(mapping)-1] = np.sign(mapping)*(x[1::2].astype(float)-x[::2])
    return signal*MOMENT


def plugs(wire):
    p = np.asarray(wire)
    check(p.shape == (4,) and p.dtype.kind in "iu" and sorted(p.tolist()) == list(WIRE),
          "invalid instrument connections")
    # Access by receiving pointer, wire[key] gives the pointer index.
    return np.argsort(p)


def encode(signal):
    """Raw virtual encoder counts and tip compression in centinewtons."""
    x = np.asarray(signal)
    check(x.shape == (15,) and np.isfinite(x).all() and x[-1] >= 0., "bad transducer")
    scale = [COUNT]*6+[KEY_UNIT]*4+[COUNT]*4+[LOAD_UNIT]
    values = np.rint(x/scale)
    check((np.abs(values) < 2**31).all(), "transducer saturation")
    out = values.astype(np.int32)
    out.flags.writeable = False
    return out


# Pre-integration position, transducers, loads and tip geometry. Velocity and
# final position follow integration. Motor current and the external tap are
# constant over the interval and stored separately.
SENSOR = slice(0, 15)
SPEED = slice(15, 29)
FORCE = slice(29, 39)
COIL = slice(39, 43)
POINT = slice(43, 46)
CONTACTS = 46
CLEARANCE = 47
FIELDS = (*SENSE, "compression", *("speed_"+x for x in SENSE),
          *("force_"+x for x in ARM+DIALS), *("coil_"+x for x in DIALS),
          "tip_x", "tip_y", "tip_z", "contacts", "distal_clearance_bound")
CONTACT_FIELDS = ("substep", "geom1", "geom2", "normal_N", "Fx2", "Fy2", "Fz2", "distance",
                  "px", "py", "pz")


@dataclass(frozen=True)
class Exposure:
    sensors: np.ndarray
    samples: np.ndarray
    contacts: np.ndarray
    q_final: np.ndarray
    torque: np.ndarray
    tap: np.ndarray


class Instrument:
    def __init__(self, model):
        self.model = m = model
        self.data = d = mj.MjData(m)
        self.tip = m.geom("tip").id
        self.stem = m.geom("stem").id
        self.keys = tuple(m.geom(name).id for name in SLIDERS)
        moving = [m.body(name).id for name in
                  ("Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw",
                   "Moving_Jaw", "finger_sensor")]
        self.mobile = np.flatnonzero(np.isin(m.geom_bodyid, moving))
        self.radii = m.geom_rbound[self.mobile]
        self.mobile.flags.writeable = self.radii.flags.writeable = False
        d.qpos[:6] = HOME
        d.ctrl[:6] = HOME
        d.ctrl[list(DRIVES)] = 0.
        mj.mj_forward(m, d)
        # All sensing, checks and settling use the same stepping code.
        self.birth = self._evolve(np.zeros(2), plugs(WIRE), np.zeros(4), 1000)
        check(not self.birth.contacts.size and np.max(np.abs(d.qvel)) < .005,
              "unsettled or touching at birth")

    def branch(self):
        new = copy(self)
        new.data = copy(self.data)
        new.mobile = self.mobile.copy()
        new.radii = self.radii.copy()
        new.mobile.flags.writeable = new.radii.flags.writeable = False
        # Retain no writable history contributing to the transition.
        new.birth = None
        new.sensors = encode(new.data.sensordata)
        return new

    def _evolve(self, torque, order, tap, count):
        m, d = self.model, self.data
        d.ctrl[list(DRIVES)] = torque
        d.qfrc_applied[6:10] = tap
        samples = np.empty((count, len(FIELDS)))
        contacts = []
        wrench = np.empty(6)
        for tick, row in enumerate(samples):
            # Hard-wired, memoryless transduction. sensordata is sampled one
            # mechanical tick earlier, giving the same causal lag on each lead.
            d.ctrl[6:] = d.sensordata[6:10][order]
            mj.mj_step(m, d)
            row[SENSOR] = d.sensordata
            row[SPEED] = d.qvel
            row[FORCE] = d.actuator_force
            row[COIL] = d.ctrl[6:]
            row[POINT] = d.geom_xpos[self.tip]
            row[CONTACTS] = d.ncon
            row[CLEARANCE] = (d.geom_xpos[self.mobile, 2]-self.radii).min()+.004
            for i in range(d.ncon):
                contact = d.contact[i]
                mj.mj_contactForce(m, d, i, wrench)
                force = contact.frame.reshape(3, 3).T@wrench[:3]
                contacts.append((tick, *contact.geom, wrench[0], *force, contact.dist, *contact.pos))
        contact_table = np.asarray(contacts, float).reshape(-1, len(CONTACT_FIELDS))
        limits = m.jnt_range
        check(np.isfinite(samples).all() and np.isfinite(d.qpos).all()
              and np.isfinite(contact_table).all() and not d.warning.number.any(),
              "simulation warning or nonfinite state")
        # The contact stops on the sliders are soft. Check those separately.
        check((samples[:, :6] >= limits[:6, 0]).all() and (samples[:, :6] <= limits[:6, 1]).all()
              and (d.qpos[:6] >= limits[:6, 0]).all() and (d.qpos[:6] <= limits[:6, 1]).all()
              and samples[:, CLEARANCE].min() > 0. and np.abs(samples[:, 29:35]).max() <= 3.50001,
              "arm range, torque or table boundary")
        check((samples[:, COIL] >= -.004).all() and (samples[:, COIL] <= .036).all(),
              "indicator transducer clipping")
        self.sensors = encode(d.sensordata)
        return Exposure(self.sensors, samples, contact_table, d.qpos.copy(), torque.copy(), tap.copy())

    def advance(self, spikes, *, cable=MOTOR, wire=WIRE, tap=(0.,)*4, connected=True):
        """Exactly one interval. Taps and an open clutch are experimental manipulations."""
        pressure = np.asarray(tap, float)
        check(pressure.shape == (4,) and (pressure >= 0).all() and
              (pressure <= 1.40).all(), "tap force outside prescribed range")
        moment = muscle(spikes, cable)
        if not connected:
            moment = np.zeros_like(moment)
        return self._evolve(moment, plugs(wire), pressure, STEPS)


# Mechanical calibration set C1, not an assignment of motor or indicator connections.
FIXTURES = (
    Setup(),
    Setup(.020, -.0016, .0014, .08, 14.5, 85., .022),
    Setup(.020, .0016, -.0014, -.08, 14.5, 85., .022),
    Setup(.022, -.0013, -.0011, -.06, 13.5, 70., .029),
    Setup(.022, .0013, .0011, .06, 13.5, 70., .029),
)
