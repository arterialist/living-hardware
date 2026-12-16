"""Six simultaneous ternary drives in a simulated SO-ARM100. No hardware access."""
from copy import copy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .somatic_body import ASSET, COUNT

N = 6
TURN = .16
STEPS = 80
GAIN = .03125
HOME = np.array([0., -1.80, 1.30, 0., 0., .75])
SPAN = np.array([.92, .35, .38, .52, .90, .55])
STOPS = np.column_stack((HOME-SPAN, HOME+SPAN))
ORIGIN = np.rint(HOME/COUNT).astype(np.int32)
NEUTRAL = tuple(range(1,N+1))
SAMPLES = tuple(f"{k}{j}" for k in ("position","velocity","torque") for j in range(N)) + (
    "contacts", "clearance_bound", "jaw_x", "jaw_y", "jaw_z")


def mechanics():
    tree = ET.parse(ASSET)
    tree.find("compiler").set("meshdir", str(ASSET.parent/"assets"))
    ET.SubElement(tree.find("worldbody"),"geom",name="bench",type="plane",
                  pos="0 0 -.004",size=".8 .8 .05",rgba=".76 .77 .74 1")
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    if (m.nu != N or m.nq != N or m.nv != N or m.nbody!=8 or
            not np.array_equal(m.actuator_trnid[:,0],np.arange(N)) or
            not np.allclose(m.actuator_ctrlrange,m.jnt_range,rtol=0.,atol=1e-14) or
            not m.jnt_limited.all() or not m.actuator_ctrllimited.all() or
            not m.actuator_forcelimited.all() or
            not np.allclose(m.actuator_forcerange,(-3.5,3.5)) or
            not np.allclose(m.actuator_gainprm[:,0],50) or
            np.any(STOPS[:,0]<=m.jnt_range[:,0]) or np.any(STOPS[:,1]>=m.jnt_range[:,1]) or
            abs(m.opt.timestep*STEPS-TURN)>1e-13 or
            m.body("Rotation_Pitch").id!=2 or m.body("Fixed_Jaw").id!=6):
        raise ValueError("SO-ARM100 mechanics changed")
    return m


def drive(command, cable):
    """Entry i = ±(j+1) connects motor i to joint j with that sign."""
    step = np.asarray(command)
    routing = np.asarray(cable)
    if (step.shape!=(N,) or not np.isin(step,(-1,0,1)).all()
            or routing.shape!=(N,) or routing.dtype.kind!="i"
            or not np.array_equal(np.sort(np.abs(routing)), np.arange(1,N+1))):
        raise ValueError("expected six ternary drives and a signed bijection")
    result = np.empty(N,np.int8)
    result[np.abs(routing)-1] = step*np.sign(routing)
    return result


@dataclass(frozen=True)
class Reading:
    position: np.ndarray
    delta: np.ndarray

    def __post_init__(self):
        self.position.flags.writeable = self.delta.flags.writeable = False


@dataclass(frozen=True)
class Motion:
    reading: Reading
    requested: np.ndarray
    accepted: np.ndarray
    prior: np.ndarray
    samples: np.ndarray
    origin: np.ndarray

    @property
    def clipped(self):
        return self.requested!=self.accepted


class Body:
    """A physical model, encoders and independent bounds. No action policy."""

    def __init__(self, model, initial=HOME, load=0.):
        self.model = m = model
        self.data = d = mj.MjData(m)
        start = np.asarray(initial,float)
        if (start.shape!=(N,) or not np.isfinite(start).all() or
                np.any(start<STOPS[:,0]) or np.any(start>STOPS[:,1])):
            raise ValueError("outside simulated workspace")
        d.qpos[:] = d.ctrl[:] = start
        self.loaded = m.body("Fixed_Jaw").id
        self.point = m.geom("fixed_jaw_pad_1").id
        # Exclude the static base and yaw pedestal. This is a conservative
        # bound on clearance for all more distal geometry, including visuals.
        self.mobile = np.flatnonzero(m.geom_bodyid>2)
        self.radii = m.geom_rbound[self.mobile]
        self.radii.flags.writeable = self.mobile.flags.writeable = False
        self._load(load)
        mj.mj_forward(m,d)
        mj.mj_step(m,d,nstep=1000)
        if d.ncon or not np.isfinite(d.qpos).all() or np.max(np.abs(d.qvel))>.005:
            raise ValueError("unsettled birth")
        self.reading = Reading(self.encoder(),np.zeros(N,np.int32))

    def _load(self, load):
        if not 0. <= load <= 1.:
            raise ValueError("unsupported load")
        # Vertical force at the body COM, no extra inertial mass.
        self.data.xfrc_applied[self.loaded,2] = -float(load)

    def encoder(self):
        return np.rint(self.data.qpos/COUNT).astype(np.int32)

    def branch(self):
        other = copy(self)
        other.data = copy(self.data)
        other.radii,other.mobile = self.radii.copy(),self.mobile.copy()
        other.radii.flags.writeable = other.mobile.flags.writeable = False
        other.reading = Reading(self.reading.position.copy(),self.reading.delta.copy())
        return other

    def advance(self, command, cable=NEUTRAL, *, load=None):
        m,d = self.model,self.data
        impulse = drive(command,cable)
        if load is not None:
            self._load(load)
        old = d.ctrl.copy()
        origin = d.qpos.copy()
        request = old + GAIN*impulse
        d.ctrl[:] = np.clip(request, STOPS[:,0], STOPS[:,1])
        samples = np.empty((STEPS,len(SAMPLES)))
        for row in samples:
            mj.mj_step(m,d)
            # Position and velocity follow integration. Contact, force and
            # geometry describe the force evaluation immediately before it.
            row[:6],row[6:12],row[12:18] = d.qpos,d.qvel,d.actuator_force
            row[18] = d.ncon
            row[19] = (d.geom_xpos[self.mobile,2]-self.radii).min()+.004
            row[20:] = d.geom_xpos[self.point]
        if (not np.isfinite(samples).all() or np.max(np.abs(samples[:,12:18]))>3.50001
                or (samples[:,:N] < m.jnt_range[:,0]).any()
                or (samples[:,:N] > m.jnt_range[:,1]).any() or d.time < TURN):
            raise ValueError("invalid simulated motion")
        position = self.encoder()
        self.reading = Reading(position,position-self.reading.position)
        return Motion(self.reading,request,d.ctrl.copy(),old,samples,origin)
