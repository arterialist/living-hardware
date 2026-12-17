"""MuJoCo arm with continuously updated current and external indicator leads.

No controller, agent inputs, sensor-based actuation or device interfaces.
The two motor activations are state variables of MuJoCo itself.
"""
from copy import copy
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .indicator_body import (
    ARM, COUNT, DRIVES, DT, KEY_UNIT, LOAD_UNIT, MOTOR, WIRE, Instrument, Setup,
    check, instrument_xml, mechanics, muscle, plugs,
)

TAU = .024
UNITS = np.asarray([COUNT]*6+[KEY_UNIT]*4+[COUNT]*4+[LOAD_UNIT])
AXES = np.asarray(DRIVES)


def filtered_xml(setup=Setup(), tau=TAU):
    root = ET.fromstring(instrument_xml(setup))
    for axis in DRIVES:
        joint = root.find(f"./actuator/motor[@name='{ARM[axis]}']")
        joint.tag = "general"
        joint.attrib.update(dyntype="filterexact", dynprm=str(tau), actearly="false",
                            gaintype="fixed", gainprm="1", biastype="none")
    return ET.tostring(root, encoding="unicode")


def filtered_model(setup=Setup()):
    """Keep the validated C1 mechanical design and check the added state."""
    original = mechanics(setup)
    m = mj.MjModel.from_xml_string(filtered_xml(setup))
    for key in ("jnt_range", "jnt_stiffness", "jnt_axis", "dof_damping", "dof_armature",
                "body_pos", "body_mass", "body_inertia", "geom_pos", "geom_size", "sensor_type",
                "sensor_objid", "sensor_adr", "actuator_trnid", "actuator_gainprm", "actuator_biasprm",
                "actuator_gear", "actuator_ctrllimited", "actuator_ctrlrange", "actuator_forcelimited",
                "actuator_forcerange"):
        check(np.array_equal(getattr(m, key), getattr(original, key)), "unexpected change "+key)
    check(m.na == 2 and m.opt.timestep == DT and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
          and m.opt.disableflags == original.opt.disableflags
          and np.array_equal(np.flatnonzero(m.actuator_dyntype), AXES)
          and np.array_equal(m.actuator_actadr[AXES], [0, 1])
          and np.all(m.actuator_dyntype[AXES] == mj.mjtDyn.mjDYN_FILTEREXACT)
          and np.all(m.actuator_dynprm[AXES, 0] == TAU) and not m.actuator_actearly.any()
          and not m.actuator_actlimited[AXES].any(), "invalid coupling")
    return m


class Leads:
    """Constant signed motor wiring and indicator permutation. No writable history."""

    def __init__(self, cable=MOTOR, wire=WIRE):
        self.coils = plugs(wire)
        self.moments = np.stack([muscle(i, cable) for i in np.eye(4, dtype=np.uint8)])
        self.coils.flags.writeable = self.moments.flags.writeable = False


class Armature:
    """The agent samples data.sensordata before calling step, once per physics tick."""

    def __init__(self, model, cable=MOTOR, wire=WIRE):
        settled = Instrument(model)
        self.model = model
        self.data = settled.data
        self.tip, self.keys = settled.tip, settled.keys
        self.radii, self.mobile = settled.radii, settled.mobile
        self.settling = settled.birth
        self.leads = Leads(cable, wire)
        check(model.na == 2 and not self.data.act.any(), "unexpected activation state")

    def branch(self):
        twin = copy(self)
        twin.data = copy(self.data)
        twin.settling = None
        return twin

    def step(self, motor, linked, external):
        """One step on validated binary outputs and external mechanical drive.

        linked is the four-bit state of the external live/donor switches in
        slider order. external is a measured deflection vector in metres.
        Coils take those values through the fixed leads to physical indicators.
        """
        d = self.data
        d.ctrl[AXES] = motor @ self.leads.moments
        drive = np.where(linked, d.sensordata[6:10], external)
        d.ctrl[6:] = drive[self.leads.coils]
        mj.mj_step(self.model, d)
