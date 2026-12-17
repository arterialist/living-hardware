"""Physical observer for C3 and subsequent tickwise MuJoCo experiments."""
from hashlib import sha256

import mujoco as mj
import numpy as np

from src.contingency_body import HOME
from src.controllable_body import AXES, TAU, UNITS
from src.indicator_body import (
    CLEARANCE, COIL, CONTACTS, CONTACT_FIELDS, DT, FIELDS, FORCE, GAIN,
    MOMENT, MOTOR, POINT, SENSOR, SPEED, WIRE, check,
)

INTEGRATION = mj.mjtState.mjSTATE_INTEGRATION
NAMES = (*FIELDS, "command_yaw", "command_wrist", "activation_yaw", "activation_wrist",
         "indicator_moment0", "indicator_moment1", "indicator_moment2", "indicator_moment3",
         "support_pitch", "support_elbow", "support_roll", "support_jaw")
COMMAND, ACT, INDICATOR = slice(48, 50), slice(50, 52), slice(52, 56)
SUPPORT = np.array([1, 2, 4, 5])
ARM_KEY_COLS = np.r_[0:10, 14:25, 29:35, 43:52, 56:60]


def equal(a, b, reason):
    check(np.array_equal(a, b), reason)


def identifier(data):
    h = sha256()
    for k, v in sorted(data.items()):
        x = np.asarray(v)
        h.update(str((k, x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def snapshot(body):
    m, d = body.model, body.data
    values = np.empty(mj.mj_stateSize(m, INTEGRATION))
    mj.mj_getState(m, d, values, INTEGRATION)
    return np.r_[values, d.sensordata]


def decode(row):
    check(np.isfinite(row).all() and (row[:, 14] >= 0.).all(), "sensor range")
    scaled = np.rint(row/UNITS)
    check(abs(scaled).max() < 2**31, "conversion overflow")
    return scaled.astype(np.int32)


def arm_wiring(motor, cable=MOTOR):
    """Independent impulse arithmetic for a full observation table."""
    electrical = motor.astype(float)
    output = np.empty((len(electrical), 2))
    check(sorted(abs(i) for i in cable) == [1, 2], "invalid cable")
    for i, destination in enumerate(cable):
        j = abs(destination)-1
        output[:, j] = np.sign(destination)*MOMENT[j]*(electrical[:, 2*i+1]-electrical[:, 2*i])
    return output


def sources(linked, donor):
    check(linked.shape == donor.shape and linked.ndim == 2 and linked.shape[1] == 4 and
          np.isin(linked, (0, 1)).all(), "bad switch")
    check(np.isfinite(donor).all() and (donor >= -.004).all() and (donor <= .036).all(),
          "bad external deflection")


class Trace:
    def __init__(self, body, length):
        self.start = snapshot(body)
        self.before = body.data.sensordata.copy()
        self.velocity = body.data.qvel.copy()
        self.activation = body.data.act.copy()
        self.samples = np.empty((length, len(NAMES)))
        self.contacts = []
        self.wrench = np.empty(6)
        self.count = 0

    def measure(self, body):
        d = body.data
        tick = self.count
        row = self.samples[tick]
        row[SENSOR] = d.sensordata
        row[SPEED] = d.qvel
        row[FORCE] = d.actuator_force
        row[COIL] = d.ctrl[6:]
        row[POINT] = d.geom_xpos[body.tip]
        row[CONTACTS] = d.ncon
        row[CLEARANCE] = (d.geom_xpos[body.mobile, 2]-body.radii).min()+.004
        row[COMMAND] = d.ctrl[AXES]
        row[ACT] = d.act
        row[INDICATOR] = d.qfrc_actuator[10:14]
        row[56:60] = d.ctrl[SUPPORT]
        for j in range(d.ncon):
            c = d.contact[j]
            mj.mj_contactForce(body.model, d, j, self.wrench)
            force = c.frame.reshape(3, 3).T@self.wrench[:3]
            self.contacts.append((tick, *c.geom, self.wrench[0], *force, c.dist, *c.pos))
        self.count += 1

    def finish(self, body):
        check(self.count == len(self.samples), "short recording")
        return dict(before=self.before, velocity=self.velocity, activation=self.activation,
                    samples=self.samples, start=self.start, end=snapshot(body),
                    final=body.data.qpos.copy(), warning=body.data.warning.number.copy(),
                    contacts=np.asarray(self.contacts, float).reshape(-1, len(CONTACT_FIELDS)))


def run(body, motor, linked=None, external=None):
    """Prescribed inputs ONLY for physical tests or isolated diagnostic copies."""
    n = len(motor)
    check(n and motor.shape == (n, 4) and np.isin(motor, (0, 1)).all(), "electrical range")
    if linked is None:
        linked = np.ones_like(motor)
    if external is None:
        external = np.zeros_like(motor, dtype=float)
    sources(linked, external)
    check(n == len(linked), "unaligned source")
    log = Trace(body, n)
    for spike, relay, donor in zip(motor, linked, external, strict=True):
        body.step(spike, relay, donor)
        log.measure(body)
    return dict(**log.finish(body), motor=motor, linked=linked, external=external)


def merge(first, last):
    equal(first["end"], last["start"], "discontinuous physics")
    joined = first.copy()
    for k in ("samples", "motor", "linked", "external"):
        joined[k] = np.vstack([first[k], last[k]])
    for k in ("final", "end", "warning"):
        joined[k] = last[k]
    table = last["contacts"].copy()
    table[:, 0] += len(first["samples"])
    joined["contacts"] = np.vstack((first["contacts"], table))
    return joined

def inspect(body, record, cable=MOTOR, wire=WIRE):
    """Audit independent port arithmetic, limits, timing and every contact."""
    m, s = body.model, record["samples"]
    n = len(s)
    t = record["contacts"]
    for item in record.values():
        check(np.isfinite(item).all(), "nonfinite physical history")
    check(not record["warning"].any(), "integrator warning")
    check(s.shape == (n, len(NAMES)) and np.isin(record["motor"], (0, 1)).all(),
          "bad physical sample")
    sources(record["linked"], record["external"])
    angles = np.vstack([s[:, :14], record["final"]])
    equal(angles[0], record["start"][1:15], "pre-step encoder timing")
    equal(s[:, 56:60], np.broadcast_to(HOME[SUPPORT], (n, 4)), "variable support")
    equal(record["before"], record["start"][-15:], "latched inputs")
    equal(record["velocity"], record["start"][15:29], "starting velocity")
    equal(record["activation"], record["start"][29:31], "starting torque")
    equal(np.r_[angles[-1], s[-1, SPEED], s[-1, ACT]], record["end"][1:31], "ending state")
    equal(record["end"][-15:], s[-1, SENSOR], "sensor latch")
    check(abs(record["end"][0]-record["start"][0]-n*DT) <= max(1e-10, n*1e-12), "physics time")
    previous = np.vstack([record["activation"], s[:-1, ACT]])
    command = arm_wiring(record["motor"], cable)
    equal(s[:, COMMAND], command, "command drive")
    equal(s[:, [29, 32]], previous, "motor activation timing")
    difference = np.abs(previous+(command-previous)*(1-np.exp(-DT/TAU))-s[:, ACT])
    check(difference.max() <= 1e-12, "filter dynamics")
    incoming = np.vstack([record["before"][6:10], s[:-1, 6:10]])
    coil = np.empty_like(incoming)
    check(sorted(wire) == list(WIRE), "incorrect wire")
    for key, indicator in enumerate(wire):
        coil[:, indicator] = np.where(record["linked"][:, key], incoming[:, key],
                                      record["external"][:, key])
    equal(s[:, COIL], coil, "coil routing")
    equal(s[:, 35:39], coil, "clipped indicator")
    equal(s[:, INDICATOR], GAIN*coil, "indicator moment")
    counts = np.bincount(t[:, 0].astype(int), minlength=n)
    equal(counts, s[:, CONTACTS], "contact count")
    first, second = t[:, 1], t[:, 2]
    good = ((first == body.tip) & np.isin(second, body.keys)) | (
            (second == body.tip) & np.isin(first, body.keys))
    tip = (first == body.tip) | (second == body.tip)
    check((t[:, 3] >= 0.).all(), "negative normal load")
    pressure = np.bincount(t[tip, 0].astype(int), weights=t[tip, 3], minlength=n)
    keys = np.where(first == body.tip, second, first)
    motion = angles[1:]-(angles[:-1]+DT*s[:, SPEED])
    violation = (angles < m.jnt_range[:, 0]) | (angles > m.jnt_range[:, 1])
    velocity = np.vstack([record["velocity"], s[:-1, SPEED]])
    touched = np.vstack([np.bincount(t[tip & (keys == k), 0].astype(int), minlength=n) > 0
                         for k in body.keys])
    work = previous*np.diff(angles[:, AXES], axis=0)
    signed = previous.sum(0)*DT
    impulse = DT*(command.sum(0)-(s[-1, ACT]-record["activation"])/(1-np.exp(-DT/TAU)))
    check(abs(signed-impulse).max() <= 1e-10*max(1., n*DT), "impulse mismatch")
    bias = m.actuator_biasprm[SUPPORT]
    requested = s[:, 56:60]*m.actuator_gainprm[SUPPORT, 0] + (
        bias[:, 0] + bias[:, 1]*angles[:-1, SUPPORT]+bias[:, 2]*velocity[:, SUPPORT])
    expected = np.clip(requested, *m.actuator_forcerange[SUPPORT].T)
    effort = s[:, 29+SUPPORT]
    check(np.abs(effort-expected).max() < 1e-12, "support effort")
    lo, hi = m.actuator_ctrlrange[SUPPORT].T
    check(((s[:, 56:60] >= lo) & (s[:, 56:60] <= hi)).all(), "support control clipping")
    return dict(steps=n, filter_error=float(difference.max()), unexpected=int((~good).sum()),
                arm_limit=int(violation[:, :6].sum()), key_limit=int(violation[:, 6:10].sum()),
                dial_limit=int(violation[:, 10:].sum()), clearance=float(s[:, CLEARANCE].min()),
                motion_error=float(np.abs(motion).max()), key_min=angles[:, 6:10].min(0).tolist(),
                key_max=angles[:, 6:10].max(0).tolist(),
                speed=float(abs(s[:, 15:21]).max()), moment=float(abs(s[:, 29:35]).max()),
                contacts=len(t), multiple=int((counts > 1).sum()),
                normal_by_key=[float(t[tip & (keys == k), 3].sum()*DT) for k in body.keys],
                simultaneous=int((touched.sum(0) > 1).sum()),
                partners=[k for k, geom in enumerate(body.keys) if (keys == geom).any()],
                peak_normal=float(pressure.max()), pressure_error=float(abs(pressure-s[:, 14]).max()),
                impulse=float(pressure.sum()*DT), pointer_peak=s[:, 10:14].max(0).tolist(),
                stroke_peak=s[:, 6:10].max(0).tolist(), load_ticks=int((s[:, 14] > .15).sum()),
                absolute_work=float(np.abs(work).sum()), net_work=float(work.sum()),
                applied_signed=signed.tolist(), command_signed=(command.sum(0)*DT).tolist(),
                command_absolute=(abs(command).sum(0)*DT).tolist(),
                support_clipped=int((requested != expected).sum()),
                residual=s[-1, ACT].tolist(),
                drive_integral=float(np.abs(previous).sum()*DT))
