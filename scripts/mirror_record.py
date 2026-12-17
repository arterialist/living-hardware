"""MuJoCo-only boundary for A6. Sensing, motor leads and passive recording."""
from dataclasses import dataclass
from hashlib import sha256

import mujoco as mj
import numpy as np

from scripts.armature_trace import snapshot
from src.indicator_body import check
from src.mirror import receptors
from src.mirror_body import AXES, COUNT, DT, TAU, SUBSTEPS, Follower

# Phase of each measurement relative to its physical substep.
FIELDS = ("qpos_after", "qvel_after", "activation_after", "drive",
          "force_before", "encoder_before", "contacts_before", "normal_N_before")
WIDTHS = (6, 6, 2, 2, 6, 2, 1, 1)
D = sum(WIDTHS)


def index():
    n = 0
    fields = {}
    for name, width in zip(FIELDS, WIDTHS, strict=True):
        fields[name] = slice(n, n+width)
        n += width
    return fields


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


@dataclass(frozen=True)
class World:
    cable: tuple = (1, 2)
    live: tuple = (0, 0)

    def __post_init__(self):
        check(type(self.live) is tuple and len(self.live) == 2 and
              all(type(i) is int and i in (0, 1) for i in self.live), "invalid sensory plug")


def encode(live, tape, plug, birth):
    """A fixed connector. No event-dependent switches."""
    left = (live[0] if plug[0] == 0 else tape[0], live[1] if plug[1] == 0 else tape[1])
    right = (live[0] if plug[0] == 1 else tape[0], live[1] if plug[1] == 1 else tape[1])
    return receptors(left, right, birth)


def transduction(enc, donor, plug):
    """Independent, vectorized reproduction for verification only."""
    ordered = np.empty((len(enc), 2, 2), np.int32)
    for j, side in enumerate(plug):
        ordered[:, side, j] = enc[:, j]
        ordered[:, 1-side, j] = donor[:, j]
    x = np.zeros((len(ordered), 9), np.float32)
    x[:, :8] = np.maximum(0, ordered[..., None]*np.array([-1, 1])).reshape(-1, 8)/8
    x[0, -1] = 1
    return x


def step(body, muscle, records, log, contacts, progress=None):
    """Check direct impulses. Neither activation nor contact steers this call."""
    check(muscle.shape == (4,) and ((muscle == 0) | (muscle == 1)).all() and
          muscle.sum() <= 1, "simultaneous drive")
    d, m = body.data, body.model
    d.ctrl[0], d.ctrl[4] = muscle @ body.coils
    for sub in range(SUBSTEPS):
        if progress is not None:
            progress[3] = 3
        mj.mj_step(m, d)
        if progress is not None:
            progress[3] = 4
        i, row = log+sub, records[log+sub]
        row[:6] = d.qpos
        row[6:12] = d.qvel
        row[12:14] = d.act
        row[14:16] = d.ctrl[0], d.ctrl[4]
        row[16:22] = d.actuator_force
        row[22:24] = d.sensordata
        row[24:] = d.ncon, 0.
        for j in range(d.ncon):
            f = np.empty(6)
            mj.mj_contactForce(m, d, j, f)
            row[25] += f[0]
            contacts.append((i, *d.contact[j].geom, *f, *d.contact[j].pos))
        if progress is not None:
            progress[2:] = i+1, 5


@dataclass
class Life:
    currents: np.ndarray
    live: np.ndarray
    other: np.ndarray
    packed: np.ndarray
    action: np.ndarray
    physical: np.ndarray
    contacts: np.ndarray
    birth: np.ndarray
    primary: np.ndarray
    initial: np.ndarray
    final: np.ndarray
    warnings: np.ndarray


def live_run(p, body, plug, n, donor=None, *, disconnected=None, pending=None):
    """Normally one measured stream plus one recording.

    With no donor the two sets of wires are duplicates. Only the disconnected
    control replaces the first measured stream with a second fixed tape.
    """
    for tape in (donor, disconnected):
        if tape is not None:
            check(tape.shape == (n, 2) and tape.dtype == np.int32 and
                  (tape >= -2048).all() and (tape < 2048).all() and
                  not tape.flags.writeable, "invalid, mutable or short tape")
    check(disconnected is None or donor is not None, "partially disconnected control")
    initial = snapshot(body)
    brain = p.graph.compile()
    u = np.zeros((n, 9), np.float32)
    enc = np.zeros((n, 2), np.int32)
    packed = np.zeros((n, (len(p.graph.cells)+7)//8), np.uint8)
    actions = np.zeros((n, len(p.bout)), np.uint8)
    physical = np.zeros((SUBSTEPS*n, D))
    contacts = []
    primary = enc if disconnected is None else disconnected
    # Measured rows, received spike rows, complete substeps and acquisition phase.
    progress = np.zeros(4, np.int64)
    if pending is not None:
        pending.update(birth=body.birth, progress=progress,
                       u=u, enc=enc, packed=packed, actions=actions, physical=physical,
                       contacts=contacts, initial=initial)
    other = enc if donor is None else donor
    try:
        for i in range(n):
            progress[3] = 1
            enc[i] = body.encoders()
            frame = encode(primary[i], other[i], plug, i == 0)
            u[i] = frame[0]
            progress[0], progress[3] = i+1, 2
            response = brain.run(frame)
            packed[i] = response.packed[0]
            actions[i] = response.spikes(p.bout)[0]
            progress[1] = i+1
            check(actions[i].sum() <= 1, "competing motor populations")
            step(body, actions[i, :4], physical, SUBSTEPS*i, contacts, progress)
    except BaseException:
        if pending is not None:
            pending.update(failure_state=snapshot(body),
                           warnings=np.stack((body.data.warning.number, body.data.warning.lastinfo)))
        raise
    check(brain.tick == n, "clock mismatch")
    return Life(u, enc, other, packed, actions, physical, np.array(contacts).reshape(-1, 12),
                body.birth, primary, initial, snapshot(body),
                np.stack((body.data.warning.number, body.data.warning.lastinfo)).copy())


def check_physics(p, m, world, life, *, disconnected=None):
    """After a life, verify the physical tick boundary and all sensor rows."""
    f = life.physical
    n = len(life.live)
    check(f.shape == (2*n, D) and np.isfinite(f).all() and np.isfinite(life.contacts).all(),
          "mechanical state")
    init = Follower(m, world.cable)
    check(life.warnings.shape == (2, len(init.data.warning)) and not life.warnings.any(),
          "physics warning")
    np.testing.assert_array_equal(life.initial, snapshot(init))
    np.testing.assert_array_equal(life.primary, life.live if disconnected is None else disconnected)
    np.testing.assert_array_equal(life.birth, init.birth)
    np.testing.assert_array_equal(life.live[0], init.encoders())
    np.testing.assert_array_equal(f[0, 22:24], init.data.qpos[list(AXES)])
    np.testing.assert_array_equal(f[1:, 22:24], f[:-1, AXES])
    np.testing.assert_array_equal(np.rint(f[1:-1:2, 22:24]/COUNT), life.live[1:])
    np.testing.assert_array_equal(transduction(life.primary, life.other, world.live), life.currents)
    np.testing.assert_array_equal(np.unpackbits(life.packed, axis=1, bitorder="little")[:, p.bout],
                                  life.action)
    check((life.action.sum(1) <= 1).all(), "invalid train")
    cables = np.array(world.cable)
    index = np.argsort(abs(cables))
    raw = life.action[:, 1:4:2].astype(float) - life.action[:, :4:2]
    want = np.repeat((raw*np.sign(cables))[:, index], 2, axis=0)
    np.testing.assert_array_equal(f[:, 14:16], want)
    previous = np.vstack((np.zeros(2), f[:-1, 12:14]))
    np.testing.assert_array_equal(f[:, (16, 20)], previous)
    np.testing.assert_allclose(f[:, 12:14], want+(previous-want)*np.exp(-DT/TAU), rtol=0,
                               atol=1.e-14)
    check((f[:, :6] > m.jnt_range[:, 0]).all() and (f[:, :6] < m.jnt_range[:, 1]).all() and
          np.abs(f[:, 6:12]).max() < 4. and (np.abs(f[:, 16:22]) <= m.actuator_forcerange[:, 1]+1.e-14).all() and
          np.abs(f[:, 12:14]).max() <= 1.+1.e-14, "outside mechanical calibration")
    contacts = life.contacts
    check(contacts.ndim == 2 and contacts.shape[1] == 12 and
          np.equal(contacts[:, :3], np.rint(contacts[:, :3])).all() and
          (contacts[:, 0] >= 0).all() and (contacts[:, 0] < len(f)).all() and
          (np.diff(contacts[:, 0]) >= 0).all() and
          (contacts[:, 1:3] >= 0).all() and (contacts[:, 1:3] < m.ngeom).all() and
          (contacts[:, 3] >= -1.e-12).all(), "contact address, order or force")
    counts = np.bincount(contacts[:, 0].astype(int), minlength=len(f))
    np.testing.assert_array_equal(counts, f[:, 24])
    forces = np.bincount(contacts[:, 0].astype(int), contacts[:, 3], minlength=len(f))
    np.testing.assert_array_equal(forces, f[:, 25])
    names = []
    for pair in np.unique(contacts[:, 1:3].astype(int), axis=0):
        names.append(sorted(m.geom(i).name for i in pair))
    allowed = {frozenset((tip, post)) for tip in ("bead", "stem") for post in ("post0", "post1")}
    check(all(frozenset(pair) in allowed for pair in names),
          f"unexpected contact {names}")
    return names
