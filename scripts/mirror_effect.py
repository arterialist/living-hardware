"""Isolated mechanical rerun and alternatives. No contact with the subject."""
import mujoco as mj
import numpy as np

from scripts.armature_trace import identifier, snapshot
from scripts.mirror_record import D
from src.indicator_body import check
from src.initiative_audit import bursts
from src.mirror_body import AXES, COUNT, DT, Follower

LOOKS = (168, 216)
BRANCHES = ("actual", "quiet", "lead0", "lead1", "lead2", "lead3")
HEAD = ("start", "end", "candidate", "Q", "P")


def bit_equal(left, right, why):
    check(left.shape == right.shape and left.dtype == right.dtype and
          left.tobytes() == right.tobytes(), why)


def replay(body, pulses):
    """Independent logging, preserving the original solver and both substeps."""
    n = 2*len(pulses)
    rows = np.empty((n, D))
    points = []
    d, m = body.data, body.model
    torque = pulses @ body.coils
    for i, row in enumerate(rows):
        d.ctrl[0], d.ctrl[4] = torque[i//2]
        mj.mj_step(m, d)
        row[:6], row[6:12], row[12:14] = d.qpos, d.qvel, d.act
        row[14:16], row[16:22] = torque[i//2], d.actuator_force
        row[22:24] = d.sensordata
        row[-2] = d.ncon
        normal = 0.
        for k in range(d.ncon):
            c = d.contact[k]
            wrench = np.zeros(6)
            mj.mj_contactForce(m, d, k, wrench)
            points.append([i, c.geom1, c.geom2, *wrench, *c.pos])
            normal += wrench[0]
        row[-1] = normal
    check(not d.warning.number.any() and np.isfinite(rows).all(), "warning on reconstruction")
    return rows, np.asarray(points, float).reshape(-1, 12)


def window(t, look=168):
    q = 1+24*((t-10)//24)
    check(t >= 10 and q+9 <= t <= q+32 and look in LOOKS, "invalid onset")
    return q, q+look


def fresh(m, wiring, z):
    b = Follower(m, wiring)
    bit_equal(b.birth, z.birth, "settlement")
    bit_equal(snapshot(b), z.initial, "opening state")
    return b


def reproduce(m, wiring, z):
    b = fresh(m, wiring, z)
    fields, contacts = replay(b, z.action[:, :4])
    bit_equal(fields, z.physical, "mechanical replay")
    bit_equal(contacts, z.contacts, "contact replay")
    bit_equal(snapshot(b), z.final, "terminal state")
    return fields, contacts


def mechanics(m, z):
    f = z.physical
    speed = np.vstack([z.birth[-1, 6:12], f[:-1, 6:12]])
    force = f[:, 16:22]
    work = DT*speed*force
    return dict(duration=len(f)*DT, substeps=len(f), peak_speed=abs(speed).max(0),
                angle_min=f[:, :6].min(0), angle_max=f[:, :6].max(0),
                peak_torque=abs(force).max(0), effort=DT*abs(force).sum(0),
                command_dose=DT*abs(f[:, 14:16]).sum(0),
                absolute_work=abs(work).sum(0), work=work.sum(0),
                at_limit=(abs(force) >= m.actuator_forcerange[:, 1]).sum(0),
                contact_steps=(f[:, -2] > 0).sum(), contact_peak=f[:, -1].max(),
                contact_impulse=f[:, -1].sum()*DT)


def _coast(body, drives, n):
    if n:
        d = body.data
        d.ctrl[0], d.ctrl[4] = drives
        mj.mj_step(body.model, d, nstep=int(2*n))


def _interventions(body, end, t, stop, chosen, z):
    initial = snapshot(body)
    twins = [body.branch() for _ in BRANCHES]
    for b in twins:
        bit_equal(snapshot(b), initial, "lost filter state, delayed sample or solver state")
    # The unchanged copy first. Preserve the actual length including pause.
    commands = z.action[t:stop, :4]
    check((z.action[t:min(end, stop), chosen] == 1).all() and
          not z.action[min(end, stop):stop].any(), "not an isolated movement")
    fields, contacts = replay(twins[0], commands)
    bit_equal(fields, z.physical[2*t:2*stop], "changed command history")
    seen = z.contacts[(z.contacts[:, 0] >= 2*t) & (z.contacts[:, 0] < 2*stop)].copy()
    seen[:, 0] -= 2*t
    bit_equal(contacts, seen, "changed contact history")
    snapshots = [initial]
    outputs = []
    previous = t
    for look in LOOKS:
        q, p = window(t, look)
        if p > stop:
            break
        for i, fork in enumerate(twins[1:]):
            on = max(0, min(end, p)-previous)
            _coast(fork, np.zeros(2) if i == 0 else fork.coils[i-1], on)
            _coast(fork, np.zeros(2), p-previous-on)
            check(not fork.data.warning.number.any(), "warning on isolated command")
        snapshots.extend(snapshot(b) for b in twins[1:])
        actual = z.physical[2*p-1, 22:24]
        sensors = np.stack([actual, *(b.data.sensordata for b in twins[1:])])
        bit_equal(sensors[2+chosen if chosen < 4 else 1], actual, "wrong actuator or dose")
        actual_counts = np.rint(actual/COUNT).astype(np.int32)
        bit_equal(actual_counts, z.live[p], "fork clock")
        outputs.append(((t, end, chosen, q, p), sensors))
        previous = p
    bit_equal(snapshot(body), initial, "parent changed by a fork")
    bit_equal(twins[0].encoders(), z.live[stop], "unchanged endpoint")
    check(np.isfinite(snapshots).all(), "nonfinite fork")
    data = np.stack(snapshots)
    same = 2+chosen if chosen < 4 else 1
    bit_equal(snapshot(twins[0]), snapshot(twins[same]), "unchanged filtered state")
    return twins[0], outputs, identifier(dict(snapshots=data, fields=fields, contacts=contacts))


def panel(m, wiring, z):
    """Every start with an observable +168 horizon. Include +216 when available."""
    body = fresh(m, wiring, z)
    starts, choices, ends, _ = bursts(z.action)
    cursor = 0
    rows, sensors, tags = [], [], []
    for t, a, end in zip(starts, choices, ends, strict=True):
        if window(t)[1] >= len(z.live):
            break
        stop = window(t, 216)[1]
        if stop >= len(z.live):
            stop = window(t)[1]
        check(cursor <= t, "overlapping outcomes")
        # The preceding bout can outlast both horizons. Keep its entire tail.
        span = z.action[cursor:t, :4]
        if len(span):
            cuts = np.r_[0, 1+np.flatnonzero(np.any(span[1:] != span[:-1], axis=1)), len(span)]
            for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                _coast(body, span[lo] @ body.coils, hi-lo)
        bit_equal(body.encoders(), z.live[t], "pre-onset encoders")
        body, observations, tag = _interventions(body, end, t, stop, a, z)
        cursor = stop
        for row, measured in observations:
            rows.append(row)
            sensors.append(measured)
            tags.append(np.frombuffer(bytes.fromhex(tag), np.uint8))
    return dict(onset=np.array(rows, np.int64).reshape(-1, len(HEAD)),
                endpoint=np.array(sensors, float).reshape(-1, len(BRANCHES), 2),
                hashes=np.array(tags, np.uint8).reshape(-1, 32))
