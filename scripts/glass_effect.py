"""Physical interventions on complete A7a records only. No operation feeds a brain."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from scripts.armature_trace import snapshot
from scripts.glass_acquisition import BLOCK, expose
from scripts.glass_field import Visibility
from scripts.glass_plan import HORIZON, PULSE, RATE, TIMES, queries
from src.indicator_body import check
from src.initiative_audit import equal
from src.looking_glass import HEIGHT, WIDTH, Pair


def step(b, drive):
    """Exact run-length encoding of the two held physical actuator pairs."""
    if not len(drive):
        return
    boundaries = np.r_[0, 1+np.flatnonzero(np.any(drive[1:] != drive[:-1], 1)), len(drive)]
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        b.data.ctrl[:] = drive[left]
        mj.mj_step(b.model, b.data, nstep=int(2*(right-left)))
    check(not b.data.warning.number.any() and np.isfinite(b.data.qpos).all(), "bad isolated physics")


def intervene(b, drive, first, row, lead, view, contacts):
    """Visit every altered substep so a transient collision cannot go unseen."""
    d, m = b.data, b.model
    wrench = np.empty(6)
    for i, u in enumerate(drive):
        d.ctrl[:] = u
        for sub in range(2):
            mj.mj_step(m, d)
            for k in range(d.ncon):
                ids = d.contact[k].geom
                mj.mj_contactForce(m, d, k, wrench)
                contacts.append((row, lead, 2*(first+i)+sub, *ids, *wrench, *d.contact[k].pos))
                check(view.independent(ids), "contact between bodies in copy")
    check(not d.warning.number.any() and np.isfinite(d.qpos).all(), "invalid intervention")


def sham(b, camera, z, start, stops):
    """Check both physical substeps from the precise fork, including substep optical phase."""
    d, m = b.data, b.model
    record = np.empty((2*(stops[-1]-start), BLOCK))
    wrench = np.empty(6)
    contacts = []
    for j, row in enumerate(record):
        t = 2*start+j
        d.ctrl[:] = z.physical[t, 28:32]
        mj.mj_step(m, d)
        row[:12], row[12:24], row[24:28], row[28:32] = d.qpos, d.qvel, d.act, d.ctrl
        row[32:36], row[36:] = d.actuator_force, (d.ncon, 0.)
        for k in range(d.ncon):
            mj.mj_contactForce(m, d, k, wrench)
            row[37] += wrench[0]
            contacts.append((t, *d.contact[k].geom, *wrench, *d.contact[k].pos))
        if t % 2 and (t+1)//2 in stops:
            equal(expose(camera, b), z.frames[((t+1)//2)//RATE], "sham optics")
    equal(record, z.physical[2*start:2*stops[-1]], "sham integration")
    same = (z.contacts[:, 0] >= 2*start) & (z.contacts[:, 0] < 2*stops[-1])
    equal(np.array(contacts, float).reshape(-1, 12), z.contacts[same], "sham contacts")
    check(not d.warning.number.any(), "sham warning")


@dataclass(frozen=True, order=True)
class Point:
    tick: int
    body: int
    frame: int
    dose: int
    lead: int = -1


def panel(z, m, lens, cable, points, times=TIMES):
    """Return the unthresholded camera image under each of four signed leads and silence.

    All copies receive the exact actual partner controls for the recorded horizon.
    The body, image, pulse duration, command and trigger are observer variables.
    """
    dates = np.array([[v.tick, v.body, v.frame, v.dose, v.lead] for v in points], np.int64)
    live = Pair(m, cable)
    initial = snapshot(live)
    equal(initial, z.start, "different origin")
    history = np.empty((len(points), len(initial)))
    post = np.empty((len(points), 5, len(times), len(initial)))
    frames = np.empty((len(points), 5, len(times), HEIGHT, WIDTH), np.uint8)
    commands = z.physical[::2, 28:32]
    equal(commands, z.physical[1::2, 28:32], "unheld actuation")
    view = Visibility(lens)
    visible = np.empty((len(points), 5, len(times), 4), np.int32)
    contacts = []
    cursor = 0
    for row, mark in enumerate(points):
        start, k, side = mark.tick, mark.frame, mark.body
        end = k*RATE+times[-1]
        check(0 <= cursor <= start < k*RATE+times[0] <= end <= len(commands) and
              side in (0, 1) and mark.dose > 0 and -1 <= mark.lead <= 4 and
              all(t % RATE == 0 for t in times), "bad motor intervention")
        step(live, commands[cursor:start])
        cursor = start
        history[row] = snapshot(live)
        if start:
            equal(live.data.qpos, z.physical[2*start-1, :12], "fork configuration")
        stops = tuple(k*RATE+t for t in times)
        unchanged = live.fork()
        equal(snapshot(unchanged), history[row], "lost warm state")
        sham(unchanged, lens, z, start, stops)
        own = slice(2*side, 2*side+2)
        for a in (4, 0, 1, 2, 3):
            d = live.fork()
            equal(snapshot(d), history[row], "changed state")
            u = commands[start:end].copy()
            u[:, own] = 0.
            if a != 4:
                u[:mark.dose, own] = d.coils[side, a]
            if a == mark.lead:
                equal(u, commands[start:end], "nonisolated factual burst")
            prev = start
            for h, when in enumerate(stops):
                intervene(d, u[prev-start:when-start], prev, row, a, view, contacts)
                visible[row, a, h] = view.measure(d.data)
                post[row, a, h] = snapshot(d)
                frames[row, a, h] = expose(lens, d)
                if a == mark.lead:
                    equal(frames[row, a, h], z.frames[when//RATE], "actual exposure")
                prev = when
            if a == mark.lead:
                equal(snapshot(d), snapshot(unchanged), "changed factual state")
        equal(snapshot(live), history[row], "aliased mechanical fork")
    check(np.isfinite(post).all(), "invalid intervention state")
    return dict(events=dates.reshape(-1, 5), before=history, after=post,
                images=frames, visible=visible, contacts=np.asarray(contacts, float).reshape(-1, 14))


def diagnostic(z, m, lens, cable):
    return panel(z, m, lens, cable,
                 [Point(int(i)*RATE+10, b, int(i), PULSE) for i in queries() for b in (0, 1)])
