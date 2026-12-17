"""A7. Two embodied spike networks with one shared exposure and independent muscles."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from scripts.armature_trace import snapshot
from src.indicator_body import check
from src.looking_glass import HEIGHT, WIDTH
from src.visual_self import currents

RATE = 24
FIELDS = ("qpos_after", "qvel_after", "activation_after", "control", "torque_before",
          "contact_count", "normal_N")
SIZES = (12, 12, 4, 4, 4, 1, 1)
BLOCK = sum(SIZES)


@dataclass
class Dyad:
    frames: np.ndarray
    packed: np.ndarray
    action: np.ndarray
    physical: np.ndarray
    contacts: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    settling: np.ndarray
    warnings: np.ndarray


def advance(body, pulses, samples, i, points, progress=None):
    """Four fixed muscle-to-coil connections per animal. Log at both physical substeps."""
    check(pulses.shape == (2, 4) and ((pulses == 0) | (pulses == 1)).all()
          and (pulses.sum(1) <= 1).all(), "multiple muscle outputs")
    m, d = body.model, body.data
    d.ctrl[:] = np.sum(body.coils*pulses[:, :, None], axis=1).ravel()
    for j in (2*i, 2*i+1):
        if progress is not None:
            progress[2:] = j, 1
        mj.mj_step(m, d)
        if progress is not None:
            progress[3] = 2
        row = samples[j]
        row[:12], row[12:24] = d.qpos, d.qvel
        row[24:28], row[28:32], row[32:36] = d.act, d.ctrl, d.actuator_force
        row[-2:] = d.ncon, 0
        for k in range(d.ncon):
            f = np.empty(6)
            mj.mj_contactForce(m, d, k, f)
            row[-1] += f[0]
            points.append((j, *d.contact[k].geom, *f, *d.contact[k].pos))


def expose(camera, body):
    check(camera.model is body.model and camera.size == (HEIGHT, WIDTH), "different camera")
    frame = camera.expose(body.data)
    check(frame.shape == (HEIGHT, WIDTH) and frame.dtype == np.uint8, "wrong retinal frame")
    return frame


def connection(wiring, n):
    """A fixed external motor cable for both bodies at every tick, with no lost leads."""
    if wiring is None:
        return np.broadcast_to(np.arange(2), (n, 2))
    check(isinstance(wiring, np.ndarray) and wiring.shape == (n, 2) and
          wiring.dtype == np.intp and (np.sort(wiring, 1) == (0, 1)).all(),
          "need a motor permutation at every tick")
    cables = wiring.copy()
    cables.flags.writeable = False
    return cables


def live(pair, eyes, body, n, *, pending=None, order=(0, 1), wiring=None):
    """One clock and connectome per arm. Neither receives a role, pose or time."""
    check(type(order) is tuple and order in ((0, 1), (1, 0)), "invalid exposure order")
    eyes = tuple(eyes)
    check(type(n) is int and n > 0 and n % RATE == 0 and len(pair) == 2 and len(eyes) == n//RATE
          and all(p.graph.receptors == list(range(HEIGHT*WIDTH+1)) for p in pair)
          and len(pair[0].graph.cells) == len(pair[1].graph.cells), "unequal clocks")
    cables = connection(wiring, n)
    first = snapshot(body)
    brains = tuple(p.graph.compile() for p in pair)
    frames = np.zeros((len(eyes), HEIGHT, WIDTH), np.uint8)
    width = (len(pair[0].graph.cells)+7)//8
    packed = np.zeros((2, n, width), np.uint8)
    actions = np.zeros((n, 2, 5), np.uint8)
    physical = np.zeros((2*n, BLOCK))
    contacts, progress = [], np.zeros(4, np.int32)
    if pending is not None:
        pending.update(frames=frames, packed=packed, action=actions, contacts=contacts,
                       physical=physical, start=first, progress=progress, settling=body.settling)
    for image, camera in enumerate(eyes):
        progress[:] = image*RATE, -1, -1, 0
        frames[image] = expose(camera, body)
        x = currents(frames[image])
        for dt in range(RATE):
            t = image*RATE+dt
            progress[:] = t, 0, -1, 0
            x.flags.writeable = True
            x[0, -1] = t == 0
            x.flags.writeable = False
            for j in order:
                report = brains[j].run(x)
                packed[j, t] = report.packed[0]
                actions[t, j] = report.spikes(pair[j].bout)[0]
                progress[1] = j+1
            advance(body, actions[t, cables[t], :4], physical, t, contacts, progress)
            progress[1] = 3
    warnings = np.stack([body.data.warning.number, body.data.warning.lastinfo])
    check(not warnings.any() and np.isfinite(physical).all() and
          all(b.tick == n for b in brains), "invalid life")
    return Dyad(frames, packed, actions, physical, np.array(contacts, float).reshape(-1, 12),
                first, snapshot(body), body.settling, warnings)
