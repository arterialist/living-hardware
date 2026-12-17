"""A7 second observers. No return value from this module drives an intact animal."""
import numpy as np
import mujoco as mj

from scripts.armature_trace import snapshot
from scripts.glass_acquisition import BLOCK, RATE, expose
from scripts.mirror_record import digest
from src.indicator_body import check
from src.initiative_audit import equal
from src.looking_glass import HEIGHT, WIDTH, Pair
from src.mirror_body import DT, TAU
from src.visual_audit import audit, graded, taps


def physics(z, m, cable, eyes, *, wiring=None, sight=None):
    """Replay the numbered muscles, both substeps, and a separate pre-integration optical copy."""
    n = len(z.action)
    check(z.action.shape == (n, 2, 5) and z.action.dtype == np.uint8 and
          z.physical.shape == (2*n, BLOCK) and len(eyes)*RATE == n and
          np.isfinite(z.physical).all() and not z.warnings.any(), "invalid physical record")
    b = Pair(m, cable)
    d = b.data
    equal(snapshot(b), z.start, "integration at birth")
    equal(b.settling, z.settling, "settlement")
    pos = mj.MjData(m)
    mapping = np.broadcast_to([0, 1], (n, 2)) if wiring is None else wiring
    check(mapping.shape == (n, 2) and ((mapping == (0, 1)).all(1) |
          (mapping == (1, 0)).all(1)).all(), "invalid motor placement")
    commands = np.take_along_axis(z.action, mapping[:, :, None], 1)
    controls = np.zeros((n, 2, 2))
    for s, lead in enumerate(cable):
        for j, direction in enumerate(lead):
            # Subtract the two physical poles in order. Multiplying a silent
            # difference by −1 makes a negative zero absent from coil summation.
            pos_lead = 2*j+int(direction > 0)
            plus = commands[:, s, pos_lead].astype(float)
            minus = commands[:, s, pos_lead ^ 1].astype(float)
            controls[:, s, abs(direction)-1] = plus-minus
    u = controls.reshape(n, 4).repeat(2, axis=0)
    equal(u, z.physical[:, 28:32], "motor decoding")
    prev = np.vstack((np.zeros(4), z.physical[:-1, 24:28]))
    equal(prev, z.physical[:, 32:36], "coil force before integration")
    expected = prev+(1-np.exp(-DT/TAU))*(u-prev)
    check(np.max(abs(expected-z.physical[:, 24:28])) < 1e-15, "filter dynamics")
    points = []
    samples = np.empty_like(z.physical)
    jac = np.empty(6)
    for k in range(2*n):
        if k % (2*RATE) == 0:
            j = k//(2*RATE)
            pos.qpos[:] = (z.settling if k == 0 else z.physical)[k-2, :12]
            mj.mj_fwdPosition(m, pos)
            equal(pos.geom_xpos, d.geom_xpos, "exposure time")
            equal(pos.geom_xmat, d.geom_xmat, "orientation")
            equal(expose(eyes[j], b), z.frames[j], "shared exposure")
            if sight is not None:
                sight[1][j] = sight[0].measure(d)
        d.ctrl[:] = u[k]
        mj.mj_step(m, d)
        row = samples[k]
        row[:12], row[12:24] = d.qpos, d.qvel
        row[24:28], row[28:32] = d.act, d.ctrl
        row[32:36], row[36:] = d.actuator_force, (d.ncon, 0)
        for a in range(d.ncon):
            mj.mj_contactForce(m, d, a, jac)
            points.append((k, *d.contact[a].geom, *jac, *d.contact[a].pos))
            row[37] += jac[0]
    equal(np.array(points, float).reshape(-1, 12), z.contacts, "contact table")
    equal(samples, z.physical, "both substeps")
    equal(snapshot(b), z.stop, "final integration")
    equal(np.stack((d.warning.number, d.warning.lastinfo)), z.warnings, "warning flags")
    return digest(samples)


def electrical(z, p, side, *, save=None):
    """Full afferent playback with an independent clock, no physical or efferent feedback."""
    f, packed = z.frames, z.packed[side]
    check(f.shape == (len(packed)//RATE, HEIGHT, WIDTH), "wrong optical size")
    sig = audit(p, f, packed)
    xy, ports = taps(p, sig)
    b = p.graph.compile()
    values = np.empty((len(packed), len(ports), 12))
    for low in range(0, len(f), 32):
        high = min(len(f), low+32)
        block = slice(low*RATE, high*RATE)
        x = np.zeros(((high-low)*RATE, WIDTH*HEIGHT+1), np.float32)
        x[:, :-1] = np.repeat(f[low:high].reshape(high-low, -1), RATE, axis=0)
        x[0, -1] = int(low == 0)
        replay = b.run(x, trace=ports)
        equal(replay.packed, packed[block], "replayed spikes")
        equal(replay.spikes(p.bout), z.action[block, side], "bout outputs")
        values[block] = replay.trace
    check(b.tick == len(packed), "history lost")
    graded(p, f, packed, sig, values)
    if save is not None:
        save["replay"+str(side)] = values
    return sig, dict(site=xy, ports=ports, trace=digest(values),
                     low=values.min(axis=(0, 1)), high=values.max(axis=(0, 1)))
