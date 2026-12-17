"""A7a evidence, exclusively downstream of completed simulation."""
from hashlib import sha256
import zlib

import numpy as np
from neuron.streams.graph import TRACE

from scripts.armature_trace import snapshot
from scripts.glass_acquisition import live
from scripts.glass_effect import diagnostic
from scripts.glass_forecast import evidence
from scripts.glass_field import Visibility
from scripts.glass_plan import JOBS, RATE, SEGMENT, TICKS
from scripts.glass_use import acute, afferents, arrive, movements, scores
from scripts.glass_witness import electrical, physics
from scripts.mirror_record import digest
from scripts.revisit_record import vector
from src.indicator_body import check
from src.initiative_audit import equal
from src.looking_glass import Camera, Pair, PRIMARY, REFLECTED
from src.visual_audit import audit
from src.visual_self import ETA, THRESHOLD, visual

NEURONS = ("threshold", "eta", "rho", "teaching_drop", "refractory", "tau", "gamma0",
           "gamma1", "threshold_rise", "window_mod")
CONTACTS = ("dst", "port", "source", "weight", "delay", "release", "mod0", "mod1", "fixed")


def instrument(c):
    return dict(eye=c.eye, primary=c.rays, depth=c.depth, reflection=c.reflection,
                axes=c.axes, virtual=c.virtual, face=c.normal, surface=c.surface,
                diffuse=c.diffuse, before=PRIMARY, after=REFLECTED)


def anatomy(p):
    g = p.graph
    neurons = np.array([(v.threshold, v.eta, v.rho, v.teaching_drop, v.refractory, v.tau,
                         *v.gamma, v.threshold_rise, v.window_mod) for v in g.cells])
    contacts = np.array([(i, s, e.src, e.weight, e.delay, e.release, *e.mod, e.fixed)
                         for i, row in enumerate(g.inputs) for s, e in enumerate(row)])
    meta = dict(variant=p.variant, phases=p.phases, trace=TRACE, neurons=NEURONS, contacts=CONTACTS,
                regions={name: (v.start, v.stop) for name, v in g.regions.items()},
                receptors=g.receptors, motor=list(p.motor), pause=p.bout[-1],
                trace_ports=p.trace_ports, return_ports=p.return_ports, sense_ports=p.sense_ports)
    return dict(meta=vector(meta), neurons=neurons, synapses=contacts)


def _readouts(p, sig, z, j):
    """Instrument all acquired addresses, both dendrites and both phases, in a replay."""
    b = p.graph.compile()
    n = len(p.retina)
    windows, leads = np.nonzero(sig.credit)
    which = np.column_stack((windows, leads))
    values = np.empty((len(which), n))
    v = np.full((5, n), .5)
    w = np.full_like(v, (1-ETA)*.5)
    sites = np.arange(n)
    ports = [tuple((cell, s) for cell in p.estimates[a*n:(a+1)*n] for s in (0, 1))
             for a in range(5)]
    closest = np.ones(2)
    h = sha256()
    for row, (k, a) in enumerate(which):
        t = int(k)*RATE+3
        arrive(b, z, j, t)
        raw = b.run(afferents(z.frames, t, t+2), trace=ports[a])
        equal(raw.packed, z.packed[j, t:t+2], "payment replay")
        f = raw.trace.reshape(2, n, 2, len(TRACE))
        check(np.isfinite(f).all(), "nonfinite credit")
        h.update(raw.trace)
        y = (z.frames[k].ravel() >= 128).astype(float)
        equal(f[:, :, 0, 9], np.ones((2, n)), "doublet release")
        equal(f[:, :, 1, 9], np.stack((y, y*0)), "instructor release")
        equal(f[:, :, 1, 8], np.ones((2, n)), "instructor saturation")
        equal(f[:, :, 1, 10], f[:, :, 1, 9], "instructor current")
        equal(f[:, :, 0, 6], f[:, :, 0, 9], "local address")
        equal(f[:, :, 0, 7], (2-ETA)*f[:, :, 1, 9], "local teaching")
        equal(f[0, :, 0, 10], w[a], "pre-payment weight")
        before = v[a].copy()
        w[a] += ETA*((2-ETA)*y-w[a])
        equal(f[0, :, 0, 8], w[a], "first payment")
        equal(f[1, :, 0, 10], w[a], "read potential")
        v[a] = (49*v[a]+15*y)/64
        gap = np.array([np.min(abs(before-5/8)), np.min(abs(v[a]-THRESHOLD))])
        closest = np.minimum(closest, gap)
        # Dyadic recurrence with contraction 49/64. A 1e-12 guard covers accumulated
        # double rounding. Replay any closer decisions as exact integers.
        for i in sites[(abs(before-5/8) <= 1.e-12) | (abs(v[a]-THRESHOLD) <= 1.e-12)]:
            num, den = 1, 2
            for u in windows[:row][leads[:row] == a]:
                label = int(z.frames[u].flat[i] >= 128)
                num, den = 49*num+15*den*label, 64*den
            check((8*num >= 5*den) == (before[i] >= 5/8), "preliminary comparison")
            num, den = 49*num+15*den*int(y[i]), 64*den
            check((64*num >= 35*den) == (v[a, i] >= THRESHOLD), "read comparison")
        check(np.max(abs(w[a]-v[a])) <= 1.e-14, "compensation error")
        values[row] = w[a]
        w[a] -= ETA*w[a]
        equal(f[1, :, 0, 8], w[a], "second payment")
        equal(f[:, :, 0, 1], np.stack(((before >= 5/8) | (y == 1), v[a] >= THRESHOLD)),
              "addressed spike")
        equal(f[:, :, 0, 11], f[:, :, 0, 10]+f[:, :, 1, 10], "synaptic sum")
        equal(f[:, :, 0, 0], f[:, :, 0, 11]*(1-f[:, :, 0, 1]), "reset")
        equal(f[:, :, 0, 5], np.full((2, n), 2), "learning window")
        equal(f[1, :, 0, 1], sig.forecast[k, a], "causal recall")
    arrive(b, z, j, TICKS)
    return dict(dates=which, values=values, gap=closest,
                receipt=np.frombuffer(h.digest(), np.uint8))


def shadow(z, seed, j, mode):
    """Induction control on the same screen. An altered action would break equivalence."""
    p = visual(seed, mode)
    b = p.graph.compile()
    raster = np.empty_like(z.packed[j])
    for t in range(0, TICKS, RATE*32):
        end = min(TICKS, t+RATE*32)
        a = b.run(afferents(z.frames, t, end))
        equal(a.spikes(p.bout), z.action[t:end, j], "inert intervention changed body")
        raster[t:end] = a.packed
    sig = audit(p, z.frames, raster)
    check(not sig.support.any(), "leaked support")
    return dict(encoded_spikes=np.frombuffer(zlib.compress(raster, level=1), np.uint8),
                shape=np.asarray(raster.shape), raw=vector(digest(raster)), **anatomy(p))


def field(data, prefix, group):
    for k, v in group.items():
        key = prefix+"_"+k
        check(key not in data and isinstance(v, np.ndarray) and not v.dtype.hasobject,
              "invalid or duplicate array "+key)
        data[key] = v


def metrics(z, m):
    f = z.physical
    speed = np.vstack((z.settling[-1, 12:24], f[:-1, 12:24]))
    impulse = f[:, 32:36]
    dt = m.opt.timestep
    first = np.where(m.jnt_limited)[0]
    end = np.concatenate([np.zeros(1), np.arange(RATE, TICKS, RATE)*.004])
    travel = np.abs(np.diff(f[:, :12], axis=0))
    return dict(exposure=end-dt, delivery=end, query=end+2*dt,
                fmin=z.frames.min((1, 2)), fmax=z.frames.max((1, 2)),
                bright=(z.frames >= 128).sum((1, 2)),
                new=np.count_nonzero(np.diff((z.frames >= 128), axis=0), axis=(1, 2)),
                clip=np.count_nonzero((z.frames == 0) | (z.frames == 255), axis=(1, 2)),
                near=np.abs(z.frames.astype(float)-127.5).min((1, 2)),
                position=np.stack((f[:, :12].min(0), f[:, :12].max(0))),
                joint_contact=((f[:, first] <= m.jnt_range[first, 0]) |
                               (f[:, first] >= m.jnt_range[first, 1])).sum(0),
                angle=travel.sum(0), peak_speed=np.abs(speed).max(0),
                moment=np.abs(impulse).max(0), dose=dt*np.abs(impulse).sum(0),
                limits=(abs(impulse) >= 1).sum(0),
                drive=dt*np.abs(f[:, 28:32]).sum(0),
                work=dt*np.abs(impulse*speed[:, [0, 1, 6, 7]]).sum(0),
                contact=np.array([len(z.contacts), np.count_nonzero(f[:, 36]),
                                  f[:, 37].max(), dt*f[:, 37].sum()]))


def prefix(z, pair):
    return dict(frames=digest(z.frames[:SEGMENT//RATE+1]), physical=digest(z.physical[:2*SEGMENT]),
                spikes=digest(z.packed[:, :SEGMENT]), action=digest(z.action[:SEGMENT]),
                phases=[p.phases for p in pair])


def witness(m, camera, z, pair, trial, case, data, elapsed):
    """Three independent observers. Preserve enough information for bit-exact expansion."""
    wiring = trial.wiring(case)
    already = len(z.frames)*RATE
    check(already == TICKS, "bad horizon")
    data["visible"] = np.empty((len(z.frames), 4), np.int32)
    domain = (Visibility(camera), data["visible"])
    check(physics(z, m, trial.cables, [camera]*len(z.frames), wiring=wiring, sight=domain)
          == digest(z.physical),
          "changed physical digest")
    field(data, "measurement", metrics(z, m))
    data["wiring"] = wiring.astype(np.uint8)
    for point in z.contacts:
        owners = {m.body(m.geom_bodyid[int(g)]).name[:4] for g in point[1:3]}
        check(not {"arm0", "arm1"} <= owners, "arm-to-arm contact")
    if case == "synchronous":
        equal(z.packed[0], z.packed[1], "identical state null")
        equal(z.action[:, 0], z.action[:, 1], "identical movement null")
    if case == "still":
        check(not z.action.any(), "silent brain moved")
    elapsed("physical")
    signals = []
    for j, p in enumerate(pair):
        keep = {}
        sig, state = electrical(z, p, j, save=keep)
        dense = keep.pop("replay"+str(j))
        data["graded"+str(j)] = np.frombuffer(zlib.compress(dense, level=1), np.uint8)
        del dense
        signals.append(sig)
        for k in ("low", "high"):
            state[k] = state[k].tolist()
        data["taps"+str(j)] = vector(state)
        data["votes"+str(j)] = sig.matched.sum(2).astype(np.uint16)
        data["omissions"+str(j)] = sig.omitted.sum(1).astype(np.uint16)
        data["trace"+str(j)] = np.packbits(sig.readout, axis=1, bitorder="little")
        field(data, "brain"+str(j), anatomy(p))
        field(data, "credit"+str(j), _readouts(p, sig, z, j))
        if case == "open":
            for lesion in ("frozen", "no_trace"):
                field(data, lesion+str(j), shadow(z, trial.seeds[j], j, lesion))
    elapsed("electrical")
    grid = diagnostic(z, m, camera, trial.cables)
    field(data, "probes", grid)
    comparison = evidence(signals, z, grid)
    field(data, "observed", comparison)
    if case == "synchronous":
        equal(comparison["gain"][:, :, 0], comparison["gain"][:, :, 1], "asymmetric null")
    elapsed("contrasts")
    interrupted = None
    if case == "cross":
        parts = []
        for j in (0, 1):
            run = acute(pair[j], signals[j], z, j, wiring)
            field(data, "interrupt"+str(j), run)
            parts.append(run["cuts"])
        interrupted = np.concatenate(parts)
        elapsed("acute")
    panel = movements(z, m, camera, trial.cables, wiring, interrupted)
    field(data, "motion", panel)
    data["real"] = scores(z, signals, wiring, panel["real_events"], panel["real_images"])
    if interrupted is not None:
        data["standard"] = scores(z, signals, wiring, panel["standard_events"],
                                  panel["standard_images"], interrupted)
    elapsed("response")


def record(m, camera, trial, case, repeat, pending, data, elapsed):
    pair = tuple(visual(seed, JOBS[case]) for seed in trial.phases(case))
    world = Pair(m, trial.cables)
    try:
        z = live(pair, [camera]*(TICKS//RATE), world, TICKS, wiring=trial.wiring(case),
                 order=(1, 0) if repeat else (0, 1), pending=pending)
    except BaseException:
        pending.update(failure=snapshot(world), warnings=world.data.warning.number.copy(),
                       warning_last=world.data.warning.lastinfo.copy())
        raise
    pending.clear()
    pending.update(vars(z))
    elapsed("life")
    witness(m, camera, z, pair, trial, case, data, elapsed)
    return prefix(z, pair)
