"""Offline audit of the A5 graph. The agent never reads this observer."""
from dataclasses import dataclass

import numpy as np

from .initiative import BINS, CANDIDATES, DIALS, DRIVE, N, PAUSE, PERIOD, PERIODS, SLOW
from .initiative_audit import equal, grouped, onset, require, shift
from .revisit import RECOVERY


def ports(p):
    """Selected physical contacts, including all inputs of two plastic comparators."""
    out = [(p.ready, 0), (p.bout[0], 1), (p.pause, 1), p.return_ports[0],
           p.recovery_ports[0], (p.recovered[0], 1), (p.recovered[PAUSE], 1)]
    for j in (0, PAUSE*N*BINS+7):
        out.extend([(p.evidence[j], 0), (p.evidence[j], 1),
                    (p.forecast[j], 0), p.feedback_ports[j]])
    out.extend([p.pause_ports[0], (p.preference[0], 1)])
    return tuple(out)


@dataclass
class Audit:
    ticks: np.ndarray
    readings: np.ndarray
    following: np.ndarray
    paid: np.ndarray
    estimates: np.ndarray
    forecasts: np.ndarray
    excess: np.ndarray
    gain: np.ndarray
    recovered: np.ndarray
    motor: np.ndarray
    eligibility: np.ndarray
    pacer: np.ndarray
    drive: np.ndarray
    instructor_clips: np.ndarray

    def observed(self, offset):
        return self.ticks+offset < len(self.motor)

    def trim(self):
        # Recovered is measured only on observed +6 ticks. Keep that prefix.
        require(len(self.recovered) == int(self.observed(6).sum()), "recovery horizon")
        for name, lag in (("following", 32), ("paid", 2), ("estimates", 2),
                          ("forecasts", 4), ("excess", 5), ("gain", 6),
                          ("instructor_clips", 2)):
            setattr(self, name, getattr(self, name)[self.observed(lag)])
        return self


def _at(expected, q, lag, ids, data):
    t = grouped(q, lag, len(expected))
    expected[t, ids.start:ids.stop] = data.reshape(len(q), -1)[:len(t)]


def _signals(p, q, s, new, expected):
    g = p.graph
    m = len(q)
    y = s[q, 8:12]
    _at(expected, q, 1, p.teacher, y)
    following = np.zeros((m, N+1), np.uint8)
    t, a = np.nonzero(new)
    require((t >= 10).all(), "earliest legal start")
    np.add.at(following, ((t-10)//PERIOD, a), 1)
    require((following.sum(1) <= 1).all(), "multiple onsets per inquiry")
    _at(expected, q, 34, p.mark, following)
    assign = following.copy()
    if p.variant == "rotate_credit":
        assign[:, :N] = np.roll(assign[:, :N], -1, axis=1)
    for name, dt in (("carry", 94), ("delayed", 154)):
        _at(expected, q, dt, g.regions[name], assign)
    paid = shift(assign, 7)
    for dt in (1, 2):
        _at(expected, q, dt, p.address, paid)
    eta = p.eta
    # Independently reconstruct both activations with the reference arithmetic
    # order. Also check closed form at each receipt to detect numerical drift.
    w = np.full((N+1, N), (1-eta)/2)
    v = np.full_like(w, .5)
    analytical = v.copy()
    thresholds = (np.arange(BINS)+.5)/BINS
    held = np.broadcast_to(thresholds <= .5, (*w.shape, BINS)).copy()
    issued = np.empty((m, *held.shape), np.uint8)
    estimates = np.empty((m, *w.shape))
    writes = np.zeros_like(issued)
    reads = np.zeros_like(issued)
    teacher_clips = np.zeros((m, 2), int)
    sampled = np.empty((m, 2, 2))
    picked = [0, PAUSE]
    for i in range(m):
        active = paid[i].astype(bool)
        measured = y[i]
        writes[i] = (active[:, None]*w+measured)[..., None] >= thresholds
        if active.any():
            u = w[active]
            raw = u+eta*((2-eta)*measured-u)
            require(np.all((0 <= raw) & (raw <= 1)), "address bound on payment")
            v[active] = raw
            w[active] = raw
            analytical[active] = (1-eta)**2*analytical[active]+eta*(2-eta)*measured
        if eta:
            paid_count = int(active.sum())
            teacher_clips[i] = int(measured.sum())*BINS*np.array([paid_count, N+1-paid_count])
        estimates[i] = v
        sampled[i, 0] = w[picked, 0]
        reads[i, active] = v[active, :, None] >= thresholds
        if p.variant == "no_hold" and i:
            held.fill(False)
        held[active] = reads[i, active]
        issued[i] = held
        if active.any():
            w[active] -= eta*w[active]
        require(np.max(np.abs(v-analytical)) < 1e-13, "doublet drift")
        sampled[i, 1] = w[picked, 0]
    _at(expected, q, 2, p.evidence, writes)
    _at(expected, q, 3, p.evidence, reads)
    _at(expected, q, 4, p.forecast, issued)
    counts = issued.sum(3, dtype=int)
    baseline = counts[:, PAUSE]
    if p.variant == "rotate_pause":
        baseline = np.roll(baseline, -1, axis=1)
    if p.variant == "no_pause":
        baseline = np.zeros_like(baseline)
    excess = np.maximum(0, counts[:, :N]-baseline[:, None])
    _at(expected, q, 5, p.relative, excess[..., None] > np.arange(BINS))
    total = excess.sum(2) if p.variant == "sum" else excess.max(2)
    levels = total[..., None] >= np.array([2, 5])
    if p.variant == "constant":
        levels[:] = [True, False]
    _at(expected, q, 6, p.preference, levels)
    return (y, following, paid, estimates, counts, excess,
            levels.sum(-1)), sampled, teacher_clips


def _ema(inputs, gamma, scale):
    out = np.empty_like(inputs, dtype=np.float64)
    for j in range(inputs.shape[1]):
        z = 0.
        for i, spike in enumerate(inputs[:, j].tolist()):
            z = gamma*z+scale*spike
            out[i, j] = z
    return out


def _movement(p, q, s, bout, decision, expected, gain):
    n = len(s)
    t = np.arange(n)
    g = p.graph
    expected[:, g.regions["tonic"].start] = t >= 7
    pacer = np.zeros((n, N+1))
    for a in CANDIDATES:
        pace = g.regions[f"pace{a}"]
        for j, period in enumerate(PERIODS):
            expected[1+p.phases[a][j]::period, pace[j]] = 1
        if p.variant != "no_initiative":
            pacer[:, a] = shift(expected[:, pace.start:pace.stop]) @ DRIVE
    # Drive from each complete report reaches a proposal on P+7..P+30.
    recent = _ema(shift(onset(bout), 2), RECOVERY, 1.)
    recovered = recent[grouped(q, 6, n)] <= .5
    expected[grouped(q, 6, n), p.recovered.start:p.recovered.stop] = recovered
    base = np.zeros((len(recovered), N+1))
    base[:, PAUSE] = .5
    if p.variant in ("common_recovery", "slow_common_recovery"):
        base += recovered.sum(1)[:, None]*(4/64)
    elif p.variant != "no_recovery":
        base += recovered*(20/64)
    exc = gain[:len(base)]
    if p.variant == "rotate_movement":
        exc = np.roll(exc, 1, axis=1)
    if p.variant == "common_return":
        base[:, :N] += exc.sum(1)[:, None]*(29/256)
    elif p.variant != "no_return":
        base[:, :N] += exc*(29/64)
    drive = pacer.copy()
    drive[8:] += np.repeat(base, PERIOD, axis=0)[:n-8]
    proposal = drive >= 2.5
    expected[:, p.proposal.start:p.proposal.stop] = proposal
    old = shift(bout)
    require((bout.sum(1) <= 1).all(), "simultaneous trains")
    z = _ema(np.column_stack((old, old.sum(1))), SLOW, 1-SLOW)
    sensed = s[:, :8].any(1) | s[:, 12].astype(bool)
    ready = (t >= 8) & (z[:, -1] <= 9/32) & ~shift(sensed)
    expected[:, p.ready] = ready
    eligible = ready & ~decision.any(1) & ~bout.any(1)
    accepted = shift(proposal & (eligible & (proposal.sum(1) == 1))[:, None])
    expected[:, p.accepted.start:p.accepted.stop] = accepted
    fired = shift(accepted)*.875+old*(17/16) >= .5+z[:, :-1]
    expected[:, p.bout.start:p.bout.stop] = fired
    equal(onset(bout), shift(accepted), "lost or unexpected movement")
    return z, recent, recovered, pacer, drive, eligible


def _graded(p, actual, trace, sampled, fatigue, recent, drive):
    probes = ports(p)
    n = len(actual)
    require(trace.shape == (n, len(probes), 12) and np.isfinite(trace).all(), "trace domain")
    cells = [i for i, _ in probes]
    fired = actual[:, cells]
    equal(trace[..., 1], fired, "measured output")
    times = np.arange(n)[:, None]
    last = np.maximum.accumulate(np.where(fired, times, -1_000_000), axis=0)
    equal(trace[..., 2], last, "last spike")
    rate = trace[..., 3]
    equal(rate, shift(.875*rate+.125*fired), "pre-spike rate")
    g = p.graph
    upper = np.array([max(2, len(g.inputs[i])) for i in cells])
    equal(trace[..., 5], upper-(upper-2)*rate, "learning window")
    for k, (i, slot) in enumerate(probes):
        edge = g.inputs[i][slot]
        release = shift(actual[:, edge.src])*edge.release
        equal(trace[:, k, 9], release, "release")
        pre = np.r_[edge.weight, trace[:-1, k, 8]]
        equal(trace[:, k, 10], release*(pre+edge.fixed), "potential")
        if i in p.evidence and slot == 0:
            j = 0 if i == p.evidence[0] else 1
            v = np.full(n, (1-p.eta)/2)
            for phase in (0, 1):
                dest = np.arange(3+phase, n, PERIOD)
                v[dest] = sampled[:len(dest), phase, j]
            # Addresses hold the post-read value between the two-activation pairs.
            after = np.arange(4, n, PERIOD)
            for delay in range(1, PERIOD-1):
                dst = after[after+delay < n]+delay
                v[dst] = sampled[:len(dst), 1, j]
            equal(trace[:, k, 8], v, "pre/post address")
        else:
            require((trace[:, k, 8] == edge.weight).all(), "static or instructor drift")

    for i in dict.fromkeys(cells):
        idx = [j for j, cell in enumerate(cells) if cell == i]
        cell = g.cells[i]
        require(cell.tau == cell.refractory == 1 and not cell.teaching_drop,
                "outside graded observer domain")
        m = np.zeros((n, 2))
        charge = np.zeros(n)
        if i in p.proposal:
            charge[:] = drive[:, i-p.proposal.start]
        else:
            for slot, edge in enumerate(g.inputs[i]):
                arriving = shift(actual[:, edge.src])
                if any(edge.mod):
                    m += arriving[:, None]*edge.mod
                weight = edge.weight
                if i in p.evidence:
                    weight = np.r_[weight, trace[:-1, probes.index((i, slot)), 8]]
                effect = arriving*edge.release*(weight+edge.fixed)
                charge += shift(effect, edge.delay) if edge.delay else effect
        if i == p.ready or i in p.bout:
            m[:, 0] = fatigue[:, -1 if i == p.ready else i-p.bout.start]
        elif i in p.recovered:
            m[:, 0] = recent[:, i-p.recovered.start]
        else:
            require(cell.gamma == (0., 0.), "unexpected modulation memory")
        r = cell.threshold+cell.threshold_rise*m[:, 0]
        for k in idx:
            equal(trace[:, k, 0], charge*(1-fired[:, k]), "reset voltage")
            equal(trace[:, k, 4], r, "threshold")
            equal(trace[:, k, 6:8], m, "delivered modulation")
            equal(trace[:, k, 11], charge, "soma drive")


def audit(p, x, packed, trace=None):
    """Rebuild the circuit in terms of event timing and local recurrences."""
    n = len(x)
    require(n > 32 and x.shape == (n, 14) and x.dtype == np.float32 and
            np.isfinite(x).all() and
            x.min() >= 0 and x.max() < 1000, "sensory domain")
    equal(x[:, -1], np.arange(n) == 0, "birth")
    size = len(p.graph.cells)
    require(packed.shape == (n, (size+7)//8), "raster shape")
    actual = np.unpackbits(packed, axis=1, count=size, bitorder="little")
    expected = np.zeros_like(actual)
    s = (x >= np.array([4.0625]*4+[25.0625]*4+[9.8125]*4+[1.9375, .5])).astype(np.uint8)
    expected[:, :14] = s
    q = np.arange(1, n, PERIOD)
    expected[q, p.pulse] = 1
    bout = actual[:, p.bout.start:p.bout.stop]
    decision = actual[:, p.accepted.start:p.accepted.stop]
    new = onset(bout)
    expected[:, p.onset.start:p.onset.stop] = shift(new)
    signals, sampled, teacher_clips = _signals(p, q, s, new, expected)
    z, recent, regained, pace, drive, eligible = _movement(
        p, q, s, bout, decision, expected, signals[-1])
    equal(np.packbits(expected, axis=1, bitorder="little"), packed, "all A5 spikes")
    if trace is not None:
        _graded(p, actual, trace, sampled, z, recent, drive)
    return Audit(q, *signals, regained, bout[:, :N], eligible, pace, drive, teacher_clips).trim()
