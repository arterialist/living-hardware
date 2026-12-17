"""External measurements of A4 dynamics. This never returns a motor command."""
from dataclasses import dataclass

import numpy as np

from .initiative import BINS, CANDIDATES, DIALS, DRIVE, ETA, N, PAUSE, PERIOD, PERIODS, SLOW


def require(value, message):
    if not value:
        raise ValueError(message)


def equal(x, y, name):
    if not np.array_equal(x, y):
        raise ValueError((name, np.shape(x), np.shape(y),
                          np.argwhere(np.asarray(x) != y)[:5].tolist()))


def shift(x, delay=1):
    result = np.zeros_like(x)
    result[delay:] = x[:-delay]
    return result


def onset(bout):
    return (bout > 0) & (shift(bout) == 0)


def grouped(q, offset, n):
    return (q+offset)[q+offset < n]


def at(raster, indices, cells):
    return raster[indices][:, cells]


def bursts(bout):
    """Onsets, exclusive stops and truncation flags for each active population."""
    starts, ids = np.nonzero(onset(bout))
    nxt = np.zeros_like(bout)
    nxt[:-1] = bout[1:]
    ends, closed = np.nonzero((bout > 0) & (nxt == 0))
    equal(ids, closed, "simultaneous overlapping bouts")
    return starts, ids, ends+1, ends+1 == len(bout)


def ports(p):
    """The ordered subset whose complete state is measured each tick."""
    out = [(p.ready, 0), (p.bout[0], 1), (p.pause, 1), (p.proposal[0], 0)]
    for j in (0, PAUSE*N*BINS):
        out.extend((p.evidence[j], k) for k in range(4))
        out.append((p.forecast[j], 0))
    out.extend([(p.excess[0], BINS), (p.preference[0], 0), p.use[0]])
    return tuple(out)


@dataclass
class Audit:
    ticks: np.ndarray
    readings: np.ndarray
    context: np.ndarray
    following: np.ndarray
    credit: np.ndarray
    forecasts: np.ndarray
    excess: np.ndarray
    gain: np.ndarray
    clamped: np.ndarray
    motor: np.ndarray

    def observed(self, offset):
        """Mask over query origins, inclusive of an event at the last tick."""
        return self.ticks + offset < len(self.motor)

    def trim(self):
        """Expose only events already observed. Arrays are prefixes of ticks.

        following counts only fully observed 24-tick onset windows. For all
        starts including partial windows use bursts on the recorded raster.
        credit means a returning address. clamped measures the later payment.
        gain reports comparator outputs before any return-path intervention.
        """
        for field, offset in (("context", 1), ("following", 32), ("credit", 1),
                              ("forecasts", 4), ("excess", 5), ("gain", 6),
                              ("clamped", 2)):
            setattr(self, field, getattr(self, field)[self.observed(offset)])
        return self


def _prediction(p, expected, q, s, new):
    n = len(expected)
    reg = p.graph.regions
    count = len(q)
    measured = s[q, 8:12]
    context = np.zeros_like(measured) if p.variant == "no_context" else measured
    both = np.eye(2, dtype=np.uint8)[context]
    for cells, value in ((reg["on"], measured), (reg["off"], 1-measured),
                         (p.context, both.reshape(count, 8))):
        ids = grouped(q, 1, n)
        expected[ids, cells.start:cells.stop] = value[:len(ids)]

    # Never assign a commanded duration. Locate the actual rising edges.
    following = np.zeros((count, N+1), np.uint8)
    i, a = np.nonzero(new)
    require(np.all(i >= 10), "onset before the first available forecast")
    np.add.at(following, ((i-10)//PERIOD, a), 1)
    require(not np.any(following.sum(1) > 1), "ambiguous start")
    ids = grouped(q, 34, n)
    expected[ids, p.mark.start:p.mark.stop] = following[:len(ids)]
    assign = following.copy()
    if p.variant == "rotate_credit":
        assign[:, :N] = np.roll(following[:, :N], -1, axis=1)
    bind = (assign[:, :, None, None]*both[:, None]).reshape(count, -1)
    first, second = (13, 13) if p.variant == "early" else (60, 60)
    for name, lag in (("bind", 35), ("carry", 35+first), ("delayed", 35+first+second)):
        ids = grouped(q, lag, n)
        expected[ids, reg[name].start:reg[name].stop] = bind[:len(ids)]
    credit = shift(bind, p.lag//PERIOD)
    if p.variant == "no_echo":
        credit.fill(0)
    reads = np.tile(both.reshape(count, 8), (1, N+1))
    for lag, entry in ((1, credit), (2, reads)):
        ids = grouped(q, lag, n)
        expected[ids, p.address.start:p.address.stop] = entry[:len(ids)]
    active = credit.reshape(count, N+1, N, 2)
    # Integer steps of 1/128. Each threshold q has numerator 2j+1 over 16.
    nums = 2*np.arange(BINS)+1
    w = np.broadcast_to(64+8-nums, (N+1, N, 2, BINS)).copy()
    forecasts = np.zeros((count, N+1, N, BINS), np.uint8)
    clamp = np.zeros((count, 2), dtype=int)
    sampled = np.zeros((count, 2, 2), dtype=int)
    for i in range(count):
        if p.variant != "frozen" and active[i].any():
            delta = (16*measured[i, :, None].astype(int)-nums)
            w += active[i, :, :, :, None]*delta[None, :, None, :]
            clamp[i] = (np.count_nonzero(w < 0), np.count_nonzero(w > 128))
            np.clip(w, 0, 128, out=w)
        forecasts[i] = (w[:, range(N), context[i], :] >= 64)
        sampled[i] = w[[0, PAUSE], 0, :, 0]
    teacher = np.tile(np.repeat(measured, BINS, axis=1), (1, N+1))
    for cells, lag, values in ((p.evidence, 2, teacher), (p.evidence, 3, forecasts),
                               (p.forecast, 4, forecasts)):
        ids = grouped(q, lag, n)
        expected[ids, cells.start:cells.stop] = values.reshape(count, -1)[:len(ids)]
    counts = forecasts.sum(-1, dtype=int)
    baseline = counts[:, PAUSE]
    if p.variant == "fixed_pause":
        baseline = np.full_like(baseline, BINS//2)
    elif p.variant == "rotate_pause":
        baseline = np.roll(baseline, -1, axis=1)
    diff = np.maximum(0, counts[:, :N]-baseline[:, None])
    ids = grouped(q, 5, n)
    expected[ids, p.excess.start:p.excess.stop] = (
        diff[..., None] > np.arange(BINS)).reshape(count, -1)[:len(ids)]
    levels = diff.sum(-1)[:, :, None] >= np.array([3, 6])
    ids = grouped(q, 6, n)
    expected[ids, p.preference.start:p.preference.stop] = levels.reshape(count, -1)[:len(ids)]
    result = Audit(q, measured, context, following, active, counts, diff, levels.sum(-1),
                   clamp, expected[:, p.motor.start:p.motor.stop])
    return result, sampled


def _motor(p, expected, s, bout, decision, state):
    """Test the next spike from independently verified previous spikes."""
    n = len(s)
    g = p.graph
    t = np.arange(n)
    expected[:, g.regions["tonic"].start] = t >= 7
    drive = np.zeros((n, N+1))
    for a in CANDIDATES:
        pace = g.regions[f"pace{a}"]
        for j, period in enumerate(PERIODS):
            expected[1+p.phases[a][j]::period, pace[j]] = 1
        if p.variant != "no_initiative":
            drive[:, a] = shift(expected[:, pace.start:pace.stop]) @ DRIVE
    drive[:, PAUSE] += .5*(t >= 8)
    if p.variant != "no_return":
        gain = state.gain
        if p.variant == "rotate_movement":
            gain = np.roll(gain, 1, axis=1)
        drive[8:, :N] += np.repeat(gain, PERIOD, axis=0)[:max(0, n-8)]*29/64
    proposal = drive >= 2.5
    expected[:, p.proposal.start:p.proposal.stop] = proposal
    old = shift(bout)
    require(not np.any(bout.sum(1) > 1), "opposing or diagonal command")
    # Reproduce M0 independently. One tick before delivery, the spike train
    # alone determines the history. The pooled variable includes active pause.
    prior = np.column_stack([old, old.sum(1)])
    z = np.zeros(prior.shape, dtype=np.float64)
    for j in range(6):
        value = 0.
        for i, x in enumerate(prior[:, j].tolist()):
            value = SLOW*value+(1-SLOW)*x
            z[i, j] = value
    blocking = shift(s[:, :8].any(1) | s[:, 12].astype(bool))
    if p.variant == "no_somatic":
        blocking.fill(False)
    ready = (t >= 8) & (z[:, -1] <= 9/32) & (~blocking)
    expected[:, p.ready] = ready
    unique = proposal.sum(1) == 1
    permitted = ready & unique & ~decision.any(1) & ~bout.any(1)
    accepted = shift(proposal & permitted[:, None])
    expected[:, p.accepted.start:p.accepted.stop] = accepted
    threshold = .5 if p.variant == "no_fatigue" else .5+z[:, :-1]
    fired = (shift(accepted)*.875+old*(17/16)) >= threshold
    expected[:, p.bout.start:p.bout.stop] = fired
    equal(onset(bout), shift(accepted), "accepted but failed to start")
    return z, drive


def _dynamics(p, spikes, trace, z):
    """Check all 12 recorded fields at 17 selected ports, including dormant ticks.

    Current sums are dyadic. The two sampled evidence comparators each have
    all four afferent ports recorded. Their post-update weights are separately
    tested against the integer ledger. No trace estimate enters the brain.
    """
    probes = ports(p)
    cells = [i for i, _ in probes]
    n = len(spikes)
    times = np.arange(n)[:, None]
    fired = spikes[:, cells]
    last = np.maximum.accumulate(np.where(fired, times, -1_000_000), axis=0)
    equal(trace[..., 2], last, "last spike")
    rate = trace[..., 3]
    equal(rate, shift(.875*rate+.125*fired), "rate history")
    high = np.array([max(2, len(p.graph.inputs[i])) for i in cells])
    equal(trace[..., 5], high-(high-2)*rate, "exact learning window")
    by_cell = {p.ready: -1, p.bout[0]: 0, p.pause: PAUSE}
    for i in dict.fromkeys(cells):
        cell = p.graph.cells[i]
        indices = [j for j, dst in enumerate(cells) if dst == i]
        require(cell.tau == cell.refractory == 1 and cell.teaching_drop == 0.,
                "outside observer domain")
        charge = np.zeros(n)
        modulators = np.zeros((n, 2))
        for port, contact in enumerate(p.graph.inputs[i]):
            arriving = shift(spikes[:, contact.src])
            weight = contact.weight
            if cell.eta:
                slot = probes.index((i, port))
                weight = np.r_[weight, trace[:-1, slot, 8]]
            effect = arriving * contact.release * (weight + contact.fixed)
            charge += shift(effect, contact.delay) if contact.delay else effect
            if any(contact.mod):
                modulators += arriving[:, None] * contact.mod
        if i in by_cell:
            require(cell.gamma == (SLOW, 0.), "fatigue coefficient")
            modulators[:, 0] = z[:, by_cell[i]]
        else:
            require(cell.gamma == (0., 0.), "unexpected modulation memory")
        threshold = cell.threshold + cell.threshold_rise*modulators[:, 0]
        for k in indices:
            equal(trace[:, k, 0], charge*(1-fired[:, k]), "post-reset voltage")
            equal(trace[:, k, 4], threshold, "firing threshold")
            equal(trace[:, k, 6:8], modulators, "modulator time course")
            equal(trace[:, k, 11], charge, "delivered current")


def _graded(p, trace, spikes, a, sampled, z, drive):
    n = len(spikes)
    probes = ports(p)
    require(trace.shape == (n, len(probes), 12) and np.isfinite(trace).all(), "trace domain")
    g = p.graph
    cells = [i for i, _ in probes]
    equal(trace[..., 1], spikes[:, cells], "observer order")
    _dynamics(p, spikes, trace, z)
    for k, (i, slot) in enumerate(probes):
        edge = g.inputs[i][slot]
        release = shift(spikes[:, edge.src])*edge.release
        equal(trace[:, k, 9], release, "presynaptic event")
        before = np.concatenate(([edge.weight], trace[:-1, k, 8]))
        equal(trace[:, k, 10], release*(before+edge.fixed), "local potential")
        if not g.cells[i].eta:
            require(np.all(trace[:, k, 8] == edge.weight), "unexpected plasticity")
    equal(trace[:, :3, 6], z[:, [-1, 0, PAUSE]], "fatigue")
    equal(trace[:, 3, 11], drive[:, 0], "actual proposal input")
    for k, candidate in ((4, 0), (9, PAUSE)):
        first = trace[:, k:k+4]
        require((first[:, 2, 8] == 1.).all() and (first[:, 3, 8] == 0.).all(), "teacher drift")
        times = grouped(a.ticks, 2, n)
        row = (candidate == PAUSE)*1
        expected = np.full((n, 2), 71/128)
        prior = (np.arange(n)-3)//PERIOD
        expected[3:] = sampled[prior[3:], row]/128
        equal(first[:, :2, 8], expected, "local evidence history")
        equal(first[times, 0, 6], a.credit[:len(times), candidate, 0].sum(-1), "selected M0")
        target = a.readings[:len(times), 0]
        equal(first[times, 0, 7], np.where(target, 15/16, 1/16), "opponent M1")
        equal((times-first[times, 0, 2]) <= first[times, 0, 5], target, "learning direction")
        equal(first[:, 0, 11], first[:, :, 10].sum(-1), "physical sum")
        visits = grouped(a.ticks, 3, n)
        require(np.all(first[visits, 0, 6] == 1.) and np.all(first[visits, 0, 7] == 0.),
                "neutral read")
        require(np.all((first[:, 0, 5] >= 2.) & (first[:, 0, 5] <= 4.)), "learning window")
    when = grouped(a.ticks, 6, n)
    equal(trace[when, 15, 11], a.excess[:len(when), 0].sum(1), "selected comparison drive")


def audit(p, x, packed, trace=None):
    """Check initial state, every tick and all cells from the supplied sensory tape."""
    g = p.graph
    n = len(x)
    require(x.shape == (n, 14) and n > 32 and np.isfinite(x).all() and
            x.min() >= 0 and x.max() < 1000, "current domain")
    equal(x[:, -1], np.arange(n) == 0, "birth pulse")
    require(packed.shape == (n, (len(g.cells)+7)//8), "incomplete neural tape")
    actual = np.unpackbits(packed, axis=1, count=len(g.cells), bitorder="little")
    expected = np.zeros_like(actual)
    thresholds = np.array([4.0625]*4+[25.0625]*4+[9.8125]*4+[1.9375, .5])
    s = (x >= thresholds).astype(np.uint8)
    expected[:, :14] = s
    q = np.arange(1, n, PERIOD)
    expected[q, p.pulse] = 1
    bout = actual[:, p.bout.start:p.bout.stop]
    decision = actual[:, p.accepted.start:p.accepted.stop]
    new = onset(bout)
    expected[:, p.onset.start:p.onset.stop] = shift(new)
    a, sampled = _prediction(p, expected, q, s, new)
    z, drive = _motor(p, expected, s, bout, decision, a)
    equal(np.packbits(expected, axis=1, bitorder="little"), packed, "complete A4 neural raster")
    if trace is not None:
        _graded(p, trace, actual, a, sampled, z, drive)
    return a.trim()
