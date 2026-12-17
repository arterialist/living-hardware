"""Offline electrical checks on A6. Scripts evaluate only completed lives."""
from dataclasses import dataclass

import numpy as np

from .initiative import CANDIDATES, DRIVE, PERIOD, PERIODS, SLOW as MOTOR_DECAY
from .initiative_audit import equal, onset, shift, require
from .mirror import (ASSERT, BANKS, BINS, EFFECTS, INPUTS, PAUSE, SCALE, SLOW, THRESHOLD)
from .revisit_audit import _at, _ema


def ports(p):
    return ((p.ready, 0), (p.bout[0], 1), (p.pause, 1), (p.preference[0], 1),
            (p.evidence[0], 0), (p.evidence[-1], 0),
            (p.estimates[0], 0), (p.estimates[-1], 0),
            p.trust_ports[0], p.effect_ports[0], p.intention_ports[0],
            p.return_ports[0], (p.address[0], 0), (p.teacher[0], 0))


@dataclass
class Signals:
    ticks: np.ndarray
    effects: np.ndarray
    starts: np.ndarray
    y: np.ndarray
    choices: np.ndarray
    preference: np.ndarray
    claims: np.ndarray
    reliability: np.ndarray
    previous: np.ndarray
    forecast: np.ndarray
    return_path: np.ndarray
    eligible: np.ndarray
    pacers: np.ndarray
    drive: np.ndarray


def _read(expected, q, start, cells, reports, mask, values, eta):
    """Check physical doublets and independent bounded value estimates."""
    n, size = mask.shape
    w = np.full(size, .5*(1-eta))
    v = np.full(size, .5)
    threshold = (np.arange(BINS)+.5)/BINS
    hold = np.broadcast_to(.5 >= threshold, (size, BINS)).copy()
    writes = np.zeros((n, size, BINS), bool)
    reads, issued = np.zeros_like(writes), np.zeros_like(writes)
    samples = np.empty((n, 2, 2))
    for i in range(n):
        active, y = mask[i], values[i]
        writes[i] = (w*active+y.astype(float))[:, None] >= threshold
        u = w[active]
        w[active] = u+eta*((2-eta)*y[active]-u)
        samples[i, 0] = w[[0, -1]]
        v[active] = (1-eta)**2*v[active]+eta*(2-eta)*y[active]
        require(np.max(np.abs(w[active]-v[active]), initial=0.) < 2e-14, "doublet update")
        reads[i, active] = w[active, None] >= threshold
        hold[active] = reads[i, active]
        issued[i] = hold
        w[active] -= eta*w[active]
        samples[i, 1] = w[[0, -1]]
    for lag, block in ((start, writes), (start+1, reads)):
        _at(expected, q, lag, cells, block)
    _at(expected, q, start+2, reports, issued)
    return issued, samples


def _predictions(p, ref, q, y, following):
    lag = 9 if p.variant == "delayed" else 7
    regions = p.graph.regions
    for name, dt in (("first", 94), ("second", 154), ("later", 202)):
        if dt == 202 and lag == 7:
            continue
        _at(ref, q, dt, regions["collateral."+name], following)
    paid = shift(following, lag)
    if p.variant == "swap_credit":
        paid[:, :PAUSE] = np.roll(paid[:, :PAUSE], -1, axis=1)
    for dt in (1, 2):
        _at(ref, q, dt, p.address, paid)
    active = np.repeat(paid, INPUTS, axis=1).astype(bool)
    teachers = np.tile(y, (1, PAUSE+1))
    gain = 0. if p.variant == "frozen" else .25
    forecast, payments = _read(ref, q, 2, p.evidence, p.forecasts, active, teachers, gain)
    asserted = np.repeat(following, INPUTS, axis=1) & forecast[:, :, ASSERT]
    if p.variant in ("first_only", "second_only", "first_swapped", "second_swapped"):
        keep = int(p.variant.startswith("second"))
        asserted[:, (np.arange(asserted.shape[1])//INPUTS)//2 != keep] = 0
    _at(ref, q, 35, p.claim, asserted)
    for name, dt in (("first", 95), ("second", 155), ("later", 203)):
        if dt == 203 and lag == 7:
            continue
        _at(ref, q, dt, regions["prediction."+name], asserted)
    receipt = shift(asserted, lag).reshape(-1, PAUSE+1, INPUTS).any(1)
    _at(ref, q, 1, p.arrived, receipt)
    hit, miss = receipt & y, receipt & ~y
    _at(ref, q, 2, p.hits, hit)
    _at(ref, q, 2, p.misses, miss)
    good, bad = [v.reshape(-1, BANKS, EFFECTS).sum(2) for v in (hit, miss)]
    use, positive = (good+bad > 0), (good > bad)
    _at(ref, q, 3, p.admit, use)
    _at(ref, q, 3, p.positive, positive)
    _at(ref, q, 4, regions["reliability.teacher"], positive)
    for dt in (4, 5):
        _at(ref, q, dt, regions["reliability.address"], use)
    gain = 0. if p.variant == "frozen" else .125
    trust, evidence = _read(ref, q, 5, p.estimates, p.reliability, use, positive, gain)
    return forecast.reshape(len(q), PAUSE+1, INPUTS, BINS), trust, asserted, payments, evidence


def _rhythm(p, expected, phases, key):
    drive = np.zeros((len(expected), len(phases)))
    for i in range(len(phases)):
        ids = p.graph.regions[f"{key}{i}"]
        for j, period in enumerate(PERIODS):
            expected[1+phases[i][j]::period, ids[j]] = 1
        drive[:, i] = shift(expected[:, ids.start:ids.stop]) @ DRIVE
    return drive


def _intent(p, ref, raster):
    r = p.graph.regions
    current = raster[:, p.preference]
    prev = raster[:, r["desire.start"]]
    require((current.sum(1) <= 1).all(), "overlapping intent")
    sp = _rhythm(p, ref, p.initial, "desire.pace") >= 2.5
    ref[:, r["desire.spark"]] = sp
    free = (sp.sum(1) == 1) & ~current.any(1) & ~prev.any(1)
    begin = shift(sp & free[:, None])
    ref[:, r["desire.start"]] = begin
    old = shift(current)
    adaptation = _ema(old, SLOW, 1-SLOW)
    self_drive = .75 if p.variant == "brief" else 1.25
    ref[:, p.preference] = shift(begin)*.875 + old*self_drive >= .5+adaptation
    return adaptation


def _path(p, ref, q, interest, forecasts, reliability):
    licensing = shift(reliability[:, :, ASSERT])
    if p.variant == "no_reliability":
        licensing[:] = True
    if p.variant == "swap_reliability" or p.variant.endswith("_swapped"):
        licensing = licensing[:, ::-1]
    goals = interest.copy()
    if p.variant == "swap_preference":
        goals = goals[:, np.arange(EFFECTS) ^ 1]
    reports = forecasts[:, :PAUSE, :, ASSERT]
    if p.variant == "swap_forecast":
        reports = reports[:, :, np.arange(INPUTS) ^ 1]
    match = (reports & np.repeat(licensing, EFFECTS, axis=1)[:, None, :]
             & np.tile(goals, (1, BANKS))[:, None, :])
    support = match.any(2)
    _at(ref, q, 5, p.match, match)
    _at(ref, q, 6, p.support, support)
    return support


def _motor(p, ref, raster, support, bouts):
    n, t = len(ref), np.arange(len(ref))
    ref[:, p.graph.regions["tonic"].start] = t >= 7
    pace = _rhythm(p, ref, p.phases, "pace")
    if p.variant == "no_initiative":
        pace[:] = 0.
    gain = 1.5*support
    if p.variant == "no_return":
        gain[:] = 0.
    if p.variant == "common_return":
        gain[:] = gain.mean(1)[:, None]
    if p.variant == "swap_muscles":
        gain = gain[:, np.arange(PAUSE) ^ 1]
    drive = pace.copy()
    drive[8:, :PAUSE] += np.repeat(gain, PERIOD, axis=0)[:max(n-8, 0)]
    drive[8:, PAUSE] += .5
    proposals = drive >= 2.5
    ref[:, p.proposal] = proposals
    prev = shift(bouts)
    z = _ema(np.column_stack((prev, prev.sum(1))), MOTOR_DECAY, 1-MOTOR_DECAY)
    ready = (t >= 8) & (z[:, -1] <= 9/32)
    ref[:, p.ready] = ready
    eligible = ready & ~raster[:, p.accepted].any(1) & ~bouts.any(1)
    accept = shift(proposals & (eligible & (proposals.sum(1) == 1))[:, None])
    ref[:, p.accepted] = accept
    ref[:, p.bout] = shift(accept)*.875 + prev*(17/16) >= .5 + z[:, :-1]
    equal(onset(bouts), shift(accept), "initiation")
    return eligible, pace, drive, z


def _graded(p, actual, trace, payments, evidence, fatigue, adaptation, drive):
    taps, n = ports(p), len(actual)
    require(trace.shape == (n, len(taps), 12) and np.isfinite(trace).all(), "state domain")
    cells = [i for i, _ in taps]
    fired = actual[:, cells].astype(np.uint8)
    equal(trace[..., 1], fired, "measured spikes")
    times = np.arange(n)[:, None]
    last = np.maximum.accumulate(np.where(fired, times, -1_000_000), axis=0)
    equal(trace[..., 2], last, "last spike")
    rate = trace[..., 3]
    equal(rate, shift(.875*rate+.125*fired), "pre-spike rate")
    g = p.graph
    upper = np.array([max(2, len(g.inputs[i])) for i in cells])
    equal(trace[..., 5], upper-(upper-2)*rate, "learning window")
    for k, (i, slot) in enumerate(taps):
        edge = g.inputs[i][slot]
        release = shift(actual[:, edge.src])*edge.release
        equal(trace[:, k, 9], release, "release")
        pre = np.r_[edge.weight, trace[:-1, k, 8]]
        equal(trace[:, k, 10], release*(pre+edge.fixed), "potential")
        if i in p.evidence or i in p.estimates:
            first, samples, ids = ((3, payments, p.evidence) if i in p.evidence else
                                   (6, evidence, p.estimates))
            rows = np.arange(n)-first
            pos = rows[rows >= 0]
            v = np.full(n, edge.weight)
            v[first:] = samples[pos//PERIOD, (pos % PERIOD > 0).astype(int), int(i == ids[-1])]
            equal(trace[:, k, 8], v, "pre/post address")
        else:
            require((trace[:, k, 8] == edge.weight).all(), "drift on fixed contact")

        charge = np.zeros(n)
        mods = np.zeros((n, 2))
        if i in p.proposal:
            charge[:] = drive[:, i-p.proposal.start]
        else:
            for j, e in enumerate(g.inputs[i]):
                current = shift(actual[:, e.src])
                mods += current[:, None]*e.mod
                # The other port at a plastic cell is the unit instructor,
                # initialized at its upper bound and forced on delivery.
                effect = current*e.release*((pre if slot == j else e.weight)+e.fixed)
                charge += shift(effect, e.delay) if e.delay else effect
        if i == p.ready or i in p.bout:
            mods[:, 0] = fatigue[:, -1 if i == p.ready else i-p.bout.start]
        elif i in p.preference:
            mods[:, 0] = adaptation[:, i-p.preference.start]
        else:
            require(g.cells[i].gamma == (0., 0.), "modulation memory")
        equal(trace[:, k, 0], charge*(1-fired[:, k]), "reset voltage")
        equal(trace[:, k, 4], g.cells[i].threshold+g.cells[i].threshold_rise*mods[:, 0], "threshold")
        equal(trace[:, k, 6:8], mods, "delivered modulation")
        equal(trace[:, k, 11], charge, "soma drive")


def audit(p, x, packed, trace=None):
    """Check every spike of an uncut life. Never condition an intact action."""
    n = len(x)
    require(n > 36 and x.shape == (n, INPUTS+1) and x.dtype == np.float32 and
            np.isfinite(x).all() and x.min() >= 0 and x.max() < 1000, "bad input")
    equal(x[:, -1], np.arange(n) == 0, "birth")
    size = len(p.graph.cells)
    require(packed.shape == (n, (size+7)//8) and packed.dtype == np.uint8 and
            (size % 8 == 0 or (packed[:, -1] < 1 << (size % 8)).all()), "invalid raster")
    spikes = np.unpackbits(packed, axis=1, bitorder="little", count=len(p.graph.cells))
    require(spikes.shape[0] == n, "raster length")
    ref = np.zeros_like(spikes)
    ref[:, p.sensors] = x[:, :-1] >= THRESHOLD*SCALE
    ref[0, p.graph.regions["birth"].start] = 1
    q = np.arange(1, n, PERIOD)
    ref[q, p.pulse] = 1
    y = ref[q, :INPUTS].astype(bool)
    _at(ref, q, 1, p.teacher, y)
    bout = spikes[:, p.bout]
    require((bout.sum(1) <= 1).all(), "competing actuators")
    new = onset(bout)
    ref[:, p.onset] = shift(new)
    following = np.zeros((len(q), len(CANDIDATES)), dtype=np.uint8)
    ticks, choices = np.nonzero(new)
    require((ticks >= 10).all() and (np.diff(ticks) >= 308).all(), "overlapping movements")
    np.add.at(following, ((ticks-10)//PERIOD, choices), 1)
    require((following.sum(1) <= 1).all(), "multiple starts")
    _at(ref, q, 34, p.mark, following)
    forecast, trust, asserted, paid, strength = _predictions(p, ref, q, y, following)
    adapt = _intent(p, ref, spikes)
    goals = np.zeros((len(q), EFFECTS), dtype=bool)
    picked = q[q+4 < n]+4
    goals[:len(picked)] = ref[picked, p.preference.start:p.preference.stop]
    support = _path(p, ref, q, goals, forecast, trust)
    eligible, pace, drive, z = _motor(p, ref, spikes, support, bout)
    equal(spikes, ref, "reconstructed mirror graph")
    if trace is not None:
        _graded(p, spikes, trace, paid, strength, z, adapt, drive)
    # Only completed queries have a measured forecast, direction and
    # eligibility window. Keep all electrical data separately.
    look = (216 if p.variant == "delayed" else 168)
    take = q+look < n
    previous = shift(trust.sum(2))
    previous[0] = BINS//2
    return Signals(q[take], y[(q[take]+look-1)//PERIOD], ticks, y[take],
                   following[take], goals[take], asserted[take], trust[take].sum(2),
                   previous[take], forecast[take].sum(3), support[take], eligible, pace, drive)
