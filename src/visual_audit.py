"""Offline, causal reconstruction of visual lives. No physical or neural actuation."""
from dataclasses import dataclass

import numpy as np

from .initiative import CANDIDATES, DRIVE, PAUSE, PERIOD, PERIODS, SLOW
from .initiative_audit import equal, onset, require, shift
from .revisit_audit import _at, _ema
from .visual_self import DECAY, ETA, PIXELS, THRESHOLD, WIDTH

COUNT = len(CANDIDATES)


@dataclass
class VisualSignals:
    queries: np.ndarray
    starts: np.ndarray
    credit: np.ndarray
    forecast: np.ndarray
    omitted: np.ndarray
    matched: np.ndarray
    support: np.ndarray
    drive: np.ndarray
    fatigue: np.ndarray
    payment: np.ndarray
    readout: np.ndarray


def _small(p, packed):
    """All fast rhythms and delayed collaterals between the receptors and the retina copy."""
    n = len(packed)
    q = np.arange(1, n, PERIOD)
    r = p.graph.regions
    lo, hi = len(p.retina), p.light.start
    idx = np.arange(lo, hi)
    ports = ((packed[:, idx//8] >> (idx % 8).astype(np.uint8)) & 1)
    bouts = ports[:, p.bout.start-lo:p.bout.stop-lo]
    require((bouts.sum(1) <= 1).all(), "competing muscles")
    starts = onset(bouts)
    t, chosen = np.nonzero(starts)
    require((t >= 10).all() and (np.diff(t) >= 308).all(), "short recovery")
    begin = np.zeros((len(q), COUNT), np.uint8)
    np.add.at(begin, ((t-10)//PERIOD, chosen), 1)
    require((begin.sum(1) <= 1).all(), "several commands per query")
    fast = np.zeros_like(ports)
    fast[0, r["birth"].start-lo] = 1
    fast[q, p.pulse-lo] = 1
    fast[7:, r["tonic"].start-lo] = 1
    fast[:, p.onset.start-lo:p.onset.stop-lo] = shift(starts)
    _at(fast, q, 34, range(p.mark.start-lo, p.mark.stop-lo), begin)
    drive = np.zeros((n, COUNT))
    for a in CANDIDATES:
        pace = r[f"pace{a}"]
        for j, period in enumerate(PERIODS):
            fast[1+p.phases[a][j]::period, pace[j]-lo] = 1
        if p.variant != "no_initiative":
            drive[:, a] = shift(fast[:, pace.start-lo:pace.stop-lo]) @ DRIVE
    drive[8:, PAUSE] += .5
    return fast, ports, bouts, starts, begin, drive


def _visual(p, y, credit):
    """Reconstruct the actual weights, both discharges and the inhibitory return."""
    m, size = y.shape
    w = np.full((COUNT, size), (1-ETA)/2)
    v = np.full_like(w, .5)
    eta = 0. if p.variant == "frozen" else ETA
    writes = np.broadcast_to(y[:, None], (m, COUNT, size)).copy()
    reads = np.zeros_like(writes)
    forecast = np.zeros_like(writes)
    omitted = np.zeros_like(y)
    trace = np.zeros_like(y)
    sample = np.empty((m, 2, COUNT, 2))
    for k in range(m):
        if k:
            forecast[k] = forecast[k-1]
        a = np.flatnonzero(credit[k])
        if not a.size:
            sample[k] = w[:, [0, -1]]
            continue
        lead, = a
        writes[k, lead] |= w[lead] >= THRESHOLD
        omitted[k] = writes[k, lead] & ~y[k]
        if eta:
            equal(w[lead] >= THRESHOLD, v[lead] >= 5/8, "pre-payment confidence")
        w[lead] += eta*((2-ETA)*y[k]-w[lead])
        sample[k, 0] = w[:, [0, -1]]
        v[lead] = (1-eta)**2*v[lead]+eta*(2-eta)*y[k]
        if eta:
            require(np.max(abs(w[lead]-v[lead])) < 2.e-14, "uncompensated doublet")
        reads[k, lead] = forecast[k, lead] = w[lead] >= THRESHOLD
        w[lead] -= eta*w[lead]
        sample[k, 1] = w[:, [0, -1]]
    z = np.zeros(size)
    if p.variant != "no_trace":
        for k in range(m):
            z *= DECAY
            z += (1-DECAY)*omitted[k]
            z *= DECAY
            trace[k] = (1+1/1024-z) <= 1.
            for _ in range(PERIOD-2):
                z *= DECAY
    place = np.roll(trace, -(size//2), axis=1) if p.variant == "scrambled" else trace
    if p.variant == "lateral":
        width = WIDTH if size == PIXELS else size
        place = np.roll(trace.reshape(m, -1, width), -(width//2), axis=2).reshape(m, size)
    matched = forecast[:, :PAUSE] & (place & ~y & ~forecast[:, PAUSE])[:, None, :]
    support = matched.sum(2) >= 2
    return writes, reads, forecast, omitted, trace, matched, support, sample


def _motor(p, fast, ports, bouts, starts, drive, support):
    n, lo = len(fast), len(p.retina)
    gain = 1.5*support
    if p.variant == "no_return":
        gain[:] = 0.
    if p.variant == "reversed":
        gain = gain[:, np.arange(PAUSE) ^ 1]
    if p.variant == "common":
        gain[:] = gain.mean(1)[:, None]
    # 23 taps start at Q+8. The last tick before the next bias is silent.
    window = (np.arange(n)-9) % PERIOD < 23
    window[:9] = False
    drive[window, :PAUSE] += gain[(np.flatnonzero(window)-9)//PERIOD]
    proposal = drive >= 2.5
    fast[:, p.proposal.start-lo:p.proposal.stop-lo] = proposal
    prev = shift(bouts)
    fatigue = _ema(np.column_stack((prev, prev.sum(1))), SLOW, 1-SLOW)
    ready = (np.arange(n) >= 8) & (fatigue[:, -1] <= 9/32)
    fast[:, p.ready-lo] = ready
    past = ports[:, p.accepted.start-lo:p.accepted.stop-lo]
    free = ready & ~past.any(1) & ~bouts.any(1)
    accept = shift(proposal & (free & (proposal.sum(1) == 1))[:, None])
    fast[:, p.accepted.start-lo:p.accepted.stop-lo] = accept
    fast[:, p.bout.start-lo:p.bout.stop-lo] = shift(accept)*.875+prev*(17/16) >= .5+fatigue[:, :-1]
    equal(starts, shift(accept), "command onset")
    equal(fast, ports, "fast recurrence")
    return fatigue


def _whole(p, packed, fast, y, begin, credit, visual):
    """Generate every expected spike in small slabs, including all off-phase zeros."""
    writes, reads, forecast, omitted, trace, matched, support = visual[:7]
    groups = p.graph.regions
    nodes = len(p.graph.cells)
    m = len(y)
    block = 16
    for first in range(0, m, block):
        last = min(m, first+block)
        length = (last-first)*PERIOD
        ticks = slice(PERIOD*first, PERIOD*last)
        sl = slice(first, last)
        ref = np.zeros((length, nodes), np.uint8)
        ref[:, :len(p.retina)] = np.repeat(y[sl], PERIOD, axis=0)
        ref[:, len(p.retina):p.light.start] = fast[ticks]
        q = np.arange(1, length, PERIOD)
        for delta, ids, data in ((1, p.light, y), (1, p.address, credit), (2, p.address, credit),
                                 (2, p.estimates, writes), (3, p.estimates, reads),
                                 (4, p.forecast, forecast), (3, p.omitted, omitted),
                                 (5, p.trace, trace), (6, p.matches, matched),
                                 (7, p.support, support)):
            _at(ref, q, delta, ids, data[sl])
        for delta, name in ((94, "first"), (154, "second")):
            old = q+delta
            behind = delta//PERIOD
            start = max(first-behind, 0)
            stop = max(last-behind, 0)
            pos = old[:stop-start]+(start-first)*PERIOD
            ref[pos, groups["collateral."+name].start:groups["collateral."+name].stop] = begin[start:stop]
        expected = np.packbits(ref, axis=1, bitorder="little")
        if not np.array_equal(expected, packed[ticks]):
            row, byte = np.argwhere(expected != packed[ticks])[0]
            bits = int(expected[row, byte] ^ packed[ticks][row, byte])
            cell = 8*int(byte)+(bits & -bits).bit_length()-1
            group = next((k for k, ids in groups.items() if cell in ids), "padding")
            raise ValueError(("spike mismatch", group, PERIOD*first+int(row), cell))


def audit(p, frames, packed):
    """Check a complete visual life with the original birth pulse and constant 24-tick holds."""
    m, size = len(frames), len(p.retina)
    n = PERIOD*m
    require(m > 0 and frames.dtype == np.uint8 and frames.size == size*m and
            packed.shape == (n, (len(p.graph.cells)+7)//8) and packed.dtype == np.uint8,
            "invalid life")
    y = frames.reshape(m, size) >= 128
    fast, ports, bouts, starts, begin, drive = _small(p, packed)
    credit = shift(begin, 7)
    vis = _visual(p, y, credit)
    _, _, forecast, omitted, trace, matched, support, sample = vis
    fatigue = _motor(p, fast, ports, bouts, starts, drive, support)
    _whole(p, packed, fast, y, begin, credit, vis)
    return VisualSignals(np.arange(1, n, PERIOD), starts, credit, forecast, omitted, matched,
                         support, drive, fatigue, sample, trace)


def taps(p, sig):
    """Lock the first maximally omitted site and its most active return for diagnosis only."""
    i = int(np.argmax(sig.omitted.sum(0)))
    home = i
    if p.variant == "scrambled":
        i = (i-len(p.retina)//2) % len(p.retina)
    if p.variant == "lateral":
        w = WIDTH if len(p.retina) == PIXELS else len(p.retina)
        i += ((i-w//2) % w)-(i % w)
    a = int(np.argmax(sig.matched[:, :, i].sum(0)))
    target = a ^ 1 if p.variant == "reversed" else a
    s = len(p.retina)
    sources = tuple((p.estimates[j*s+i], k) for j in CANDIDATES for k in (0, 1))
    return (i, a), (*sources, (p.forecast[a*s+i], 0), (p.light[i], 0),
                    (p.omitted[home], 1), p.trace_ports[home], p.sense_ports[a*s+i],
                    (p.ready, 0), (p.bout[target], 1), p.return_ports[(a*PAUSE+target)*23])


def _values(p, sig, frames, location):
    """Both plastic ports. The instructor is clipped back to one at every delivery."""
    y = frames.reshape(len(frames), -1)[:, location] >= 128
    event = np.zeros((PERIOD*len(y), COUNT), float)
    event[3::PERIOD] = sig.credit
    event[4::PERIOD] = sig.credit
    taste = np.zeros(len(event))
    taste[3::PERIOD] = y
    eta = 0. if p.variant == "frozen" else ETA
    w = np.full_like(event, (1-ETA)/2)
    for j in CANDIDATES:
        v, k = (1-ETA)/2, 0
        for t in np.flatnonzero(event[:, j]):
            w[k:t, j] = v
            v += eta*((2-ETA)*taste[t]-v)
            k = t
        w[k:, j] = v
    return w


def _spikes(packed, i):
    return (packed[:, i//8] >> (i % 8)) & 1


def graded(p, frames, packed, sig, trace):
    """All twelve variables for each ordered contact in a sensory replay."""
    (i, _), ports = taps(p, sig)
    n, g = len(packed), p.graph
    require(np.isfinite(trace).all() and trace.shape == (n, len(ports), 12), "bad graded life")
    expected = _values(p, sig, frames, i)
    for k, (cell, slot) in enumerate(ports):
        values = trace[:, k]
        fired = _spikes(packed, cell)
        equal(values[:, 1], fired, "tapped spike")
        last = np.maximum.accumulate(np.where(fired, np.arange(n), -1_000_000))
        equal(values[:, 2], last, "spike time")
        rate = values[:, 3]
        equal(rate, shift(.875*rate+.125*fired), "pre-spike rate")
        upper = max(2, len(g.inputs[cell]))
        equal(values[:, 5], upper-(upper-2)*rate, "learning window")
        charge = np.zeros(n)
        mod = np.zeros((n, 2))
        for j, edge in enumerate(g.inputs[cell]):
            if cell in p.estimates and j == 0:
                after = expected[:, (cell-p.estimates.start)//len(p.retina)]
                before = np.r_[edge.weight, after[:-1]]
            else:
                after = before = edge.weight
            spike = shift(_spikes(packed, edge.src))
            mod += spike[:, None]*edge.mod
            raw = spike*edge.release
            effect = raw*(before+edge.fixed)
            charge += shift(effect, edge.delay) if edge.delay else effect
            if j == slot:
                equal(values[:, 8], np.broadcast_to(after, n), "local learning")
                equal(values[:, 9], raw, "release")
                equal(values[:, 10], effect, "potential")
        spec = g.cells[cell]
        for channel, decay in enumerate(spec.gamma):
            if decay:
                mod[:, channel] = _ema(mod[:, channel:channel+1], decay, 1-decay)[:, 0]
        equal(values[:, 6:8], mod, "modulation")
        threshold = spec.threshold+spec.threshold_rise*mod[:, 0]-spec.teaching_drop*mod[:, 1]
        equal(values[:, 4], threshold, "threshold")
        equal(values[:, 11], charge, "drive")
        equal(values[:, 0], charge*(1-fired), "reset")
        equal(fired, charge >= threshold, "cooldown and discharge")
    return ports
