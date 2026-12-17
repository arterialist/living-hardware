"""A4. One simulated tick per PAULA tick, with no command clock or hold.

All functions below construct anatomy. The supplied pacemaker phases are set
at birth. Online input conversion is the analog-to-count map from A3b.
"""
from dataclasses import dataclass

import numpy as np

from neuron.streams.competition import oscillator
from neuron.streams.graph import Cell, Graph
from .indicator_agent import SCALE

N = 4
PAUSE = N
CANDIDATES = range(N+1)
DIALS = range(N)
BINS = 8
PERIOD = 24
HORIZON = 168
START = 9
SLOW = 255/256
ETA = 1/8
PERIODS = (19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)
DRIVE = tuple(k/64 for k in (55, 63, 74, 70, 51, 77, 61, 72, 58, 67, 53))
VARIANTS = ("intact", "frozen", "no_echo", "no_return", "rotate_movement",
            "rotate_pause", "fixed_pause", "rotate_credit", "early", "late",
            "no_fatigue", "no_initiative", "no_context", "no_somatic")


@dataclass(frozen=True)
class Initiative:
    graph: Graph
    variant: str
    phases: tuple
    pulse: int
    ready: int
    proposal: range
    accepted: range
    bout: range
    onset: range
    mark: range
    context: range
    address: range
    evidence: range
    forecast: range
    excess: range
    preference: range
    write: tuple
    relative: tuple
    use: tuple

    @property
    def motor(self):
        return self.bout[:N]

    @property
    def pause(self):
        return self.bout[PAUSE]

    @property
    def lag(self):
        return {"early": 72, "late": 216}.get(self.variant, HORIZON)


def _senses(g):
    position = g.sensors("position", N, 32.5*SCALE)
    key = g.sensors("displacement", N, 200.5*SCALE)
    dial = g.sensors("pointer", N, 78.5*SCALE)
    load = g.sensors("compression", 1, 15.5*SCALE)[0]
    birth = g.sensors("birth", 1)[0]
    sample = oscillator(g, "inquiry", birth, PERIOD)
    return birth, sample, dial, (*position, *key, load)


def _spontaneous(g, birth, sensors, phases, variant):
    # Suppress initiation before any forecast can arrive at birth. This
    # excitation is continuous thereafter and has no input from the sampler.
    tonic = g.population("tonic", 1, Cell(.5))[0]
    g.connect(birth, tonic, 1., delay=6)
    g.connect(tonic, tonic, 1.)
    ready = g.population("ready", 1, Cell(.5, gamma=(SLOW, 0.), threshold_rise=1.))[0]
    g.connect(tonic, ready, 25/32)
    for src in sensors:
        g.connect(src, ready, 0. if variant == "no_somatic" else -1.)
    proposal = g.population("proposal", N+1, Cell(2.5))
    g.connect(tonic, proposal[PAUSE], .5)
    accept = g.population("accepted", N+1, Cell(1.5))
    bout = g.population("bout", N+1, Cell(.5, gamma=(SLOW, 0.),
                       threshold_rise=0. if variant == "no_fatigue" else 1.))
    for a in CANDIDATES:
        srcs = g.population(f"pace{a}", len(PERIODS), Cell(.5))
        for j, src in enumerate(srcs):
            g.connect(birth, src, 1., delay=phases[a][j])
            g.connect(src, src, 1., delay=PERIODS[j]-1)
            g.connect(src, proposal[a], 0. if variant == "no_initiative" else DRIVE[j])
        g.connect(ready, accept[a], 1.)
        for b in CANDIDATES:
            g.connect(proposal[b], accept[a], 1. if b == a else -1.)
            g.connect(accept[b], accept[a], -2.)
            g.connect(bout[b], accept[a], -2.)
        g.connect(accept[a], bout[a], .875)
        g.connect(bout[a], bout[a], 17/16, mod=(1., 0.))
        g.connect(bout[a], ready, 0., mod=(1., 0.))
    return ready, proposal, accept, bout


def _timing(g, sample, bout):
    onset = g.population("onset", N+1, Cell(.5))
    mark = g.population("mark", N+1, Cell(PERIOD+.5))
    for a in CANDIDATES:
        g.connect(bout[a], onset[a], 1.)
        g.connect(bout[a], onset[a], -1., delay=1)
        for d in range(PERIOD):
            g.connect(onset[a], mark[a], 1., delay=d)
        g.connect(sample, mark[a], PERIOD, delay=START+PERIOD)
    return onset, mark


def _context(g, pulse, dial, variant):
    # Distinct sampled teacher and context copies permit a sensory-context
    # lesion while preserving the actual outcome projection.
    on = g.population("on", N, Cell(1.5))
    off = g.population("off", N, Cell(.5))
    ctx = g.population("context", 2*N, Cell(.5))
    for j in DIALS:
        g.connect(pulse, on[j], 1.)
        g.connect(dial[j], on[j], 1.)
        g.connect(pulse, off[j], 1.)
        g.connect(dial[j], off[j], -1.)
        g.connect(pulse, ctx[2*j], 1.)
        g.connect(dial[j], ctx[2*j], 0. if variant == "no_context" else -1.)
        g.connect(pulse, ctx[2*j+1], .25)
        g.connect(dial[j], ctx[2*j+1], 0. if variant == "no_context" else .375)
    return ctx, on, off


def _address(g, ctx, mark, variant):
    size = 2*N*(N+1)
    bind = g.population("bind", size, Cell(1.5))
    carry = g.population("carry", size, Cell(.5))
    delayed = g.population("delayed", size, Cell(.5))
    address = g.population("address", size, Cell(.5))
    flights = {"early": (13, 13, 12), "late": (60, 60, 62)}.get(variant, (60, 60, 14))
    write = []
    for i, cell in enumerate(bind):
        a, state = divmod(i, 2*N)
        source = (a+1) % N if variant == "rotate_credit" and a != PAUSE else a
        g.connect(mark[source], cell, 1.)
        # Q+1 context and Q+34 mark reach Q+35.
        g.connect(ctx[state], cell, 1., delay=START+PERIOD)
        g.connect(cell, carry[i], 1., delay=flights[0]-1)
        g.connect(carry[i], delayed[i], 1., delay=flights[1]-1)
        port = g.connect(delayed[i], address[i], 0. if variant == "no_echo" else 1.,
                         delay=flights[2]-1)
        write.append((address[i], port))
        g.connect(ctx[state], address[i], 1.)
    return address, tuple(write)


def _prediction(g, pulse, on, off, address, variant):
    size = N*(N+1)*BINS
    evidence = g.population("evidence", size, Cell(.5, eta=0. if variant == "frozen" else ETA))
    report = g.population("forecast", size, Cell(1.5))
    for idx, dst in enumerate(evidence):
        block, level = divmod(idx, BINS)
        j = block % N
        q = (level+.5)/BINS
        for src in address[2*block:2*block+2]:
            g.connect(src, dst, .5+ETA*(.5-q), mod=(1., 0.))
        g.connect(on[j], dst, 1., mod=(0., 1.-q))
        g.connect(off[j], dst, 0., mod=(0., q), fixed=-1.)
        g.connect(dst, report[idx], 1.)
        g.connect(pulse, report[idx], 1., delay=3)
    return evidence, report


def _use(g, pulse, report, proposal, variant):
    first = len(g.cells)
    relative = []
    for i in range(N*N*BINS):
        block, level = divmod(i, BINS)
        j = block % N
        other = (j+1) % N if variant == "rotate_pause" else j
        baseline = (PAUSE*N+other)*BINS
        cell = g.population(f"excess{i}", 1, Cell(level+.5))[0]
        for src in report[block*BINS:(block+1)*BINS]:
            g.connect(src, cell, 1.)
        for src in report[baseline:baseline+BINS]:
            port = g.connect(src, cell, 0. if variant == "fixed_pause" else -1.)
            relative.append((cell, port))
        g.connect(pulse, cell, -BINS/2 if variant == "fixed_pause" else 0., delay=4)
    excess = range(first, len(g.cells))
    start = len(g.cells)
    use = []
    for a in DIALS:
        target = (a+1) % N if variant == "rotate_movement" else a
        for k, threshold in enumerate((2.5, 5.5)):
            src = g.population(f"facilitate{a}_{k}", 1, Cell(threshold))[0]
            for prior in excess[a*N*BINS:(a+1)*N*BINS]:
                g.connect(prior, src, 1.)
            for delay in range(PERIOD):
                dst = proposal[target]
                port = g.connect(src, dst, 0. if variant == "no_return" else 29/64, delay=delay)
                use.append((dst, port))
    return excess, range(start, len(g.cells)), tuple(relative), tuple(use)


def initiative(seed, variant="intact"):
    """Every variant is a fixed anatomical intervention before birth."""
    if variant not in VARIANTS or type(seed) is not int or seed < 0:
        raise ValueError("invalid anatomy")
    rng = np.random.Generator(np.random.PCG64([seed, 404]))
    phases = tuple(tuple(int(rng.integers(p)) for p in PERIODS) for _ in CANDIDATES)
    g = Graph()
    birth, pulse, dial, sensors = _senses(g)
    ready, proposal, accept, bout = _spontaneous(g, birth, sensors, phases, variant)
    onset, mark = _timing(g, pulse, bout)
    ctx, on, off = _context(g, pulse, dial, variant)
    address, write = _address(g, ctx, mark, variant)
    evidence, report = _prediction(g, pulse, on, off, address, variant)
    excess, preference, relative, use = _use(g, pulse, report, proposal, variant)
    g.validate()
    return Initiative(g, variant, phases, pulse, ready, proposal, accept, bout, onset, mark,
                      ctx, address, evidence, report, excess, preference, write, relative, use)
