"""A5. Delayed local writes, recurrently maintained reads, recovering excitability.

Anatomy only. Use Animal with the same measured arm interface as A4.
"""
from dataclasses import dataclass

import numpy as np

from neuron.streams.graph import Cell, Graph
from .initiative import (BINS, CANDIDATES, DIALS, HORIZON, N, PAUSE, PERIOD, PERIODS,
                         _senses, _spontaneous, _timing)

RECOVERY = 2047/2048
VARIANTS = ("intact", "slow", "common_recovery", "slow_common_recovery",
            "no_recovery", "no_return", "common_return", "rotate_movement",
            "rotate_pause", "rotate_credit", "no_hold", "frozen", "no_initiative",
            "constant", "sum", "no_pause")


@dataclass(frozen=True)
class Revisit:
    graph: Graph
    variant: str
    phases: tuple
    eta: float
    pulse: int
    ready: int
    proposal: range
    accepted: range
    bout: range
    onset: range
    mark: range
    teacher: range
    address: range
    evidence: range
    forecast: range
    relative: range
    preference: range
    recovered: range
    return_ports: tuple
    recovery_ports: tuple
    pause_ports: tuple
    feedback_ports: tuple
    lag: int = HORIZON

    @property
    def motor(self):
        return self.bout[:N]

    @property
    def pause(self):
        return self.bout[PAUSE]


def _receipt(g, pulse, dial, mark, variant):
    teacher = g.population("instructor", N, Cell(1.5))
    for j in DIALS:
        g.connect(dial[j], teacher[j], 1.)
        g.connect(pulse, teacher[j], 1.)
    carry = g.population("carry", N+1, Cell(.5))
    tail = g.population("delayed", N+1, Cell(.5))
    address = g.population("address", N+1, Cell(.5))
    for a in CANDIDATES:
        origin = (a+1) % N if variant == "rotate_credit" and a != PAUSE else a
        g.connect(mark[origin], carry[a], 1., delay=59)
        g.connect(carry[a], tail[a], 1., delay=59)
        # Mark Q+34 to Q+154 to P+1 and P+2, P=Q+168.
        g.connect(tail[a], address[a], 1., delay=14)
        g.connect(tail[a], address[a], 1., delay=15)
    return teacher, address, tail


def _bank(g, birth, pulse, teacher, address, tail, variant, eta):
    size = N*(N+1)*BINS
    first = len(g.cells)
    for i in range(size):
        block, j = divmod(i, BINS)
        a, pointer = divmod(block, N)
        q = (j+.5)/BINS
        cell = g.population(f"estimate{i}", 1, Cell(q, eta=eta, rho=1.))[0]
        g.connect(address[a], cell, (1-eta)/2, mod=(1., 0.))
        g.connect(teacher[pointer], cell, 1., mod=(0., 2-eta))
    evidence = range(first, len(g.cells))
    forecast = g.population("forecast", size, Cell(2.5))
    feedback = []
    for i, cell in enumerate(forecast):
        a = i // (N*BINS)
        g.connect(evidence[i], cell, 2.)
        g.connect(pulse, cell, 2., delay=3)
        g.connect(tail[a], cell, -1., delay=17)
        if i % BINS < BINS//2:
            g.connect(birth, cell, 1., delay=4)
        slot = g.connect(cell, cell, 0. if variant == "no_hold" else 1., delay=PERIOD-1)
        feedback.append((cell, slot))
    return evidence, forecast, tuple(feedback)


def _compare(g, pulse, forecast, variant):
    first, pause = len(g.cells), []
    for block in range(N*N):
        j = block % N
        other = (j+1) % N if variant == "rotate_pause" else j
        base = (PAUSE*N+other)*BINS
        for k in range(BINS):
            dst = g.population(f"contrast{block}_{k}", 1, Cell(k+.5))[0]
            for src in forecast[block*BINS:(block+1)*BINS]:
                g.connect(src, dst, 1.)
            for src in forecast[base:base+BINS]:
                slot = g.connect(src, dst, 0. if variant == "no_pause" else -1.)
                pause.append((dst, slot))
    relative = range(first, len(g.cells))
    start = len(g.cells)
    for a in DIALS:
        for k, level in enumerate((2, 5)):
            threshold = level-.5 if variant == "sum" else .5
            dst = g.population(f"effect{a}_{k}", 1, Cell(threshold))[0]
            for idx in range(N*BINS):
                active = variant == "sum" or (idx % BINS == level-1 and variant != "constant")
                g.connect(relative[a*N*BINS+idx], dst, float(active))
            g.connect(pulse, dst, float(variant == "constant" and k == 0), delay=5)
    preference = range(start, len(g.cells))
    return relative, preference, tuple(pause)


def _drive(g, pulse, onset, preference, proposal, variant):
    recovered = g.population("recovered", N+1, Cell(.5, gamma=(RECOVERY, 0.),
                                                    threshold_rise=1.))
    for a in CANDIDATES:
        g.connect(pulse, recovered[a], 1., delay=5)
        g.connect(onset[a], recovered[a], 0., release=0., mod=(2048., 0.))
    use, recovery = [], []
    # Match anatomy, phase and total drive under each common projection.
    # A zero information weight still has a physical receipt.
    for dst, cell in enumerate(proposal):
        if dst != PAUSE:
            for i, src in enumerate(preference):
                route = i//2
                if variant == "rotate_movement":
                    route = (route+1) % N
                w = 29/64 if route == dst else 0.
                if variant == "common_return":
                    w = 29/256
                if variant == "no_return":
                    w = 0.
                for d in range(PERIOD):
                    port = g.connect(src, cell, w, delay=d)
                    use.append((cell, port))
        for a, src in enumerate(recovered):
            w = 20/64 if a == dst else 0.
            if variant in ("common_recovery", "slow_common_recovery"):
                w = 4/64
            if variant == "no_recovery":
                w = 0.
            for d in range(PERIOD):
                port = g.connect(src, cell, w, delay=d)
                recovery.append((cell, port))
    return recovered, tuple(use), tuple(recovery)


def revisit(seed, variant="intact"):
    """Only the static graph differs across the pre-birth interventions."""
    if type(seed) is not int or seed < 0 or variant not in VARIANTS:
        raise ValueError("invalid anatomy")
    rng = np.random.Generator(np.random.PCG64([seed, 404]))
    phases = tuple(tuple(int(rng.integers(p)) for p in PERIODS) for _ in CANDIDATES)
    eta = 1/16 if variant in ("slow", "slow_common_recovery") else 1/4
    if variant == "frozen":
        eta = 0.
    g = Graph()
    birth, pulse, dial, sensors = _senses(g)
    ready, proposal, accepted, bout = _spontaneous(g, birth, sensors, phases, variant)
    onset, mark = _timing(g, pulse, bout)
    teacher, address, tail = _receipt(g, pulse, dial, mark, variant)
    evidence, forecast, feedback = _bank(g, birth, pulse, teacher, address, tail, variant, eta)
    relative, preference, pause = _compare(g, pulse, forecast, variant)
    recovered, use, rec = _drive(g, pulse, onset, preference, proposal, variant)
    g.validate()
    return Revisit(g, variant, phases, eta, pulse, ready, proposal, accepted, bout, onset, mark,
                   teacher, address, evidence, forecast, relative, preference, recovered,
                   use, rec, pause, feedback)
