"""A6. Assemble one immutable PAULA graph at birth. MuJoCo only."""
from dataclasses import dataclass

import numpy as np

from neuron.streams.competition import oscillator, relay
from neuron.streams.graph import Cell, Graph
from .initiative import (BINS, CANDIDATES, DRIVE, PERIOD, PERIODS, PAUSE,
                         _spontaneous, _timing)
from .indicator_agent import SCALE
from .indicator_body import check

BANKS = 2
AXES = 2
EFFECTS = 4
INPUTS = EFFECTS*BANKS
OUTCOMES = len(CANDIDATES)*INPUTS
THRESHOLD = 72.5
SLOW = 1023/1024
ASSERT = BINS//2
VARIANTS = ("intact", "frozen", "no_reliability", "swap_reliability", "swap_forecast",
            "swap_preference", "swap_muscles", "swap_credit", "no_return", "no_initiative",
            "common_return", "brief", "delayed", "first_only", "second_only",
            "first_swapped", "second_swapped")


def receptors(first, second, birth):
    """Symmetric opponent sensory currents. No history or bank indicator."""
    z = np.asarray([first, second])
    check(z.shape == (2, 2) and z.dtype.kind == "i" and z.min() >= -2048 and z.max() < 2048
          and type(birth) is bool, "invalid encoder packet")
    z = z.astype(np.int32, copy=False)
    x = np.empty((1, INPUTS+1), np.float32)
    x[0, :-1:2] = np.maximum(-z.ravel(), 0)*SCALE
    x[0, 1:-1:2] = np.maximum(z.ravel(), 0)*SCALE
    x[0, -1] = float(birth)
    return x


@dataclass(frozen=True)
class Mirror:
    graph: Graph
    variant: str
    phases: tuple
    initial: tuple
    pulse: int
    sensors: range
    preference: range
    ready: int
    proposal: range
    accepted: range
    bout: range
    onset: range
    mark: range
    teacher: range
    address: range
    evidence: range
    forecasts: range
    claim: range
    arrived: range
    hits: range
    misses: range
    admit: range
    positive: range
    estimates: range
    reliability: range
    match: range
    support: range
    return_ports: tuple
    trust_ports: tuple
    intention_ports: tuple
    effect_ports: tuple

    @property
    def motor(self):
        return self.bout[:PAUSE]

    @property
    def pause(self):
        return self.bout[PAUSE]


def _phases(rng, n):
    return tuple(tuple(int(rng.integers(p)) for p in PERIODS) for _ in range(n))


def _preference(g, birth, phases, variant):
    # A different population from the motor CPG. No connection in either
    # direction until preference, forecast and reliability converge.
    spark = g.population("desire.spark", EFFECTS, Cell(2.5))
    start = g.population("desire.start", EFFECTS, Cell(.5))
    hold = g.population("desire.hold", EFFECTS, Cell(.5, gamma=(SLOW, 0.), threshold_rise=1.))
    for i, dst in enumerate(spark):
        inputs = g.population(f"desire.pace{i}", len(PERIODS), Cell(.5))
        for j, src in enumerate(inputs):
            g.connect(birth, src, 1., delay=phases[i][j])
            g.connect(src, src, 1., delay=PERIODS[j]-1)
            g.connect(src, dst, DRIVE[j])
        for a, unit in enumerate(spark):
            g.connect(unit, start[i], 1. if i == a else -1.)
            g.connect(start[a], start[i], -1.)
            g.connect(hold[a], start[i], -1.)
        g.connect(start[i], hold[i], .875)
        g.connect(hold[i], hold[i], .75 if variant == "brief" else 1.25, mod=(1., 0.))
    return hold


def _probability(g, name, birth, pulse, address, instructor, update, gate_delay, phase, eta):
    """Paired local receipt and recurrent read, with explicit physical timing."""
    first = len(g.cells)
    for i, (paid, observed) in enumerate(zip(address, instructor, strict=True)):
        for j in range(BINS):
            cell = g.population(f"{name}.estimate{i}.{j}", 1,
                                Cell((j+.5)/BINS, eta=eta, rho=1.))[0]
            g.connect(paid, cell, (1-eta)/2, mod=(1., 0.))
            g.connect(observed, cell, 1., mod=(0., 2-eta))
    bank = range(first, len(g.cells))
    forecast = g.population(name+".report", len(bank), Cell(2.5))
    for i, dst in enumerate(forecast):
        # A paid cell can discharge on two consecutive ticks. Only the
        # second coincides with pulse+phase, suppressing the recurrent copy.
        g.connect(bank[i], dst, 2.)
        g.connect(pulse, dst, 2., delay=phase-1)
        g.connect(update[i//BINS], dst, -1., delay=gate_delay)
        if i % BINS < BINS//2:
            g.connect(birth, dst, 1., delay=phase)
        g.connect(dst, dst, 1., delay=PERIOD-1)
    return bank, forecast


def _path(g, key, src, delayed):
    ids = relay(g, key+".first", src, 60)
    ids = relay(g, key+".second", ids, 60)
    return relay(g, key+".later", ids, 48) if delayed else ids


def _predictions(g, birth, pulse, sensors, mark, variant):
    teacher = g.population("outcome", INPUTS, Cell(1.5))
    for src, cell in zip(sensors, teacher, strict=True):
        g.connect(src, cell, 1.)
        g.connect(pulse, cell, 1.)
    tail = _path(g, "collateral", mark, variant == "delayed")
    address = g.population("address", len(CANDIDATES), Cell(.5))
    ref = []
    for i, cell in enumerate(address):
        j = (i+1) % PAUSE if i != PAUSE and variant == "swap_credit" else i
        g.connect(tail[j], cell, 1., delay=14)
        g.connect(tail[j], cell, 1., delay=15)
        ref.append(tail[j])
    paid = [address[i//INPUTS] for i in range(OUTCOMES)]
    sensed = [teacher[i % INPUTS] for i in range(OUTCOMES)]
    gate = [ref[i//INPUTS] for i in range(OUTCOMES)]
    bank, readout = _probability(g, "outlook", birth, pulse, paid, sensed, gate, 17, 4,
                                 0. if variant == "frozen" else .25)
    return teacher, address, bank, readout


def _reliability(g, birth, pulse, forecasts, mark, teacher, variant):
    claim = g.population("claim", OUTCOMES, Cell(1.5))
    for i, cell in enumerate(claim):
        keep = {"first_only": 0, "second_only": 1, "first_swapped": 0,
                "second_swapped": 1}.get(variant)
        a = i//INPUTS
        g.connect(mark[a], cell, float(keep is None or a//2 == keep))
        g.connect(forecasts[i*BINS+ASSERT], cell, 1., delay=30)
    tail = _path(g, "prediction", claim, variant == "delayed")
    arrived = g.population("expected", INPUTS, Cell(.5))
    hits = g.population("confirmed", INPUTS, Cell(1.5))
    misses = g.population("contradicted", INPUTS, Cell(.5))
    for j, cell in enumerate(arrived):
        for a in CANDIDATES:
            g.connect(tail[a*INPUTS+j], cell, 1., delay=13)
        g.connect(cell, hits[j], 1.)
        g.connect(teacher[j], hits[j], 1.)
        g.connect(cell, misses[j], 1.)
        g.connect(teacher[j], misses[j], -1.)
    admit = g.population("admit", BANKS, Cell(.5))
    positive = g.population("majority", BANKS, Cell(.5))
    doublet = g.population("reliability.address", BANKS, Cell(.5))
    teach = g.population("reliability.teacher", BANKS, Cell(.5))
    for i in range(BANKS):
        for j in range(i*EFFECTS, (i+1)*EFFECTS):
            g.connect(hits[j], admit[i], 1.)
            g.connect(misses[j], admit[i], 1.)
            g.connect(hits[j], positive[i], 1.)
            g.connect(misses[j], positive[i], -1.)
        g.connect(admit[i], doublet[i], 1.)
        g.connect(admit[i], doublet[i], 1., delay=1)
        g.connect(positive[i], teach[i], 1.)
    bank, readout = _probability(g, "reliability", birth, pulse, doublet, teach, admit, 3, 7,
                                 0. if variant == "frozen" else .125)
    return claim, arrived, hits, misses, admit, positive, bank, readout


def _bias(g, pulse, preference, forecasts, reliability, proposal, variant):
    match = g.population("match", PAUSE*INPUTS, Cell(2.5))
    support = g.population("support", PAUSE, Cell(.5))
    predicted, licensed, intended, route = [], [], [], []
    for i, dst in enumerate(match):
        a, j = divmod(i, INPUTS)
        bank, axis = divmod(j, EFFECTS)
        read = (a*INPUTS+(j ^ 1)) if variant == "swap_forecast" else i
        who = 1-bank if variant in ("swap_reliability", "first_swapped", "second_swapped") else bank
        ref = axis ^ 1 if variant == "swap_preference" else axis
        predicted.append((dst, g.connect(forecasts[read*BINS+ASSERT], dst, 1.)))
        licensed.append((dst, g.connect(reliability[who*BINS+ASSERT], dst,
                                         float(variant != "no_reliability"), delay=PERIOD-3)))
        g.connect(pulse, dst, float(variant == "no_reliability"), delay=4)
        intended.append((dst, g.connect(preference[ref], dst, 1.)))
        g.connect(dst, support[a], 1.)
    for j, dst in enumerate(proposal[:PAUSE]):
        for a, src in enumerate(support):
            target = a ^ 1 if variant == "swap_muscles" else a
            weight = 1.5 if j == target else 0.
            if variant == "no_return":
                weight = 0.
            elif variant == "common_return":
                weight = 1.5/PAUSE
            for lag in range(PERIOD):
                route.append((dst, g.connect(src, dst, weight, delay=lag)))
    return match, support, tuple(route), tuple(licensed), tuple(intended), tuple(predicted)


def mirror(seed, variant="intact"):
    """Choose wiring and intrinsic pacemaker phases once, before birth."""
    check(type(seed) is int and seed >= 0 and variant in VARIANTS, "invalid anatomy")
    gen = np.random.SeedSequence([seed, 762]).spawn(2)
    phases = _phases(np.random.default_rng(gen[0]), len(CANDIDATES))
    goals = _phases(np.random.default_rng(gen[1]), EFFECTS)
    g = Graph()
    sensors = g.sensors("encoder", INPUTS, THRESHOLD*SCALE)
    birth = g.sensors("birth", 1)[0]
    pulse = oscillator(g, "inquiry", birth, PERIOD)
    sim = _spontaneous(g, birth, (), phases, variant)
    preference = _preference(g, birth, goals, variant)
    onset, mark = _timing(g, pulse, sim[-1])
    predictions = _predictions(g, birth, pulse, sensors, mark, variant)
    trust = _reliability(g, birth, pulse, predictions[-1], mark, predictions[0], variant)
    bias = _bias(g, pulse, preference, predictions[-1], trust[-1], sim[1], variant)
    g.validate()
    return Mirror(g, variant, phases, goals, pulse, sensors, preference, *sim, onset, mark,
                  *predictions, *trust, *bias)
