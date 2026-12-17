"""A7. A PAULA circuit assembled once, receiving raw photoreceptor currents only."""
from dataclasses import dataclass

import numpy as np

from neuron.streams.competition import oscillator
from neuron.streams.graph import Cell, Graph
from .indicator_body import check
from .initiative import CANDIDATES, PAUSE, PERIOD, _spontaneous, _timing
from .looking_glass import HEIGHT, WIDTH
from .mirror import _path, _phases

PIXELS = WIDTH*HEIGHT
THRESHOLD = 35/64
ETA = 1/8
DECAY = 511/512
VARIANTS = ("ordinary", "no_return", "frozen", "no_trace", "scrambled", "reversed",
            "common", "lateral", "no_initiative")


@dataclass(frozen=True)
class Visual:
    graph: Graph
    variant: str
    phases: tuple
    pulse: int
    retina: range
    ready: int
    proposal: range
    accepted: range
    bout: range
    onset: range
    mark: range
    light: range
    address: range
    estimates: range
    forecast: range
    omitted: range
    trace: range
    matches: range
    support: range
    return_ports: tuple
    sense_ports: tuple
    trace_ports: tuple

    @property
    def motor(self):
        return self.bout[:PAUSE]


def currents(image, born=False):
    """One current per photosite, raw 8-bit intensity, no spatial processing."""
    check(image.dtype == np.uint8 and image.ndim == 2 and type(born) is bool, "bad exposure")
    x = np.empty((1, image.size+1), np.float32)
    x[0, :-1], x[0, -1] = image.ravel(), float(born)
    return x


def _image(g, pulse, retina, mark, variant):
    n = len(retina)
    light = g.population("image", n, Cell(1.5))
    for src, cell in zip(retina, light, strict=True):
        g.connect(src, cell, 1.)
        g.connect(pulse, cell, 1.)
    tail = _path(g, "collateral", mark, False)
    address = g.population("address", len(CANDIDATES), Cell(.5))
    for src, dst in zip(tail, address, strict=True):
        for k in (14, 15):
            g.connect(src, dst, 1., delay=k)
    eta = 0. if variant == "frozen" else ETA
    estimates = g.population("appearance", len(CANDIDATES)*n, Cell(THRESHOLD, eta=eta, rho=1.))
    forecast = g.population("forecast", len(estimates), Cell(2.5))
    for k, cell in enumerate(estimates):
        lead, i = divmod(k, n)
        g.connect(address[lead], cell, (1-ETA)/2, mod=(1., 0.))
        g.connect(light[i], cell, 1., mod=(0., 2-ETA))
        g.connect(cell, forecast[k], 2.)
        g.connect(pulse, forecast[k], 2., delay=3)
        g.connect(tail[lead], forecast[k], -1., delay=17)
        g.connect(forecast[k], forecast[k], 1., delay=PERIOD-1)
    return light, address, estimates, forecast


def _absence(g, pulse, light, estimates, variant):
    n = len(light)
    missing = g.population("omission", n, Cell(1.5))
    trace = g.population("persistence", n, Cell(1+1/1024, gamma=(0., DECAY), teaching_drop=1.))
    ports = []
    for i, dst in enumerate(missing):
        g.connect(pulse, dst, 1., delay=2)
        # Brightness excites all five estimate cells. Cancel all five on this phase.
        g.connect(light[i], dst, -float(len(CANDIDATES)), delay=1)
        for a in CANDIDATES:
            g.connect(estimates[n*a+i], dst, 1.)
        gain = float(variant != "no_trace")
        slot = g.connect(dst, trace[i], 0., mod=(0., gain))
        ports.append((trace[i], slot))
        g.connect(pulse, trace[i], 1., delay=4)
    return missing, trace, tuple(ports)


def _return(g, proposal, light, trace, forecast, variant):
    n = len(light)
    inner = g.population("alignment", n*PAUSE, Cell(1.5))
    support = g.population("support", PAUSE, Cell(1.5))
    ports, route = [], []
    for k, cell in enumerate(inner):
        a, i = divmod(k, n)
        home = (i+n//2) % n if variant == "scrambled" else i
        if variant == "lateral":
            width = WIDTH if n == PIXELS else n
            home = i-i % width+(i+width//2) % width
        ports.append((cell, g.connect(trace[home], cell, 1.)))
        g.connect(forecast[k], cell, 1., delay=1)
        g.connect(forecast[n*PAUSE+i], cell, -1., delay=1)
        g.connect(light[i], cell, -1., delay=4)
        g.connect(cell, support[a], 1.)
    for a, src in enumerate(support):
        for j, dst in enumerate(proposal[:PAUSE]):
            target = a ^ 1 if variant == "reversed" else a
            gain = float(j == target and variant != "no_return")*1.5
            if variant == "common":
                gain = 1.5/PAUSE
            for lag in range(23):
                route.append((dst, g.connect(src, dst, gain, delay=lag)))
    return inner, support, tuple(route), tuple(ports)


def visual(seed, variant="ordinary", pixels=PIXELS):
    check(type(seed) is int and seed >= 0 and variant in VARIANTS and
          type(pixels) is int and 2 <= pixels <= 4090, "unsupported visual anatomy")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3721]))
    phases = _phases(rng, len(CANDIDATES))
    g = Graph()
    retina = g.sensors("retina", pixels, 127.5)
    birth = g.sensors("birth", 1)[0]
    pulse = oscillator(g, "sample", birth, PERIOD)
    motor = _spontaneous(g, birth, (), phases, variant)
    onset, mark = _timing(g, pulse, motor[-1])
    sensory = _image(g, pulse, retina, mark, variant)
    missing, trace, ports = _absence(g, pulse, sensory[0], sensory[2], variant)
    route = _return(g, motor[1], sensory[0], trace, sensory[-1], variant)
    g.validate()
    return Visual(g, variant, phases, pulse, retina, *motor, onset, mark, *sensory,
                  missing, trace, *route, ports)
