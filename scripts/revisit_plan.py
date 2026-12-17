"""Fixed birth, apparatus and counterbalancing for A5a. No agent inputs here."""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from scripts.initiative_effect import leads
from scripts.initiative_pilot import WIRING
from src.indicator_body import FIXTURES, check
from src.initiative import initiative
from src.revisit import VARIANTS, revisit

N = 30000
WIDTH = 308
SLOTS = 28
WINDOW = SLOTS*WIDTH
SEEDS = (11, 23, 44, 77, 101)
CABLES = ((1, 2), (-2, 1), (-1, -2), (2, -1), (-2, -1))
ROUTES = tuple("".join(x) for x in product("XY", repeat=3))
COPIES = ("XYX", "YXY")
MODELS = (*VARIANTS, "a4", "a4_pool")
REFERENCE = ("intact", "slow", "common_recovery", "common_return", "a4", "a4_pool")
PANEL = ("intact", "common_return", "no_return", "rotate_pause", "constant", "a4", "a4_pool")
AXES = {"X": (1, 1, 0, 0), "Y": (0, 0, 1, 1)}
COMPARISONS = {
    "first": (0, (("XYX", "XXX"), ("YXY", "YYY"))),
    "restored": (1, (("XYX", "XYY"), ("YXY", "YXX"))),
    "delayed": (1, (("XXY", "XXX"), ("YYX", "YYY"))),
}


@dataclass(frozen=True)
class Cluster:
    seed: int
    index: int
    boundaries: tuple

    @property
    def donor(self):
        return 100000+self.seed

    @property
    def wiring(self):
        return replace(WIRING, motor=CABLES[self.index])

    @property
    def layout(self):
        return FIXTURES[self.index]


def cluster(seed):
    check(type(seed) is int and seed in SEEDS, "unregistered cluster")
    i = SEEDS.index(seed)
    d = 245*(i-2)
    return Cluster(seed, i, (10000+d, 20000-d))


@dataclass(frozen=True)
class Life:
    model: str
    route: str
    kind: str = "path"

    @property
    def tag(self):
        return f"{self.model}-{self.kind}-{self.route}"

    @property
    def physical(self):
        return self.model in PANEL if self.kind == "path" else (
            self.kind != "donor" and self.model == "intact")

    @property
    def acute(self):
        return self.kind != "donor" and self.model == "intact"

    def phases(self, c):
        if self.kind == "alternative":
            return 200000+c.seed
        return c.donor if self.kind == "donor" else c.seed

    def circuit(self, c):
        seed = self.phases(c)
        if self.model in ("a4", "a4_pool"):
            return initiative(seed, "intact" if self.model == "a4" else "no_context")
        return revisit(seed, self.model)


def design():
    yield Life("intact", "local", "donor")
    for model, path in product(MODELS, ROUTES):
        yield Life(model, path)
    for model, path in product(REFERENCE, ("local", "external")):
        yield Life(model, path, "reference")
    for path, mode in product(COPIES, ("identical", "alternative")):
        yield Life("intact", path, mode)


LIVES = tuple(design())


def cuts(c):
    return (0, *c.boundaries, N)


def connections(life, c):
    check(life in LIVES, "unregistered life")
    linked = np.zeros((N, 4), np.uint8)
    if life.route == "local":
        linked.fill(1)
    elif life.kind == "path":
        borders = cuts(c)
        for index, axis in enumerate(life.route):
            linked[borders[index]:borders[index+1]] = AXES[axis]
    return linked


def external(life, tapes):
    if life.route == "local":
        return np.zeros((N, 4))
    key = life.route if life.kind in ("identical", "alternative") else "donor"
    x = tapes[key]
    check(x.shape == (N, 4) and x.dtype == np.float64 and not x.flags.writeable,
          "expected immutable measured drives")
    return x


def composite(raw):
    """External recording in physical key order, exactly one row behind sensing."""
    local = np.vstack((raw["before"][6:10], raw["samples"][:-1, 6:10]))
    x = np.where(raw["linked"], local, raw["external"])
    x.flags.writeable = False
    return x


def calendar(boundaries):
    for b in boundaries:
        for i in range(SLOTS):
            t = b+WIDTH*i+128
            yield t+(i-t) % 24


def neural_points(boundaries):
    return [b+i*WIDTH for b in boundaries for i in (0, 7, 14, 21)]


def inventory(c):
    order = leads(c.wiring)
    for a, (key, dial) in enumerate(order):
        check(c.wiring.coils[key] == c.wiring.dials[dial], "crossed electrodes")
        cable = c.wiring.motor[a//2]
        check(abs(cable) == 1+key//2 and (key % 2 != a % 2) == (cable < 0),
              "wrong mechanical sign")
    check(len(set(LIVES)) == len({l.tag for l in LIVES}) == 161, "cohort")
    check(sum(l.physical for l in LIVES) == 62 and sum(l.acute for l in LIVES) == 14,
          "probe assignments")
    check(all(e-b >= WINDOW+212 for b, e in zip(cuts(c), cuts(c)[1:])), "short stage")
    return dict(leads=order, cases=[(l.tag, l.phases(c), l.physical, l.acute) for l in LIVES],
                boundaries=c.boundaries, calendar=list(calendar(c.boundaries)),
                forks=neural_points(c.boundaries))
