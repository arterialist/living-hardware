"""Prespecified instruments, mechanical rewiring and enrollment. No neural imports."""
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from src.indicator_body import check
from src.looking_glass import Lens

SEGMENT = 24000
TICKS = 3*SEGMENT
RATE = 24
FRAMES = SEGMENT//RATE
DELAY = 7
PULSE = 144
HORIZON = DELAY*RATE
TIMES = (96, HORIZON)
CONTRASTS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
HISTORIC = (11, 23, 44, 77, 101)
CABLES = tuple((a*i, b*j) for a, b in permutations((1, 2)) for i, j in product((-1, 1), repeat=2))
LENSES = (Lens(), Lens(.015, .19, -.45, -1., 6., 3.),
          Lens(-.015, .23, -.44, 1., 6., -3.), Lens(-.042, .213, -.49, 2., 7., 1.5, 84.))
JOBS = dict(cross="ordinary", stay="ordinary", open="no_return", reverse="reversed",
            diffuse="common", vertical="scrambled", horizontal="lateral",
            synchronous="ordinary", still="no_initiative")


@dataclass(frozen=True)
class Trial:
    index: int
    seeds: tuple
    mount: int
    cable: tuple
    flipped: bool

    @property
    def group(self):
        return ("excluded" if self.index < 0 else "anchors" if self.index >= 32 else
                "fresh1" if self.index < 16 else "fresh2")

    @property
    def name(self):
        return self.group+"-"+str(self.seeds[0])

    @property
    def lens(self):
        return LENSES[self.mount]

    @property
    def cables(self):
        return self.cable, self.cable

    def order(self, case):
        check(case in JOBS, "unknown mechanical case")
        initial = int(self.flipped)
        return initial, initial ^ int(case != "stay"), initial

    def wiring(self, case):
        first = np.repeat(np.array(self.order(case), dtype=np.intp), SEGMENT)
        return np.column_stack((first, 1-first))

    def phases(self, case):
        return self.seeds if case != "synchronous" else (self.seeds[0],)*2


def _case(i):
    block, offset = divmod(i, 16)
    run, cable = divmod(offset, 8)
    mount = (cable+run+2*block) % 4
    phases = (8700000+2*i, 8700001+2*i)
    if i >= 32:
        phases = (HISTORIC[i-32], 8800000+i-32)
    return Trial(i, phases, mount, CABLES[cable], bool((run+block+cable//2+cable//4) % 2))


EXCLUDED = Trial(-1, (9064, 9403), 0, (1, 2), False)
TRIALS = tuple(_case(i) for i in range(32+len(HISTORIC)))


def queries():
    return np.arange(0, 3*FRAMES, 50, dtype=np.int32)


def late():
    return np.concatenate([np.arange(start+FRAMES//2, start+FRAMES-DELAY)
                           for start in range(0, 3*FRAMES, FRAMES)])
