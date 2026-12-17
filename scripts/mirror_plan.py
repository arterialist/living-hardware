"""A6a. Fixed inventory, entirely outside the neural and mechanical clocks."""
from dataclasses import dataclass
from itertools import permutations, product

from scripts.mirror_record import World
from src.indicator_body import check
from src.mirror import VARIANTS
from src.mirror_body import Rig

SEEDS = (11, 23, 44, 77, 101)
TICKS = 24000
LATE = TICKS//2
CABLES = tuple((a*i, b*j) for a, b in permutations((1, 2)) for i, j in product((-1, 1), repeat=2))
RESTRICTED = ("first_only", "first_swapped", "second_only", "second_swapped")
COUPLED = ("root", "sender", "free", "split", "double")
OFFLINE = ("ghost", "unrelated")


@dataclass(frozen=True)
class Trial:
    kind: str
    variant: str
    wire: int
    side: int

    @property
    def name(self):
        return f"{self.kind}-{self.variant}-{self.wire}-{self.side}"

    @property
    def world(self):
        z = self.side
        return World(CABLES[self.wire], (z, 1-z if self.kind == "split" else z))

    def birth(self, seed):
        offset = {"root": 1000000, "sender": 2000000, "unrelated": 3000000}
        return seed+offset.get(self.kind, 0)

    @property
    def acute(self):
        return self.kind == "free" and self.variant in ("intact", "first_only", "second_only")

    @property
    def dense(self):
        return self.kind in ("sender", "root") or (
            self.kind == "free" and self.variant == "intact" and self.side == 0)


def rig(code):
    check(type(code) is int and code in (0, 1), "invalid environment")
    return Rig(posts=bool(code))


def design(seed):
    check(seed in SEEDS and type(seed) is int, "unlisted birth")
    i = SEEDS.index(seed)
    yield Trial("root", "intact", (5*i+3) % 8, i % 2)
    yield Trial("sender", "intact", (3*i+2) % 8, 1-i % 2)
    for mode, wire, side in product(VARIANTS, range(8), range(2)):
        yield Trial("free", mode, wire, side)
    for mode, wire, side in product(RESTRICTED, range(8), range(2)):
        yield Trial("split", mode, wire, side)
    for wire in range(8):
        yield Trial("double", "intact", wire, 0)
        for k, side in product(OFFLINE, range(2)):
            yield Trial(k, "intact", wire, side)


def inventory(seed):
    trials = tuple(design(seed))
    check(len(trials) == len(set(t.name for t in trials)) == 378, "cohort size")
    check(sum(t.acute for t in trials) == 48, "matched trials")
    return trials


def sign_map(wiring):
    cells = []
    for i in range(4):
        w = wiring[i//2]
        cells.append((abs(w)-1)*2 + ((i % 2) ^ int(w < 0)))
    return tuple(cells)
