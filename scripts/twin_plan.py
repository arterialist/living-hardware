"""A6b. Fixed, paired physical worlds and same-phase autonomous recordings."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts.mirror_plan import SEEDS, TICKS
from scripts.mirror_record import World
from src.indicator_body import check
from src.mirror_body import Rig

FRESH = tuple(range(8_100_000, 8_100_128))
DEADLINE = 2400
ENDPOINT = 168


@dataclass(frozen=True)
class Pair:
    seed: int
    source: int
    axis: int
    polarity: int
    cue: int
    posts: bool

    def __post_init__(self):
        check(self.axis in (0, 1) and self.source in (0, 1) and
              self.polarity in (-1, 1) and self.cue in (-1, 1), "invalid preparation")

    @property
    def name(self):
        return f"{self.seed}-source{self.source}-target{self.axis}-posts{int(self.posts)}"

    @property
    def target(self):
        return 1-self.source

    @property
    def rig(self):
        return Rig(posts=self.posts)

    def cable(self, which):
        x = self.polarity*(self.axis+1)*(1-2*which)
        y = self.cue*(2-self.axis)
        return (y, x) if self.source == 0 else (x, y)


def pairs():
    table = tuple(product((0, 1), (0, 1), (-1, 1), (-1, 1), (False, True)))
    rng = np.random.default_rng(420607)
    order = np.concatenate([rng.permutation(len(table)) for _ in range(4)])
    independent = [Pair(s, *table[int(i)]) for s, i in zip(FRESH, order, strict=True)]
    anchors = [Pair(s, lead, axis, 1-2*((i+lead+int(post)) % 2),
                    1-2*((axis+i+int(post)) % 2), post)
               for i, s in enumerate(SEEDS)
               for lead, axis, post in product((0, 1), (0, 1), (False, True))]
    return tuple(independent+anchors)


PAIRS = pairs()


@dataclass(frozen=True)
class Case:
    pair: Pair
    scene: str
    side: int
    split: bool = False
    reverse: bool = False

    @property
    def variant(self):
        if self.scene in ("record", "all", "open"):
            return {"record": "no_return", "all": "intact", "open": "no_reliability"}[self.scene]
        return ("first" if not self.pair.source else "second")+(
            "_swapped" if self.reverse else "_only")

    @property
    def world(self):
        # The X positions occupy fixed slots A and B. Cross the two Y
        # wires independently. Only X changes polarity between the twins.
        wire = [self.side]*2
        if self.split:
            wire[1-self.pair.axis] = 1-self.side
        which = 0 if self.scene == "agree" else self.side
        return World(self.pair.cable(which), tuple(wire))

    @property
    def name(self):
        return "-".join((self.scene, str(self.side), "split" if self.split else "tied",
                         "reverse" if self.reverse else "direct"))

    @property
    def seed(self):
        return self.pair.seed+(10_000_000 if self.scene == "foreign" else 0)

    @property
    def kind(self):
        return "ghost" if self.scene == "ghost" else "twins"

    @property
    def donor(self):
        if self.scene == "record":
            return None
        return 0 if self.scene == "agree" else 1-self.side

    @property
    def exchange(self):
        return self.scene in ("oppose", "agree") and not self.split and not self.reverse

    @property
    def dense(self):
        return False

    @property
    def acute(self):
        return False


def inventory(pair):
    cases = [Case(pair, "record", j) for j in range(2)]
    cases += [Case(pair, a, j, c, r) for a, j, c, r in
              product(("oppose", "agree"), (0, 1), (False, True), (False, True))]
    cases += [Case(pair, scene, j) for scene, j in product(("all", "open", "foreign"), range(2))]
    cases.append(Case(pair, "ghost", 0))
    check(len(cases) == len({c.name for c in cases}) == 25, "inventory")
    return tuple(cases)
