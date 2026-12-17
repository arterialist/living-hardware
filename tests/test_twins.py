"""None of these fixtures uses an enrolled stimulus or observation."""
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np

from scripts.mirror_exchange import instrument, taps
from scripts.twin_plan import Case, FRESH, PAIRS, inventory
from scripts.twin_score import calibrated, direction_check, effects, x_result
from scripts.verify_mirror_exchange import check_fixture
from src.mirror import mirror


def test_inventory_only():
    assert len(PAIRS) == len({p.name for p in PAIRS}) == 168
    assert len(FRESH) == len(set(FRESH)) == 128
    for start in range(0, 128, 32):
        strata = Counter((p.posts, p.polarity, p.cue, p.source, p.axis)
                         for p in PAIRS[start:start+32])
        assert len(strata) == 32
    for pair in PAIRS:
        ordered = inventory(pair)
        assert len(ordered) == 25 and sum(j.exchange for j in ordered) == 4
        for scene, split, rev in product(("agree", "oppose"), (False, True), (False, True)):
            a, b = [Case(pair, scene, side, split, rev) for side in range(2)]
            assert a.variant == b.variant
            assert a.world.live[pair.axis] == 0 and b.world.live[pair.axis] == 1
            assert a.world.live[1-pair.axis] == split
            assert a.world.cable[pair.source] == b.world.cable[pair.source]
            assert (a.world.cable == b.world.cable) == (scene == "agree")
            for j in (a, b):
                assert j.donor == (0 if scene == "agree" else 1-j.side)


def test_exchange_reverses_next_target():
    for case, direction in product((0, 1), repeat=2):
        check_fixture(case, bool(direction))
    p = mirror(9064, "second_only")
    inst = instrument(p)
    assert len(p.graph.cells) == 1031
    assert len(inst.p.graph.cells) == 1046
    assert len(inst.delayed) == 36 and not set(inst.delayed).intersection(inst.selected)
    assert len(taps(inst)) == 25
    assert all(p.graph.inputs[i][k].delay == 21 for i, k in p.trust_ports)
    assert all(inst.p.graph.inputs[i][k].delay == 19 for i, k in p.trust_ports)


def test_gate_interval():
    for prior in (Fraction(0), Fraction(3, 7), Fraction(1, 2), Fraction(36, 49), Fraction(1)):
        outcome = [prior*49/64+y*Fraction(15, 64) >= Fraction(9, 16) for y in (0, 1)]
        assert (outcome == [False, True]) == (Fraction(3, 7) <= prior < Fraction(36, 49))


def test_only_the_other_lead_earns_transfer():
    for pair in PAIRS[:32]:
        table = np.zeros((5, 2, 4), int)
        x, y = 2*pair.target, 2*pair.source
        table[x:x+2] = 5*np.eye(4, dtype=int)[effects(pair, "oppose")]
        assert calibrated(pair, "oppose", table)
        assert not calibrated(pair, "agree", table)
        table[x, 1] = 4
        assert not calibrated(pair, "oppose", table)
        assert x_result(pair, dict(action=x, net=-1)) == -1
        assert x_result(pair, dict(action=y, net=1)) == 0
        assert x_result(pair, dict(action=-1)) == 0
        support = np.zeros((4, 2), int)
        support[x, 0] = 1
        step = dict(response=dict(action=x, net=1, license=support, trust=[5, 4],
                                  effective=True, sustained=True))
        assert direction_check(pair, step, 0)
        assert not direction_check(pair, step, 1)
        support[y, 0] = 1
        assert not direction_check(pair, step, 0)
