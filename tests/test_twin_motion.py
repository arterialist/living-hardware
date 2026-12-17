"""Exploratory human shortcut. No experiment, animal or registered split is opened."""
from fractions import Fraction

import numpy as np

from scripts.twin_motion import RULES, SAMPLES, aggregate, compare, features


def samples(levels):
    return np.repeat(levels, 10)


def test_leave_then_reenter():
    observed = samples([0, 72, 73, 74, 0, -73, 0, -74, 0, 73])
    alt, count, longest, dwell, travel, regularity = features(observed)
    assert (alt, count, longest, dwell) == (2, 4, 2, 5)
    assert travel == 2*(74+73+74)+73
    assert regularity == Fraction(7**2, 3*(9+4+4))
    assert features(observed) == features(-observed)
    assert compare(features(observed), features(-observed)) == [0]*len(RULES)
    assert features(samples([0, 72, -72])) == (0, 0, 0, 0, 216, None)
    assert compare(features(observed), features(np.zeros(len(observed)))) == [1]*5+[0]


def test_worlds_keep_their_birth_pair():
    v = np.zeros((128, 2, len(SAMPLES), len(RULES)), np.int8)
    v[:32, :, 0, 0] = 1
    v[32:64, :, 0, 0] = -1
    v[64:96, 0, 0, 0] = 1
    score = aggregate(v)["10"]["reversals"]
    assert score["blocks"] == [1, 0, .75, .5]
    assert (score["live"], score["both"], score["ties"]) == (96, 32, 96)
    assert score["mean"] == .5625
