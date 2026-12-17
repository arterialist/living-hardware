"""Rotated leads in the C3 descriptive table."""
from itertools import permutations

import numpy as np

from scripts.armature_tables import coincidence


def test_rotated_lead_examples():
    # Rig 0, row 179. Both recipient arms activate physical direction 1.
    # The live pointer is 2, while an unrelated donor moves pointer 1.
    expected = np.eye(4, dtype=bool)[[1, 1]]
    signals = dict(stretch=expected, key=expected, dial=np.eye(4, dtype=bool)[[2, 1]])
    assert coincidence(signals, [1, 2, 3, 0]).tolist() == [True, False]
    assert coincidence(signals, [0, 1, 2, 3]).tolist() == [False, True]


def test_singleton_alignment_in_all_wirings():
    signals = np.array([[bool(i & (1 << k)) for k in range(4)] for i in range(16)])
    for wire in permutations(range(4)):
        dial = np.empty_like(signals)
        dial[:, wire] = signals
        events = dict(stretch=signals, key=signals, dial=dial)
        np.testing.assert_array_equal(coincidence(events, wire), signals.sum(1) == 1)
        events["stretch"] = ~signals
        assert not coincidence(events, wire).any()
