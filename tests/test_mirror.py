"""Detached circuit fixtures. None supplies a study observation."""
from fractions import Fraction

import numpy as np
import pytest

from scripts.mirror_neural import decisions, ledger, prefix, retrieval
from scripts.verify_mirror import electrical
from scripts.verify_mirror_paths import witness
from src.mirror import VARIANTS, mirror, receptors
from src.mirror_audit import audit, ports


def test_sensor_contract():
    a = np.array([-128, 127], np.int8)
    x = receptors(a, a, False)
    np.testing.assert_array_equal(x[0], [16, 0, 0, 127/8]*2+[0])
    p = mirror(8259)
    x = np.vstack((receptors([-72, 72], [-73, 73], True),
                   receptors([0, -2048], [2047, 0], False)))
    np.testing.assert_array_equal(p.graph.compile().run(x).spikes(p.sensors),
                                  [[0, 0, 0, 0, 1, 0, 0, 1], [0, 0, 1, 0, 0, 1, 0, 0]])
    for bad in ([2048, 0], [-2049, 0], [0], [1.5, 0.]):
        with pytest.raises(ValueError):
            receptors(bad, bad, True)
    with pytest.raises(ValueError):
        receptors([0, 0], [0, 0], 1)


def test_acute_boundaries_and_reversals():
    for j in (0, 1):
        for alt in (False, True):
            witness(j, alt)


def test_binary64_disagrees_near_exact_rational_boundary():
    sequence = "101101000101100010011101100101110110001010100111010011101101001"
    real, w, values = Fraction(1, 2), .375, []
    for y in map(int, sequence):
        real = (9*real+7*y)/16
        read = w+.25*(1.75*y-w)
        w = read-.25*read
        values.append(read)
    assert read == 9/16 and real < Fraction(9, 16)
    d = dict(efficacy=np.array(values)[:, None], gains=np.array([.25]),
             releases=np.ones((len(values), 1), bool), payment_at=3*np.arange(len(values)),
             teachers=np.array(list(map(int, sequence)))[:, None])
    assert decisions(d)["decision_errors"].tolist() == [[186, 0, 9]]


@pytest.mark.parametrize("variant", VARIANTS)
def test_wiring_and_payments(variant):
    p = mirror(8259, variant)
    assert len(p.graph.cells) == (1076 if variant == "delayed" else 1031)
    assert sum(map(len, p.graph.inputs)) == (3668 if variant == "delayed" else 3623)
    x = electrical(8259).reshape(-1, 9)
    y = p.graph.compile().run(x, trace=ports(p))
    signals = audit(p, x, y.packed, y.trace)
    history = ledger(p, x, y)
    if variant == "frozen":
        assert (history["efficacy"] == .5).all()
        assert (history["gains"] == 0).all()
    assert not len(decisions(history)["decision_errors"])
    if variant == "no_initiative":
        assert not len(signals.starts)


def test_corruption_and_timing_of_both_projection_cuts():
    from types import SimpleNamespace

    p = mirror(6831)
    rng = np.random.default_rng(6831)
    x = np.zeros((10209, 9), np.float32)
    counts = rng.integers(-200, 201, (len(x), 4))
    x[0, -1] = 1.
    x[:, :-1:2] = np.maximum(-counts, 0)/8
    x[:, 1:-1:2] = np.maximum(counts, 0)/8
    rt = p.graph.compile().run(x, trace=ports(p))
    sig = audit(p, x, rt.packed, rt.trace)
    z = SimpleNamespace(currents=x, packed=rt.packed, action=rt.spikes(p.bout), live=counts)
    prefix(p, z, rt, 4732)
    forks = retrieval(p, z, sig, rt)["acute"]
    assert np.any(forks[forks[:, 1] == 3, 6] >= 0)
    broken = rt.packed.copy()
    broken[100, -1] |= 128
    for invalid in (broken, broken.astype(int), broken[:, :-1], np.column_stack((broken, broken))):
        with pytest.raises(ValueError, match="raster"):
            audit(p, x, invalid)
    corrupt = rt.packed.copy()
    corrupt[401, 20] ^= 4
    with pytest.raises(ValueError):
        audit(p, x, corrupt)
    altered = rt.trace.copy()
    altered[400, 1, 6] += 1.
    with pytest.raises(ValueError):
        audit(p, x, rt.packed, altered)
