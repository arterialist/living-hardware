"""Observer calibration on excluded phases and simple algebra."""
from collections import Counter

import numpy as np
import pytest

from scripts.mirror_tables import breakdown
from scripts.mirror_topology import compare, inspect, projected
from src.mirror import mirror


@pytest.mark.parametrize("mode", ["intact", "first_only", "second_only"])
def test_motor_ancestors(mode):
    p = mirror(9064, mode)
    g, selected = projected(p)
    assert len(g.cells) == 443 and len(p.graph.cells) == 1031
    assert len(selected) == len(set(selected))
    assert sum(map(len, g.inputs)) == 1691
    u = np.zeros((2100, 9), np.float32)
    u[0, -1] = 1
    u[:, :8] = np.random.default_rng(9064).integers(0, 13, (len(u), 8))
    raw = p.graph.compile().run(u)
    assert compare(p, u, raw.packed) == len(u)*len(selected)
    p.graph.connect(p.forecasts[0], p.bout[1], .125)
    with pytest.raises(ValueError, match="different forecast dependency"):
        inspect(p)


def test_extra_correct_movements_per_second():
    a = Counter(queries=160, moves=20, net=10)
    b = Counter(queries=160, moves=10, net=1)
    result = breakdown(a, b)
    assert result["total"] == pytest.approx(9/160)
    assert result["vigor"] == pytest.approx(.3/16)
    assert result["selection"] == pytest.approx(.4*15/160)
    assert breakdown(a, Counter(queries=160))["selection"] is None


def test_error_sums_do_not_overwrite_means():
    from scripts.mirror_bench import PROBES
    from scripts.mirror_tables import measurements
    counts = Counter(queries=10, moves=2, starts=3, predictions=2, positive_bits=4)
    for tag in PROBES:
        counts.update({"brier_"+tag: 4., "powered_"+tag: 1., "present_"+tag: 2.})
    result = measurements(counts)
    assert result["sum_brier_agent"] == 4.
    assert result["brier_agent"] == .25
    assert result["sum_present_agent"] == 2.
    assert result["present_agent"] == .5
    assert result["powered_agent"] == .125
