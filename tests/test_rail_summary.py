"""Readout tests use only handcrafted measurements and excluded pilots."""
from copy import deepcopy

import numpy as np
import pytest

from scripts.exp_rail import simulate
from scripts.summarize_rail import (CASES, CUTS, LENGTH, N, compare, coverage, divergence,
                                    domains, mechanics, windows)


@pytest.fixture(scope="module")
def pilot():
    _, z = simulate(896, "load", "intact", phases=(("birth", 0, 12), ("change", 12, 24),
                     ("restore", 24, 36)), anchors=(12,), dense=(0, 11, 12))
    domains(z)
    return z


@pytest.mark.parametrize("field", ["work", "dual", "force", "alternatives", "fork_work",
                                      "fork_idle_force", "fork_cross_dual", "fork_cross_peak",
                                      "fork_idle_clip", "fork_cross_work", "prediction", "cues"])
def test_invalid_domains(pilot, field):
    z = dict(pilot)
    x = z[field].copy()
    if x.dtype.kind in "bu":
        x = x.astype(np.int16)
    x.flat[0] = -1
    z[field] = x
    with pytest.raises(ValueError, match=field):
        domains(z)


def test_measure_all_perturbations(pilot):
    z = deepcopy(pilot)
    z["fork_idle_peak"][0, 1, 0, 1] = 1e6
    z["fork_idle_rail"][0, 1, 0, 3, 0] = -.051
    z["fork_idle_rail"][0, 1, 0, 3, 2] = .05
    result = mechanics(z, "fork_idle_", (slice(None), 1))
    assert result["peak"] == 1e6 and result["max_rail_mm"] == 51
    assert result["outside_rail"] == 1 and result["intervals"] == 2*LENGTH


def test_coverage_and_early_cut():
    group = dict(windows())
    assert len(group["late"]) == 720 and group["late"][0] == 360
    z = dict(choice=np.eye(9, dtype=np.uint8)[np.arange(N) % 9], cues=np.zeros((N, 4), int))
    banks = coverage(z, "arrest")
    for k, b in enumerate(banks):
        assert sum(b["emitted"]) == N and sum(b["received"]) == 599
        assert sum(b["queried"]) == N*(9 if k < 4 else 3)
        assert b["merged"] == (0 if k < 4 else 3)
    assert all(sum(b["received"]) == 0 for b in coverage(z, "no_credit"))
    assert all(sum(b["received"]) == N-1 and not b["plastic"] for b in coverage(z, "frozen"))
    z["choice"].fill(0)
    assert all(sum(b["queried"]) == 0 for b in coverage(z, "zero"))


def test_first_usable_sensor_and_ties():
    x = np.zeros((3, 3, LENGTH, 4))
    x[0, 1, 1, 0] = .25
    x[0, 1, 2, 1] = 1.
    x[1, 2, -1, 1] = 1.
    x[2, 0, 1, 0] = 1.
    assert divergence(x, slice(None)).tolist() == [1, LENGTH-1, LENGTH]
    assert divergence(x >= .5, slice(None)).tolist() == [2, LENGTH-1, LENGTH]


def test_strongest_control_and_acute_dependence():
    def case(v):
        point = dict(dual=.8, max_rail_mm=50., jaw_pulses=1, saturated=0., mapping=v,
                     weighted_mm=v, overlap=v, work=1., load=1.)
        correction = {"all": dict(point, D=v, sign=[v, v], passive_sign=[v, v],
                                  changed_after_cut=.1)}
        return dict(forks={k: deepcopy(correction) for k in CUTS},
                    motion={k: point.copy() for k, _ in windows()},
                    forecast=dict(actual={k: {"brier": {"split": {"all": .125}}}
                                          for k, _ in windows()}))
    group = {k: case(.25) for k in CASES}
    g = group["intact"] = case(.75)
    for k in CUTS[1:]:
        g["forks"][k]["all"]["D"] = .5
    assert compare(group)["correction_pass"] and compare(group)["manipulation_pass"]
    g["forks"]["error"]["all"]["changed_after_cut"] = 0.
    assert not compare(group)["correction_pass"]
    g["forks"]["error"]["all"]["changed_after_cut"] = 1.
    group["reflex"]["forks"]["sham"]["all"]["D"] = .75
    assert not compare(group)["correction"]["controls"]
    group["reflex"]["motion"]["late"]["overlap"] = .5
    group["reflex"]["motion"]["late"]["load"] = .1
    assert not compare(group)["manipulation"]["effort_overlap"]
    group["zero"]["forks"]["sham"]["all"]["max_rail_mm"] = 50.1
    assert not compare(group)["correction"]["rail"] and not compare(group)["manipulation"]["rail"]
