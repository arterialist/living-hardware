"""Electrical and physical integrity on an excluded placement, no agent."""
from copy import deepcopy

import numpy as np
import pytest

from scripts import calibrate_armature as c
from scripts.armature_trace import (
    ACT, ARM_KEY_COLS, COIL, COMMAND, SUPPORT, arm_wiring, decode, inspect, merge, run, snapshot,
)
from src.controllable_body import AXES, TAU, UNITS, Armature, Leads, filtered_model
from src.indicator_body import COUNT, DT, MOMENT, Setup, muscle


@pytest.fixture(scope="module")
def body():
    return Armature(filtered_model(Setup(horizontal=.0002)))


def test_impulse_and_causality(body):
    x = np.zeros((91, 4), np.uint8)
    x[2, 2] = 1
    a, b = run(body.branch(), x), run(body.branch(), np.zeros_like(x))
    s, quiet = a["samples"], b["samples"]
    np.testing.assert_array_equal(s[:2], quiet[:2])
    np.testing.assert_array_equal(s[:3, :48], quiet[:3, :48])
    np.testing.assert_array_equal(s[:4, :14], quiet[:4, :14])
    assert not np.array_equal(s[4, :6], quiet[4, :6])
    assert s[3, 32] < 0
    expected = -MOMENT[1]*(1-np.exp(-DT/TAU))*np.exp(-np.arange(len(s)-3)*DT/TAU)
    np.testing.assert_allclose(expected, s[3:, 32], atol=1e-15, rtol=1e-15)
    report = inspect(body, a)
    assert report["absolute_work"] > 0 and report["filter_error"] < 1e-14


@pytest.mark.parametrize("cable", c.CABLES)
def test_wiring(body, cable):
    branch = body.branch()
    branch.leads = Leads(cable)
    x = np.random.default_rng(934).integers(2, size=(87, 4), dtype=np.uint8)
    out = run(branch, x)
    inspect(branch, out, cable)
    u = np.array([muscle(v, cable) for v in x])
    np.testing.assert_array_equal(out["samples"][:, COMMAND], u)
    np.testing.assert_array_equal(arm_wiring(x, cable), u)


def test_continuation(body):
    a = body.branch()
    x = np.zeros((433, 4), np.uint8)
    x[:216, 0] = 1
    full = run(body.branch(), x)
    first = run(a, x[:164])
    anchor = snapshot(a)
    second = run(a.branch(), x[164:])
    c.same(full, merge(first, second), "unchanged")
    assert full["contacts"].size
    assert second["activation"][0] < -1
    opposition = x[164:].copy()
    opposition[52:] = 1
    altered = run(a.branch(), opposition)
    c.same(altered, second, "opponent sum", electrical=False)
    np.testing.assert_array_equal(anchor, snapshot(a))
    before = full["samples"][:, :14]
    angle = np.vstack([before, full["final"]])[:, AXES]
    power = full["samples"][:, [29, 32]]*np.diff(angle, axis=0)
    out = inspect(a, full)
    assert out["net_work"] == pytest.approx(power.sum())
    assert out["absolute_work"] == pytest.approx(np.abs(power).sum())


def test_switch_controls(body):
    lead = (2, 0, 3, 1)
    a = body.branch()
    a.leads = Leads(wire=lead)
    x = np.zeros((313, 4), np.uint8)
    x[:217, 1] = 1
    donor = run(a.branch(), x)
    driven = np.roll(x, 2, axis=1)
    reference = run(a.branch(), driven)
    joined = np.random.default_rng(978).integers(2, size=x.shape, dtype=np.uint8)
    tape = np.vstack([donor["before"][6:10], donor["samples"][:-1, 6:10]])
    z = run(a.branch(), driven, joined, tape)
    np.testing.assert_array_equal(z["samples"][:, ARM_KEY_COLS],
                                  reference["samples"][:, ARM_KEY_COLS])
    assert np.any(z["samples"][:, COIL] != reference["samples"][:, COIL])
    inspect(a, z, wire=lead)
    z["external"][:] = donor["samples"][:, 6:10]
    with pytest.raises(ValueError, match="coil routing"):
        inspect(a, z, wire=lead)


def test_alignment_and_validation(body):
    x = np.zeros((50, 4), np.uint8)
    x[:, 1] = 1
    z = run(body.branch(), x)
    for col in (COMMAND.start, ACT.start, 29, int(SUPPORT[0])+29, COIL.start, 52, 56):
        case = deepcopy(z)
        case["samples"][3, col] += .125
        with pytest.raises(ValueError):
            inspect(body, case)
    with pytest.raises(ValueError):
        run(body.branch(), x*2)
    with pytest.raises(ValueError):
        run(body.branch(), x, np.full_like(x, 2))
    with pytest.raises(ValueError):
        run(body.branch(), x, external=np.full(x.shape, .037))
    with pytest.raises(ValueError):
        Leads(wire=[0, 0, 1, 2])


def test_virtual_sensor_thresholds():
    a = np.zeros((2, 15))
    a[:, 0] = [-32, -33]
    a[:, 3] = [32, 33]
    a[:, 6] = [200, 201]
    a[:, 12] = [78, 79]
    a[:, 14] = [15, 16]
    raw = a*UNITS
    np.testing.assert_array_equal(decode(raw), a)
    for key, b in c.levels(raw).items():
        assert not b[0].any() and b[1].any(), key
    assert 78*COUNT < .12 < 79*COUNT
    raw[0, 12] = .1202
    assert not c.levels(raw)["dial"][0, 2]

@pytest.mark.parametrize("column, reason", [(14, "gauge"), (15, "motion"), (26, "motion"),
                                            (11, "motion")])
def test_broken_physical_quantity(body, column, reason):
    z = run(body.branch(), np.zeros((91, 4), np.uint8))
    clean = inspect(body, z)
    assert not c.issues(clean)
    z["samples"][36, column] += .7
    observed = inspect(body, z)
    assert reason in c.issues(observed)
    assert c.results({"technical": observed}, stiff=True)["failures"] == {"technical": [reason]}
