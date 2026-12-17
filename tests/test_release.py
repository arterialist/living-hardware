"""Integrator sensitivity controls, synthetic geometry and an excluded placement."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.armature_trace import run
from scripts.calibrate_armature import pulse
from scripts.release_check import exact, inventory, results, stable
from scripts.release_dynamics import (
    FACTORS, N, cases, contact_checks, exposure, geometry, inspect, rig, simulate,
)
from src.controllable_body import Armature, filtered_model
from src.indicator_body import COIL, CONTACTS, DT, POINT, TIP, Setup

EXCLUDED = Setup(horizontal=.0002)


def test_assignment_and_replication_guard(tmp_path):
    order = list(inventory())
    assert len(order) == len(set(order)) == 30
    assert all(k == 1 for _, _, k in order[:5])
    assert sum(len(set(cases(bool(s)))) for i, s, k in order) == 640
    assert sum(k*N*len(set(cases(bool(s)))) for i, s, k in order) == 1644000
    with pytest.raises(ValueError, match="order"):
        results({})
    path = tmp_path/"input"
    stamp = exact(path, {"source": "A"}, True)
    assert exact(path, {"source": "A"}, False) == stamp
    with pytest.raises(ValueError, match="changed"):
        exact(path, {"source": "B"}, False)


def test_edges_and_center():
    center = np.array([[.012, 0, 0], [.013, .014, 0], [.011, .012, .012]])
    base = np.zeros_like(center)
    half = np.ones_like(center)*.01
    unit = np.broadcast_to(np.eye(3), (3, 3, 3))
    d, pos, normal, exc = geometry(center, base, unit, half, TIP)
    np.testing.assert_allclose(d, [.002-TIP, .005-TIP, .003-TIP])
    np.testing.assert_allclose(normal[1], [-.6, -.8, 0])
    np.testing.assert_allclose(pos[0], [.0075, 0, 0])
    assert exc.sum(1).tolist() == [1, 2, 3]
    for bad in (base, half):
        with pytest.raises(ValueError, match="inside"):
            geometry(bad, base, unit, half, TIP)


def test_reversed_force_friction_simultaneous_keys_and_ties():
    # Two opposite box faces on x. One contact lists the fingertip first.
    # Both keys' slide axes point along y, so only tangential force moves them.
    model = SimpleNamespace(jnt_axis=np.tile([0., 1., 0.], (10, 1)), opt=SimpleNamespace(timestep=DT),
                            geom_size=np.ones((3, 3))*.01, jnt_range=np.tile([-1., 1.], (10, 1)))
    body = SimpleNamespace(tip=0, keys=(1, 2), model=model)
    x = np.zeros((4, 48))
    x[[0, 3], 14] = 2.
    x[:, CONTACTS] = [2, 1, 0, 2]
    c, g = [], []
    for t, f in ((0, 1.), (1, 0.), (3, 1.)):
        for sign in ([1., -1.] if f else [1.]):
            order = (0, 1) if sign == 1 else (2, 0)
            c.append((t, *order, f, f, .2*f, 0., 0., TIP*sign, 0., 0.))
            g.append(((TIP+.01)*sign, 0., 0., *np.eye(3).ravel(), 1., 0., 0.))
    constraint = np.zeros((4, 4))
    constraint[[0, 3], :2] = [.2, -.2]
    data = dict(samples=x, contacts=np.array(c), geometry=np.array(g), constraint=constraint)
    d = contact_checks(body, data)
    assert d["peak"]["tick"] == 0 and d["peak"]["key"] == 0
    assert d["peak"]["pair_ties"] == d["peak"]["peak_ties"] == d["multiple"] == 2
    assert d["axial_impulse"][:2] == [.4*DT, -.4*DT]
    constraint[0, 1] *= -1
    with pytest.raises(ValueError, match="projected force"):
        contact_checks(body, data)
    x[3, 14] -= .1
    with pytest.raises(ValueError, match="gauge"):
        contact_checks(body, data)
    assert exposure(np.array([True, False, True]), DT) == dict(
        first=0, last=2, duration=.004, rises=2)


def test_contact_identity_and_amplitude():
    def trial(force, key=2, kind="edge"):
        return dict(peak_N=force, peak=dict(key=key, kind=kind) if force else {})
    def compare(a, b):
        return stable({(0, 8): a, (250, 8): b})
    assert compare(trial(8.), trial(8.3))
    for alt in (trial(8., 1), trial(8., kind="face"), trial(8.5), trial(0.)):
        assert not compare(trial(8.), alt)
    assert not compare(trial(0.), trial(0.))
    assert not compare(trial(10.), trial(10.01))
    assert not compare(trial(5.), trial(5.01))


@pytest.mark.parametrize("factor,shift", [(r, 0) for r in FACTORS]+[(8, -250), (8, 250)])
def test_impulse_and_latch(factor, shift):
    reference = run(Armature(filtered_model(EXCLUDED)), pulse(0))
    b = rig(EXCLUDED, shift, factor)
    data = simulate(b, reference, factor)
    summary = inspect(b, reference, factor, "single-0-180", data)
    assert summary["steps"] == N*factor and summary["contacts"]
    x = data["samples"]
    assert x[0, POINT].any()
    actual = x[:, COIL].copy()
    if factor > 1:
        for wrong in (np.roll(x[:, 6:10], 1, axis=0), np.roll(actual, factor, axis=0),
                      np.repeat(reference["samples"][:, COIL], factor, axis=0)):
            x[:, COIL] = wrong
            x[:, 35:39] = wrong
            data["applied"][:] = .7*wrong
            with pytest.raises(ValueError, match="latch"):
                inspect(b, reference, factor, "single-0-180", data)
    else:
        x[N//2, 14] += 1.
        with pytest.raises(ValueError, match="replication"):
            inspect(b, reference, factor, "single-0-180", data)


def test_c3_sources_are_bound(tmp_path):
    from scripts.calibrate_armature import canonical, fingerprint
    from scripts.release_check import ROOT, assignment

    assert canonical(assignment(ROOT)) == canonical(fingerprint())
    (tmp_path/"FREE_MOVEMENT.md").write_text("tamper")
    with pytest.raises(ValueError, match="source mismatch"):
        assignment(tmp_path)


def test_native_and_common_times_and_evidence():
    reference = run(Armature(filtered_model(EXCLUDED)), pulse(0)+pulse(2))
    b = rig(EXCLUDED, 0, 8)
    data = simulate(b, reference, 8)
    def check():
        return inspect(b, reference, 8, "mix-5", data)
    d = check()
    assert len(d["fields"]) == len(data)
    assert d["witness"]["indices"] == [0, 179*8, 4799]
    assert d["seconds"]["first_load"] == d["load"]*DT/8
    assert d["seconds"]["counted_load"] == d["sensor_first"]*DT
    assert d["relative_s"]["peak"] == (d["peak"]["tick"]-1440)*DT/8
    assert d["motion_error"] <= 1e-12
    for key, idx in (("start", 0), ("start", 15), ("start", -5), ("end", 0),
                     ("end", 2), ("end", 17), ("end", -8)):
        tmp = data[key][idx]
        data[key][idx] += .25
        with pytest.raises(ValueError, match="boundaries"):
            check()
        data[key][idx] = tmp


def test_invalid_contact_addresses_rejected():
    src = run(Armature(filtered_model(EXCLUDED)), pulse(0))
    body = rig(EXCLUDED, 0, 2)
    trace = simulate(body, src, 2)
    assert len(trace["contacts"])
    for idx, invalid in ((0, .1), (0, -1), (0, 2*N), (1, .1), (2, .1),
                         (1, -1), (2, body.model.ngeom)):
        field = trace["contacts"]
        original = field[0, idx]
        field[0, idx] = original+.1 if invalid == .1 else invalid
        with pytest.raises(ValueError, match="address"):
            contact_checks(body, trace)
        field[0, idx] = original


def test_failure_retains_offending_trace(tmp_path, monkeypatch):
    from scripts import release_check as driver
    body = rig(EXCLUDED, 0, 2)
    base = Armature(filtered_model(EXCLUDED))
    records = iter(run(base.branch(), pulse(i)) for i in (0, 1))
    monkeypatch.setattr(driver, "recorded", lambda *args: next(records))
    original = driver.simulate
    def broken(*args):
        trace = original(*args)
        if trace["samples"][2, 29] > 0.:
            trace["contacts"][0, 1] = -.5
        return trace
    monkeypatch.setattr(driver, "simulate", broken)
    with pytest.raises(ValueError, match="address"):
        driver.panel(None, tmp_path, "record", "artificial", body, 0, 0, 2)
    folder = tmp_path/"failed-record-artificial"
    metadata = driver.read(folder/"attempt.json")
    assert metadata["trial"] == "single-1-180"
    assert list(metadata["completed"]) == ["single-0-180"]
    with np.load(folder/"trace.npz", allow_pickle=False) as f:
        assert f["contacts"][0, 1] == -.5
    assert not (tmp_path/"artificial.json").exists()
