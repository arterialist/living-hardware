from itertools import product

import numpy as np
import pytest

from src.rail_body import AXES, GAIN, INITIAL, STEPS, STOPS, TURN, RailBody, apparatus


def test_mechanics_truth_table_and_branches():
    b = RailBody(apparatus(50))
    assert np.array_equal(b.senses.force, [0, 0, 0])
    for cmd in product((-1, 0, 1), repeat=2):
        left, right = b.clone(), b.clone()
        u = left.advance(cmd)
        v = right.advance(cmd)
        np.testing.assert_array_equal(u.substeps, v.substeps)
        np.testing.assert_allclose(u.ctrl, INITIAL[AXES]+np.asarray(cmd)*GAIN)
        assert np.isclose(left.data.time-b.data.time, TURN)
        assert not u.clipped.any()
        assert not np.shares_memory(b.data.qpos, left.data.qpos)
        assert not np.shares_memory(b.gain, left.gain)
        assert np.abs(u.substeps[:, 24:]).max() <= 3.50001
        assert not (u.substeps[:, 12:18] < b.model.jnt_range[:6, 0]).any()
    with pytest.raises(ValueError):
        b.advance([2, 1])
    np.testing.assert_array_equal(b.data.ctrl, INITIAL)


def test_verified_handle_forces_and_disturbance():
    b = RailBody(apparatus(50))
    for _ in range(10):
        b.advance((0, -1))
    assert b.data.ctrl[5] == STOPS[1, 0]
    samples = []
    for sign in (-1, 1):
        a = b.clone()
        u = a.advance((1, 0), external=sign*6.)
        z = u.substeps
        assert z.shape == (STEPS, 30)
        assert not z[:, 10].any()
        assert z[:, 11].min() > .99
        np.testing.assert_allclose(z[:, :2], z[:, 5:7], atol=1e-10)
        np.testing.assert_allclose(z[:, 7], z[:, 8], atol=1e-10)
        assert np.sum((z[:, 5:7] > .1).all(1)) > STEPS//2
        assert sign*u.senses.force[2] > 3.
        samples.append(u.senses)
    assert samples[0].delta[0] < 0 < samples[1].delta[0]
    assert (b.data.qfrc_applied == 0).all()


def test_calibration_bilateral_and_one_pad_counterexample():
    for stiffness in (15., 50., 150.):
        for n in (6, 10):
            b = RailBody(apparatus(stiffness))
            for _ in range(n):
                b.advance((0, -1))
            z = np.vstack([b.advance((1, 0)).substeps for _ in range(5)])
            assert z[-1, 3] > (.007 if n == 6 else .011)
            assert not z[:, 10].any()
            both = (z[:, 5:7] > .1).all(1)
            if n == 6:
                assert not both.any()
            else:
                assert both.mean() > .8


def test_start_outside_fixture_and_conflicting_servo_limits():
    m = apparatus(50)
    for axis, angle in ((0, .15), (0, -.15), (5, .24), (5, 0.)):
        initial = INITIAL.copy()
        initial[axis] = angle
        with pytest.raises(ValueError, match="initial servo"):
            RailBody(m, initial)
        b = RailBody(m)
        if axis == 0:
            b.data.qpos[0] = angle  # synthetic test of incompatible constraints
            with pytest.raises(ValueError, match="do not intersect"):
                b.advance([0, 0])
            assert np.array_equal(b.data.ctrl, INITIAL)
