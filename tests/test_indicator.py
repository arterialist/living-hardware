"""Engineering checks of the spring instrument. No learning or hardware."""
from itertools import permutations, product

import numpy as np
import pytest

from scripts.calibrate_indicator import ARM_AND_KEYS, DRIVE, Recorder, correct, endpoint
from src.indicator_body import (
    COUNT, DT, GAIN, MOMENT, STEPS, Instrument, Setup, encode, mechanics, muscle, plane, plugs,
)


@pytest.fixture(scope="module")
def birth():
    return Instrument(mechanics())


def test_opposition_sign_solver_and_physical_wires():
    for flip in product((-1, 1), repeat=2):
        for order in permutations((1, 2)):
            cable = np.multiply(flip, order)
            for cmd in product((0, 1), repeat=4):
                expected = np.zeros(2)
                for i, axis in enumerate(order):
                    expected[axis-1] = flip[i]*(cmd[2*i+1]-cmd[2*i])*MOMENT[axis-1]
                np.testing.assert_array_equal(muscle(cmd, cable), expected)
    for wire in permutations(range(4)):
        np.testing.assert_array_equal(np.asarray(wire)[plugs(wire)], range(4))
    for cable in ((1, 1), (2, -2), (2., 1.), (1, 0)):
        with pytest.raises(ValueError):
            muscle([0]*4, cable)
    for cable in ((0, 2), (0, 1, 2, 4), (3, 2, 1, 1)):
        with pytest.raises(ValueError):
            plugs(cable)
    with pytest.raises(ValueError):
        muscle([1, 2, 0, 0])


def test_force_gauge_and_indicator_transduction(birth):
    for i in range(4):
        a = birth.branch()
        exposure = a.advance(DRIVE[i])
        samples, contacts = exposure.samples, exposure.contacts
        assert contacts.size and correct(endpoint(exposure.sensors), i, tuple(range(4)))
        assert np.all(contacts[:, 1] == a.tip) and np.all(contacts[:, 2] == a.keys[i])
        pressure = np.bincount(contacts[:, 0].astype(int), contacts[:, 3], minlength=STEPS)
        np.testing.assert_allclose(pressure, samples[:, 14], rtol=0, atol=1e-14)
        projected = contacts[-1, 4:7]@plane()[i]
        assert projected > 0 and abs(a.data.qfrc_constraint[6+i]-projected) < 1e-13
        assert contacts[-1, 0] == STEPS-1
        np.testing.assert_array_equal(samples[:-1, 6:10], samples[1:, 39:43])
        np.testing.assert_array_equal(samples[:, 35:39], samples[:, 39:43])
        np.testing.assert_allclose(a.data.qfrc_actuator[10:], GAIN*samples[-1, 39:43],
                                   atol=1e-15, rtol=0)
        # Removing active current lets the passive elements unload.
        assert a.advance(DRIVE[4]).sensors[14] == 0


def test_branch_during_contact_and_cable_swap(birth):
    a = birth.branch()
    a.advance(DRIVE[1])
    b, copy = a.branch(), a.branch()
    assert not np.shares_memory(a.data.qpos, b.data.qpos)
    assert not np.shares_memory(a.data.ctrl, b.data.ctrl)
    t = b.data.time
    x = a.advance(DRIVE[3])
    assert b.data.time == t
    y = copy.advance(DRIVE[3])
    z = b.advance(DRIVE[3], wire=(2, 0, 3, 1))
    for item in vars(x):
        np.testing.assert_array_equal(getattr(x, item), getattr(y, item))
    assert abs(b.data.time-t-STEPS*DT) < 1e-12
    np.testing.assert_array_equal(x.contacts, z.contacts)
    np.testing.assert_array_equal(x.samples[:, ARM_AND_KEYS], z.samples[:, ARM_AND_KEYS])
    assert not np.array_equal(x.sensors, z.sensors)
    assert not a.sensors.flags.writeable


def test_offer_and_disconnected_motor_do_not_leak(birth):
    hold, listen, tapped = (birth.branch() for _ in range(3))
    a = hold.advance(DRIVE[4])
    b = listen.advance(DRIVE[3], connected=False)
    c = tapped.advance(DRIVE[0], connected=False, tap=[0, 1, 0, 0])
    np.testing.assert_array_equal(a.samples, b.samples)
    np.testing.assert_array_equal(c.samples[:, :6], a.samples[:, :6])
    assert not c.contacts.size and not c.torque.any()
    assert endpoint(c.sensors) == dict(key=[1], dial=[1], touch=False, posture=[])
    np.testing.assert_array_equal(tapped.advance(DRIVE[4]).sensors,
                                  hold.advance(DRIVE[4]).sensors)


def test_units_contacts_and_invalid_inputs(birth):
    probe = np.array([COUNT]*6+[1e-5]*4+[COUNT]*4+[.01])
    np.testing.assert_array_equal(encode(probe), 1)
    with pytest.raises(ValueError):
        encode(probe*np.nan)
    with pytest.raises(ValueError):
        encode(-probe)
    with pytest.raises(ValueError):
        Setup(arm_spring=-1)
    with pytest.raises(ValueError):
        birth.branch().advance(DRIVE[2], tap=[10.]*4)
    a = birth.branch()
    r = Recorder(birth)
    x = a.advance(DRIVE[2])
    assert r.add(x, "positive", command=2, prior=birth.birth)["correct"]
    x.samples[2, 40] = .20
    with pytest.raises(ValueError, match="wrong transducer"):
        r.add(x, "broken")
