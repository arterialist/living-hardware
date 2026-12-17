"""A6b playback must use the actual sensor time, controls and registration order."""
from base64 import b64decode

import numpy as np
import pytest

from scripts.mirror_playback import array, event_key, geometry, samples, select
from scripts.mirror_record import D, step
from src.mirror_body import Follower, Rig, model


def decoded(field):
    return np.frombuffer(b64decode(field["data"]), dtype=field["dtype"]).reshape(field["size"])


def test_six_joint_time_and_fixture():
    m = model(Rig(True, spacing=.095))
    b = Follower(m)
    shapes = {g["name"]: g for g in geometry(m)["shapes"]}
    assert shapes["post1"]["xyz"] == [.095, -.399, .4]
    raw = np.empty((240, D))
    enc = []
    for t in range(120):
        enc.append(b.encoders())
        step(b, np.array([t < 50, False, False, t >= 50]), raw, 2*t, [])
    x = np.stack(enc)
    packet = samples(m, b.birth[-2, :6], raw, x)
    assert np.array_equal(x, decoded(packet["angle"]))
    assert np.array_equal(decoded(packet["pose"])[1:], raw[:-2:2, :6])
    assert not np.array_equal(decoded(packet["pose"])[1:], raw[1:-2:2, :6])
    x[12, 1] += 1
    with pytest.raises(ValueError, match="pose alignment"):
        samples(m, b.birth[-2, :6], raw, x)


def test_no_lossy_storage():
    with pytest.raises(ValueError, match="lossy export"):
        array(np.array([.1]), "<i2")


def example(witness=False, paired=False, opportunity=True):
    return dict(initial=dict(certified=paired, both=paired), receipts=[dict(
        scene="oppose", diagnostic=witness, discord=opportunity)])


def test_registered_order():
    simple = example()
    strict = example(True)
    complete = example(True, True)
    assert select([strict, simple, complete, complete]) == [2, 0]
    assert select([example(opportunity=False), simple, strict, strict]) == [2, 1]
    assert select([complete]) == [0]
    events = [dict(diagnostic=good, discord=changed, start=t) for t, good, changed in
              [(510, False, True), (1000, True, True), (3120, True, True)]]
    assert max(events, key=lambda e: event_key(e, 510)) == events[1]
