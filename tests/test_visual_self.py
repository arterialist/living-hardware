"""Electrical, timing and identifiability controls. All stimuli are excluded."""
import numpy as np
import pytest

from src.visual_self import VARIANTS, currents, visual
from src.visual_audit import audit, graded, taps


def stimulus(size=4):
    frames = np.zeros((84, size), np.uint8)
    frames[:47, :2] = 180
    frames[:, -2:] = (127, 128)
    u = np.zeros((84*24, size+1), np.float32)
    u[:, :-1] = frames.repeat(24, axis=0)
    u[0, -1] = 1
    return frames, u


@pytest.mark.parametrize("variant", VARIANTS)
def test_electrical_reconstruction(variant):
    p = visual(9064, variant, pixels=4)
    f, u = stimulus()
    a = p.graph.compile().run(u)
    sig = audit(p, f, a.packed)
    _, ports = taps(p, sig)
    b = p.graph.compile().run(u, trace=ports)
    assert np.array_equal(a.packed, b.packed)
    assert graded(p, f, a.packed, sig, b.trace) == ports
    if variant == "ordinary":
        # Two passive predictions can miss and recruit a different movement.
        # None of this illumination was caused by a motor. A positive support
        # signal only establishes the electrical mechanism.
        assert sig.credit[61, 4] == 1
        assert np.flatnonzero(sig.omitted[61]).tolist() == [0, 1]
        assert sig.forecast[60, 4, 0] and not sig.forecast[61, 4, 0]
        assert sig.support[61:75, 2].all() and sig.support.sum() == 14
        assert sig.starts[1647, 2]
        assert np.array_equal(a.spikes(p.retina[2:]), np.tile([0, 1], (len(u), 1)))
    if variant in ("no_trace", "frozen", "no_initiative"):
        assert not sig.support.any()
    if variant == "no_initiative":
        assert not a.spikes(p.bout).any()
    changed = a.packed.copy()
    changed[321, p.omitted[0]//8] ^= 1 << (p.omitted[0] % 8)
    with pytest.raises(ValueError, match="spike mismatch"):
        audit(p, f, changed)


def test_reference_on_darkening_and_competing_movements():
    p = visual(9064, pixels=4)
    _, u = stimulus()
    g = p.graph
    ref = g.reference()
    pattern = g.compile().run(u)
    signal = audit(p, u[::24, :-1].astype(np.uint8), pattern.packed)
    _, chosen = taps(p, signal)
    ports = (*chosen, (p.support[2], 0), (p.accepted[2], 0), (p.bout[2], 0))
    a = g.compile().run(u, trace=ports)
    raw = a.spikes()
    expected = np.empty_like(a.trace[:, :, :9])
    for t, x in enumerate(u):
        assert np.array_equal(ref.step(x), raw[t]), t
        for k, (i, slot) in enumerate(ports):
            n = ref.network.network.neurons[i]
            expected[t, k] = (n.S, n.O, n.t_last_fire, n.F_avg, n.r, n.t_ref,
                              *n.M_vector, n.postsynaptic_points[slot].u_i.info)
    np.testing.assert_allclose(a.trace[:, :, :9], expected, rtol=0, atol=1e-11,
                               equal_nan=False)


def test_current_order_and_dimensions():
    frame = np.array([[8, 1], [4, 255]], np.uint8)
    assert np.array_equal(currents(frame, True), [[8, 1, 4, 255, 1]])
    with pytest.raises(ValueError):
        currents(frame.astype(float))
    with pytest.raises(ValueError):
        visual(9064, pixels=4096)
