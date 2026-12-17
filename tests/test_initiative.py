"""Excluded electrode histories and isolated pathway stimulation for A4."""
import numpy as np
import pytest

from neuron.streams.graph import Graph
from src.indicator_agent import RECEPTORS
from src.initiative import (BINS, CANDIDATES, PAUSE, PERIODS, VARIANTS, _spontaneous,
                            _use, initiative)
from src.initiative_audit import audit, bursts, ports


def tape(seed=9400, n=6518):
    rng = np.random.Generator(np.random.PCG64([seed, 992]))
    x = np.zeros((n, RECEPTORS), np.float32)
    x[0, -1] = 1
    x[:, 8:12] = 10*(rng.random((n, 4)) < [.4, .1, .75, .23])
    x[500:595, 0] = 4.125
    x[2030:2200, 12] = 2.
    x[3912:4041, 5] = 33.
    return x


@pytest.mark.parametrize("case", VARIANTS)
def test_every_spike_and_selected_port_recurrence(case):
    p = initiative(9400, case)
    x = tape()
    z = p.graph.compile().run(x, trace=ports(p))
    checked = audit(p, x, z.packed, z.trace)
    assert len(p.graph.cells) == 729
    assert sum(map(len, p.graph.inputs)) == 4266
    np.testing.assert_array_equal(checked.motor, z.spikes(p.motor))
    starts, ids, ends, truncated = bursts(z.spikes(p.bout))
    if case == "no_fatigue":
        assert len(starts) == 1 and truncated[0]
    elif case == "no_initiative":
        assert not len(starts)
    else:
        assert len(starts) >= 4 and np.all(np.diff(starts) >= 308)
        complete = (ends-starts)[~truncated]
        assert np.all((complete >= 128) & (complete <= 212))
        assert complete[0] == 212
    if case in ("frozen", "no_echo"):
        assert not np.any(checked.gain)
        assert (checked.forecasts == 4).all()


@pytest.mark.parametrize("seed", (9381, 9703, 9609, 9484))
def test_onsets_are_independent_of_host_chunk_boundaries(seed):
    x = tape(seed, 16000)
    p = initiative(seed)
    a = p.graph.compile()
    z = a.run(x)
    audit(p, x, z.packed)
    b = p.graph.compile()
    split = [0, 1, 7, 34, 144, 170, 2291, 8763, len(x)]
    pieces = [b.run(x[i:j]).packed for i, j in zip(split[:-1], split[1:], strict=True)]
    np.testing.assert_array_equal(z.packed, np.concatenate(pieces))
    assert len(np.unique(np.flatnonzero(z.spikes(p.onset).any(1)) % 24)) > 8


def test_crucial_commitment_signals_and_late_cuts():
    x = tape(9381, 12000)
    p = initiative(9381)
    parent = p.graph.compile()
    before = 4528
    parent.run(x[:before])
    remainder = x[before:]
    ctrl = parent.branch().run(remainder, trace=ports(p))
    uncut = parent.branch().run(remainder, trace=ports(p))
    np.testing.assert_array_equal(ctrl.packed, uncut.packed)
    np.testing.assert_array_equal(ctrl.trace, uncut.trace)
    for cuts in (p.use, p.write, p.relative):
        other = parent.cut_branch(cuts).run(remainder, trace=ports(p))
        assert not np.array_equal(ctrl.spikes(p.motor), other.spikes(p.motor))
        np.testing.assert_array_equal(ctrl.spikes([p.pulse]), other.spikes([p.pulse]))
        np.testing.assert_array_equal(ctrl.spikes(p.graph.receptors), other.spikes(p.graph.receptors))
    altered = remainder.copy()
    altered[1120:, 9] = 10-altered[1120:, 9]
    alt = parent.branch().run(altered, trace=ports(p))
    np.testing.assert_array_equal(alt.trace[:1120], ctrl.trace[:1120])
    np.testing.assert_array_equal(alt.packed[:1120], ctrl.packed[:1120])
    final = parent.run(remainder, trace=ports(p))
    np.testing.assert_array_equal(final.trace, ctrl.trace)
    np.testing.assert_array_equal(final.packed, ctrl.packed)


def explant(variant, *, high=7, coincident=(0, 4), rotate=0):
    """Stimulate forecast axons in a fresh isolated replica of the recipient.

    These are physical electrode inputs to the detached downstream network.
    No activity of a live agent is supplied or changed.
    """
    g = Graph()
    birth = g.sensors("birth", 1)[0]
    pulse = g.sensors("q", 1)[0]
    report = g.sensors("report", (PAUSE+1)*4*BINS)
    phases = tuple(tuple(6 if a < 2 and k in coincident else frequency-1
                         for k, frequency in enumerate(PERIODS)) for a in CANDIDATES)
    ready, proposal, accepted, bout = _spontaneous(g, birth, (), phases, "intact")
    excess, pref, _, _ = _use(g, pulse, report, proposal, variant)
    x = np.zeros((12, len(g.receptors)))
    x[0, 0] = x[1, 1] = 1
    cnt = np.array([[high, 1, 1, 1], [1, high, 1, 1], [1]*4, [1]*4, [7, 1, 7, 1]])
    x[5, 2:] = (np.roll(cnt, rotate, axis=1)[:, :, None] > np.arange(BINS)).ravel()
    act = g.compile().run(x)
    assert act.spikes([ready])[8, 0]
    assert not act.spikes(bout)[:10].any()
    np.testing.assert_array_equal(act.spikes(accepted)[9], act.spikes(bout)[10])
    diff = act.spikes(excess)[6].reshape(4, 4, BINS).sum((1, 2))
    return diff, act.spikes(pref)[7], act.spikes(proposal)[8], act.spikes(bout)[10]


@pytest.mark.parametrize("rotate", range(4))
def test_pause_projection_alone_reverses_identity(rotate):
    positive = explant("intact", rotate=rotate)
    negative = explant("rotate_pause", rotate=rotate)
    assert positive[0].tolist() == [0, 6, 0, 0]
    assert negative[0].tolist() == [6, 0, 0, 0]
    assert positive[-1].tolist() == [0, 1, 0, 0, 0]
    assert negative[-1].tolist() == [1, 0, 0, 0, 0]
    assert not explant("no_return", rotate=rotate)[-1].any()
    assert not explant("intact", high=4, rotate=rotate)[-1].any()
    assert explant("intact", high=4, coincident=(2, 8), rotate=rotate)[-1][1]


def test_tamper_and_guardrails():
    p = initiative(9317)
    x = tape(9317, 1201)
    z = p.graph.compile().run(x, trace=ports(p))
    for i in (p.pulse, p.bout[3], p.evidence[4], p.forecast[0], p.use[1][0]):
        bad = z.packed.copy()
        bad[39, i//8] ^= 1 << (i % 8)
        with pytest.raises(ValueError):
            audit(p, x, bad, z.trace)
    with pytest.raises(ValueError):
        initiative(1, "bogus")
    with pytest.raises(ValueError):
        initiative(-1)


def test_ending_mid_credit_does_not_create_future_evidence():
    from scripts.verify_initiative import electrical
    p = initiative(9813)
    x = electrical(9813).reshape(-1, RECEPTORS)
    z = p.graph.compile().run(x, trace=ports(p))
    for n in range(169, 205):
        a = audit(p, x[:n], z.packed[:n], z.trace[:n])
        for field, lag in ((a.forecasts, 4), (a.excess, 5), (a.gain, 6), (a.following, 32),
                           (a.credit, 1), (a.clamped, 2), (a.context, 1)):
            assert len(field) == (np.arange(1, n, 24)+lag < n).sum()
        assert (a.credit.sum() == 4) == (n >= 171)
        assert a.observed(p.lag+2).sum() == (np.arange(1, n, 24)+170 < n).sum()


def test_corrupt_single_trace_field():
    p = initiative(9813)
    x = tape(9813, 401)
    z = p.graph.compile().run(x, trace=ports(p))
    audit(p, x, z.packed, z.trace)
    for field in range(12):
        for probe in (0, 4, 9, 13, 16):
            bad = z.trace.copy()
            bad[10, probe, field] += 1
            with pytest.raises(ValueError):
                audit(p, x, z.packed, bad)


@pytest.mark.parametrize("jump", [-1, 1])
def test_misaligned_write_is_not_a_horizon_control(jump):
    from dataclasses import replace
    from scripts.verify_initiative import electrical
    p = initiative(9372)
    x = electrical(9372).reshape(-1, RECEPTORS)
    clean = p.graph.compile().run(x, trace=ports(p))
    for i, k in p.write:
        edge = p.graph.inputs[i][k]
        p.graph.inputs[i][k] = replace(edge, delay=edge.delay+jump)
    shifted = p.graph.compile().run(x, trace=ports(p))
    with pytest.raises(ValueError):
        audit(p, x, shifted.packed, shifted.trace)
    assert clean.trace[219, 12, 8] == 0.
    if jump < 0:
        assert shifted.trace[219, 12, 8] == 17/128
    else:
        assert shifted.spikes(p.address)[219, -8:-6].tolist() == [1, 1]
        assert shifted.trace[220, 9, 6] == 2.
