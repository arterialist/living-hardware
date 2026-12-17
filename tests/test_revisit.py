"""A5 electrical checks use fixed excluded input histories and isolated anatomy."""
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from neuron.streams.graph import Graph
from scripts.verify_initiative import electrical
from src.initiative import BINS, DRIVE, N, PAUSE, PERIODS, _spontaneous, _timing
from src.initiative_audit import bursts
from src.revisit import VARIANTS, _receipt, _bank, _compare, _drive, revisit
from src.revisit_audit import audit, ports


def tape(seed, n):
    x = np.zeros((n, 14), dtype=np.float32)
    x[0, -1] = 1
    rng = np.random.Generator(np.random.PCG64([seed, 949]))
    x[:, 8:12] = 10*(rng.random((n, N)) < [.1, .5, .25, .6])
    x[398:447, 2] = 7
    x[1252:1652, 4] = 100
    x[2381:2644, 12] = 5
    return x


@pytest.mark.parametrize("variant", VARIANTS)
def test_electrical_observer(variant):
    p = revisit(9467, variant)
    assert len(p.graph.cells) == 577 and sum(map(len, p.graph.inputs)) == 5168
    x = tape(9467, 7031)
    packet = p.graph.compile().run(x, trace=ports(p))
    a = audit(p, x, packet.packed, packet.trace)
    starts, ids, ends, truncated = bursts(packet.spikes(p.bout))
    np.testing.assert_array_equal(packet.spikes(p.motor), a.motor)
    complete = (ends-starts)[~truncated]
    if variant == "no_initiative":
        assert len(starts) == 0
    else:
        assert len(starts) > 3 and np.all(np.diff(starts) >= 308)
        assert np.all((128 <= complete) & (complete <= 212))
    if variant == "frozen":
        assert np.all(a.forecasts == 4) and not a.instructor_clips.any()
    elif variant == "constant":
        assert np.all(a.gain == 1)


def test_partial_cycles_include_only_observed_receipts():
    p = revisit(9813)
    x = electrical(9813).reshape(-1, 14)
    z = p.graph.compile().run(x, trace=ports(p))
    for n in (*range(33, 68), *range(155, 195), *range(1107, 1153)):
        a = audit(p, x[:n], z.packed[:n], z.trace[:n])
        for field, lag in ((a.readings, 0), (a.following, 32), (a.paid, 2),
                           (a.estimates, 2), (a.forecasts, 4), (a.excess, 5),
                           (a.gain, 6), (a.recovered, 6), (a.instructor_clips, 2)):
            assert len(field) == (np.arange(1, n, 24)+lag < n).sum()


def test_timing_damage_and_single_fields():
    p = revisit(9372)
    x = tape(9372, 600)
    z = p.graph.compile().run(x, trace=ports(p))
    for j in range(12):
        bad = z.trace.copy()
        bad[45, j, j] += .5
        with pytest.raises(ValueError):
            audit(p, x, z.packed, bad)
    for cell in (p.forecast[1], p.address[2], p.evidence[0], p.recovered[3]):
        bad = z.packed.copy()
        bad[258, cell//8] ^= 1 << (cell % 8)
        with pytest.raises(ValueError):
            audit(p, x, bad, z.trace)
    # Instructor arriving one tick late at the read, even when unpaid.
    for i in p.teacher:
        for j, e in enumerate(p.graph.inputs[i]):
            p.graph.inputs[i][j] = replace(e, delay=1)
    bad = p.graph.compile().run(x, trace=ports(p))
    assert not np.array_equal(bad.spikes(p.forecast), z.spikes(p.forecast))
    with pytest.raises(ValueError):
        audit(p, x, bad.packed, bad.trace)


@pytest.mark.parametrize("index", (8, 9, 32, 33))
def test_admissible_onset_delays(index):
    g = Graph()
    q = g.sensors("q", 1)[0]
    bout = g.sensors("bout", 5)
    onset, mark = _timing(g, q, bout)
    x = np.zeros((55, 6))
    x[1, 0] = x[1+index, 1] = 1
    z = g.compile().run(x)
    assert z.spikes(onset)[2+index, 0] == 1
    assert z.spikes(mark)[35, 0] == (9 <= index <= 32)


def doublets(labels, *, interval=16, filler=0, variant="intact"):
    """Separate mark and pointer sources, retaining all real axons after each."""
    g = Graph()
    birth = g.sensors("birth", 1)[0]
    pulse = g.sensors("q", 1)[0]
    mark = g.sensors("mark", 5)
    dial = g.sensors("dial", N)
    teacher, address, tail = _receipt(g, pulse, dial, mark, variant)
    evidence, forecast, _ = _bank(g, birth, pulse, teacher, address, tail, variant, .25)
    q = 1+24*np.arange(len(labels))*interval
    paid = q+168
    x = np.zeros((paid[-1]+12, len(g.receptors)), np.float32)
    x[0, birth] = 1
    x[1::24, pulse] = 1
    x[q+34, mark[0]] = 1
    x[:, dial[0]] = filler
    x[paid, dial[0]] = labels
    z = g.compile().run(x, trace=[(evidence[0], 0), (evidence[0], 1)])
    output = z.spikes(forecast)[:, :BINS].sum(1)
    assert np.all(np.flatnonzero(output) % 24 == 5)
    assert np.all(z.trace[:, 1, 8] == 1)
    np.testing.assert_array_equal(np.flatnonzero(z.spikes(address)[:, 0]),
                                  np.column_stack((paid+1, paid+2)).ravel())
    assert np.all(z.trace[paid+2, 0, 8] == z.trace[paid+3, 0, 11])
    assert np.all(z.trace[paid+3, 0, 8] == .75*z.trace[paid+3, 0, 11])
    return output[paid+4], output[5::24], z.trace[paid+3, 0, 11]


def test_old_report_does_not_fix_next_report():
    seq = [1]*4+[0]*3
    counts, held, analog = doublets(seq)
    assert counts.tolist() == [6, 7, 7, 8, 4, 2, 1]
    assert analog[3] == 1-.5*(9/16)**4
    assert analog[3] < 1
    assert np.all(held[:7] == 4)
    np.testing.assert_array_equal(held[7:-1], np.repeat(counts[:-1], 16))
    other, _, v = doublets(seq, interval=47, filler=1)
    np.testing.assert_array_equal(counts, other)
    np.testing.assert_array_equal(analog, v)
    _, erased, same = doublets(seq, variant="no_hold")
    assert np.count_nonzero(erased) == 1+len(seq)
    np.testing.assert_array_equal(analog, same)


def downstream(variant, report, *, inhibited=False, pair=(0, 4)):
    g = Graph()
    birth = g.sensors("birth", 1)[0]
    pulse = g.sensors("pulse", 1)[0]
    forecast = g.sensors("hold", 5*N*BINS)
    onset = g.sensors("onset", 5)
    phases = tuple(tuple(6 if a < 2 and j in pair else p-1 for j, p in enumerate(PERIODS))
                   for a in range(5))
    ready, proposal, accepted, bout = _spontaneous(g, birth, (), phases, "intact")
    _, pref, _ = _compare(g, pulse, forecast, variant)
    hot, _, _ = _drive(g, pulse, onset, pref, proposal, variant)
    x = np.zeros((11, len(g.receptors)))
    x[0, birth] = x[1, pulse] = 1
    x[5, forecast] = (report[:, :, None] > np.arange(BINS)).ravel()
    if inhibited:
        x[6, onset[0]] = 1
    packet = g.compile().run(x)
    assert packet.spikes([ready])[8, 0]
    np.testing.assert_array_equal(packet.spikes(accepted)[9], packet.spikes(bout)[10])
    return packet.spikes(hot)[7], packet.spikes(pref)[7], packet.spikes(proposal)[8]


@pytest.mark.parametrize("rotation", range(4))
def test_path_specific_return_reverses_a_choice(rotation):
    r = np.array([[7, 1, 1, 1], [1, 7, 1, 1], [1]*4, [1]*4, [7, 1, 7, 1]])
    r = np.roll(r, rotation, axis=1)
    assert downstream("intact", r)[-1].tolist() == [0, 1, 0, 0, 0]
    assert downstream("rotate_pause", r)[-1].tolist() == [1, 0, 0, 0, 0]
    assert not np.any(downstream("common_return", r)[-1])
    assert not np.any(downstream("no_return", r)[-1])


def test_selective_recovery_and_threshold_saturation():
    empty = np.zeros((5, 4), dtype=int)
    _, _, both = downstream("intact", empty, pair=(2, 5))
    assert both.tolist() == [1, 1, 0, 0, 0]
    hot, _, single = downstream("intact", empty, pair=(2, 5), inhibited=True)
    assert hot.tolist() == [0, 1, 1, 1, 1]
    assert single.tolist() == [0, 1, 0, 0, 0]
    drive = [int(64*(a+b)) for a, b in combinations(DRIVE, 2)]
    assert [(sum(u+b >= 160 for u in drive), sum(u+b+20 >= 160 for u in drive))
            for b in (0, 29, 58, 32)] == [(0, 9), (21, 51), (55, 55), (28, 53)]
    # Several weak effects and one large effect can have equal summed excess.
    r = np.array([[2, 1, 1, 1], [5, 0, 0, 0], [0]*4, [0]*4, [0]*4])
    assert downstream("sum", r)[-1].tolist() == [1, 1, 0, 0, 0]
    assert downstream("intact", r)[-1].tolist() == [0, 1, 0, 0, 0]


@pytest.mark.parametrize("seed", (9372, 9813, 9467, 9432))
def test_efficacy_requires_hold(seed):
    x = tape(seed, 16171)
    records = []
    for v in ("no_return", "no_hold", "frozen"):
        p = revisit(seed, v)
        z = p.graph.compile().run(x)
        a = audit(p, x, z.packed)
        records.append(z.spikes(p.bout))
        if v == "no_hold":
            assert a.gain.any() and not np.any(a.gain.repeat(24, 0)[:len(x)-8][a.eligibility[8:]])
    np.testing.assert_array_equal(records[0], records[1])
    np.testing.assert_array_equal(records[0], records[2])


def test_isolated_history_and_selective_cuts():
    x = tape(9467, 12000)
    p = revisit(9467)
    b = p.graph.compile()
    origin = 4050
    b.run(x[:origin])
    tail = x[origin:]
    z = b.branch().run(tail, trace=ports(p))
    ctrl = b.branch().run(tail, trace=ports(p))
    np.testing.assert_array_equal(z.packed, ctrl.packed)
    np.testing.assert_array_equal(z.trace, ctrl.trace)
    for cut in (p.feedback_ports, p.recovery_ports, p.pause_ports, p.return_ports):
        other = b.cut_branch(cut).run(tail)
        np.testing.assert_array_equal(z.spikes(p.graph.receptors), other.spikes(p.graph.receptors))
        np.testing.assert_array_equal(z.spikes([p.pulse]), other.spikes([p.pulse]))
        assert not np.array_equal(z.packed, other.packed)
    altered = tail.copy()
    altered[811:, 10] = 10-altered[811:, 10]
    other = b.branch().run(altered, trace=ports(p))
    np.testing.assert_array_equal(other.packed[:811], z.packed[:811])
    np.testing.assert_array_equal(other.trace[:811], z.trace[:811])
    assert not np.array_equal(other.packed[811:], z.packed[811:])
    final = b.run(tail, trace=ports(p))
    np.testing.assert_array_equal(z.packed, final.packed)
    np.testing.assert_array_equal(z.trace, final.trace)


def test_exogenous_control_and_recovery():
    from scripts.verify_revisit import independent
    x = independent(8211)
    p = revisit(9432)
    z = p.graph.compile().run(x, trace=ports(p))
    audit(p, x, z.packed, z.trace)
    starts, actions, _, _ = bursts(z.spikes(p.bout))
    assert starts[:2].tolist() == [17, 446]
    for a, t, stop in zip(actions[:2], starts[:2], (1447, 1879), strict=True):
        assert np.flatnonzero(z.spikes(p.recovered)[t+2:, a])[0]+t+2 == stop
    with pytest.raises(ValueError):
        audit(p, x.astype(float), z.packed)
    p = revisit(9467)
    b = p.graph.compile()
    t = 3072
    before = b.run(x[:t]).spikes(p.bout)
    for cuts, expected in (((), (3499, 3)), (p.return_ports, (3512, 1)),
                            (p.pause_ports, (3488, 2))):
        suffix = b.cut_branch(cuts).run(x[t:]).spikes(p.bout)
        s, a, _, _ = bursts(np.concatenate((before, suffix)))
        i = np.flatnonzero((s >= t) & (a != PAUSE))[0]
        assert (s[i], a[i]) == expected


def latent_contrast(bits, variant="intact"):
    """Physical synaptic paths from isolated instruction through a later proposal."""
    from neuron.streams.graph import Cell
    g = Graph()
    birth = g.sensors("birth", 1)[0]
    pulse = g.sensors("q", 1)[0]
    mark = g.sensors("onset_mark", 5)
    dial = g.sensors("dial", 4)
    onset = g.sensors("onset", 5)
    pace = g.sensors("pace", 2)
    teacher, address, tail = _receipt(g, pulse, dial, mark, variant)
    evidence, forecast, _ = _bank(g, birth, pulse, teacher, address, tail, variant, .25)
    _, pref, _ = _compare(g, pulse, forecast, variant)
    proposal = g.population("proposal", 5, Cell(2.5))
    g.connect(pace[0], proposal[0], 55/64)
    g.connect(pace[1], proposal[0], 77/64)
    _drive(g, pulse, onset, pref, proposal, variant)
    q = 1+24*16*np.arange(7)
    pay = q+168
    attempt = pay[-1]+7+7*24
    x = np.zeros((attempt+1, len(g.receptors)))
    x[0, birth] = x[1::24, pulse] = 1
    x[q+10, onset[0]] = x[q+34, mark[0]] = 1
    x[pay, dial[0]] = list(map(int, bits+"1"))
    x[attempt-1, pace] = 1
    z = g.compile().run(x, trace=[(evidence[0], 0), (proposal[0], 0)])
    analog = z.trace[pay[-2:]+3, 0, 11]
    read = z.spikes(forecast)[pay[-2:]+4]
    return analog, read, z.spikes(pref)[-2], z.trace[-1, 1, 11], z.spikes(proposal)[-1]


def test_identical_forecast_different_next_proposal_from_synaptic_history():
    left, right = (latent_contrast(x) for x in ("010110", "001110"))
    assert left[0].tolist() == [14903505/33554432, 369012569/536870912]
    assert right[0].tolist() == [16046577/33554432, 379300217/536870912]
    np.testing.assert_array_equal(left[1][0], right[1][0])
    assert left[1][:, :8].sum(1).tolist() == [4, 5]
    assert right[1][:, :8].sum(1).tolist() == [4, 6]
    assert not left[2].any() and right[2].tolist() == [1]+[0]*7
    assert left[3] == 132/64 and right[3] == 161/64
    assert not left[-1].any() and right[-1].tolist() == [1, 0, 0, 0, 0]
    for variant in ("no_return", "no_hold"):
        assert not latent_contrast("001110", variant)[-1].any()
