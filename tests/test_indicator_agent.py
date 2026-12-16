"""Engineering fixtures only. No cohort seeds or inference."""
import numpy as np
import pytest

from src.indicator_body import (
    Instrument, Setup, FIXTURES, mechanics, plugs, SILENCE, WIRE, STEPS, SENSOR, COUNT,
)
from src.indicator_agent import (
    Arm, ACT, N, I, SAMPLE, SENSE, TEACH, PREFER, READ, VOTE, OUTPUT,
    UNITS, SCALE, VARIANTS, receptors, connectome,
)


@pytest.fixture(scope="module")
def model():
    return mechanics(FIXTURES[3])


def only(z, cells, t):
    o = z.spikes(cells)
    np.testing.assert_array_equal(o.sum(0), o[t])
    return o[t].astype(int)


def mask(bits):
    return tuple(np.flatnonzero(bits))


def contacts(r):
    return [(neuron, port) for p in r.banks for neuron in p.evidence for port in range(3)]


def test_physical_transduction_permissions():
    raw = np.zeros((90, 15))
    raw[10, [0, 3, 6, 9, 13, 14]] = [-55*COUNT, 33*COUNT, .00201, -.0005, 79*COUNT, .16]
    keys, dials = (3, 2, 0, 1), (0, 3, 1, 2)
    x = receptors(raw, keys=keys, dials=dials, birth=True)
    assert x[0, -1] == 1 and x[:, -1].sum() == 1
    np.testing.assert_array_equal(x[10]/SCALE,
                                  [55, 0, 0, 33, 0, 0, 201, 0, 0, 79, 0, 0, 16, 0])
    raw[:, [1, 2, 4, 5]] = 2.
    np.testing.assert_array_equal(x, receptors(raw, keys=keys, dials=dials, birth=True))
    with pytest.raises(ValueError):
        receptors(np.zeros((1, 48)))
    with pytest.raises(ValueError):
        receptors(raw, keys=(0, 0, 1, 2))
    raw[9, 14] = 100.
    with pytest.raises(ValueError, match="current budget"):
        receptors(raw)
    raw[9, 14] = -.1
    with pytest.raises(ValueError, match="domain"):
        receptors(raw)


def test_units_edges_first_clock_and_occupancy():
    a = Arm(942)
    r = a.anatomy
    raw = np.zeros((STEPS, 15))
    raw[:, [0, 3, 6, 10, 14]] = [32, -33, 200, 78, 15]
    raw *= UNITS
    for n in (0, 1, 4, 5, 9, 10, 0):
        raw[:, 14] = .15
        raw[:SAMPLE-9, 14] = raw[SAMPLE+1:, 14] = .26
        raw[SAMPLE+1-n:SAMPLE+1, 14] = .16
        _, z, _ = a.step(raw, trace=[(r.touch, j) for j in range(11)])
        assert only(z, [r.sample], SAMPLE)[0]
        assert mask(only(z, r.stretch, SENSE)) == (2,)
        assert not only(z, r.key, SENSE).any()
        assert not only(z, r.dial, SENSE).any()
        assert only(z, [r.touch], SENSE)[0] == (n >= 5)
        assert z.trace[SENSE, 0, 11] == 10+n
        assert z.trace[SENSE-1, 0, 11] <= 10
    raw[SAMPLE, [0, 6, 10]] = UNITS[[0, 6, 10]]*[33, 201, 79]
    _, z, _ = a.step(raw)
    assert mask(only(z, r.stretch, SENSE)) == (1, 2)
    assert mask(only(z, r.key, SENSE)) == mask(only(z, r.dial, SENSE)) == (0,)
    # An electrode at exact equality suffices even though the ADC uses integers.
    x = np.zeros((STEPS, 14))
    x[:, :4] = 32.5*SCALE
    x[:, 12] = 15.5*SCALE
    _, z = a.deliver(x)
    assert only(z, r.stretch, SENSE).sum() == 4
    assert only(z, [r.touch], SENSE)[0]


def test_timing_learning_and_conjunctive_reads(model):
    a = Arm(931, keys=(3, 1, 0, 2), dials=(2, 3, 1, 0))
    r = a.anatomy
    body = Instrument(model)
    raw = body.birth.samples[-STEPS:, SENSOR]
    w = np.ones((3, N, N), int)  # quarters
    prev = np.zeros(N, int)
    last = np.zeros(N, int)
    modulation = np.zeros(N)
    seen = set()
    for t in range(65):
        action, z, x = a.step(raw, trace=contacts(r)+[(cell, 0) for cell in r.available])
        assert x[:, -1].sum() == int(t == 0)
        assert only(z, [r.sample], SAMPLE)[0]
        np.testing.assert_array_equal(only(z, r.echo, SENSE), prev)
        p, k, d = (only(z, ids, SENSE) for ids in (r.stretch, r.key, r.dial))
        h = only(z, [r.touch], SENSE)[0]
        assert h == ((x[148:158, 12] >= 2.).sum() >= 5)
        np.testing.assert_array_equal(only(z, r.graph.regions["keep"], TEACH), last)
        modulation = modulation*(.999**180) + (1-.999)*d*h
        np.testing.assert_allclose(z.trace[TEACH, -N:, 6], modulation, rtol=1e-12)
        np.testing.assert_array_equal(only(z, r.available, TEACH), .5+175*modulation <= 1.)
        v = z.trace[:, :-N].reshape(STEPS, 3, N, N, 3, -1)
        for m, (bank, cue, y) in enumerate(zip(r.banks, (h*prev, h*p, k), (p, k, d))):
            np.testing.assert_array_equal(only(z, bank.on, 159), y)
            np.testing.assert_array_equal(only(z, bank.off, 159), 1-y)
            both = z.spikes(bank.cue)
            np.testing.assert_array_equal(both[159], cue)
            assert both[162].all() and both.sum() == N+cue.sum()
            np.testing.assert_array_equal(v[159, m, :, :, 0, 8], w[m]/4)
            np.testing.assert_array_equal(v[160, m, :, :, 0, 6], np.tile(cue[:, None], (1, N)))
            assert (v[160, m, :, :, 0, 7] == .5).all()
            assert (v[163, m, :, :, 0, 6] == 1.).all()
            assert (v[163, m, :, :, 0, 7] == 0.).all()
            w[m] = (w[m]+cue[:, None]*(2*y-1)).clip(0, 4)
            np.testing.assert_array_equal(v[160, m, :, :, 0, 8], w[m]/4)
            np.testing.assert_array_equal(v[-1, m, :, :, 0, 8], w[m]/4)
            assert (v[:, m, :, :, 1, 8] == 1).all()
            assert (v[:, m, :, :, 2, 8] == 0).all()
            np.testing.assert_array_equal(only(z, bank.forecast, READ), (w[m] >= 2).ravel())
        last = only(z, r.intent, PREFER)
        assert last.sum() == 1
        support = last
        for mat, cells, tick in zip(w[::-1], r.routes, (166, 168, 170)):
            support = ((mat >= 2) @ support > 0).astype(int)
            np.testing.assert_array_equal(only(z, cells, tick), support)
        jitter = only(z, r.graph.regions["movement.drive"], VOTE).reshape(5, 5) @ (2**np.arange(5))
        votes = jitter+np.r_[32*support, 20*h]
        winner = 4-int(np.argmax(votes[::-1]))
        assert mask(only(z, r.action, ACT)) == (winner,)
        np.testing.assert_array_equal(action, only(z, r.motor, OUTPUT))
        assert mask(action) == (() if winner == 4 else (winner,))
        seen.add((winner, int(h)))
        prev = action.astype(int)
        exposure = body.advance(action, cable=(-2, 1), wire=(2, 0, 1, 3))
        raw = exposure.samples[:, SENSOR]
    assert any(k != 4 and h for k, h in seen) and any(k == 4 for k, _ in seen)


def test_pressure_and_position_dissociate():
    # Open-loop mechanical probes only. A reduced command across a wide gap
    # stretches without touching. A closer stiff instrument loads a short move.
    for gap, torque, p, h in ((.027, 1.15, 1, 0), (.014, .85, 0, 1)):
        body = Instrument(mechanics(Setup(gap=gap, key_spring=180.)))
        tape = body._evolve(np.array([torque, 0.]), plugs(WIRE), np.zeros(4), STEPS)
        assert bool(tape.contacts.size) == bool(h)
        for variant, expected in (("intact", h), ("proprioception", p)):
            a = Arm(997, variant)
            _, z, _ = a.step(tape.samples[:, SENSOR])
            assert only(z, a.anatomy.stretch, SENSE).sum() == p
            assert only(z, [a.anatomy.touch], SENSE)[0] == expected


def test_external_pointer_coincides_with_contact(model):
    b = Instrument(model)
    x = b.advance([1, 0, 0, 0], tap=(0., 0., 1., 0.))
    a = Arm(942)
    _, z, _ = a.step(x.samples[:, SENSOR])
    # An external actor can bias adaptation without being responsible for touch.
    assert mask(only(z, a.anatomy.dial, SENSE)) == (0, 2)
    assert mask(only(z, a.anatomy.graph.regions["coincidence"], 159)) == (0, 2)


def test_passive_exposure_and_write_cut():
    raw = np.zeros((STEPS, 15))
    raw[:, 7] = .008
    raw[:, 10] = .4
    a = Arm(967)
    r = a.anatomy
    for _ in range(4):
        a.step(raw)
    c = a.branch("write_effect")
    p = a.branch("write_movement")
    raw[:, 10] = 0.
    raw[:, 12] = .4
    for i, expected in enumerate([(0,), (0, 2), (2,), (2,)]):
        m, z, _ = a.step(raw)
        _, froze, _ = c.step(raw)
        mm, normal, _ = p.step(raw)
        np.testing.assert_array_equal(z.packed, normal.packed)
        np.testing.assert_array_equal(m, mm)
        for record, pair in [(z, expected), (froze, (0,))]:
            for bank in r.banks[:2]:
                assert not only(record, bank.forecast, READ).any()
            assert mask(only(record, r.banks[2].forecast, READ).reshape(N, N)[1]) == pair
        # A diagnostic write block spares read drive.
        assert froze.spikes(r.banks[2].cue)[162].all()
        assert a.engine.tick == (5+i)*STEPS
    with pytest.raises(ValueError):
        a.branch("missing")


def test_batch_vs_every_physics_step_and_branches(model):
    # Under a fixed active torque, a one-row neural call may be interleaved
    # with each mj_step. Check state, sensor delivery and motor outputs.
    one, batch = Arm(997), Arm(997)
    b = Instrument(model)
    clone = b.branch()
    command = np.array(SILENCE)
    selected = contacts(one.anatomy)[::3]
    for i in range(5):
        if i == 0:
            row = b.birth.samples[-STEPS:, SENSOR]
        else:
            z = b.advance(command)
            row = z.samples[:, SENSOR]
        pieces, trace = [], []
        for t in range(STEPS):
            if i == 0:
                signal = row[t:t+1]
            else:
                substep = clone._evolve(z.torque, plugs(WIRE), np.zeros(N), 1)
                signal = substep.samples[:, SENSOR]
                np.testing.assert_array_equal(substep.samples, z.samples[t:t+1])
            frame = receptors(signal, birth=(one.engine.tick == 0))
            step = one.engine.run(frame, trace=selected)
            pieces.append(step.packed)
            trace.append(step.trace)
        command, result, _ = batch.step(row, trace=selected)
        np.testing.assert_array_equal(np.concatenate(pieces), result.packed)
        np.testing.assert_array_equal(np.concatenate(trace), result.trace)
        np.testing.assert_array_equal(command, step.spikes(one.anatomy.motor)[0])
        if i:
            np.testing.assert_array_equal(b.data.qpos, clone.data.qpos)
            np.testing.assert_array_equal(b.data.qvel, clone.data.qvel)


def test_future_perturbation_and_carried_state():
    a = Arm(931)
    rand = np.random.default_rng(931)
    x = rand.integers(0, 85, size=(STEPS*4, 14)).astype(np.float32)
    x[:, -1] = 0.
    x[0, -1] = 1.
    selected = contacts(a.anatomy)[::7]
    z = a.engine.branch().run(x, trace=selected)
    t = 0
    # Include forks inside all phases, while motor and query events are flying.
    for u in (80, 157, 159, 160, 161, 163, 164, 166, 170, 178, 179, 180, 181, 398, 555):
        a.engine.run(x[t:u])
        t = u
        b = a.branch()
        short = a.engine.branch().run(np.zeros_like(x[t:]))
        recovered = b.engine.run(x[t:], trace=selected)
        np.testing.assert_array_equal(recovered.packed, z.packed[t:])
        np.testing.assert_array_equal(recovered.trace, z.trace[t:])
        assert not np.array_equal(short.packed, recovered.packed)
        assert a.engine.tick == u
    alt = x.copy()
    alt[380:] = 0.
    c = Arm(931)
    prior = c.engine.run(alt, trace=selected)
    np.testing.assert_array_equal(z.trace[:380], prior.trace[:380])
    np.testing.assert_array_equal(z.packed[:380], prior.packed[:380])


def test_cut_effective_only_at_retrieval_under_same_afferents(model):
    a = Arm(942)
    r = a.anatomy
    b = Instrument(model)
    raw = b.birth.samples[-STEPS:, SENSOR]
    for _ in range(64):
        m, _, _ = a.step(raw)
        raw = b.advance(m, cable=(-1, 2), wire=(3, 2, 0, 1)).samples[:, SENSOR]
    x = a.encode(raw)
    m, intact = a.branch().deliver(x, trace=contacts(r))
    assert intact.spikes(r.routes[2])[170].any()
    for i, lesion in enumerate(("use_body", "use_contact", "use_effect")):
        _, z = a.branch(lesion).deliver(x, trace=contacts(r))
        np.testing.assert_array_equal(z.trace, intact.trace)
        np.testing.assert_array_equal(z.spikes(r.intent), intact.spikes(r.intent))
        np.testing.assert_array_equal(z.packed[:READ], intact.packed[:READ])
        assert not z.spikes(r.banks[i].forecast).any()
        for j in set(range(3))-{i}:
            cells = r.banks[j].forecast
            np.testing.assert_array_equal(z.spikes(cells), intact.spikes(cells))
        assert not z.spikes(r.routes[-1]).any()
    mm, repeat = a.deliver(x, trace=contacts(r))
    np.testing.assert_array_equal(m, mm)
    np.testing.assert_array_equal(intact.packed, repeat.packed)


@pytest.mark.parametrize("variant", VARIANTS)
def test_sensitivity_of_built_anatomy_and_missing_clock(variant):
    r = connectome(891, variant)
    intact = connectome(891)
    assert r.graph.regions == intact.graph.regions
    assert len(r.graph.cells) == len(intact.graph.cells)
    assert sum(map(len, r.graph.inputs)) == sum(map(len, intact.graph.inputs))
    if variant != "intact":
        assert r.graph.inputs != intact.graph.inputs or r.graph.cells != intact.graph.cells
    # Without birth, even strong continuing inputs cannot start the oscillator
    # or the comparator. Stress the proxy gate with impossible polarity pairs.
    x = np.full((2*STEPS, 14), 128., dtype=np.float32)
    x[:, -1] = 0.
    z = r.graph.compile().run(x)
    assert z.spikes()[:, :13].all()
    assert not z.spikes()[:, 13:].any()


def test_drive_effects_in_sensory_replay(model):
    a = Arm(891)
    b = Instrument(model)
    raw = b.birth.samples[-STEPS:, SENSOR]
    inputs = []
    for _ in range(96):
        cmd, _, frame = a.step(raw)
        inputs.append(frame)
        raw = b.advance(cmd).samples[:, SENSOR]
    # Include contact near only one edge of the window to separate the controls.
    x = np.concatenate(inputs)
    x[STEPS+SAMPLE, 12] = 0.
    x[STEPS+SAMPLE-9:STEPS+SAMPLE, 12] = 3.
    x[STEPS+SAMPLE-63:STEPS+SAMPLE-53, 12] = 0.
    intact = a.anatomy.graph.compile().run(x)
    for variant in VARIANTS[1:]:
        r = connectome(891, variant)
        z = r.graph.compile().run(x)
        cells = {"single": [r.touch], "early": [r.touch], "proprioception": [r.touch],
                 "no_load": [r.touch], "no_adaptation": r.available, "no_persistence": r.intent}
        ids = cells.get(variant, r.motor)
        assert (intact.spikes(ids) != z.spikes(ids)).any(), variant


def test_readiness_uses_binary64_tick_arithmetic():
    # Constructed after an independent review found a threshold straddle.
    # A rational expression for the first four exposures must not be
    # extrapolated to exact decisions for arbitrary histories.
    from decimal import Decimal, localcontext

    a = Arm(891)
    ages = (0, 1, 2, 7, 18, 36, 46, 57, 68, 81, 94, 110, 120, 131, 154, 166, 182)
    x = np.zeros((183, STEPS, 14), dtype=np.float32)
    x[0, 0, -1] = 1.
    x[:, :, 12] = 2.
    x[[182-j for j in ages], :, 8] = 20.
    port = a.anatomy.available[0]
    z = a.engine.run(x.reshape(-1, 14), trace=[(port, 0)])
    with localcontext() as ctx:
        ctx.prec = 90
        ideal = Decimal(".5")+Decimal(".175")*sum(Decimal(".999")**(180*i) for i in ages)
        assert Decimal("8.70e-17") < 1-ideal < Decimal("8.71e-17")
    alpha = .999
    m = 0.
    for u in range(183*STEPS):
        m = alpha*m+(1-alpha)*int(u % STEPS == TEACH and 182-u//STEPS in ages)
        assert z.trace[u, 0, 6] == m
    state = z.trace[182*STEPS+TEACH, 0]
    assert state[4] > state[11] == 1. and not state[1]
