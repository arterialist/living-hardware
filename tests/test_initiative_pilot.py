"""Isolated instruments and electrical histories, excluded from the A4a pilot."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.armature_trace import run
from scripts.initiative_effect import contacts, leads, pointers, summarize, withheld
from scripts.initiative_trace import currents, measurements, monitor_weights
from scripts.verify_initiative import electrical
from src.active_instrument import Animal, Wiring
from src.indicator_agent import receptors
from src.initiative import initiative
from src.initiative_audit import audit, ports

FIXTURE = Wiring((2, -1), (3, 2, 0, 1), (1, 2, 0, 3), (2, 3, 0, 1))


@pytest.mark.parametrize("case", ("intact", "no_return", "frozen", "no_initiative", "early", "late"))
def test_check_every_weight(case):
    p = initiative(9668, case)
    x = electrical(9668).reshape(-1, 14)
    z = p.graph.compile().run(x, trace=ports(p))
    state = audit(p, x, z.packed, z.trace)
    raw = dict(packed=z.packed, x=x)
    monitor_weights(p, raw, state)
    assert len(raw["changes"]) == 48
    assert bool(raw["changes"].any()) == (case not in ("frozen", "no_initiative"))
    raw["packed"] = raw["packed"].copy()
    raw["packed"][392, 4] ^= 128
    with pytest.raises(ValueError):
        monitor_weights(p, raw, state)


def test_sensor_replay_and_recorder():
    # Prescribed silence generates an external tape before any brain is made.
    w = FIXTURE
    body = w.body()
    n = 931
    donor = np.zeros((n, 4))
    donor[100:280, 1] = .003
    silent = np.zeros((n, 4), np.uint8)
    raw = run(body, silent, silent, donor)
    x = currents(raw, w)
    p = initiative(9572, "no_initiative")
    y = p.graph.compile().run(x)
    raw.update(x=x, packed=y.packed)
    _, state, z = measurements(p, w, body, raw)
    monitor_weights(p, raw, state)
    summary = summarize(p, body, w, state, z, raw, {}, exchange=False, paired=False)
    assert summary["total"]["starts"] == 0
    assert not summary["total"]["contact_gate"]
    assert not summary["total"]["effect_gate"]
    assert summary["counts"]["admissions_pending"] == 0
    raw["x"][23, 4] += .125
    with pytest.raises(ValueError):
        measurements(p, w, body, raw)


def test_arbitrary_fixed_leads_and_birth():
    p = initiative(9876)
    rng = np.random.default_rng(9955)
    rows = rng.uniform(-.009, .009, (1103, 15))
    rows[:, 14] = abs(rows[:, 14])*30
    w = FIXTURE
    raw = dict(before=rows[0], samples=rows[1:])
    x = currents(raw, w)
    np.testing.assert_array_equal(x, receptors(np.vstack([rows[0], rows[1:-1]]), birth=True,
                                               keys=w.keys, dials=w.dials))
    agent = Animal(p, w)
    commands, inputs, packed = zip(*(agent.tick(row) for row in rows[:-1]))
    z = p.graph.compile().run(x)
    np.testing.assert_array_equal(commands, z.spikes(p.motor))
    np.testing.assert_array_equal(packed, z.packed)
    np.testing.assert_array_equal(inputs, x)


@pytest.mark.parametrize("source", (0, 1))
def test_unchanged_twin_and_physical_omission(source):
    # Prescribed C3-style measurements, independent of a brain.
    w = FIXTURE
    origin = w.body()
    n = 3000
    motor = np.zeros((n, 4), np.uint8)
    starts = np.arange(18, n, 600)
    for action, t in enumerate(starts[:4]):
        motor[t:t+180, action] = 1
    raw = run(origin.branch(), motor, np.full_like(motor, source))
    raw.update(x=np.zeros(n), starts=starts, actions=np.arange(5))
    normal, axial = contacts(origin, raw)
    assert np.max(normal) > .15 and np.max(axial) > 0
    assert [k for k, d in leads(w)] == [2, 3, 1, 0]
    measured = np.vstack([raw["before"], raw["samples"][:-1, :15]])
    readings = pointers(measured, w)[1::24]
    extras = {}
    rows = withheld(SimpleNamespace(readings=readings), w, origin, raw, extras)
    assert len(rows) == 5
    for i, t in enumerate(starts):
        expected = np.zeros(4)
        if i < 4:
            expected[leads(w)[i][1]] = source
        np.testing.assert_array_equal(rows[t]["contrast"], expected)
    raw["samples"][starts[1]+32, 1] += 1.
    broken = {}
    with pytest.raises(ValueError):
        withheld(SimpleNamespace(readings=readings), w, origin, raw, broken)
    assert broken["anchor"][0] == starts[1]
    assert broken["stage"].item() == "unchanged"
    assert not broken["complete_18_motor"].any()
    assert broken["unchanged_motor"][0, 1] == 1
    assert broken["unchanged_samples"][32, 1] == raw["samples"][starts[1]+32, 1]-1. or (
        broken["unchanged_samples"][32, 1]+1. == raw["samples"][starts[1]+32, 1])


def test_donor_latch_and_first_relay_after_changeover():
    from scripts.initiative_pilot import WIRING, fingerprint, schedule
    n = 480
    donor = dict(before=np.arange(15)*1e-6, samples=np.arange(n*15).reshape(n, 15)*1e-6)
    origin = np.vstack([donor["before"], donor["samples"]])
    for condition in ("detached", "exchange", "frozen", "no_return", "rotate_pause",
                      "no_initiative"):
        linked, external = schedule(condition, donor, n=n)
        np.testing.assert_array_equal(external, origin[:-1, 6:10])
        if condition == "detached":
            assert not linked.any()
        else:
            np.testing.assert_array_equal(linked[:n//2], np.tile([1, 1, 0, 0], (n//2, 1)))
            np.testing.assert_array_equal(linked[n//2:], np.tile([0, 0, 1, 1], (n//2, 1)))
        np.testing.assert_array_equal(external[n//2], donor["samples"][n//2-1, 6:10])
    assert leads(WIRING) == ((3, 0), (2, 1), (0, 3), (1, 2))
    assert fingerprint()["dt"] == .002
    with pytest.raises(ValueError):
        schedule("unknown", donor)


def test_recorder_with_an_open_actuator_circuit():
    """Silence is imposed mechanically. No neural activity can drive the arm."""
    from scripts.initiative_trace import record
    # Model the pass-through of measurements on an isolated mechanical replay.
    # Repeated prescribed zeros make the missing actuator path testable.
    w = FIXTURE
    p = initiative(9608, "no_initiative")
    n = 161
    zero = np.zeros((n, 4), np.uint8)
    prescribed = run(w.body(), zero)
    body = w.body()
    raw, profile = {}, {}
    def replay(command, switches, donor):
        np.testing.assert_array_equal(command, zero[0])
        recorded_step(zero[0], np.ones(4), donor)
    recorded_step = body.step
    body.step = replay
    record(p, w, body, prescribed["linked"], prescribed["external"], raw, profile)
    for k, v in prescribed.items():
        np.testing.assert_array_equal(v, raw[k])
    assert profile["loop_ns"] > profile["receptors_brain_and_motor_ns"] > 0


def test_no_qualification_with_missing_or_unrelated_measurements():
    from scripts.initiative_effect import stats, validate_pairs
    data = []
    for k in range(12):
        t = 10+384*k
        row = dict(start=t, candidate=k % 5, q=t-9, complete=True, phase=t % 24,
                   loaded=True, fresh=0, held_at_start=False, on_target=1, width=200,
                   credit=4, steps=30, marked=True, lead=0, route="local",
                   context=[0]*4, forecast=[7]*4, outcome=[1]*4)
        omitted = int(k >= 10 or k % 5 == 4)
        row["fork"] = dict(length=159, actual=[1]*4, withheld=[omitted]*4, contrast=[1-omitted]*4)
        row["pair"] = "1"+str(omitted)
        data.append(row)
    full = {r["start"]: r["fork"] for r in data}
    validate_pairs(data, full)
    assert stats(data, paired=True)["effect_gate"]
    for index in (0, 4, 11):
        partial = full.copy()
        del partial[data[index]["start"]]
        with pytest.raises(ValueError):
            validate_pairs(data, partial)
    with pytest.raises(ValueError):
        validate_pairs(data+[data[0]], full)
    for k, v in (("actual", [0]*4), ("length", 158), ("contrast", [-1]*4)):
        altered = full.copy()
        altered[10] = {**full[10], k: v}
        with pytest.raises(ValueError):
            validate_pairs(data, altered)
    for r in data[-2:]:
        del r["fork"], r["pair"]
    with pytest.raises(ValueError):
        stats(data, paired=True)


@pytest.mark.parametrize("col,noise", [(14, 2e-10), (15, 5e-9)])
def test_original_c3_tolerances(col, noise):
    from scripts.initiative_effect import check_branch
    w = FIXTURE
    body = w.body()
    raw = run(body, np.zeros((35, 4), np.uint8))
    check_branch(body, raw, w)
    raw["samples"][10, col] += noise
    with pytest.raises(ValueError):
        check_branch(body, raw, w)


def test_failed_physical_step_preserves_input_and_command():
    from scripts.initiative_trace import record
    w = FIXTURE
    body = w.body()
    p = initiative(9112, "no_initiative")
    raw = {}
    zero = np.zeros((30, 4), np.uint8)
    def broken(command, switch, remote):
        raise RuntimeError("injected")
    body.step = broken
    with pytest.raises(RuntimeError):
        record(p, w, body, zero, zero.astype(float), raw, {})
    assert raw["attempted"].item() == raw["complete_ticks"].item() == 0
    assert raw["neural_ticks"].item() == 1
    assert raw["x"][0, -1] == 1 and raw["packed"][0].any()
    assert not raw["motor"][0].any()


def test_modeled_support_saturation_is_measured():
    from scripts.initiative_effect import check_branch
    w = FIXTURE
    body = w.body()
    m = body.model
    r = run(body, np.zeros((35, 4), np.uint8))
    bias = m.actuator_biasprm[1]
    base = r["samples"][0, 56]*m.actuator_gainprm[1, 0]+bias[0]+bias[1]*r["samples"][0, 1]
    r["start"][16] = r["velocity"][1] = (4.-base)/bias[2]
    r["samples"][0, 30] = 3.5
    assert check_branch(body, r, w)["support_clipped"] == 1
    r["samples"][0, 30] = 3.49
    with pytest.raises(ValueError, match="support effort"):
        check_branch(body, r, w)
