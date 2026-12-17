"""Excluded fixtures for A5a. No autonomous lives or enrolled stimulation here."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.armature_trace import run
from scripts.calibrate_armature import canonical
from scripts.initiative_effect import leads
from scripts.initiative_trace import currents
from scripts.revisit_bench import NAMES, forecasts, measure
from scripts.revisit_body import audit_panel, check_life, interval, onsets, panel
from scripts.revisit_measures import average_pairs, direction_pairs, history, branch_check
from scripts.revisit_neural import anatomy, inspect_neural, neural_forks
from scripts.revisit_plan import (
    LIVES, MODELS, ROUTES, SEEDS, WINDOW, Life, calendar, cluster, composite, connections,
    external, inventory,
)
from scripts.revisit_record import Matches, afferents, message, put, retain, unpack, vector
from scripts.revisit_score import allocation, comparison, conclude, read_life
from scripts.revisit_study import fingerprint
from scripts.verify_initiative import electrical
from scripts.verify_revisit import independent
from src.active_instrument import Wiring
from src.initiative import initiative
from src.revisit import VARIANTS, revisit

EXCLUDED = Wiring((2, -1), (3, 2, 0, 1), (1, 2, 0, 3), (2, 3, 0, 1))


def test_registration_without_stimulation():
    assert len(LIVES) == len(set(LIVES)) == 161
    assert len(MODELS) == 18 and sum(j.physical for j in LIVES) == 62
    for seed in SEEDS:
        c = cluster(seed)
        inv = inventory(c)
        assert len(inv["calendar"]) == 56 and len(inv["forks"]) == 8
        assert set(l.phases(c) for l in LIVES) == {seed, 100000+seed, 200000+seed}
        assert [k for k, _ in leads(c.wiring)] == [k for k, _ in inv["leads"]]
        cols = np.array([connections(Life("intact", r), c) for r in ROUTES])
        assert np.all(cols.sum(0) == 4)
        for b in c.boundaries:
            assert np.all(np.bincount(cols[:, b-1, 0]*2+cols[:, b, 0]) == 2)
        for i, t in enumerate(calendar(c.boundaries)):
            assert t % 24 == i % 28 % 24
            q, e = interval(t)
            assert e == q+168 and 136 <= e-t <= 159
    f = np.array([[k for k, _ in leads(cluster(s).wiring)] for s in SEEDS[:4]])
    np.testing.assert_array_equal(np.sort(f, 0), np.broadcast_to(np.arange(4)[:, None], (4, 4)))
    assert len(canonical(fingerprint(cluster(11)))) > 5000


def test_lagged_donors_and_immutability():
    x = np.arange(15*29).reshape(29, 15).astype(float)
    flags = np.zeros((28, 4), np.uint8)
    flags[:14, :2] = flags[14:, 2:] = 1
    y = composite(dict(samples=x[1:], before=x[0], linked=flags, external=np.zeros_like(flags)))
    np.testing.assert_array_equal(y, flags*x[:-1, 6:10])
    with pytest.raises(ValueError):
        y[10] = 0
    with pytest.raises(ValueError):
        external(Life("intact", "XYX"), {"donor": y})
    c = cluster(11)
    a, b = [Life("intact", route) for route in ("XYX", "XXX")]
    t = c.boundaries[0]
    assert history(a, c, t-200) == history(b, c, t-200)
    assert history(a, c, t-12) != history(b, c, t-12)


@pytest.mark.parametrize("v", (*VARIANTS, "a4", "a4_pool"))
def test_detached_forecast_replay(v):
    p = (initiative(9467, "no_context" if v == "a4_pool" else "intact")
         if v.startswith("a4") else revisit(9467, v))
    x = electrical(9467).reshape(-1, 14)
    trial = p.graph.compile().run(x)
    raw = dict(x=x, motor=trial.spikes(p.motor), packed=trial.packed)
    s, z, metrics = inspect_neural(p, raw, [313, 717])
    assert metrics["starts"] == len(raw["starts"])
    assert len(canonical(anatomy(p))) > 20000
    scores = measure(p, raw, s)
    assert scores["prediction"].shape == (len(scores["issue"]), len(NAMES), 4)
    if v == "no_initiative":
        assert not len(scores["issue"])
    if v == "intact":
        raw["motor"][31, 0] ^= 1
        with pytest.raises(ValueError, match="wrong electrodes"):
            inspect_neural(p, raw, [313, 717])


def test_forks_and_earliest_start():
    p = revisit(9467)
    x = independent(18000)
    z = p.graph.compile().run(x)
    raw = dict(x=x, motor=z.spikes(p.motor), packed=z.packed)
    b = (1000, 9500)
    state, z, _ = inspect_neural(p, raw, b)
    assert len(raw["starts"]) == 42
    data = {}
    neural_forks(p, raw, z, b, data)
    assert data["fork_rows"].shape == (40, 32)
    assert data["fork_trace"].shape == (40, 2, 32)
    assert data["fork_rows"][::5, -3:].min() == 924
    assert data["fork_rows"][:, -1].min() < 924
    measure(p, raw, state)
    ids = message(vector(anatomy(p)))
    raw.update(bouts=z.spikes(p.bout), proposed=z.spikes(p.proposal))
    for row, r in zip(data["fork_rows"], data["fork_packed"], strict=True):
        branch_check(raw, ids, row, r)
        for column in (2, 3, 4, 9, 23, -1):
            bad = row.copy()
            bad[column] += 1
            with pytest.raises(ValueError):
                branch_check(raw, ids, bad, r)


def test_fork_timing_pressure_and_corruption(tmp_path):
    w = EXCLUDED
    origin, n = w.body(), 3000
    motor = np.zeros((n, 4), np.uint8)
    starts = np.arange(18, n, 600)
    for a, t in enumerate(starts[:4]):
        motor[t:t+180, a] = 1
    grid = [18, 97, 1489]
    for source in (0, 1):
        raw = run(origin.branch(), motor, np.full_like(motor, source))
        raw.update(x=currents(raw, w), starts=starts, actions=np.arange(5), ends=starts+180)
        assert check_life(origin, raw, w)["peak_normal"] > .15
        assert len(onsets(raw, w, origin)) == 5
        data = panel(w, origin, raw, (), {}, grid)
        assert data["anchor"].shape == (8, 4)
        assert data["anchor"][:2, 0].tolist() == [18, 18]
        y = data["outcomes"]
        target = leads(w)[0][1]
        assert y[0, 0, target] == source and y[0, 1, target] == 0
        assert (data["effects"][:, 2:6, 4] == -1).all()
        assert (data["effects"][:, 6:, 3] > 0).all()
        assert data["effects"][0, 6, 2] > .15
        assert data["effects"][0, 6, 5] >= 0
        path = tmp_path/f"trial-{source}.xz"
        a = put(path, data, True)
        assert put(path, panel(w, origin, raw, (), {}, grid), False) == a
        for key, coord in (("physical_sha", (0, 2, 2)), ("angles", (4, 8, 1)),
                           ("effects", (5, 0, 6)), ("measures", (0, 2, 7))):
            changed = unpack(path)
            changed[key][coord] += 1
            with pytest.raises(ValueError, match="changed archive"):
                put(path, changed, False)
        bad = unpack(path)
        bad["effects"][0, 3, 0] = 100
        with pytest.raises(ValueError):
            audit_panel(raw, w, bad, grid)
        if not source:
            bad = unpack(path)
            bad["angles"][0, 2, target] = .14
            bad["outcomes"][0, 2, target] = 1
            with pytest.raises(ValueError, match="external"):
                audit_panel(raw, w, bad, grid)
        raw["samples"][28, 0] += .02
        fail = {}
        with pytest.raises(ValueError, match="unchanged"):
            panel(w, origin, raw, (), fail, grid)
        assert fail["probe"][0] == 18


def test_forecast_maturity_and_suffix():
    readings = np.zeros((73, 4), np.uint8)
    readings[8] = [0, 1, 0, 1]
    reports = np.full((73, 5, 4), 4)
    anchors = np.array([1, 8, 17, 33])
    actions = np.zeros(4, int)
    before = forecasts(readings, reports, anchors, actions)
    np.testing.assert_array_equal(before[0, NAMES.index("last")], np.full(4, .5))
    np.testing.assert_array_equal(before[1, NAMES.index("last")], readings[8])
    np.testing.assert_array_equal(before[1, NAMES.index("action")], .25+.5*readings[8])
    np.testing.assert_array_equal(before[1, 1], [.25, .75, .25, .75])
    readings[18:] = 1
    after = forecasts(readings, reports, anchors, actions)
    np.testing.assert_array_equal(before[:3], after[:3])
    assert (before[3] != after[3]).any()
    with pytest.raises(ValueError):
        forecasts(readings, reports, anchors[[0, 0]], actions[:2])


def test_detached_full_length_archive_without_an_agent(tmp_path):
    # Measured beforehand under a prescribed quiet tape. No loop back to physics.
    w = EXCLUDED
    c = SimpleNamespace(boundaries=(9917, 20142), wiring=w)
    job = Life("no_initiative", "XYX")
    origin = w.body()
    linked = connections(job, c)
    donor = np.zeros((30000, 4), float)
    donor[8000:13000, 0] = .009
    raw = run(origin.branch(), np.zeros_like(linked), linked, donor)
    tape = currents(raw, w)
    p = revisit(9729, "no_initiative")
    raw.update(packed=p.graph.compile().run(tape).packed, x=tape)
    physical = check_life(origin, raw, w)
    s, z, metrics = inspect_neural(p, raw, c.boundaries)
    assert not len(raw["starts"])
    m = Matches(c)
    assert m.check(job, 9729, p, z, raw) is None
    data = retain(raw, z, s, p, c.boundaries)
    data.update(measure(p, raw, s))
    data["measurements"] = vector(dict(physical=physical, neural=metrics, events=[], residual=None))
    path = tmp_path/"capture.xz"
    a = put(path, data, True)
    fresh = unpack(path, a["digest"])
    assert afferents(fresh).tobytes() == tape.tobytes()
    scored = read_life(fresh, c, job, set(), [])
    assert scored["errors"]["all"][0] == 0
    assert scored["stages"][0][1]["wait"] == [WINDOW, WINDOW]
    assert scored["stages"][0][1]["late"]["empty"] == 14
    canonical(scored)
    raw["samples"][20, 1] += .01
    with pytest.raises(ValueError, match="paired mismatch"):
        m.check(job, 9729, p, z, raw)


def test_specificity_requires_both_doses_and_local_omission():
    c = SimpleNamespace(wiring=EXCLUDED, boundaries=(1440, 2750))
    labels = leads(EXCLUDED)
    q, end = interval(77)
    x = dict(anchor=np.array([[77, 0, q, end]]), linked=np.zeros((end, 4), np.uint8),
             readings=np.zeros((4, 4)), gain=np.ones((4, 4)), reports=np.zeros((4, 5, 4)),
             outcomes=np.zeros((1, 10, 4), int))
    x["linked"][:, labels[0][0]] = 1
    a, b = labels[0][1], labels[3][1]
    index = (q-1)//24
    x["reports"][index, 0, a] = x["reports"][index, 3, b] = 6
    x["reports"][index, 4, b] = 6
    x["outcomes"][0, [2, 6], a] = 1
    x["outcomes"][0, [1, 5, 9], b] = 1
    job = Life("intact", "XYX")
    rows = direction_pairs(x, c, job, 0)
    assert len(rows) == 1
    assert rows[0]["choice"] == 1 and rows[0]["relative"] == .75 and rows[0]["matched"]
    assert average_pairs([[], rows, rows*2])["full"]["choice"] == 1
    x["outcomes"][0, 9, b] = 0
    assert not direction_pairs(x, c, job, 0)
    x["outcomes"][0, 9, b] = 1
    x["outcomes"][0, 1, a] = 1
    assert not direction_pairs(x, c, job, 0)


def assigned_table(n=15, k=10):
    def side(v):
        return dict(movement=25, new=v, old=25-v)
    def pair():
        contrast = dict(changed=side(n), sham=side(k), added=n-k,
                        numerator=2*(n-k), D=(n-k)/28)
        return dict(late=contrast, both=2)
    def cell(seed):
        m = {name: dict(combined=0, wait=8000, vigor=[1, 5, 7., 11], work_ratio=[7, 1]) for name in MODELS}
        m["intact"].update(combined=4*(n-k), efficacy=[dict(passed=True)]*2, wait=3000,
                           first=pair(), restored=pair(), delayed=pair())
        m["slow"]["wait"] = 7000
        p = {name: {"full": dict(choice=v, relative=v, n=20)}
             for name, v in (("intact", .2), ("rotate_pause", .1))}
        return dict(seed=seed, models=m, local=[dict(passed=True)]*2,
                    acute=[7, 0, 0, 3, 0], recovery_changes=1, readings=10, specificity=p,
                    risks={name: int(j > 1) for j, name in enumerate(NAMES)})
    return [cell(s) for s in SEEDS]


def test_inclusive_percentage_exact_fractions():
    # 3/5 - 2/5 in binary64 falls just short of 1/5.
    baseline = assigned_table()
    result = conclude(baseline)
    assert result["allocation"] and result["directional"] and result["pause"]
    assert result["general_revisit"] and result["competitive"]
    assert result["stages"]["first"]["gap"] == .2
    assert not allocation(assigned_table(14, 9), "first")["passed"]
    assert not allocation(assigned_table(15, 11), "first")["passed"]
    assert allocation(assigned_table(16, 10), "first")["passed"]
    baseline[0]["models"]["intact"]["first"]["late"]["changed"]["movement"] = 7
    assert not conclude(baseline)["allocation"]


def test_conditional_gates_do_not_rescue_each_other():
    group = assigned_table()
    group[0]["models"]["no_return"]["combined"] = 20
    group[1]["risks"]["last"] = 0
    group[2]["recovery_changes"] = 0
    group[3]["specificity"]["rotate_pause"]["full"]["n"] = 19
    group[4]["acute"][1] = 7
    result = conclude(group)
    assert result["allocation"] and result["physical"]
    for flag in ("directional", "competitive", "general_revisit", "pause", "return_control"):
        assert not result[flag]
    with pytest.raises(ValueError):
        conclude(group[:4])


def test_witness_requires_completed_second_execution(tmp_path):
    from scripts.calibrate_armature import write
    from scripts.revisit_study import check_passes, execution_receipt
    first, second = tmp_path/"first", tmp_path/"second"
    manifest = dict(environment="source", lives=[dict(
        raw=f"raw{i}", observation=dict(digest=f"content{i}")) for i in range(161)])
    for index, folder in enumerate((first, second)):
        folder.mkdir()
        write(folder/"manifest.json", manifest)
        if index:
            with pytest.raises(FileNotFoundError):
                check_passes(first, second, manifest)
        token = "token"+str(index)
        with (folder/"profile.jsonl").open("x") as log:
            for i, job in enumerate(LIVES):
                log.write(canonical(dict(name=job.tag, pid=12+index, ticks=30000, loop_ns=2,
                    inspect_ns=2, store_ns=1, cpu=i+1, wall=i+1, rss=16, token=token,
                    raw="raw"+str(i), digest="content"+str(i),
                    mode="verify" if index else "acquire"))+"\n")
        write(folder/"execution.json", execution_receipt(folder, manifest, bool(index), token))
    check_passes(first, second, manifest)
    p = second/"profile.jsonl"
    p.write_text(p.read_text().replace("content9", "content8"))
    with pytest.raises(ValueError):
        check_passes(first, second, manifest)


def test_reciprocal_schedules_stalls_and_capped_waits():
    c = cluster(23)
    values = {}
    for route in ROUTES:
        phase = int(route[1] == "Y")
        b = c.boundaries[0]
        t = b+(np.arange(28)*308+8)
        x = {"starts": t, "actions": np.zeros(28, int),
             "gain": np.zeros((1250, 4)), "reports": np.ones((1250, 5, 4)),
             "bouts": np.zeros((30000, 5)), "ready": np.ones(30000),
             "impulse": np.zeros((30000, 5)), "proposed": np.zeros((30000, 5))}
        # Fabricated schedule with legal slot indices for scoring arithmetic alone.
        labels = leads(c.wiring)
        for j, at in enumerate(t):
            key = phase*2+j % 2
            a = next(k for k, (v, _) in enumerate(labels) if v == key)
            x["actions"][j] = a
            x["proposed"][at-2, a] = 1
        case = Life("intact", route)
        from scripts.revisit_measures import stage
        data = [stage(x, c, 0, a, None, case) for a in range(2)]
        values[case.tag] = dict(stages=[data])
        assert data[1-phase]["wait"] == [WINDOW]*2
    compared = comparison(values, "intact", 0, (("XYX", "XXX"), ("YXY", "YYY")))
    assert compared["late"]["D"] == 1
    assert compared["effective_wait"] is None and not compared["effective_tested"]
    assert compared["successes"] is None and compared["both"] == 2
    canonical(compared)


def test_impulse_thresholds_both_wirings_and_sham_switch():
    from scripts.revisit_measures import changes, vigor
    from scripts.revisit_score import vigor_ratio

    def example(yaw, wrist, swap):
        tape = np.zeros((yaw+wrist, 4), np.uint8)
        tape[:yaw, 2 if swap else 1] = 1
        tape[yaw:, 0 if swap else 2] = 1
        w = Wiring(motor=(-2, 1) if swap else (1, -2))
        m = dict(physical=dict(absolute_work=.75, command_absolute=[yaw*1.84*.002, wrist*2.8*.002]))
        values = vigor(dict(actions=np.arange(4), motor=tape), m, w)
        return dict(vigor=values, work_ratio=[3, 4])

    for swapped in (False, True):
        a, b = example(1980, 9188, swapped), example(1600, 12060, swapped)
        assert a["vigor"][3] == 367120 and b["vigor"][3] == 458900
        assert vigor_ratio(a, b)[1] and vigor_ratio(b, a)[1]
        low = example(1979, 9188, swapped)
        assert not vigor_ratio(low, b)[1] and not vigor_ratio(b, low)[1]
    c = cluster(11)
    assert changes(Life("intact", "XXX"), c, 9481, 9510) == (True, False)
    assert changes(Life("intact", "XYX"), c, 9481, 9510) == (True, True)
    assert changes(Life("intact", "XYX"), c, 9481, 9509) == (False, False)
