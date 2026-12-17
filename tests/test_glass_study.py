"""No registered trials. Excluded physics and synthetic observers with known reversals."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from scripts.glass_acquisition import connection, live
from scripts.glass_archive import anatomy
from scripts.glass_effect import Point, panel
from scripts.glass_field import Visibility
from scripts.glass_forecast import METHODS, compare, crossed
from scripts.glass_plan import EXCLUDED, FRAMES, LENSES, PULSE, RATE, TIMES, TRIALS, queries
from scripts.glass_score import acute, decisions, effects, summary
from scripts.glass_study import _sum, recover, store
from scripts.glass_use import EFFECTS
from scripts.glass_witness import physics
from src.looking_glass import Camera, Pair, scene
from src.visual_self import visual


def test_balance_and_counterfactual_switch():
    assert len(TRIALS) == 37
    assert len({seed for t in TRIALS for seed in t.seeds}) == 74
    assert len(set((t.cable, t.mount) for t in TRIALS[:32])) == 32
    for start in (0, 16):
        panel = TRIALS[start:start+16]
        assert set(Counter((t.mount, t.flipped) for t in panel).values()) == {2}
        assert set(Counter((t.cable, t.flipped) for t in panel).values()) == {1}
        for t in panel:
            x = t.wiring("cross")
            a = t.wiring("stay")
            assert np.array_equal(a[:24000], x[:24000])
            assert np.array_equal(a[24000:48000], x[24000:48000, ::-1])
            assert np.array_equal(a[48000:], x[48000:])
    with pytest.raises(ValueError, match="permutation"):
        connection(np.array([[1, 1]]), 1)
    for lens in LENSES:
        m = scene(lens)
        camera = Camera(m, lens)
        field = Visibility(camera)
        a, b, overlap, boundary = field.measure(Pair(m, EXCLUDED.cables).data)
        assert a and b and not overlap and not boundary
        g = [int(np.flatnonzero(field.body == j)[0]) for j in range(2)]
        assert not field.independent(g)
        assert field.independent([g[0], g[0]])


def test_sham_integration_and_boundary(tmp_path):
    m = scene()
    cable = EXCLUDED.cables
    cams = [Camera(m)]*35
    p = (visual(9064), visual(9403))
    n = len(cams)*RATE
    w = np.tile([0, 1], (n, 1))
    w[144:576] = (1, 0)
    z = live(p, cams, Pair(m, cable), n, wiring=w)
    fixed = live(p, cams, Pair(m, cable), n)
    assert np.array_equal(z.frames[:7], fixed.frames[:7])
    assert np.array_equal(z.physical[:288], fixed.physical[:288])
    assert not np.array_equal(z.physical, fixed.physical)
    physics(z, m, cable, cams, wiring=w)
    with pytest.raises(ValueError, match="motor decoding"):
        physics(z, m, cable, cams)
    panels = panel(z, m, cams[0], cable,
                   [Point(248, 1, 10, PULSE), Point(274, 0, 11, PULSE)])
    assert panels["images"].shape == (2, 5, 2, 28, 48)
    assert (panels["images"][0, 0] != panels["images"][0, 1]).any()
    assert not panels["contacts"].size and not panels["visible"][..., 2:].any()
    path = tmp_path/"small.npz"
    receipt = store(path, anatomy(p[0]), False)
    assert store(path, anatomy(p[0]), True) == receipt
    assert _sum(recover(path, receipt)) == receipt["values"]
    altered = store(path, anatomy(p[1]), True)
    with pytest.raises(ValueError, match="raw values"):
        recover(path, altered)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="archive"):
        recover(path, receipt)


def test_signed_difference_and_zero_counterfactual():
    example = np.eye(4)
    cross = crossed(example, example)
    assert cross["gain"] == cross["energy"] == .5
    assert crossed(example, np.zeros_like(example))["gain"] == -.5
    assert crossed(np.zeros_like(example), example)["gain"] == 0
    assert crossed(example, np.roll(example, 1, axis=0))["gain"] < 0


def test_retain_exact_tie_and_reject_mistimed_probe():
    q = queries()
    signal = np.zeros((len(q), 3, 4, 11))
    signal[:, 0, 0, :] = 1
    labels = q.repeat(2)
    images = np.zeros((len(labels), 5, len(TIMES), 1, 11), np.uint8)
    images[::4, 0, :, :, 0] = 255
    images[2::4, 0] = 255
    images[1::2, 0, :, :, :6] = 255
    dates = np.column_stack((labels*RATE+10, np.tile([0, 1], len(q)), labels,
                             np.full(len(labels), PULSE), np.full(len(labels), -1)))
    reports = [dict(estimates=signal)]*2
    trials = dict(images=images, events=dates)
    d = compare(reports, trials)
    a = summary(d, np.arange(10), 0, 0)
    assert a["correct2"] == 1 and a["A4"] == 0 and a["update4"] == 0
    for col in range(5):
        wrong = dates.copy()
        wrong[0, col] += 1
        with pytest.raises(ValueError):
            compare(reports, dict(trials, events=wrong))


def test_effect_integer_ties_and_real_reversals():
    data = np.zeros((3, len(EFFECTS)))
    data[:, EFFECTS.index("against_others")] = (1, -2/3, -1/3)
    assert effects(data)["other3"] == 0
    marks = np.array([[1610, 0, 1, 38660, 0, 38670, 1, 4, 2, 5, 0]])
    rows = np.zeros((1, len(EFFECTS)))
    rows[0, :7] = [1610, 0, 1, 38660, 143, 0, 4]
    rows[0, -5:] = [2, 3, 0, 0, 0]
    std = rows.copy()
    std[0, 6] = 1
    std[0, EFFECTS.index("against_cut")] = -1
    trial = dict(interrupt0_cuts=marks, interrupt1_cuts=marks[:0], real=rows, standard=std)
    result = acute(trial)
    assert result["redirect_actual"] == result["redirect_standard"] == -1
    with pytest.raises(ValueError, match="repeated"):
        acute(dict(trial, standard=np.vstack([std, std])))


def example():
    loss = {name: .1 for name in METHODS}
    loss["forecast"] = .01
    x = dict(probes=10, correct2=2, A4=32, G4=15, averaged4=3, dot2=11, E=23,
             old4=-11, update4=43, opponent2=[2, 1], factual=dict(loss=dict(all=loss)))
    y = dict(x, old4=32, update4=0)
    r = dict(realized=2, against_reverse=1, other3=1)

    def case(m):
        return dict(periods=[[dict(late=deepcopy(m)) for _ in (0, 1)] for _ in range(3)])

    return dict(cross=dict(**case(x), real=r, together=[[[1, 1, 1]]*2]*2,
                           acute=dict(changes=3, altered=2, redirect_actual=1, redirect_standard=1),
                           standard=dict(against_cut=1, other3=1)),
                stay=dict(**case(y), real=r),
                **{k: dict(real=dict(realized=1))
                   for k in ("open", "reverse", "diffuse", "vertical", "horizontal", "synchronous", "still")})


def test_conjunctive_gates_cannot_be_rescued_by_activity():
    block = [example() for _ in range(16)]
    assert all(decisions(block)["passed"].values())
    negative = deepcopy(block)
    for unit in negative:
        unit["cross"]["together"][0][0][2] = 0
    assert not decisions(negative)["passed"]["body_specific_use"]
    for unit in block:
        unit["cross"]["acute"]["redirect_standard"] = 0
        unit["cross"]["acute"]["redirect_actual"] = 0
    out = decisions(block)["passed"]
    assert out["recruited"] and not out["selection"] and not out["body_specific_use"]
    for unit in block:
        for p in unit["cross"]["periods"]:
            p[1]["late"]["update4"] = 0
    out = decisions(block)["passed"]
    assert out["correspondence"] and not out["following"]
    block[2]["stay"]["periods"][2][0]["late"]["E"] = 0
    assert not decisions(block)["passed"]["correspondence"]
    with pytest.raises(ValueError):
        decisions(block[:15])
