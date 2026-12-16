"""Excluded synthetic and development fixtures only."""
from io import BytesIO

import numpy as np
import pytest

from scripts.exp_rail import digest, make, simulate
from src.rail_agent import LIMITS, PERIOD
from src.rail_analysis import (CASES, CUTS, assess, check_timing, credit_ports,
                               design, sensory_only, unpack)


def test_symmetric_and_selective_tapes():
    live = np.zeros((3, 500))
    live[1:] = .009
    idle = np.zeros((2, 500))
    contact = np.ones_like(live)
    tapes = np.full((2, 2, 500), .009)
    m = assess(live, contact, idle, tapes, np.array(1))
    assert m["D"] == 0 and m["stroke"].all()
    tapes[1, 0] = tapes[0, 1] = .012
    m = assess(live, contact, idle, tapes, np.array(1))
    np.testing.assert_allclose(m["improvement"], [3, 3])
    assert m["D"] == pytest.approx(3)
    assert (m["passive_gain"] < 0).all()
    assert not assess(live, contact, idle, tapes, np.array(-1))["stroke"].any()
    with pytest.raises(ValueError, match="invalid contact"):
        assess(live, contact*250, idle, tapes, np.array(1))
    with pytest.raises(ValueError, match="direction"):
        assess(live, contact, idle, tapes, np.array(255))
    with pytest.raises(ValueError, match="replay"):
        assess(live, contact, idle, tapes[:, ::-1], np.array(1))
    with pytest.raises(ValueError):
        design("unknown")


def test_full_clock_and_arrest():
    a = make(891, "intact")
    graph = a.anatomy.graph
    inp = np.random.default_rng(891).integers(0, 2, (96, 20)) * np.r_[LIMITS+1., 1.]
    inp[:, -1] = 0
    inp[0, -1] = 1
    cuts = credit_ports(a.anatomy)
    assert len(cuts) == 537
    records = []
    commands = []
    for i, x in enumerate(inp):
        if i == 47:
            a.engine = a.engine.cut_branch(cuts)
        z = a.engine.run(x[None], PERIOD)
        records.append(z.packed)
        spikes = z.spikes(a.anatomy.motor).sum(0, dtype=np.int32)
        commands.append(spikes[::2]-spikes[1::2])
    packed = np.stack(records)
    unpack(a.anatomy, packed, inp, np.stack(commands), "intact", arrest=48)
    with pytest.raises(ValueError, match="echo"):
        unpack(a.anatomy, packed, inp, np.stack(commands), "intact", arrest=49)
    for region in ("motor", "birth", "assembly", "bank1.read0", "contact"):
        altered = packed.copy()
        i = graph.regions[region][0]
        altered[1, 17, i//8] |= 1 << (i % 8)
        with pytest.raises(ValueError, match="off-clock"):
            check_timing(a.anatomy, altered)


@pytest.mark.parametrize("case", CASES)
def test_closed_loop_short_excluded_seed(case):
    phases = (("birth", 0, 12), ("change", 12, 24), ("restore", 24, 36))
    _, history = simulate(892, "cables", case, phases=phases, anchors=(12,), dense=(0, 11, 12))
    assert history["effect_D"].shape == (1, len(CUTS) if case == "intact" else 1)
    np.testing.assert_array_equal(history["direction"], history["goal"].astype(int) @ [1, -1])
    if case == "zero":
        assert not history["packed"].any() and not history["effect_D"].any()
    if case == "hold":
        assert not history["sent"][12:, 1].any()
    if case == "no_force":
        assert not history["input"][:, 4:8].any() and not history["input"][:, 10:16].any()
    if case == "intact":
        buffer = BytesIO()
        np.savez_compressed(buffer, **history)
        buffer.seek(0)
        with np.load(buffer) as other:
            for key, value in history.items():
                np.testing.assert_array_equal(digest(other[key]), digest(value))


def test_two_cue_predictor_is_causal():
    rng = np.random.default_rng(891)
    current = rng.integers(0, 2, (50, 4))
    changed = current.copy()
    changed[25:] = 1-changed[25:]
    x = sensory_only(current)
    y = sensory_only(changed)
    np.testing.assert_array_equal(x[:25], y[:25])
    assert (x[25:] != y[25:]).any()
    np.testing.assert_array_equal(x[0], np.full(4, .5))


def test_wiring_verification(tmp_path):
    import gzip
    from scripts.exp_rail import N, check_wiring, save_graph, record
    graph = make(891, "intact").anatomy.graph
    dest = tmp_path/"wiring.json.gz"
    key = save_graph(dest, graph)
    with pytest.raises(FileNotFoundError):
        check_wiring(tmp_path, graph)
    record(tmp_path/"done.json", dict(cells=len(graph.cells), contacts=sum(map(len, graph.inputs)),
                                      steps=N, wiring=key))
    check_wiring(tmp_path, graph)
    with pytest.raises(ValueError, match="changed"):
        check_wiring(tmp_path, make(891, "frozen").anatomy.graph)
    dest.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="digest"):
        check_wiring(tmp_path, graph)
