"""Excluded A6a assemblies and a short chain of custody rehearsal."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from scripts import mirror_study as study
from scripts.mirror_archive import expand, tape
from scripts.mirror_bench import association
from scripts.mirror_effect import panel, reproduce
from scripts.mirror_plan import CABLES, SEEDS, Trial, inventory, sign_map
from scripts.mirror_record import World, check_physics, live_run
from scripts.mirror_score import evaluate, gain, nearest, rates, trial
from scripts.revisit_record import unpack
from src.mirror import mirror
from src.mirror_body import Follower, Rig, leads, model


def test_inventory_no_exposure():
    for seed in SEEDS:
        items = inventory(seed)
        assert len(items) == 378
        assert len({(j.kind, j.variant, j.wire, j.side) for j in items}) == 378
        assert sum(j.dense for j in items) == 10
        assert len([j for j in items if j.kind == "split"]) == 64
    assert len(set(CABLES)) == 8
    for cable in CABLES:
        for coil, coordinate in zip(leads(cable), sign_map(cable), strict=True):
            assert coil[coordinate//2] == 2*(coordinate % 2)-1
    with pytest.raises(ValueError):
        inventory(9064)
    with pytest.raises(ValueError):
        World((1, -2), (2, 0))
    with pytest.raises(ValueError):
        leads((2, 2))


def test_physical_integrity_and_offline_copies():
    m = model(Rig(True))
    w = World((-2, 1), (1, 0))
    p = mirror(9051, "no_return")
    b = Follower(m, w.cable)
    with pytest.raises(ValueError):
        b.step(np.array([1, 1, 0, 0]))
    with pytest.raises(ValueError):
        live_run(p, b, w.live, 3000, np.zeros((3000, 2), np.int32))
    pending = {}
    z = live_run(p, b, w.live, 3000, pending=pending)
    assert pending["progress"].tolist() == [3000, 3000, 6000, 5]
    assert len(check_physics(p, m, w, z)) == 2
    reproduce(m, w.cable, z)
    raw = panel(m, w.cable, z)
    assert raw["endpoint"].shape[1:] == (6, 2)
    assert (z.physical[:, -1] > 1).any()
    assert (z.physical[:, -1] == 0).any()
    assert (np.abs(raw["endpoint"][:, 1]-raw["endpoint"][:, 0]) > .1).any()
    assert ((raw["onset"][:, 1] > raw["onset"][:, 4])).any()
    for k in (0, 1, 2, 3):
        values = z.contacts.copy()
        values[0, k] += .25
        altered = replace(z, contacts=values)
        with pytest.raises((ValueError, AssertionError)):
            check_physics(p, m, w, altered)
    values = z.contacts.copy()
    values[0, 4] += .125
    with pytest.raises(ValueError):
        reproduce(m, w.cable, replace(z, contacts=values))
    values = z.physical.copy()
    values[-1, 1] += .001
    with pytest.raises(ValueError):
        reproduce(m, w.cable, replace(z, physical=values))
    with pytest.raises(ValueError):
        live_run(p, Follower(m), (1, 1), len(z.live)+1, tape(z.live))


def test_scores_and_denominators():
    for left, right, den, margin in ((70, 6, 800, ".08"), (50, 34, 800, ".02"),
                                      (58, 26, 6400, ".005")):
        assert gain(dict(a=Fraction(left, den)), dict(a=Fraction(right, den)), "a", margin)
        assert not gain(dict(a=Fraction(left-1, den)), dict(a=Fraction(right, den)), "a", margin)
    assert nearest(np.array([-1, -1, 2, 1, 1]), np.array([1, -1, 2, 0, 2])).tolist() == [
        0, 0, 1, -1, 0]
    assert rates(Counter(queries=20, match=8, mismatch=4))["identity"] == .6
    assert not any(evaluate([])["admitted"].values())


def test_rivals_wait_for_outcome():
    x = np.zeros((20, 8), bool)
    currents = np.zeros((480, 9))
    acts = np.array([0, 0])
    origins = np.array([1, 11])
    p, r = association(currents, origins, acts, x)
    x[8, 1] = True
    new, probes = association(currents, origins, acts, x)
    np.testing.assert_array_equal(r[:8], probes[:8])
    np.testing.assert_array_equal(p[:1], new[:1])
    assert not np.array_equal(p[1], new[1])
    assert not np.array_equal(r[8], probes[8])


def test_short_excluded_chain_and_failure(tmp_path, monkeypatch):
    jobs = (Trial("root", "intact", 4, 0), Trial("sender", "intact", 1, 1),
            Trial("free", "intact", 6, 0), Trial("free", "intact", 6, 1),
            Trial("ghost", "intact", 6, 0), Trial("unrelated", "intact", 6, 0))
    longer = study.acquire
    monkeypatch.setattr(study, "acquire", lambda *a: longer(*a, steps=1152))
    monkeypatch.setattr(study, "inventory", lambda seed: jobs)
    seed, code = 9064, 1
    study.run(tmp_path, seed, code, False)
    with pytest.raises(FileExistsError):
        study.run(tmp_path, seed, code, False)
    with pytest.raises(FileNotFoundError):
        study.lock(tmp_path, seed, code)
    study.run(tmp_path, seed, code, True)
    meta, receipts = study.lock(tmp_path, seed, code)
    assert receipts[0]["records"] == receipts[1]["records"]
    folder = tmp_path/study.label(seed, code)
    p = mirror(seed)
    item = meta["lives"][2]["file"]
    state = unpack(folder/item["path"], item["digest"])
    expand(model(Rig(True)), jobs[2], p, state)
    counts = trial(jobs[2], state)
    assert counts["late"]["queries"] == 0 and counts["early"]["queries"] == 39
    state["measured"][0, 1] += .01
    with pytest.raises(ValueError):
        expand(model(Rig(True)), jobs[2], p, state)
    with (folder/item["path"]).open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError):
        study.lock(tmp_path, seed, code)
