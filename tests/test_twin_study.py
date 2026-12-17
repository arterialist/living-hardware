"""A6b calibration, synthetic limits and broken custody tests."""
from dataclasses import asdict
from fractions import Fraction

import numpy as np
import pytest

from scripts import twin_score as score
from scripts import twin_study as study
from scripts.mirror_archive import acquire
from scripts.revisit_record import message
from scripts.twin_plan import Case, PAIRS, Pair
from src.mirror import mirror
from src.mirror_body import Rig, model


def test_two_receipts_have_different_history():
    releases = np.ones((6, 42), bool)
    releases[0] = releases[-1] = False
    releases[3:5, -1] = False
    teachers = np.zeros_like(releases)
    teachers[1, -2:] = True
    d = dict(releases=releases, teachers=teachers,
             payment_at=np.array([0, 174, 175, 678, 679, 960]))
    assert score.exact_priors(d, 169) == [Fraction(1, 2)]*2
    assert score.exact_priors(d, 673) == [Fraction(79, 128)]*2
    assert score.exact_priors(d, 841) == [Fraction(79*49, 128*64), Fraction(79, 128)]


def test_zero_attribution_fails_criteria():
    values = []
    for pair in PAIRS[:128]:
        trials = {j.name: dict(score=0., queries=491, identity=.5, both=0, x_count=0,
                               x_opposed=0) for j in study.inventory(pair)}
        values.append(dict(measures=score.contrasts(pair, trials, []),
                           initial=dict(loss="none", certified=False), trials=trials))
    dist = score.distribution([x["measures"] for x in values])
    assert dist["oppose_identity"]["mean"] == .5
    assert not any(score.decisions(values, dist)["results"].values())


def test_confirmed_disagreed_and_equal_exposures(monkeypatch):
    # Excluded phases and geometry. Score no effects from these trials.
    pair = Pair(9064, 0, 0, -1, 1, True)
    m = model(Rig(True, 3.123, 1.13, .095))
    db = study.Twins()
    jobs = study.inventory(pair)
    monkeypatch.setattr(study, "acquire", lambda *a: acquire(*a, steps=14400))
    for j in jobs[:3]:
        p = mirror(j.seed, j.variant)
        state, pending = {}, {}
        _, _, raw = study.analyze_item(m, j, p, pending, {}, lambda: 0., db, state)
    events = message(raw["probes"])
    assert message(pending["fork_done"]) == events
    assert {r["disagreement"] for r in events} == {False, True}
    for ev in events:
        result = score.facts(j, state, ev, raw)
        assert result["discrepancies"] == []
        if not ev["disagreement"]:
            assert not result["switched"]
        for key in ("exchange", "omit", "intact"):
            rows = raw[f"{ev['start']}_{key}_actions"]
            assert np.all(rows.sum(1) <= 1)


def test_small_replicated_chain(tmp_path, monkeypatch):
    pair = Pair(9064, 0, 0, -1, 1, True)
    short = [Case(pair, "record", j) for j in range(2)]
    short.extend(Case(pair, scene, i) for scene in ("oppose", "agree") for i in range(2))
    monkeypatch.setattr(study, "inventory", lambda p: tuple(short))
    monkeypatch.setattr(study, "acquire", lambda *a: acquire(*a, steps=1104))
    study.run(tmp_path, pair, False)
    with pytest.raises(FileNotFoundError):
        study.lock(tmp_path, pair)
    study.run(tmp_path, pair, True)
    meta, logs = study.lock(tmp_path, pair)
    assert len(logs) == 2 and logs[0]["token"] != logs[1]["token"]
    assert meta["lives"][2]["lineage"]["prefix"] == meta["lives"][3]["lineage"]["prefix"]
    wrong = tmp_path/pair.name/"instrument.xz"
    with wrong.open("ab") as f:
        f.write(b"X")
    with pytest.raises(ValueError):
        study.lock(tmp_path, pair)
