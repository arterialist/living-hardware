"""A3a read-only estimator, causal ordering and diagnostic tests. No enrolled cohort."""
import numpy as np
import pytest

from scripts.contingency_forecast import (
    alternatives, bits, epoch_mask, largest, links, pair_loss, panels, prediction_loss, slots,
)
from scripts.contingency_observer import AT, decode, event, previous, supplement
from scripts.exp_contingency import EPOCH, LENGTH, N, WORLDS, mechanics, plan_agent, run
from scripts.summarize_contingency import RATE, changes, edge, interventions, recover, six


def test_exact_windows_and_recovery():
    assert edge((5766,26880),(1734,26880))
    assert not edge((5765,26880),(1734,26880))
    assert edge((8,10),(13,20))
    assert sum(slots(w,np.arange(LENGTH)).sum(1)[0] for w in WORLDS)==14*320
    np.testing.assert_array_equal(sum(slots(w,AT).sum(1) for w in WORLDS),[112,28,28])
    assert not epoch_mask("third",np.arange(640)).any()
    assert not epoch_mask("sign",np.arange(EPOCH)).any()
    ok = np.zeros((320,2),bool)
    assert recover(ok)==-1
    ok[19:] = True
    assert recover(ok)==55
    ok[19,0] = False
    assert recover(ok)==56
    with pytest.raises(ValueError):
        recover(ok[:,:0])


def test_signed_routes_are_unique_and_causal():
    x = np.array([[0,1,1],[0,-2,1],[0,0,0],[-3,2,0],[2,-2,0]])
    np.testing.assert_array_equal(largest(x),[0,-2,0,-1,0])
    a,b = np.zeros((2,20,6),np.int16)
    a[0,5] = 1
    b[0,3] = -8
    result = links(a,b)
    assert result[0,5]==0 and (result[1:17,5]==-4).all() and (result[17:]==0).all()
    route = np.array([[3,1,-2],[-3,2,1],[1,2,3]])
    c,d = changes(route)
    np.testing.assert_array_equal(c[2],[True,False,True])
    np.testing.assert_array_equal(d[2],[True,False,True])


def test_observers_match_literal_histories_and_future_is_invisible():
    rng = np.random.default_rng(966)
    a = rng.integers(-1,2,size=(35,6))
    d = rng.integers(-21,22,size=(35,6))
    older = previous(d)
    y = bits(d)
    readings = event(older)
    estimates = dict(alternatives(a,d))
    for t in (0,1,7,27,34):
        for k in (-1,0,1):
            for drive,joint in ((2,1),(4,0),(5,5)):
                pick = a[:t,drive]==k
                context = readings[:t,joint]==readings[t,joint]
                for label,mask in (("matched",pick & context),("command",pick),
                                   ("passive",context),("frequency",np.ones(t,bool))):
                    history = y[:t,joint][mask].astype(float)
                    kt = (history.sum(0)+.5)/(len(history)+1)
                    def current(key):
                        return estimates[key][t,drive,k+1,joint]
                    np.testing.assert_array_equal(current(label+"_KT"),kt)
                    if label in ("matched","command"):
                        ema = np.full((3,2),.5)
                        for row in history:
                            ema = .875*ema+.125*row
                        np.testing.assert_allclose(current(label+"_EMA"),ema,rtol=0,atol=1e-14)
                        np.testing.assert_array_equal(current(label+"_latest"),
                                                      history[-1] if len(history) else .5)
    d[15:] = -d[15:]
    a[15:] = 0
    for key,val in alternatives(a,d):
        np.testing.assert_array_equal(val[:16],estimates[key][:16])


def test_null_effect_and_tie_score():
    raw = np.array([[[[-19],[0],[19]]]])
    y = bits(raw)
    assert not prediction_loss(y.astype(float),y)[...,:3].any()
    assert np.all(prediction_loss(np.full(y.shape,.5),y)[...,1:3]==1.)
    assert not pair_loss(y,y)[...,0].any()
    assert pair_loss(y,y)[...,1].sum()==18
    assert pair_loss(1.-y,y)[...,0].sum()==72
    assert not pair_loss(y,np.zeros_like(y))[...,1].any()


def test_unresolved_placeholder_and_clip_accounting():
    r = np.zeros((LENGTH,72),np.int16)
    sample = dict(rows=r,routes=np.tile(np.arange(1,N+1),(3,1)),checks=np.zeros((LENGTH,5)))
    zero = six(sample,"zero")
    assert not zero["rates"][:,:,RATE.index("agreement")].any()
    assert not zero["directions"][:,:,1].any()
    assert (zero["rates"][:,:,RATE.index("unresolved"),0]==
            zero["rates"][:,:,RATE.index("unresolved"),1]).all()
    r[0,24] = 1
    passive = six(sample,"no_motor")
    assert passive["rates"][0,1,RATE.index("agreement"),0]==480
    assert passive["rates"][0,1,RATE.index("clipped"),0]==1


def test_excluded_calibration_with_physical_forks():
    model = mechanics()
    x = run(plan_agent(967,"intact"),model,967,"intact",998,"mixed")
    instrument = supplement(model,x)
    result = interventions(x,"mixed",967,998,instrument)
    assert result["acute/one"][2,6]==4
    assert not result["acute/one"][:,13].any()
    p = panels(x,967,998)
    assert p.shape==(24,2,6,3,3,6)
    original = x["panel_commands"].copy()
    x["panel_commands"][0,0,1,2] += 1
    with pytest.raises(ValueError):
        panels(x,967,998)
    x["panel_commands"] = original
    x["rows"][55,0] = (1 if x["rows"][55,0]!=1 else -1)
    with pytest.raises(ValueError):
        decode(x)


def test_route_tables_preserve_zeros_ties_and_missing_null():
    from scripts.contingency_tables import movement_columns, predictions
    counts = np.array([[[6., 8, 12]], [[3., 0., 60.]]])
    rows = list(predictions("effect_random", counts))
    assert rows == [("effect", "direct", 8, 12, .5, 8/12, .25),
                    ("effect", "other", 8, 60, 3/60, 0., "")]
    counts = np.zeros((2, 3, 4))
    counts[1, 2] = [1., 4, 3, 6]
    rows = list(predictions("random", counts))
    assert rows[0] == ("forecast", "direct", 2, 0, "", 0, 0)
    assert rows[-1] == ("forecast", "other", 18, 6, 1/6, 4, 3)
    with pytest.raises(ValueError):
        list(predictions("random", counts[:, :2]))
    names = movement_columns(RATE)
    assert len(names) == len(set(names)) == 89


def test_tables_reject_broken_hash(tmp_path):
    from scripts.contingency_tables import checked, digest
    p = tmp_path / "dummy"
    p.write_bytes(b"same")
    inputs = {p.name: digest(p)}
    assert checked(tmp_path, p.name, inputs) == p
    p.write_bytes(b"drift")
    with pytest.raises(ValueError, match="hash mismatch"):
        checked(tmp_path, p.name, inputs)
