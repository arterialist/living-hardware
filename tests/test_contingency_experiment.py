"""Pre-cohort checks on independently reserved cable families above 900."""
import numpy as np
import pytest

from scripts.exp_contingency import (
    ANCHORS, CASES, CUTS, EPOCH, LENGTH, WORLDS, block_credit, continuation_vectors, family,
    mechanics, plan_agent, run, sources,
)


def test_worlds_and_masking():
    for n in range(950,970):
        cases = {k:family(n,k) for k in WORLDS}
        a = cases["sham"]
        for name,w in cases.items():
            np.testing.assert_array_equal(w.posture,a.posture)
            np.testing.assert_array_equal(w.routes[0],a.routes[0])
            assert w.loads==(0.,.85 if name=="load" else 0.,0.)
            if name!="third":
                np.testing.assert_array_equal(w.routes[2],a.routes[0])
            for row in w.routes:
                np.testing.assert_array_equal(np.sort(np.abs(row)),np.arange(1,7))
        routes = {k:v.routes[1] for k,v in cases.items()}
        old = routes["sham"]
        for key in ("permutation","mixed"):
            assert (np.abs(routes[key])!=np.abs(old)).all()
        assert (routes["partial"]!=old).sum()==2
        assert (routes["sign"]!=old).sum()==3
        assert (routes["sign"]==-old).sum()==3
        assert (np.sign(routes["mixed"])!=np.sign(old)).sum()==3
        np.testing.assert_array_equal(cases["mixed"].routes[:2],cases["third"].routes[:2])
        c = abs(cases["third"].routes[2])
        assert (c!=abs(old)).all() and (c!=abs(routes["mixed"])).all()
    assert len(CASES)==17
    assert "native" in sources()
    with pytest.raises(ValueError):
        family(-1,"sham")


def test_substitution_geometry():
    sample = np.random.default_rng(967).integers(-1,2,6,dtype=np.int32)
    alt = continuation_vectors(sample)
    assert len(np.unique(alt,axis=0))==13
    for i in range(6):
        panel = alt[[0,2*i+1,2*i+2]]
        assert set(panel[:,i])=={-1,0,1}
        assert (np.delete(panel,i,axis=1)==np.delete(sample,i)).all()
    assert sorted(i%6 for i,k in enumerate(ANCHORS) if k%EPOCH>=240)==list(range(6))


def test_independent_replay_and_controls():
    model = mechanics()
    agent = plan_agent(942,"intact")
    assert len(block_credit(agent.anatomy))==342
    turn = run(agent,model,942,"intact",998,"third")
    replay = run(agent,model,942,"intact",998,"third")
    for k in turn:
        np.testing.assert_array_equal(turn[k],replay[k])
    assert agent.engine.tick==0
    assert turn["rows"].shape==(LENGTH,72)
    assert turn["checks"][:,2].sum()==0
    assert turn["output"].max()<=4 and turn["drive"].max()<=31
    same = turn["interventions"][:,CUTS.index("sham")]
    np.testing.assert_array_equal(same[:,0],turn["rows"][list(ANCHORS),:6])
    np.testing.assert_array_equal(same[:,1],turn["rows"][list(ANCHORS),18:24])
    np.testing.assert_array_equal(same[:,2],turn["rows"][list(ANCHORS),24:30])
    np.testing.assert_array_equal(turn["effects"][:,0,0,0],same[:,1])
    np.testing.assert_array_equal(turn["effects"][:,0,0,2],same[:,2])
    arrested = run(agent,model,942,"arrest",998,"third")
    np.testing.assert_array_equal(arrested["rows"][:EPOCH+1],turn["rows"][:EPOCH+1])
    steady = arrested["rows"][EPOCH:,36:]
    assert (steady==steady[0]).all()
    assert not (turn["rows"][EPOCH:,36:]==steady).all()
