import numpy as np
import pytest

from src.contingency_body import HOME, NEUTRAL, Reading, Body, mechanics, drive
from src.contingency_agent import (
    Agent, PERIOD, MOTIVE, READ, COMPARISON, VOTE, MOTOR, CHOICE, LEVELS,
    J, N, LIMITS, ORIGIN, LESIONS, receptors,
)


@pytest.fixture(scope="module")
def model():
    return mechanics()


def test_substitution_and_zero_jump(model):
    route = (2,-5,6,1,-3,-4)
    body = Body(model, load=.85)
    other = body.branch()
    for command in [[-1,0,-1,0,1,1],[0]*6,[1]*6]:
        x = body.advance(command,route)
        y = other.advance(drive(command,route),NEUTRAL,load=.85)
        np.testing.assert_array_equal(x.samples,y.samples)
        if not any(command):
            np.testing.assert_array_equal(x.prior,x.accepted)
        assert not x.reading.position.flags.writeable
    z = body.branch()
    assert not np.shares_memory(z.data.qpos,body.data.qpos)
    assert not np.shares_memory(z.reading.delta,body.reading.delta)
    z.advance([0]*6,load=0.)
    assert body.data.xfrc_applied[body.loaded,2]==-.85
    before = body.data.ctrl.copy()
    with pytest.raises(ValueError):
        body.advance([1]*6, (1,1,2,3,4,5))
    with pytest.raises(ValueError):
        body.advance([2]*6)
    np.testing.assert_array_equal(before,body.data.ctrl)


def test_physical_boundaries(model):
    with pytest.raises(ValueError):
        Body(model,HOME+4.)
    with pytest.raises(ValueError):
        Body(model,load=-.1)
    b = Body(model)
    extremes = np.zeros((6,2))
    for j in J:
        for i,sign in enumerate((-1,1)):
            u = np.zeros(6,int)
            u[j] = sign
            result = b.branch().advance(u)
            assert sign*result.reading.delta[j]>=8
            assert not (abs(np.delete(result.reading.delta,j))>=8).any()
            extremes[j,i] = result.reading.delta[j]
    assert np.min(np.diff(extremes,axis=1))>=32


def ticks(z,ids,t):
    bits = z.spikes(ids)
    np.testing.assert_array_equal(bits.sum(0),bits[t])
    return bits[t].astype(int)


def test_direct_sensing():
    p = ORIGIN+np.arange(6)
    x = receptors(Reading(p,np.array([-18,0,-1,2,8,28])),True)
    assert x.shape==(49,) and x[-1]==1
    np.testing.assert_array_equal(x[:6],[18,0]*3)
    np.testing.assert_array_equal(x[36:-1].reshape(6,2)[:,1],np.arange(6))
    with pytest.raises(ValueError):
        receptors(Reading(np.ones(6),np.full(6,np.nan)),False)


def test_fully_driven_then_countermanded(model):
    agent = Agent(942)
    r = agent.anatomy
    b = Body(model)
    # Evidence reference, in units of 1/64. Context weights are local to a
    # motor, a sensory site and the movement that preceded that action.
    q = np.arange(1,8,2)
    w = np.broadcast_to(32-q,(6,3,6,6,4)).copy()
    u = np.broadcast_to(32-q,(6,3,6,3,6,4)).copy()
    old = None
    old_expected = np.zeros((6,6,2,2),int)
    for step in range(62):
        cmd,z,x = agent.step(b.reading)
        y = np.asarray([ticks(z,ids,0) for ids in r.afferents])
        phase = y[:,3]-y[:,2]+1
        if old is not None:
            action,context = old
            for d in J:
                a = action[d]
                inc = 8*y[:,:,None]-q
                w[d,a] = np.clip(w[d,a]+inc,0,64)
                for j in J:
                    u[d,a,j,context[j]] = np.clip(u[d,a,j,context[j]]+inc[j],0,64)
        for j in J:
            sel = ticks(z,r.graph.regions[f"context{j}"],4)
            assert sel.sum()==1 and sel.argmax()==phase[j]
        actual = np.stack([ticks(z,bank.readouts[0],READ) for bank in r.broad])
        np.testing.assert_array_equal(actual.reshape(w.shape),w>=32)
        for d in J:
            for j in J:
                bank = r.conditional[d][j]
                np.testing.assert_array_equal(ticks(z,bank.readouts[0],READ).reshape(3,6,4),
                                              u[d,:,j,phase[j]]>=32)
        s = (w>=32).sum(-1)
        contrast = s[:,2,:,3]-s[:,2,:,2]+s[:,0,:,2]-s[:,0,:,3]
        target = np.stack((contrast,-contrast),2)[:,:,:,None]>=LEVELS
        np.testing.assert_array_equal(ticks(z,r.comparisons,COMPARISON),target.ravel())
        intent = np.asarray([ticks(z,ids,MOTIVE) for ids in r.motive])
        np.testing.assert_array_equal(intent.sum(1),np.ones(6))
        for j in J:
            if x[36+2*j]>=LIMITS[j]:
                assert not intent[j,0]
            if x[37+2*j]>=LIMITS[j]:
                assert not intent[j,2]
        action = np.asarray([ticks(z,ids,CHOICE) for ids in r.choice])
        np.testing.assert_array_equal(action.sum(1),np.ones(6))
        np.testing.assert_array_equal(action.argmax(1)-1,cmd)
        np.testing.assert_array_equal(ticks(z,r.motor,MOTOR),action[:,::2].ravel())
        alert = np.zeros(6,bool)
        for d,j,f,k in zip(*np.where(old_expected),strict=True):
            alert[d] |= not y[j,2+(k^f)]
        np.testing.assert_array_equal(ticks(z,r.alarm,2),alert)
        expected = action[:,None,None,::2]*target[:,:,:,1,None]
        np.testing.assert_array_equal(ticks(z,r.prediction,MOTOR),expected.ravel())
        agreement = target[:,:,:,:,None]*np.stack((intent,intent[:,::-1]),axis=1)[None,:,:,None,:]
        agreement[alert,:,:,1:,:]=0
        np.testing.assert_array_equal(ticks(z,r.pursuit,VOTE),agreement.ravel())
        old_expected = expected
        old = cmd+1,phase
        # Only disclosed actuator and proprioceptor channels drive the graph.
        route = (2,-5,6,1,-3,-4) if step<32 else (-1,3,-2,-5,4,6)
        b.advance(cmd,route)
        assert agent.engine.tick==(step+1)*PERIOD


@pytest.mark.parametrize("case",LESIONS)
def test_time_and_controls(case):
    a = Agent(967,case)
    for k in range(7):
        reading = Reading(ORIGIN,np.full(N,(-1)**k*(k*4)))
        cmd,z,x = a.step(reading)
        if case in ("zero","no_motor"):
            assert not cmd.any()
        if case=="zero":
            assert not x.any() and not z.packed.any()
        if case in ("frozen","no_credit"):
            assert not z.spikes(a.anatomy.comparisons).any()
        assert np.max(np.abs(cmd))<=1 and x.shape==(49,)
