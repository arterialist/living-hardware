"""Scoring-only causal alternatives on fixed motor and encoder tapes, A3a."""
import numpy as np

from .contingency_observer import AT, N, equal, event, previous, require
from .exp_contingency import EPOCH, continuation_vectors

LEVELS = np.array([2,8,18])
DRIVES = np.arange(N)
VALUES = np.arange(-1,2)
PAIR_A,PAIR_B = np.triu_indices(3,1)


def bits(delta):
    return np.stack((delta[...,None]<=-LEVELS,delta[...,None]>=LEVELS),axis=-1)


def signed(p):
    return p[...,1].astype(float)-p[...,0]


def largest(x):
    """Strict maximum by absolute magnitude. A zero row or a tie fails."""
    k = abs(x).argmax(-1)
    best = np.take_along_axis(x,k[...,None],axis=-1)[...,0]
    unique = (abs(x)==abs(best)[...,None]).sum(-1)==1
    return (k+1)*np.sign(best).astype(int)*unique


def links(cmd,delta,width=16):
    """At t see only the completed products in [max(0,t-width),t)."""
    require(width>0,"positive window")
    sums = previous(np.cumsum(cmd[:,:,None].astype(int)*event(delta)[:,None,:],axis=0))
    sums[width:] -= sums[:-width].copy()
    return largest(sums)


def responses(raw,index,contexts):
    """For each address, prefix frequencies, most recent response and EMA.

    raw has shape time x sensor x feature. index and contexts are (time,drive,
    sensor) arrays. The queried context is fixed across command hypotheses.
    Action is the innermost address component.
    """
    t,d,j = index.shape
    bank = 9
    state = np.zeros((d,j,bank,raw.shape[-1]),float)
    counts = np.zeros_like(state[...,:1])
    ema = np.full_like(state,.5)
    latest = ema.copy()
    out = np.empty((3,t,d,j,3,raw.shape[-1]))
    i,k = np.ogrid[:d,:j]
    for a in range(t):
        query = i[...,None],k[...,None],contexts[a,...,None]+np.arange(3)
        out[0,a] = (state[query]+.5)/(counts[query]+1.)
        out[1,a] = ema[query]
        out[2,a] = latest[query]
        key = i,k,index[a]
        state[key] += raw[a]
        counts[key] += 1
        ema[key] += .125*(raw[a]-ema[key])
        latest[key] = raw[a]
    return out.swapaxes(3,4)


def alternatives(cmd,delta):
    """Each element has order time,drive,candidate,sensor,level,polarity."""
    t = len(cmd)
    y = bits(delta).reshape(t,N,6).astype(float)
    ctx = (event(previous(delta)).astype(int)+1)*3
    dimensions = (t,N,3,N,3,2)
    zero = np.zeros((t,N,N),int)
    joint = np.broadcast_to(ctx[:,None,:],zero.shape)
    for key,context in (("command",zero),("matched",joint)):
        estimates = responses(y,context+cmd[:,:,None]+1,context)
        for name,values in zip(("KT","EMA","latest"),estimates,strict=True):
            yield key+"_"+name,values.reshape(dimensions)
        del estimates,values
    # Sensory observers share a prediction for all six drives and candidates.
    times = np.arange(t)[:,None]
    for key,context in (("passive",ctx//3),("frequency",np.zeros_like(ctx))):
        mask = np.arange(3)[None,None,:]==context[...,None]
        n = previous(mask.cumsum(0))
        sums = previous((mask[...,None]*y[:,:,None,:]).cumsum(0))
        kt = ((sums+.5)/(n[...,None]+1))[times,DRIVES,context]
        yield key+"_KT",np.broadcast_to(kt.reshape(t,1,1,N,3,2),dimensions)
    yield "persistence",np.broadcast_to(previous(y).reshape(t,1,1,N,3,2),dimensions)
    yield "quiet",np.broadcast_to(0.,dimensions)


def panels(x,seed,fid):
    """Twelve substitutions plus one base per anchor and panel, sorted by command."""
    choices = x["panel_commands"]
    require(choices.shape==(len(AT),2,13,N),"bad panel")
    base = x["rows"][AT,:N]
    for i,a in enumerate(AT):
        rng = np.random.default_rng([204388,seed,fid,int(a)])
        partners = rng.integers(-1,2,size=N,dtype=np.int32)
        for b,c in enumerate((base[i],partners)):
            equal(choices[i,b],continuation_vectors(c),"unmatched partner")
    trial = np.stack([np.zeros(N,int),2*DRIVES+1,2*DRIVES+2],axis=-1)
    sel = choices[:,:,trial,DRIVES[:,None]]
    idx = np.take_along_axis(np.broadcast_to(trial,sel.shape),sel.argsort(-1),axis=-1)
    equal(np.take_along_axis(sel,sel.argsort(-1),axis=-1),np.broadcast_to(VALUES,sel.shape),
          "unbalanced commands")
    return x["effects"][np.arange(len(AT))[:,None,None,None],np.arange(2)[None,:,None,None],idx]


def epoch_mask(world,times):
    # Initial wiring and mixed/third middle epoch are identical histories.
    return (times >= (0 if world=="sham" else 2*EPOCH if world=="third" else EPOCH))


def slots(world,times):
    mask = epoch_mask(world,times)
    return np.stack((mask,mask & (times%EPOCH<80),mask & (times%EPOCH>=EPOCH-80)))


def prediction_loss(p,y):
    """Two binary Briers, classification mistakes and ties per ternary event.

    For sign classification, prefer the largest of p-, 1-p--p+, p+.
    These are scores. The second can be negative. An ambiguous maximum
    scores as wrong. Never renormalize the two binary predictions.
    """
    decision = np.stack((p[...,0],1-p.sum(-1),p[...,1]),axis=-1)
    tie = (decision==decision.max(-1,keepdims=True)).sum(-1)!=1
    error = (decision.argmax(-1)-1!=signed(y)) | tie
    return np.stack((np.square(p-y).mean(-1),error,tie,np.ones_like(error)),axis=-1)


def pair_loss(p,y):
    """Three unordered differences of signed events. Undefined skill if null SSE is zero."""
    pred,obs = signed(p),signed(y)
    a,b = pred[:,:,PAIR_B]-pred[:,:,PAIR_A],obs[:,:,PAIR_B]-obs[:,:,PAIR_A]
    return np.stack(((a-b)**2,b*b,np.ones_like(b)),axis=-1)


def pool(loss,windows,direct):
    """Returns (window, direct/off, level, metric) sums, retaining denominators."""
    # Loss applies to time,drive,candidate,sensor,level,metric.
    total = loss.sum(axis=2)
    main = total[direct].reshape(len(total),N,*total.shape[-2:]).sum(1)
    paired = np.stack((main,total.sum((1,2))-main),axis=1)
    return np.einsum("wt,tdlm->wdlm",windows,paired)


def forecasts(x,seed,fid,world):
    """Yield additive moment tensors for executed choices and both substitution panels."""
    r = x["rows"]
    t = len(r)
    cmd,delta = r[:,:N],r[:,18:24]
    factual = bits(delta)[:,None,None]
    outcomes = panels(x,seed,fid)[...,0,:]
    balanced = bits(outcomes)
    routes = x["routes"][np.arange(t)//EPOCH]
    direct = abs(routes)[...,None]==DRIVES+1
    at = slots(world,AT)
    dates = slots(world,np.arange(t))
    picked = np.arange(t)[:,None],DRIVES[None,:],cmd+1
    broad,context = (x["output"][:,k].reshape(t,N,3,N,3,2)/4 for k in (0,1))
    contrast = signed(broad[:,:,:,:,1])
    differences = contrast[:,:,2]-contrast[:,:,0]
    equal(np.sign(differences)*((4*abs(differences)[...,None])>=[4,6,8]).sum(-1),
          r[:,36:].reshape(t,N,N),"predicted contrast")
    fast = links(cmd,delta)
    for key,assignment in (("PAULA",largest(r[:,36:].reshape(t,N,N))),("last16",fast)):
        yield "links/"+key,np.stack((assignment==routes,assignment==0)).astype(np.int8)

    def observers():
        yield "broad",broad
        yield "context",context
        for name,p in alternatives(cmd,delta):
            if name in ("command_EMA","command_latest","command_KT"):
                diff = signed(p[:,:,2,:,1])-signed(p[:,:,0,:,1])
                estimate = largest(diff)
                yield "links/"+name,np.stack((estimate==routes,estimate==0)).astype(np.int8)
            yield name,p
    for name,p in observers():
        if name.startswith("links/"):
            yield name,p
            continue
        executed = p[picked][:,:,None]
        yield "executed/"+name,pool(prediction_loss(executed,factual),dates,direct)
        for k,key in enumerate(("factual","random")):
            y = balanced[:,k]
            yield key+"/"+name,pool(prediction_loss(p[AT],y),at,direct[AT])
            yield "effect_"+key+"/"+name,pool(pair_loss(p[AT],y),at,direct[AT])
    # The strict previous-16 model predicts the routed command only at the coarse scale.
    joint = fast[AT,:,None,None]
    response = (abs(joint)==DRIVES+1)*np.sign(joint)*VALUES[:,None]
    p = np.stack((response<0,response>0),axis=-1)[...,None,:].astype(float)
    for k,key in enumerate(("factual","random")):
        y = balanced[:,k,...,1:2,:]
        yield "effect_"+key+"/last16",pool(pair_loss(p,y),at,direct[AT])
        yield key+"/last16",pool(prediction_loss(p,y),at,direct[AT])
