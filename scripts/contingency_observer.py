"""Read completed A3a histories and test alternative votes on cloned physical states.

This is an offline instrument. There is no projection from it to the agent.
Run with the frozen acquisition sources from CONTINGENCY_STUDY.md.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.exp_contingency import (
    ANCHORS, CASES, CUTS, EPOCH, FAMILIES, LENGTH, N, SEEDS, WORLDS,
    Body, encode, family, mechanics, movement, require, sources,
)

COUNTERFACTUALS = ("no_vigor","no_history","continuation")
AT = np.array(ANCHORS)
STAMP = sha256(Path(__file__).read_bytes()).hexdigest()


def equal(a,b,field):
    require(np.array_equal(a,b),field)


def provenance(root,seed,case,expected):
    """Verify both passes and every archive, including the name set."""
    sub = root/f"{seed}-{case}"
    a,b = (json.loads(sub.with_suffix(ext).read_text()) for ext in (".json",".verified.json"))
    require(seed in SEEDS and case in CASES,"unknown study arm")
    require(a["manifest"]==b["manifest"] and a["entries"]==b["entries"],"unverified")
    manifest = a["manifest"]
    require((manifest["seed"],manifest["case"])==(seed,case),"wrong cohort")
    require(encode(manifest["sources"])==encode(expected),"source drift")
    names = {f"{i}-{w}.npz" for i in FAMILIES for w in WORLDS}
    require(set(a["entries"])==names=={f.name for f in sub.iterdir()},"inventory")
    for key in names:
        require(sha256((sub/key).read_bytes()).hexdigest()==a["entries"][key],"data drift")
    return a,b


def read(path,fid,world):
    with np.load(path,allow_pickle=False) as data:
        x = {k:data[k] for k in data.files}
    setup = family(fid,world)
    equal(x["routes"],setup.routes,"routes")
    equal(x["initial"],setup.posture,"posture")
    equal(x["loads"],setup.loads,"load")
    r = x["rows"]
    require(r.shape==(LENGTH,72) and r.dtype==np.int16 and x["checks"].shape==(LENGTH,5)
            and x["chains"].shape==(len(ANCHORS),32),"life shape")
    require(np.isin(r[:,:12],[-1,0,1]).all() and np.isin(r[:,24:36],[0,1]).all()
            and np.max(abs(r[:,36:]))<=3,"range")
    equal(np.diff(r[:,12:18],axis=0),r[1:,18:24],"encoder history")
    require(all(np.isfinite(v).all() for v in x.values()),"nonfinite")
    return x


def event(delta,q=8):
    return (delta>=q).astype(np.int8)-(delta<=-q).astype(np.int8)


def previous(delta):
    return np.concatenate((np.zeros_like(delta[:1]),delta[:-1]))


def decode(x):
    """Reconstruct all six three-way competitions, checking five independent lesions."""
    r,drive,p = x["rows"],x["drive"],x["output"]
    t = len(r)
    require(drive.shape==(t,N,3) and p.shape==(t,2,N,3,N,6)
            and drive.max()<=31 and p.max()<=4,"forecast range")
    target = r[:,None,None,6:12]
    net = r[:,36:].reshape(t,N,1,N)
    commands = np.arange(-1,2)[None,None,:,None]
    # No agreement cells fire without at least one threshold crossing.
    agree = (net!=0) & (target==commands*np.sign(net))
    strength = np.array([0,7,16,27])[abs(net)]
    attenuated = np.where(r[:,30:36,None,None],7,strength)
    base = drive+(agree*attenuated).sum(-1)
    wanted = agree & (commands!=0)
    gate = np.where(target[:,None]==1,p[...,5],p[...,4])>=2  # T x 2 x 6 x 3 x 6
    history = event(previous(r[:,18:24]))[:,None,None,:]==target
    bonus = 4*(wanted & gate[:,1]).sum(-1)
    scores = dict(intact=base+bonus,no_vigor=base,
                  no_history=base+4*(wanted & gate[:,0]).sum(-1),
                  continuation=base+4*(wanted & history).sum(-1),
                  omission=drive+(agree*strength).sum(-1)+bonus,all=drive)
    winners = {key:1-vals[:,:,::-1].argmax(2) for key,vals in scores.items()}
    equal(winners["intact"],r[:,:N],"factual decisions")
    if "interventions" in x:
        single = winners["intact"][AT].copy()
        i = np.arange(len(AT))
        single[i,i%N] = winners["all"][AT,i%N]
        for k,label in enumerate(CUTS):
            name = {"sham":"intact","vigor":"no_vigor"}.get(label,label)
            prediction = single if label=="one" else winners[name][AT]
            equal(prediction,x["interventions"][:,k,0],f"anchor {label}")
    return (np.stack([winners[k] for k in COUNTERFACTUALS],axis=1).astype(np.int8),
            np.stack((wanted & gate[:,1],wanted & history,wanted & gate[:,0]),axis=1))


def supplement(model,x):
    """At most one interval from each restored state under each altered vector."""
    r = x["rows"]
    cmd,gates = decode(x)
    body = Body(model,x["initial"])
    digest = sha256()
    raw = np.empty_like(cmd,dtype=np.int16)
    clips = np.empty_like(cmd)
    physical = np.empty((*cmd.shape[:2],5))
    for i in range(LENGTH):
        e = i//EPOCH
        route,load = x["routes"][e],x["loads"][e]
        variants = {}
        for k,alternative in enumerate(cmd[i]):
            key = alternative.tobytes()
            if key not in variants and not np.array_equal(alternative,r[i,:N]):
                fork = body.branch().advance(alternative,route,load=load)
                variants[key] = fork.reading.delta,fork.clipped,movement(digest,fork)
        factual = body.advance(r[i,:N],route,load=load)
        checks = movement(digest,factual)
        equal(factual.reading.position,r[i,12:18],"position")
        equal(factual.reading.delta,r[i,18:24],"delta")
        equal(factual.clipped,r[i,24:30],"clip")
        equal(checks,x["checks"][i],"health")
        for k,alternative in enumerate(cmd[i]):
            raw[i,k],clips[i,k],physical[i,k] = variants.get(
                alternative.tobytes(),(factual.reading.delta,factual.clipped,checks))
    equal(raw[AT,0],x["interventions"][:,CUTS.index("vigor"),1],"same-state physical effect")
    equal(clips[AT,0],x["interventions"][:,CUTS.index("vigor"),2],"same-state clipping")
    return dict(commands=cmd,raw=raw,clips=clips,checks=physical,
                digest=np.frombuffer(digest.digest(),np.uint8),gates=np.packbits(gates,axis=-1))


def audit(root,destination,seed,verify):
    start,cpu = time.monotonic(),time.process_time()
    expected = sources()
    run,_ = provenance(root,seed,"intact",expected)
    output = destination/str(seed)
    info = output.with_suffix(".json")
    if not verify:
        output.mkdir(parents=True,exist_ok=False)
    model = mechanics()
    entries = {}
    for fid in FAMILIES:
        for w in WORLDS:
            name = f"{fid}-{w}.npz"
            x = read(root/f"{seed}-intact"/name,fid,w)
            results = supplement(model,x)
            path = output/name
            if verify:
                with np.load(path,allow_pickle=False) as data:
                    require(set(results)==set(data.files),"observer inventory")
                    for k,v in results.items():
                        equal(v,data[k],k)
            else:
                with path.open("xb") as f:
                    np.savez_compressed(f,**results)
            entries[name] = sha256(path.read_bytes()).hexdigest()
        print(seed,verify,fid,time.monotonic()-start,flush=True)
    manifest = dict(observer=STAMP,inputs=run["entries"],seed=seed,entries=entries)
    require(sources()==expected and sha256(Path(__file__).read_bytes()).hexdigest()==STAMP,"drift")
    if verify:
        require(json.loads(info.read_text())["manifest"]==manifest,"observer hash")
        info = output.with_suffix(".verified.json")
    with info.open("x") as f:
        f.write(encode(dict(manifest=manifest,wall=time.monotonic()-start,cpu=time.process_time()-cpu,
                            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("supplement",type=Path)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    audit(args.data,args.supplement,args.seed,args.verify)
