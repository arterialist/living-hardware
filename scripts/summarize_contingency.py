"""A3a prespecified accounting. Reads verified records only. See CONTINGENCY_REPORT.md."""
import argparse
from fractions import Fraction
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.contingency_observer import (
    AT, COUNTERFACTUALS, STAMP, decode, equal, event, previous, provenance, read,
)
from scripts.contingency_forecast import (
    DRIVES, LEVELS, VALUES, epoch_mask, forecasts, largest, panels, slots,
)
from scripts.exp_contingency import (
    CASES, CUTS, EPOCH, FAMILIES, LENGTH, N, SEEDS, WORLDS, encode, require, sources,
)

TIMES = np.arange(LENGTH)
E = TIMES//EPOCH
PHASES = ("all","early","late")
SPLITS = (slice(None),slice(80),slice(-80,None))
COMPARISONS = ("frozen","no_credit","rotate","no_return","shuffled","reflex")
RATE = ("agreement","assigned","unresolved","brisk","active","several","moving","clipped",
        "agreement_changed","agreement_stable","assigned_changed","alert","changes")


def recover(ok):
    """End of first qualifying window, measured in completed turns. -1 is censored."""
    require(ok.ndim==2 and len(ok)>=40 and ok.shape[1]>0,"missing changed targets")
    prefix = np.r_[0,ok.sum(1).cumsum()]
    passing = np.flatnonzero((prefix[40:]-prefix[:-40])*10>=9*40*ok.shape[1])
    return int(passing[0]+40) if len(passing) else -1


def rapid(delta,motive):
    return (motive!=0)&(event(delta,18)==motive)


def changes(routes):
    motors = np.zeros_like(routes,dtype=bool)
    motors[1:] = routes[1:]!=routes[:-1]
    sensor = np.zeros_like(motors)
    np.put_along_axis(sensor,abs(routes)-1,motors,axis=1)
    return motors,sensor


def adaptation(links,motors):
    """One result per epoch. The -2 marker means no change, -1 means censored."""
    out = np.zeros((3,8),np.int64)
    out[:,0] = -2
    for e,ids in enumerate(motors):
        if ids.any():
            part = links[e*EPOCH:(e+1)*EPOCH,ids]
            out[e] = [recover(part),*(
                int(part[a:b].sum()) for a,b in ((0,16),(16,32),(0,80),(240,320),(0,320))),
                int(ids.sum()),int(part.size)]
    return out


def windows():
    for e in range(3):
        for v,part in enumerate(SPLITS):
            yield e,v,np.arange(e*EPOCH,(e+1)*EPOCH)[part]


def six(x,case):
    """Additive counts and denominators per epoch and phase. No zero-arm motives."""
    r,q = x["rows"],x["checks"]
    route = x["routes"]
    cmd,motive,delta = r[:,:N],r[:,6:12],r[:,18:24]
    actual = event(delta)
    change = motive!=previous(motive)
    change[0] = False
    motors,sensors = changes(route)
    row = largest(r[:,36:].reshape(LENGTH,N,N))
    ok = row==route[E]
    yes = actual==motive
    clip = r[:,24:30]!=0
    if case in ("no_credit","zero","frozen"):
        require(not r[:,36:].any(),"silent credit")
    if case=="arrest":
        require((r[EPOCH:,36:]==r[EPOCH,36:]).all(),"arrest changed")
    if case in ("zero","no_motor"):
        require(not cmd.any(),"disconnected motor")
    valid = np.full_like(yes,case!="zero")
    labels = {
        "agreement":(yes,valid),"assigned":(ok,None),"unresolved":(row==0,None),
        "brisk":(rapid(delta,motive),valid),"active":(cmd!=0,None),
        "several":((cmd!=0).sum(1)>=2,None),"moving":((actual!=0).sum(1)>=2,None),
        "clipped":(clip,None),"agreement_changed":(yes,valid & sensors[E]),
        "agreement_stable":(yes,valid & ~sensors[E]),"assigned_changed":(ok,motors[E]),
        "alert":(r[:,30:36],None),"changes":(change,valid & (TIMES[:,None]!=0)),
    }
    out = dict(rates=np.zeros((3,3,len(RATE),2),int),axis=np.zeros((3,3,N,2),int),
               directions=np.zeros((3,3,3,3,3),int),recovery=adaptation(ok,motors),
               extrema=np.zeros((3,3,5)),position=np.zeros((3,3,2,N),int))
    for e,v,ids in windows():
        for j,name in enumerate(RATE):
            value,mask = labels[name]
            measure = value[ids] if mask is None else value[ids][mask[ids]]
            out["rates"][e,v,j] = measure.sum(),measure.size
        out["axis"][e,v] = np.stack(((yes[ids]&valid[ids]).sum(0),valid[ids].sum(0)),-1)
        for k,z in enumerate((cmd,motive,actual)):
            # motor requests, intentions and actual motion. Direction, counts,
            # hits and corresponding physical clipped events in the same frame.
            groups = z[ids]+1
            route_order = abs(route[e])-1 if k==0 else DRIVES
            matches = yes[ids][:,route_order] & valid[ids][:,route_order]
            if k==1 and case=="zero":
                continue
            for j,entries in enumerate((np.ones_like(matches),matches,clip[ids][:,route_order])):
                out["directions"][e,v,k,:,j] = np.bincount(groups.ravel(),
                    weights=entries.ravel().astype(int),minlength=3)
        health = q[ids]
        out["extrema"][e,v] = [health[:,0].max(),health[:,1].max(),health[:,2].sum(),
                                 health[:,3].min(),health[:,4].sum()]
        out["position"][e,v] = r[ids,12:18].min(0),r[ids,12:18].max(0)
    return out


def pooled_counts(times,world,*values):
    """All, early and late count totals, with each value summed over trailing axes."""
    mask = slots(world,times).astype(np.int64)
    return mask@np.stack([v.reshape(len(times),-1).sum(1) for v in values],1)


def interventions(x,world,seed,fid,instrument):
    r,m = x["rows"],x["interventions"]
    cmd,gates = decode(x)
    equal(np.packbits(gates,axis=-1),instrument["gates"],"instrument gate")
    equal(cmd,instrument["commands"],"observer choices")
    equal(instrument["raw"][AT,0],m[:,CUTS.index("vigor"),1],"instrument motion")
    equal(m[:,0],np.stack((r[AT,:6],r[AT,18:24],r[AT,24:30]),1),"sham")
    target = abs(x["routes"][AT//EPOCH,np.arange(len(AT))%N])-1
    mask = target[:,None]==DRIVES
    drive = (np.arange(len(AT))%N)[:,None]==DRIVES
    base = m[:,0]
    equal(m[:,1,0][~drive],base[:,0][~drive],"target isolation")
    motive = r[AT,6:12]
    changed = changes(x["routes"])[1][AT//EPOCH]
    out = {}
    for k,cut in enumerate(CUTS):
        control,d,clipped = m[:,k].transpose(1,0,2)
        hit = event(d)==motive
        brisk = rapid(d,motive)
        out["acute/"+cut] = pooled_counts(AT,world,hit,np.ones_like(hit),brisk,
            control!=base[:,0],clipped,mask & hit,mask,mask & (motive!=0) & hit,
            mask & (motive!=0),~mask & (d!=base[:,1]),
            ~mask & (event(d)!=event(base[:,1])),hit & changed,changed,~drive & (control!=base[:,0]))
    for k,name in enumerate(("intact",*COUNTERFACTUALS)):
        now = r[:,:6] if k==0 else cmd[:,k-1]
        d = r[:,18:24] if k==0 else instrument["raw"][:,k-1]
        out["fork/"+name] = pooled_counts(TIMES,world,event(d)==r[:,6:12],
            np.ones_like(d),rapid(d,r[:,6:12]),now!=r[:,:6],d!=r[:,18:24],
            (event(d)!=event(r[:,18:24])),(event(d,18)!=event(r[:,18:24],18)))
    out["gates"] = pooled_counts(TIMES,world,gates[:,0],gates[:,1],gates[:,2],
                                  gates[:,0]!=gates[:,1],gates[:,0]!=gates[:,2])
    effects = panels(x,seed,fid)
    a,b = effects[:,0,:,:,0],effects[:,1,:,:,0]
    out["panel_change"] = pooled_counts(AT,world,
        a!=b,*(event(a,q)!=event(b,q) for q in LEVELS),np.ones_like(a),
        effects[...,2,:],event(effects[...,1,:])!=0)
    joint = abs(x["routes"][AT//EPOCH])-1
    direct = (joint[:,:,None,None]==DRIVES)
    out["direct_change"] = pooled_counts(AT,world,
        (a!=b)&direct,*((event(a,q)!=event(b,q))&direct for q in LEVELS),
        np.broadcast_to(direct,a.shape))
    for name,checks in (("substitution",x["panel_checks"]),("acute",x["intervention_checks"]),
                        ("observer",instrument["checks"])):
        dates = TIMES if name=="observer" else AT
        q = checks[epoch_mask(world,dates)].reshape(-1,5)
        out["health/"+name] = np.array([q[:,0].max(),q[:,1].max(),q[:,2].sum(),
                                         q[:,3].min(),q[:,4].sum()])
    return out


def load_instrument(root,seed,run):
    sub = root/str(seed)
    a,b = (json.loads(sub.with_suffix(ext).read_text()) for ext in (".json",".verified.json"))
    require(a["manifest"]==b["manifest"],"unverified forks")
    m = a["manifest"]
    require(m["seed"]==seed and m["observer"]==STAMP and m["inputs"]==run["entries"]
            and set(m["entries"])==set(run["entries"]),"observer manifest")
    for key,signature in m["entries"].items():
        require(sha256((sub/key).read_bytes()).hexdigest()==signature,"observer drift")
    return a,b


def prefixes(x,base,length):
    for name in ("rows","checks","output","drive","interventions","effects","panel_commands",
                 "panel_checks","intervention_checks","chains"):
        if name in x:
            n = length if name in ("rows","checks","output","drive") else length//40
            equal(x[name][:n],base[name][:n],name+" prefix")


def one_seed(root,observer,seed):
    detail,probe,ledger = {},{},{}
    expected = sources()
    for c,case in enumerate(CASES):
        a,b = provenance(root,seed,case,expected)
        ledger[case] = a,b
        if case=="intact":
            ledger["observer"] = load_instrument(observer,seed,a)
        for i,fid in enumerate(FAMILIES):
            for j,world in enumerate(WORLDS):
                sub = f"{fid}-{world}.npz"
                x = read(root/f"{seed}-{case}"/sub,fid,world)
                if world=="sham":
                    sham = x
                if world=="mixed":
                    mixed = x
                prefixes(x,sham,EPOCH)
                if world=="third":
                    prefixes(x,mixed,2*EPOCH)
                if case in ("arrest","no_return"):
                    live = read(root/f"{seed}-intact"/sub,fid,world)
                    if case=="arrest":
                        for k in ("rows","checks"):
                            equal(x[k][:EPOCH+1],live[k][:EPOCH+1],"pending credit")
                    else:
                        equal(x["rows"][:,:6],1-live["drive"][:,:,::-1].argmax(2),"noise control")
                for key,value in six(x,case).items():
                    if key not in detail:
                        detail[key] = np.empty((len(CASES),len(FAMILIES),len(WORLDS),*value.shape),
                                                dtype=value.dtype)
                    detail[key][c,i,j] = value
                if case!="intact":
                    continue
                with np.load(observer/str(seed)/sub,allow_pickle=False) as instrument:
                    extra = interventions(x,world,seed,fid,dict(instrument))
                for key,value in forecasts(x,seed,fid,world):
                    if key.startswith("links/"):
                        mask = changes(x["routes"])[0]
                        extra["recovery/"+key[6:]] = adaptation(value[0],mask)
                        value = pooled_counts(TIMES,world,*value,np.ones_like(value[0]))
                    extra[key] = value
                for key,value in extra.items():
                    if key not in probe:
                        probe[key] = np.empty((len(FAMILIES),len(WORLDS),*value.shape),dtype=value.dtype)
                    probe[key][i,j] = value
    require(expected==sources(),"sources changed")
    return detail,probe,ledger


def ratio(x):
    require((x[...,-1]>0).all(),"empty denominator")
    return x[...,0]/x[...,-1]


def skill(x):
    require((x[...,1]>0).all(),"empty null")
    return 1-x[...,0]/x[...,1]


def edge(live,control,minimum=15):
    """Percentage-point margin on paired counts, including exact ties."""
    a,b = map(int,live)
    c,d = map(int,control)
    require(min(b,d)>0,"empty paired comparison")
    return Fraction(a,b)-Fraction(c,d)>=Fraction(minimum,100)


def summary(detail,probe):
    """One independent birth. Pool duplicate prefixes once. Preserve family differences."""
    mask = np.array([epoch_mask(w,np.arange(3)*EPOCH) for w in WORLDS])
    require(mask.sum()==14,"bad pairing")
    live = CASES.index("intact")
    control = CASES.index("arrest")
    rates = detail["rates"]
    i = RATE.index
    family = rates[:,:,mask].sum(2)   # case × family × window × metric × count/denominator
    totals = family.sum(1)
    late = rates[live,:,:,:,2].sum(0)
    minimum = {k:float(ratio(late[:,:,i(k)]).min()) for k in ("agreement","assigned")}
    means = {}
    for k,name in enumerate(CASES):
        means[name] = {}
        for a,window in enumerate(PHASES):
            means[name][window] = {m:float(ratio(v)) for m,v in zip(RATE,totals[k,a],strict=True)
                                   if v[-1]>0}
    axes = detail["axis"][live][:,mask].sum((0,1))
    direction = detail["directions"][live][:,mask].sum((0,1))
    signs = direction[:,1,:,[1,0]].transpose(1,2,0)
    # Selections by physical route membership are for scoring only.
    changed = rates[:,:,:,:,2,i("agreement_changed")]
    cohort = changed.sum(1)
    active = cohort[live,:,:,1]!=0
    require(active[mask].sum()==9,"unanticipated remap count")
    remap = {}
    for j,e in zip(*np.nonzero(active),strict=True):
        r = changed[[live,control],:,j,e]
        gaps = ratio(r[0])-ratio(r[1])
        remap[f"{WORLDS[j]}-{e}"] = dict(
            difference=float(ratio(r[0].sum(0))-ratio(r[1].sum(0))),
            range=[float(gaps.min()),float(gaps.max())],paired=r.sum(1).tolist())
    compare = {}
    for key in COMPARISONS:
        baseline = CASES.index(key)
        diff = (ratio(family[live,:,2,i("agreement")])-ratio(family[baseline,:,2,i("agreement")]))
        compare[key] = [float(diff.mean()),float(diff.min()),float(diff.max())]
    recovery = {}
    for name,values in probe.items():
        if name.startswith("recovery/"):
            periods = values[:,mask].reshape(-1,values.shape[-1])
            cohort = periods[periods[:,0]!=-2]
            require(len(cohort)==36,"missing recovery")
            end = cohort[cohort[:,0]>0,0]
            total = cohort.sum(0)
            recovery[name[9:]] = dict(
                observed=int(len(end)),censored=36-len(end),
                end=[float(end.min()),float(np.median(end)),float(end.max())] if len(end) else None,
                counts=total[1:6].tolist(),drives=int(total[6]))
    exact = {}
    for name,values in probe.items():
        if name.startswith(("acute/","fork/","links/")):
            exact[name] = values.sum((0,1)).tolist()
    acute = {name:probe["acute/"+name].sum((0,1)) for name in CUTS}
    base,cut = acute["sham"][2],acute["one"][2]
    loss = float(base[5]/base[6]-cut[5]/cut[6])
    # Report both primary tiers separately, including each substitution panel.
    contrast,errors = {},{}
    for p in ("factual","random"):
        contrast[p] = {}
        for name,x in probe.items():
            if name.startswith(f"effect_{p}/"):
                v = x.sum((0,1))[:,0]
                contrast[p][name.split("/")[1]] = skill(v[:,0 if v.shape[1]==1 else 1]).tolist()
    for p in ("executed","factual","random"):
        errors[p] = {name.split("/")[1]:ratio(v.sum((0,1))[2,0]).tolist()
                     for name,v in probe.items() if name.startswith(p+"/")}
    better = {k:all(scores["context"][q]<scores[k][q] for scores in errors.values()
                    for q in (0,2)) for k in errors["executed"] if k!="context"}
    forecast_gate = all(better[k] for k in ("broad","passive_KT"))
    brisk = means["intact"]["late"]["brisk"]
    faster = {name:dict(
        full=brisk-means[name]["late"]["brisk"],
        isolated=int(exact["fork/intact"][2][2]-exact["fork/"+name][2][2]))
        for name in COUNTERFACTUALS}
    vigor = int(base[2]-acute["vigor"][2,2])
    omission = float(means["intact"]["early"]["agreement_changed"]-
                     means["no_omission"]["early"]["agreement_changed"])
    omitted = int(acute["sham"][1,11]-acute["omission"][1,11])
    primary = dict(agreement=minimum["agreement"]>=.85,assigned=minimum["assigned"]>=.9,
        each_axis=bool(np.all(ratio(axes[0])>=.8)),each_sign=bool(np.all(ratio(signs[0,[0,2]])>=.8)),
        active=means["intact"]["all"]["several"]>=.5,
        switch=all(edge(*v["paired"]) for k,v in remap.items() if k.endswith("-1")),
        third=remap["third-2"]["difference"]>0 and minimum["assigned"]>=.9,
        comparisons=all(edge(totals[live,2,i("agreement")],totals[CASES.index(k),2,i("agreement")])
                        for k in COMPARISONS),
        broad_effect=all(v["broad"][0]>0 for v in contrast.values()),
        conditional_effect=all(v["context"][0]>0 for v in contrast.values()),
        specific=edge(base[5:7],cut[5:7]) and bool(acute["one"][:,13].sum()==0))
    secondary = dict(forecast=forecast_gate,competitive=all(better.values()),
        speed=vigor>0 and all(d["full"]>0 and d["isolated"]>0 for d in faster.values()),
        omission=omission>0 and omitted>0)
    return dict(primary=primary,secondary=secondary,late_minimum=minimum,
                movement=means,remapping=remap,late_edges=compare,axes=axes.tolist(),
                direction=signs.tolist(),target_loss=loss,effect=contrast,late_brier=errors,
                better=better,early_omission=[omission,omitted],speed=faster,acute_speed=vigor,
                recovery=recovery,probes=exact)


def report(root,observer,destination):
    destination.mkdir(parents=True,exist_ok=False)
    files = ("summarize_contingency.py","contingency_forecast.py","contingency_observer.py")
    def hashes():
        return {k:sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in files}
    stamp = hashes()
    record = dict(code=stamp,cases=CASES,windows=PHASES,worlds=WORLDS,metrics=RATE,
                  seeds=SEEDS,families=FAMILIES,results={},evidence={})
    for seed in SEEDS:
        detail,probe,ledger = one_seed(root,observer,seed)
        values = summary(detail,probe)
        record["results"][seed] = values
        for key,data in (("detail",detail),("probe",probe),("manifests",ledger)):
            path = destination/f"{seed}-{key}"
            if key=="manifests":
                path = path.with_suffix(".json")
                with path.open("x") as f:
                    f.write(encode(data)+"\n")
            else:
                path = path.with_suffix(".npz")
                with path.open("xb") as f:
                    np.savez_compressed(f,**data)
            record["evidence"][path.name] = sha256(path.read_bytes()).hexdigest()
        print(seed,values["primary"],values["secondary"],flush=True)
    require(stamp==hashes(),"scoring code drift")
    with (destination/"report.json").open("x") as f:
        f.write(encode(record)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("instrument",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report(args.data,args.instrument,args.output)
