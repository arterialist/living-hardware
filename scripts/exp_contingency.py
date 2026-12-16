"""Registered six-drive sensorimotor experiments. Simulation and isolated probes only."""
import argparse
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import pickle
import platform
import resource
import sys
import time

import numpy as np
import mujoco

ARM = Path(__file__).resolve().parents[1]
ROOT = ARM.parent
CORE = ROOT/"neuron-model"
sys.path[:0] = [str(ARM),str(CORE)]
from src.contingency_body import ASSET, HOME, SPAN, SAMPLES, Body, mechanics
from src.contingency_agent import (
    J, N, PERIOD, MOTIVE, CHOICE, MOTOR, VOTE, COMPARISON, READ, CHANNELS, BINS, LESIONS, Agent,
)
from neuron.streams.graph import TRACE
from neuron import _paula_rust

SEEDS = (11,23,44,77,101)
FAMILIES = (0,1,2,3)
WORLDS = ("sham","load","sign","permutation","partial","mixed","third")
CASES = (*LESIONS,"arrest")
EPOCH = 320
LENGTH = 3*EPOCH
ANCHORS = tuple(range(19,LENGTH,40))
CUTS = ("sham","one","all","omission","vigor")
LABELS = ("command","motive","position","change","clipped","alert","contrast")


def require(condition,name):
    if not condition:
        raise ValueError(name)


def encode(value):
    return json.dumps(value,separators=(",",":"),sort_keys=True,allow_nan=False)


def sources():
    paths = [Path(__file__).resolve(),ARM/"CONTINGENCY_STUDY.md",ARM/"src/somatic_body.py",
             ARM/"src/contingency_body.py", ARM/"src/contingency_agent.py",
             ARM/"scripts/calibrate_contingency.py", ASSET, *sorted(ASSET.parent.glob("assets/*.stl")),
             CORE/"RESEARCH_PROTOCOL.md", *sorted((CORE/"neuron/streams").glob("*.py")),
             CORE/"rust/src/stream.rs", CORE/"neuron/neuron.py", CORE/"neuron/network.py"]
    return dict(files={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in paths},
                native=sha256(Path(_paula_rust.__file__).read_bytes()).hexdigest(),
                environment=[platform.python_version(),platform.platform(),np.__version__,mujoco.__version__],
                trace=TRACE, columns=SAMPLES)


def derange(rng,*others):
    for _ in range(10000):
        candidate = rng.permutation(np.arange(1,N+1))
        if all((candidate!=other).all() for other in others):
            return candidate
    raise ValueError("no derangement found")


@dataclass(frozen=True)
class Plan:
    posture: np.ndarray
    routes: np.ndarray
    loads: tuple


def family(number,world):
    if (number not in FAMILIES and number<900) or world not in WORLDS:
        raise ValueError("unknown physical condition")
    rng = np.random.default_rng([57023,number])
    initial = HOME+SPAN*rng.uniform(-.4,.4,N)
    joints = rng.permutation(np.arange(1,N+1))
    signs = rng.choice([-1,1],size=N)
    flips = signs.copy()
    flips[rng.choice(N,size=3,replace=False)] *= -1
    mixed = derange(rng,joints)
    subset = joints.copy()
    a,b = rng.choice(N,size=2,replace=False)
    subset[a],subset[b] = subset[b],subset[a]
    old = signs*joints
    third = derange(rng,joints,mixed)*rng.choice([-1,1],size=N)
    middle = {"sign":flips*joints, "partial":signs*subset, "mixed":flips*mixed,
              "third":flips*mixed, "permutation":signs*mixed}.get(world,old)
    return Plan(initial,np.array([old,middle,third if world=="third" else old]),
                (0.,.85 if world=="load" else 0.,0.))


def trace_ids(r):
    g = r.graph
    return [(g.regions[name][0],0) for name in
            ("velocity0.1","stretch0","ready","context0","intention0.choice","effect0.0.0.0",
             "vigorous","agreement","expected","omitted","alert","select0.compare",
             "efference0","motoneurons")]+[(r.broad[0].comparator[8],0),(r.broad[0].comparator[8],2),
                    (r.conditional[0][0].comparator[19],1)]


def plan_agent(seed,case):
    return Agent(seed,"intact" if case=="arrest" else case)


def clone(base,ports=()):
    child = copy(base)
    child.engine = base.engine.cut_branch(ports) if ports else base.engine.branch()
    return child


def fingerprint(a):
    g = a.anatomy.graph
    return dict(ordered=sha256(pickle.dumps((g.cells,g.receptors,g.inputs,g.regions),protocol=5)).hexdigest(),
                cells=len(g.cells),contacts=sum(map(len,g.inputs)),ports=trace_ids(a.anatomy))


def block_credit(r):
    disabled = []
    for bank in (*r.broad, *(b for targets in r.conditional for b in targets)):
        for cell,src in zip(bank.relay,bank.selected,strict=True):
            arrivals = r.graph.inputs[cell]
            require(len(arrivals)==2 and arrivals[1].src==src and arrivals[1].weight==1., "credit path")
            disabled.append((cell,1))
    return disabled


def cut_ports(r,axis):
    all_returns = r.ports["pursuit"]+r.ports["vigor"]
    ids = r.graph.regions[f"select{axis}.compare"]
    return {"one":tuple(p for p in all_returns if p[0] in ids),"all":all_returns,
            "sham":r.ports["reflex"],"omission":r.ports["omission"],"vigor":r.ports["vigor"]}


def compare(a,b,label):
    require(a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),label)


def hash_arrays(h,*arrays):
    for array in arrays:
        h.update(np.ascontiguousarray(array))


def movement(h,motion):
    raw = motion.samples
    hash_arrays(h,motion.reading.position,motion.reading.delta,motion.requested,motion.accepted,
                motion.prior,motion.origin,raw)
    travel = np.diff(raw[:,:6],axis=0,prepend=motion.origin[None])
    return np.array([np.max(np.abs(raw[:,12:18])),np.max(abs(raw[:,6:12])),raw[:,18].sum(),
                     raw[:,19].min(),np.sum(abs(raw[:,12:18]*travel))])


def activation(h,z,x,cmd):
    require(np.isfinite(z.trace).all() and np.isfinite(x).all(), "invalid neural value")
    hash_arrays(h,z.packed,z.trace,x,cmd)


def motor_comparisons(r,z):
    names = [*r.motive,*r.choice,r.motor,r.alarm,r.comparisons]
    times = [MOTIVE]*N+[CHOICE]*N+[MOTOR,2,COMPARISON]
    bits = []
    for ids,t in zip(names,times,strict=True):
        row = z.spikes(ids)
        require(row.sum()==row[t].sum(),"mistimed decision")
        bits.append(row[t])
    motive,emitted = np.stack(bits[:N]),np.stack(bits[N:2*N])
    require((motive.sum(1)==1).all() and (emitted.sum(1)==1).all(),"ambiguous movement")
    strength = bits[-1].reshape(N,N,2,3)
    require((np.diff(strength.astype(int),axis=-1)<=0).all(),"unordered thresholds")
    net = strength.sum(-1,dtype=int)
    return (motive.argmax(1)-1,emitted.argmax(1)-1,bits[-2],net[:,:,0]-net[:,:,1])


def forecasts(r,z):
    spikes = np.unpackbits(z.packed[READ],bitorder="little")
    def bins(projection):
        first = projection.readouts[0]
        block = spikes[first.start:first.stop].reshape(-1,BINS)
        require(not (block[:,1:]>block[:,:-1]).any(),"unordered probability")
        return block.sum(-1,dtype=np.uint8)
    broad = np.stack([bins(bank) for bank in r.broad]).reshape(N,3,N,CHANNELS)
    conditioned = np.stack([bins(bank) for row in r.conditional for bank in row])
    return np.stack((broad,conditioned.reshape(N,N,3,CHANNELS).transpose(0,2,1,3)))


def continuation_vectors(command):
    """13 interventions spanning each row under fixed partners."""
    result = [command.copy()]
    for axis in J:
        for value in (-1,0,1):
            if command[axis]!=value:
                v = command.copy()
                v[axis] = value
                result.append(v)
    return np.stack(result)


def probe(before,body,obs,cmd,z,x,ports,motion,cable,load,h,seed,fid,index):
    replay = clone(before)
    same,z0,x0 = replay.step(obs,trace=ports)
    compare(same,cmd,"command replay")
    compare(z0.packed,z.packed,"spike replay")
    compare(z0.trace,z.trace,"trace replay")
    compare(x0,x,"receptor replay")
    branch = body.branch()
    m = branch.advance(cmd,cable,load=load)
    compare(m.samples,motion.samples,"physical replay")
    compare(m.reading.delta,motion.reading.delta,"encoder replay")
    compare(m.accepted,motion.accepted,"setpoint replay")
    activation(h,z0,x0,same)
    movement(h,m)
    results = {}
    # The random partner panel is matched across worlds and independent of activity.
    rng = np.random.default_rng([204388,seed,fid,index])
    partners = [cmd,rng.integers(-1,2,size=N,dtype=cmd.dtype)]
    alternatives = np.stack([continuation_vectors(v) for v in partners])
    results["panel_commands"] = alternatives
    records = []
    health = []
    for vector in alternatives.reshape(-1,N):
        test = body.branch()
        a = test.advance(vector,cable,load=load)
        b = test.advance(np.zeros(N,np.int8),cable,load=load)
        health.extend([movement(h,a),movement(h,b)])
        records.append([a.reading.delta,b.reading.delta,a.clipped])
    results["effects"] = np.asarray(records,np.int16).reshape(2,13,3,N)
    results["panel_checks"] = np.array(health)
    compare(records[0][0],motion.reading.delta,"factual substitution")
    axis = ANCHORS.index(index)%N
    cuts = cut_ports(before.anatomy,axis)
    tests = []
    health = []
    for name in CUTS:
        require(len(cuts[name])>0,"empty lesion")
        modified = clone(before,cuts[name])
        other,zz,xx = modified.step(obs,trace=ports)
        activation(h,zz,xx,other)
        compare(x,xx,"different afferents")
        earliest = VOTE if name=="omission" else VOTE+1
        compare(z.packed[:earliest],zz.packed[:earliest],"premature divergence")
        if name=="sham":
            compare(zz.packed,z.packed,"sham changed a spike")
        if name=="one":
            require(all(other[k]==cmd[k] for k in J if k!=axis),"off-target motor change")
        fork = body.branch().advance(other,cable,load=load)
        health.append(movement(h,fork))
        tests.append([other,fork.reading.delta,fork.clipped])
    results["interventions"] = np.asarray(tests,np.int16)
    results["intervention_checks"] = np.asarray(health)
    return results

def run(base,model,seed,case,fid,world):
    require(case in CASES and base.engine.tick==0,"invalid birth")
    a = clone(base)
    r = a.anatomy
    setup = family(fid,world)
    body = Body(model,setup.posture)
    ports = trace_ids(r)
    h = sha256()
    noises = []
    source = np.array([r.graph.regions[f'aligned{d}'] for d in J])
    summaries,physical,forecasts_all,probes,snaps,chains = [],[],[],[],[],[]
    for index in range(LENGTH):
        epoch = index//EPOCH
        cable,load = setup.routes[epoch],setup.loads[epoch]
        anchor = index in ANCHORS and case=="intact"
        obs = body.reading
        if case=="arrest" and index==EPOCH:
            uncut = clone(a)
            replay = clone(a)
            ref,z1,x1 = replay.step(obs,trace=ports)
            command,z2,x2 = uncut.step(obs,trace=ports)
            compare(ref,command,"arrest replay action")
            compare(z1.packed,z2.packed,"arrest replay spikes")
            compare(z1.trace,z2.trace,"arrest replay trace")
            compare(x1,x2,"arrest replay inputs")
            a = clone(a,block_credit(r))
        if anchor:
            before = clone(a)
            origin = body.branch()
        cmd,z,x = a.step(obs,trace=ports)
        if case=="arrest" and index==EPOCH:
            compare(z.packed,z1.packed,"old pending echo")
            compare(z.trace,z1.trace,"old pending trace")
        activation(h,z,x,cmd)
        movement_now = body.advance(cmd,cable,load=load)
        physical.append(movement(h,movement_now))
        if case=="zero":
            require(not z.packed.any() and not cmd.any(),"non-silent zero")
            intention,alarm = np.zeros((2,N),int)
            net = np.zeros((N,N),int)
        else:
            intention,choice,alarm,net = motor_comparisons(r,z)
            require(np.array_equal(choice,cmd) if case!="no_motor" else not cmd.any(),"motor mismatch")
        if case in ("zero","frozen","no_credit"):
            require(not net.any(),"credit bypass")
        summaries.append(np.concatenate((cmd,intention,movement_now.reading.position,
            movement_now.reading.delta,movement_now.clipped,alarm,net.ravel())))
        if case=="intact":
            forecasts_all.append(forecasts(r,z))
            drives = ((z.packed[VOTE,source//8] >> (source%8)) & 1).reshape(N,3,5)
            noises.append((drives @ (1<<np.arange(5))).astype(np.uint8))
        if anchor:
            probes.append(probe(before,origin,obs,cmd,z,x,ports,movement_now,cable,load,h,
                                seed,fid,index))
        if fid==0 and world=="mixed" and case=="intact" and index in (0,319,320,639,640,959):
            snaps.append(dict(t=index,x=x,packed=z.packed,trace=z.trace,mechanics=movement_now.samples,
                              previous=movement_now.prior,target=movement_now.accepted))
        if (index+1)%40==0:
            chains.append(np.frombuffer(h.digest(),np.uint8))
    last,z,x = a.step(body.reading,trace=ports)
    activation(h,z,x,last)
    require(a.engine.tick==(LENGTH+1)*PERIOD,"exposure mismatch")
    records = dict(rows=np.asarray(summaries,np.int16), checks=np.stack(physical),
                   digest=np.frombuffer(h.digest(),np.uint8), chains=np.stack(chains),
                   routes=setup.routes, loads=np.array(setup.loads),initial=setup.posture)
    if probes:
        records.update({k:np.stack([row[k] for row in probes]) for k in probes[0]})
        records["output"] = np.stack(forecasts_all)
        records["drive"] = np.stack(noises)
    if snaps:
        records.update({"example_"+k:np.stack([row[k] for row in snaps]) for k in snaps[0]})
    return records


def archive(root,seed,case,verify):
    start = time.monotonic()
    cpu = time.process_time()
    agent,model = plan_agent(seed,case),mechanics()
    manifest = dict(seed=seed,case=case,sources=sources(),graph=fingerprint(agent))
    prefix = root/f"{seed}-{case}"
    directory = prefix.with_suffix(".json")
    if verify:
        old = json.loads(directory.read_text())
        require(encode(old["manifest"])==encode(manifest),"source drift")
    else:
        prefix.mkdir(exist_ok=False)
    entries = {}
    for fid in FAMILIES:
        for world in WORLDS:
            values = run(agent,model,seed,case,fid,world)
            path = prefix/f"{fid}-{world}.npz"
            if not verify:
                with path.open("xb") as f:
                    np.savez_compressed(f,**values)
            else:
                with np.load(path,allow_pickle=False) as data:
                    require(set(data.files)==set(values),"record inventory")
                    for k,v in values.items():
                        compare(v,data[k],f"replay divergence {path.name} {k}")
            entries[path.name] = sha256(path.read_bytes()).hexdigest()
        print(seed,case,"verify" if verify else "run",fid,time.monotonic()-start,flush=True)
    if verify:
        require(entries==old["entries"],"archive hash mismatch")
        directory = prefix.with_suffix(".verified.json")
    require(sources()==manifest["sources"],"source changed")
    with directory.open("x") as f:
        f.write(encode(dict(manifest=manifest,entries=entries,wall=time.monotonic()-start,
                            cpu=time.process_time()-cpu,
                            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("case",choices=CASES)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    archive(args.output,args.seed,args.case,args.verify)
