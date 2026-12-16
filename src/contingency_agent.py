"""Sensorimotor contingencies learned on one clock. See CONTINGENCY_STUDY.md."""
from dataclasses import dataclass
import numpy as np

from neuron.streams.competition import competition, exploratory_drive, oscillator, relay
from neuron.streams.graph import Cell, Graph
from neuron.streams.prospective import prospective
from .contingency_body import COUNT, N, ORIGIN, SPAN

PERIOD = 24
MOTIVE = 4
READ = 7
COMPARISON = 8
VOTE = 9
CHOICE = 12
MOTOR = 13
BINS = 4
LEVELS = (4, 6, 8)
J = range(N)
OPTIONS = range(3)                    # decrease, hold, increase
POLARITY = range(2)                   # negative, positive
VELOCITY = (1.5, 7.5, 17.5)           # virtual encoder counts per interval
CHANNELS = 2*len(VELOCITY)
LIMITS = np.rint(.64*SPAN/COUNT)+.5
LESIONS = ("intact","zero","no_motor","frozen","no_credit","rotate","no_return",
           "shuffled","no_omission","no_history","no_vigor","reflex",
           "no_persistence","no_stretch","no_satiation","continuation")


@dataclass(frozen=True)
class Anatomy:
    graph: Graph
    afferents: tuple
    motive: tuple
    choice: tuple
    motor: range
    broad: tuple
    conditional: tuple
    comparisons: range
    pursuit: range
    vigor: range
    prediction: range
    alarm: range
    ports: dict


def receptors(reading, birth):
    """Split signed encoder and difference signals. No motor, wiring or outcome input."""
    p = np.asarray(reading.position,dtype=np.float64)
    v = np.asarray(reading.delta,dtype=np.float64)
    if p.shape!=(N,) or v.shape!=(N,) or not np.isfinite([p,v]).all():
        raise ValueError("invalid encoder data")
    q = p-ORIGIN
    pairs = np.stack((-v,v),axis=1)
    return np.maximum(0.,np.concatenate((np.tile(pairs,(1,len(VELOCITY))).reshape(-1),
                           np.stack((-q,q),axis=1).reshape(-1),[int(birth)]))).astype(np.float32)


def _sensory(g):
    aff = tuple(tuple(idx for k,threshold in enumerate(VELOCITY) for idx in
                      g.sensors(f"velocity{j}.{k}",2,threshold=threshold)) for j in J)
    stretch = tuple(g.sensors(f"stretch{j}",2,threshold=float(LIMITS[j])) for j in J)
    birth = g.sensors("birth",1)[0]
    clock = oscillator(g,"rhythm",birth,PERIOD)
    return aff,stretch,birth,clock


def _motives(g,rng,aff,stretch,birth,clock,lesion):
    """Independent proprioceptive impulses, recurrence and sensory adaptation."""
    quiet = g.population("quiescence",N,Cell(.5))
    pulse = relay(g,"early",[clock],1)[0]
    ready = g.population("ready",3*N,Cell(.5,gamma=(.99,0.),threshold_rise=23.))
    hist = []
    motives = []
    for j in J:
        g.connect(clock,quiet[j],1.)
        for i in (2,3):
            g.connect(aff[j][i],quiet[j],-1.,delay=1)
        jitter = exploratory_drive(g,f"desire{j}",birth,clock,PERIOD,3,rng,width=5)
        taps = (aff[j][2],quiet[j],aff[j][3])
        context = g.population(f"context{j}",3,Cell(.5))
        repeat = g.population(f"memory{j}",3,Cell(.5))
        for k,src in enumerate(taps):
            when = 2 if k==1 else 0
            g.connect(src,context[k],1.,delay=3-when)
            gate = ready[3*j+k]
            g.connect(src,gate,0.,release=0.,mod=(1.,0.))
            g.connect(clock,gate,1.)
            jitter[k].append((gate,0 if lesion=="no_satiation" else 9))
            jitter[k].append((repeat[k],0 if lesion=="no_persistence" else 15))
            if k!=1:
                edge = relay(g,f"end{j}.{k}",[stretch[j][k//2]],2)[0]
                jitter[k].append((edge,0 if lesion=="no_stretch" else -62))
        goal = competition(g,f"intention{j}",jitter,pulse)
        for k in OPTIONS:
            g.connect(goal[k],repeat[k],1.,delay=PERIOD+1-MOTIVE)
        motives.append(goal)
        hist.append(context)
    return tuple(motives),tuple(hist)


def _models(g,aff,contexts,choice,clock,lesion):
    targets = tuple(relay(g,f"motion{j}",a,1) for j,a in enumerate(aff))
    all_targets = tuple(k for group in targets for k in group)
    tonic = relay(g,"tonic",[clock],3)
    settings = dict(period=PERIOD,context_tick=4,motor_tick=CHOICE,outcome_tick=1,
                    bins=BINS,eta=.125,frozen=lesion=="frozen",drop_credit=lesion=="no_credit",
                    shift_credit=int(lesion=="rotate"))
    broad = tuple(prospective(g,f"drive{d}",tonic,choice[d],all_targets,clock,**settings) for d in J)
    conditional = tuple(tuple(prospective(g,f"movement{d}.{j}",contexts[j],choice[d],targets[j],
                                           clock,**settings) for j in J) for d in J)
    return broad,conditional


def _contrast(g,broad):
    """Opposed pairs of motor hypotheses project to both polarity banks."""
    cells = []
    for d in J:
        for j in J:
            for flip in POLARITY:
                for k,threshold in enumerate(LEVELS):
                    post = g.population(f"effect{d}.{j}.{flip}.{k}",1,Cell(threshold-.5))[0]
                    cells.append(post)
                    for command in (0,2):
                        for sign in POLARITY:
                            paired = command//2 ^ flip == sign
                            for src in broad[d].levels(command,CHANNELS*j+2+sign):
                                g.connect(src,post,1. if paired else -1.)
    return range(cells[0],cells[-1]+1)


def _feedback(g,comparison,choice,aff):
    """Previously predicted movement can be absent when the next afferents arrive."""
    projection = g.population("expected",N*N*4,Cell(1.5))
    omitted = g.population("omitted",len(projection),Cell(.5))
    alarm = g.population("alert",N,Cell(.5))
    for d in J:
        for j in J:
            for flip in POLARITY:
                contrast = comparison[((d*N+j)*2+flip)*len(LEVELS)+1]
                for side in POLARITY:
                    k = ((d*N+j)*2+flip)*2+side
                    g.connect(contrast,projection[k],1.,delay=CHOICE-COMPARISON)
                    g.connect(choice[d][2*side],projection[k],1.)
                    g.connect(projection[k],omitted[k],1.,delay=PERIOD-MOTOR)
                    g.connect(aff[j][2+(side^flip)],omitted[k],-1.)
                    g.connect(omitted[k],alarm[d],1.)
    return projection,alarm


def _votes(g,rng,lesion,clock,birth,motive,contrast,broad,conditioned,alarm,choice):
    lookup = g.population("agreement",len(contrast)*3,Cell(1.5))
    vigor = g.population("vigorous",N*N*4,Cell(2.5))
    pulse = relay(g,"motor_pulse",[clock],VOTE-1)[0]
    signals = []
    for d in J:
        pace = exploratory_drive(g,f"noise{d}",birth,clock,PERIOD,3,rng,width=5)
        origin = g.regions[f"noise{d}.drive"]
        jitter = relay(g,f"aligned{d}",origin,VOTE-2)
        votes = [[(jitter[i-origin.start],w) for i,w in row] for row in pace]
        reflex = relay(g,f"tendon{d}",motive[d],VOTE-MOTIVE)
        for k in OPTIONS:
            votes[k].append((reflex[k],31 if lesion=="reflex" else 0))
        signals.append(votes)
    for d in J:
        for j in J:
            for flip in POLARITY:
                first = ((d*N+j)*2+flip)*len(LEVELS)
                for command in OPTIONS:
                    sign = 2-command if flip else command
                    for k in range(len(LEVELS)):
                        cell = lookup[3*(first+k)+command]
                        g.connect(contrast[first+k],cell,1.)
                        g.connect(motive[j][sign],cell,1.,delay=VOTE-MOTIVE-1)
                        if k:
                            g.connect(alarm[d],cell,0. if lesion=="no_omission" else -1.,
                                      delay=VOTE-3)
                    if command!=1:
                        rapid = vigor[((d*N+j)*2+flip)*2+command//2]
                        g.connect(contrast[first],rapid,1.)
                        g.connect(motive[j][sign],rapid,1.,delay=VOTE-MOTIVE-1)
                        component = 4+sign//2
                        matched = conditioned[d][j].levels(command,component)[1]
                        flat = broad[d].levels(command,CHANNELS*j+component)[1]
                        if lesion=="continuation":
                            # Fixed gain and landing time, substitute current sensory polarity.
                            muscle = g.regions[f"velocity{j}.1"][sign//2]
                            g.connect(muscle,rapid,1.,delay=VOTE-1)
                        else:
                            g.connect(matched,rapid,float(lesion!="no_history"),delay=VOTE-READ-1)
                        g.connect(flat,rapid,float(lesion=="no_history"),delay=VOTE-READ-1)
    roles = {k:[] for k in ("pursuit","vigor","history","omission","reflex")}
    for d in J:
        votes = signals[d]
        use = int(lesion not in ("no_return","reflex"))
        route = (d+1)%N if lesion=="shuffled" else d
        for j in J:
            for flip in POLARITY:
                first = ((route*N+j)*2+flip)*len(LEVELS)
                for command in OPTIONS:
                    for k,w in enumerate((7,9,11)):
                        votes[command].append((lookup[3*(first+k)+command],w*use))
                    if command!=1:
                        i = ((route*N+j)*2+flip)*2+command//2
                        votes[command].append((vigor[i],4*use*int(lesion!="no_vigor")))
        result = competition(g,f"select{d}",votes,pulse)
        for k in OPTIONS:
            g.connect(result[k],choice[d][k],1.)
        for cell in g.regions[f"select{d}.compare"]:
            for p,edge in enumerate(g.inputs[cell]):
                if edge.src in lookup:
                    roles["pursuit"].append((cell,p))
                if edge.src in vigor:
                    roles["vigor"].append((cell,p))
                if edge.src in g.regions[f"tendon{d}"]:
                    roles["reflex"].append((cell,p))
    roles["omission"] = [(cell,p) for cell in lookup for p,edge in enumerate(g.inputs[cell])
                         if edge.src in alarm]
    roles["history"] = [(cell,2) for cell in vigor]
    return lookup,vigor,{k:tuple(v) for k,v in roles.items()}


def wire(seed,lesion="intact"):
    if lesion not in LESIONS:
        raise ValueError("unrecognized circuit")
    g = Graph()
    rng = np.random.default_rng(seed)
    aff,stretch,birth,clock = _sensory(g)
    motive,history = _motives(g,rng,aff,stretch,birth,clock,lesion)
    choice = tuple(g.population(f"efference{d}",3,Cell(.5)) for d in J)
    broad,conditional = _models(g,aff,history,choice,clock,lesion)
    contrast = _contrast(g,broad)
    prediction,alarm = _feedback(g,contrast,choice,aff)
    pursuit,vigor,ports = _votes(g,rng,lesion,clock,birth,motive,contrast,broad,
                                 conditional,alarm,choice)
    motor = g.population("motoneurons",2*N,Cell(.5))
    for d in J:
        for sign in POLARITY:
            g.connect(choice[d][2*sign],motor[2*d+sign],float(lesion!="no_motor"))
    return Anatomy(g,aff,motive,choice,motor,broad,conditional,contrast,pursuit,
                   vigor,prediction,alarm,ports)


def decode(z,motor):
    pair = z.spikes(motor).sum(0,dtype=np.int32).reshape(N,2)
    return pair[:,1]-pair[:,0]


class Agent:
    def __init__(self,seed=11,lesion="intact"):
        self.anatomy = wire(seed,lesion)
        self.engine = self.anatomy.graph.compile()
        self.lesion = lesion

    def step(self,reading,*,trace=()):
        x = receptors(reading,self.engine.tick==0)
        if self.lesion=="zero":
            x.fill(0)
        z = self.engine.run(x[None],PERIOD,trace=trace)
        return decode(z,self.anatomy.motor),z,x
