"""One continuously active PAULA graph for the simulated instrument.

See INDICATOR_CIRCUIT.md. This module never receives contacts, forces by
partner, experiment phases, cable settings, motion labels or trial scores.
"""
from dataclasses import dataclass

import numpy as np

from neuron.streams.competition import competition, exploratory_drive, relay
from neuron.streams.graph import Cell, Graph
from .indicator_body import COUNT, DRIVES, KEY_UNIT, LOAD_UNIT, STEPS, WIRE, check

N = 4
I = range(N)
SAMPLE = 157
SENSE = SAMPLE+1
TEACH = 160
PREFER = 162
READ = 164
VOTE = 175
ACT = 177
OUTPUT = 179
UNITS = np.array([COUNT]*6+[KEY_UNIT]*4+[COUNT]*4+[LOAD_UNIT])
SCALE = 1/8
RECEPTORS = 14
RELATIONS = ("body", "contact", "effect")
VARIANTS = ("intact", "frozen", "no_motor", "no_load", "single", "early", "proprioception",
            "no_persistence", "no_adaptation", "no_bias", "no_return",
            "rotate_body", "rotate_contact", "rotate_effect", "no_exploration")


def _order(order):
    p = np.asarray(order)
    check(p.shape == (N,) and p.dtype.kind in "iu" and sorted(p.tolist()) == list(WIRE),
          "expected independent electrode permutation")
    return p


def receptors(transducers, *, birth=False, keys=WIRE, dials=WIRE):
    """A memoryless AD conversion. Each row contains 15 measured SI channels.

    The external channel order lists the physical transducers on the
    corresponding afferent leads. Use the same order throughout life.
    """
    raw = np.asarray(transducers, dtype=float)
    check(raw.ndim == 2 and raw.shape[1] == 15 and len(raw) and
          np.isfinite(raw).all() and (raw[:, -1] >= 0.).all(), "transducer domain")
    count = np.rint(raw/UNITS)
    check(np.abs(count).max() < 2**31, "transducer saturation")
    x = np.zeros((len(raw), RECEPTORS), dtype=np.float32)
    x[:, :4:2] = -count[:, DRIVES]
    x[:, 1:4:2] = count[:, DRIVES]
    x[:, 4:8] = count[:, 6+_order(keys)]
    x[:, 8:12] = count[:, 10+_order(dials)]
    x[:, 12] = count[:, 14]
    np.maximum(x, 0., out=x)
    x *= SCALE
    check(x.max() < 1000., "outside neural current budget")
    x[0, -1] = float(birth)
    return x


@dataclass(frozen=True)
class Projection:
    cue: range
    on: range
    off: range
    evidence: range
    forecast: range
    write: tuple
    use: tuple


@dataclass(frozen=True)
class Anatomy:
    graph: Graph
    sample: int
    stretch: range
    key: range
    dial: range
    touch: int
    echo: range
    banks: tuple[Projection, ...]
    available: range
    intent: range
    routes: tuple[range, ...]
    action: range
    motor: range
    persistence: tuple
    adaptation: tuple

    def cuts(self, name):
        """Incoming ports to disconnect on a separate experimental clone."""
        for bank, label in zip(self.banks, RELATIONS, strict=True):
            if name == "write_"+label:
                return bank.write
            if name == "use_"+label:
                return bank.use
        if name == "write_movement":
            return self.banks[0].write+self.banks[1].write
        if name == "persistence":
            return self.persistence
        if name == "adaptation":
            return self.adaptation
        raise ValueError("unknown intervention")


def _transduction(g, variant):
    # A single birth input and a continuous stream of binary receptor spikes.
    p = g.sensors("position", N, 32.5*SCALE)
    k = g.sensors("displacement", N, 200.5*SCALE)
    d = g.sensors("pointer", N, 78.5*SCALE)
    load = g.sensors("compression", 1, 15.5*SCALE)[0]
    birth = g.sensors("birth", 1)
    initial = relay(g, "start1", birth, 60)
    initial = relay(g, "start2", initial, 60)
    pulse = relay(g, "sample", initial, SAMPLE-120)[0]
    phase = relay(g, "rhythm1", [pulse], 60)
    phase = relay(g, "rhythm2", phase, 60)
    g.connect(phase[0], pulse, 1., delay=59)

    def coincidence(afferents, label):
        out = g.population(label, N, Cell(1.5))
        for i in I:
            g.connect(afferents[i], out[i], 1.)
            g.connect(pulse, out[i], 1.)
        return out

    stretch = coincidence(p, "stretch")
    key = coincidence(k, "key")
    dial = coincidence(d, "dial")
    # A matched alternative uses the OR of sampled position receptors.
    # Bias 20 keeps even four simultaneous electrode spikes subthreshold
    # outside the sampling event. Six inert load terminals retain geometry.
    proxy = variant == "proprioception"
    h = g.population("touch", 1, Cell(24.5 if proxy else 14.5))[0]
    g.connect(pulse, h, 20. if proxy else 10.)
    # Keep ten terminals. Single replicates the last bin, early shifts
    # the window by 54 ticks. Neither treatment moves the neural clock.
    for j in range(10):
        lag = 0 if variant == "single" else j+54*(variant == "early")
        if proxy and j < N:
            g.connect(p[j], h, 5.)
        else:
            g.connect(load, h, 0. if proxy or variant == "no_load" else 1., delay=lag)
    return birth[0], pulse, stretch, key, dial, h


def _project(g, name, cue, target, pulse, contact, variant):
    """All ordered pairings, including negative reports on absent targets."""
    on = g.population(name+".on", N, Cell(.5))
    off = g.population(name+".off", N, Cell(.5))
    threshold = .5 if contact is None else 1.5
    release = g.population(name+".cue", N, Cell(threshold))
    plastic = g.population(name+".evidence", N*N,
                           Cell(.5, eta=0. if variant == "frozen" else .5))
    read = g.population(name+".forecast", N*N, Cell(1.5))
    write = []
    for j in I:
        g.connect(target[j], on[j], 1.)
        g.connect(pulse, off[j], 1., delay=1)
        g.connect(target[j], off[j], -1.)
        port = g.connect(cue[j], release[j], 1.)
        write.append((release[j], port))
        if contact is not None:
            g.connect(contact, release[j], 1.)
        # A later input to the SAME axon queries the same evidence.
        g.connect(pulse, release[j], 2., delay=4)
    ports = []
    for k, cell in enumerate(plastic):
        i, j = divmod(k, N)
        g.connect(release[i], cell, .25, mod=(1., 0.))
        g.connect(on[j], cell, 1., mod=(0., .5))
        g.connect(off[j], cell, 0., fixed=-1., mod=(0., .5))
        port = g.connect(cell, read[k], 1.)
        ports.append((read[k], port))
        g.connect(pulse, read[k], 1., delay=6)
    return Projection(release, on, off, plastic, read, tuple(write), tuple(ports))


def _intention(g, rng, birth, pulse, dial, touch, variant):
    sample = relay(g, "preference.drive_time", [pulse], 2)[0]  # 159
    vote = relay(g, "preference.vote_time", [sample], 1)[0]
    votes = exploratory_drive(g, "bias", birth, sample, STEPS, N, rng, width=4)
    coincidence = g.population("coincidence", N, Cell(1.5))
    available = g.population("available", N, Cell(.5, gamma=(.999, 0.), threshold_rise=175.))
    keep = g.population("keep", N, Cell(.5))
    persist, adapt = [], []
    for i in I:
        g.connect(dial[i], coincidence[i], 1.)
        g.connect(touch, coincidence[i], 1.)
        port = g.connect(coincidence[i], available[i], 0., release=0.,
                         mod=(0. if variant == "no_adaptation" else 1., 0.))
        adapt.append((available[i], port))
        g.connect(sample, available[i], 1.)
        votes[i] += [(available[i], 28), (keep[i], 18)]
    intent = competition(g, "preference", votes, vote)
    phase = relay(g, "retain1", intent, 60)
    phase = relay(g, "retain2", phase, 60)
    for i in I:
        port = g.connect(phase[i], keep[i], 0. if variant == "no_persistence" else 1., delay=57)
        persist.append((keep[i], port))
    return available, intent, tuple(persist), tuple(adapt)


def _return(g, name, forecasts, target, lag, variant):
    join = g.population(name+".joint", N*N, Cell(1.5))
    out = g.population(name+".support", N, Cell(.5))
    for k, post in enumerate(join):
        i, j = divmod(k, N)
        goal = (j+int(variant == "rotate_"+name)) % N
        g.connect(forecasts[k], post, 1., delay=lag)
        g.connect(target[goal], post, 1.)
        g.connect(post, out[i], 1.)
    return out


def connectome(seed, variant="intact"):
    check(variant in VARIANTS, "unsupported variant")
    g = Graph()
    rng = np.random.default_rng(seed)
    birth, pulse, stretch, key, dial, touch = _transduction(g, variant)
    motor = g.population("motor", N, Cell(.5))
    delayed = relay(g, "copy1", motor, 60)
    delayed = relay(g, "copy2", delayed, 60)
    echo = relay(g, "efference", delayed, 39)
    banks = (_project(g, "body", echo, stretch, pulse, touch, variant),
             _project(g, "contact", stretch, key, pulse, touch, variant),
             _project(g, "effect", key, dial, pulse, None, variant))
    ready, intent, persistence, adaptation = _intention(g, rng, birth, pulse, dial, touch, variant)
    aim = relay(g, "anticipated", intent, 2)
    keys = _return(g, "effect", banks[2].forecast, aim, 0, variant)
    poses = _return(g, "contact", banks[1].forecast, keys, 2, variant)
    acts = _return(g, "body", banks[0].forecast, poses, 4, variant)
    pursuit = relay(g, "drive", acts, 5)
    rest = relay(g, "rest", [touch], VOTE-SENSE)[0]
    activation = relay(g, "activation", [pulse], VOTE-SAMPLE-1)[0]
    vote = relay(g, "vote", [activation], 1)[0]
    votes = exploratory_drive(g, "movement", birth, activation, STEPS, N+1, rng, width=5)
    if variant == "no_exploration":
        votes = [[(src, 0) for src, _ in row] for row in votes]
    for i in I:
        votes[i].append((pursuit[i], 0 if variant == "no_return" else 32))
    votes[N].append((rest, 0 if variant == "no_bias" else 20))
    action = competition(g, "command", votes, vote)
    for i in I:
        g.connect(action[i], motor[i], 0. if variant == "no_motor" else 1., delay=1)
    g.validate()
    return Anatomy(g, pulse, stretch, key, dial, touch, echo, banks, ready, intent,
                   (keys, poses, acts), action, motor, persistence, adaptation)


class Arm:
    """Fixed-clock transduction and direct motor output only."""

    def __init__(self, seed, variant="intact", *, keys=WIRE, dials=WIRE):
        self.anatomy = connectome(seed, variant)
        self.engine = self.anatomy.graph.compile()
        self.keys = tuple(_order(keys))
        self.dials = tuple(_order(dials))

    def branch(self, *cuts):
        clone = object.__new__(type(self))
        clone.anatomy = self.anatomy
        ports = [p for name in cuts for p in self.anatomy.cuts(name)]
        clone.engine = self.engine.cut_branch(ports) if ports else self.engine.branch()
        clone.keys, clone.dials = self.keys, self.dials
        return clone

    def encode(self, transducers):
        check(np.shape(transducers) == (STEPS, 15), "one full interval required")
        return receptors(transducers, birth=self.engine.tick == 0, keys=self.keys, dials=self.dials)

    def deliver(self, currents, *, trace=()):
        """Explicit electrode replay is allowed only in isolated experiments."""
        check(np.shape(currents) == (STEPS, RECEPTORS), "one full interval required")
        record = self.engine.run(currents, period=1, trace=trace)
        efferents = record.spikes(self.anatomy.motor)
        check(not efferents[:OUTPUT].any() and efferents[OUTPUT].sum() <= 1,
              "off-clock motor spike or conflict")
        return efferents[OUTPUT], record

    def step(self, transducers, *, trace=()):
        x = self.encode(transducers)
        motor, record = self.deliver(x, trace=trace)
        return motor, record, x
