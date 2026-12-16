"""A2. Proprioceptive pursuit and tactile prediction on one PAULA clock."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from neuron.streams.competition import competition, exploratory_drive, oscillator, relay
from neuron.streams.graph import Cell, Graph
from neuron.streams.prospective import prospective

PERIOD = 32
BINS = 4
COMMAND = 13
MOTIVE = 9
PREDICT = 15
TWITCHES = tuple(product((-1, 0, 1), repeat=2))
ACTIONS = len(TWITCHES)
# Signed rotation activity, high velocity, signed hand load, strong load,
# jaw activity, touch, medium and high normal force on each finger.
TARGETS = 16
SENSORS = (
    ("pan", (2.5, 2.5)), ("fast", (10.5, 10.5)),
    ("axial", (.30, .30)), ("loaded", (2.4, 2.4)),
    ("jaw", (2.5, 2.5)), ("skin", (.25, .25)),
    ("pressed", (3.6, 3.6)), ("high", (15.5, 20.)),
    ("stretch", (22.5, 22.5)), ("aperture", (46.5,)),
)
LIMITS = np.array([threshold for _, group in SENSORS for threshold in group])
LESIONS = ("intact", "zero", "no_motor", "frozen", "no_credit", "no_return", "no_error",
           "no_motive", "no_touch", "no_persistence", "no_stretch", "shuffled",
           "command_only", "reflex", "squeeze", "no_force", "shift_pan", "shift_grip", "no_expectation")
BANKS = ((0, 4), (4, 8), (8, 16), (0, 16), (0, 4), (8, 16))
CUES = (0, 1, 2, 3, 0, 2)
SCHEMES = ("tuple", "split", "tuple_strong", "split_strong")


@dataclass(frozen=True)
class Anatomy:
    graph: Graph
    motive: range
    choice: range
    motor: range
    models: tuple
    cues: tuple
    ports: dict
    pathway: str


def receptors(reading, birth):
    # Currents are signed halves, duplicated for different firing thresholds.
    # Neither normalization nor contact identity is computed here.
    p, aperture = reading.position
    turn, jaw = reading.delta
    left, right, load = reading.force
    if min(left, right) < -1e-9:
        raise ValueError("negative compressive load")
    x = np.asarray([turn, -turn, turn, -turn, load, -load, load, -load, jaw, -jaw,
                    left, right, left, right, left, right, p, -p, aperture, birth],
                   dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite receptors")
    return np.maximum(x, 0.)


def _cue(g, name, aff, pulse):
    """One signed conjunction per possible pattern, including all zeros."""
    result = g.population(name, 1 << len(aff), Cell(len(aff)-.5))
    for pattern, post in enumerate(result):
        g.connect(pulse, post, len(aff)-pattern.bit_count())
        for j, src in enumerate(aff):
            g.connect(src, post, 1. if (pattern >> j) & 1 else -1., delay=1)
    return result


def _drive(g, name, birth, rhythm, n, phase, rng):
    drive = exploratory_drive(g, name, birth, rhythm, PERIOD, n, rng, width=5)
    initial = g.regions[name+".drive"]
    aligned = relay(g, name+".aligned", initial, phase-2)
    votes = [[(aligned[i-initial.start], w) for i, w in row] for row in drive]
    return votes, relay(g, name+".pulse", [rhythm], phase-1)[0]


def _forecast(g, name, choice, views):
    """Direct selection at the motor spike. No return to the current motor vote."""
    match = g.population(name+".match", TARGETS*BINS*ACTIONS, Cell(1.5))
    committed = g.population(name+".prediction", TARGETS*BINS, Cell(.5))
    for j, dst in enumerate(match):
        component, a = divmod(j, ACTIONS)
        k, b = divmod(component, BINS)
        g.connect(views[a][k][b], dst, 1., delay=COMMAND-5)
        g.connect(choice[a], dst, 1.)
        g.connect(dst, committed[component], 1.)
    return committed


def _residual(g, name, aff, forecast, lesion):
    """Actual minus expected sensory response and the opposite sign."""
    up = g.population(name+".unexpected", TARGETS, Cell(.5))
    down = g.population(name+".omitted", TARGETS, Cell(.5))
    for j, src in enumerate(aff):
        for sign, dst in ((1., up[j]), (-1., down[j])):
            g.connect(src, dst, sign)
            g.connect(forecast[j*BINS+1], dst, 0. if lesion == "no_expectation" else -sign,
                      delay=PERIOD-PREDICT)
    oppose = g.population(name+".disturbance", 2, Cell(.5))
    for k, dst in enumerate(oppose):
        for src in (up[2+k], up[6+k], down[1-k]):
            g.connect(src, dst, 1.)
    return oppose


def _reflex(g, rhythm, aff, motive, votes, lesion):
    """Disclosed innate comparison pathways, disconnected from the intact motor."""
    rest = g.population("direct.hold", 1, Cell(.5))[0]
    close = g.population("direct.flex", 1, Cell(.5))[0]
    open_ = g.population("direct.extend", 1, Cell(.5))[0]
    g.connect(rhythm, close, 1., delay=8)
    g.connect(aff[10], close, -1., delay=9)
    g.connect(aff[10], rest, 1., delay=9)
    for sensor in aff[14:16]:
        g.connect(sensor, rest, -1., delay=9)
        g.connect(sensor, open_, 1., delay=9)
        g.connect(sensor, close, -1., delay=9)
    orientation = relay(g, "direct.rotation", motive, 1)
    force = relay(g, "direct.force", aff[6:8], 10)
    always = relay(g, "direct.pulse", [rhythm], 9)[0]
    for i, (pan, grip) in enumerate(TWITCHES):
        v = votes[i]
        side = 0 if pan == 1 else 1
        enabled = lesion in ("reflex", "squeeze")
        v.append((orientation[side], 37 if pan and enabled else 0))
        v.append((force[side], -45 if pan and lesion == "reflex" else 0))
        v.append(((close, rest, open_)[grip+1], 37 if lesion == "reflex" else 0))
        v.append((always, 37 if grip < 0 and lesion == "squeeze" else 0))


def _vote(g, prefix, aff, forecast, views, motive, desire, votes, lesion, enabled, strong):
    """Anatomical pathways from predicted sensations to both competitions."""
    attainable = g.population(prefix+".attainable", 2, Cell(.5))
    for k, dst in enumerate(attainable):
        for a in range(ACTIONS):
            g.connect(views[a][k][1], dst, 1.)
        desire[k].append((dst, 10 if enabled else 0))
    correction = _residual(g, prefix, aff, forecast, lesion)
    pursue = g.population(prefix+".pursue", 2*BINS*ACTIONS, Cell(1.5))
    counter = g.population(prefix+".counter", 2*BINS*ACTIONS, Cell(1.5))
    # Signals from skin and speed projections have no access to motor ID
    # before selection. They are properties predicted for that alternative.
    feel = g.population(prefix+".tactile", 6*BINS*ACTIONS, Cell(.5))
    rapid = g.population(prefix+".rapid", 2*BINS*ACTIONS, Cell(.5))
    for i, ballot in enumerate(votes):
        a = (i+1) % ACTIONS if lesion == "shuffled" else i
        if lesion == "shift_pan":
            a = (i+3) % ACTIONS
        if lesion == "shift_grip":
            a = 3*(i//3) + (i+1) % 3
        for k in range(2):
            for b in range(BINS):
                c = (a*2+k)*BINS+b
                g.connect(views[a][k][b], pursue[c], 1., delay=4)
                g.connect(motive[k], pursue[c], 1.)
                g.connect(views[a][k][b], counter[c], 1., delay=4)
                g.connect(correction[1-k], counter[c], 1., delay=7)
                g.connect(views[a][2+k][b], rapid[c], 1., delay=4)
                ballot.append((pursue[c], 8 if enabled and lesion != "no_motive" else 0))
                ballot.append((counter[c], 10 if enabled and lesion != "no_error" else 0))
                ballot.append((rapid[c], -2 if enabled else 0))
        tactile = (6, 6, 3, 3, -6, -6) if strong else (3, 3, 2, 2, -4, -4)
        for k, gain in enumerate(tactile):
            for b in range(BINS):
                c = (a*6+k)*BINS+b
                g.connect(views[a][10+k][b], feel[c], 1., delay=4)
                ballot.append((feel[c], gain if enabled and lesion != "no_touch" else 0))


def wire(seed, lesion="intact", *, scheme="tuple"):
    if lesion not in LESIONS or scheme not in SCHEMES:
        raise ValueError(lesion)
    g = Graph()
    rng = np.random.default_rng(seed)
    aff = [g.sensors(f"{k}{i}", 1, threshold=threshold)[0]
           for k, limits in SENSORS for i, threshold in enumerate(limits)]
    birth = g.sensors("birth", 1)[0]
    clock = oscillator(g, "rhythm", birth, PERIOD)
    cues = (_cue(g, "inertial", aff[:2]+aff[16:18], clock),
            _cue(g, "contact", aff[:2]+aff[10:12], clock),
            _cue(g, "compression", [aff[j] for j in (10, 11, 14, 18)], clock),
            relay(g, "common", [clock], 1))
    teachers = relay(g, "outcomes", aff[:TARGETS], 1)
    efferent = g.population("assembly", ACTIONS, Cell(.5))
    rotation = g.population("rotation", 3, Cell(.5))
    grip = g.population("grip", 3, Cell(.5))
    action_sources = (efferent,)*4 + (rotation, grip)
    models = tuple(prospective(g, f"bank{i}", cues[CUES[i]], action_sources[i], teachers[lo:hi], clock,
                 period=PERIOD, context_tick=2, motor_tick=COMMAND, outcome_tick=1, bins=BINS,
                 eta=.25, frozen=lesion == "frozen", drop_credit=lesion == "no_credit")
                 for i, (lo, hi) in enumerate(BANKS))
    views = {"local": [], "shared": [], "split": []}
    for a, (u, v) in enumerate(TWITCHES):
        views["local"].append([model.levels(a, j) for model in models[:3] for j in range(model.targets)])
        views["shared"].append([models[3].levels(a, j) for j in range(TARGETS)])
        views["split"].append([models[i].levels(cmd, j)
                              for i, cmd in ((4, u+1), (1, a), (5, v+1))
                              for j in range(models[i].targets)])
    pathways = {k: _forecast(g, k, efferent, signals) for k, signals in views.items()}
    desire, pulse = _drive(g, "wish", birth, clock, 2, 6, rng)
    extremes = relay(g, "extremes", aff[16:18], 6)
    motive = g.population("desire", 2, Cell(.5))
    retained = relay(g, "retained", motive, PERIOD+6-MOTIVE)
    for k in range(2):
        desire[k].append((retained[k], 25 if lesion != "no_persistence" else 0))
        desire[k].append((extremes[k], -31 if lesion != "no_stretch" else 0))
    votes, command_pulse = _drive(g, "spontaneous", birth, clock, ACTIONS, 10, rng)
    route = "split" if scheme.startswith("split") else "local"
    if lesion == "command_only":
        route = "shared"
    for k, readout in pathways.items():
        enabled = route == k and lesion not in ("no_return", "squeeze", "reflex")
        _vote(g, k, aff[:TARGETS], readout, views[k], motive, desire, votes, lesion,
              enabled, scheme.endswith("_strong"))
    _reflex(g, clock, aff, motive, votes, lesion)
    wish = competition(g, "orientation", desire, pulse)
    win = competition(g, "command", votes, command_pulse)
    for src, dst in zip(wish, motive, strict=True):
        g.connect(src, dst, 1.)
    for src, dst, (u, v) in zip(win, efferent, TWITCHES, strict=True):
        g.connect(src, dst, 1.)
        g.connect(src, rotation[u+1], 1.)
        g.connect(src, grip[v+1], 1.)
    motor = g.population("motor", 4, Cell(.5))
    for src, row in zip(efferent, TWITCHES, strict=True):
        for i, sign in enumerate(row):
            if sign:
                g.connect(src, motor[2*i+int(sign < 0)], 1.)
    ports = {}
    for label, regions in {
        "return": ("attainable", "counter", "pursue", "tactile", "rapid"),
        "motive": ("pursue",), "error": ("counter",), "touch": ("tactile",),
    }.items():
        origins = {i for key in regions for i in g.regions[route+"."+key]}
        ports[label] = tuple((i, p) for dst in ("orientation.compare", "command.compare")
                             for i in g.regions[dst] for p, edge in enumerate(g.inputs[i])
                             if edge.src in origins)
    ports["expectation"] = tuple(
        (dst, p) for key in ("unexpected", "omitted") for dst in g.regions[route+"."+key]
        for p, edge in enumerate(g.inputs[dst]) if edge.src in pathways[route])
    return Anatomy(g, motive, efferent, motor, models, cues, ports, route)


def decode(out, motor):
    signed = out.spikes(motor).sum(0, dtype=np.int32)
    return signed[::2] - signed[1::2]


class Agent:
    def __init__(self, seed, lesion="intact", *, scheme="tuple"):
        self.anatomy = wire(seed, lesion, scheme=scheme)
        self.engine = self.anatomy.graph.compile()
        self.lesion = lesion

    def step(self, reading, *, trace=()):
        x = receptors(reading, self.engine.tick == 0)
        if self.lesion == "no_force":
            x[4:8] = 0.
            x[10:16] = 0.
        if self.lesion == "zero":
            x.fill(0.)
        out = self.engine.run(x[None], PERIOD, trace=trace)
        action = decode(out, self.anatomy.motor)
        if self.lesion == "no_motor":
            action.fill(0)
        return action, out, x
