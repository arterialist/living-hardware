"""Self-initiated sensorimotor learning in one PAULA connectome.

Only measured signed encoder changes and a single birth pulse enter the
graph. Only antagonistic efferent spikes leave it. There is no task target,
action-to-sensor wiring map or reward. See SOMATIC_STUDY.md for the assay.
"""
from dataclasses import dataclass

import numpy as np

from neuron.streams.competition import competition, exploratory_drive, oscillator, relay
from neuron.streams.graph import Cell, Graph
from neuron.streams.reafference import Reafference, reafference

JOINTS = 6
SENSES = 2 * JOINTS
ACTIONS = SENSES + 1  # include a quiet alternative
TICKS = 16
BINS = 8
MOTOR_TICK = 7
MOTIVE_TICK = 4
FORECAST_TICK = MOTOR_TICK + 3
LESIONS = ("intact", "frozen", "no_echo", "no_retention", "no_return",
           "shuffled_return", "no_afferent_bias", "no_motor", "zero")


@dataclass(frozen=True)
class Anatomy:
    graph: Graph
    motive: range
    motor: range
    model: Reafference
    return_ports: tuple[tuple[int, int], ...]


def wire(seed: int, lesion="intact") -> Anatomy:
    """Build once before birth. Every condition has the same cell layout."""
    if lesion not in LESIONS:
        raise ValueError(lesion)
    rng = np.random.default_rng(seed)
    g = Graph()
    aff = g.sensors("spindle", SENSES, threshold=7.5)
    birth = g.sensors("birth", 1)[0]
    rhythm = oscillator(g, "rhythm", birth, TICKS)
    early = relay(g, "early", [rhythm], 1)[0]
    late = relay(g, "late", [rhythm], 4)[0]
    # Competing anticipations of sensations. A recent sensation reduces
    # its own drive. No actuator is addressed by these projections.
    want = exploratory_drive(g, "somatic", birth, rhythm, TICKS, SENSES, rng)
    recent = relay(g, "recent", aff, 2)
    for a, previous in zip(want, recent, strict=True):
        a.append((previous, 0 if lesion == "no_afferent_bias" else -12))
    motive = competition(g, "motive", want, early)
    # Independent exploratory drive for motor alternatives. Delay it to
    # coincide with input from the anticipatory pathway at neural tick 5.
    twitch = exploratory_drive(g, "motor", birth, rhythm, TICKS, ACTIONS, rng)
    drive = relay(g, "twitch", g.regions["motor.drive"], 3)
    votes = [[(drive[i - g.regions["motor.drive"].start], w) for i, w in row] for row in twitch]
    match = g.population("concordance", ACTIONS*SENSES*BINS, Cell(1.5))
    for a, ballot in enumerate(votes):
        read = (a+1) % ACTIONS if lesion == "shuffled_return" else a
        for cell in match[read*SENSES*BINS:(read+1)*SENSES*BINS]:
            ballot.append((cell, 0 if lesion == "no_return" else 6))
    # At most one anticipation can be active. Hence the 96 concordance
    # sources of any action contribute at most 8 simultaneous unit spikes.
    motor = competition(g, "command", votes, late)
    model = reafference(g, "body", motor, aff, period=TICKS, motor_tick=MOTOR_TICK,
                        recall_tick=MOTIVE_TICK, bins=BINS, frozen=lesion == "frozen",
                        no_retention=lesion == "no_retention", drop_echo=lesion == "no_echo")
    for i, cell in enumerate(match):
        g.connect(motive[(i//BINS) % SENSES], cell, 1.)
        g.connect(model.memory[i], cell, 1.)
    ports = tuple((dst, p) for dst in g.regions["command.compare"]
                  for p, edge in enumerate(g.inputs[dst]) if edge.src in match)
    return Anatomy(g, motive, motor, model, ports)


def afferents(delta):
    """Positive and negative parts of the six signed sensor increments."""
    change = np.asarray(delta, dtype=np.float64)
    if change.shape != (JOINTS,) or not np.isfinite(change).all():
        raise ValueError("invalid encoder increments")
    return np.maximum(0, np.stack((change, -change), axis=1)).reshape(-1)


def decode(activity, motor):
    """Only the signed difference of agonist and antagonist spikes drives motion."""
    excitation = activity.spikes(motor).sum(axis=0, dtype=np.int32)[:SENSES]
    return excitation[::2] - excitation[1::2]


class Agent:
    def __init__(self, seed, lesion="intact"):
        self.anatomy = wire(seed, lesion)
        self.engine = self.anatomy.graph.compile()
        self.lesion = lesion

    def step(self, encoder_change, *, trace=()):
        x = np.zeros((1, SENSES+1), np.float32)
        x[0, :SENSES] = afferents(encoder_change)
        x[0, -1] = self.engine.tick == 0
        if self.lesion == "zero":
            # No pacemakers or other drive can initiate in this silent control.
            x.fill(0.)
        result = self.engine.run(x, TICKS, trace=trace)
        cmd = decode(result, self.anatomy.motor)
        if self.lesion == "no_motor":
            cmd.fill(0)
        return cmd, result, x[0]
