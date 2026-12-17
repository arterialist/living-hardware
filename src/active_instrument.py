"""Fixed boundary between A4 and its MuJoCo instrument. No hardware path."""
from dataclasses import dataclass

from .controllable_body import Armature, filtered_model
from .indicator_agent import receptors
from .indicator_body import MOTOR, WIRE, Setup


@dataclass(frozen=True)
class Wiring:
    motor: tuple = MOTOR
    coils: tuple = WIRE
    keys: tuple = WIRE
    dials: tuple = WIRE

    def body(self, setup=Setup()):
        return Armature(filtered_model(setup), self.motor, self.coils)

    def currents(self, measurement, birth):
        return receptors(measurement[None], keys=self.keys, dials=self.dials, birth=birth)


class Animal:
    """One receptor row in, one spike per motor electrode out, once every 2 ms."""

    def __init__(self, circuit, wiring):
        self.brain = circuit.graph.compile()
        self.electrodes = circuit.motor
        self.wiring = wiring

    def tick(self, measurement):
        x = self.wiring.currents(measurement, self.brain.tick == 0)
        activity = self.brain.run(x)
        return activity.spikes(self.electrodes)[0], x[0], activity.packed[0]
