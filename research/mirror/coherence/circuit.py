"""One compiled connectome. Only isolated probes use the motor replay ports."""

import numpy as np
from neuron.streams.graph import Cell, Graph

from ..single_arm import DynamicMirrorBrain

LEVELS = (0.05, 0.15, 0.30, 0.50)
FIBRES = 96
SIZES = (2, 4, 8)
RATES = (0.060, 0.005)
CONTACTS = 48


def spindle(velocity):
    # Opponent transduction. Thresholds are inside PAULA, fixed from birth.
    return np.tile(
        np.maximum(0.0, np.repeat(velocity, 2) * [-1.0, 1.0, -1.0, 1.0]), len(LEVELS)
    )


def tissue(graph, motors, tonic, seed, variant="both"):
    rng = np.random.default_rng(seed + 171)
    sense = [graph.sensors(f"velocity_{j}", 4, level) for j, level in enumerate(LEVELS)]
    xyz = rng.random((FIBRES, 3))
    distance = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    fibres = []
    for i in range(FIBRES):
        tau = rng.uniform(2.5, 6.0)
        cell = Cell(0.65, tau=float(tau), refractory=int(rng.integers(2, 5)))
        fibres.append(graph.population(f"collateral_{i}", 1, cell)[0])
    for i, dst in enumerate(fibres):
        preferred = i % 4
        lag = int(rng.integers(0, 13))
        for j in rng.choice(10, 6, replace=False):
            graph.connect(
                int(motors[preferred, j]), dst, 1.6, delay=lag + int(rng.integers(4))
            )
        for j in rng.choice(40, 3, replace=False):
            graph.connect(int(motors.flat[j]), dst, 0.48, delay=int(rng.integers(14)))
        # Local excitatory and inhibitory projections. Spatial coordinates
        # constrain only this collateral circuit, in dimensionless units.
        for j in np.argsort(distance[i])[1:8]:
            weight = -0.60 if j % 5 == 0 else 0.22
            graph.connect(
                fibres[j],
                dst,
                0.0 if variant == "feedforward" else weight,
                delay=round(8 * distance[i, j]),
            )
    groups = np.empty(SIZES, dtype=int)
    ports = []
    for timescale, target, k in np.ndindex(SIZES):
        eta = {"fast": RATES[0], "slow": RATES[1], "frozen": 0.0}.get(
            variant, RATES[timescale]
        )
        cell = Cell(
            0.44 + 0.16 * k,
            tau=3.0 + k * 0.48,
            eta=eta,
            rho=1.25,
            refractory=3,
            gamma=(0.0, 0.4),
        )
        dst = graph.population(f"forecast_{timescale}_{target}_{k}", 1, cell)[0]
        groups[timescale, target, k] = dst
        for j in rng.choice(FIBRES, CONTACTS, replace=False):
            port = graph.connect(fibres[j], dst, 0.0, delay=int(rng.integers(3)))
            ports.append((dst, port))
        graph.connect(tonic, dst, 0.0, release=0.0, mod=(1.0, 0.0))
        for band in sense:
            graph.connect(
                band[target], dst, 0.0, fixed=100.0, release=0.025, mod=(0.0, 0.25)
            )
    return groups, ports


def live(seed):
    base = DynamicMirrorBrain(seed)
    g = base.graph
    start = len(g.cells)
    groups, ports = tissue(g, base._motor_idx, g.regions["tonic"][0], seed)
    return base, g.compile(), start, groups, ports


def isolated(seed, variant):
    g = Graph()
    motor = np.array(g.sensors("recorded", 40)).reshape(4, 10)
    tonic = g.sensors("tonic", 1)[0]
    groups, ports = tissue(g, motor, tonic, seed, variant)
    return g, g.compile(), groups, ports


def drive(motor):
    return np.minimum(motor.reshape(-1, 4, 10).sum(axis=2) / 1.5, 1.0)
