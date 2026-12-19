"""Generic PAULA population. This module never imports a plant, cable or observation."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from neuron.streams.graph import Cell, Graph

LINES = 96
CELLS = 384
LOCAL = 24
DISTANT = 8
INPUTS = 6


@dataclass(frozen=True)
class Population:
    graph: Graph
    coordinates: np.ndarray
    cells: np.ndarray
    afferents: np.ndarray
    efferents: np.ndarray
    inhibitory: np.ndarray
    sensory_ports: tuple[tuple[int, int], ...]
    lateral_ports: tuple[tuple[int, int], ...]
    samples: tuple[tuple[int, int], ...]

    # Optional additions are excluded from spec fields since all contact
    # addresses and conductances are already in the ordered graph.
    self_excitation: tuple[tuple[int, int], ...] = ()
    adaptation: tuple[tuple[int, int], ...] = ()
    balance: tuple[tuple[int, int], ...] = ()

    def spec(self) -> bytes:
        """Canonical ordered cell, receptor, contact and selected terminal IDs."""
        data = {
            "cells": [asdict(c) for c in self.graph.cells],
            "incoming": [[asdict(p) for p in row] for row in self.graph.inputs],
            "regions": {k: [v.start, v.stop] for k, v in self.graph.regions.items()},
            "receptors": list(self.graph.receptors),
            "coordinates": self.coordinates.tolist(),
            "efferents": self.efferents.tolist(),
            "inhibitory": self.inhibitory.tolist(),
            "samples": self.samples,
            "sensory_ports": self.sensory_ports,
            "lateral_ports": self.lateral_ports,
        }
        return json.dumps(
            data, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode()

    def fingerprint(self) -> str:
        return hashlib.sha256(self.spec()).hexdigest()


def develop(seed: int, *, bursts: bool = False, balanced: bool = False) -> Population:
    """A fixed connector capacity, with no body description or port assignment."""
    if balanced:
        bursts = True
    rng = np.random.default_rng(seed)
    g = Graph()
    tonic = g.sensors("tonic", 1)[0]
    afferents = np.array(g.sensors("afferents", LINES))
    xyz = rng.random((CELLS, 3))
    distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    inhibitory = np.zeros(CELLS, dtype=bool)
    inhibitory[rng.choice(CELLS, CELLS // 5, replace=False)] = True
    cells = []
    for i in range(CELLS):
        cell = Cell(
            float(rng.uniform(0.85, 1.15)),
            tau=float(rng.uniform(4.0, 14.0)),
            refractory=int(rng.integers(3, 8)),
            gamma=(0.995 if bursts else 0.972, 0.9999 if balanced else 0.0),
            teaching_drop=180.0 if balanced else 0.0,
            threshold_rise=0.85,
        )
        cells.append(g.population(f"unit_{i}", 1, cell)[0])
    cells = np.array(cells)
    efferents = rng.choice(cells[~inhibitory], LINES, replace=False)
    external, lateral, samples = [], [], []
    excitation, adaptation, balance = [], [], []
    for idx, target in enumerate(cells):
        dst = int(target)
        # Always consume the same draw to preserve paired wiring.
        scattered = float(rng.uniform(1.10, 1.35))
        spec = g.cells[dst]
        g.connect(tonic, dst, spec.threshold + 0.16 if bursts else scattered)
        self_port = g.connect(
            dst, dst, 0.0, release=0.0, mod=(10.0 if bursts else 3.2, 0.0)
        )
        adaptation.append((dst, self_port))
        if idx < 12:
            samples.append((dst, self_port))
        ordered = np.argsort(distance[idx])
        neighbors = ordered[1 : LOCAL + 1]
        remote = rng.choice(ordered[LOCAL + 1 :], DISTANT, replace=False)
        for n, j in enumerate(np.r_[neighbors, remote]):
            lag = round(float(distance[idx, j]) * 9)
            syn = g.connect(
                int(cells[j]), dst, -0.92 if inhibitory[j] else 0.23, delay=lag
            )
            lateral.append((dst, syn))
            if idx < 4 and n == 0:
                samples.append((dst, syn))
        for n, src in enumerate(rng.choice(afferents, INPUTS, replace=False)):
            syn = g.connect(
                int(src),
                dst,
                float(rng.choice([-0.055, 0.055])),
                delay=int(rng.integers(4)),
            )
            external.append((dst, syn))
            if idx < 4 and n == 0:
                samples.append((dst, syn))
        if bursts and not inhibitory[idx]:
            contact = g.connect(dst, dst, 1.14 * spec.tau, delay=2)
            excitation.append((dst, contact))
            if len(excitation) <= 4:
                samples.append((dst, contact))
        if balanced:
            for source, amount in ((tonic, 0.04), (dst, -1.0)):
                port = g.connect(source, dst, 0.0, release=0.0, mod=(0.0, amount))
                balance.append((dst, port))
    g.validate()
    return Population(
        g,
        xyz,
        cells,
        afferents,
        efferents,
        cells[inhibitory],
        tuple(external),
        tuple(lateral),
        tuple(samples),
        tuple(excitation),
        tuple(adaptation),
        tuple(balance),
    )
