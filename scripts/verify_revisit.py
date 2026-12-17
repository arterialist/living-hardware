"""A5 full electrical differential checks on excluded afferent fixtures."""
import argparse

import numpy as np

from formal.verify_persistence import verify_graph
from scripts.verify_initiative import electrical
from src.revisit import VARIANTS, revisit


def independent(n=2304):
    """Periodic afferents, with zero dependence on any recorded movement."""
    x = np.zeros((n, 14), np.float32)
    x[0, -1] = 1
    x[31::128, 12] = 10
    phase = np.arange(n)[:, None] // np.array([47, 119, 269, 7])
    x[:, 8:12] = 12*((phase+[0, 1, 1, 0]) % 2)
    return x


def main(controls=False):
    jobs = [(9372, "intact"), (9813, "intact")]
    if controls:
        jobs.extend((9372 if i % 2 else 9813, name) for i, name in enumerate(VARIANTS[1:]))
    for seed, name in jobs:
        circuit = revisit(seed, name)
        for native in (True, False):
            verify_graph(circuit.graph, electrical(seed), native, (seed, name))
    if controls:
        for native in (True, False):
            verify_graph(revisit(9432).graph, independent().reshape(-1, 24, 14),
                         native, (9432, "recovery"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    main(parser.parse_args().controls)
