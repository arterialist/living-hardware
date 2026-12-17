"""Differential checks of every PAULA cell and port on excluded inputs."""
import argparse

import numpy as np

from formal.verify_persistence import verify_graph
from src.mirror import PERIOD, VARIANTS, mirror, receptors


def electrical(seed):
    rng = np.random.default_rng([seed, 481])
    steps = 100*PERIOD
    counts = rng.choice([-128, -73, -72, -1, 0, 72, 73, 175], size=(steps, 2, 2))
    counts[0] = 0
    counts[12] = [[-2048, 2047], [2047, -2048]]
    counts[72:613] = [[100, -73], [72, 100]]
    counts[800:1950] = [[-103, 72], [98, -95]]
    x = np.concatenate([receptors(*row, i == 0) for i, row in enumerate(counts)])
    return x.reshape(-1, PERIOD, x.shape[1])


def verify(name):
    seed = 8259
    animal = mirror(seed, name)
    x = electrical(seed)
    for native in (True, False):
        verify_graph(animal.graph, x, native, (seed, name))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("variant", nargs="?", choices=VARIANTS)
    args = cmd.parse_args()
    for key in VARIANTS if args.variant is None else [args.variant]:
        verify(key)
