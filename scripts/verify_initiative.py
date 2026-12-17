"""Electrical verification only. No device, simulator or behavioral cohort."""
import argparse

import numpy as np

from formal.verify_persistence import verify_graph
from src.indicator_agent import RECEPTORS
from src.initiative import VARIANTS, initiative


def electrical(seed):
    """Extreme and irregular synthetic electrode values in the sensory domain."""
    x = np.zeros((1152, RECEPTORS), dtype=np.float32)
    x[0, -1] = 1
    x[23:52, :-1] = 125.
    x[300:364, 8:12:2] = 99.
    levels = np.array([4.125]*4+[25.125]*4+[9.875]*4+[2.])
    rng = np.random.Generator(np.random.PCG64([seed, 405]))
    x[513:, :-1] = (rng.random((639, RECEPTORS-1)) < .07)*levels
    x[513:, 8:12] = (rng.random((639, 4)) < .5)*levels[8:12]
    x[890:913, :-1] = levels-.125
    return x.reshape(-1, 24, RECEPTORS)


def main(controls):
    jobs = [(9372, "intact"), (9813, "intact")]
    if controls:
        jobs.extend((9372 if i % 2 else 9813, v) for i, v in enumerate(VARIANTS[1:]))
    for seed, case in jobs:
        brain = initiative(seed, case)
        for native in (True, False):
            verify_graph(brain.graph, electrical(seed), native, (seed, case))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    main(parser.parse_args().controls)
