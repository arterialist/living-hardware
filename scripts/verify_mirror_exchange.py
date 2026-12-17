"""Electrical controls only. Reproduce a falling edge from a fixed birth pulse."""
import argparse
from copy import deepcopy

import numpy as np

from formal.verify_persistence import verify_graph
from neuron.streams.graph import Cell
from scripts.mirror_exchange import instrument, taps, unaltered
from scripts.verify_mirror_paths import CASES
from src.indicator_body import check
from src.initiative_audit import equal, onset
from src.mirror import PERIOD, mirror
from src.mirror_audit import ports


def suppress(inst, p):
    """One prewired suppression instead of a terminal cut, for reference testing."""
    g = deepcopy(inst.p.graph)
    delay = p+1
    src = g.regions["birth"].start
    while delay > 60:
        dst = g.population(f"electrode.{delay}", 1, Cell(.5))[0]
        g.connect(src, dst, 1., delay=59)
        src = dst
        delay -= 60
    g.connect(src, inst.contact[0], -1., delay=delay-1)
    g.validate()
    return g


def check_fixture(which, exchange, reference=False):
    seed, key, inputs, p, expected = CASES[which]
    x = np.zeros((2880, 9), np.float32)
    x[0, 8] = 1.
    for t, a, b in inputs:
        x[t, [a, b]] = 12.5
    x[p, 7 if exchange else 3] = 12.5
    graph = mirror(seed, key+"_only")
    y = graph.graph.compile().run(x, trace=ports(graph))
    inst = instrument(graph)
    raw = unaltered(inst, x, y)
    clone = inst.p.graph.compile()
    equal(clone.run(x[:p+1]).packed, raw.packed[:p+1], "wrong electrical prefix")
    altered = clone.cut_branch([inst.contact]).run(x[p+1:], trace=taps(inst))
    sham = clone.run(x[p+1:], trace=taps(inst))
    equal(sham.packed, raw.packed[p+1:], "branch mutation")
    equal(sham.trace, raw.trace[p+1:], "changed carry")
    equal(np.flatnonzero(altered.spikes([inst.dropped])), [1], "multiple swaps")
    orig = len(graph.graph.cells)
    g = suppress(inst, p)
    rt = g.compile().run(x, trace=taps(inst))
    keep = [i for i in range(len(inst.p.graph.cells)) if i != inst.contact[0]]
    equal(rt.spikes(keep)[p+1:], altered.spikes(keep), "terminal and pulse interventions")
    equal(rt.trace[p+1:, :len(ports(graph))], altered.trace[:, :len(ports(graph))],
          "graded pulse control")
    equal(y.spikes()[:, :orig][:p+1, inst.selected], rt.spikes()[:p+1, inst.selected],
          "precursor mismatch")
    # Compare the entire output prefix and causal chain, including
    # proposals lost during refractoriness before the accepted action.
    changed = []
    for cells in (graph.match, graph.support, graph.proposal, graph.accepted, graph.bout):
        first = np.flatnonzero((y.spikes(cells) != rt.spikes(cells)).any(1))
        changed.append(int(first[0]) if len(first) else -1)
    times = ((2454, 2455, 2460, 2623, 2624), (2382, 2383, 2385, 2650, 2651))
    equal(changed, times[which], "unexpected first divergence")
    for mode, output in enumerate((y, rt)):
        t, action = expected[mode ^ exchange]
        z = output.spikes(graph.bout)
        check(onset(z)[t, action], "missing counterfactual direction")
    if reference:
        for name, model in (("direct", inst.p.graph), ("cross", g)):
            for native in (True, False):
                verify_graph(model, x.reshape(-1, PERIOD, 9), native, (name, seed, exchange))
    return p


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=int, choices=(0, 1))
    cli.add_argument("--exchange", action="store_true")
    args = cli.parse_args()
    check_fixture(args.case, args.exchange, True)
