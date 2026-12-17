"""Offline dependency check for the A6 mirror brain. Never applied during a life."""
from dataclasses import replace

import numpy as np

from neuron.streams.graph import Graph
from src.indicator_body import check
from src.mirror import ASSERT, BINS, mirror


def reach(start, edges):
    seen = set(start)
    active = list(start)
    while active:
        for j in edges[active.pop()]:
            if j not in seen:
                seen.add(j)
                active.append(j)
    return seen


def inspect(p):
    """Conservative reachability uses *all* potential synapses, even zero weights."""
    g = p.graph
    g.validate()
    cells = set(range(len(g.cells)))
    parents = [{edge.src for edge in links} for links in g.inputs]
    children = [set() for _ in cells]
    for i, links in enumerate(g.inputs):
        for s in links:
            if s.release and (s.weight or any(s.mod) or s.fixed or g.cells[i].eta):
                children[s.src].add(i)
    undirected = [neighbors.copy() for neighbors in children]
    for i, outputs in enumerate(children):
        for j in outputs:
            undirected[j].add(i)
    check(reach(p.motor, undirected) == cells, "disconnected population")
    for sensor in p.sensors:
        check(set(p.motor) <= reach([sensor], children), "isolated input")
    for i in (*p.motor, p.pause):
        check(set(p.motor) <= reach([i], children), "isolated motor")
    retained = reach(p.motor, parents)
    peripheral = set()
    for group in (p.estimates, p.reliability, p.evidence, p.forecasts):
        peripheral.update(cell for slot, cell in enumerate(group) if slot % BINS != ASSERT)
    check(cells-retained == peripheral, "different forecast dependency")
    return tuple(sorted(retained))


def projected(p):
    """Restrict a *copy* to the ancestors, preserving complete incoming lists and order."""
    keep = inspect(p)
    original = p.graph
    result = Graph()
    compact = {k: i for i, k in enumerate(keep)}
    for name, group in original.regions.items():
        ids = [i for i in group if i in compact]
        if not ids:
            continue
        created = result.population(name, len(ids), original.cells[ids[0]])
        check(list(created) == [compact[i] for i in ids] and
              all(result.cells[compact[i]] == original.cells[i] for i in ids), "wrong cell slot")
    result.receptors = [compact[i] for i in original.receptors]
    result.inputs = [[replace(s, src=compact[s.src]) for s in original.inputs[i]] for i in keep]
    result.validate()
    return result, keep


def compare(p, currents, packed):
    reduced, ids = projected(p)
    reference = np.unpackbits(packed, bitorder="little", axis=1, count=len(p.graph.cells))
    replay = reduced.compile().run(currents)
    check(np.array_equal(replay.spikes(), reference[:, ids]), "changed ancestral spikes")
    return len(currents)*len(ids)


if __name__ == "__main__":
    for variant in ("intact", "first_only", "second_only"):
        example = mirror(11, variant)
        small, _ = projected(example)
        print(variant, len(example.graph.cells), sum(map(len, example.graph.inputs)),
              len(small.cells), sum(map(len, small.inputs)))
