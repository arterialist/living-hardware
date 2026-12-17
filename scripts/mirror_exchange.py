"""A6b • exchange one pair of reliability receipts in an isolated PAULA copy.

The live animal never contains these extra cells. A tap on a copy can suppress
future axonal deliveries. An endogenous falling edge turns the suppression
into exactly one exchange, leaving later receipt assignments untouched.
"""
from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np

from neuron.streams.graph import Cell
from scripts.mirror_effect import bit_equal
from src.indicator_body import check
from src.initiative_audit import equal
from src.mirror import Mirror, PERIOD
from src.mirror_audit import ports


@dataclass(frozen=True)
class Instrument:
    p: Mirror
    selected: tuple
    delayed: tuple
    contact: tuple
    dropped: int
    control: int
    crossed: range
    output: range


def instrument(original):
    """Construct the entire probe before instantiating a PAULA clock."""
    p = deepcopy(original)
    g, n = p.graph, len(p.graph.cells)
    delayed = (*g.regions["reliability.address"], *g.regions["reliability.teacher"],
               *p.estimates, *p.reliability)
    selected = tuple(i for i in range(n) if i not in delayed)

    # The cut lands at P+1. At P+2 the previous conduction event has
    # arrived but the current one is absent. At P+3 the through signal
    # is suppressed exactly once. Birth has no previous event.
    own = g.population("isolate.sample", 1, Cell(.5))[0]
    contact = (own, g.connect(p.pulse, own, 1.))
    dropped = g.population("isolate.drop", 1, Cell(.5))[0]
    g.connect(own, dropped, 1., delay=PERIOD)
    g.connect(own, dropped, -1.)
    control = g.population("isolate.direct", 1, Cell(.5))[0]
    g.connect(p.pulse, control, 1., delay=2)
    g.connect(dropped, control, -1.)

    # Swap the pair of eligibility bits AND the pair of valence bits.
    # A single positive instructor cannot be substituted for an address.
    fixed = g.population("isolate.own", 4, Cell(1.5))
    crossed = g.population("isolate.other", 4, Cell(.5))
    output = g.population("isolate.report", 4, Cell(.5))
    origins = (*p.admit, *p.positive)
    for j, src in enumerate(origins):
        g.connect(src, fixed[j], 1.)
        g.connect(control, fixed[j], 1.)
        g.connect(origins[j ^ 1], crossed[j], 1.)
        g.connect(control, crossed[j], -1.)
        g.connect(fixed[j], output[j], 1.)
        g.connect(crossed[j], output[j], 1.)

    # Move only the reliability computation back two ticks. Shorten its
    # outgoing axons' dendritic delays by two ticks to meet the same Q+5.
    routed = dict(zip(origins, output, strict=True))
    birth = g.regions["birth"].start
    count = 0
    for dst in delayed:
        for slot, edge in enumerate(g.inputs[dst]):
            if edge.src in routed:
                g.inputs[dst][slot] = replace(edge, src=routed[edge.src])
                count += 1
            elif dst in p.reliability and edge.src in (birth, p.pulse):
                g.inputs[dst][slot] = replace(edge, delay=edge.delay+2)
    check(count == 22, "incomplete address or writer rephasing")
    for dst, slot in p.trust_ports:
        edge = g.inputs[dst][slot]
        check(edge.src in p.reliability and edge.delay == 21, "unexpected trust input")
        g.inputs[dst][slot] = replace(edge, delay=edge.delay-2)
    g.validate()
    return Instrument(p, selected, delayed, contact, dropped, control, crossed, output)


def taps(inst):
    return (*ports(inst.p), inst.contact, (inst.dropped, 0), (inst.control, 1),
            *((k, 0) for k in inst.crossed), *((k, 1) for k in inst.output))


def unaltered(inst, x, original):
    """Prove measured equivalence on the *entire* actual transcript before cutting."""
    p, taps_ex = inst.p, taps(inst)
    probe = p.graph.compile().run(x, trace=taps_ex)
    a, b = original.spikes(), probe.spikes()
    shifted = list(inst.delayed)
    for ids in np.array_split(inst.selected, 16):
        equal(a[:, ids], b[:, ids], "changed uncut reference spikes")
    check(not b[:2, shifted].any(), "premature report")
    equal(a[:-2, shifted], b[2:, shifted], "wrong readout phase")
    equal(b[2:, inst.output], a[:-2, (*p.admit, *p.positive)], "wrong receipt")
    check(not b[:, inst.dropped].any() and not b[:, inst.crossed].any(), "uninvited exchange")
    equal(b[2:, inst.control], np.arange(len(b)-2) % PERIOD == 2, "gate phase")
    for j, (cell, slot) in enumerate(ports(p)):
        if cell in shifted:
            m, ref = probe.trace[2:, j], original.trace[:-2, j]
            equal(m[:, 2], np.where(ref[:, 2] >= 0, ref[:, 2]+2, ref[:, 2]),
                  "lost reliability firing")
            equal(m[:, :2], ref[:, :2], "pre-read state")
            equal(m[:, 3:], ref[:, 3:], "shifted continuous state")
        elif (cell, slot) in p.trust_ports:
            # The synapse is reached two ticks later. Its somatic current
            # must still arrive at the same instant.
            equal(probe.trace[:, j, :9], original.trace[:, j, :9], "shifted match")
            equal(probe.trace[2:, j, 9:11], original.trace[:-2, j, 9:11], "shifted delivery")
            equal(probe.trace[:, j, 11], original.trace[:, j, 11], "wrong soma current")
        else:
            bit_equal(probe.trace[:, j], original.trace[:, j], "changed baseline")
    return probe
