"""Differential verification on fixed, excluded electrode histories.

Use the original Python reference, the original NetworkCore and the
single-stream executable. Check every tick and allocated dynamical state.
"""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.indicator_agent import Arm, SAMPLE, STEPS, SCALE, RECEPTORS, TEACH
from src.indicator_body import check


def tapes():
    """Deliberately impossible conflicts intermixed with legitimate activations."""
    for k in range(10):
        a = np.zeros((STEPS, RECEPTORS), dtype=np.float32)
        if k == 0:
            a[0, -1] = 1.
        a[:, k % 4] = 80*SCALE
        a[:, 6] = 800*SCALE
        a[:, 8 if k < 5 else 10] = 150*SCALE
        a[:, 12] = 20*SCALE
        if k == 7:
            a[:, 4] = 220*SCALE
            a[:, 9] = 90*SCALE
        if k == 8:
            a[SAMPLE-5:SAMPLE+1, 12] = 15*SCALE
        if k == 9:
            a[:] = 0.
        yield a


def observe(ref, graph):
    e = ref.network._rust_engine
    if e is None:
        ns = list(ref.network.network.neurons.values())
        state = [(n.S, n.O, n.t_last_fire, n.F_avg, n.r, n.t_ref, *n.M_vector, n.b) for n in ns]
        weights = [n.postsynaptic_points[j].u_i.info for n, row in zip(ns, graph.inputs)
                   for j in range(max(1, len(row)))]
    else:
        state = [(e.get_s(i), e.get_o(i), e.get_t_last_fire(i), e.get_f_avg(i),
                  e.get_r(i), e.get_t_ref(i), *e.get_m_vec(i), e.get_b(i))
                 for i in range(len(graph.cells))]
        weights = [e.get_ui_info(i, j) for i, row in enumerate(graph.inputs)
                   for j in range(max(1, len(row)))]
    return np.asarray(state), np.asarray(weights)


def verify(native):
    start = perf_counter()
    brain = Arm(967)
    g = brain.anatomy.graph
    ref = g.reference(native=native)
    ports = [(i, p) for i, row in enumerate(g.inputs) for p in range(max(1, len(row)))]
    soma = [k for k, (_, p) in enumerate(ports) if p == 0]
    active = [(k, g.inputs[i][p]) for k, (i, p) in enumerate(ports) if g.inputs[i]]
    src = [edge.src for _, edge in active]
    release = np.array([edge.release for _, edge in active])
    fixed = np.array([edge.fixed for _, edge in active])
    idx = [k for k, _ in active]
    adr = np.array([i for i, _ in ports])
    delay = np.array([g.inputs[i][p].delay if g.inputs[i] else 0 for i, p in ports])
    eta = np.array([c.eta for c in g.cells])
    previous = np.zeros(len(g.cells))
    weights = np.array([g.inputs[i][p].weight if g.inputs[i] else 1. for i, p in ports])
    pending = np.zeros((64, len(g.cells)))
    tick = 0
    discrepancy = 0.
    for k, x in enumerate(tapes()):
        # Limit the live trace to a few MB, spanning all axonal boundaries.
        for data in np.array_split(x, 9):
            packet = brain.engine.run(data, trace=ports)
            outputs = packet.spikes()
            for frame, actual, logged in zip(data, outputs, packet.trace, strict=True):
                expected = ref.step(frame)
                state, after = observe(ref, g)
                values = logged[soma, :8]
                # Deterministic references and this graph share binary64 state.
                if not np.array_equal(actual, expected):
                    raise ValueError(("output", tick, np.flatnonzero(actual != expected)))
                np.testing.assert_array_equal(state[:, 4], state[:, 8])
                np.testing.assert_array_equal(logged[:, 8], after)
                np.testing.assert_array_equal(values[:, 1:3], state[:, 1:3])
                check(np.isfinite(logged).all(), "nonfinite trace")
                discrepancy = max(discrepancy, float(np.abs(values-state[:, :8]).max()))
                if discrepancy > 1e-11:
                    raise ValueError(("state", tick, np.unravel_index(
                        np.argmax(np.abs(values-state[:, :8])), values.shape), discrepancy))
                # Derive every arriving release, pre-update potential and soma
                # current from the previous reference spike vector and ports.
                info = np.zeros(len(ports))
                info[idx] = previous[src]*release
                info[:RECEPTORS] = frame
                potential = info*weights
                potential[idx] += info[idx]*fixed
                np.testing.assert_array_equal(logged[:, 9], info)
                np.testing.assert_array_equal(logged[:, 10], potential)
                np.add.at(pending, ((delay+tick) % 64, adr), potential)
                np.testing.assert_array_equal(logged[soma, 11], pending[tick % 64])
                pending[tick % 64] = 0.
                if tick % STEPS != TEACH:
                    np.testing.assert_array_equal(weights, after)
                else:
                    delta = after-weights
                    check((delta[eta[adr] == 0] == 0.).all(), "nonplastic change")
                previous, weights = expected, after
                tick += 1
    check(tick == 1800 and tick == brain.engine.tick, "timing coverage")
    print(dict(native=native, ticks=tick, cells=len(g.cells), ports=len(ports),
               peak_error=discrepancy, elapsed=perf_counter()-start), flush=True)


if __name__ == "__main__":
    verify(True)
    verify(False)
