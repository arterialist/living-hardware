"""Measurements on finished A6 records. No action channel."""
from dataclasses import asdict
from hashlib import sha256

import numpy as np

from neuron.streams.graph import TRACE
from scripts.mirror_effect import bit_equal
from src.indicator_body import check
from src.initiative_audit import equal, shift
from src.mirror import BINS, INPUTS
from src.mirror_audit import audit, ports


def anatomy(p):
    g = p.graph
    return dict(variant=p.variant, phases=p.phases, goals=p.initial, trace=TRACE,
                measured=ports(p), populations={k: list(v) for k, v in g.regions.items()},
                receptors=g.receptors, motors=list(p.motor), pause=p.pause,
                cells=[asdict(cell) for cell in g.cells],
                inputs=[[asdict(c) for c in row] for row in g.inputs])


def measured(p, z):
    """Reproduce all electrical impulses and verify all fields at sentinel ports."""
    replay = p.graph.compile().run(z.currents, trace=ports(p))
    bit_equal(z.packed, replay.packed, "electrical recurrence")
    sig = audit(p, z.currents, replay.packed, replay.trace)
    return sig, replay


def plastic_ports(p):
    return tuple((i, j) for i in (*p.evidence, *p.estimates) for j in (0, 1))


def ledger(p, x, replay):
    """Two local inputs × eight thresholds × 42 plastic population estimates.

    Recover every weight immediately after every address delivery, at birth
    and on the final row. All instructor contacts must remain at unity.
    """
    g = p.graph
    paid = [*p.evidence[::BINS], *p.estimates[::BINS]]
    eta = np.array([g.cells[i].eta for i in paid])
    weight = np.array([g.inputs[i][0].weight for i in paid])
    check(len(weight) == 42 and (weight == .5*(1-eta)).all(), "initial efficacy")
    addresses = shift(replay.spikes([g.inputs[i][0].src for i in paid])).astype(bool)
    teaching = shift(replay.spikes([g.inputs[i][1].src for i in paid])).astype(bool)
    times = np.flatnonzero(addresses.any(1))
    check(not np.any(addresses[:, :-2].sum(1) % INPUTS), "partial motor address")
    ticks = np.unique(np.r_[0, times, len(x)-1])
    values = np.empty((len(ticks), len(paid)))
    taps = plastic_ports(p)
    brain = g.compile()
    cursor = 0
    h = sha256()
    for j, t in enumerate(ticks):
        if cursor < t:
            skip = brain.run(x[cursor:t])
            bit_equal(skip.packed, replay.packed[cursor:t], "skipped tick history")
        sample = brain.run(x[t:t+1], trace=taps)
        bit_equal(sample.packed, replay.packed[t:t+1], "sampled tick history")
        h.update(sample.trace.tobytes())
        trace = sample.trace.reshape(-1, BINS, 2, len(TRACE))
        check(np.isfinite(trace).all(), "nonfinite payment")
        active, target = addresses[t], teaching[t]
        a = np.broadcast_to(active[:, None], trace[:, :, 0, 9].shape)
        y = np.broadcast_to(target[:, None], a.shape)
        equal(trace[:, :, 0, 9], a, "address release")
        equal(trace[:, :, 1, 9], y, "local teacher release")
        equal(trace[:, :, 0, 10], a*weight[:, None], "electrical address")
        equal(trace[:, :, 1, 10], y, "electrical teacher")
        equal(trace[:, :, 0, 6], a, "delivered address modulator")
        equal(trace[:, :, 0, 7], y*(2-eta[:, None]), "delivered instructor")
        weight += eta*active*((2-eta)*target-weight)
        equal(trace[:, :, 0, 8], np.broadcast_to(weight[:, None], a.shape), "weight drift")
        check((trace[:, :, 1, 8] == 1.).all(), "changed instructor")
        values[j] = weight
        cursor = t+1
    return dict(payment_at=ticks, efficacy=values, gains=eta, releases=addresses[ticks],
                teachers=teaching[ticks], paid_digest=np.frombuffer(h.digest(), np.uint8))


def prefix(p, z, replay, i):
    """A changed suffix cannot influence a past neuron or synapse."""
    other = z.currents.copy()
    other[i:, :8] = 12*(other[i:, :8] < 9.0625)
    changed = p.graph.compile().run(other, trace=ports(p))
    bit_equal(replay.packed[:i], changed.packed[:i], "future spike")
    bit_equal(replay.trace[:i], changed.trace[:i], "future delivery")
    check(np.any(replay.packed[i:] != changed.packed[i:]), "inert suffix")


def decisions(archive):
    """Compare actual read thresholds with rational arithmetic on this history."""
    w = archive["efficacy"]
    ticks = archive["payment_at"]
    since = np.full(w.shape[1], -10)
    a, b = [1]*w.shape[1], [2]*w.shape[1]
    discrepancy = []
    margin = np.full(2, np.inf)
    tests = np.zeros(2, int)
    for i, t in enumerate(ticks):
        for k in np.flatnonzero(archive["releases"][i]):
            if since[k]+1 == t:
                continue
            since[k] = t
            bank = int(k >= 40)
            y = int(archive["teachers"][i, k])
            u, v = {0.: (1, 1), .25: (9, 16), .125: (49, 64)}[archive["gains"][k]]
            a[k], b[k] = u*a[k]+(v-u)*b[k]*y, v*b[k]
            read = w[i, k]
            for num in range(1, 16, 2):
                diff = 16*a[k]-num*b[k]
                tests[bank] += 1
                margin[bank] = min(margin[bank], abs(diff)/(16*b[k]))
                if (read >= num/16) != (diff >= 0):
                    discrepancy.append((t, k, num))
    return dict(decision_errors=np.asarray(discrepancy, int).reshape(-1, 3),
                decision_margin=np.where(tests, margin, -1.), decision_checks=tests)


CUTS = ("sham", "A", "B", "both", "return", "late")
ACUTE = ("query", "intervention", "start", "choice", "first_support", "first_proposal",
         "first_command", "support_mask", "proposals", "eligible_rows")


def _difference(a, b, t):
    changed = np.flatnonzero(np.any(a != b, axis=1))
    return -1 if not len(changed) else t+int(changed[0])


def retrieval(p, z, signals, replay):
    """One isolated branch per available query and intervention.

    Expose through Q+32 to retain the last start of this query. Later responses
    are not inferred. Commands in this query cannot involve the next report.
    """
    check(p.variant in ("intact", "first_only", "second_only"), "unsupported acute condition")
    source = p.graph.compile()
    taps = ports(p)
    stable = (*p.preference, *p.sensors, *p.reliability, *p.forecasts)
    cuts = [(), *[tuple(k for j, k in enumerate(p.trust_ports) if j % 8//4 == side)
                  for side in range(2)], p.trust_ports, p.return_ports, p.trust_ports]
    rows, hashes = [], []
    stable_orig = replay.spikes(stable)
    proposed = replay.spikes(p.proposal)
    support = replay.spikes(p.support)
    for tick in signals.ticks:
        q = int(tick)
        eligible = signals.eligible[q+7:q+31]
        if q < 25 or q+216 >= len(z.live) or not eligible.any():
            continue
        t, end = q-16, q+33
        jump = slice(source.tick, t)
        bit_equal(source.run(z.currents[jump]).packed, z.packed[jump], "fork arrival")
        check(source.tick == t, "branch clock")
        for j, cut in enumerate(cuts):
            at = t
            branch = source
            if j == 5:
                branch = source.branch()
                y = branch.run(z.currents[t:t+1])
                bit_equal(y.packed, z.packed[t:t+1], "staggered clone")
                at += 1
            clone = branch.cut_branch(cut) if cut else branch.branch()
            run = clone.run(z.currents[at:end], trace=taps)
            check(clone.tick == end and source.tick == t and np.isfinite(run.trace).all(),
                  "fork integrity")
            if not cut:
                bit_equal(run.packed, replay.packed[at:end], "unchanged neural branch")
                bit_equal(run.trace, replay.trace[at:end], "unchanged graded branch")
            bit_equal(run.spikes(stable), stable_orig[at:end], "collateral lesion")
            if j == 5:
                bit_equal(run.packed[:q+29-at], replay.packed[at:q+29], "queued transmission")
            drive = run.spikes(p.proposal)
            limit = q+31-at
            support_new = run.spikes(p.support)
            bit = support_new[q+6-at] @ (1 << np.arange(4))
            bout = run.spikes(p.bout)
            bit_equal(bout[:q+9-at], z.action[at:q+9], "changed earlier command")
            accepted = run.spikes(p.accepted)[q+8-at:q+32-at]
            ticks, actions = np.nonzero(accepted)
            check(len(ticks) <= 1, "multiple acute starts")
            start, choice = (q+9+int(ticks[0]), int(actions[0])) if len(ticks) else (-1, -1)
            if start >= 0:
                check(bout[start-at, choice] == 1 and not bout[start-at-1].any(),
                      "wrong acceptance")
            if j == 5:
                bit_equal(bout, z.action[at:end], "late retrieval changed this action")
            if j == 3:
                removed = bout
                check(bit == 0, "trust removal bypass")
            if j == 4:
                bit_equal(bout, removed, "residual learned return")
            rows.append((q, j, start, choice,
                         _difference(support_new[:limit-24], support[at:q+7], at),
                         _difference(drive[:limit], proposed[at:q+31], at),
                         _difference(bout, z.action[at:end], at), bit,
                         drive[q+7-at:limit].sum(), eligible.sum()))
            h = sha256(run.packed.tobytes())
            h.update(run.trace.tobytes())
            hashes.append(np.frombuffer(h.digest(), np.uint8))
    t = source.tick
    bit_equal(source.run(z.currents[t:]).packed, z.packed[t:], "changed parent recording")
    return dict(acute=np.asarray(rows, np.int32).reshape(-1, len(ACUTE)),
                acute_digest=np.asarray(hashes, np.uint8).reshape(-1, 32))
