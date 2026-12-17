"""Offline port, graded history and matched-afferent checks for A5a."""
from dataclasses import asdict
from hashlib import sha256

import numpy as np

from neuron.streams.graph import TRACE
from scripts.armature_trace import equal, identifier
from scripts.initiative_trace import hashes, monitor_weights
from scripts.revisit_plan import WIDTH, neural_points
from src import initiative_audit, revisit_audit
from src.indicator_body import check
from src.initiative import BINS, PAUSE, PERIOD
from src.initiative_audit import bursts, onset
from src.revisit import Revisit


def observer(p):
    return revisit_audit if isinstance(p, Revisit) else initiative_audit


def anatomy(p):
    g = p.graph
    return dict(variant=p.variant, phases=p.phases, trace=TRACE, measured=observer(p).ports(p),
                populations={k: list(v) for k, v in g.regions.items()},
                receptors=g.receptors, motors=list(p.motor), pause=p.pause,
                cells=[asdict(cell) for cell in g.cells],
                inputs=[[asdict(c) for c in row] for row in g.inputs])


def payments(p, raw, state):
    """Check all evidence contacts every tick, including the unpaired instructors.

    Compress by changes of a single address per motor and pointer. All eight
    thresholds must receive exactly the same pair of weights in A5.
    """
    if not isinstance(p, Revisit):
        monitor_weights(p, raw, state)
        return
    x = raw["x"]
    engine = p.graph.compile()
    ports = tuple((i, k) for i in p.evidence for k in (0, 1))
    w = np.full((5, 4), (1-p.eta)/2)
    digests, steps, changed = [], [], []
    q = state.ticks[state.observed(2)]
    rows = np.flatnonzero(state.paid.any(1))
    check((state.paid.sum(1) <= 1).all(), "nonunique payment")
    times = q[rows]+2
    for t in range(0, len(x), 384):
        z = engine.run(x[t:t+384], trace=ports)
        n = len(z.packed)
        equal(z.packed, raw["packed"][t:t+n], "payment replay")
        check(z.trace.dtype == np.dtype("<f8") and np.isfinite(z.trace).all(), "nonfinite probe")
        ledger = [w.copy()]
        transitions = np.zeros(n, int)
        for j in np.flatnonzero((times >= t) & (times < t+n)):
            i, offset = int(rows[j]), int(times[j]-t)
            a = int(np.argmax(state.paid[i]))
            before = w[a].copy()
            w[a] += p.eta*((2-p.eta)*state.readings[i]-w[a])
            equal(w[a], state.estimates[i, a], "post-write estimate")
            ledger.append(w.copy())
            transitions[offset] = 1
            written = w[a].copy()
            if offset+1 < n:
                w[a] -= p.eta*w[a]
            check((0 <= w).all() and (w <= 1).all(), "analog bounds")
            if offset+1 < n:
                ledger.append(w.copy())
                transitions[offset+1] = 1
            else:
                check(t+n == len(x), "split doublet")
            steps.append(i)
            changed.append([before, written, w[a].copy()])
        actual = z.trace[:, :, 8].reshape(n, 5, 4, BINS, 2)
        addresses = np.stack(ledger)[transitions.cumsum()]
        equal(actual[..., 0], np.broadcast_to(addresses[..., None], actual.shape[:-1]),
              "address drift")
        check((actual[..., 1] == 1.).all(), "instructor drift")
        digests.append(np.frombuffer(sha256(z.trace.tobytes()).digest(), np.uint8))
    equal(steps, rows, "missed a paid action")
    raw.update(payment_rows=rows, address_history=np.array(changed).reshape(-1, 3, 4),
               evidence_digests=np.stack(digests))


def _fresh_trace(p, x, z, j):
    other = x.copy()
    other[j:, 8:12] = 12*(other[j:, 8:12] < 9.8125)
    alt = p.graph.compile().run(other, trace=observer(p).ports(p))
    equal(alt.packed[:j], z.packed[:j], "future spikes")
    equal(alt.trace[:j], z.trace[:j], "future state")
    check(np.any(z.packed[j:] != alt.packed[j:]), "inert suffix")
    return identifier(dict(x=other, packed=alt.packed, trace=alt.trace))


def inspect_neural(p, raw, boundaries):
    x = raw["x"]
    n = len(x)
    check(x.dtype == np.float32 and raw["packed"].dtype == raw["motor"].dtype == np.uint8,
          "recording precision")
    a = observer(p)
    z = p.graph.compile().run(x, trace=a.ports(p))
    equal(z.packed, raw["packed"], "full afferent replay")
    equal(z.spikes(p.motor), raw["motor"], "wrong electrodes")
    check(z.trace.dtype == np.dtype("<f8") and np.isfinite(z.trace).all(), "probe precision")
    state = a.audit(p, x, raw["packed"], z.trace)
    equal(state.motor, raw["motor"], "independent motor readout")
    starts, actions, ends, truncated = bursts(z.spikes(p.bout))
    check((np.diff(starts) >= WIDTH).all() and (ends-starts <= 212).all()
          and (ends[~truncated]-starts[~truncated] >= 128).all(), "bout duration or interval")
    if p.variant == "no_initiative":
        check(len(starts) == 0, "unexpected movement")
    pending = int(z.spikes(p.accepted)[-1].sum())
    check(z.spikes(p.accepted).sum() == len(starts)+pending, "lost or extra acceptance")
    changed = _fresh_trace(p, x, z, n//2+7)
    q = ((starts-10)//PERIOD)*PERIOD+1
    inds = np.unique(np.r_[0:9, n-10:n, boundaries, starts-2, starts, ends-1,
                           q, q+4, q+34, q+168, q+170, q+171, q+172, q+174])
    inds = inds[(inds >= 0) & (inds < n)].astype(int)
    raw.update(starts=starts, actions=actions, ends=ends, truncated=truncated,
               trace_at=inds, trace=z.trace[inds], trace_sha256=hashes(z.trace))
    payments(p, raw, state)
    degrees = np.bincount([c.src for row in p.graph.inputs for c in row], minlength=z.count)
    spikes = z.spikes().sum(0).astype(np.int64)
    info = dict(cells=z.count, contacts=int(degrees.sum()), delivered=int(
        (spikes-z.spikes()[-1]) @ degrees), spikes=int(spikes.sum()),
        starts=len(starts), pending=pending, counterfactual_suffix=changed,
        ready=int(spikes[p.ready]), proposal=spikes[p.proposal].tolist(),
        gain=state.gain.sum(0).tolist())
    if isinstance(p, Revisit):
        info.update(instructors=state.instructor_clips.sum(0).tolist(),
                    gains=instantaneous(p, state))
    else:
        info.update(clipping=state.clamped.sum(0).tolist())
    return state, z, info


def instantaneous(p, state):
    """One-step interventions at the actual opportunities. Never used to choose."""
    if p.variant != "intact":
        return None
    learned = np.pad(state.gain[:len(state.recovered)].astype(float), ((0, 0), (0, 1)))
    targeted = (learned*29, state.recovered*20)
    spread = np.repeat(learned.sum(1)[:, None]*(29/4), 5, axis=1)
    spread[:, PAUSE] = 0.
    distributed = (spread, np.repeat(state.recovered.sum(1)[:, None]*4, 5, axis=1))
    n = len(state.motor)
    effective = state.eligibility.copy()
    effective[:8] = False
    effective[n-2:] = False
    q = (np.flatnonzero(effective)-8)//PERIOD
    x = state.drive[effective]*64
    own = (targeted[0]+targeted[1])[q]
    own[:, PAUSE] += 32
    equal(x, state.pacer[effective]*64+own, "proposal reconstruction")
    initial = x >= 160
    unique = initial & (initial.sum(1, keepdims=True) == 1)
    result = dict(eligible=len(q), ties=int((initial.sum(1) > 1).sum()))
    for key, src, alt in zip(("return", "recovery"), targeted, distributed, strict=True):
        equal(src.sum(1), alt.sum(1), "charge conservation")
        projected = x-src[q]+alt[q] >= 160
        winners = projected & (projected.sum(1, keepdims=True) == 1)
        changed = projected != initial
        saturated = learned[q] == 2
        if key == "recovery":
            check(not np.any(changed & saturated), "effect at motor ceiling")
        result[key] = dict(changed=changed.sum(0).tolist(),
                           previous=unique.sum(0).tolist(),
                           lost=(unique & ~winners).sum(0).tolist(),
                           added=(winners & ~unique).sum(0).tolist(),
                           saturated=saturated.sum(0).tolist())
    return result


def first_difference(x, y):
    changed = np.flatnonzero(np.any(x != y, axis=1))
    return int(changed[0]) if len(changed) else len(x)


def neural_forks(p, raw, z, boundaries, record):
    """Afferent-clamped causal intervention with all in-flight states preserved."""
    stream = p.graph.compile()
    probes = revisit_audit.ports(p)
    cuts = ((), p.return_ports, p.recovery_ports, p.pause_ports, p.feedback_ports)
    rows, log = [], []
    period = 3*WIDTH
    ids = [*p.graph.receptors, p.pulse]
    original_bouts = z.spikes(p.bout)
    original_inputs = z.spikes(ids)
    for t in neural_points(boundaries):
        jump = raw["x"][stream.tick:t]
        replay = stream.run(jump)
        equal(replay.packed, z.packed[t-len(jump):t], "prefix fork state")
        check(stream.tick == t and t+period <= len(raw["x"]), "fork time")
        a = slice(t, t+period)
        for j, cut in enumerate(cuts):
            record.update(neural_location=np.array([t, j]))
            clone = stream.cut_branch(cut) if cut else stream.branch()
            y = clone.run(raw["x"][a], trace=probes)
            record.update(neural_last=y.packed)
            check(clone.tick == t+period and stream.tick == t, "clone mutated subject")
            if not cut:
                equal(y.packed, z.packed[a], "unchanged branch spikes")
                equal(y.trace, z.trace[a], "unchanged branch state")
            equal(y.spikes(ids), original_inputs[a], "nonmatching afferents")
            check(np.isfinite(y.trace).all(), "nonfinite branch")
            joined = np.vstack((original_bouts[t-1], y.spikes(p.bout)))
            starts, actions = np.nonzero(onset(joined)[1:])
            observed = starts >= 2
            equal(y.spikes(p.bout)[:2], original_bouts[t:t+2], "changed commitment")
            local = int(starts[observed][0]) if observed.any() else period
            choice = int(actions[observed][0]) if observed.any() else -1
            rows.append([t, j, local, choice, *np.bincount(actions[observed], minlength=5),
                         *y.spikes(p.proposal).sum(0), *y.spikes(p.accepted).sum(0),
                         *np.bincount(actions[~observed], minlength=5),
                         *y.spikes(p.proposal)[-2:].sum(0),
                         first_difference(y.packed, z.packed[a]),
                         first_difference(y.spikes(p.proposal), z.spikes(p.proposal)[a]),
                         first_difference(y.spikes(p.bout), original_bouts[a])])
            log.append((y.packed, hashes(y.trace)))
    record.pop("neural_location")
    record.pop("neural_last")
    record["fork_rows"] = np.array(rows, np.int64)
    record["fork_packed"] = np.stack([row[0] for row in log])
    record["fork_trace"] = np.stack([row[1] for row in log])
