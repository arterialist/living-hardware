"""A4 apparatus and audit. No score, clock or intervention enters the animal."""
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from scripts.armature_trace import Trace, decode, equal, inspect, sources
from src.active_instrument import Animal
from src.indicator_body import SENSOR, check
from src.initiative_audit import audit, bursts, ports


def anatomy(p):
    graph = p.graph
    return dict(variant=p.variant, phases=p.phases, measured=ports(p),
                populations={k: list(v) for k, v in graph.regions.items()},
                receptors=graph.receptors, motors=list(p.motor), pause=p.pause,
                cells=[asdict(cell) for cell in graph.cells],
                inputs=[[asdict(c) for c in row] for row in graph.inputs],
                write=p.write, relative=p.relative, use=p.use)


def record(p, wiring, body, linked, external, raw, profile):
    """Advance the fixed environment and record the complete loop, including errors."""
    n = len(linked)
    sources(linked, external)
    agent = Animal(p, wiring)
    log = Trace(body, n)
    packed = np.zeros((n, (len(p.graph.cells)+7)//8), np.uint8)
    x = np.zeros((n, len(p.graph.receptors)), np.float32)
    motor = np.zeros((n, 4), np.uint8)
    raw.update(packed=packed, x=x, motor=motor, linked=linked, external=external)
    now = perf_counter_ns
    neural = mechanical = sampling = 0
    first = now()
    try:
        for i, (switch, donor) in enumerate(zip(linked, external, strict=True)):
            a = now()
            command, incoming, activity = agent.tick(body.data.sensordata)
            b = now()
            motor[i], x[i], packed[i] = command, incoming, activity
            start_step = now()
            body.step(command, switch, donor)
            c = now()
            log.measure(body)
            neural += b-a
            mechanical += c-start_step
            sampling += (now()-c)+(start_step-b)
    except BaseException:
        raw.update(complete_ticks=np.array([log.count]), attempted=np.array([i]),
                   neural_ticks=np.array([agent.brain.tick]), partial=log.samples[:log.count],
                   contact_rows=np.asarray(log.contacts), start=log.start,
                   failed_sensors=body.data.sensordata.copy(), failed_pose=body.data.qpos.copy())
        raise
    profile.update(loop_ns=now()-first, receptors_brain_and_motor_ns=neural,
                   physics_ns=mechanical, observation_ns=sampling)
    check(agent.brain.tick == log.count == n, "unequal clocks")
    raw.update(log.finish(body))


def currents(raw, wiring):
    """Separate conversion from stored transducers, independent of online code."""
    counts = decode(np.vstack((raw["before"], raw["samples"][:-1, SENSOR])))
    values = np.column_stack((-counts[:, 0], counts[:, 0], -counts[:, 3], counts[:, 3],
                              counts[:, [6+k for k in wiring.keys]],
                              counts[:, [10+j for j in wiring.dials]], counts[:, 14],
                              np.arange(len(counts)) == 0))
    values[0, -1] = 8
    return np.maximum(values, 0).astype(np.float32)/8


def integrity(physical):
    # The independent effort calculation verifies the known support limits.
    # The frequency of that modeled limit remains a measured result.
    for k in ("arm_limit", "dial_limit", "unexpected"):
        check(physical[k] == 0, k)
    check(physical["pressure_error"] <= 1e-10 and physical["clearance"] > 0. and
          physical["motion_error"] <= 1e-12 and physical["moment"] <= 3.5,
          "inconsistent tip measurement, moment or motion")


def measurements(p, wiring, body, raw):
    physical = inspect(body, raw, wiring.motor, wiring.coils)
    integrity(physical)
    x = currents(raw, wiring)
    equal(x, raw["x"], "physical receptor delivery")
    brain = p.graph.compile()
    z = brain.run(x, trace=ports(p))
    equal(z.packed, raw["packed"], "afferent replay")
    equal(z.spikes(p.motor), raw["motor"], "movement electrode order")
    state = audit(p, x, raw["packed"], z.trace)
    equal(state.motor, raw["motor"], "independent motor calculation")
    j = len(x)//2 + 7
    alt = x.copy()
    alt[j:, 8:12] = 12.*(alt[j:, 8:12] < 9.8125)
    other = p.graph.compile().run(alt, trace=ports(p))
    equal(z.packed[:j], other.packed[:j], "changed future reached prefix")
    equal(z.trace[:j], other.trace[:j], "graded suffix leaked")
    check(np.any(z.packed[j:] != other.packed[j:]), "inert suffix")
    starts, actions, ends, truncated = bursts(z.spikes(p.bout))
    origins = (starts-10)//24
    q = 1+24*origins
    anchors = np.r_[0, len(x)-11, j-5, q, q+p.lag, starts, ends-3]
    indices = np.unique((anchors[:, None]+np.arange(-2, 11)).ravel())
    indices = indices[(indices >= 0) & (indices < len(x))]
    raw.update(trace_at=indices, trace=z.trace[indices], trace_sha256=hashes(z.trace),
               starts=starts, actions=actions, ends=ends, truncated=truncated)
    return physical, state, z


def hashes(trace, size=512):
    """Byte identity for each replayable block, including the last partial one."""
    return np.array([np.frombuffer(sha256(trace[t:t+size].tobytes()).digest(), dtype=np.uint8)
                     for t in range(0, len(trace), size)])


def monitor_weights(p, raw, state):
    """Replay all address weights in small blocks. Check each tick and retain changes.

    The forecast probes already check two comparators' complete local histories.
    Here we check every weight on the two evidence contacts of every comparator.
    """
    x = raw["x"]
    engine = p.graph.compile()
    contacts = tuple((i, k) for i in p.evidence for k in (0, 1))
    bins = len(p.evidence)//20
    nums = 2*np.arange(bins)+1
    initial = np.broadcast_to((72-nums)[:, None], (5, 4, bins, 2)).copy()
    current = initial.copy()
    paid = state.ticks[state.observed(2)]+2
    weights = np.empty((len(paid), 5, 4, bins, 2), np.uint8)
    changes = np.zeros((len(paid), 5, 4, 2), dtype=np.uint8)
    digests = []
    for t in range(0, len(x), 384):
        snap = engine.run(x[t:t+384], trace=contacts)
        equal(snap.packed, raw["packed"][t:t+384], "weight replay")
        n = len(snap.packed)
        history = snap.trace[:, :, 8].reshape(n, 5, 4, bins, 2)
        before = current.copy()
        ids = np.flatnonzero((paid >= t) & (paid < t+n))
        for j in ids:
            previous = current.copy()
            if p.variant != "frozen":
                signed = 16*state.readings[j, :, None].astype(int)-nums
                current += signed[None, :, :, None]*state.credit[j, :, :, None, :]
                np.clip(current, 0, 128, out=current)
            weights[j] = current
            changes[j] = (previous != current).sum(2)
        marks = np.zeros(n, int)
        marks[paid[ids]-t] = 1
        ledger = np.concatenate([before[None], weights[ids]])
        equal(history*128, ledger[np.cumsum(marks)], "address weight at every tick")
        digests.append(np.frombuffer(sha256(snap.trace.tobytes()).digest(), np.uint8))
    raw.update(address_history=weights, evidence_digests=np.stack(digests), changes=changes)
