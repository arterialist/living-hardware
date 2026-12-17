"""A6b. Closed physical continuations from one particular evidence receipt.

These controls operate solely on cloned state after a completed life.
A qualifying receipt never triggers anything during an ordinary life.
"""
from dataclasses import dataclass

import numpy as np

from scripts.armature_trace import identifier, snapshot
from scripts.mirror_effect import _coast, bit_equal, replay
from scripts.mirror_exchange import instrument, taps, unaltered
from scripts.mirror_plan import sign_map
from scripts.mirror_record import D, encode, step, transduction
from scripts.mirror_score import positions
from scripts.twin_plan import DEADLINE, ENDPOINT
from src.indicator_body import check
from src.initiative_audit import equal, onset
from src.mirror_audit import ports
from src.mirror_body import COUNT, Follower


@dataclass(frozen=True)
class Receipt:
    start: int
    q: int
    p: int
    candidate: int
    sign: int
    disagreement: bool


def receipts(job, data):
    """Computed from present or past only, at the source movement's P."""
    axes = job.pair
    cable = sign_map(job.world.cable)
    n = len(data["live"])
    for row, angles in zip(data["onset"], data["endpoint"], strict=True):
        t, _, a, q, p = map(int, row)
        if p-q != ENDPOINT or a//2 != axes.source or t+DEADLINE+ENDPOINT > n:
            continue
        i = (q-1)//24
        claim = data["claims"][i].reshape(5, 2, 4)
        j = cable[a]
        check(j//2 != axes.axis, "wrong cue axis")
        if claim.sum() != 2 or not claim[a, :, j].all():
            continue
        bits = positions(angles[:2])
        if not bits[0, j] or bits[1, j]:
            continue
        measured = data["effects"][i].reshape(2, 4)
        check(measured[job.side, j], "unconfirmed physical cue")
        yield Receipt(t, q, p, a, j, not bool(measured[1-job.side, j]))


def body_at(m, job, z, stop):
    """Rebuild the actual trial prefix, with warm-start, actuator and delayed sensors."""
    b = Follower(m, job.world.cable)
    bit_equal(snapshot(b), z.initial, "intervention birth")
    span = z.action[:stop, :4]
    changes = np.flatnonzero(np.any(span[1:] != span[:-1], axis=1))
    cuts = np.r_[0, 1+changes, stop]
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        _coast(b, span[lo] @ b.coils, hi-lo)
    d = b.data
    bit_equal(np.r_[d.qpos, d.qvel, d.act], z.physical[2*stop-1, :14], "pre-probe state")
    bit_equal(d.sensordata, z.physical[2*stop-1, 22:24], "held encoder")
    bit_equal(b.encoders(), z.live[stop], "pre-probe sample")
    check(not d.warning.number.any(), "warning at origin")
    return b


def intervention(source, inst, x, t, mode):
    check(source.tick == t, "wrong terminal cut")
    block = [(i, 1) for i in inst.output]
    if mode == "intact":
        return source.branch()
    if mode == "sham":
        return source.cut_branch(block)
    if mode == "late":
        # The current pulse is already in the cell at t+1. The next
        # suppressed beat would have had no address, by refractoriness.
        y = source.branch()
        y.run(x[t:t+1])
        return y.cut_branch([inst.contact])
    check(mode in ("exchange", "omit"), "unknown perturbation")
    return source.cut_branch([inst.contact]+(block if mode == "omit" else []))


def continuation(inst, job, b, source, z, start, end, pending):
    """Deliver the changed recording to the altered copy from the first changed tick."""
    p = inst.p
    n = end-start
    actions = np.zeros((n, 5), np.uint8)
    enc = np.zeros((n, 2), np.int32)
    packed = np.zeros((n, (len(p.graph.cells)+7)//8), np.uint8)
    currents = np.zeros((n, 9), np.float32)
    fields = np.zeros((2*n, D))
    which = job.world.live
    contacts = []
    check(source.tick == start, "lost phase")
    duplicate = source.branch()
    initial = snapshot(b)
    progress = np.zeros(4, np.int64)
    pending.update(fork_origin=initial, fork_contact=contacts, fork_enc=enc, fork_action=actions,
                   fork_packed=packed, fork_currents=currents, fork_fields=fields, fork_phase=progress)
    for i in range(n):
        progress[3] = 1
        enc[i] = b.encoders()
        frame = encode(enc[i], z.other[start+i], which, False)
        progress[0], progress[3] = i+1, 2
        y = source.run(frame)
        currents[i], packed[i], actions[i] = frame[0], y.packed[0], y.spikes(p.bout)[0]
        check(actions[i].sum() <= 1, "multiple pulses")
        progress[1] = i+1
        step(b, actions[i, :4], fields, 2*i, contacts, progress)
    actual = duplicate.run(currents, trace=taps(inst))
    bit_equal(actual.packed, packed, "divergent dynamic replay")
    check(not b.data.warning.number.any() and np.isfinite(actual.trace).all() and
          np.isfinite(fields).all() and source.tick == end, "invalid continuation")
    return actual, dict(action=actions, live=enc, packed=packed, currents=currents,
                        contacts=np.asarray(contacts, float).reshape(-1, 12), physical=fields,
                        initial=initial, final=snapshot(b), graded=actual.trace)


def verify_continuation(job, z, record, origin, start, end, original, mode):
    """Use independent mechanics and the actual measured claim bits."""
    b = origin.branch()
    f, c = replay(b, record["action"][:, :4])
    bit_equal(f, record["physical"], "counterfactual mechanical drift")
    bit_equal(c, record["contacts"], "counterfactual contact drift")
    bit_equal(snapshot(b), record["final"], "counterfactual terminal drift")
    bit_equal(snapshot(origin), record["initial"], "altered fork")
    primary = np.vstack([origin.encoders(), np.rint(f[1:-1:2, 22:24]/COUNT).astype(np.int32)])
    bit_equal(primary, record["live"], "counterfactual encoder age")
    m = origin.model
    check((f[:, :6] > m.jnt_range[:, 0]).all() and (f[:, :6] < m.jnt_range[:, 1]).all()
          and np.max(np.abs(f[:, 6:12])) < 4. and
          (np.abs(f[:, 16:22]) <= m.actuator_forcerange[:, 1]+1.e-14).all(),
          "counterfactual calibration")
    check((c[:, 3] >= -1e-12).all() and np.isfinite(c).all(), "counterfactual forces")
    for pair in np.unique(c[:, 1:3].astype(int), axis=0):
        names = {m.geom(i).name for i in pair}
        check(names & {"bead", "stem"} and names & {"post0", "post1"}, "unexpected collision")
    expected = transduction(primary, z.other[start:end], job.world.live)
    expected[0, -1] = 0.  # A continuation has no new birth.
    bit_equal(expected, record["currents"], "tape not fixed")
    actions = z.action[start:end]
    mismatch = np.flatnonzero(np.any(actions != record["action"], axis=1))
    limit = int(mismatch[0]) if len(mismatch) else len(f)//2
    bit_equal(f[:2*limit], z.physical[2*start:2*(start+limit)], "premature physical difference")
    until = min(end-start, limit+1)
    bit_equal(record["currents"][:until], z.currents[start:start+until], "unequal antecedent")
    if mode == "intact":
        bit_equal(record["packed"], original.packed[start:end], "ordinary spikes")
        bit_equal(record["graded"], original.trace[start:end], "ordinary state")
        bit_equal(record["action"], actions, "ordinary choices")
        seen = z.contacts[(z.contacts[:, 0] >= 2*start) & (z.contacts[:, 0] < 2*end)].copy()
        seen[:, 0] -= 2*start
        bit_equal(seen, record["contacts"], "ordinary collisions")
    return -1 if not len(mismatch) else start+limit


def first_action(inst, job, ev, b, start, rt, rec, before):
    """First new movement, counting intervening active pauses separately."""
    p = inst.p
    fresh = onset(np.vstack([before, rec["action"]]))[1:]
    movements = np.flatnonzero(fresh[:, :4].any(1))
    deadline = ev.start+DEADLINE-start
    if not len(movements) or movements[0] >= deadline:
        return dict(start=-1, action=-1, pauses=int(fresh[:deadline, 4].sum()))
    t = int(movements[0])
    a = int(fresh[t].argmax())
    q = 1+24*((t+start-10)//24)-start
    end = q+ENDPOINT
    check(q >= 18 and end < len(fresh) and t-32 <= q <= t-9, "incomplete result interval")
    pref = rt.spikes(p.preference)
    desires = np.flatnonzero(pref[q+4])
    goal = int(desires[0]) if len(desires) else -1
    axis = sign_map(job.world.cable)[a]
    signed = int(goal == axis)-int(goal == (axis ^ 1))
    control = b.branch()
    # Preserve the entire preceding tail and each active pause.
    for pulse in rec["action"][:t, :4]:
        control.step(pulse)
    bit_equal(control.encoders(), rec["live"][t], "response baseline")
    fact = control.branch()
    measured, points = replay(fact, rec["action"][t:end, :4])
    bit_equal(measured, rec["physical"][2*t:2*end], "response window")
    _coast(control, np.zeros(2), end-t)
    check(not control.data.warning.number.any(), "passive warning")
    factual = fact.encoders()
    blank = control.encoders()
    bit_equal(factual, rec["live"][end], "response age")
    high = factual[axis//2]*(2*(axis % 2)-1) >= 73
    low = blank[axis//2]*(2*(axis % 2)-1) < 73
    confirm = bool(high and low)
    trust = np.array(rt.spikes(p.reliability)[q-15]).reshape(2, 8).sum(1)
    activated = rt.spikes(p.match)[q+5].reshape(4, 2, 4).any(2)
    drive = rt.spikes(p.proposal)[t-2]
    check(drive[a] and drive.sum() == 1 and rt.spikes(p.accepted)[t-1, a], "wrong proposal")
    return dict(start=t+start, action=a, pauses=int(fresh[:t, 4].sum()), q=q+start,
                goal=goal, sustained=bool(goal >= 0 and pref[q+4:t+1, goal].all()),
                forecast=rt.spikes(p.forecasts)[q+4].reshape(5, 2, 4, 8).sum(3).tolist(),
                trust=trust.tolist(), license=activated.tolist(), effective=confirm,
                assigned=axis, net=signed*int(confirm), reached=factual.tolist(),
                without=blank.tolist(), control=identifier(dict(quiet=snapshot(control),
                                                                 earlier=measured, contacts=points)))


def first_diff(x, y, t):
    changes = np.flatnonzero(np.any(x != y, axis=1))
    return t+int(changes[0]) if len(changes) else -1


def routing(inst, rt, mode):
    p = inst.p
    received = rt.spikes((*p.admit, *p.positive))
    switches = np.flatnonzero(rt.spikes([inst.dropped]))
    if mode != "intact":
        equal(switches, [1], "single exchange")
    else:
        check(not len(switches), "unrequested switch")
    check(received[2, :2].all(), "missing paired admission")
    expected = received[:-2].copy()
    if mode == "exchange":
        expected[2] = expected[2, [1, 0, 3, 2]]
    if mode == "omit":
        expected[2] = 0
    equal(rt.spikes(inst.output)[2:], expected, "unintended delivery")
    for group, count in ((p.forecasts, 40), (p.reliability, 2)):
        bits = rt.spikes(group).reshape(-1, count, 8)
        check((bits[:, :, :-1] >= bits[:, :, 1:]).all(), "nonmonotone comparator bank")
    return dict(admitted=received[2].tolist(), routed=expected[2].tolist(),
                new=rt.spikes(p.reliability)[8].reshape(2, 8).sum(1).tolist())


def compare(inst, job, start, base, change, limit):
    p = inst.p
    a, b = base.spikes(), change.spikes()
    side = 2*job.pair.target
    other = 2*job.pair.source
    target = list(p.proposal[side:side+2])
    control = list(p.proposal[other:other+2])
    rx = list(p.support[side:side+2])
    through = min(limit-start+1 if limit >= 0 else len(a), len(a))
    stable = [*p.sensors, *p.preference, *p.forecasts, *p.address, *p.teacher,
              *p.evidence, *p.claim, *p.hits, *p.misses, *p.admit, *p.positive]
    equal(a[:through, stable], b[:through, stable], "off-path before first different command")
    equal(a[:, p.preference], b[:, p.preference], "changed independent aims")
    out = {}
    for k, cells in (("estimate", p.estimates), ("trust", p.reliability),
                     ("match", p.match), ("x_support", rx), ("x_bid", target),
                     ("y_bid", control), ("accepted", p.accepted), ("motor", p.bout)):
        out[k] = first_diff(a[:through, cells], b[:through, cells], start)
    check(out["motor"] == limit, "command divergence")
    return out


def controls(tag, inst, source, z, raw, start, end):
    branch = intervention(source, inst, z.currents, start, tag)
    first = branch.tick
    rt = branch.run(z.currents[first:end], trace=taps(inst))
    if tag == "late":
        equal(np.flatnonzero(rt.spikes([inst.dropped])), [24], "wrong stagger")
        check(not rt.spikes(inst.output)[27].any(), "adjacent receipt")
    equal(rt.spikes()[:, :inst.contact[0]], raw.spikes()[first:end, :inst.contact[0]],
          "sham changed a subject neuron")
    equal(rt.trace[:, :len(ports(inst.p))], raw.trace[first:end, :len(ports(inst.p))],
          "sham changed graded terms")
    return identifier(dict(packed=rt.packed, graded=rt.trace))


def seal(record):
    return np.frombuffer(bytes.fromhex(identifier(record)), np.uint8)


def probe(m, job, inst, z, raw, source, ev, log, pending):
    start, end = ev.p+1, ev.start+DEADLINE+ENDPOINT
    check(end <= len(z.action) and start < end and job.exchange, "invalid receipt")
    b = body_at(m, job, z, start)
    parent = source.tick
    x = z.currents[parent:start]
    bit_equal(source.run(x).packed, raw.packed[parent:start], "antecedent")
    root = snapshot(b)
    after = z.action[start-1]
    value = {}
    for mode in ("intact", "exchange", "omit"):
        branch = intervention(source, inst, z.currents, start, mode)
        pending["fork_mode"] = np.array(mode)
        rt, r = continuation(inst, job, b.branch(), branch, z, start, end, pending)
        stop = verify_continuation(job, z, r, b, start, end, raw, mode)
        bit_equal(root, snapshot(b), "mutated common body")
        check(source.tick == start, "mutated neural parent")
        if mode == "intact":
            base = rt
        tag = f"{ev.start}_{mode}_"
        log[tag+"seal"] = seal(r)
        log[tag+"packed"] = r["packed"]
        log[tag+"live"] = r["live"]
        log[tag+"actions"] = r["action"]
        log[tag+"contacts"] = r["contacts"]
        log[tag+"state"] = np.stack([r["initial"], r["final"]])
        log[tag+"payment"] = rt.trace[:10].copy()
        value[mode] = dict(**routing(inst, rt, mode),
                           changes=compare(inst, job, start, base, rt, stop),
                           response=first_action(inst, job, ev, b, start, rt, r, after))
    value["projection"] = output_cut(inst, source, z, raw, start, value["intact"]["response"], job)
    for tag in ("sham", "late"):
        value[tag] = controls(tag, inst, source, z, raw, start, end)
    if not ev.disagreement:
        check(value["exchange"]["changes"]["motor"] == -1, "concordant swap altered behavior")
    return value


def inspect(m, job, p, z, data, pending=None):
    """Predefined future-blind receipt census on a completed trajectory."""
    from dataclasses import asdict
    from scripts.revisit_record import vector
    rt = p.graph.compile().run(z.currents, trace=ports(p))
    bit_equal(rt.packed, z.packed, "ordinary preparation")
    inst = instrument(p)
    raw = unaltered(inst, z.currents, rt)
    source = inst.p.graph.compile()
    log = {"equivalence": seal({"packed": raw.packed, "graded": raw.trace})}
    observed = []
    pending = {} if pending is None else pending
    for ev in receipts(job, data):
        pending["fork_event"] = vector(asdict(ev))
        pending["fork_done"] = vector(observed)
        pending.update(log)
        try:
            results = probe(m, job, inst, z, raw, source, ev, log, pending)
        except BaseException:
            pending.update(log)
            raise
        observed.append(dict(**asdict(ev), **results))
        pending.update(log)
        pending["fork_done"] = vector(observed)
    t = source.tick
    bit_equal(source.run(z.currents[t:]).packed, raw.packed[t:], "trailing neural prefix")
    log["probes"] = vector(observed)
    return log


def output_cut(inst, source, z, raw, start, response, job):
    """Compare which projection the ordinary X response used on that prefix.

    This is a conditional mechanism check. The population endpoint includes
    every enrolled opportunity, even those without any X response.
    """
    if response["action"] < 0 or response["action"]//2 != job.pair.target:
        return {}
    p = inst.p
    q, t, a = response["q"], response["start"], response["action"]
    early, end = q-14, q+33
    check(start < early and source.tick == start, "late source copy")
    base = source.branch()
    bit_equal(base.run(z.currents[start:early]).packed, raw.packed[start:early], "prefix replay")
    out = {}
    for tag, pair in (("preserve", -1), ("Y", job.pair.source),
                      ("X", job.pair.target), ("late", job.pair.target)):
        parent = base.branch()
        offset = early+int(tag == "late")
        if offset != early:
            bit_equal(parent.run(z.currents[early:offset]).packed, raw.packed[early:offset],
                      "later origin")
        cut = [v for i, v in enumerate(p.trust_ports) if i//16 == pair]
        check(len(cut) == (16 if pair >= 0 else 0), "projection size")
        branch = parent.cut_branch(cut) if cut else parent
        rt = branch.run(z.currents[offset:end], trace=taps(inst))
        if not cut:
            bit_equal(rt.packed, raw.packed[offset:end], "projection replay")
            bit_equal(rt.trace, raw.trace[offset:end], "projection graded replay")
        active = rt.spikes(p.bout)
        bit_equal(active[:q+9-offset], z.action[offset:q+9], "premature lesion")
        if tag == "late":
            bit_equal(active, z.action[offset:end], "removed queued reliability")
        candidates = rt.spikes(p.accepted)[q+8-offset:q+32-offset]
        rows, outcomes = np.nonzero(candidates)
        check(len(rows) <= 1, "overlap")
        out[tag] = dict(start=int(q+9+rows[0]) if len(rows) else -1,
                        action=int(outcomes[0]) if len(rows) else -1,
                        support=int(rt.spikes(p.support)[q+6-offset, a]),
                        proposed=int(rt.spikes(p.proposal)[t-2-offset, a]),
                        digest=identifier(dict(packed=rt.packed, graded=rt.trace)))
    return out
