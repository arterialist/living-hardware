"""Independent event equations for the registered instrument graph.

Called only after the archive has closed. Regenerate all binary events from
the delivered counts, anatomical delays and audited preceding observations.
Every recurrent quantity is checked at every transition and initial prefix.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np

from src.indicator_body import STEPS, check
from src.indicator_agent import (
    ACT, OUTPUT, PREFER, READ, RELATIONS, SAMPLE, SENSE, TEACH, VOTE, connectome,
)
from .indicator_record import ANCHORS, DUPLICATE, FULL, GAP, LAST, LIVE, WIRES, fingerprint
from .indicator_branches import electrodes


def same(x, y, message):
    if not np.array_equal(x, y):
        raise ValueError(message)


def put(out, ids, x, t=None):
    """Pack any one consecutive population at a named tick, or all ticks."""
    start, stop = ids.start//8, (ids.stop+7)//8
    target = out[..., start:stop] if t is None else out[..., t, start:stop]
    shape = target.shape[:-1]
    values = np.empty((*shape, len(ids)+(ids.start % 8)), dtype=np.uint8)
    values[..., :ids.start % 8] = 0
    values[..., ids.start % 8:] = x
    target |= np.packbits(values, axis=-1, bitorder="little")


def bits(out, ids, t):
    q = np.asarray(ids, dtype=np.intp)
    return (out[..., t, :][..., q//8] >> (q % 8).astype(np.uint8)) & 1


@lru_cache(maxsize=5)
def clock(seed):
    # The timing fields are unchanged by all the interventions.
    g = connectome(seed).graph
    ids = g.regions
    bound = max(257, max(ANCHORS)+GAP+LIVE+1)
    base = np.zeros((bound, STEPS, (len(g.cells)+7)//8), dtype=np.uint8)
    for t, name in [(60, "start1"), (120, "start2")]:
        put(base[:1], ids[name], 1, t)
    for t, name in [(37, "rhythm1"), (97, "rhythm2")]:
        put(base[1:], ids[name], 1, t)
    for t, name in [(157, "sample"), (159, "preference.drive_time"), (160, "preference.vote_time"),
                    (174, "activation"), (175, "vote")]:
        put(base, ids[name], 1, t)
    times = np.arange(STEPS*bound).reshape(bound, STEPS)
    jitter = []
    for stem, when, width in (("bias", TEACH, 4), ("movement", VOTE, 5)):
        channels, sample = [], []
        for pacer, sampler in zip(ids[stem+".pace"], ids[stem+".drive"], strict=True):
            init, recurrent = g.inputs[pacer]
            t0, period = init.delay+1, recurrent.delay+1
            check(init.src == ids["birth"][0] and recurrent.src == pacer, "pacer wiring")
            channels.append((times >= t0) & ((times-t0) % period == 0))
            taps = [edge.delay+1 for edge in g.inputs[sampler] if edge.src == pacer]
            src = times[:, when, None]-np.asarray(taps)
            hit = ((src >= t0) & ((src-t0) % period == 0)).sum(-1)
            check((hit <= 1).all(), "pacer collision")
            sample.append(hit)
        put(base, ids[stem+".pace"], np.stack(channels, -1))
        gate = np.stack(sample, -1)
        put(base, ids[stem+".drive"], gate, when)
        jitter.append(gate.reshape(bound, -1, width) @ (1 << np.arange(width)))
    return ids, base, *jitter


def current(seed, raster, mod, w, witnesses):
    ids = clock(seed)[0]
    return dict(m=bits(raster, ids["motor"], OUTPUT), e=bits(raster, ids["preference.choice"], PREFER),
                mod=mod, w=w, fired=witnesses[..., 1, :, 1],
                rate=witnesses[..., 1, :, 3], age=witnesses[..., 1, :, 2])


def prior(x, start, dims=1):
    axis = x.ndim-1-dims
    shape = x.shape[:axis]+x.shape[axis+1:]
    stem = np.expand_dims(np.broadcast_to(start, shape), axis)
    return np.concatenate((stem, x.take(np.arange(x.shape[axis]-1), axis=axis)), axis=axis)


def vote(out, ids, label, votes, tick):
    n = votes.shape[-1]
    left, right = zip(*combinations(range(n), 2))
    put(out, ids[label+".compare"], votes[..., left] > votes[..., right], tick-1)
    pick = n-1-np.argmax(votes[..., ::-1], -1)
    winner = pick[..., None] == np.arange(n)
    put(out, ids[label+".choice"], winner, tick)
    return winner


def graded(witnesses, raster, ids, old, w, mod, offset, start, silent):
    """Recover all 12 fields at two instants, for each of six addressed ports.

    All four postsynaptic cells receive their only effective inputs at
    these instants. Between them the exact firing-rate recurrence has
    only one possible contribution, the preceding observed spike.
    """
    same_shape = w.shape[:-3]+(2, 6, 12)
    check(witnesses.shape == same_shape and np.isfinite(witnesses).all(), "witness domain")
    n = w.shape[-4]
    check(n > 0, "empty witness trace")
    expected = np.zeros(same_shape, dtype=np.float64)
    teach, query = expected[..., 0, :, :], expected[..., 1, :, :]
    q = [ids[r+".cue"][0] for r in RELATIONS]
    y = [ids[r+".on"][0] for r in RELATIONS]
    pre = bits(raster, q, TEACH-1)
    event = bits(raster, y, TEACH-1)
    teach[..., :3, 6] = pre
    teach[..., :3, 7] = .5 * (not silent)
    teach[..., :3, 9] = pre
    teach[..., :3, 10] = pre*old[..., :, 0, 0]/4
    teach[..., :3, 11] = teach[..., :3, 10] + 2.*event - (not silent)
    query[..., :3, 6] = query[..., :3, 9] = float(not silent)
    query[..., :3, 10] = query[..., :3, 11] = w[..., :, 0, 0]/4*(not silent)
    for frame in (teach, query):
        frame[..., :3, 8] = w[..., :, 0, 0]/4
        frame[..., 4:, 6:8] = frame[..., 0:1, 6:8]
        frame[..., 4, 8] = 1.
        frame[..., 4:, 11] = frame[..., 0:1, 11]
    teach[..., 4, 9] = teach[..., 4, 10] = event[..., 0]
    teach[..., 5, 9] = int(not silent)-event[..., 0]
    teach[..., 5, 10] = -teach[..., 5, 9]
    teach[..., 3, 6] = mod[..., 0]
    teach[..., 3, 11] = float(not silent)
    after = mod[..., 0].copy()
    for _ in range(READ-1-TEACH):
        after *= .999
    query[..., 3, 6] = after
    expected[..., 4] = .5
    expected[..., 3, 4] += 175*expected[..., 3, 6]
    expected[..., 1] = expected[..., 11] >= expected[..., 4]
    expected[..., 0] = (1.-expected[..., 1])*expected[..., 11]
    last = prior(query[..., 1], start.get("fired", 0.))
    rate = prior(witnesses[..., 1, :, 3], start.get("rate", 0.))
    age = prior(witnesses[..., 1, :, 2], start.get("age", -1e6))
    previous = READ-1-STEPS
    for t, frame in ((TEACH, teach), (READ-1, query)):
        rate = rate*.875 + .125*last
        for _ in range(t-previous-1):
            rate *= .875
        last = frame[..., 1]
        age = np.where(last, (offset+np.arange(n)[:, None])*STEPS+t, age)
        frame[..., 2] = age
        frame[..., 3] = rate
        frame[..., 5] = 3.-rate
        frame[..., 3, 5] = 2.
        previous = t
    same(witnesses, expected, "graded witness mismatch")


def validate(cfg, case, data, group, x, offset, state=None, cut=None):
    """Batch axes, time, 180 ticks, receptor. A prefix supplies only prior state."""
    raster = data[group+"_raster"]
    ready = data[group+"_ready"]
    mod = data[group+"_mod"]
    w = data[group+"_weights"]
    check(raster.shape[:-1] == x.shape[:-1], "inconsistent times")
    check(x.shape[-1] == 14 and x.shape[-2] == STEPS, "sensory geometry")
    check((offset == 0) == (state is None), "prefix missing")
    ids, cycles, affect, spontaneous = clock(cfg.seed)
    start = state or dict(e=0, m=0, mod=0., w=1)
    old = prior(w, start["w"], dims=3)
    graded(data[group+"_witnesses"], raster, ids, old, w, mod, offset, start, case == "zero")
    if case == "zero":
        check(not raster.any() and not mod.any() and (ready == .5).all() and
              (w == 1).all() and not x.any(), "not silent")
        return
    times = slice(offset, offset+x.shape[-3])
    out = np.empty_like(raster)
    out[:] = cycles[times]
    feedback = bits(raster, ids["motor"], OUTPUT)
    e = bits(raster, ids["preference.choice"], PREFER)
    past_motor, past_e = prior(feedback, start["m"]), prior(e, start["e"])
    for label, time, value in (("copy1", 59, past_motor), ("copy2", 119, past_motor),
                               ("efference", SENSE, past_motor), ("retain1", 42, past_e),
                               ("retain2", 102, past_e)):
        put(out, ids[label], value, time)
    threshold = np.array([32.5]*4+[200.5]*4+[78.5]*4+[15.5, 4.])/8
    senses = x >= threshold
    put(out, range(14), senses)
    p, k, d = np.split(senses[..., SAMPLE, :12], 3, axis=-1)
    for label, value in zip(("stretch", "key", "dial"), (p, k, d)):
        put(out, ids[label], value, SENSE)
    stop = SAMPLE+1-54*(case == "early")
    h = senses[..., stop-10:stop, 12].sum(-1, keepdims=True) >= 5
    if case == "single":
        h = senses[..., SAMPLE, 12:13]
    elif case == "no_load":
        h = np.zeros_like(h)
    elif case == "proprioception":
        h = p.any(-1, keepdims=True)
    put(out, ids["touch"], h, SENSE)
    put(out, ids["rest"], h, VOTE)
    reads = []
    for j, (relation, cue, outcome) in enumerate(zip(
            RELATIONS, (past_motor.astype(bool) & h, p & h, k), (p, k, d), strict=True)):
        if cut == "write_"+relation or (cut == "write_movement" and j < 2):
            cue = np.zeros_like(cue)
        put(out, ids[relation+".cue"], cue, TEACH-1)
        put(out, ids[relation+".cue"], 1, READ-2)
        put(out, ids[relation+".on"], outcome, TEACH-1)
        put(out, ids[relation+".off"], ~outcome, TEACH-1)
        evoked = np.broadcast_to(outcome[..., None, :], w.shape[:-3]+(4, 4))
        delta = cue[..., None]*(2*evoked.astype(np.int16)-1)
        expected = np.clip(old[..., j, :, :]+delta*(case != "frozen"), 0, 4)
        same(w[..., j, :, :], expected, "plasticity "+relation)
        shape = w.shape[:-3]+(16,)
        put(out, ids[relation+".evidence"], evoked.reshape(shape), TEACH)
        put(out, ids[relation+".evidence"], (expected >= 2).reshape(shape), READ-1)
        forecast = (expected >= 2) & (cut != "use_"+relation)
        put(out, ids[relation+".forecast"], forecast.reshape(shape), READ)
        reads.append(forecast)
    co = d & h
    put(out, ids["coincidence"], co, TEACH-1)
    m = prior(mod, start["mod"])
    for _ in range(STEPS):
        m *= .999
    m += (1.-.999)*(co & (case != "no_adaptation"))
    same(mod, m, "threshold retention")
    same(ready, .5+175*m, "readiness threshold")
    put(out, ids["available"], ready <= 1., TEACH)
    retained = past_e*(case != "no_persistence" and cut != "persistence")
    put(out, ids["keep"], retained, TEACH)
    bias = affect[times]+28*(ready <= 1.)+18*retained
    intent = vote(out, ids, "preference", bias, PREFER)
    put(out, ids["anticipated"], intent, READ)
    target = intent
    for j, label in enumerate(reversed(RELATIONS)):
        if case == "rotate_"+label:
            target = np.roll(target, -1, axis=-1)
        joint = reads[2-j] & target[..., None, :]
        target = joint.any(-1)
        put(out, ids[label+".joint"], joint.reshape(target.shape[:-1]+(16,)), 165+2*j)
        put(out, ids[label+".support"], target, 166+2*j)
    put(out, ids["drive"], target, VOTE)
    drive = np.concatenate((32*target*(case != "no_return"), 20*h*(case != "no_bias")), -1)
    drive += spontaneous[times]*(case != "no_exploration")
    motor = vote(out, ids, "command", drive, ACT)
    put(out, ids["motor"], motor[..., :4] & (case != "no_motor"), OUTPUT)
    same(raster, out, "mismatch reconstructing "+group+" "+case+" "+str(cut))


def audit_life(cfg, case, tape):
    counts = np.concatenate((tape["initial_counts"][None], tape["arm_counts"]))
    x = electrodes(cfg, counts)
    x[0, 0, -1] = 1.
    if case == "zero":
        x.fill(0.)
    validate(cfg, case, tape, "free", x, 0)
    return current(cfg.seed, tape["free_raster"], tape["free_mod"], tape["free_weights"],
                   tape["free_witnesses"])


def select(state, index):
    return {k: v[index] for k, v in state.items()}


def one(data, group, index):
    return {k: v[index] for k, v in data.items() if k.startswith(group+"_")}


def audit_panel(cfg, tape, history, anchor, data):
    checks = np.stack([fingerprint(x, y) for x, y in
                       zip(tape["arm_physics"][anchor:], tape["free_neural"][anchor+1:], strict=True)])
    same(data["initial"], fingerprint(checks), "partial anchor")
    old = select(history, anchor)
    offset = anchor+1
    x = electrodes(cfg, data["off_counts"])
    validate(cfg, "intact", data, "gap", x, offset, old)
    all_gap = current(cfg.seed, data["gap_raster"], data["gap_mod"], data["gap_weights"],
                      data["gap_witnesses"])
    full = x[-1]
    for j, case in enumerate(FULL):
        simulated = full
        if case == "unpaired":
            simulated = full.copy()
            simulated[:, 1:, :, 8:12] = full[:, :-1, :, 8:12]
            simulated[:, 0, :, 8:12] = 0.
            same(np.sort(simulated.reshape(24, -1, 14), axis=1),
                 np.sort(full.reshape(24, -1, 14), axis=1), "unpaired afferent marginals")
            same(simulated[:, -2:], full[:, -2:], "unpaired suffix")
            current_k = (simulated[:, :, SAMPLE, 4:8] > 25.).any(-1)
            current_d = (simulated[:, :, SAMPLE, 8:12] > 9.75).any(-1)
            check(not (current_k & current_d).any(), "unpaired coincidence")
        validate(cfg, "intact", one(data, "control", (slice(None), j)),
                 "control", simulated, offset, old, case)
    for j, case in enumerate(LAST):
        validate(cfg, "intact", one(data, "acute", (slice(None), slice(j, j+1))),
                 "acute", full[:, -1:], anchor+GAP, select(all_gap, (-1, slice(None), -2)), case)
    # Taped responses for the commanded movement match its separately
    # executed physical twin by the complete substep digest, not just a label.
    cmd = all_gap["m"][:, :, -1]
    chosen = np.where(cmd.any(-1), cmd.argmax(-1), 4)
    ix = np.indices(chosen.shape)
    same(data["live"], data["twin_physics"][*ix, chosen], "live response")
    first = data["twin_counts"][-1, np.arange(24), chosen[-1]]
    follow = electrodes(cfg, np.concatenate((first[:, None], data["onward_counts"][:, :-1]), 1))
    check(follow.shape[1] == LIVE-1, "follow-up length")
    validate(cfg, "intact", data, "follow", follow, anchor+GAP+1,
             select(all_gap, (-1, slice(None), -1)))
    donor = WIRES.index(cfg.donors[ANCHORS.index(anchor)])
    for j, case in enumerate(DUPLICATE):
        order = np.arange(24)
        if case == "donor":
            order[:] = donor
        elif case == "conflict":
            order = [WIRES.index(tuple((i+1) % 4 for i in wire)) for wire in WIRES]
        same(data["duplicates"][:, j], data["gap_neural"][-1, order], "incorrect replay pairing")
    return all_gap
