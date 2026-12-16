"""A2c prespecified observations. No return path to the agent."""
import numpy as np

from .rail_agent import (BANKS, BINS, COMMAND, CUES, LESIONS, LIMITS, MOTIVE, PERIOD,
                         PREDICT, TARGETS, TWITCHES)

SEEDS = (11, 23, 44, 77, 101)
WORLDS = ("load", "cables")
CASES = LESIONS + ("tuple", "arrest", "hold")
PHASES = (("birth", 0, 600), ("change", 600, 1400), ("restore", 1400, 2000))
N = PHASES[-1][2]
ANCHORS = tuple(end-240+23*i for _, _, end in PHASES for i in range(10))
LENGTH = 10
FORCES = (0., -6., 6.)
DAMPING = 24.
JAW_STEP = .012
CUTS = ("sham", "return", "motive", "error", "expectation", "touch")
DENSE = tuple(sorted({*ANCHORS, *(a+i for _, a, b in PHASES for i in (0, 1, 15, 239)),
                      *(b-1 for _, a, b in PHASES)}))
PATHS = ("local", "shared", "split")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b, message):
    require(np.array_equal(a, b), message)


def design(world):
    if world == "load":
        return (15., 150., 15.), (1, 1, 1)
    if world == "cables":
        return (50., 50., 50.), (1, -1, 1)
    raise ValueError(world)


def probes(a):
    g, prefix = a.graph, a.pathway
    selected = ["pan0", "skin0", "axial0", "loaded0", "desire", "assembly", "motor",
                "inertial", "contact", "compression", "rhythm", "command.compare"]
    selected += [prefix+"."+k for k in ("omitted", "unexpected", "disturbance", "prediction")]
    ports = [(g.regions[k][0], 0) for k in selected]
    for model in a.models:
        first = model.comparator[0]
        ports += [(model.relay[0], 0), (first, 0), (first, len(g.inputs[first])-1)]
    return ports


def credit_ports(a):
    return tuple((dst, p) for model in a.models for dst in model.relay
                 for p, edge in enumerate(a.graph.inputs[dst]) if edge.src in model.selected)


def bits(packed, ids, tick):
    idx = np.asarray(ids)
    return (packed[:, tick, idx//8] >> (idx % 8).astype(np.uint8)) & 1


def check_timing(a, packed):
    forbid = np.zeros((PERIOD, packed.shape[2]*8), np.uint8)
    r = a.graph.regions

    def allow(ids, *ticks):
        forbid[:, ids] = 1
        for t in ticks:
            forbid[t, ids] = 0

    allow(a.graph.receptors, 0)
    allow(r["rhythm"], 1)
    allow(r["outcomes"], 1)
    for ids in a.cues:
        allow(ids, 2)
    for ids in (a.choice, r["rotation"], r["grip"]):
        allow(ids, COMMAND)
    allow(a.motor, COMMAND+1)
    allow(a.motive, MOTIVE)
    for model in a.models:
        allow(model.positive, 2)
        allow(model.negative, 2)
        allow(model.relay, 2, 3)
        allow(model.comparator, 3, 4)
        allow(model.readouts[0], 5)
        allow(model.selected, COMMAND+1)
    for prefix in PATHS:
        allow(r[prefix+".prediction"], PREDICT)
        allow(r[prefix+".unexpected"], 1)
        allow(r[prefix+".omitted"], 1)
        allow(r[prefix+".disturbance"], 2)
    mask = np.packbits(forbid, axis=1, bitorder="little")
    for i in range(0, len(packed), 64):
        require(not (packed[i:i+64] & mask).any(), "off-clock spike")


def verify_bank(a, i, packed, expected, sensory, read, frozen, uncredited, arrest):
    """Observer in exact 1/32 conductance units. Check every trial and alternative."""
    model = a.models[i]
    count = len(a.cues[CUES[i]])
    n = len(expected)
    lo, hi = BANKS[i]
    y = sensory[:, lo:hi]
    same(bits(packed, model.positive, 2), y, "positive teacher")
    same(bits(packed, model.negative, 2), 1-y, "negative teacher")
    echo = np.zeros((n, count*model.actions), np.uint8)
    end = n if arrest is None else arrest
    if not uncredited:
        echo[np.arange(1, end), expected[:end-1]] = 1
    same(bits(packed, model.relay, 2), echo, "wrong echo")
    query = bits(packed, model.relay, 3).reshape(n, model.actions, count)
    same(query, np.broadcast_to(bits(packed, a.cues[CUES[i]], 2)[:, None], query.shape),
         "incorrect query address")
    q = np.arange(1, 2*BINS, 2, dtype=np.int16)
    w = np.tile(16-q, (model.actions*count, model.targets, 1))
    response = np.empty_like(read)
    addresses = count*np.arange(model.actions)
    for t in range(n):
        if t and t < end and not uncredited and not frozen:
            k = expected[t-1]
            w[k] = np.clip(w[k]+8*y[t, :, None].astype(np.int16)-q, 0, 32)
        response[t] = w[addresses + expected[t] % count] >= 16
    same(read, response, "prediction disagrees with ordered local learning")


def unpack(a, packed, x, commands, lesion, *, arrest=None):
    """Inspect the clock and reconstruct all candidate forecasts at read time."""
    r, n = a.graph.regions, len(packed)
    check_timing(a, packed)
    sensory = bits(packed, a.graph.receptors, 0)
    same(sensory[:, :-1], x[:, :-1] >= LIMITS, "wrong afferent spike")
    same(sensory[:, -1], x[:, -1], "birth")
    zero = lesion == "zero"
    same(sensory[:, -1], (np.arange(n) == 0) & (not zero), "unexpected birth")
    same(bits(packed, r["rhythm"], 1), np.full((n, 1), int(not zero)), "clock")
    if zero:
        require(not packed.any(), "zero condition spiked")
    choice = bits(packed, a.choice, COMMAND)
    goal = bits(packed, a.motive, MOTIVE)
    same(goal.sum(1), np.full(n, int(not zero)), "non-exclusive motive")
    same(choice.sum(1), np.full(n, int(not zero)), "non-exclusive action")
    motor = bits(packed, a.motor, COMMAND+1)
    require(not (motor[:, ::2] & motor[:, 1::2]).any(), "opposed motor spikes")
    raw = motor[:, ::2].astype(int)-motor[:, 1::2]
    same(raw, choice @ np.array(TWITCHES), "motor topology")
    same(commands, np.zeros_like(raw) if lesion == "no_motor" else raw, "decoder")
    cues = np.stack([bits(packed, group, 2) for group in a.cues[:3]], axis=1)
    same(cues.sum(2), np.full((n, 3), int(not zero)), "cue conflict")
    address = np.column_stack((cues.argmax(2), np.zeros(n, np.int32)))
    action = choice.argmax(1)
    if not zero:
        for i, ids in enumerate(([0, 1, 16, 17], [0, 1, 10, 11], [10, 11, 14, 18])):
            same(address[:, i], sensory[:, ids] @ [1, 2, 4, 8], "sensor cue")
        same(bits(packed, a.cues[3], 2), np.ones((n, 1)), "missing shared cue")
    same(bits(packed, r["rotation"], COMMAND), choice.reshape(n, 3, 3).sum(2), "pan efference")
    same(bits(packed, r["grip"], COMMAND), choice.reshape(n, 3, 3).sum(1), "jaw efference")
    banks = []
    for i, m in enumerate(a.models):
        activated = bits(packed, m.selected, COMMAND+1)
        same(activated.sum(1), np.full(n, int(not zero)), "efferent multiplicity")
        idx = (action if i < 4 else action//3 if i == 4 else action % 3)
        expected = idx*len(a.cues[CUES[i]]) + address[:, CUES[i]]
        same(activated.argmax(1), expected, "nonlocal credit address")
        report = bits(packed, m.readouts[0], 5).reshape(n, m.actions, m.targets, BINS)
        if not zero:
            verify_bank(a, i, packed, expected, sensory, report, lesion == "frozen",
                        lesion == "no_credit", arrest)
        require(not (report[..., 1:] > report[..., :-1]).any(), "non-ordinal forecast")
        banks.append(report.sum(-1, dtype=np.uint8))
    local = np.concatenate(banks[:3], axis=2)
    split = np.concatenate((banks[4][:, np.arange(9)//3], banks[1],
                            banks[5][:, np.arange(9) % 3]), axis=2)
    candidates = np.stack([local, banks[3], split], axis=2)
    committed = np.stack([bits(packed, r[k+".prediction"], PREDICT).reshape(n, TARGETS, BINS)
                          for k in PATHS], axis=1)
    predicted = candidates[np.arange(n), action]
    same(committed, predicted[..., None] > np.arange(BINS), "read differs from commitment")
    route = PATHS.index(a.pathway)
    expected = np.zeros((n, TARGETS), bool)
    if lesion != "no_expectation":
        expected[1:] = committed[:-1, route, :, 1]
    change = sensory[:, :TARGETS].astype(int) - expected
    up = bits(packed, r[a.pathway+".unexpected"], 1)
    down = bits(packed, r[a.pathway+".omitted"], 1)
    same(up, change > 0, "unexpected")
    same(down, change < 0, "omitted")
    residual = bits(packed, r[a.pathway+".disturbance"], 2)
    same(residual, up[:, 2:4] | up[:, 6:8] | down[:, [1, 0]], "signed correction")
    return dict(goal=goal, choice=choice, command=raw.astype(np.int8),
                cues=address.astype(np.int8), afferent=sensory, prediction=predicted,
                alternatives=candidates, disturbance=residual)


def assess(rail, both, passive, tapes, goal):
    """Last dimensions are substeps. Crossed tapes contain both physical signs.

    rail[..., 0:3, :] is sham, negative and positive. tapes[..., i, j, :]
    gives the complete response to physical force i under command sequence j.
    """
    require(rail.shape[-2:] == (3, 500) and tapes.shape == rail.shape[:-2]+(2, 2, 500)
            and passive.shape == rail[..., 1:, :].shape
            and both.shape == rail.shape, "incomplete perturbation")
    require(np.isin(both, (0, 1)).all() and np.isin(goal, (-1, 0, 1)).all(),
            "invalid contact or direction")
    require(np.broadcast_shapes(goal.shape, rail.shape[:-2]) == rail.shape[:-2],
            "invalid direction shape")
    require(np.isfinite(rail).all() and np.isfinite(tapes).all() and np.isfinite(passive).all(),
            "nonfinite perturbation")
    for j in range(2):
        same(tapes[..., j, j, :], rail[..., j+1, :], "same-sign replay changed position")
    target = rail[..., 0, None, :]
    H = -1000*np.abs(tapes-target[..., None, :])[..., 50:].mean(-1)
    signed = np.stack((H[..., 0, 0]-H[..., 0, 1], H[..., 1, 1]-H[..., 1, 0]), -1)
    displacement = 1000*(rail[..., 1:, -1]-passive[..., -1])*goal[..., None]
    err = np.abs(rail[..., 1:, :]-target)*1000
    passive_err = np.abs(passive-target)*1000
    return dict(H=H, improvement=signed, D=signed.mean(-1),
                passive_gain=(passive_err-err)[..., 50:].mean(-1),
                endpoint_error=err[..., -1], signed_mm=displacement,
                stroke=(displacement >= 8) & (both[..., 1:, :].sum(-1) >= 250))


def sensory_only(delivered):
    """Independent two-sample KT forecast from delivered afferent spikes only."""
    require(np.isin(delivered, (0, 1)).all(), "expected binary sensory input")
    n, c = delivered.shape
    idx, history = np.arange(c), np.zeros(c, np.int32)
    total, hit = np.zeros((4, c)), np.zeros((4, c))
    estimate = np.empty((n, c))
    for t, current in enumerate(delivered):
        if t:
            hit[history, idx] += current
            total[history, idx] += 1
        history = (history*2+current.astype(int)) % 4
        estimate[t] = (hit[history, idx]+.5)/(total[history, idx]+1)
    return estimate
