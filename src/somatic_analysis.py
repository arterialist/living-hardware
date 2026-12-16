"""Read-only scoring and isolated replay controls for the somatic experiment."""
import numpy as np

from neuron.streams.graph import Graph
from neuron.streams.reafference import reafference
from src.somatic_agent import (ACTIONS, BINS, FORECAST_TICK, MOTIVE_TICK, MOTOR_TICK,
                               SENSES, TICKS, afferents)

PHASES = (("birth", 0, 600), ("remap", 600, 1400), ("restore", 1400, 2000))
ANCHORS = tuple(end-240 for _, _, end in PHASES)
N = PHASES[-1][2]


def require(test, message):
    if not test:
        raise ValueError(message)


def read(packed, cells, tick):
    """Check silence at other ticks and unpack all spikes at the requested tick."""
    region = packed[:, :, cells.start//8:(cells.stop+7)//8]
    indices = slice(cells.start % 8, cells.start % 8 + len(cells))
    active = np.bitwise_or.reduce(region, axis=0)
    relevant = np.unpackbits(active, axis=1, bitorder="little")[:, indices]
    require(not relevant[np.arange(TICKS) != tick].any(), f"off-window spikes in {cells}")
    return np.unpackbits(region[:, tick], axis=1, bitorder="little")[:, indices]


def read_model(packed, body):
    n = len(packed)
    forecast = read(packed, body.predictor.forecast, FORECAST_TICK)
    forecast = forecast.reshape(n, ACTIONS, SENSES, BINS)
    require(np.all(forecast[..., 1:] <= forecast[..., :-1]), "unordered bins")
    q = forecast.sum(axis=1)
    require(q.max() <= 1, "multiple simultaneous forecasts")
    return forecast, q.sum(axis=-1).astype(np.float64)/BINS


def inspect(packed, anatomy, sensors, silent=False):
    motive = read(packed, anatomy.motive, MOTIVE_TICK)
    command = read(packed, anatomy.motor, MOTOR_TICK)
    sense = read(packed, anatomy.graph.regions["spindle"], 0)
    m = anatomy.model
    f, q = read_model(packed, m)
    for label, a in (("command", command), ("motive", motive)):
        require(np.all(a.sum(axis=1) == int(not silent)), f"nonexclusive {label}")
    require(not (f * (1-command[:, :, None, None])).any(), "noncommand forecast")
    np.testing.assert_array_equal(sense, sensors[:, :SENSES] >= 7.5)
    previous = np.zeros((len(f), SENSES, BINS), np.int16)
    previous[1:] = f[:-1].sum(axis=1)
    for sign, ids in ((1, m.positive), (-1, m.omission)):
        activity = read(packed, ids, 1).reshape(-1, SENSES, BINS)
        np.testing.assert_array_equal(activity, np.maximum(0, sign*(sense[:, :, None]-previous)))
    return motive, command, sense, q


def sensory_only(sense):
    """Independent sequential baseline. Each channel uses its previous two signs."""
    n, c = sense.shape
    idx = np.arange(c)
    nobs, hits = np.zeros((4, c)), np.zeros((4, c))
    context = np.zeros(c, int)
    p = np.zeros((n, c))
    for t, current in enumerate(sense):
        if t:
            nobs[context, idx] += 1.
            hits[context, idx] += current
        context = (2*context+current) % 4
        p[t] = (hits[context, idx]+.5)/(nobs[context, idx]+1)
    return p


def replay_motion(sense, command, *, acute=False):
    """Force an isolated copy of the action predictor using recorded inputs."""
    g = Graph()
    aff = g.sensors("sense", SENSES)
    cues = g.sensors("copy", ACTIONS)
    m = reafference(g, "body", cues, aff, period=TICKS, motor_tick=MOTOR_TICK,
                    recall_tick=MOTIVE_TICK, bins=BINS)
    x = np.zeros((len(sense), TICKS, SENSES+ACTIONS), np.float32)
    x[:, 0, :SENSES] = sense
    x[:, MOTOR_TICK, SENSES:] = command
    if acute:
        engine = g.compile()
        alternate = []
        begin = 0
        for start in ANCHORS:
            engine.run(x[begin:start].reshape(-1, x.shape[-1]))
            for t in range(start, start+16):
                rotated = x[t].copy()
                rotated[MOTOR_TICK, SENSES:] = np.roll(command[t], 1)
                trial = engine.branch().run(rotated)
                response = read_model(trial.packed[None], m)[1][0]
                sham = engine.branch().run(x[t])
                factual = engine.run(x[t])
                np.testing.assert_array_equal(sham.packed, factual.packed)
                alternate.append((response, read_model(factual.packed[None], m)[1][0]))
            begin = start+16
        return np.stack(alternate)
    out = g.compile().run(x.reshape(-1, x.shape[-1])).packed
    return read_model(out.reshape(len(sense), TICKS, -1), m)[1]


def shuffle_controls(sense, command, q, posture, seed):
    np.testing.assert_array_equal(replay_motion(sense, command), q)
    rng = np.random.default_rng(seed+12000)
    local, matched = (np.arange(len(q)) for _ in range(2))
    # Pre-movement posture and the preceding receptor volley are observers.
    # Never expose these strata to the intact network.
    for _, start, end in PHASES:
        for lo in range(start, end, 32):
            hi = min(lo+32, end)
            local[lo:hi] = rng.permutation(np.arange(lo, hi))
        groups = {}
        for t in range(start, end):
            pre = (np.floor(posture[t]/.5).astype(np.int32).tobytes(), sense[t].tobytes())
            groups.setdefault(pre, []).append(t)
        for group in groups.values():
            matched[group] = rng.permutation(group)
    out = {"acute": replay_motion(sense, command, acute=True)}
    times = [t+i for t in ANCHORS for i in range(16)]
    np.testing.assert_array_equal(out["acute"][:, 1], q[times])
    for k, index in (("local", local), ("matched", matched)):
        out[k] = replay_motion(sense, command[index])
        out[k+"_order"] = index
        out[k+"_changed"] = (command[index] != command).any(axis=1)
    return out


def windows():
    for phase, start, end in PHASES:
        yield phase+"_early", slice(start, start+80)
        yield phase+"_late", slice(end-240, end)
        yield phase+"_all", slice(start, end)


def performance(motive, command, sense, predictions, observed, controls=None):
    """All windows use the physical outcome after the command in that row."""
    y = observed.astype(float)
    p = sensory_only(sense)
    success = (motive*y).sum(axis=1)
    result = {}
    for window, r in windows():
        rates = y[r].mean(axis=1)
        errors = {"prediction": predictions, "silence": np.zeros_like(y),
                  "sensory": p, "persistence": sense}
        result[window] = d = dict(n=len(success[r]), hits=int(success[r].sum()),
            hit_rate=float(success[r].mean()), response=float(rates.mean()),
            specificity=float((success[r]-rates).mean()),
            commands=command[r].sum(axis=0).tolist(), motives=motive[r].sum(axis=0).tolist(),
            outcomes=y[r].sum(axis=0).astype(int).tolist())
        if controls is not None:
            for k in ("local", "matched"):
                errors[k] = controls[k]
                changed = controls[k+"_changed"][r]
                d[k+"_n"] = int(changed.sum())
                for label, values in ((k, controls[k]), (k+"_intact", predictions)):
                    d[label+"_changed_mse"] = (float(np.mean((values[r][changed]-y[r][changed])**2))
                                                if changed.any() else None)
        d["mse"] = {k: float(np.mean((v[r]-y[r])**2)) for k, v in errors.items()}
    return result


def test_acute(anatomy, sensors, expected):
    """Paired mature-state intervention. The original input history stays fixed."""
    source = anatomy.graph.compile()
    i = 0
    results = []
    for t in ANCHORS:
        source.run(sensors[i:t], TICKS)
        sham = source.branch()
        cut = source.cut_branch(anatomy.return_ports)
        x = sensors[t:t+32]
        a = sham.run(x, TICKS)
        b = cut.run(x, TICKS)
        np.testing.assert_array_equal(a.packed.reshape(32, TICKS, -1), expected[t:t+32])
        diff = (a.packed != b.packed).any(axis=1)
        changed = (a.spikes(anatomy.motor) != b.spikes(anatomy.motor)).any(axis=1)
        require(not diff[:6].any(), "cut before projection")
        i = t
        results.append(dict(turn=t, changes=int(changed.sum()),
                            first=int(np.argmax(diff)) if diff.any() else None,
                            first_motor=int(np.argmax(changed)) if changed.any() else None,
                            cut_packed=b.packed))
    return results


def response_on_branch(engine, anatomy, delta):
    """Deliver only the measured change to an isolated post-command brain."""
    x = np.r_[afferents(delta), 0.]
    sample = engine.branch().run(x[None, :], TICKS)
    m = anatomy.model
    return np.stack([sample.spikes(ids)[1].reshape(SENSES, BINS).sum(axis=1)
                     for ids in (m.positive, m.omission)]).astype(float)/BINS
