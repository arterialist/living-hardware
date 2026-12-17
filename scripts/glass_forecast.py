"""Mask-free intervention and prediction observers. No model uses their outputs."""
import numpy as np

from scripts.glass_plan import CONTRASTS, DELAY, FRAMES, PULSE, RATE, TIMES, queries
from src.indicator_body import check
from src.initiative_audit import equal

BASES = ("persistence", "frequency", "action", "last", "recent", "clock", "antagonist")
METHODS = ("forecast", "graded", *BASES, "mixture")
VIEWS = ("forecast", "graded", "action", "shared")
STRATA = ("all", "positive", "change")
LEFT, RIGHT = np.asarray(CONTRASTS).T


def chronological(sig, frames):
    """Evaluate before each choice, learning the outcome of the previous paid event first."""
    y = (frames.reshape(len(frames), -1) >= 128).astype(float)
    check(len(y) == 3*FRAMES, "bad series")
    width = y.shape[1]
    si, a = np.nonzero(sig.starts)
    i = (si-10)//RATE
    equal(sig.credit[DELAY:], _choice(i, a, len(y))[:-DELAY], "paid schedule")
    check(np.max(np.bincount(i), initial=0) <= 1, "ambiguous choice")
    op = dict(zip(i, a, strict=True))
    sums = np.zeros((5, width))
    counts = np.zeros((5, 1))
    last = np.full_like(sums, .5)
    v = last.copy()
    tick_sums = np.zeros((8, width))
    total = np.zeros(width)
    recent = np.zeros(width)
    scores = np.zeros(len(BASES))
    pending = {}
    estimates, events, errors, sizes = [], [], [], []
    for k, actual in enumerate(y):
        if k-DELAY in op:
            prior = op[k-DELAY]
            sums[prior] += actual
            counts[prior] += 1
            last[prior] = actual
            v[prior] = (49*v[prior]+15*actual)/64
            if k in pending:
                scores += np.square(pending.pop(k)-actual).sum(1)/8
        total += actual
        recent += actual
        if k >= 12:
            recent -= y[k-12]
        tick_sums[k % 8] += actual
        if k % 50 and k not in op:
            continue
        empirical = (sums+.5)/(counts+1)
        if k % 50 == 0:
            estimates.append(np.stack((sig.forecast[k, :4], v[:4], empirical[:4])))
        if k not in op:
            continue
        j = op[k]
        m = k+DELAY
        phase = m % 8
        background = (total+.5)/(k+2)
        clock = (tick_sums[phase]+4*background)/(4+(k-phase)//8+1)
        options = np.stack((actual, background, empirical[j], last[j], recent/min(k+1, 12),
                            clock, empirical[j ^ 1 if j < 4 else j]))
        pending[m] = options
        if m//FRAMES != k//FRAMES:
            continue
        w = np.exp(scores.min()-scores)
        mixture = (w/w.sum()) @ options
        preds = np.vstack((sig.forecast[k, j], v[j], options, mixture))
        # The arriving image may only be used for scoring here.
        y_next = y[m]
        masks = np.stack((np.ones(width), y_next, y_next != actual))
        errors.append(np.square(preds-y_next) @ masks.T)
        sizes.append(masks.sum(1))
        events.append((k, j))
    return dict(estimates=np.array(estimates), events=np.array(events, np.int32).reshape(-1, 2),
                errors=np.asarray(errors, float).reshape(-1, len(METHODS), len(STRATA)),
                sizes=np.asarray(sizes, int).reshape(-1, len(STRATA)),
                censored=np.array(len(i)-len(events), np.int32))


def _choice(i, a, n):
    starts = np.zeros((n, 5), bool)
    starts[i, a] = True
    return starts


def crossed(prediction, response):
    """Shape … by 4 commands by pixels. Return signed overlap, size and held-out skill."""
    check(prediction.shape[-2:] == response.shape[-2:] and response.shape[-2] == 4,
          "need four commands")
    d = prediction[..., LEFT, :].astype(float)-prediction[..., RIGHT, :]
    c = response[..., LEFT, :].astype(float)-response[..., RIGHT, :]
    scale = 1/np.prod(d.shape[-2:])

    def inner(u, v):
        return scale*np.einsum("...ap,...ap->...", u, v)

    dot = inner(d, c)
    power = np.broadcast_to(inner(d, d), dot.shape)
    energy = np.broadcast_to(inner(c, c), dot.shape)
    gain = 2*dot-power
    # Summing dot over all 24 label permutations gives zero.
    wrong = -2*dot/23-power
    return dict(dot=dot, power=power, energy=energy, gain=gain, permuted=wrong)


def compare(reports, panel):
    """Order preserved as frame, observer, brain, physical arm, horizon."""
    labels = queries()
    dates = panel["events"]
    check(dates.shape == (2*len(labels), 5) and dates.dtype.kind == "i"
          and (dates[:, 3] == PULSE).all() and (dates[:, 4] == -1).all(), "wrong optical dose")
    equal(dates[:, 0], labels.repeat(2)*RATE+10, "wrong start time")
    equal(dates[:, 2], labels.repeat(2), "wrong mechanical timing")
    equal(dates[:, 1], np.tile([0, 1], len(labels)), "wrong mechanical side")
    images = panel["images"]
    check(images.dtype == np.uint8 and images.shape[:3] == (2*len(labels), 5, len(TIMES)),
          "unexpected instrument")
    y = images.reshape(len(labels), 2, 5, len(TIMES), -1) >= 128
    y = y[:, :, :4].transpose(0, 1, 3, 2, 4)
    pred = np.stack([r["estimates"] for r in reports], axis=2)
    mean = pred[:, 0:1].mean(axis=2, keepdims=True)
    all_views = np.concatenate((pred, np.repeat(mean, 2, axis=2)), axis=1)
    reply = crossed(all_views[:, :, :, None, None], y[:, None, None])
    check(all(r.shape == (len(labels), len(VIEWS), 2, 2, len(TIMES))
              and np.isfinite(r).all() for r in reply.values()), "invalid contrast")
    equal(reply["gain"][:, -1, 0], reply["gain"][:, -1, 1], "common view null")
    # Integer sums per observation, before taking any dyad or period means.
    # Twice a binary or shared forecast is integral. Use the same denominator
    # for the shared baseline and never infer the sign of a tie from floats.
    raw = np.stack((pred[:, 0]*2, np.repeat(2*mean[:, 0], 2, axis=1)), axis=1)
    check((raw == raw.astype(np.int64)).all(), "fractional binary signal")
    d2 = raw[:, :, :, LEFT, :].astype(np.int64)-raw[:, :, :, RIGHT, :].astype(np.int64)
    causal = y[:, :, :, LEFT, :].astype(np.int64)-y[:, :, :, RIGHT, :].astype(np.int64)
    dot2 = np.einsum("nrbap,nshap->nrbsh", d2, causal)
    power4 = (d2*d2).sum((3, 4))[:, :, :, None, None]
    reply["exact_dot2"] = dot2
    reply["exact_gain4"] = 4*dot2-power4
    reply["exact_energy"] = (causal*causal).sum((3, 4))
    locked = d2[np.arange(len(labels))//20*20, 0]
    reply["unchanged_dot2"] = np.einsum("nbap,nshap->nbsh", locked, causal)
    reply["opponent_dot2"] = np.einsum("nbap,nshap->nbsha",
                                        np.take(d2[:, 0], [0, 5], axis=2),
                                        np.take(causal, [0, 5], axis=3))
    scale = 4*len(CONTRASTS)*images.shape[-2]*images.shape[-1]
    check(np.allclose(reply["exact_gain4"]/scale, reply["gain"][:, [0, -1]],
                      rtol=0, atol=1.e-13), "scaled contrast discrepancy")
    return reply


def evidence(signals, z, panel):
    reports = [chronological(s, z.frames) for s in signals]
    results = compare(reports, panel)
    for j, item in enumerate(reports):
        for k, v in item.items():
            results[f"{k}{j}"] = v
    return results
