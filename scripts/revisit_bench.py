"""External forecasts, never available to a subject's graph or actuators."""
from collections import deque

import numpy as np

from scripts.armature_trace import equal
from src.indicator_body import check
from src.initiative import HORIZON, PERIOD
from src.revisit import Revisit

LAG = HORIZON//PERIOD
NAMES = ("agent", "identity", "zero", "half", "persistence", "last", "recent4",
         "action", "context", "fast", "slow", "slow_rounded", "clock", "clock_action", "mix")
BINS = (np.arange(8)+.5)/8


def rounded(estimate):
    return (estimate[..., None] >= BINS).sum(-1)/8


def keys(i, dial, bit, code, number):
    parts = [("dial", dial)]
    for k in (bit, code, number, i % 8):
        parts.append((*parts[-1], int(k)))
    return parts


def conditioned(d, a, v):
    return [("act", d, a), ("act5", d, a, v[2][-1]), ("act1", d, a, v[1][-1])]


def smooth(history, context, p):
    for key in context:
        s, n = history.get(key, (0, 0))
        p = (s+4*p)/(n+4)
    return p


def update(history, context, bit):
    for key in context:
        s, n = history.get(key, (0, 0))
        history[key] = (s+int(bit), n+1)


def frequency(history, context):
    s, n = history.get(context, (0, 0))
    return (s+.5)/(n+1)


class Rivals:
    """One independent chronological record per life."""

    def __init__(self):
        self.fast = np.full((5, 4), .5)
        self.slow = self.fast.copy()
        self.wfast, self.wslow = self.fast*(3/4), self.slow*(15/16)
        self.recent = [deque(maxlen=4) for _ in range(5)]
        self.hist = {}
        self.code = np.zeros(4, int)
        self.weights = np.full((len(NAMES)-3, 4), 1./(len(NAMES)-3))

    def settle(self, contexts, a, base, y):
        for d, k in enumerate(contexts):
            update(self.hist, k, y[d])
            if a is not None:
                update(self.hist, conditioned(d, a, k), y[d])
        if a is None:
            return
        self.recent[a].append(y.copy())
        for eta, w, v in ((1/4, self.wfast, self.fast), (1/16, self.wslow, self.slow)):
            w[a] += eta*((2-eta)*y-w[a])
            v[a] = w[a]
            w[a] -= eta*w[a]
        self.weights *= np.exp(-2*np.square(base-y))
        self.weights /= self.weights.sum(axis=0)
        self.weights *= 1023/1024
        self.weights += 1/(1024*len(self.weights))

    def issue(self, i, y):
        self.code = (2*self.code+y) % 32
        n_high = int(y.sum())
        context = [keys(i, d, y[d], self.code[d], n_high) for d in range(4)]
        clock = [smooth(self.hist, v[1:], frequency(self.hist, v[0])) for v in context]
        avg = np.full(4, .5)
        bases = []
        for a in range(5):
            previous = self.recent[a]
            last = previous[-1] if previous else avg
            recent4 = np.mean(previous, axis=0) if previous else avg
            act = [conditioned(d, a, v) for d, v in enumerate(context)]
            local = [smooth(self.hist, v[:2], clock[d]) for d, v in enumerate(act)]
            by_action = [frequency(self.hist, v[0]) for v in act]
            initial = [frequency(self.hist, v[2]) for v in act]
            bases.append(np.stack([np.zeros(4), avg, y, last, recent4, by_action, initial,
                                   self.fast[a], self.slow[a], rounded(self.slow[a]), clock, local]))
        return context, np.stack(bases)


def forecasts(dial_bits, report, anchors, candidates):
    """Settle mature observations and issue the next set for every candidate.

    Index the issued forecasts by the realized movement only after constructing
    all five forecasts. Use a cached forecast for each subsequent mixture update.
    """
    count = len(dial_bits)
    check(dial_bits.shape == (count, 4) and np.isin(dial_bits, (0, 1)).all() and
          len(candidates) == len(anchors) and (np.diff(anchors) >= LAG).all()
          and (anchors >= 0).all() and (anchors+LAG < count).all()
          and np.isin(candidates, np.arange(5)).all(), "forecast origins")
    decisions = dict(zip(anchors, candidates, strict=True))
    agent, pending, issued = Rivals(), deque(), []
    for i, y in enumerate(dial_bits):
        if i >= LAG:
            agent.settle(*pending.popleft(), y)
        if i+LAG >= count:
            continue
        contexts, all_actions = agent.issue(i, y)
        mix = (agent.weights[None]*all_actions).sum(axis=1)
        identity = rounded(agent.fast)
        a = decisions.get(i)
        base = None
        if a is not None:
            base = all_actions[a]
            issued.append(np.vstack([report[i, a]/8, identity[a], base, mix[a]]))
        pending.append((contexts, a, base))
    check(not pending, "lost forecast")
    out = np.asarray(issued, float).reshape(len(anchors), len(NAMES), 4)
    check(np.isfinite(out).all() and ((0 <= out) & (out <= 1)).all(),
          "invalid external forecast")
    return out


def measure(p, raw, state):
    a = (raw["starts"]-10)//PERIOD
    covered = a+LAG < len(state.readings)
    equal(covered, (a+LAG)*PERIOD+1 < len(raw["x"]), "forecast window")
    i = a[covered]
    choice = raw["actions"][covered]
    q = state.ticks[i]
    check(np.all(q+4 < raw["starts"][covered]), "forecast follows choice")
    out = forecasts(state.readings, state.forecasts, i, choice)
    if isinstance(p, Revisit) and p.variant == "intact":
        equal(out[:, 0], out[:, 1], "fast identity")
    return dict(issue=i, prediction=out, target=state.readings[i+LAG])
