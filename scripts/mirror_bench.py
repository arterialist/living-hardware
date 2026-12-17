"""Isolated chronological comparators for the mirror study."""
import numpy as np

from scripts.mirror_plan import CABLES, sign_map
from scripts.revisit_bench import NAMES, forecasts
from src.indicator_body import check
from src.initiative_audit import equal

PROBES = (*NAMES, "wiring")
SIDES = ("ideal_fit", "empirical_fit", "persistent", "activity", "motion", "energy")
WIRING = np.array([sign_map(c)+(4,) for c in CABLES])
EXPECTED = np.eye(5, 4)[WIRING]


def association(inputs, starts, selected, series):
    """A competing causal observer with prior knowledge of the apparatus family.

    Fit eight signed wiring hypotheses per bank to the same matured
    action-outcome pairs. None of this code has an effect on PAULA.
    """
    cost = np.zeros((2, len(EXPECTED)))
    x = np.zeros((5, 2, 4))
    n = np.zeros((5, 1, 1))
    prior = np.zeros((2, 4))
    switches = np.zeros(2)
    speed = np.zeros(2)
    activity = np.zeros(2)
    energy = np.zeros(2)
    answered = np.zeros((len(starts), 8))
    rivals = np.zeros((len(series), len(SIDES), 2))
    seen = dict(zip(starts, range(len(starts)), strict=True))
    for i, event in enumerate(series):
        y = event.reshape(2, 4).astype(float)
        if i-7 in seen:
            a = selected[seen[i-7]]
            cost += np.square(EXPECTED[None, :, a, :]-y[:, None]).sum(2)
            x[a] += y
            n[a] += 1
        mean = (x+.5)/(n+1)
        empirical = (np.square(2*mean-1)*n).sum((0, 2))
        switches += (prior != y).sum(1)
        activity += y.sum(1)
        current = inputs[24*i+1, :8].reshape(2, 4)
        speed += abs(current-inputs[24*i, :8].reshape(2, 4)).sum(1)
        energy += np.square(current).sum(1)
        rivals[i] = -cost.min(1), empirical, -switches, activity, speed, energy
        prior = y
        if i in seen:
            likelihood = np.exp(-2*(cost-cost.min(1, keepdims=True)))
            likelihood /= likelihood.sum(1, keepdims=True)
            prediction = np.einsum("bk,kaj->abj", likelihood, EXPECTED)
            r = seen[i]
            answered[r] = prediction[selected[r]].ravel()
    return answered, rivals


def measure(p, z, sig):
    check(p.variant == "intact", "wrong timing")
    y = z.currents[1::24, :8] >= 9.0625
    i, a = np.nonzero(sig.choices)
    raw = [forecasts(y[:, k:k+4], sig.forecast[:, :, k:k+4], i, a) for k in (0, 4)]
    out = np.concatenate(raw, axis=-1)
    equal(out[:, 0], out[:, 1], "matched update recurrence")
    equal(sig.effects[i], y[i+7], "matched outcome")
    other, rivals = association(z.currents, i, a, y)
    prediction = np.concatenate((out, other[:, None, :]), axis=1)
    check(np.isfinite(prediction).all() and (prediction >= 0.).all() and
          (prediction <= 1.+1e-14).all() and np.isfinite(rivals).all(), "rival domain")
    return dict(issue=i, competitor=prediction, rival_gate=rivals)
