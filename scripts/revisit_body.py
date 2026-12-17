"""Counterfactual physical trials. These cannot influence any autonomous life."""
from collections import defaultdict

import numpy as np

from scripts.armature_trace import Trace, equal, identifier, snapshot
from scripts.initiative_effect import check_branch, leads, mechanical, pointers, twin, unchanged
from scripts.initiative_trace import currents, integrity
from scripts.armature_trace import inspect
from scripts.revisit_plan import calendar
from src.indicator_body import check
from src.initiative import PAUSE, PERIOD, HORIZON

PHYSICAL = ("steps", "contacts", "multiple", "simultaneous", "key_limit", "support_clipped",
            "peak_normal", "pressure_error", "impulse", "clearance", "speed", "moment",
            "absolute_work", "drive_integral", "filter_error", "motion_error", "net_work")
EFFECTS = ("active_rows", "active_peak_at", "active_peak", "tail_rows", "tail_peak_at",
           "tail_peak", "yaw_impulse", "wrist_impulse", "yaw_command", "wrist_command",
           *(f"key{i}_first" for i in range(4)), *(f"key{i}_impulse" for i in range(4)))
DOSES = ("factual", "omission", "full0", "full1", "full2", "full3",
         "brief0", "brief1", "brief2", "brief3")


def check_life(body, raw, w):
    physical = inspect(body, raw, w.motor, w.coils)
    integrity(physical)
    equal(currents(raw, w), raw["x"], "wrong source or sensor latch")
    return physical


def onsets(raw, w, body):
    entries = []
    for t, end, action in zip(raw["starts"], raw["ends"], raw["actions"], strict=True):
        r = dict(start=int(t), end=int(end), candidate=int(action))
        if action != PAUSE:
            key, channel = leads(w)[action]
            r.update(key=key, lead=channel)
        entries.append(r)
    mechanical(entries, w, body, raw)
    return entries


def interval(t):
    q = 1+PERIOD*((t-10)//PERIOD)
    check(t >= 10 and q+9 <= t <= q+32, "probe origin")
    return q, q+HORIZON


def commands(factual):
    check(136 <= len(factual) <= 159 and factual.shape[1:] == (4,), "physical duration")
    yield factual
    yield np.zeros_like(factual)
    for width in (len(factual), 128):
        for i in range(4):
            case = np.zeros_like(factual)
            case[:width, i] = 1
            yield case


def forces(body, trial, measures):
    """Peak offsets are relative to anchor. -1 means the span was not observed."""
    active = np.flatnonzero(trial["motor"].any(1))
    load = trial["samples"][:, 14]
    tail = np.arange(active[-1]+1, len(load)) if len(active) else np.empty(0, int)

    def peak(indices):
        if not len(indices):
            return [0, -1, -1.]
        t = indices[np.argmax(load[indices])]
        return [len(indices), t, load[t]]

    contact = trial["contacts"]
    key = np.where(contact[:, 1] == body.tip, contact[:, 2], contact[:, 1])
    first = [int(contact[(key == k) & (contact[:, 3] > 0), 0].min(initial=len(load)))
             for k in body.keys]
    return [*peak(active), *peak(tail), *measures["applied_signed"], *measures["command_signed"],
            *[t if t < len(load) else -1 for t in first], *measures["normal_by_key"]]


def _measure(body, raw, w, t, a, dirty, result):
    q, end = interval(t)
    x = slice(t, end)
    local = raw["linked"][x]
    ext = raw["external"][x]
    routed = np.array([w.coils.index(k) for k in w.dials])
    offline = ~local[:, routed].any(0)
    columns = [10+k for k in w.dials]
    truth, initial = None, snapshot(body)
    stats, marks, angles, hashes, effects = [], [], [], [], []
    dirty["probe"] = np.array([t, a, q, end])
    for j, drive in enumerate(commands(raw["motor"][x])):
        dirty["index"] = np.array([j])
        trial = twin(body, drive, local, ext, dirty, "replica")
        equal(trial["start"], initial, "wrong branch origin")
        equal(snapshot(body), initial, "branch changed parent")
        if not j:
            unchanged(raw, trial, t, end)
            truth = trial
        measures = check_branch(body, trial, w)
        bits = pointers(trial["samples"], w)
        positions = trial["samples"][:, columns]
        if not j:
            reference, original = bits, positions
            if a == PAUSE:
                check(not drive.any(), "active motor on pause")
            elif a >= 0:
                check(drive[0, a] and not np.delete(drive, a, axis=1).any(),
                      "wrong effective command")
        else:
            equal(bits[:, offline], reference[:, offline], "effect on external dial")
            if j == 1 and a == PAUSE:
                equal(trial["samples"], truth["samples"], "effect during pause")
        residual = np.max(np.abs(positions[:, offline]-original[:, offline]), initial=0.)
        check(residual <= 1e-11, "distant mechanical residual")
        stats.append([*(measures[k] for k in PHYSICAL), residual])
        effects.append(forces(body, trial, measures))
        marks.append(bits[-1])
        angles.append(positions[-1])
        hashes.append(np.frombuffer(bytes.fromhex(identifier(trial)), np.uint8))
    result["anchor"].append([t, a, q, end])
    result["measures"].append(stats)
    result["outcomes"].append(marks)
    result["angles"].append(angles)
    result["effects"].append(effects)
    result["physical_sha"].append(hashes)
    dirty.clear()
    return end, truth["end"]


def panel(w, origin, raw, boundaries, dirty, requested=None):
    """Replay a physical parent in chronological order with independent branches.

    requested is used only for small mechanical unit fixtures.
    """
    n = len(raw["motor"])
    events = [(int(t), int(a)) for t, a in zip(raw["starts"], raw["actions"], strict=True)
              if interval(int(t))[1] < n]
    grid = list(calendar(boundaries) if requested is None else requested)
    anchors = defaultdict(list)
    for t, a in events + [(int(t), -1) for t in grid]:
        check(10 <= t < interval(t)[1] < n, "incomplete panel anchor")
        anchors[t].append(a)
    body = origin.branch()
    parent = Trace(body, n)
    waiting, result = defaultdict(list), defaultdict(list)
    try:
        for t in range(n):
            if t in anchors:
                for a in anchors[t]:
                    end, snapshot_at_end = _measure(body, raw, w, t, a, dirty, result)
                    waiting[end].append(snapshot_at_end)
            body.step(raw["motor"][t], raw["linked"][t], raw["external"][t])
            parent.measure(body)
            for values in waiting.pop(t+1, ()):
                equal(snapshot(body), values, "lost pending dynamics")
        for k, v in parent.finish(body).items():
            equal(v, raw[k], "parent replay "+k)
        check(not waiting, "unchecked physical endpoint")
    except BaseException:
        dirty.update(replay_at=np.array([parent.count]), partial_parent=parent.samples[:parent.count],
                     partial_contacts=np.array(parent.contacts), current=snapshot(body))
        raise
    arrays = {k: np.asarray(v) for k, v in result.items()}
    check(len(arrays["anchor"]) == len(events)+len(grid), "panel size")
    audit_panel(raw, w, arrays, grid)
    return arrays


def audit_panel(raw, w, records, grid):
    anchors = records["anchor"]
    n = len(raw["motor"])
    expected = sorted([(int(t), int(a), *interval(int(t))) for t, a in
                       zip(raw["starts"], raw["actions"], strict=True) if interval(int(t))[1] < n]
                      + [(int(t), -1, *interval(int(t))) for t in grid],
                      key=lambda row: row[0])
    equal(anchors, expected, "physical panel inventory")
    k = len(expected)
    bits = records["outcomes"]
    check(bits.dtype == np.uint8 and bits.shape == (k, len(DOSES), 4)
          and np.isin(bits, (0, 1)).all(), "invalid branch outcome")
    check(records["physical_sha"].shape == (k, len(DOSES), 32)
          and records["physical_sha"].dtype == np.uint8, "branch digest")
    angles = records["angles"]
    from src.indicator_body import COUNT
    check(angles.dtype == np.float64 and angles.shape == bits.shape and np.isfinite(angles).all(),
          "branch measurement")
    equal(np.rint(angles/COUNT) >= 79, bits, "dial threshold")
    stats = records["measures"]
    check(stats.shape == (k, len(DOSES), len(PHYSICAL)+1) and np.isfinite(stats).all(),
          "branch statistics")
    equal(stats[:, :, 0], np.broadcast_to((anchors[:, 3]-anchors[:, 0])[:, None], (k, 10)),
          "branch duration")
    equal(bits[:, 0], pointers(raw["samples"][anchors[:, 3]-1], w), "actual future")
    equal(angles[:, 0], raw["samples"][anchors[:, 3]-1][:, [10+i for i in w.dials]],
          "wrong factual angle")
    pause = anchors[:, 1] == PAUSE
    equal(angles[pause, 0], angles[pause, 1], "omitted pause")
    audit_envelope(records, raw["linked"], w)


def audit_envelope(records, linked, w):
    """Detect structural failures here. Numerical provenance requires exact replay."""
    t, _, _, end = records["anchor"].T
    k = len(t)
    s = records["measures"]
    effects = records["effects"]
    check(effects.shape == (k, 10, len(EFFECTS)) and np.isfinite(effects).all()
          and s.shape == (k, 10, len(PHYSICAL)+1) and np.isfinite(s).all(),
          "branch dimensions")
    check((s[:, :, :PHYSICAL.index("net_work")] >= 0.).all() and (s[:, :, -1] >= 0.).all()
          and (s[:, :, -1] <= 1e-11).all(), "branch signs or distant motion")
    for key, bound in (("pressure_error", 1e-10), ("motion_error", 1e-12),
                       ("filter_error", 1e-12), ("moment", 3.5)):
        check((s[:, :, PHYSICAL.index(key)] <= bound).all(), "branch "+key)
    check((s[:, :, PHYSICAL.index("clearance")] > 0).all(), "lost clearance")
    duration = (end-t)[:, None]
    equal(effects[:, 2:6, 0], np.broadcast_to(duration, (k, 4)), "full current width")
    check((effects[:, 6:, 0] == 128).all() and (effects[:, 1, 0] == 0).all()
          and (effects[:, 6:, 3] == duration-128).all() and (effects[:, 2:6, 3] == 0).all(),
          "dose width")
    for offset in (0, 3):
        n, at, peak = np.moveaxis(effects[:, :, offset:offset+3], -1, 0)
        missing = n == 0
        check(((0 <= n) & (n <= duration)).all()
              and ((at[missing] == -1) & (peak[missing] == -1)).all()
              and (peak[~missing] >= 0.).all() and (at[~missing] >= 0).all()
              and (at < duration).all(), "measured spans")
    check((effects[:, :, 14:] >= 0).all(), "negative impulse")
    routed = [w.coils.index(k) for k in w.dials]
    off = np.array([~linked[a:b].any(0)[routed] for a, b in zip(t, end)])
    y = records["outcomes"]
    check(not np.any((y != y[:, :1]) & off[:, None, :]), "changed an external pointer")
    check((np.abs(records["angles"]-records["angles"][:, :1])*off[:, None] <= 1e-11).all(),
          "external angle changed")
