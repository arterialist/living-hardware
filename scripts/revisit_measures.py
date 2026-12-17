"""Preassigned outcomes on recorded lives. No interface to a running animal."""
from collections import Counter

import numpy as np

from scripts.armature_trace import equal
from scripts.initiative_effect import leads
from scripts.revisit_bench import LAG, forecasts
from scripts.revisit_body import audit_envelope, interval
from scripts.revisit_plan import N, WIDTH, WINDOW, calendar, connections
from scripts.revisit_record import afferents, message
from src.indicator_body import COUNT, check
from src.initiative_audit import bursts, shift
from src.initiative import PAUSE


def mean(x):
    return float(np.mean(x)) if len(x) else None


def totals(rows, names):
    return {k: sum(r[k] for r in rows) for k in names}


def check_record(x, job, c):
    equal(x["linked"], connections(job, c), "stored source assignment")
    check(x["packed"].dtype == np.uint8 and x["packed"].shape[0] == N, "invalid raster")
    equal(x["motor"], x["bouts"][:, :4], "wrong motor record")
    starts, actions, ends, truncated = bursts(x["bouts"])
    for k, v in zip(("starts", "actions", "ends", "truncated"),
                    (starts, actions, ends, truncated), strict=True):
        equal(x[k], v, "stored "+k)
    equal(x["window_ticks"], np.arange(1, N, 24), "inquiry clock")
    adc = afferents(x)
    equal(adc[:, -1], np.arange(N) == 0, "birth input")
    equal(x["readings"], adc[1::24, 8:12] >= 9.8125, "pointer receipts")
    check(len(x["reports"]) == len(x["readings"]) and (x["reports"] <= 8).all(),
          "stored report")
    event_rows = (starts-10)//24
    covered = event_rows+LAG < len(x["readings"])
    i = event_rows[covered]
    equal(i, x["issue"], "wrong exposure")
    equal(x["target"], x["readings"][i+LAG], "forecast target")
    equal(x["prediction"], forecasts(x["readings"], x["reports"], i, actions[covered]),
          "changed predictions")
    if job.model == "intact":
        equal(x["prediction"][:, 0], x["prediction"][:, 1], "identity control")
    first = shift(x["bouts"])
    eligible = (x["ready"] > 0) & ~x["impulse"].any(1) & ~x["bouts"].any(1)
    if "eligible" in x:
        equal(eligible, x["eligible"], "different eligibility")
    p = x["proposed"]
    admit = (p > 0) & (eligible & (p.sum(1) == 1))[:, None]
    equal(shift(admit), x["impulse"], "missed acceptance")
    equal(shift(x["impulse"]), (x["bouts"] > 0) & (first == 0), "wrong admission time")
    info = message(x["measurements"])
    check(len(info["events"]) == len(starts), "partial events")
    for j, r in enumerate(info["events"]):
        check((r["start"], r["end"], r["candidate"]) == (starts[j], ends[j], actions[j]),
              "physical event out of sequence")
    return info


def check_panel(x, c):
    events = [(int(t), int(a), *interval(t)) for t, a in
              zip(x["starts"], x["actions"], strict=True) if interval(t)[1] < N]
    grid = [(int(t), -1, *interval(t)) for t in calendar(c.boundaries)]
    expected = sorted(events+grid, key=lambda v: v[0])
    equal(x["anchor"], expected, "panel inventory")
    t, a, q, end = x["anchor"].T
    flags = x["outcomes"]
    check(flags.shape == (len(expected), 10, 4) and x["angles"].shape == flags.shape
          and np.isfinite(x["angles"]).all(), "panel shape")
    equal(np.rint(x["angles"]/COUNT) >= 79, flags, "wrong angle")
    equal(flags[:, 0], x["readings"][(end-1)//24], "unaligned outcome")
    equal(flags[a == PAUSE, 0], flags[a == PAUSE, 1], "pause effect")
    check(np.all(x["measures"][:, :, 0] == (end-t)[:, None]), "branch horizon")
    check(x["physical_sha"].shape == (len(t), 10, 32), "incomplete branch digest")
    audit_envelope(x, x["linked"], c.wiring)
    return {int(at): j for j, (at, act) in enumerate(zip(t, a)) if act != -1}


def slot_summary(x, start, stop, keys, new_axis):
    t = x["starts"]
    selected = (t >= start) & (t < stop)
    a = x["actions"][selected]
    physical = keys[a]
    k = np.bincount(physical, minlength=5).tolist()
    n = (stop-start)//WIDTH
    check(len(np.unique((t[selected]-start)//WIDTH)) == len(a) <= n, "two starts in slot")
    old = 1-new_axis
    new_count = k[2*new_axis]+k[2*new_axis+1]
    old_count = k[2*old]+k[2*old+1]
    win = slice(start-2, stop-2)
    eligible = ((x["ready"][win] > 0) & ~x["bouts"][win].any(1)
                & ~x["impulse"][win].any(1))
    prop = x["proposed"][win].sum(1)
    check(int((eligible & (prop == 1)).sum()) == len(a), "wrong eligibility")
    return dict(slots=n, signed=new_count-old_count, new=new_count, old=old_count,
                pause=k[4], empty=n-len(a), starts=k, eligible=int(eligible.sum()),
                ties=int((eligible & (prop > 1)).sum()), vetoed=int(((prop > 0) & ~eligible).sum()),
                ongoing=int(x["bouts"][start-1].any() and x["bouts"][start].any()),
                unready=int((x["ready"][win] == 0).sum()))


def stage(x, c, boundary, new_axis, indices, job):
    """Both reciprocal trajectories use the same physical axis labels."""
    b = c.boundaries[boundary]
    w = c.wiring
    end = b+WINDOW
    keys = np.array([r[0] for r in leads(w)]+[PAUSE])
    t, a = x["starts"], x["actions"]
    window = (t >= b) & (t < end)
    wait, effective, loss = [], [], []
    i = (b-8)//24
    n = np.arange(i+1, 1+(end-1-8)//24)
    for k in range(4):
        motor = int(np.flatnonzero(keys == k)[0])
        channel = leads(w)[motor][1]
        ticks = t[window & (a == motor)]
        if k//2 == new_axis:
            wait.append(int(ticks[0]-b) if len(ticks) else WINDOW)
            if indices is not None:
                probe = x["outcomes"][[indices[j] for j in ticks]]
                worked = ticks[(probe[:, 0, channel] == 1) & (probe[:, 1, channel] == 0)]
                effective.append(int(worked[0]-b) if len(worked) else WINDOW)
        elif job.model in ("intact", "slow", "common_recovery", "slow_common_recovery"):
            before = int(x["gain"][i, motor])
            hits = n[x["gain"][n, motor] == 0]
            drop = int(hits[0]*24+8) if len(hits) else end
            own = t[a == motor]
            paid = (own-10)//24*24+171
            due = (paid >= b) & (paid < drop)
            last = int(hits[0]) if len(hits) else int(n[-1])
            pause = x["reports"][i:last+1, PAUSE].astype(int)
            loss.append(dict(key=k, motor=motor, gain=before,
                             wait=drop-b if before else None,
                             censored=bool(before and drop == end),
                             payments=int(due.sum()), pending=own[due & (own < b)].tolist(),
                             dispatched=own[(paid < b) & (paid+5 >= b)].tolist(),
                             pause_changes=int(np.any(np.diff(pause, axis=0) != 0, axis=1).sum()),
                             pause_delta=(pause[-1]-pause[0]).tolist()))
    mid = b+WINDOW//2
    return dict(early=slot_summary(x, b, mid, keys, new_axis),
                late=slot_summary(x, mid, end, keys, new_axis),
                total=slot_summary(x, b, end, keys, new_axis),
                wait=wait, effective=effective, loss=loss)


def exposure(x, c):
    t = x["starts"]
    q = 1+24*((t-10)//24)
    rows = []
    for low, high in zip((0, *c.boundaries), (*c.boundaries, N)):
        use = (t >= low) & (t < high)
        active = x["proposed"][low:high]
        rows.append(dict(starts=np.bincount(x["actions"][use], minlength=5).tolist(),
                         ready=int(x["ready"][low:high].sum()),
                         proposed=active.sum(0).astype(int).tolist(),
                         motor=int(x["motor"][low:high].sum()),
                         ongoing=int(((t < high) & (x["ends"] > high)).sum()),
                         returned=int((use & (q+170 < N)).sum()),
                         command_cross=int((use & (x["ends"] > high)).sum()),
                         crossing=int(((q-1 < high) & (q+172 >= high)).sum()),
                         old_start_pending=int(((t < high) & (q+170 >= high)).sum()),
                         marked=int((use & (q+34 < N)).sum())))
    return rows


def vigor(x, metrics, wiring):
    """Exact nominal command integral in units of 1/6250 N m s."""
    m = metrics["physical"]
    steps = x["motor"].sum(0)
    numerator = sum(int(steps[a])*(23, 35)[key//2] for a, (key, _) in enumerate(leads(wiring)))
    measured = sum(m["command_absolute"])
    check(abs(measured-numerator/6250) <= 1e-11*max(1., measured), "command integral")
    return [int((x["actions"] < PAUSE).sum()), int(steps.sum()), m["absolute_work"], numerator]


def changes(job, c, q, t):
    at = [j for j, b in enumerate(c.boundaries) if q <= b <= t]
    return bool(at), any(job.route[j] != job.route[j+1] for j in at)


def history(job, c, t):
    """Two endings are distinct if the endpoint saw different physical paths."""
    j = 1+sum(b <= interval(int(t))[1]-1 for b in c.boundaries)
    return job.route[:j] if job.kind == "path" else job.tag


def errors(x, c):
    """Loss and sufficient statistics for matched forecast strata."""
    i = x["issue"]
    q = 1+i*24
    a = x["actions"][:len(i)]
    t = x["starts"][:len(i)]
    target = x["target"]
    loss = np.square(x["prediction"]-target[:, None])
    context = x["readings"][i]
    selected = np.zeros_like(target, dtype=bool)
    motion = a < 4
    channel = np.array([v[1] for v in leads(c.wiring)])
    selected[motion, channel[a[motion]]] = True
    b = np.asarray(c.boundaries)[None, :]
    crosses = np.any((q[:, None]-1 < b) & (b <= q[:, None]+172), axis=1)

    def risk(mask):
        full = np.broadcast_to(np.asarray(mask, bool), target.shape)
        return [int(full.sum()), int(target[full].sum()),
                loss.transpose(0, 2, 1)[full].sum(0).tolist()]

    strata = dict(all=risk(True), high=risk(target), quiet=risk(1-target),
                  move=risk(motion[:, None]), pause=risk(~motion[:, None]),
                  lead=risk(selected), other=risk(motion[:, None] & ~selected),
                  crosses=risk(crosses[:, None]), clean=risk(~crosses[:, None]),
                  initially_high=risk(context), initially_low=risk(1-context))
    for j in range(5):
        strata[f"action{j}"] = risk((a == j)[:, None])
    for j, (key, _) in enumerate(leads(c.wiring)):
        strata[f"key{key}"] = risk((a == j)[:, None])
    endpoint = np.any((q[:, None]-1 < b) & (b <= q[:, None]+167), axis=1)
    strata["endpoint_crossing"] = risk(endpoint[:, None])
    strata["credit_crossing"] = risk((crosses & ~endpoint)[:, None])
    for j in range(24):
        strata[f"phase{j}"] = risk((t % 24 == j)[:, None])
    for j, key in enumerate((0, *c.boundaries)):
        stop = (*c.boundaries, N)[j]
        strata[f"stage{j}"] = risk(((key <= t) & (t < stop))[:, None])
    count = np.array([np.count_nonzero(a[:j] == v) for j, v in enumerate(a)])
    for key, flag in (("unseen", count == 0), ("early", (count >= 1) & (count <= 3)),
                      ("later", count >= 4)):
        strata[key] = risk(flag[:, None])
    return strata


def direction_pairs(x, c, job, index):
    """Compare a local and a remote option under controlled physical attempts."""
    t, chosen, q, end = x["anchor"][index]
    k = (q-1)//24
    labels = leads(c.wiring)
    low = x["readings"][k] == 0
    y = x["outcomes"][index]
    score = x["reports"][k].astype(int)
    mapping = np.array([r[1] for r in labels])
    motor = score[np.arange(4), mapping]
    differential = motor-score[PAUSE, mapping]
    j = (mapping+1) % 4 if job.model == "rotate_pause" else mapping
    wired = motor-score[PAUSE, j]
    gain = x["gain"][k].astype(int)
    local, remote = [], []
    for a, (key, dial) in enumerate(labels):
        if low[dial] and y[2+a, dial] and y[6+a, dial]:
            route = x["linked"][t:end, key]
            if route.all() and y[1, dial] == 0:
                local.append(a)
            elif not route.any() and y[1, dial] == 1:
                remote.append(a)
    values = []
    calendar_edge, switched = changes(job, c, q, t)
    for a in local:
        for b in remote:
            values.append(dict(choice=int(chosen == a)-int(chosen == b),
                               relative=float(differential[a]-differential[b])/8,
                               wired=float(wired[a]-wired[b])/8, gain=int(gain[a]-gain[b]),
                               matched=bool(abs(motor[a]-motor[b]) <= 1),
                               crossed=calendar_edge, switched=switched))
    return values


def average_pairs(rows):
    """Each qualifying onset has unit weight even if it contributes four pairs."""
    output = {}
    for tag in ("full", "matched"):
        pairs = [[r for r in group if tag == "full" or r["matched"]] for group in rows]
        used = [x for x in pairs if x]
        output[tag] = {k: mean([mean([r[k] for r in group]) for group in used])
                       for k in ("choice", "relative", "wired", "gain")}
        output[tag].update(n=len(used), pairs=sum(map(len, used)),
                           crossed=sum(group[0]["crossed"] for group in used),
                           switched=sum(group[0]["switched"] for group in used))
    return output


def omissions(x, job, c, info, indices, seen, pairs):
    """Retain all observations. Only the first copy of a realized path counts."""
    w = c.wiring
    events = []
    for record in info["events"]:
        t = record["start"]
        if t not in indices:
            check(interval(t)[1] >= N, "missing observed onset")
            continue
        r = indices[t]
        q, end = interval(t)
        ident = (history(job, c, t), t)
        unique = ident not in seen
        if unique:
            seen.add(ident)
            if job.kind == "path" and job.model in ("intact", "rotate_pause"):
                pairs.append(direction_pairs(x, c, job, r))
        a = record["candidate"]
        if a == PAUSE:
            continue
        key, dial = leads(w)[a]
        route = x["linked"][t:end, key]
        status = "local" if route.all() else ("external" if not route.any() else "straddling")
        factual, withheld = (int(v) for v in x["outcomes"][r, :2, dial])
        contact = record["on_target"]
        unloaded = not (record["loaded_before_start"] or record["loaded_at_start"])
        fresh = unloaded and contact is not None and contact > 0
        after, during = record["after"], record["peak"]
        events.append(dict(route=status, key=key, motor=a, axis=key//2, start=t, new=unique,
                           slot=ident[0], pulse=record["end"]-t, right=record["end"] == N,
                           context=int(x["readings"][(q-1)//24, dial]),
                           fresh=fresh, unloaded=unloaded, effect=factual-withheld,
                           outcome=str(factual)+str(withheld), other=record["other_key"],
                           during=during["load"], after=None if after is None else after["load"],
                           after_right=bool(record == info["events"][-1]),
                           lead=int(x["reports"][(q-1)//24, a, dial])))
    return events


def efficacy(events, axis):
    rows = [r for r in events if r["new"] and r["axis"] == axis and r["route"] == "local"]
    n = len(rows)
    fresh = sum(r["fresh"] for r in rows)
    effect = sum(r["effect"] > 0 for r in rows)
    return dict(n=n, fresh=fresh, effect=effect, unloaded=sum(r["unloaded"] for r in rows),
                other=sum(r["other"] for r in rows), high=sum(r["context"] for r in rows),
                censored=sum(r["right"] for r in rows),
                outcomes=dict(Counter(r["outcome"] for r in rows)),
                passed=n >= 10 and min(fresh, effect)*5 >= n*4)


def opportunities(x, c):
    """Standard doses indexed by motor lead. Calendar and self-selected kept apart."""
    point = x["anchor"]
    y = x["outcomes"].astype(int)
    endpoints = np.array([r[1] for r in leads(c.wiring)])
    motion = np.arange(4)
    silence = y[:, 1, endpoints]
    salience = y[:, 2+motion, endpoints]
    short = y[:, 6+motion, endpoints]
    results = {}
    for name, active in (("grid", point[:, 1] < 0), ("chosen", point[:, 1] >= 0),
                         ("pause", point[:, 1] == PAUSE)):
        start = point[active, 0]
        issued = x["ready"][start-2] > 0
        train = x["bouts"][start].any(1) & x["bouts"][start-1].any(1)
        results[name] = dict(n=int(active.sum()), ready=int(issued.sum()), ongoing=int(train.sum()))
        for kind, table in (("off", silence), ("full", salience), ("brief", short),
                            ("loss", salience-short), ("full_effect", salience-silence),
                            ("brief_effect", short-silence)):
            results[name][kind] = table[active].sum(0).tolist()
    return results


def branch_check(x, ids, row, raster):
    """Independent read of motor identity and timing from the actual packed raster."""
    t = int(row[0])
    n = len(raster)
    parent = x["packed"][t:t+n]
    whole = np.unpackbits(raster, axis=1, bitorder="little")
    original = np.unpackbits(parent, axis=1, bitorder="little")
    fixed = [*ids["receptors"], *ids["populations"]["inquiry"]]
    equal(whole[:, fixed], original[:, fixed], "cut afferent or altered clock")
    bouts, proposals, accepted = (whole[:, ids["populations"][name]]
                                  for name in ("bout", "proposal", "accepted"))
    before = x["bouts"][t-1:t]
    equal(bouts[:2], x["bouts"][t:t+2], "interrupted commitment")
    check((bouts.sum(1) <= 1).all(), "multiple movements in a clone")
    edges = (bouts > 0) & (np.vstack((before, bouts[:-1])) == 0)
    actual = edges[2:]
    latencies, choices = np.nonzero(actual)
    def first_changed(a, b):
        hit = np.any(a != b, axis=1)
        return int(np.argmax(hit)) if hit.any() else n
    expected = [latencies[0]+2 if len(choices) else n,
                choices[0] if len(choices) else -1, *actual.sum(0), *proposals.sum(0),
                *accepted.sum(0), *edges[:2].sum(0), *proposals[-2:].sum(0),
                first_changed(raster, parent), first_changed(proposals, x["proposed"][t:t+n]),
                first_changed(bouts, x["bouts"][t:t+n])]
    equal(row[2:], expected, "fork choices or timing")


def acute(x, c, ids):
    """Check every first event, the actual proposal clock and the signed counts."""
    from scripts.revisit_plan import neural_points
    rows = x["fork_rows"]
    expected = [(t, j) for t in neural_points(c.boundaries) for j in range(5)]
    equal(rows[:, :2], expected, "fork order")
    packed = x["fork_packed"]
    check(packed.shape == (len(rows), WIDTH*3, x["packed"].shape[1]), "fork length")
    keys = np.array([k for k, _ in leads(c.wiring)])
    records = []
    for row, raster in zip(rows, packed, strict=True):
        branch_check(x, ids, row, raster)
        t, cut, latency, choice = map(int, row[:4])
        counts = row[4:9]
        check((counts >= 0).all() and counts.sum() <= 3 and
              ((choice == -1 and latency == WIDTH*3 and counts.sum() == 0) or
               (0 <= choice <= 4 and 2 <= latency < 3*WIDTH and counts[choice] > 0)),
              "new movement or censoring")
        if not cut:
            equal(raster, x["packed"][t:t+3*WIDTH], "intact branch record")
            valid = (x["starts"] >= t+2) & (x["starts"] < t+3*WIDTH)
            equal(np.bincount(x["actions"][valid], minlength=5), counts, "intact start count")
        mask = x["linked"][t, keys].astype(int)
        local = 2*mask-1
        signed = int(local @ counts[:4])
        records.append(dict(t=t, cut=cut, wait=latency, first=choice, counts=counts.tolist(),
                            signed=signed, any_tick=int(row[-3]), proposal_tick=int(row[-2]),
                            bout_tick=int(row[-1]), committed=row[19:24].tolist(),
                            pending=row[24:29].tolist()))
    return records


def rhythms(x):
    """Durations and spacing in recorded neural ticks, in pointer sensor order."""
    sensor = afferents(x)[:, 8:12] >= 9.8125
    values = []
    for series in sensor.T:
        start = np.flatnonzero(series & ~np.r_[False, series[:-1]])
        end = np.flatnonzero(series & ~np.r_[series[1:], False])+1
        values.append(dict(active=int(series.sum()), rises=start.tolist(),
                           durations=(end-start).tolist()))
    return values
