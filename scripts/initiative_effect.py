"""A4 offline physics comparisons and trajectory measures. No route to the subject."""
from collections import defaultdict

import numpy as np

from scripts.armature_trace import Trace, decode, equal, identifier, inspect, snapshot
from scripts.initiative_trace import integrity
from src.indicator_body import SENSOR, check
from src.initiative import BINS, PAUSE, PERIOD, HORIZON


def leads(w):
    """Map a motor electrode to its intended physical key and pointer receptor."""
    slots = []
    for i in range(4):
        cable = w.motor[i//2]
        key = 2*(abs(cable)-1)+((i % 2) ^ int(cable < 0))
        slots.append((key, w.dials.index(w.coils[key])))
    return tuple(slots)


def pointers(samples, wiring):
    counts = decode(samples[:, SENSOR])
    return (counts[:, [10+i for i in wiring.dials]] >= 79).astype(np.uint8)


def twin(body, drive, switches, donor, extras, label):
    """Diagnostic copy only. Retain even an incomplete copy on first failure."""
    other = body.branch()
    log = Trace(other, len(drive))
    extras["stage"] = np.array(label)
    extras["attempted_drive"] = drive
    try:
        for i, (command, local, remote) in enumerate(zip(drive, switches, donor, strict=True)):
            other.step(command, local, remote)
            log.measure(other)
        data = dict(**log.finish(other), motor=drive, linked=switches, external=donor)
    except BaseException:
        extras.update(attempted_row=np.array([i]), partial=log.samples[:log.count],
                      partial_contacts=np.asarray(log.contacts), start=log.start,
                      end=snapshot(other))
        raise
    extras.update({label+"_"+k: v for k, v in data.items()})
    return data


def unchanged(raw, fork, start, end):
    for name in ("samples", "motor", "linked", "external"):
        observed = fork[name]
        reference = raw[name][start:end]
        if not np.array_equal(observed, reference):
            row, col = np.argwhere(observed != reference)[0]
            raise ValueError(("unchanged branch "+name, int(row)+start, int(col),
                              observed[row, col].item(), reference[row, col].item()))
    contact = raw["contacts"]
    subset = contact[(contact[:, 0] >= start) & (contact[:, 0] < end)].copy()
    subset[:, 0] -= start
    equal(fork["contacts"], subset, "unchanged contacts")


def check_branch(body, record, w):
    observations = inspect(body, record, w.motor, w.coils)
    integrity(observations)
    return observations


def withheld(state, w, origin, raw, extras):
    """From the same physical instant, copy all fields including sensor latches.

    The intact replay retains the actual causal motor dose. The diagnostic
    branch changes only current commands. It has no access to the brain.
    """
    n = len(raw["x"])
    switches, donor, motor = (raw[k] for k in ("linked", "external", "motor"))
    body = origin.branch()
    log = Trace(body, n)
    switches_by_dial = [w.coils.index(i) for i in w.dials]
    columns = [10+i for i in w.dials]
    events = raw["starts"]
    event_index = {int(t): j for j, t in enumerate(events)}
    check(len(events) == len(event_index), "duplicate fork anchor")
    results, segments, waiting = {}, defaultdict(list), {}
    for t in range(n):
        if t in event_index:
            j = event_index[t]
            a = int(raw["actions"][j])
            row = (t-10)//PERIOD
            q = 1+row*PERIOD
            end = q+HORIZON  # last retained physics row is end-1
            if end < n:
                held = switches[t:end]
                ext = donor[t:end]
                stimulus = motor[t:end]
                extras["anchor"] = np.array([t, a, q, end])
                intact = twin(body, stimulus, held, ext, extras, "unchanged")
                unchanged(raw, intact, t, end)
                check_branch(body, intact, w)
                empty = twin(body, np.zeros_like(stimulus), held, ext, extras, "withheld")
                equal(empty["start"], intact["start"], "mismatched initial state")
                control = check_branch(body, empty, w)
                waiting[end] = intact["end"]
                observed = pointers(intact["samples"], w)
                alternative = pointers(empty["samples"], w)
                equal(observed[-1], state.readings[row+HORIZON//PERIOD], "outcome alignment")
                delta = intact["samples"][:, columns]-empty["samples"][:, columns]
                disconnected = ~np.any(held[:, switches_by_dial], axis=0)
                equal(observed[:, disconnected], alternative[:, disconnected],
                      "effect on a disconnected pointer")
                if a == PAUSE:
                    check(not stimulus.any(), "active pause with current")
                    equal(intact["samples"], empty["samples"], "movement during omission")
                else:
                    check(not np.delete(stimulus, a, axis=1).any(), "competing movement")
                for k, v in empty.items():
                    segments[k].append(v)
                    extras[f"complete_{t}_{k}"] = v
                result = dict(actual=observed[-1].tolist(), withheld=alternative[-1].tolist(),
                              delta=delta[-1].tolist(), control_peak_load=control["peak_normal"],
                              control_support_limited=control["support_clipped"],
                              control_key_violations=control["key_limit"],
                              unlinked_residual=float(np.max(np.abs(delta[:, disconnected]),
                                                             initial=0.)),
                              intact=identifier(intact), omission=identifier(empty),
                              contrast=(observed[-1].astype(int)-alternative[-1]).tolist(),
                              length=end-t, contacts=len(empty["contacts"]))
                results[t] = result
        extras["replay_at"] = np.array([t])
        body.step(motor[t], switches[t], donor[t])
        log.measure(body)
        if t+1 in waiting:
            equal(snapshot(body), waiting.pop(t+1), "pending physical state lost")
    replay = log.finish(body)
    for k, v in replay.items():
        equal(v, raw[k], "stateful replay "+k)
    check(not waiting, "unverified endpoints")
    extras.clear()
    for k, parts in segments.items():
        if k in ("motor", "samples", "contacts", "external", "linked"):
            extras[k] = np.concatenate(parts)
        else:
            extras[k] = np.stack(parts)
    return results


def first(mask):
    where = np.flatnonzero(mask)
    return int(where[0]) if len(where) else None


def contacts(body, raw):
    """Per-key forces based on the two geom IDs, with signed projection."""
    c = raw["contacts"]
    normal = np.zeros((len(raw["x"]), 4))
    axial = np.zeros_like(normal)
    for j, key in enumerate(body.keys):
        rows = c[(c[:, 1] == key) | (c[:, 2] == key)]
        sign = np.where(rows[:, 2] == key, 1., -1.)
        push = (rows[:, 4:7] @ body.model.jnt_axis[6+j])*sign
        t = rows[:, 0].astype(int)
        np.add.at(normal[:, j], t, rows[:, 3])
        np.add.at(axial[:, j], t, push)
    check(np.max(abs(raw["samples"][:, 14]-normal.sum(1))) <= 1e-10, "tip force sum")
    return normal, axial


def peak(normal, axial, t, e):
    if e <= t:
        return None
    i = int(np.argmax(normal[t:e].sum(1)))+t
    return dict(tick=i, load=float(normal[i].sum()), normal=normal[i].tolist(),
                axial=axial[i].tolist())


def mechanical(events, w, body, raw):
    normal, axial = contacts(body, raw)
    touched = normal > 0.
    force = touched.any(1)
    counts = decode(raw["samples"][:, SENSOR])
    stretch = np.column_stack((-counts[:, 0], counts[:, 0], -counts[:, 3], counts[:, 3]))
    for index, r in enumerate(events):
        t, e = r["start"], r["end"]
        last = events[index+1]["start"] if index+1 < len(events) else len(counts)
        r["peak"] = peak(normal, axial, t, e)
        r["after"] = peak(normal, axial, e, last)
        r["loaded"] = bool(force[t:e].any())
        r["loaded_before_start"] = bool(force[t-1])
        r["loaded_at_start"] = bool(force[t])
        r["fresh_after_start"] = first(force[t:e] & ~force[t-1:e-1] & (np.arange(e-t) > 0))
        r["fresh"] = first(force[t:e] & ~force[t-1:e-1])
        r["contact"] = first(force[t:e])
        r["gauge"] = first(counts[t:last, 14] >= 16)
        if r["candidate"] == PAUSE:
            continue
        k = r["key"]
        r["on_target"] = first(touched[t:e, k])
        r["other_key"] = bool(np.delete(touched[t:e], k, axis=1).any())
        r["stretch"] = first(stretch[t:last, k] >= 33)
        r["slider"] = first(counts[t:last, 6+k] >= 201)
        r["pointer"] = first(counts[t:last, 10+w.coils[k]] >= 79)
        r["held_at_start"] = bool(touched[t, k])


def validate_pairs(events, forks):
    """Require measurements of every eligible movement AND pause, even if ineffective."""
    expected = [r["start"] for r in events if r["outcome"] is not None]
    check(len(expected) == len(set(expected)) and set(forks) == set(expected)
          and all(type(t) is int for t in forks), "incomplete or duplicate omission panel")
    for r in events:
        if r["outcome"] is None:
            continue
        data = forks[r["start"]]
        check(data["length"] == r["q"]+HORIZON-r["start"], "wrong branch length")
        equal(data["actual"], r["outcome"], "fork unrelated to observed endpoint")
        factual, omitted = (np.asarray(data[k]) for k in ("actual", "withheld"))
        for v in (factual, omitted):
            check(v.shape == (4,) and np.isin(v, (0, 1)).all(), "invalid paired bits")
        equal(factual.astype(int)-omitted, data["contrast"], "wrong branch sign")


def readings(p, w, raw, state, forks, *, exchange):
    n = len(raw["x"])
    cut = n//2
    entries = []
    for j, tick in enumerate(raw["starts"]):
        t = int(tick)
        e, a = int(raw["ends"][j]), int(raw["actions"][j])
        row = (t-10)//PERIOD
        q = int(state.ticks[row])
        check(q+9 <= t <= q+32, "misaligned movement")
        m = row+p.lag//PERIOD
        end = q+p.lag
        expected = state.forecasts[row, a]
        ctx = state.readings[row]
        future = end < n
        credit = end+1 < n
        paid = end+2 < n
        r = dict(start=t, candidate=a, end=e, complete=e < n, width=e-t, phase=t % PERIOD,
                 first_half=t < cut, q=q, onset_window=q+32 < n, marked=q+34 < n,
                 forecast=expected.tolist(), pause=state.forecasts[row, PAUSE].tolist(),
                 context=ctx.tolist(), outcome=state.readings[m].tolist() if future else None,
                 credit=int(state.credit[m].sum()) if credit else None,
                 steps=int(raw["changes"][m].sum()) if paid else None,
                 crossing=exchange and t < cut < e,
                 endpoint_crossing=exchange and t < cut < end,
                 history_crossing=exchange and q-1 < cut <= end+2)
        if t in forks:
            r["fork"] = forks[t]
        if a != PAUSE:
            key, channel = leads(w)[a]
            r.update(key=key, lead=channel, excess=state.excess[row, a].tolist(),
                     gain=int(state.gain[row, a]))
            if future:
                status = raw["linked"][t:end, key]
                r["route"] = "local" if status.all() else ("detached" if not status.any() else "switch")
                if t in forks:
                    r["pair"] = str(forks[t]["actual"][channel])+str(forks[t]["withheld"][channel])
        entries.append(r)
    return entries


def errors(events):
    complete = [r for r in events if r["outcome"] is not None]
    if not complete:
        return dict(n=0)
    target = np.array([r["outcome"] for r in complete])
    report = np.array([r["forecast"] for r in complete])/BINS
    persist = np.array([r["context"] for r in complete])
    return dict(n=len(complete), positive=int(target.sum()), bits=int(target.size),
                actual=float(np.square(report-target).mean()),
                persistence=float(np.square(persist-target).mean()), prior=.25)


def stats(events, *, paired):
    move = [r for r in events if r["candidate"] != PAUSE]
    pause = [r for r in events if r["candidate"] == PAUSE]
    known = [r for r in move if r["complete"]]
    linked = [r for r in move if r.get("route") == "local"]
    unlinked = [r for r in move if r.get("route") == "detached"]
    groups = dict(all=events, move=move, pause=pause, linked=linked, unlinked=unlinked)
    loads = sum(r["loaded"] for r in known)
    phases = len({r["phase"] for r in events})
    complete = [r for r in events if r["complete"]]
    ids = np.bincount([r["candidate"] for r in complete], minlength=5).tolist()
    pairs = {key: sum(r.get("pair") == key for r in linked)
             for key in ("00", "01", "10", "11")}
    if paired:
        observed = [r for r in events if r["outcome"] is not None]
        check(all(("fork" in r) == (r["outcome"] is not None) for r in events)
              and sum(pairs.values()) == len(linked), "incomplete paired summary")
        for r in observed:
            if r["candidate"] != PAUSE:
                d = r["lead"]
                actual, omitted = r["fork"]["actual"], r["fork"]["withheld"]
                check(r["pair"] == str(actual[d])+str(omitted[d]), "unrelated pair")
    lengths = [r["width"] for r in complete]
    spaces = np.diff([r["start"] for r in events])
    check(not lengths or 128 <= min(lengths) <= max(lengths) <= 212, "duration bounds")
    check(not len(spaces) or min(spaces) >= 308, "spacing")
    return dict(starts=len(events), movements=len(move), complete=ids, phases=phases,
                motor_phases=len({r["phase"] for r in move}),
                spacing=int(min(spaces)) if len(spaces) else None,
                duration=[min(lengths), max(lengths)] if lengths else None,
                marked=sum(r["marked"] for r in events),
                endpoint=sum(r["outcome"] is not None for r in events),
                tested=sum("fork" in r for r in move),
                taught_starts=sum((r["credit"] or 0) > 0 and r["steps"] is not None for r in events),
                changed=sum((r["steps"] or 0) > 0 for r in events),
                move_complete=len(known), loaded=loads,
                fresh=sum(r["fresh"] is not None for r in known),
                held=sum(r["held_at_start"] for r in known),
                intended=sum(r["on_target"] is not None for r in known),
                effects=pairs if paired else None, connected=len(linked),
                scores={k: errors(v) for k, v in groups.items()},
                support=min(ids) >= 2 and phases >= 12,
                contact_gate=len(known) > 0 and 5*loads >= 4*len(known),
                effect_gate=(len(linked) >= 10 and 5*pairs["10"] >= 4*len(linked)) if paired else None)


def summarize(p, body, w, state, z, raw, forks, *, exchange, paired):
    r = readings(p, w, raw, state, forks, exchange=exchange)
    if paired:
        validate_pairs(r, forks)
    else:
        check(not forks, "unexpected paired record")
    mechanical(r, w, body, raw)
    n = len(raw["x"])
    starts = np.bincount(raw["actions"], minlength=5)
    credit = state.credit[:len(state.clamped)]
    observed = int(state.observed(p.lag+2).sum())
    pending = int(z.spikes(p.accepted)[-1].sum())
    check(z.spikes(p.accepted).sum() == starts.sum()+pending, "missed admission")
    counts = dict(opportunities=observed, complete_windows=int(state.observed(32).sum()),
                  starts=starts.tolist(), admissions_pending=pending,
                  returns=state.credit.sum(axis=0).tolist(), paid=credit.sum(axis=0).tolist(),
                  changed=raw["changes"].sum(axis=0).tolist(),
                  clipping=state.clamped.sum(axis=0).tolist(),
                  comparisons=len(state.excess), reports=len(state.forecasts),
                  positive_excess=(state.excess > 0).sum(axis=0).tolist(),
                  ticks=n, spikes=int(z.spikes().sum()),
                  ready=int(z.spikes([p.ready]).sum()),
                  proposals=z.spikes(p.proposal).sum(0).astype(int).tolist(),
                  facilitated=state.gain.sum(axis=0).tolist(),
                  delivered_contacts=int(z.spikes()[:-1].sum(0) @ np.bincount(
                      [c.src for inputs in p.graph.inputs for c in inputs],
                      minlength=len(p.graph.cells))))
    return dict(counts=counts, total=stats(r, paired=paired),
                first=stats([x for x in r if x["first_half"]], paired=paired),
                second=stats([x for x in r if not x["first_half"]], paired=paired), events=r)
