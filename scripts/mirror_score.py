"""Frozen A6a endpoints. Read only completed, independently replicated records."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction

import numpy as np

from scripts.calibrate_armature import canonical, write
from scripts.mirror_bench import PROBES, SIDES
from scripts.mirror_neural import CUTS
from scripts.mirror_plan import LATE, RESTRICTED, SEEDS, TICKS, inventory, sign_map
from scripts.mirror_study import label, lock
from scripts.revisit_record import message, unpack
from src.indicator_body import check
from src.initiative_audit import equal
from src.mirror_body import COUNT

REQUIRED = ("no_return", "common_return", "swap_muscles", "swap_credit", "swap_forecast",
            "swap_reliability")
AGES = ("early", "late")


def ratio(a, b):
    return None if not b else float(a/b)


def number(x):
    return int(np.count_nonzero(x))


def nearest(preferred, result):
    """Compare a chosen sign with a prospective preference. Missing ranks zero."""
    ok = (preferred >= 0) & (result >= 0)
    return ok*((preferred == result).astype(int) - (preferred == (result ^ 1)).astype(int))


def oriented(counts):
    a = np.stack((-counts, counts), axis=-1)
    return a.reshape(*a.shape[:-2], 4)


def positions(angles):
    return oriented(np.rint(angles/COUNT)) >= 73


def events(job, d):
    """Gather all onsets with a common physical endpoint. Use the same rows for all controls."""
    n = len(d["currents"])
    mask = (d["onset"][:, 4]-d["onset"][:, 3] == 168) & (d["onset"][:, 3]+216 < n)
    t, end, action, q, p = d["onset"][mask].T
    ix, observed = np.nonzero(d["choices"]*(d["ticks"]+216 < n)[:, None])
    equal(action, observed, "incomplete panel")
    equal(q, d["ticks"][ix], "inconsistent observations")
    equal(d["starts"][:len(ix)], t, "onset count")
    equal(d["actions"][:len(ix)], action, "command ID")
    check(((t-q >= 9) & (t-q <= 32) & (end > t)).all() and d["eligible"][t-2].all(),
          "choice clock")
    desired = d["preference"][ix]
    goal = np.where(desired.any(1), np.argmax(desired, axis=1), -1)
    nominal = np.array(sign_map(job.world.cable)+(-1,))[action]
    angles = d["endpoint"][mask]
    equal(d["live"][p], np.rint(angles[:, 0]/COUNT), "wrong age")
    actual, quiet = np.moveaxis(positions(angles[:, :2]), 1, 0)
    made = actual & ~quiet
    pulse = action < 4
    rows = np.arange(len(t))
    responds = made[rows, nominal] & pulse
    polarity = nearest(goal, nominal)
    positive = responds & (polarity > 0)
    wrong = responds & (polarity < 0)
    displacement = oriented(angles[:, 0]-angles[:, 1])[rows, nominal]*pulse
    possible = positions(angles[:, 2:]) & ~quiet[:, None]
    alternatives = np.arange(4)
    suited = np.array(sign_map(job.world.cable))[alternatives]
    best = (possible[:, alternatives, suited] & (suited == goal[:, None])).sum(1)
    check((best <= 1).all() and not (responds & ~pulse).any(), "invalid alternatives")
    return dict(idx=ix, t=t, end=end, a=action, q=q, goal=goal, nominal=nominal, pulse=pulse,
                polarity=polarity, responds=responds, delta=displacement,
                positive=positive, wrong=wrong, best=best,
                net=positive.astype(int)-wrong.astype(int), quiet=quiet.any(1),
                active=actual.any(1))


def tally(job, d, ev, late):
    side = job.side
    ticks = d["ticks"]
    window = (ticks+216 < len(d["currents"])) & ((ticks >= LATE) == late)
    starts = (ev["q"] >= LATE) == late
    iq = ev["idx"][starts]
    mask = np.flatnonzero(window)
    count = len(mask)
    t = ticks[window, None]+np.arange(7, 31)
    eligible = d["eligible"][t].astype(bool)
    proposals = d["proposal"][t].sum(-1)
    labels = d["previous"][window] >= 5
    code = labels[:, side].astype(int)-labels[:, 1-side].astype(int)
    pref = d["preference"][window]
    holds = d["intent_at_start"][:len(starts)][starts]
    xlead = 0 if job.variant.startswith("second") else 1
    axis = abs(job.world.cable[xlead])-1
    source_axis = 1-axis
    active_x = pref[:, 2*axis:2*axis+2].any(1)
    on_x = (ev["a"][starts]//2 == xlead)
    xpref = d["preference"][iq, 2*axis:2*axis+2].any(1)
    restricted = job.variant in RESTRICTED
    out = Counter(dict(
        lives=1, queries=count, eligible=int(eligible.sum()),
        open_queries=number(eligible.any(1)), proposals=int(proposals[eligible].sum()),
        conflicts=number((proposals > 1) & eligible), no_intent=number(~pref.any(1)),
        hold=number((holds*d["preference"][iq]).any(1)), starts=number(starts),
        purposeful=number(d["preference"][iq].any(1)),
        moves=number(ev["pulse"][starts]), effect=number(ev["responds"][starts]),
        target=number(ev["positive"][starts]), opposite=number(ev["wrong"][starts]),
        net=int(ev["net"][starts].sum()), assigned=int(ev["polarity"][starts].sum()),
        already=number(ev["quiet"][starts]), high=number(ev["active"][starts]),
        feasible=int(ev["best"][starts].sum()), match=number(code > 0),
        mismatch=number(code < 0), either=number(labels.all(1)), silent=number(~labels.any(1)),
        x_queries=number(active_x), x_starts=number(on_x), x_direct=number(on_x & xpref),
        x_correct=number(on_x & ev["positive"][starts]), x_wrong=number(on_x & ev["wrong"][starts]),
        x_net=int(ev["net"][starts][on_x].sum()), signed_radians=float(ev["delta"][starts].sum())))
    for a in range(5):
        out[f"action{a}"] = number(ev["a"][starts] == a)
    for bank in range(2):
        name = "primary" if bank == side else "other"
        assertion = d["claims"][iq].reshape(-1, 5, 2, 4).any(1)[:, bank]
        hit = assertion & d["effects"][iq, 4*bank:4*bank+4].astype(bool)
        multiplicity = assertion.sum(1)
        check((multiplicity <= 2).all(), "antagonists both active")
        for k in range(3):
            out[f"{name}_n{k}"] = number(multiplicity == k)
            out[f"{name}_hit{k}"] = number((multiplicity == k) & (hit.sum(1) == k))
        out[f"{name}_hits"] = int(hit.sum())
        out[f"{name}_contradicted"] = int(assertion.sum()-hit.sum())
        out[f"{name}_veto"] = number((multiplicity == 2) & (hit.sum(1) == 1))
        if restricted:
            check(not assertion[ev["a"][starts]//2 != 1-xlead].any(), "wrong lead credit")
            out[f"{name}_off_axis"] = number(assertion[:, 2*axis:2*axis+2].any(1))
            out[f"{name}_same_axis"] = number(assertion[:, 2*source_axis:2*source_axis+2].any(1))
    if "acute" in d:
        acute(out, job, d, mask)
    if "competitor" in d:
        comparisons(out, d, mask, side)
    return out


def acute(out, job, d, mask):
    block = d["acute"].reshape(-1, len(CUTS), 10)
    valid = np.isin(block[:, 0, 0], d["ticks"][mask])
    block = block[valid]
    i = (block[:, 0, 0]-1)//24
    goal = d["preference"][i]
    aim = np.where(goal.any(1), goal.argmax(1), -1)
    labels = ["ordinary", "live_cut", "tape_cut", "both_cut", "return_cut", "late_cut"]
    if job.side:
        labels[1], labels[2] = labels[2], labels[1]
    actions = np.array(sign_map(job.world.cable)+(-1, -1))
    command = block[:, 0, 3]
    chosen = d["choices"][i]
    equal(command, np.where(chosen.any(1), chosen.argmax(1), -1), "acute baseline")
    available = mask[(d["ticks"][mask] >= 25)]
    available = available[d["eligible"][d["ticks"][available, None]+np.arange(7, 31)].any(1)]
    equal(i, available, "opportunity census")
    out["forks"] = len(i)
    for j, name in enumerate(labels):
        a = block[:, j, 3]
        out[name+"_starts"] = number(a >= 0)
        out[name+"_different"] = number(command != a)
        out[name+"_net"] = int(nearest(aim, actions[a]).sum())
        out[name+"_support"] = number(block[:, j, 4] != -1)
        out[name+"_proposal"] = number(block[:, j, 5] != -1)
        out[name+"_bout"] = number(block[:, j, 6] != -1)
        changed = (command != a) & (command >= 0) & (command < 4) & (a >= 0) & (a < 4)
        out[name+"_redirected"] = number(changed)
        out[name+"_reversal"] = number(changed & (command == (a ^ 1)))
    equal(block[:, 0, 2:4], block[:, 5, 2:4], "late lesion")
    equal(block[:, 3, 2:4], block[:, 4, 2:4], "alternative conduction route")


def comparisons(out, d, mask, side):
    a = d["issue"]
    take = np.isin(a, mask)
    i = a[take]
    y = d["effects"][i]
    errors = np.square(d["competitor"][take]-y[:, None])
    out["predictions"] = len(i)
    out["positive_bits"] = int(y.sum())
    primary = slice(4*side, 4*side+4)
    for j, name in enumerate(PROBES):
        e = errors[:, j]
        out["brier_"+name] = float(e.sum())
        out["powered_"+name] = float(e[:, primary].sum())
        out["present_"+name] = float((e*y).sum())
    for j, name in enumerate(SIDES):
        r = d["rival_gate"][mask, j]
        out["advantage_"+name] = int(np.sign(r[:, side]-r[:, 1-side]).sum())


def rates(out):
    unit = dict(
        identity=ratio(out["queries"]+out["match"]-out["mismatch"], 2*out["queries"]),
        physical=ratio(out["effect"], out["moves"]), hit=ratio(out["target"], out["moves"]),
        calendar=ratio(out["net"], out["queries"]), value=ratio(out["net"], out["starts"]),
        conditional=ratio(out["net"], out["moves"]), axis=ratio(out["x_net"], out["x_queries"]),
        x_value=ratio(out["x_net"], out["x_direct"]),
        direction=ratio(out["assigned"], out["starts"]),
        success=ratio(out["target"], out["feasible"]))
    if "forks" in out:
        for k in ("ordinary", "live_cut", "tape_cut", "both_cut", "return_cut", "late_cut"):
            unit[k] = ratio(out[k+"_net"], out["forks"])
    if "predictions" in out:
        for k in PROBES:
            unit["brier_"+k] = ratio(out["brier_"+k], 8*out["predictions"])
            unit["powered_"+k] = ratio(out["powered_"+k], 4*out["predictions"])
            unit["present_"+k] = ratio(out["present_"+k], out["positive_bits"])
        for k in SIDES:
            unit["identity_"+k] = ratio(out["queries"]+out["advantage_"+k], 2*out["queries"])
    return unit


def fraction(n, d):
    return Fraction(int(n), int(d)) if d else None


def exact(row):
    out = dict(identity=fraction(row["queries"]+row["match"]-row["mismatch"], 2*row["queries"]),
               physical=fraction(row["effect"], row["moves"]),
               calendar=fraction(row["net"], row["queries"]),
               value=fraction(row["net"], row["starts"]),
               conditional=fraction(row["net"], row["moves"]),
               axis=fraction(row["x_net"], row["x_queries"]))
    for k in ("ordinary", "live_cut", "tape_cut", "both_cut"):
        out[k] = fraction(row[k+"_net"], row["forks"])
    return out


def difference(a, b, key):
    return None if a[key] is None or b[key] is None else a[key]-b[key]


def gain(a, b, key, minimum=None):
    value = difference(a, b, key)
    if value is None:
        return False
    return value > 0 if minimum is None else value >= Fraction(minimum)


def evaluate(rows):
    """One independent value per birth, pooling counts within birth."""
    groups = defaultdict(Counter)
    for seed, kind, variant, counts in rows:
        groups[seed, kind, variant].update(counts)
    numbers = {k: rates(g) for k, g in groups.items()}
    tests = {}
    for seed in SEEDS:
        def group(v, k="free"):
            return exact(groups[seed, k, v])

        a = group("intact")
        b = group("intact", "unrelated")
        plain = group("no_reliability")
        paired = groups[seed, "free", "intact"]
        controls = [group(c) for c in REQUIRED]
        gates = dict(
            arm=paired["moves"] >= 160 and a["physical"] >= Fraction(4, 5),
            identity=(a["identity"] is not None and a["identity"] >= Fraction(3, 4) and
                      gain(a, b, "identity", ".15")),
            controls=all(gain(a, r, "calendar") and gain(a, r, "value", ".08") and
                         gain(a, r, "conditional", ".08") for r in controls),
            retrieval=(paired["forks"] >= 160 and paired["live_cut_different"] >= 20 and
                       a["ordinary"]-a["live_cut"] >= Fraction(".02") and
                       a["ordinary"]-a["both_cut"] >= Fraction(".02") and
                       a["ordinary"] > a["tape_cut"]-Fraction(".01")),
            reliability=(gain(a, plain, "value", ".02") and gain(a, plain, "conditional") and
                         gain(a, plain, "calendar")),
            forecasting=(paired["predictions"] > 0 and
                         all(paired["brier_agent"] < paired["brier_"+n]
                             for n in PROBES if n not in ("agent", "identity"))))
        transfer = {}
        for tag in ("first", "second"):
            ordinary, opposite = tag+"_only", tag+"_swapped"
            tied = difference(group(ordinary), group(opposite), "axis")
            split = difference(group(ordinary, "split"), group(opposite, "split"), "axis")
            support = min(groups[seed, k, model]["x_direct"]//2
                          for model in (ordinary, opposite) for k in ("free", "split"))
            transfer[tag] = dict(tied=None if tied is None else float(tied),
                                 split=None if split is None else float(split), support=support)
            gates[tag] = bool(support >= 20 and tied is not None and split is not None and
                              tied >= Fraction(".005") and split <= -Fraction(".005"))
        tests[seed] = dict(pass_by_question=gates, transfer=transfer)
    return dict(cases=[dict(seed=s, kind=k, mode=v, counts=dict(g), rates=numbers.get((s, k, v), {}))
                       for (s, k, v), g in groups.items()],
                judgments=tests, admitted={key: all(d["pass_by_question"][key]
                                                     for d in tests.values())
                                           for key in tests[SEEDS[0]]["pass_by_question"]})


def trial(job, d):
    ev = events(job, d)
    counts = [tally(job, d, ev, i) for i in (False, True)]
    return dict(censored=len(d["starts"])-len(ev["t"]),
                unclosed=number(d["truncated"]), raw=message(d["full"]),
                decision_errors=len(d["decision_errors"]), margin=d["decision_margin"].tolist(),
                checks=d["decision_checks"].tolist(), mechanics=message(d["mechanics"]),
                early=dict(counts[0]), late=dict(counts[1]))


def score(root, dest):
    dest.mkdir()
    late, early, proof = [], [], {}
    for seed in SEEDS:
        for code in range(2):
            name = label(seed, code)
            manifest, proof[name] = lock(root, seed, code)
            with (dest/(name+".jsonl")).open("x") as out:
                for job, item in zip(inventory(seed), manifest["lives"], strict=True):
                    packet = item["file"]
                    data = unpack(root/name/packet["path"], packet["digest"])
                    check(len(data["currents"]) == TICKS, "life horizon")
                    row = trial(job, data)
                    row.update(name=job.name, seed=seed, code=code, kind=job.kind, mode=job.variant,
                               wire=job.wire, side=job.side, pairs=item["contacts"])
                    out.write(canonical(row)+"\n")
                    if job.kind in ("free", "split", "unrelated", "double", "ghost"):
                        late.append((seed, job.kind, job.variant, row["late"]))
                        early.append((seed, job.kind, job.variant, row["early"]))
            print(name, len(manifest["lives"]), flush=True)
    write(dest/"replications.json", proof)
    result = evaluate(late)
    write(dest/"late.json", result)
    write(dest/"early.json", evaluate(early)["cases"])
    print(canonical(result["admitted"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    score(args.root, args.dest)
