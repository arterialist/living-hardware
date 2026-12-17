"""A6b paired outcomes. Read only records that passed both executions."""
import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.calibrate_armature import write
from scripts.mirror_plan import LATE, sign_map
from scripts.mirror_score import events
from scripts.revisit_record import message, unpack
from scripts.twin_cause import first_diff, receipts
from scripts.twin_plan import Case, DEADLINE, ENDPOINT, FRESH, PAIRS, TICKS, inventory
from scripts.twin_study import lock
from src.indicator_body import check
from src.initiative_audit import equal

ROUTES = ("intact", "exchange", "omit")


def divided(a, b):
    return float(a/b) if b else None


def effects(pair, scene):
    """Physical signs implied by the two wiring diagrams for each X command."""
    x = pair.target
    return [[sign_map(pair.cable(0 if scene == "agree" else bank))[2*x+d] for bank in (0, 1)]
            for d in (0, 1)]


def calibrated(pair, scene, table):
    table = np.asarray(table).reshape(5, 2, 4)[2*pair.target:2*pair.target+2]
    expected = np.eye(4, dtype=bool)[effects(pair, scene)]
    return bool(np.array_equal(expected, table >= 5))


def trained(pair, forecast):
    return np.asarray(forecast).reshape(5, 2, 4)[2*pair.target:2*pair.target+2]


def x_result(pair, outcome):
    return int(outcome["net"]) if outcome["action"]//2 == pair.target else 0


def direction_check(pair, step, who):
    r = step["response"]
    if r["action"]//2 != pair.target or not r["sustained"]:
        return False
    support = np.asarray(r["license"])
    check(support.shape == (4, 2), "bad trace")
    return bool(r["effective"] and np.sum(support) == 1 and support[r["action"], who]
                and r["trust"][who] >= 5 and r["trust"][1-who] < 5)


def exact_priors(data, p):
    """Condition on the actual admitted receipts. Omit this event's writer."""
    prior = [Fraction(1, 2), Fraction(1, 2)]
    for j, t in enumerate(data["payment_at"]):
        if t >= p+5:
            break
        if (t-6) % 24:
            continue
        for b in (0, 1):
            if data["releases"][j, 40+b]:
                y = int(data["teachers"][j, 40+b])
                prior[b] = (49*prior[b]+15*y)/64
    return prior


def facts(job, data, case, probes):
    """Score every qualifying receipt, including no moves and unresolved cases."""
    pair, side, q = job.pair, job.side, case["q"]
    check(job.exchange and not job.split and not job.reverse, "wrong source")
    page = data["forecast"][(q-1)//24]
    origin = calibrated(pair, job.scene, page)
    earlier = data["previous"][(q-1)//24]
    start = case["start"]
    payment = probes[f"{start}_intact_payment"]
    prior = payment[0, 6:8, 8]/.875
    new = payment[6, 6:8, 8]
    check(np.max(abs(prior*49/64 + np.array(case["intact"]["admitted"][2:])*15/64-new))
          < 2e-14, "wrong bank update")
    responses = [case[k]["response"] for k in ROUTES]
    base, changed, missing = responses
    cut = case["projection"]
    y = np.array(case["intact"]["new"])
    correct = bool(y[side] >= 5 and y[1-side] < 5)
    # A lesion can change the next choice only through a changed fifth
    # comparator. Active pauses cannot pay the restricted estimator.
    keys = {k: np.asarray(case[k]["new"]) >= 5 for k in ROUTES}
    for left, right in (("intact", "exchange"), ("intact", "omit"), ("exchange", "omit")):
        if np.array_equal(keys[left], keys[right]):
            s = probes[f"{start}_{left}_actions"]
            r = probes[f"{start}_{right}_actions"]
            u = case[left]["response"]["start"]-case["p"]
            v = case[right]["response"]["start"]-case["p"]
            check(u == v, "new response time without an altered permission")
            stop = u if u >= 0 else start+DEADLINE-case["p"]-1
            equal(s[:stop], r[:stop], "different movement with equal permissions")
    opened = bool(np.any(keys["intact"] != keys["exchange"]))
    exact = exact_priors(data, case["p"])
    check(all(abs(float(a)-b) < 2e-14 for a, b in zip(exact, prior, strict=True)),
          "wrong previous trust")
    inside = [Fraction(3, 7) <= a < Fraction(36, 49) for a in exact]
    distance = [float(min(abs(a-Fraction(3, 7)), abs(a-Fraction(36, 49)))) for a in exact]
    differences = []
    for mode in ROUTES:
        arm = case[mode]["routed"]
        for i, v in enumerate(exact):
            after = (49*v+15*arm[2+i])/64 if arm[i] else v
            count = sum(after >= Fraction(k, 16) for k in range(1, 16, 2))
            if case[mode]["new"][i] != count:
                differences.append((mode, i))
    if case["disagreement"] and not differences:
        equal(keys["intact"] != keys["exchange"], inside, "trust sensitivity")
    elif not case["disagreement"]:
        check(not opened, "concordant permission change")
    x = x_result(pair, base)
    crossed = x_result(pair, changed)
    withheld = x_result(pair, missing)
    alt = case["exchange"]["changes"]
    early = alt["motor"]
    intact_a = base["action"]
    same_intent = False
    if base["start"] >= 0 and changed["start"] >= 0:
        same_intent = bool(base["goal"] == changed["goal"] and base["goal"] >= 0)
        if same_intent:
            lo = min(base["q"], changed["q"])
            hi = max(base["q"], changed["q"])
            active = data["preference"][(lo-1)//24:(hi-1)//24+1, base["goal"]]
            same_intent = bool(active.all())
    downstream = bool(cut and all((cut[k]["start"], cut[k]["action"]) ==
                                  (base["start"], intact_a) for k in ("preserve", "late", "Y"))
                      and not cut["X"]["support"] and not cut["X"]["proposed"] and
                      cut["X"]["action"] != intact_a)
    order = bool(0 <= alt["estimate"] < alt["trust"] < alt["match"] < alt["x_support"]
                 < alt["x_bid"] < alt["accepted"] < early and alt["y_bid"] < 0)
    reversal = bool(x > 0 and crossed < 0 and (intact_a ^ 1) == changed["action"])
    diagnostic = bool(case["disagreement"] and job.scene == "oppose" and
                      origin and correct and downstream and order and reversal and
                      same_intent and early == min(base["start"], changed["start"]) and
                      direction_check(pair, case["intact"], side) and
                      direction_check(pair, case["exchange"], 1-side) and
                      all(np.array_equal(trained(pair, r["forecast"]), trained(pair, page))
                          for r in (base, changed)))
    return dict(scene=job.scene, side=side, start=start, discord=case["disagreement"],
                prior=prior.tolist(), after=new.tolist(), counts=earlier.tolist(),
                exact=[str(x) for x in exact], distance=distance, discrepancies=differences,
                sensitive=inside, different_gate=opened,
                update=case["intact"]["new"], assigned=correct,
                resolved=correct and bool((earlier >= 5).all()), target_memory=origin,
                accuracy=x, crossed=crossed, withheld=withheld, order=order, isolated=downstream,
                switched=early >= 0, reversal=reversal, first_x=intact_a//2 == pair.target,
                same=same_intent, diagnostic=diagnostic, original=base["start"],
                alternative=changed["start"])


def describe(job, state, info):
    """Late signed effects per preferred target query, with calendar and coverage."""
    pair = job.pair
    ev = events(job, state)
    ticks = state["ticks"]
    gate = (ticks >= LATE) & (ticks+216 < len(state["action"]))
    issued = ev["q"] >= LATE
    col = pair.axis*2
    wants = state["preference"][gate, col:col+2].any(1)
    offered = int(wants.sum())
    target = (ev["a"]//2 == pair.target) & issued
    powered = int(ev["net"][target].sum())
    preferred = ev["goal"]//2 == pair.axis
    valid = (state["previous"][gate] >= 5).astype(int)
    matched = valid[:, job.side]-valid[:, 1-job.side]
    if job.scene == "record":
        check(not job.reverse and not job.split, "invalid donor anatomy")
    return dict(case=job.name, side=job.side, anatomy=job.variant,
                assignment=asdict(job.world), scene=job.scene, split=job.split,
                reverse=job.reverse, identity=divided(len(valid)+int(matched.sum()), 2*len(valid)),
                exclusive=int((matched > 0).sum()), misleading=int((matched < 0).sum()),
                both=int(valid.all(1).sum()), unlicensed=int((~valid.any(1)).sum()),
                queries=int(gate.sum()), offers=offered, x_net=powered, x_count=int(target.sum()),
                target_share=divided(powered, offered), movements=int(ev["pulse"][issued].sum()),
                x_direct=int((target & preferred).sum()), x_hits=int(ev["positive"][target].sum()),
                x_opposed=int(ev["wrong"][target].sum()), score=divided(powered, int(gate.sum())),
                departure=info.get("departed"), receptor=info.get("first_receptor"),
                errors=len(state["decision_errors"]), checks=state["decision_checks"].tolist(),
                energy=message(state["mechanics"])["absolute_work"],
                latest=len(state["starts"])-len(ev["t"]))


def first_departure(pair, states, lineages, records):
    """Score the strongest paired sequence even if there is no such exposure."""
    labs = [Case(pair, "oppose", s).name for s in range(2)]
    a, b = [states[k] for k in labs]
    o, v = (lineages[k]["departed"] for k in labs)
    check(o == v, "different departure")
    divergence = first_diff(a["action"], b["action"], 0)
    receptor = first_diff(a["currents"][:, :8] >= 9.0625, b["currents"][:, :8] >= 9.0625, 0)
    info = dict(time=o, divergence=divergence, receptor=receptor, both=False, certified=False)
    if o < 0:
        return dict(info, loss="no departure")
    check(min([t for t in (divergence, receptor) if t >= 0]+[len(a["live"])]) > o,
          "premature divergence")
    if o+DEADLINE+ENDPOINT > len(a["live"]):
        return dict(info, loss="horizon")
    if o not in a["starts"] or not a["action"][o, 2*pair.source:2*pair.source+2].any():
        return dict(info, loss="no new Y")
    if not calibrated(pair, "oppose", a["forecast"][(o-10)//24]):
        return dict(info, loss="no prior X conflict")
    match = [r for r in records if r["scene"] == "oppose" and r["start"] == o and r["discord"]]
    if len(match) != 2:
        return dict(info, loss="no paired diagnostic receipt")
    check({r["side"] for r in match} == {0, 1}, "missing distinct powered assignments")
    if not all(r["assigned"] for r in match):
        return dict(info, loss="gate unresolved")
    if not all(r["first_x"] for r in match):
        return dict(info, loss="next movement missing or Y")
    if divergence < 0 or min(r["original"] for r in match) != divergence:
        return dict(info, loss="prior departure between worlds")
    positions = np.array([2*pair.axis, 2*pair.axis+1, 4+2*pair.axis, 5+2*pair.axis])
    if not np.array_equal(a["currents"][:divergence+1, positions] >= 9.0625,
                          b["currents"][:divergence+1, positions] >= 9.0625):
        return dict(info, loss="other X evidence")
    begin = (divergence-10)//24
    last = (max(r["original"] for r in match)-10)//24
    active = a["preference"][begin:last+1, 2*pair.axis:2*pair.axis+2]
    if not active.all(0).any() or not all(r["accuracy"] == 1 for r in match):
        return dict(info, loss="no shared effective direction")
    info["both"] = True
    if not all(r["diagnostic"] for r in match):
        return dict(info, loss="paired choice without full mediation")
    info["certified"] = True
    return dict(info, loss="complete")


def contrasts(pair, trials, records):
    """Equal weight to counterfactual worlds. No conditioning on departure or success."""
    fields = {}

    def compare(scene, split=False, rev=False, key="score"):
        values = [trials[Case(pair, scene, side, split, rev).name][key] for side in (0, 1)]
        return sum(values)/2

    direct = compare("oppose")
    for tag in ("oppose", "agree"):
        direct_score = compare(tag)
        reversed_score = compare(tag, False, True)
        mixed = compare(tag, True)
        restored = compare(tag, True, True)
        fields[tag+"_tied"] = direct_score
        fields[tag+"_reversed"] = reversed_score
        fields[tag+"_split"] = mixed
        fields[tag+"_restored"] = restored
        fields[tag+"_interaction"] = (direct_score+restored-mixed-reversed_score)/4
        fields[tag+"_identity"] = compare(tag, key="identity")
        fields[tag+"_both"] = compare(tag, key="both")
        fields[tag+"_usage"] = compare(tag, key="x_count")
        fields[tag+"_miss"] = compare(tag, key="x_opposed")
        discord = [r for r in records if r["scene"] == tag and r["discord"]]
        equal_credit = [r for r in records if r["scene"] == tag and not r["discord"]]
        fields[tag+"_eligible"] = len(discord)
        fields[tag+"_concordant"] = len(equal_credit)
        fields[tag+"_different"] = sum(int(r["accuracy"] != r["crossed"]) for r in discord)
        fields[tag+"_exchange"] = sum(r["accuracy"]-r["crossed"] for r in discord)/2
        fields[tag+"_omission"] = sum(r["accuracy"]-r["withheld"] for r in discord)/2
        fields[tag+"_witnesses"] = sum(r["diagnostic"] for r in discord)
        fields[tag+"_reversals"] = sum(r["reversal"] for r in discord)
    fields["specificity"] = fields["oppose_interaction"]-fields["agree_interaction"]
    for other in ("record", "all", "open", "foreign"):
        fields[other] = compare(other)
        fields[other+"_delta"] = direct-fields[other]
    fields["all_identity"] = compare("all", key="identity")
    fields["all_delta_open"] = fields["all"]-fields["open"]
    fields["all_delta_record"] = fields["all"]-fields["record"]
    fields["exchange_delta"] = fields["oppose_exchange"]-fields["agree_exchange"]
    return fields


def score_pair(root, pair):
    folder = root/pair.name
    manifest, receipts_check = lock(root, pair)
    trials, states, lines, records = {}, {}, {}, []
    for job, meta in zip(inventory(pair), manifest["lives"], strict=True):
        name = job.name
        data = unpack(folder/meta["file"]["path"], meta["file"]["digest"])
        check(len(data["action"]) == TICKS, "wrong horizon")
        line = meta["lineage"]
        trials[name] = describe(job, data, line)
        if job.exchange:
            probes = unpack(folder/meta["exchange"]["path"], meta["exchange"]["digest"])
            logs = message(probes["probes"])
            chosen = [asdict(e) for e in receipts(job, data)]
            check([{k: row[k] for k in e} for row, e in zip(logs, chosen, strict=True)] == chosen,
                  "probe census")
            records.extend(facts(job, data, entry, probes) for entry in logs)
            if job.scene == "oppose":
                states[name], lines[name] = data, line
    immediate = first_departure(pair, states, lines, records)
    return dict(group=pair.name, assignment=asdict(pair), execution=receipts_check, trials=trials,
                receipts=records, initial=immediate, measures=contrasts(pair, trials, records))


def distribution(matrix):
    """Birth bootstrap for descriptions. Four independent balanced blocks."""
    check(len(matrix) == 128, "primary panel")
    z = np.array([list(d.values()) for d in matrix], float)
    check(np.isfinite(z).all(), "invalid aggregate")
    names = list(matrix[0])
    check(all(list(v) == names for v in matrix), "misaligned comparisons")
    blocks = z.reshape(4, 32, -1).mean(1)
    # Resample the four independent replicates within each of the 32
    # assignments. The order of assignments is randomized in each block.
    rng = np.random.default_rng(91907)
    strata = {}
    for i, p in enumerate(PAIRS[:128]):
        key = (p.axis, p.source, p.posts, p.polarity, p.cue)
        strata.setdefault(key, []).append(i)
    check(len(strata) == 32 and all(len(row) == 4 for row in strata.values()), "unbalanced")
    draws = np.zeros((10000, len(names)))
    for row in strata.values():
        sampled = rng.choice(row, (len(draws), 4))
        draws += z[sampled].sum(1)/len(z)
    bounds = np.quantile(draws, (.025, .975), axis=0)
    return {k: dict(mean=float(z[:, j].mean()), sd=float(z[:, j].std(ddof=1)),
                    interval=bounds[:, j].tolist(), blocks=blocks[:, j].tolist(),
                    minimum=float(z[:, j].min()), maximum=float(z[:, j].max()),
                    positive=int((z[:, j] > 0.).sum()), negative=int((z[:, j] < 0.).sum()))
            for j, k in enumerate(names)}


def decisions(rows, dist):
    """Use exact signed counts for the directional thresholds."""
    def good(key):
        return min(dist[key]["blocks"]) > 1.e-12 and dist[key]["interval"][0] > 1.e-12

    def stable(key, width):
        return max(abs(t) for t in dist[key]["interval"]) < width-1.e-12

    denom = 491*8*len(rows)
    scores = {name: sum(round(r["measures"][name]*491*8) for r in rows)
              for name in ("oppose_interaction", "specificity", "oppose_tied")}
    prior = [r["initial"] for r in rows]
    census = Counter(r["loss"] for r in prior)
    support = {k: sum(r["measures"][k] > 0 for r in rows)
               for k in ("oppose_eligible", "agree_eligible", "oppose_concordant",
                         "agree_concordant", "oppose_witnesses")}
    for r in rows:
        check(all(x["queries"] == 491 for x in r["trials"].values()), "wrong calendar")
    passing = dict(
        powered=all(v >= .75-1.e-12 for v in dist["oppose_identity"]["blocks"]),
        allocation=(scores["oppose_tied"]*500 >= denom and
                    all(good(k) for k in ("oppose_tied", "record_delta", "open_delta"))),
        grouping=(scores["oppose_interaction"]*500 >= denom and
                  scores["specificity"]*500 >= denom and good("oppose_interaction") and
                  good("specificity") and stable("agree_interaction", .002)),
        unrestricted=(good("all_delta_open") and good("all_delta_record") and
                      min(dist["all_identity"]["blocks"]) >= .75-1.e-12),
        mediation=(min(support["oppose_eligible"], support["agree_eligible"]) >= 32 and
                   good("oppose_exchange") and good("exchange_delta") and
                   good("oppose_omission") and support["oppose_witnesses"] >= 4),
        paired_first=sum(r["certified"] for r in prior) >= 4)
    return dict(results=passing, support=support, first=dict(census))


def score(root, dest):
    dest.mkdir()
    rows = []
    for pair in PAIRS:
        outcome = score_pair(root, pair)
        write(dest/(pair.name+".json"), outcome)
        if pair.seed in FRESH:
            rows.append(outcome)
    dist = distribution([r["measures"] for r in rows])
    report = decisions(rows, dist)
    write(dest/"primary.json", dict(distribution=dist, **report))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    score(args.root, args.dest)
