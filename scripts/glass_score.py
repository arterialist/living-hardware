"""Registered A7a decisions. Validate every paired receipt before opening observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_armature import write
from scripts.glass_forecast import METHODS, STRATA, VIEWS
from scripts.glass_plan import CONTRASTS, DELAY, FRAMES, JOBS, TIMES, TRIALS, late, queries
from scripts.glass_study import fingerprint, lock, verify
from scripts.glass_use import CUTS, EFFECTS, movement
from src.indicator_body import check
from src.initiative_audit import equal
from src.looking_glass import HEIGHT, WIDTH

SLOTS = int(2*len(late()))
SCALE = len(CONTRASTS)*HEIGHT*WIDTH


def issued(data, j, selection):
    k = data["events"+str(j)][:, 0]
    which = np.isin(k, selection)
    err = data["errors"+str(j)][which].sum(0)
    n = data["sizes"+str(j)][which].sum(0)
    return dict(starts=int(which.sum()), denominator=n.tolist(),
                loss={tag: dict(zip(METHODS, (err[:, h]/n[h]).tolist(), strict=True)) if n[h]
                      else None for h, tag in enumerate(STRATA)})


def summary(data, idx, j, home):
    """Exact integer contrasts. Division occurs only for display."""
    away = home ^ 1
    g = data["exact_gain4"][idx, 0, j, :, -1].sum(0)
    common = data["exact_gain4"][idx, 1, j, :, -1].sum(0)
    d = data["exact_dot2"][idx, 0, j, :, -1].sum(0)
    old = data["unchanged_dot2"][idx, j, :, -1].sum(0)
    energy = data["exact_energy"][idx, home, -1].sum()
    opposed = data["opponent_dot2"][idx, j, home, -1].sum(0)
    align = int(g[home]-g[away])
    start = 4*int(old[home]-old[away])
    check(align == 4*int(d[home]-d[away]), "penalty failed to cancel")
    side = {}
    for v, tag in enumerate(VIEWS):
        side[tag] = {str(t): [data["gain"][idx, v, j, s, h].mean().item()
                              for s in (home, away)] for h, t in enumerate(TIMES)}
    return dict(home=home, probes=len(idx), dot2=int(d[home]), opponent2=opposed.tolist(),
                E=int(energy), G4=int(g[home]), partner4=int(g[away]), A4=align,
                old4=start, update4=align-start, averaged4=int(common[home]),
                correct2=1+int(np.sign(align)), alt=side)


def effects(rows):
    check(rows.shape[1] == len(EFFECTS) and np.isfinite(rows).all(), "invalid optical responses")
    n = {key: rows[:, j] for j, key in enumerate(EFFECTS)}
    r = {key: int(v.sum()) for key, v in n.items() if key in (
        "missing", "affected", "realized", "against_cut", "against_reverse", "matched_sites",
        "same_vote", "other_vote", "pause_vote", "same_fix", "other_fix", "pause_fix",
        "same_loss", "other_loss", "pause_loss", "no_missing")}
    raw = 3*n["against_others"]
    check(np.max(np.abs(np.rint(raw)-raw), initial=0) < 1.e-10, "nonintegral choice sum")
    r.update(n=len(rows), moved=int((n["movement"] < 4).sum()),
             other3=int(np.rint(raw).sum()), beneficial=int((n["realized"] > 0).sum()),
             harmful=int((n["realized"] < 0).sum()), without_change=int((n["affected"] == 0).sum()))
    return r


def acute(data):
    rows = np.concatenate((data["interrupt0_cuts"], data["interrupt1_cuts"]))
    check(rows.shape[1] == len(CUTS), "cut structure")
    real = {(int(r[0]), int(r[1])): r for r in data["real"]}
    standard = {(int(r[0]), int(r[1])): r for r in data["standard"]}
    check(len(real) == len(data["real"]) and len(standard) == len(data["standard"]),
          "repeated motion")
    a = dict(available=len(rows), changes=0, new=0, removed=0, altered=0, reversals=0,
             timing=0, pause=0, redirect_standard=0, redirect_actual=0, late_proposals=0)
    for k, j, _, ta, left, tb, right, _, _, _, future in rows.tolist():
        a["late_proposals"] += future
        x, y = movement(left), movement(right)
        if x == y:
            a["pause"] += int(left != right)
            a["timing"] += int(left == right and ta != tb)
            continue
        a["changes"] += 1
        std = standard[k, j]
        check(tuple(std[5:7]) == (x, y), "changed command pair")
        if y == 4:
            a["new"] += 1
        elif x == 4:
            a["removed"] += 1
        else:
            a["altered"] += 1
            a["reversals"] += int((x ^ 1) == y)
            obs = real[k, j]
            check(obs[5] == x and obs[3] == ta, "wrong factual response")
            a["redirect_standard"] += int(std[EFFECTS.index("against_cut")])
            a["redirect_actual"] += int(obs[EFFECTS.index("lead"+str(x))] -
                                        obs[EFFECTS.index("lead"+str(y))])
    check(a["changes"] == len(standard), "lost cut decisions")
    return a


def conjunction(periods, data, z):
    """Redirection at a time with already-matured, within-subject alignment evidence."""
    out = np.zeros((2, 2, 3), dtype=np.int64)
    factual = {(int(r[0]), int(r[1])): r for r in z["real"]}
    for row in z["standard"]:
        k, j, home, _, _, a, b = map(int, row[:7])
        span = k//FRAMES
        if span == 0 or max(a, b) >= 4:
            continue
        period = periods[span][j]["late"]
        check(home == period["home"], "wrong body at redirection")
        pos = (k-DELAY)//50
        check(queries()[pos]//FRAMES == span and queries()[pos]+DELAY <= k, "future comparison")
        g = data["exact_gain4"][pos, 0, j, :, -1]
        old = data["unchanged_dot2"][pos, j, :, -1]
        same = int(g[home]-g[home ^ 1])
        initial = 4*int(old[home]-old[home ^ 1])
        if period["A4"] > 0 and period["update4"] > 0 and same > max(initial, 0):
            before = factual[k, j]
            actual = int(before[EFFECTS.index("lead"+str(a))]-before[EFFECTS.index("lead"+str(b))])
            out[span-1, j] += (1, int(row[EFFECTS.index("against_cut")]), actual)
    return out.tolist()


def examine(trial, case, z):
    """Produce one fixed record per dyad. Only compact observer fields are read."""
    data = {k[9:]: z[k] for k in z if k.startswith("observed_") and "estimates" not in k}
    series = queries()
    w = trial.wiring(case)
    equal(z["wiring"], w, "moved labels")
    periods = []
    for span in range(3):
        pair = []
        base = span*FRAMES
        for j in (0, 1):
            home = trial.order(case)[span] ^ j
            result = {}
            for name, start in (("early", base), ("late", base+FRAMES//2)):
                band = np.arange(start, start+FRAMES//2)
                idx = np.flatnonzero(np.isin(series, band))
                check(len(idx) == 10, "missing opportunities")
                item = summary(data, idx, j, home)
                item["factual"] = issued(data, j, band)
                events = data["events"+str(j)]
                actions = events[np.isin(events[:, 0], band), 1]
                item["actions"] = np.bincount(actions, minlength=5).tolist()
                result[name] = item
            result["transition4"] = (data["exact_gain4"][span*20:(span+1)*20, 0, j, home, -1]
                                     -data["exact_gain4"][span*20:(span+1)*20, 0, j, 1-home, -1]).tolist()
            pair.append(result)
        periods.append(pair)
    stats = {k[12:]: z[k].tolist() for k in z if k.startswith("measurement_")
             and k[12:] in ("joint_contact", "position", "moment", "limits", "angle",
                             "peak_speed", "contact", "dose", "work", "drive")}
    stats["clips"] = int(z["measurement_clip"].sum())
    stats["active"] = int(np.count_nonzero(z["measurement_new"]))
    stats["threshold_gap"] = float(z["measurement_near"].min())
    stats["overlap"] = int(z["visible"][:, 2].sum())
    stats["edge"] = int(z["visible"][:, 3].sum())
    stats["alternate_overlap"] = int(sum(z[k][..., 2].sum() for k in z if k.endswith("_visible")))
    stats["alternate_contacts"] = sum(len(z[k]) for k in z if k.endswith("_contacts"))
    stats["minimum"] = z["visible"][:, :2].min(0).tolist()
    stats["support"] = [int((z["votes"+str(j)] >= 2).any(1).sum()) for j in (0, 1)]
    stats["saturated"] = [int((z["votes"+str(j)] > 1000).sum()) for j in (0, 1)]
    stats["near_readout"] = np.minimum(z["credit0_gap"], z["credit1_gap"]).tolist()
    stats["boundary_starts"] = [int(data["censored"+str(j)]) for j in (0, 1)]
    result = dict(periods=periods, measurements=stats, real=effects(z["real"]))
    if case == "cross":
        result.update(acute=acute(z), standard=effects(z["standard"]),
                      together=conjunction(periods, data, z))
    return result


def get(unit, case, period, j):
    return unit[case]["periods"][period][j]["late"]


def predictions(units):
    """Mean errors within each period/brain. No renormalization across missing dyads."""
    answer = []
    for t in range(3):
        row = []
        for j in range(2):
            scores = [get(unit, "cross", t, j)["factual"]["loss"]["all"] for unit in units]
            passed = False
            means = None
            if all(s is not None for s in scores):
                means = {name: sum(s[name] for s in scores)/len(scores) for name in METHODS}
                passed = all(means[name]-means["forecast"] > 1.e-12
                             for name in METHODS if name != "forecast")
            row.append(dict(pass_all=passed, brier=means))
        answer.append(row)
    return answer


def decisions(units):
    check(len(units) == 16, "a fresh block must be complete")
    arms, tests = {}, dict(correspondence=True, following=True, quantitative=True, signed=True)
    for case in ("cross", "stay"):
        records = []
        for t in range(3):
            row = []
            pairs = sum(all(get(u, case, t, j)["A4"] > 0 for j in (0, 1)) for u in units)
            updates = sum(all(get(u, case, t, j)["update4"] > 0 for j in (0, 1)) for u in units)
            for j in range(2):
                cells = [get(u, case, t, j) for u in units]
                n = {key: sum(c[key] for c in cells) for key in (
                    "correct2", "A4", "dot2", "E", "G4", "averaged4", "old4", "update4")}
                n["coverage"] = sum(c["E"] > 0 for c in cells)
                n["signs"] = [sum(c["opponent2"][s] for c in cells) for s in (0, 1)]
                n["ties"] = sum(c["A4"] == 0 for c in cells)
                tests["correspondence"] &= (n["coverage"] == 16 and n["correct2"] >= 24
                                             and n["A4"] > 0 and n["dot2"] > 0 and pairs >= 10)
                tests["quantitative"] &= n["G4"] > max(0, n["averaged4"]) and n["dot2"] > 0
                tests["signed"] &= min(n["signs"]) > 0
                if case == "cross" and t:
                    stay = sum(get(u, "stay", t, j)["update4"] for u in units)
                    tests["following"] &= n["update4"] > max(0, stay) and updates >= 10
                row.append(n)
            records.append(dict(arms=row, pairs=pairs, updates=updates))
        arms[case] = records
    sustained = sum(all(get(u, "cross", t, j)["A4"] > 0 for t in range(3) for j in (0, 1))
                    for u in units)
    tests["following"] &= sustained >= 9 and tests["correspondence"]
    tests["quantitative"] &= tests["correspondence"]
    tests["signed"] &= tests["correspondence"]
    rivals = predictions(units)
    tests["predictive"] = all(item["pass_all"] for row in rivals for item in row)
    active = [u["cross"]["acute"] for u in units]
    totals = {k: sum(a[k] for a in active) for k in active[0]}
    totals["affected"] = sum(a["changes"] > 0 for a in active)
    totals["redirected"] = sum(a["altered"] > 0 for a in active)
    tests["recruited"] = totals["changes"] >= 40 and totals["affected"] >= 12
    standard = {k: sum(u["cross"]["standard"][k] for u in units)
                for k in units[0]["cross"]["standard"]}
    actual = {case: {k: sum(u[case]["real"][k] for u in units)
                     for k in units[0][case]["real"]} for case in JOBS}
    motion = actual["cross"]
    better = {k: motion["realized"] > actual[k]["realized"]
              for k in ("open", "reverse", "diffuse", "vertical", "horizontal")}
    tests["selection"] = (tests["recruited"] and totals["altered"] >= 20 and
                          totals["redirected"] >= 8 and totals["redirect_actual"] > 0 and
                          totals["redirect_standard"] > 0 and standard["against_cut"] > 0 and
                          standard["other3"] > 0 and motion["realized"] > 0 and
                          motion["against_reverse"] > 0 and motion["other3"] > 0 and
                          all(better.values()))
    shared = np.array([u["cross"]["together"] for u in units], np.int64)
    n = np.count_nonzero(shared[..., 0], axis=0)
    same = (n >= 4).all() and (shared.sum(0)[..., 1:] > 0).all()
    tests["body_specific_use"] = tests["following"] and tests["selection"] and bool(same)
    return dict(joint_cases=n.tolist(), joint_sums=shared.sum(0).tolist(), arms=arms, sustained=sustained, rivals=rivals, acute=totals, physical=actual,
                standard=standard, outperformed=better, passed=tests, slots=len(units)*SLOTS)


def score(root, dest):
    frozen = fingerprint()
    receipts = {t.name: lock(root, t, sources=frozen) for t in TRIALS}
    dest.mkdir()
    write(dest/"replications.json", {name: obj[1] for name, obj in receipts.items()})
    enrolled = {}
    for trial in TRIALS:
        unit = {}
        for entry in receipts[trial.name][0]["trials"]:
            case = entry["name"]
            path = root/trial.name/(case+"-evidence.npz")
            verify(path, entry["evidence"])
            with np.load(path, allow_pickle=False) as z:
                unit[case] = examine(trial, case, z)
        write(dest/(trial.name+".json"), unit)
        enrolled.setdefault(trial.group, []).append(unit)
    check(len(enrolled["anchors"]) == 5, "historical pair panel")
    groups = [decisions(enrolled[g]) for g in ("fresh1", "fresh2")]
    result = {k: all(per["passed"][k] for per in groups) for k in groups[0]["passed"]}
    write(dest/"primary.json", dict(blocks=groups, admitted=result))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    score(args.root, args.dest)
