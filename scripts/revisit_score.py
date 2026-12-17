"""Matched, after-the-fact A5a scoring. Requires a second, fully verified pass."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import traceback

import numpy as np

from scripts.calibrate_armature import canonical, write
from scripts.calibrate_indicator import hash_file
from scripts.revisit_bench import NAMES
from scripts.revisit_measures import (
    acute, average_pairs, check_panel, check_record, efficacy, errors, exposure,
    mean, omissions, opportunities, rhythms, stage, totals, vigor,
)
from scripts.revisit_plan import (
    COMPARISONS, LIVES, MODELS, PANEL, ROUTES, SEEDS, WINDOW, Life, cluster,
)
from scripts.revisit_record import message, put, unpack, vector
from scripts.revisit_study import check_passes, lock
from src.indicator_body import check


def ratio(a, b):
    return a/b if b else None


def comparison(lives, model, index, paths):
    """One reciprocal pair of changes against two same-history continuations."""
    result = {}
    labels = []
    changed, control = [], []
    for altered, original in paths:
        axis = int(altered[index+1] == "Y")
        check(altered[:index+1] == original[:index+1] and original[index+1] != altered[index+1],
              "not a matched switch")
        labels.append(axis)
        changed.append(lives[Life(model, altered).tag]["stages"][index][axis])
        control.append(lives[Life(model, original).tag]["stages"][index][axis])
    check(sorted(labels) == [0, 1], "reciprocal coverage")
    for segment in ("early", "late", "total"):
        by_side = []
        for rows in (changed, control):
            v = totals([row[segment] for row in rows],
                       ("new", "old", "slots", "signed", "pause", "empty", "eligible", "ties"))
            check(v["new"]-v["old"] == v["signed"] and
                  v["new"]+v["old"]+v["pause"]+v["empty"] == v["slots"], "allocation totals")
            v["movement"] = v["new"]+v["old"]
            v["fraction"] = ratio(v["new"], v["movement"])
            v["A"] = v["signed"]/v["slots"]
            by_side.append(v)
        left, right = by_side
        numerator = left["signed"]-right["signed"]
        result[segment] = dict(changed=left, sham=right, numerator=numerator,
                               D=numerator/(2*left["slots"]), added=left["new"]-right["new"])
    waits = [v for r in changed for v in r["wait"]]
    effective = [v for r in changed for v in r["effective"]]
    result.update(both=sum(max(r["wait"]) < WINDOW for r in changed),
                  events=sum(v < WINDOW for v in waits), wait=mean(waits),
                  effective_wait=mean(effective), effective_tested=len(effective),
                  successes=sum(v < WINDOW for v in effective) if effective else None)
    return result


def summary(lives, model):
    conditions = [lives[Life(model, name).tag] for name in ROUTES]
    compared = {k: comparison(lives, model, *v) for k, v in COMPARISONS.items()}
    compared["combined"] = sum(compared[k]["late"]["numerator"] for k in ("first", "restored"))
    compared["wait"] = mean([compared[k]["wait"] for k in ("first", "restored")])
    v = [sum(group) for group in zip(*(row["vigor"] for row in conditions))]
    work = sum(Fraction(row["vigor"][2]) for row in conditions)
    compared["vigor"] = v
    compared["work_ratio"] = [work.numerator, work.denominator]
    if model in PANEL:
        events = [e for v in conditions for e in v["omissions"]]
        compared["efficacy"] = [efficacy(events, a) for a in range(2)]
    return compared


def read_life(x, c, job, seen, pair, ids=None):
    metrics = check_record(x, job, c)
    indices = check_panel(x, c) if job.physical else None
    record = dict(physical=metrics["physical"], neural=metrics["neural"],
                  residual=metrics["residual"], exposures=exposure(x, c),
                  vigor=vigor(x, metrics, c.wiring), rhythm=rhythms(x))
    if job.kind == "path" or job.route in ROUTES:
        record["stages"] = [[stage(x, c, b, a, indices, job) for a in range(2)] for b in range(2)]
    if job.physical:
        record.update(omissions=omissions(x, job, c, metrics, indices, seen, pair),
                      opportunities=opportunities(x, c))
    if job.acute:
        record["acute"] = acute(x, c, ids)
    forecast = errors(x, c)
    record["errors"] = forecast if job.model == "intact" else {"all": forecast["all"]}
    return record


def read_cluster(folder, c, verified):
    check(folder.resolve() != verified.resolve(), "verification must be separate")
    table = lock(folder, c)
    original = folder/"manifest.json"
    replay = verified/"manifest.json"
    check(replay.read_bytes() == original.read_bytes(), "unverified recordings")
    receipts = check_passes(folder, verified, table)
    seen, pairs, lives = defaultdict(set), defaultdict(list), {}
    for job, meta in zip(LIVES, table["lives"], strict=True):
        x = unpack(folder/(job.tag+".xz"), meta["observation"]["digest"])
        ids = None
        if job.acute:
            graph = folder/f"graph-{job.model}-{job.phases(c)}.xz"
            ids = message(unpack(graph, meta["graph"]["digest"])["graph"])
        lives[job.tag] = read_life(x, c, job, seen[job.model], pairs[job.model], ids)
    models = {m: summary(lives, m) for m in MODELS}
    paths = [lives[Life("intact", r).tag] for r in ROUTES]
    gains = [v["neural"]["gains"] for v in paths]
    changed = sum(sum(r["recovery"]["changed"][:4]) for r in gains)
    n = sum(v["errors"]["all"][0] for v in paths)
    risk = np.array([v["errors"]["all"][2] for v in paths]).sum(0)
    levels = {name: ratio(float(z), n) for name, z in zip(NAMES, risk, strict=True)}
    branches = np.array([[r["signed"] for r in v["acute"]] for v in paths]).reshape(64, 5)
    extra = lives[Life("intact", "local", "reference").tag]["omissions"]
    scores = dict(seed=c.seed, checked=hash_file(original), runs=receipts, models=models, recovery_changes=changed,
                  acute=branches.sum(0).tolist(), readings=n, risks=levels,
                  specificity={m: average_pairs(pairs[m]) for m in ("intact", "rotate_pause")},
                  local=[efficacy(extra, a) for a in range(2)])
    return scores, lives


def allocation(table, k):
    rows = [v["models"]["intact"][k] for v in table]
    left = [r["late"]["changed"] for r in rows]
    right = [r["late"]["sham"] for r in rows]
    gain = [r["late"]["numerator"] for r in rows]
    contrasts = [r["late"]["D"] for r in rows]
    support = min(v["movement"] for v in left+right) >= 8
    def share(rows):
        return sum(Fraction(v["new"], v["movement"]) for v in rows)/len(rows)
    fraction = share(left) if support else None
    gap = fraction-share(right) if support else None
    added = [v["late"]["added"] for v in rows]
    signs = sum(v["both"] for v in rows)
    result = dict(contrasts=contrasts, mean=mean(contrasts), numerator=sum(gain),
                  leave_out=[mean(contrasts[:i]+contrasts[i+1:]) for i in range(len(contrasts))],
                  balanced=mean(contrasts[:4]), new_increase=added, signs=signs, support=support,
                  fraction=float(fraction) if support else None, gap=float(gap) if support else None)
    if k == "delayed":
        result["passed"] = sum(gain) > 0 and sum(x > 0 for x in gain) >= 4
    else:
        result["passed"] = (min(gain) > 0 and sum(gain) >= 42 and min(added) > 0 and signs >= 8
                            and support and fraction >= Fraction(3, 5) and gap >= Fraction(1, 5))
    return result


def vigor_ratio(target, comparator):
    """Compare integer doses and the exact sum of the measured binary64 work values."""
    def values(row):
        result = list(row["vigor"])
        result[2] = Fraction(*row["work_ratio"])
        return result
    a, b = values(target), values(comparator)
    return ([float(x/y) if y else None for x, y in zip(a, b)],
            all(y > 0 and 4*y <= 5*x and 4*x <= 5*y for x, y in zip(a, b)))


def conclude(table):
    check([v["seed"] for v in table] == list(SEEDS), "wrong paired clusters")
    gates = {k: allocation(table, k) for k in COMPARISONS}
    allocation_pass = all(v["passed"] for v in gates.values())
    physical = all(r["passed"] for v in table
                   for r in v["local"]+v["models"]["intact"]["efficacy"])
    armed = [v["models"] for v in table]
    base = "intact"
    delta = {k: [m[base]["combined"]-m[k]["combined"] for m in armed] for k in MODELS}
    beat = {k: min(row) > 0 and sum(row) >= 28 for k, row in delta.items()}
    matched = {}
    for k in ("common_return", "constant"):
        metrics = [vigor_ratio(m[base], m[k]) for m in armed]
        matched[k] = dict(ratios=[r for r, _ in metrics], passed=all(hit for _, hit in metrics))
    lever = all(beat[k] for k in ("a4", "a4_pool", "constant", "no_return", "common_return"))
    rotated = all(min(delta[k]) > 0 for k in ("rotate_movement", "rotate_credit"))
    loss = {k: [v["acute"][0]-v["acute"][j] for v in table]
            for j, k in enumerate(("uncut", "return", "recovery", "pause", "feedback"))}
    control = physical and allocation_pass and min(loss["return"]) > 0
    specific = {}
    for k in ("choice", "relative"):
        a, b = ([v["specificity"][m]["full"] for v in table] for m in (base, "rotate_pause"))
        specific[k] = (min(v["n"] for v in a+b) >= 20 and
                       all(x[k] > 0 and x[k] > y[k] for x, y in zip(a, b)))
    fast = [m["common_recovery"]["wait"]-m[base]["wait"] for m in armed]
    slow = [m["slow_common_recovery"]["wait"]-m["slow"]["wait"] for m in armed]
    eligibility = min(v["recovery_changes"] for v in table) > 0
    benchmark = {k: all(v["readings"] and v["risks"]["agent"] < v["risks"][k] for v in table)
                 for k in NAMES[2:]}
    return dict(seeds=SEEDS, stages=gates, physical=physical, allocation=allocation_pass,
                combined_denominator=112, advantages=delta, superiority=beat, matched=matched,
                both_rotations=rotated, acute_loss=loss, return_control=control,
                directional=control and rotated and lever and any(v["passed"] for v in matched.values()),
                support=specific, pause=control and all(specific.values()) and min(loss["pause"]) > 0,
                wait_fast=fast, wait_slow=slow, fast_revisit=eligibility and min(fast) > 0,
                general_revisit=eligibility and min(fast+slow) > 0,
                beat=benchmark, competitive=all(benchmark.values()))


def score(input_path, output):
    output.mkdir(exist_ok=False)
    table = []
    try:
        for seed in SEEDS:
            observed = input_path/str(seed)
            matches = list(input_path.glob(f"verify-{seed}-*"))
            check(len(matches) == 1, "need exactly one completed verification")
            metrics, data = read_cluster(observed, cluster(seed), matches[0])
            metrics["details"] = put(output/f"seed-{seed}.xz", {"observations": vector(data)}, True)
            table.append(metrics)
            print("checked", seed, flush=True)
        result = conclude(table)
        write(output/"score.json", dict(clusters=table, result=result))
        print(hash_file(output/"score.json"), canonical(result), flush=True)
    except BaseException:
        (output/"failure.txt").write_text(traceback.format_exc())
        write(output/"incomplete.json", table)
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    score(args.input, args.output)
