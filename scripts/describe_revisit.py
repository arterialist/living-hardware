"""A5a supplementary records. Read only completed evidence, never run a subject.

Run after the two acquisition passes and both scoring passes. Structured cells
are JSON values in tab-separated output. Keep missing values distinct from zero.
"""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import gzip
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path

import numpy as np

from scripts.initiative_effect import leads
from scripts.revisit_bench import NAMES
from scripts.revisit_body import DOSES, EFFECTS, PHYSICAL
from scripts.revisit_plan import COMPARISONS, LIVES, MODELS, ROUTES, SEEDS, Life, cluster
from scripts.revisit_record import message, unpack

CUT = ("uncut", "return", "recovery", "pause", "feedback")
FIELDS = (*PHYSICAL, "unlinked_residual")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def cell(v):
    if isinstance(v, (list, dict, tuple)):
        return json.dumps(v, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if isinstance(v, np.generic):
        return v.item()
    return v


@contextmanager
def tables(output):
    output.mkdir(exist_ok=False)
    writers, ledger = {}, {}
    with ExitStack() as stack:
        def add(name, **row):
            if name not in writers:
                raw = stack.enter_context((output/(name+".tsv.gz")).open("xb"))
                z = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                       compresslevel=2, mtime=0))
                f = stack.enter_context(TextIOWrapper(z, encoding="utf8", newline=""))
                w = csv.writer(f, delimiter="\t", lineterminator="\n")
                w.writerow(row.keys())
                writers[name] = w
                ledger[name] = dict(rows=0, columns=list(row))
            require(list(row) == ledger[name]["columns"], "column mismatch in "+name)
            writers[name].writerow([cell(v) for v in row.values()])
            ledger[name]["rows"] += 1
        yield add
    for name, metadata in ledger.items():
        metadata["sha256"] = sha(output/(name+".tsv.gz"))
    with (output/"tables.json").open("x") as f:
        json.dump(ledger, f, indent=2, sort_keys=True)


def pairs(add, seed, bundle, records):
    for model in MODELS:
        m = bundle["models"][model]
        onset, active, work, units = m["vigor"]
        add("models", seed=seed, model=model, combined=m["combined"]/112,
            wait=m["wait"], starts=onset, motor_ticks=active, work_J=work, impulse_Nms=units/6250)
        for stage, (index, directions) in COMPARISONS.items():
            v = m[stage]
            add("stages", seed=seed, model=model, stage=stage, early=v["early"]["D"],
                late=v["late"]["D"], whole=v["total"]["D"], both=v["both"],
                trials=v["events"], wait=v["wait"], effects=v["successes"],
                effect_wait=v["effective_wait"], effect_n=v["effective_tested"])
            for changed, sham in directions:
                axis = int(changed[index+1] == "Y")
                for side, route in (("changed", changed), ("unchanged", sham)):
                    data = records[Life(model, route).tag]["stages"][index][axis]
                    base = dict(seed=seed, model=model, stage=stage, axis=axis, route=route, side=side)
                    add("waits", **base, signs=data["wait"], effects=data["effective"])
                    for part in ("early", "late"):
                        add("directions", **base, part=part, **data[part])
                    if side == "changed":
                        for loss in data["loss"]:
                            add("return_loss", **base, **loss)
        for axis, info in enumerate(m.get("efficacy", [])):
            add("efficacy", seed=seed, model=model, axis=axis, panel="routes", **info)
    for axis, info in enumerate(bundle["local"]):
        add("efficacy", seed=seed, model="intact", axis=axis, panel="local", **info)
    for model, scopes in bundle["specificity"].items():
        for subset, stats in scopes.items():
            add("specificity", seed=seed, model=model, subset=subset, **stats)


def nominal(row, job, c):
    """Signed starts by the recorded connection, even during external playback."""
    if job.route not in ROUTES:
        return None
    phase = sum(t <= row["t"] for t in c.boundaries)
    axis = int(job.route[phase] == "Y")
    return sum(row["counts"][a]*(1 if key//2 == axis else -1)
               for a, (key, _) in enumerate(leads(c.wiring)))


def observations(add, seed, job, record):
    base = dict(seed=seed, life=job.tag)
    c = cluster(seed)
    add("body", **base, **record["physical"], replay_residual=record["residual"])
    n = record["neural"]
    add("brain", **base, cells=n["cells"], contacts=n["contacts"], delivered=n["delivered"],
        spikes=n["spikes"], gain=n["gain"], gains=n.get("gains"), clipping=n.get("clipping"),
        instructors=n.get("instructors"), proposal=n["proposal"], pending=n["pending"],
        ready=n["ready"], starts=n["starts"], prefix_control=n["counterfactual_suffix"])
    for j, v in enumerate(record["exposures"]):
        add("exposure", **base, phase=j, **v)
    for j, v in enumerate(record["rhythm"]):
        add("rhythm", **base, pointer=j, **v)
    for key, (count, high, sums) in record["errors"].items():
        add("forecast", **base, stratum=key, n=count, high=high, **dict(zip(NAMES, sums, strict=True)))
    for event in record.get("omissions", []):
        add("omissions", **base, **event)
    for kind, v in record.get("opportunities", {}).items():
        add("opportunities", **base, kind=kind, **v)
    for row in record.get("acute", []):
        moves = sum(row["counts"][:4])
        signed = row["signed"]
        require((moves+signed) % 2 == 0 and abs(signed) <= moves, "invalid acute row")
        add("forks", **base, lesion=CUT[row["cut"]], local=(moves+signed)//2,
            external=(moves-signed)//2, pauses=row["counts"][4],
            nominal=nominal(row, job, c), **row)


def branches(add, seed, job, x):
    # The raw body arrays distinguish signed and absolute effects, onset and
    # calendar windows, and the two doses at every candidate. No aggregation.
    require(x["measures"].shape == (len(x["anchor"]), len(DOSES), len(FIELDS))
            and x["effects"].shape == (len(x["anchor"]), len(DOSES), len(EFFECTS)),
            "physical trial order")
    for i, (t, a, q, stop) in enumerate(x["anchor"]):
        for j, dose in enumerate(DOSES):
            add("mechanical", seed=seed, life=job.tag, trial=i, tick=t, candidate=a, query=q,
                stop=stop, dose=dose, angles=x["angles"][i, j].tolist(),
                outcomes=x["outcomes"][i, j].tolist(),
                **dict(zip(FIELDS, x["measures"][i, j], strict=True)),
                **dict(zip(EFFECTS, x["effects"][i, j], strict=True)))


def export(root, output):
    folders = [root/"score1", root/"score2"]
    for f in folders:
        require(not (f/"failure.txt").exists(), "failed scoring pass")
    require(folders[0].resolve() != folders[1].resolve(), "duplicate score directory")

    def matched(name):
        left, right = (folder/name for folder in folders)
        require(left.read_bytes() == right.read_bytes(), "different scoring passes")
        return left

    scores = json.loads(matched("score.json").read_bytes())
    with tables(output) as add:
        for seed, bundle in zip(SEEDS, scores["clusters"], strict=True):
            d = root/"data"/str(seed)
            verified, = d.parent.glob(f"verify-{seed}-*")
            require(seed == bundle["seed"] and
                    sha(d/"manifest.json") == sha(verified/"manifest.json") == bundle["checked"],
                    "unverified seed")
            raw = json.loads((d/"manifest.json").read_bytes())["lives"]
            path = matched(f"seed-{seed}.xz")
            require(sha(path) == bundle["details"]["sha"], "changed details")
            data = message(unpack(path, bundle["details"]["digest"])["observations"])
            require(set(data) == {j.tag for j in LIVES}, "incomplete lives")
            pairs(add, seed, bundle, data)
            for job, receipt in zip(LIVES, raw, strict=True):
                f = d/(job.tag+".xz")
                meta = receipt["observation"]
                require(receipt["name"] == job.tag and sha(f) == meta["sha"], "changed record")
                observations(add, seed, job, data[job.tag])
                if job.physical:
                    branches(add, seed, job, unpack(f, meta["digest"]))
            print(seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.root, args.output)
