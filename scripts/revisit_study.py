"""A5a prospective simulation. One command per cluster and pass."""
import argparse
import json
import os
import secrets
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import resource
import tempfile
import time
import traceback

import numpy as np

from scripts.calibrate_armature import canonical, read, write
from scripts.calibrate_indicator import ASSET, hash_file
from scripts.initiative_pilot import fingerprint as previous, same
from scripts.revisit_bench import NAMES
from scripts.revisit_body import DOSES, EFFECTS, PHYSICAL
from scripts.revisit_plan import LIVES, N, SEEDS, cluster, inventory
from scripts.revisit_record import Matches, acquisition, put
from src.controllable_body import filtered_model, filtered_xml
from src.indicator_body import check

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(c):
    import mujoco
    core = ROOT.parent/"neuron-model"
    files = ["REVISIT_STUDY.md", "REVISIT.md", "src/revisit.py", "src/revisit_audit.py",
             "scripts/verify_revisit.py", "tests/test_revisit.py"]
    files += [str(p.relative_to(ROOT)) for pattern in (
        "scripts/revisit_*.py", "tests/test_revisit_*.py") for p in sorted(ROOT.glob(pattern))]
    check("scripts/revisit_score.py" in files and "tests/test_revisit_study.py" in files,
          "missing score or fixture source")
    shared = ["formal/Paula/Revisit.lean", "formal/verify_persistence.py",
              "neuron/streams/__init__.py", "neuron/__init__.py",
              "rust/src/lib.rs", "rust/Cargo.toml"]
    libdir = Path(mujoco.__file__).resolve().parent
    native = {f.name: hash_file(f) for f in sorted(libdir.iterdir())
              if f.is_file() and f.suffix in (".so", ".dylib", ".pyd", ".dll")}
    check(native, "MuJoCo build missing")
    return dict(prior=previous(), core={s: hash_file(core/s) for s in shared},
                sources={s: hash_file(ROOT/s) for s in files}, native=native,
                inventory=inventory(c), assignment=asdict(c), setup=asdict(c.layout),
                wiring=asdict(c.wiring), observer=NAMES, doses=DOSES,
                effects=EFFECTS, assay=[*PHYSICAL, "unlinked_residual"], n=N,
                instrument=sha256(filtered_xml(c.layout).replace(
                    str(ASSET.parent), "$ASSET").encode()).hexdigest())


def lock(folder, c):
    path = folder/"manifest.json"
    value = read(path)
    check([row["name"] for row in value["lives"]] == [j.tag for j in LIVES],
          "wrong inventory")
    same(folder/"environment.json", fingerprint(c), True)
    check(value["environment"] == hash_file(folder/"environment.json"), "environment drift")
    check(value["drives"]["sha"] == hash_file(folder/"drives.xz"), "drive drift")
    for j, rec in zip(LIVES, value["lives"], strict=True):
        check(rec["phase"] == j.phases(c) and rec["settlement"] == hash_file(folder/"settlement.npz"),
              "phase or birth drift")
        check(rec["graph"]["sha"] == hash_file(folder/f"graph-{j.model}-{j.phases(c)}.xz"),
              "graph drift")
        check(hash_file(folder/(j.tag+".xz")) == rec["observation"]["sha"], "observation drift")
    return value


def retain_error(folder, job, completed, raw, dirty, data):
    fail = folder/"failure"
    fail.mkdir()
    (fail/"traceback.txt").write_text(traceback.format_exc())
    write(fail/"progress.json", dict(current=job, completed=completed))
    for k, items in (("life", raw), ("branch", dirty), ("archive", data)):
        with (fail/(k+".npz")).open("xb") as f:
            np.savez_compressed(f, **items)


def execution_receipt(log, manifest, verify, token):
    lines = (log/"profile.jsonl").read_bytes()
    rows = [json.loads(line) for line in lines.splitlines()]
    check([r["name"] for r in rows] == [l.tag for l in LIVES], "missing execution")
    for r, job, case in zip(rows, LIVES, manifest["lives"], strict=True):
        check(r["wall"] > 0 and r["cpu"] > 0 and r["loop_ns"] > 0 and r["rss"] > 0
              and r["inspect_ns"] > 0 and r["store_ns"] > 0 and
              r["mode"] == ("verify" if verify else "acquire") and r["token"] == token
              and r["raw"] == case["raw"] and r["digest"] == case["observation"]["digest"]
              and r["ticks"] == N and r["pid"] == rows[0]["pid"], "execution binding")
    return dict(token=token, mode=rows[0]["mode"], pid=rows[0]["pid"], jobs=len(rows),
                cpu=rows[-1]["cpu"], wall=rows[-1]["wall"], rss=max(r["rss"] for r in rows),
                profile=sha256(lines).hexdigest(), source=manifest["environment"],
                manifest=hash_file(log/"manifest.json"))


def check_passes(folder, verified, manifest):
    check(folder.resolve() != verified.resolve(), "need separate executions")
    receipts = []
    for i, log in enumerate((folder, verified)):
        value = read(log/"execution.json")
        check(not (log/"failure").exists() and read(log/"manifest.json") == manifest,
              "technical failure or missing pass")
        check(execution_receipt(log, manifest, bool(i), value["token"]) == value,
              "execution record mismatch")
        receipts.append(value)
    check(all(receipts[0][key] != receipts[1][key] for key in ("token", "profile")),
          "repeated execution receipt")
    return receipts


def run(folder, seed, verify=False):
    c = cluster(seed)
    if not verify:
        folder.mkdir(exist_ok=False)
    log = Path(tempfile.mkdtemp(prefix="verify-"+str(seed)+"-", dir=folder.parent)) if verify else folder
    print(log, flush=True)
    raw, dirty, data, cases = {}, {}, {}, []
    token = secrets.token_hex(16)
    phase = "start"
    start, cpu = time.perf_counter(), time.process_time()
    try:
        source = same(folder/"environment.json", fingerprint(c), verify)
        checks = Matches(c)
        model = filtered_model(c.layout)
        if verify:
            lock(folder, c)
        with (log/"profile.jsonl").open("x") as profiles:
            for i, job in enumerate(LIVES):
                phase = job.tag
                row = dict(name=phase, token=token, pid=os.getpid(),
                           mode="verify" if verify else "acquire")
                raw, dirty, data = {}, {}, {}
                receipt = acquisition(c, job, model, checks, folder, not verify, raw, dirty, data, row)
                cases.append(receipt)
                row.update(raw=receipt["raw"], digest=receipt["observation"]["digest"],
                           ticks=len(raw["packed"]), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           cpu=time.process_time()-cpu, wall=time.perf_counter()-start)
                profiles.write(canonical(row)+"\n")
                profiles.flush()
                if (i+1) % 8 == 0 or i+1 == len(LIVES):
                    print("completed", seed, i+1, len(LIVES), row["wall"], row["rss"], flush=True)
        phase = "closure"
        out = dict(environment=source, lives=cases,
                   drives=put(folder/"drives.xz", checks.tapes, not verify))
        if verify:
            same(folder/"manifest.json", out, True)
        write(log/"manifest.json", out)
        check(lock(folder, c) == out, "final identity")
        write(log/"execution.json", execution_receipt(log, out, verify, token))
    except BaseException:
        retain_error(log, phase, cases, raw, dirty, data)
        raise
    print(hash_file(log/"manifest.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("seed", type=int, choices=SEEDS)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run(args.folder, args.seed, args.verify)
