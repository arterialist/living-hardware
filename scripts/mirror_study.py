"""Acquire or independently repeat a fixed A6a MuJoCo cohort, one birth and rig."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import secrets
import time
import traceback

import mujoco
import numpy as np

from scripts.calibrate_armature import canonical, read, write
from scripts.calibrate_indicator import ASSET, hash_file
from scripts.initiative_pilot import fingerprint as baseline, same
from scripts.mirror_archive import Sources, acquire
from scripts.mirror_bench import PROBES, SIDES
from scripts.mirror_effect import HEAD, LOOKS, BRANCHES
from scripts.mirror_neural import ACUTE, CUTS, anatomy
from scripts.mirror_plan import SEEDS, TICKS, inventory, rig
from scripts.mirror_record import FIELDS, WIDTHS
from scripts.revisit_record import put, vector
from src.indicator_body import check
from src.mirror import mirror
from src.mirror_body import model, xml

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "MIRROR.md", "MIRROR_STUDY.md",
    "src/mirror.py", "src/mirror_audit.py", "src/mirror_body.py", "src/revisit_audit.py",
    "scripts/mirror_archive.py", "scripts/mirror_bench.py", "scripts/mirror_effect.py",
    "scripts/mirror_neural.py", "scripts/mirror_plan.py", "scripts/mirror_record.py",
    "scripts/mirror_study.py", "scripts/mirror_score.py", "scripts/verify_mirror.py",
    "scripts/verify_mirror_paths.py", "scripts/revisit_bench.py", "scripts/revisit_record.py",
    "scripts/revisit_body.py", "scripts/revisit_neural.py", "scripts/revisit_plan.py",
    "src/revisit.py", "tests/test_mirror.py", "tests/test_mirror_study.py",
)


def fingerprint(seed, code):
    setup = rig(code)
    shared = ("formal/Paula/Mirror.lean", "formal/Paula/Revisit.lean",
              "formal/Paula/Initiative.lean", "formal/verify_persistence.py",
              "neuron/__init__.py", "neuron/streams/__init__.py", "rust/src/lib.rs", "rust/Cargo.toml")
    lib = Path(mujoco.__file__).resolve().parent
    native = {p.name: hash_file(p) for p in lib.iterdir()
              if p.is_file() and p.suffix in (".so", ".dylib", ".pyd", ".dll")}
    check(native, "missing MuJoCo binaries")
    return dict(prior=baseline(), seed=seed, cohort=SEEDS, setup=asdict(setup),
                source={k: hash_file(ROOT/k) for k in FILES},
                core={k: hash_file(ROOT.parent/"neuron-model"/k) for k in shared}, native=native,
                instrument=sha256(xml(setup).replace(str(ASSET.parent), "$ASSET").encode()).hexdigest(),
                version="A6a", ticks=TICKS, fields=FIELDS, widths=WIDTHS, acute=ACUTE, cuts=CUTS,
                panel=HEAD, looks=LOOKS, doses=BRANCHES, rivals=PROBES, sides=SIDES,
                jobs=[(asdict(j), j.name, j.birth(seed), asdict(j.world), j.acute, j.dense)
                      for j in inventory(seed)])


def label(seed, code):
    return f"birth-{seed}-rig-{code}"


def key(job, seed):
    return f"{job.variant}-{job.birth(seed)}"


def packet(path, data, save):
    receipt = put(path, data, save)
    receipt["path"] = path.name
    return receipt


def preserve(log, failure, job, state, pending):
    d = log/"failed"
    d.mkdir()
    (d/"reason.txt").write_text(failure)
    write(d/"trial.json", dict(job=job))
    for name, fields in (("raw", pending), ("summary", state)):
        with (d/(name+".npz")).open("xb") as f:
            np.savez_compressed(f, **fields)


def stamp(log, rowset, token, mode, source, observations):
    profile = log/"profile.jsonl"
    rows = [json.loads(r) for r in profile.read_text().splitlines()]
    check([r["name"] for r in rows] == [r["name"] for r in rowset], "execution inventory")
    for record, task in zip(rows, rowset, strict=True):
        check(record["mode"] == mode and record["token"] == token and
              record["pid"] == rows[0]["pid"] and record["elapsed"] > 0 and record["cpu"] > 0
              and record["rss"] > 0 and record["at"]["birth"] > 0 and
              record["hash"] == task["file"]["digest"], "execution provenance")
    return dict(profile=hash_file(profile), token=token, mode=mode, count=len(rows),
                pid=rows[0]["pid"], source=source, records=observations,
                total=sum(r["elapsed"] for r in rows), cpu=sum(r["cpu"] for r in rows),
                rss=max(r["rss"] for r in rows))


def verify_file(root, info, name):
    check(info["path"] == name and info["sha"] == hash_file(root/name)
          and info["size"] == (root/name).stat().st_size, "archive integrity "+name)


def lock(root, seed, code, repeats=True):
    folder = root/label(seed, code)
    source = same(folder/"environment.json", fingerprint(seed, code), True)
    manifest = folder/"inventory.json"
    value = read(manifest)
    check(source == value["environment"], "source drift")
    jobs = inventory(seed)
    check([j.name for j in jobs] == [r["name"] for r in value["lives"]], "missing lives")
    check(set(value["graphs"]) == {key(j, seed) for j in jobs}, "graph inventory")
    for name, info in value["graphs"].items():
        verify_file(folder, info, "graph-"+name+".xz")
    for job, case in zip(jobs, value["lives"], strict=True):
        check(case["graph"] == key(job, seed), "wrong anatomy")
        verify_file(folder, case["file"], job.name+".xz")
        if job.dense:
            verify_file(folder, case["dense"], job.name+"-full.xz")
        else:
            check(case["dense"] is None, "unexpected dense data")
    receipts = []
    for mode in (("initial", "repeat") if repeats else ("initial",)):
        log = folder if mode == "initial" else root/("repeat-"+label(seed, code))
        saved = read(log/"receipt.json")
        check(not (log/"failed").exists() and
              saved == stamp(log, value["lives"], saved["token"], mode, source, hash_file(manifest)),
              "invalid replication")
        receipts.append(saved)
    if repeats:
        for k in ("profile", "token"):
            check(receipts[0][k] != receipts[1][k], "missing replication")
    return value, receipts


def run(root, seed, code, repeat):
    check(root.is_dir(), "need an existing output directory")
    folder = root/label(seed, code)
    log = root/("repeat-"+folder.name) if repeat else folder
    log.mkdir()
    mode = "repeat" if repeat else "initial"
    token = secrets.token_hex(16)
    p_cache, graphs, lives, state, pending = {}, {}, [], {}, {}
    at = "source"
    try:
        if repeat:
            lock(root, seed, code, False)
        frozen = fingerprint(seed, code)
        environment = same(folder/"environment.json", frozen, repeat)
        db = Sources()
        m = model(rig(code))
        with (log/"profile.jsonl").open("x") as profile:
            for job in inventory(seed):
                at = job.name
                start = time.perf_counter()
                cpu = time.process_time()
                pending, state, times = {}, {}, {}

                def elapsed():
                    return time.perf_counter()-start

                name = key(job, seed)
                if name not in graphs:
                    p = mirror(job.birth(seed), job.variant)
                    p_cache[name] = p
                    graphs[name] = packet(folder/("graph-"+name+".xz"),
                                          dict(graph=vector(anatomy(p))), not repeat)
                state, dense, origins, pairs = acquire(m, p_cache[name], job, db, pending, times, elapsed)
                info = packet(folder/(at+".xz"), state, not repeat)
                extra = None if dense is None else packet(folder/(at+"-full.xz"), dense, not repeat)
                lives.append(dict(name=at, graph=name, lineage=origins, contacts=pairs,
                                  file=info, dense=extra))
                profile.write(canonical(dict(name=at, hash=info["digest"], at=times,
                                             elapsed=elapsed(), cpu=time.process_time()-cpu,
                                             rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                             pid=os.getpid(), token=token, mode=mode))+"\n")
                profile.flush()
                if len(lives) % 16 == 0:
                    print(mode, folder.name, len(lives), flush=True)
                del dense
        at = "final"
        check(fingerprint(seed, code) == frozen, "source changed during acquisition")
        path = folder/"inventory.json"
        records = same(path, dict(environment=environment, graphs=graphs, lives=lives), repeat)
        write(log/"receipt.json", stamp(log, lives, token, mode, environment, records))
        lock(root, seed, code, repeat)
        print(mode, folder.name, len(lives), records, flush=True)
    except BaseException:
        preserve(log, traceback.format_exc(), at, state, pending)
        raise


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("root", type=Path)
    cmd.add_argument("birth", type=int, choices=SEEDS)
    cmd.add_argument("rig", type=int, choices=(0, 1))
    cmd.add_argument("--repeat", action="store_true")
    arg = cmd.parse_args()
    run(arg.root, arg.birth, arg.rig, arg.repeat)
