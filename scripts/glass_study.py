"""Independent runs of the optical study. This entry point never prints scientific outcomes."""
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

import numpy as np

from scripts.calibrate_armature import canonical, read, write
from scripts.calibrate_indicator import hash_file
from scripts.glass_acquisition import FIELDS, SIZES
from scripts.glass_archive import instrument, record
from scripts.glass_forecast import METHODS, STRATA, VIEWS
from scripts.glass_plan import (CONTRASTS, EXCLUDED, FRAMES, JOBS, LENSES, PULSE,
                                RATE, SEGMENT, TICKS, TIMES, TRIALS)
from scripts.glass_use import CUTS, EFFECTS
from scripts.initiative_pilot import same
from scripts.mirror_study import ROOT, fingerprint as earlier
from src.indicator_body import ASSET, check
from src.looking_glass import Camera, scene, xml

FILES = ("GLASS.md", "SWITCH.md", "src/looking_glass.py", "src/visual_self.py",
         "src/visual_audit.py", "scripts/glass_plan.py", "scripts/glass_acquisition.py",
         "scripts/glass_witness.py", "scripts/glass_effect.py", "scripts/glass_field.py",
         "scripts/glass_archive.py", "scripts/glass_study.py", "scripts/glass_use.py",
         "scripts/glass_forecast.py", "scripts/glass_score.py", "tests/test_looking_glass.py",
         "tests/test_visual_self.py", "tests/test_glass_study.py")


def fingerprint():
    deps = earlier(11, 0)
    for k in ("seed", "cohort", "jobs", "version", "instrument", "setup"):
        del deps[k]
    imports = ("neuron/network_config.py", "neuron/nn_core.py", "neuron/extensions/__init__.py",
               "neuron/extensions/graded.py", "neuron/extensions/conjunctive.py")
    deps["imported"] = {k: hash_file(ROOT.parent/"neuron-model"/k) for k in imports}
    return dict(prior=deps, version="A7a", proof=hash_file(
                    ROOT.parent/"neuron-model"/"formal"/"Paula"/"Glass.lean"),
                recordings={p: hash_file(ROOT/p) for p in FILES},
                panel=[asdict(s) for s in TRIALS], cases=list(JOBS.items()),
                lenses=[asdict(s) for s in LENSES],
                models=[sha256(xml(s).replace(str(ASSET.parent), "$ASSET").encode()).hexdigest()
                        for s in LENSES], pulse=PULSE, horizon=TICKS, frames=FRAMES,
                frame_ticks=RATE, segment=SEGMENT, times=TIMES, effects=EFFECTS,
                contrasts=CONTRASTS, fields=FIELDS, sizes=SIZES, forks=CUTS,
                methods=METHODS, views=VIEWS, strata=STRATA)


def _sum(data):
    h = sha256()
    for k in sorted(data):
        x = np.asarray(data[k])
        check(x.dtype.kind in "fibu" and (x.dtype.kind != "f" or np.isfinite(x).all()),
              "invalid evidence "+k)
        h.update(canonical((k, x.shape, x.dtype.str)).encode())
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def store(path, data, repeat):
    seal = _sum(data)
    if not repeat:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
        with np.load(path, allow_pickle=False) as z:
            check(_sum(z) == seal, "serialization loss")
    return dict(file=path.name, values=seal, bytes=path.stat().st_size, archive=hash_file(path))


def verify(path, receipt):
    check(receipt["file"] == path.name and path.stat().st_size == receipt["bytes"]
          and hash_file(path) == receipt["archive"], "changed archive "+path.name)


def recover(path, receipt):
    verify(path, receipt)
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    check(_sum(data) == receipt["values"], "changed raw values")
    return data


def lock(root, job, *, both=True, sources=None):
    folder = root/job.name
    fixed = fingerprint() if sources is None else sources
    source = same(folder/"environment.json", fixed, True)
    manifest = folder/"inventory.json"
    data = read(manifest)
    check(data["environment"] == source and canonical(data["job"]) == canonical(asdict(job)) and
          [x["name"] for x in data["trials"]] == list(JOBS), "enrollment drift")
    verify(folder/"camera.npz", data["camera"])
    for trial in data["trials"]:
        for kind in ("body", "evidence"):
            verify(folder/(trial["name"]+"-"+kind+".npz"), trial[kind])
    passes = []
    for repeat in ((False, True) if both else (False,)):
        log = (root/("repeat-"+job.name)) if repeat else folder
        check(not (log/"failed").exists(), "failed run retained")
        proof = read(log/"receipt.json")
        check(proof["repeat"] is repeat and proof["inventory"] == hash_file(manifest)
              and proof["profile"] == hash_file(log/"profile.jsonl"), "invalid receipts")
        records = (log/"profile.jsonl").read_text().splitlines()
        process = json.loads(records[0])["pid"]
        for line, entry in zip(records, data["trials"], strict=True):
            row = json.loads(line)
            names = ("life", "physical", "electrical", "contrasts")
            names += ("acute",) if entry["name"] == "cross" else ()
            values = [row["elapsed"][key] for key in (*names, "response", "finish")]
            check((np.diff(values) > 0).all() and np.isfinite(values).all() and values[0] > 0
                  and process == row["pid"] and process > 0 and np.isfinite(row["cpu"]) and
                  row["cpu"] > 0 and row["peak"] > 0, "inconsistent clock or memory profile")
            check(row["token"] == proof["token"] and row["entry"] == entry,
                  "receipt linked to wrong experiment")
        passes.append(proof)
    if both:
        check(passes[0]["token"] != passes[1]["token"] and
              passes[0]["profile"] != passes[1]["profile"], "repeat not independent")
    return data, passes


def run(root, job, repeat):
    folder = root/job.name
    log = root/("repeat-"+job.name) if repeat else folder
    log.mkdir()
    where, pending, measured = "launch", {}, {}
    token = secrets.token_hex(20)
    try:
        frozen = fingerprint()
        if repeat:
            lock(root, job, both=False, sources=frozen)
        code = same(folder/"environment.json", frozen, repeat)
        m = scene(job.lens)
        camera = Camera(m, job.lens)
        archive = store(folder/"camera.npz", instrument(camera), repeat)
        first = None
        saved = []
        with (log/"profile.jsonl").open("x") as out:
            for case in JOBS:
                t0, cpu = time.perf_counter(), time.process_time()
                where, pending, measured, timing = case, {}, {}, {}

                def elapsed(key):
                    timing[key] = time.perf_counter()-t0

                prefix = record(m, camera, job, case, repeat, pending, measured, elapsed)
                if case == "cross":
                    first = prefix
                if case == "stay":
                    check(prefix == first, "different pre-exchange history")
                body = store(folder/(case+"-body.npz"), pending, repeat)
                packet = store(folder/(case+"-evidence.npz"), measured, repeat)
                entry = dict(name=case, body=body, evidence=packet)
                saved.append(entry)
                elapsed("finish")
                out.write(canonical(dict(entry=entry, token=token, elapsed=timing,
                                         cpu=time.process_time()-cpu, pid=os.getpid(),
                                         peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+"\n")
                out.flush()
                print(job.name, case, "replica" if repeat else "initial", flush=True)
        check(frozen == fingerprint(), "source change during life")
        manifest = dict(job=asdict(job), environment=code, camera=archive, trials=saved)
        receipt = same(folder/"inventory.json", manifest, repeat)
        write(log/"receipt.json", dict(repeat=repeat, token=token, inventory=receipt,
                                       profile=hash_file(log/"profile.jsonl")))
        lock(root, job, both=repeat, sources=frozen)
    except BaseException:
        failure = log/"failed"
        failure.mkdir()
        (failure/"reason.txt").write_text(where+"\n"+traceback.format_exc())
        for label, contents in (("body", pending), ("evidence", measured)):
            with (failure/(label+".npz")).open("xb") as f:
                np.savez_compressed(f, **contents)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("index", type=int, choices=range(-1, len(TRIALS)),
                        help="−1 is the excluded commissioning pair")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.folder, EXCLUDED if args.index == -1 else TRIALS[args.index], args.repeat)
