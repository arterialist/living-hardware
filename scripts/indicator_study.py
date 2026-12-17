"""Freeze and acquire A3b. Include this repo and ../neuron-model on PYTHONPATH."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter, process_time
import zlib

from src.indicator_body import FIXTURES, check, mechanics
from .indicator_record import (
    ANCHORS, CASES, SEEDS, anatomy, canonical, digest, life, plan, sources, store, write,
)
from .indicator_branches import panel


def allocations(pilot):
    return [(931, 3)] if pilot else [(s, i) for s in SEEDS for i in range(len(FIXTURES))]


def graph_id(seed, case):
    return f"{seed}-{case}.json.z"


def graph(a):
    return canonical(anatomy(a.anatomy)).encode()


def case_files():
    return [*(f"{k}.npz" for k in CASES), *(f"at-{t}.npz" for t in ANCHORS)]


def freeze(root, pilot):
    root.mkdir()
    bank = root/"graphs"
    bank.mkdir()
    manifest = dict(source=sources(), pilot=pilot, cases=case_files(),
                    worlds=[asdict(plan(*pair)) for pair in allocations(pilot)], graphs={})
    for seed in sorted({s for s, _ in allocations(pilot)}):
        ref = plan(seed, 0)
        for case in CASES:
            name = graph_id(seed, case)
            a = ref.agent(case)
            # The electrode leads can vary without changing the graph.
            raw = graph(a)
            path = bank/name
            with path.open("xb") as f:
                f.write(zlib.compress(raw))
            check(zlib.decompress(path.read_bytes()) == raw, "graph serialization")
            manifest["graphs"][name] = sha256(raw).hexdigest()
    write(root/"freeze.json", manifest)
    for pair in allocations(pilot):
        print(*pair)


def config(root, pilot):
    manifest = json.loads((root/"freeze.json").read_text())
    check(canonical(manifest["source"]) == canonical(sources()), "source mismatch")
    check(manifest["pilot"] is pilot and manifest["cases"] == case_files(), "panel identity")
    check(canonical(manifest["worlds"]) ==
          canonical([asdict(plan(*pair)) for pair in allocations(pilot)]), "altered schedule")
    expected = {graph_id(s, case) for s, _ in allocations(pilot) for case in CASES}
    check(expected == manifest["graphs"].keys(), "incomplete anatomy")
    return manifest


def verify_graph(root, manifest, cfg, case):
    name = graph_id(cfg.seed, case)
    archived = zlib.decompress((root/"graphs"/name).read_bytes())
    check(sha256(archived).hexdigest() == manifest["graphs"][name], "anatomy corruption")
    check(graph(cfg.agent(case)) == archived, "anatomy drift")


def record(root, cfg, pilot, verify):
    before, cpu = perf_counter(), process_time()
    manifest = config(root, pilot)
    check((cfg.seed, cfg.fixture) in allocations(pilot), "outside panel")
    check(plan(cfg.seed, cfg.fixture) == cfg, "noncanonical fixture")
    target = root/f"{cfg.seed}-{cfg.fixture}"
    if not verify:
        target.mkdir()
    else:
        check((target/"record.json").is_file(), "no prior trial")
    model = mechanics(FIXTURES[cfg.fixture])
    hashes, duration = {}, {}
    for case in CASES:
        start = perf_counter()
        verify_graph(root, manifest, cfg, case)
        wanted = ANCHORS if case == "intact" else ()
        tape, copies = life(cfg, case, save_anchors=wanted, model=model)
        if case == "intact":
            baseline, states = tape, copies
        key = f"{case}.npz"
        hashes[key] = store(target/key, tape, verify)
        duration[key] = perf_counter()-start
    for t in ANCHORS:
        start = perf_counter()
        data = panel(cfg, baseline, t, states[t])
        key = f"at-{t}.npz"
        hashes[key] = store(target/key, data, verify)
        del data
        duration[key] = perf_counter()-start
    check(list(hashes) == manifest["cases"], "order mismatch")
    elapsed = perf_counter()-before
    timing = dict(wall=elapsed, cpu=process_time()-cpu, jobs=duration, platform=sys.platform,
                  peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  peak_units="bytes" if sys.platform == "darwin" else "KiB")
    output = dict(plan=asdict(cfg), freeze=digest(root/"freeze.json"), files=hashes,
                  resources=timing, operation="verify" if verify else "record", parent=None)
    if verify:
        first = json.loads((target/"record.json").read_text())
        check(first["operation"] == "record" and first["parent"] is None, "invalid prior record")
        output["parent"] = digest(target/"record.json")
        check((first["files"], first["freeze"], canonical(first["plan"])) ==
              (hashes, output["freeze"], canonical(output["plan"])), "verification changed evidence")
    write(target/("verify.json" if verify else "record.json"), output)
    print(cfg.seed, cfg.fixture, verify, round(elapsed, 3), timing["peak"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("operation", choices=("freeze", "record", "verify"))
    p.add_argument("seed", type=int, nargs="?")
    p.add_argument("fixture", type=int, nargs="?")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.operation == "freeze":
        check(args.seed is None and args.fixture is None, "no selection")
        freeze(args.root, args.pilot)
    else:
        check((args.seed, args.fixture) in allocations(args.pilot), "unknown assignment")
        record(args.root, plan(args.seed, args.fixture), args.pilot, args.operation == "verify")


if __name__ == "__main__":
    main()
