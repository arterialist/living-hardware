"""A4a development registration. Run only in an isolated checkout with sibling core."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import resource
import importlib.metadata
import tempfile
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from scripts.armature_trace import NAMES, equal, identifier
from scripts.calibrate_armature import canonical, checked_archive, read, write
from scripts.calibrate_indicator import hash_file, manifest
from scripts.initiative_effect import leads, pointers, summarize, withheld
from scripts.initiative_trace import anatomy, measurements, monitor_weights, record
from src.active_instrument import Wiring
from src.controllable_body import TAU, filtered_xml
from src.indicator_body import ASSET, DT, check
from src.initiative import initiative

N = 24000
WIRING = Wiring((-2, 1), (1, 3, 0, 2), (3, 0, 2, 1), (2, 0, 3, 1))
LIVES = ("donor", "live", "detached", "exchange", "frozen", "no_return",
         "rotate_pause", "no_initiative")
FORKS = ("live", "detached", "exchange")


def schedule(name, donor, n=N):
    check(name in LIVES, "unknown condition")
    linked = np.ones((n, 4), np.uint8)
    if name in ("donor", "live"):
        return linked, np.zeros_like(linked, dtype=float)
    if name == "detached":
        linked.fill(0)
    else:
        linked[:n//2, 2:] = 0
        linked[n//2:, :2] = 0
    external = np.vstack((donor["before"][6:10], donor["samples"][:-1, 6:10]))
    check(external.shape == linked.shape, "donor length")
    return linked, external


def fingerprint():
    from neuron import _paula_rust, neuron
    files = ("INITIATIVE_PILOT.md", "INITIATIVE.md", "src/initiative.py",
             "src/initiative_audit.py", "src/indicator_agent.py", "src/active_instrument.py",
             "src/controllable_body.py", "scripts/initiative_trace.py", "scripts/armature_trace.py",
             "scripts/initiative_pilot.py", "scripts/initiative_effect.py",
             "scripts/calibrate_armature.py", "tests/test_initiative_pilot.py")
    core = ROOT.parent/"neuron-model"
    shared = ("RESEARCH_PROTOCOL.md", "neuron/neuron.py", "neuron/network.py",
              "neuron/streams/graph.py", "neuron/streams/competition.py",
              "rust/src/stream.rs", "rust/Cargo.lock", "uv.lock")
    check(Path(neuron.__file__).resolve() == core/"neuron/neuron.py", "wrong core")
    check(leads(WIRING) == ((3, 0), (2, 1), (0, 3), (1, 2)), "expected lead order")
    libraries = sorted((d.name, d.version) for d in importlib.metadata.distributions() if d.name)
    return dict(prior=manifest(), dependencies=libraries, sources={k: hash_file(ROOT/k) for k in files},
                core={k: hash_file(core/k) for k in shared},
                compiled=hash_file(Path(_paula_rust.__file__)), dt=DT, tau=TAU,
                xml=sha256(filtered_xml().replace(str(ASSET.parent), '$ASSET').encode()).hexdigest(),
                physical_columns=NAMES, wiring=asdict(WIRING), ticks=N,
                lives=LIVES, paired=FORKS)


def same(path, value, verify):
    if not verify:
        write(path, value)
    check(path.read_text() == canonical(value)+"\n", "receipt mismatch "+str(path))
    return hash_file(path)


def gates(name, report, raw, references):
    total = report["total"]
    result = {}
    if name in ("live", "exchange"):
        result.update(support=total["support"], contact=total["contact_gate"],
                      physical=total["effect_gate"])
    if name == "detached":
        source = references["donor"]
        residual = np.abs(source["samples"][:, 10:14]-raw["samples"][:, 10:14])
        report["detached_residual"] = float(np.max(residual))
        check(np.max(residual) <= 1e-11, "changed detached trajectory")
        equal(pointers(source["samples"], WIRING), pointers(raw["samples"], WIRING),
              "detached count mismatch")
        result["nonempty"] = total["tested"] > 0
    if name == "no_initiative":
        check(not total["starts"], "unexpected start")
    if name == "no_return":
        for k, v in references["frozen"].items():
            equal(raw[k], v, "matched dynamical null "+k)
    return result


def case(name, refs, path, verify, log, raw, extras):
    seed = 9441 if name == "donor" else 9442
    cfg = "intact" if name in ("donor", *FORKS) else name
    p = initiative(seed, cfg)
    body = WIRING.body()
    origin = body.branch()
    anatomy_hash = same(path/(name+".json"), anatomy(p), verify)
    settling = checked_archive(path/(name+"-birth.npz"), vars(body.settling), not verify)
    linked, external = schedule(name, refs.get("donor"))
    check(len(linked) == N, "incorrect horizon")
    start_cpu = time.process_time_ns()
    record(p, WIRING, body, linked, external, raw, log)
    log["record_cpu_ns"] = time.process_time_ns()-start_cpu
    if name == "frozen":
        refs[name] = {k: v for k, v in raw.items() if k != "packed"}
    if name == "donor":
        refs[name] = {k: raw[k] for k in ("before", "samples")}
    after = time.perf_counter_ns()
    physical, state, z = measurements(p, WIRING, body, raw)
    monitor_weights(p, raw, state)
    forks = withheld(state, WIRING, origin, raw, extras) if name in FORKS else {}
    report = summarize(p, body, WIRING, state, z, raw, forks, paired=name in FORKS, exchange=name not in
                       ("donor", "live", "detached"))
    report.update(physical=physical, seed=seed, variant=cfg)
    expected = gates(name, report, raw, refs)
    log["observer_ns"] = time.perf_counter_ns()-after
    archiving = time.perf_counter_ns()
    receipt = dict(measurements=checked_archive(path/(name+".npz"), raw, not verify),
                   anatomy=anatomy_hash, birth=settling, digest=identifier(raw), gates=expected,
                   result=same(path/(name+"-result.json"), report, verify))
    if extras:
        receipt["omissions"] = checked_archive(path/(name+"-omissions.npz"), extras, not verify)
    log.update(archive_ns=time.perf_counter_ns()-archiving,
               rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return receipt


def run(path, verify=False):
    if not verify:
        path.mkdir(exist_ok=False)
    journal = Path(tempfile.mkdtemp(prefix="verify-", dir=path.parent)) if verify else path
    print(journal, flush=True)
    refs, records = {}, {}
    try:
        source = same(path/"environment.json", fingerprint(), verify)
    except BaseException:
        (journal/"failed-environment.txt").write_text(traceback.format_exc())
        raise
    for name in LIVES:
        raw, extras, log = {}, {}, {}
        try:
            records[name] = case(name, refs, path, verify, log, raw, extras)
        except BaseException:
            failure = journal/"failure"
            failure.mkdir()
            (failure/"traceback.txt").write_text(traceback.format_exc())
            write(failure/"case.json", dict(name=name, verify=verify, completed=list(records)))
            for key, values in (("raw", raw), ("omissions", extras)):
                with (failure/(key+".npz")).open("xb") as f:
                    np.savez_compressed(f, **values)
            raise
        write(journal/(name+"-profile.json"), log)
        print(name, records[name]["gates"], log, flush=True)
    value = dict(source=source, studies=records)
    try:
        check(hash_file(path/"environment.json") == source and
              canonical(read(path/"environment.json")) == canonical(fingerprint()), "source changed")
        if verify:
            same(path/"manifest.json", value, True)
        write(journal/"manifest.json", value)
    except BaseException:
        (journal/"failed-manifest.txt").write_text(traceback.format_exc())
        write(journal/"partial.json", value)
        raise
    print(hash_file(journal/"manifest.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run(args.path, args.verify)
