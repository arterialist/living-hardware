"""Preassigned matched histories for A6b. Complete both passes before outcomes."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import resource
import secrets
import time
import traceback

import numpy as np

from scripts import mirror_study as first
from scripts.calibrate_armature import canonical, read, write
from scripts.calibrate_indicator import hash_file
from scripts.initiative_pilot import same
from scripts.mirror_archive import Sources, acquire, tape
from scripts.mirror_effect import bit_equal
from scripts.mirror_exchange import instrument, taps
from scripts.mirror_neural import anatomy
from scripts.mirror_record import Life, digest, transduction
from scripts.revisit_record import vector
from scripts.twin_cause import first_diff, inspect
from scripts.twin_plan import DEADLINE, PAIRS, TICKS, inventory
from src.indicator_body import check
from src.mirror import mirror
from src.mirror_body import model

ROOT = first.ROOT
FILES = ("TWINS.md", "scripts/twin_study.py", "scripts/twin_plan.py", "scripts/twin_cause.py",
         "scripts/twin_score.py", "scripts/mirror_exchange.py", "scripts/verify_mirror_exchange.py",
         "tests/test_twins.py", "tests/test_twin_study.py")


def fingerprint(pair):
    dependencies = first.fingerprint(11, int(pair.posts))
    for k in ("jobs", "seed", "cohort", "version"):
        del dependencies[k]
    source = {k: hash_file(ROOT/k) for k in FILES}
    proof = hash_file(ROOT.parent/"neuron-model"/"formal"/"Paula"/"Counterfactual.lean")
    jobs = [(asdict(job), job.name, job.seed, job.donor, job.variant, asdict(job.world), job.exchange)
            for job in inventory(pair)]
    return dict(dependencies=dependencies, files=source, formal=proof, jobs=jobs,
                version="A6b", ticks=TICKS, response=DEADLINE, group=asdict(pair),
                full_panel=[asdict(p) for p in PAIRS])


class Twins(Sources):
    """Freeze donor recordings and verify matching histories after a life."""

    def __init__(self):
        super().__init__()
        self.actions = None
        self.traces = {}

    def inputs(self, job):
        ext = None if job.donor is None else self.tapes[job.donor]
        twin = self.tapes[0] if job.scene == "ghost" else None
        return ext, twin

    def validate(self, job, p, z, replay):
        donor, twin = self.inputs(job)
        bit_equal(z.other, z.live if donor is None else donor, "donor trace")
        bit_equal(z.primary, z.live if twin is None else twin, "unplugged trace")
        if job.scene != "foreign":
            self.same("intent", digest(replay.spikes(p.preference)))
        if job.scene == "record":
            self.same("volley", digest(z.action))
            self.freeze(job.side, z)
            self.actions = tape(z.action)
            self.traces[job.side] = tape(z.physical)
            return dict(live=digest(z.live), motor=digest(z.action))
        t = first_diff(z.action[:, :4], self.actions[:, :4], 0)
        end = len(z.action) if t < 0 else t
        stop = min(end+1, len(z.action))
        wire = 0 if job.scene == "agree" else job.side
        bit_equal(z.physical[:2*end], self.traces[wire][:2*end], "unmatched physical prefix")
        bit_equal(z.live[:stop], self.tapes[wire][:stop], "different antecedent")
        x = transduction(self.tapes[wire], self.tapes[job.donor], job.world.live)
        if job.scene == "ghost":
            bit_equal(x, z.currents, "uncontrolled playback")
        bit_equal(x[:stop], z.currents[:stop], "sensory divergence before intervention")
        packet = (digest(z.currents[:stop]), digest(z.packed[:stop]),
                  digest(z.action[:stop]), digest(replay.trace[:stop]), t)
        name = "oppose" if job.scene == "ghost" else job.scene
        self.same((name, job.split, job.reverse), packet)
        if job.scene == "agree":
            self.same(("both", job.split, job.reverse), digest(z.action))
        return dict(live=digest(z.live), donor=digest(z.other), primary=digest(z.primary),
                    departed=t, first_current=first_diff(x, z.currents, 0),
                    first_receptor=first_diff(x >= 9.0625, z.currents >= 9.0625, 0),
                    prefix=packet)


def graph_name(job):
    return f"{job.variant}-{job.seed}"


def analyze_item(m, job, p, pending, times, elapsed, sources, observations):
    state, _, info, pairs = acquire(m, p, job, sources, pending, times, elapsed)
    observations.update(state)
    special = {}
    if job.exchange:
        z = Life(**{k: pending[k] for k in Life.__annotations__})
        special = inspect(m, job, p, z, observations, pending)
    times["exchange"] = elapsed()
    return info, pairs, special


def lock(root, pair, repeats=True):
    folder = root/pair.name
    source = same(folder/"environment.json", fingerprint(pair), True)
    manifest = folder/"inventory.json"
    value = read(manifest)
    check(source == value["environment"], "unexpected sources")
    jobs = inventory(pair)
    check([j.name for j in jobs] == [r["name"] for r in value["lives"]], "incomplete enrollment")
    check(set(value["graphs"]) == {graph_name(j) for j in jobs}, "missing graph")
    for name, detail in value["graphs"].items():
        first.verify_file(folder, detail, "graph-"+name+".xz")
    first.verify_file(folder, value["instrument"], "instrument.xz")
    for job, entry in zip(jobs, value["lives"], strict=True):
        check(entry["graph"] == graph_name(job), "anatomy lineage")
        first.verify_file(folder, entry["file"], job.name+".xz")
        if job.exchange:
            first.verify_file(folder, entry["exchange"], job.name+"-interventions.xz")
        else:
            check(entry["exchange"] is None, "wrong probe")
    receipts = []
    for mode in (("initial", "repeat") if repeats else ("initial",)):
        log = folder if mode == "initial" else root/("repeat-"+pair.name)
        saved = read(log/"receipt.json")
        check(not (log/"failed").exists() and saved == first.stamp(
            log, value["lives"], saved["token"], mode, source, hash_file(manifest)),
              "execution check")
        receipts.append(saved)
    if repeats:
        for name in ("profile", "token"):
            check(receipts[0][name] != receipts[1][name], "repeat binding")
    return value, receipts


def run(root, pair, repeat):
    folder = root/pair.name
    log = root/("repeat-"+pair.name) if repeat else folder
    log.mkdir()
    mode = "repeat" if repeat else "initial"
    token = secrets.token_hex(16)
    cache, graphs, lives, state, pending = {}, {}, [], {}, {}
    at, probe = "source", None
    try:
        if repeat:
            lock(root, pair, False)
        frozen = fingerprint(pair)
        source = same(folder/"environment.json", frozen, repeat)
        m = model(pair.rig)
        db = Twins()
        with (log/"profile.jsonl").open("x") as profile:
            for job in inventory(pair):
                at = job.name
                start, cpu = time.perf_counter(), time.process_time()
                pending, state, times = {}, {}, {}

                def elapsed():
                    return time.perf_counter()-start

                key = graph_name(job)
                if key not in cache:
                    p = mirror(job.seed, job.variant)
                    cache[key] = p
                    graphs[key] = first.packet(folder/("graph-"+key+".xz"),
                                               dict(graph=vector(anatomy(p))), not repeat)
                p = cache[key]
                if job.exchange and probe is None:
                    inst = instrument(p)
                    probe = first.packet(folder/"instrument.xz", dict(graph=vector(anatomy(inst.p)),
                                         measured=np.asarray(taps(inst))), not repeat)
                origins, pairs, branches = analyze_item(m, job, p, pending, times, elapsed, db, state)
                entry = first.packet(folder/(at+".xz"), state, not repeat)
                extra = None
                if job.exchange:
                    extra = first.packet(folder/(at+"-interventions.xz"), branches, not repeat)
                lives.append(dict(name=at, graph=key, lineage=origins, contacts=pairs, file=entry,
                                  exchange=extra))
                profile.write(canonical(dict(name=at, hash=entry["digest"], at=times,
                                             elapsed=elapsed(), cpu=time.process_time()-cpu,
                                             rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                             pid=os.getpid(), token=token, mode=mode))+"\n")
                profile.flush()
                del branches
        at = "final"
        check(fingerprint(pair) == frozen, "source changed")
        path = folder/"inventory.json"
        records = same(path, dict(environment=source, graphs=graphs, instrument=probe,
                                  lives=lives), repeat)
        write(log/"receipt.json", first.stamp(log, lives, token, mode, source, records))
        lock(root, pair, repeat)
        print(mode, folder.name, len(lives), records, flush=True)
    except BaseException:
        first.preserve(log, traceback.format_exc(), at, state, pending)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", type=int, choices=range(len(PAIRS)))
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    run(args.root, PAIRS[args.group], args.repeat)
