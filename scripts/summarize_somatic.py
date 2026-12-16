"""Offline A1 cohort checks. Reject missing or inconsistent trials."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import mujoco

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_somatic import (ANCHORS, FORKS, LESIONS, N, PHASES, SEEDS, WORLDS, Agent,
                          evaluate, harness, hashes, save_graph, simulate, write)
from src.somatic_analysis import require, windows


def compare_case(summary, recorded, raw, expected, lesion):
    """Require an exact rerun, including all pre-action branches and yokes."""
    if lesion == "intact":
        require([x["turn"] for x in summary["paired"]] == list(ANCHORS), "mismatched cut times")
        require(summary["forks"]["samples"] == len(FORKS), "wrong number of forks")
        np.testing.assert_array_equal(recorded["branch_turn"], FORKS)
    require(set(recorded.files) == set(raw) and len(recorded.files) == len(raw), "wrong array set")
    for key, value in raw.items():
        a, b = recorded[key], np.asarray(value)
        require((a.shape, a.dtype) == (b.shape, b.dtype), key)
        if b.dtype.kind == "f":
            require(np.isfinite(a).all() and np.isfinite(b).all(), key)
        np.testing.assert_array_equal(a, b, err_msg=key)
    clocks = ("cpu", "wall", "rss")
    require(all(type(summary[k]) in (float, int) and np.isfinite(summary[k])
                and summary[k] > 0 for k in clocks), "invalid resource log")
    scored = {k: v for k, v in summary.items() if k not in clocks}
    require(scored == expected, "summary does not reproduce from the verified trajectory")


def verify_source(meta):
    # A1's manifest includes every core stream module available at run time.
    # New unrelated modules may have appeared in the same directory since.
    current = hashes()
    recorded = meta["sources"]
    required = {k for k in current if "/neuron/streams/" not in k}
    required.update("neuron-model/neuron/streams/"+f+".py"
                    for f in ("__init__", "competition", "graph", "prediction", "reafference"))
    require(required <= recorded.keys(), "missing A1 sources")
    require(all(k in current and isinstance(v, str) and current[k] == v for k, v in recorded.items()),
            "changed A1 sources")
    require(isinstance(meta["machine"], str) and bool(meta["machine"].strip()), "missing machine metadata")
    require(meta["mujoco"] == mujoco.__version__ and meta["numpy"] == np.__version__
            and meta["python"] == sys.version, "use the recorded interpreter and packages")


def load_case(root, world, seed, lesion):
    key = f"{world}-{seed}-{lesion}"
    locations = [p for p in (root/world/key, root/key) if p.is_dir()]
    require(len(locations) == 1, "missing or duplicated case " + key)
    folder, = locations
    meta = json.loads((folder/"manifest.json").read_text())
    require((world, seed, lesion) == (meta["world"], meta["seed"], meta["lesion"]), key)
    verify_source(meta)
    agent = Agent(seed, lesion)
    g = agent.anatomy.graph
    require(meta["cells"] == len(g.cells) and meta["contacts"] == sum(map(len, g.inputs)), key)
    with tempfile.TemporaryDirectory() as temporary:
        require(save_graph(Path(temporary)/"graph.json.gz", g) == meta["wiring"], "unexpected anatomy")
    wire = gzip.decompress((folder/"graph.json.gz").read_bytes())
    require(sha256(wire).hexdigest() == meta["wiring"], key)
    summary = json.loads((folder/"summary.json").read_text())
    raw = simulate(agent, world, seed)
    expected = evaluate(raw, agent, world, seed)
    with np.load(folder/"activity.npz", allow_pickle=False) as z:
        compare_case(summary, z, raw, expected, lesion)
        np.testing.assert_array_equal(z["cables"], harness(seed, world))
        x, delta, pose = z["sensory"], z["counts"], z["position"]
        y, u, aim, q = z["observed"], z["command"], z["motives"], z["forecast"]
        require(len(x) == N and np.isfinite(pose).all() and np.isfinite(q).all(), key)
        np.testing.assert_array_equal(y[:, ::2], delta >= 8)
        np.testing.assert_array_equal(y[:, 1::2], delta <= -8)
        np.testing.assert_array_equal((np.rint(pose*4096/(2*np.pi)) -
                                       np.rint(z["pose"]*4096/(2*np.pi))).astype(int), delta)
        np.testing.assert_array_equal(pose[:-1], z["pose"][1:])
        if lesion != "zero":
            np.testing.assert_array_equal(aim.sum(axis=1), 1)
            np.testing.assert_array_equal(u.sum(axis=1), 1)
            np.testing.assert_array_equal(x[1:, :-1] >= 7.5, y[:-1])
        for w, r in windows():
            d = summary["windows"][w]
            require(d["n"] == r.stop-r.start and d["hits"] == int((aim[r]*y[r]).sum()), key+w)
            require(abs(d["mse"]["prediction"] - np.mean((q[r]-y[r])**2)) < 1e-12, key+w)
    return summary, meta["sources"]


def summarize(root):
    failures = []
    source = None
    rows = []
    data = defaultdict(list)
    for world in WORLDS:
        for seed in SEEDS:
            cases = {}
            for lesion in LESIONS:
                s, signature = load_case(root, world, seed, lesion)
                if source is None:
                    source = signature
                require(source == signature, "source changed")
                cases[lesion] = s["windows"]
                data["time"].append(s["wall"])
                data["cpu"].append(s["cpu"])
                data["rss"].append(s["rss"])
                if lesion == "intact":
                    cases["yoke"] = s["yoke"]
                    d = s["forks"]
                    for k in ("samples", "intact_hits", "cut_hits", "changed", "original_mse", "rotated_mse"):
                        data[k].append(d[k])
                    for k in ("active", "external", "mixed_extra", "omitted"):
                        data[k+"_n"].append(d[k]["n"])
                        data[k+"_total"].append(d[k]["total"])
                    for pair in s["paired"]:
                        if pair["changes"] < 1 or pair["first"] is None or pair["first"] < 6:
                            failures.append([world, seed, "acute", pair["turn"]])
                        data["paired_changes"].append(pair["changes"])
            f = cases["intact"]
            contacts = sum(f[phase+"_all"]["touching_steps"] for phase, _, _ in PHASES)
            if world == "plate" and contacts == 0:
                failures.append([world, seed, "no contact"])
            data[world+"_touching"].append(contacts)
            if f["birth_late"]["hits"] - 3*f["remap_early"]["hits"] < 36:
                failures.append([world, seed, "loss on remap"])
            if f["remap_late"]["hits"] - 3*f["remap_early"]["hits"] < 36:
                failures.append([world, seed, "reacquisition"])
            for phase, _, _ in PHASES:
                w = phase+"_late"
                late = f[w]
                if late["hits"] < 72:
                    failures.append([world, seed, w, "late"])
                for k in ("frozen", "no_echo", "no_return", "shuffled_return", "yoke"):
                    if late["hits"] - cases[k][w]["hits"] < 36:
                        failures.append([world, seed, w, k])
                data["min_advantage"].append(min(late["hits"] - cases[k][w]["hits"]
                    for k in ("frozen", "no_echo", "no_return", "shuffled_return", "yoke"))/240)
                data["all_late"].append(late["hit_rate"])
                for k in cases:
                    data[k+"_late"].append(cases[k][w]["hit_rate"])
                early = f[phase+"_early"]
                for k in ("first_cable_matches", "second_cable_matches"):
                    data[phase+"_"+k].append(early[k]/80)
                data[phase+"_early"].append(early["hit_rate"])
                data[phase+"_late"].append(late["hit_rate"])
                data["advantage_no_retention"].append((late["hits"]-cases["no_retention"][w]["hits"])/240)
                data["advantage_no_afferent_bias"].append((late["hits"]-cases["no_afferent_bias"][w]["hits"])/240)
                for k, v in late["mse"].items():
                    data["mse_"+k].append(v)
                for k in ("local", "matched"):
                    for metric in ("_n", "_changed_mse", "_intact_changed_mse"):
                        v = late[k+metric]
                        if v is not None:
                            data[k+metric].append(v)
                rows.append(dict(world=world, seed=seed, phase=phase, early=early,
                                 late={k: cases[k][w] for k in cases}))
    info = {k: dict(n=len(v), total=None if k == "rss" else float(sum(v)), mean=float(np.mean(v)),
                    minimum=float(min(v)), maximum=float(max(v)),
                    sd=float(np.std(v, ddof=1)) if len(v) > 1 else None) for k, v in data.items()}
    separate = {k: dict(improved=sum(x > 0 for x in data[k]), equal=sum(x == 0 for x in data[k]),
                        harmed=sum(x < 0 for x in data[k]))
                for k in ("advantage_no_retention", "advantage_no_afferent_bias")}
    return dict(failures=failures, measures=info, secondary=separate, rows=rows, sources=source)


if __name__ == "__main__":
    report = summarize(Path(sys.argv[1]))
    write(Path(sys.argv[2]), report)
    print("Behavioral gate failures", report["failures"])
    for k, d in report["measures"].items():
        print(k, "%.5g [%.5g, %.5g] n=%d" %
              (d["mean"], d["minimum"], d["maximum"], d["n"]),
              "" if d["total"] is None else f"sum={d['total']:.6g}")
