"""Read-only analysis of a complete A2c cohort. Never imported by agent code."""
import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np

ARM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARM), str(ARM.parent/"neuron-model")]

from src.rail_agent import BINS, CUES, LIMITS, PERIOD, TARGETS, TWITCHES
from src.rail_analysis import (ANCHORS, CASES, CUTS, DENSE, FORCES, LENGTH, N, PATHS,
                               PHASES, SEEDS, WORLDS, assess, design, require, same, sensory_only)

CONTROLS = ("no_credit", "frozen", "no_return", "shuffled", "no_error", "no_expectation",
            "reflex", "squeeze", "tuple", "command_only")
DIRECT = ("reflex", "squeeze")
GROUPS = dict(pan=(0, 4), axial=(4, 8), jaw=(8, 10), tactile=(10, 16), all=(0, 16))


def windows():
    for key, start, end in PHASES:
        yield key+"_first", slice(start, start+16)
        yield key+"_early", slice(start, start+240)
        yield key+"_late", slice(end-240, end)
    yield "late", np.concatenate([np.arange(end-240, end) for _, _, end in PHASES])
    yield "all", slice(None)


def domains(z):
    """Supplement exact replay with checks that can also reject malformed arrays in memory."""
    for key, value in z.items():
        if value.dtype.kind in "fiu":
            require(np.isfinite(value).all(), "nonfinite "+key)
    for prefix in ("", "fork_", "fork_cross_", "fork_idle_"):
        rail = z[prefix+"rail"]
        for key, tail, kind in (("rail", (50,), "f"), ("dual", (50,), "b"),
                                ("work", (), "f"), ("peak", (), "f"), ("foreign", (), "f"),
                                ("force", (3,), "f"), ("clip", (2,), "b"),
                                ("delta", (2,), "i"), ("excess", (6,), "f")):
            x = z[prefix+key]
            require(x.shape == rail.shape[:-1]+tail and x.dtype.kind == kind,
                    "invalid measurement "+prefix+key)
            if key in ("work", "peak", "foreign", "excess", "force"):
                # The axial (third) force is signed.
                require(((x[..., :2] if key == "force" else x) >= 0).all(),
                        "negative measurement "+prefix+key)
    for key, high in (("afferent", 1), ("goal", 1), ("choice", 1), ("disturbance", 1),
                      ("alternatives", BINS), ("prediction", BINS), ("cues", 15)):
        x = z[key]
        require(x.dtype.kind in "ui" and ((0 <= x) & (x <= high)).all(), "invalid code "+key)
    require(not z["cues"][:, 3].any(), "shared cue")
    for name in ("direction", "command", "sent", "proposal",
                 "fork_direction", "fork_sent", "fork_proposal"):
        require(np.isin(z[name], (-1, 0, 1)).all(), "invalid command "+name)
    for name in ("observed", "input", "fork_input"):
        require((z[name] >= 0).all(), "negative current "+name)


def interface(z, case, world):
    domains(z)
    same(z["anchors"], ANCHORS, "wrong anchors")
    same(z["dense"], DENSE, "wrong sampling")
    same(z["forces"], FORCES, "force order")
    same(z["cuts"], CUTS if case == "intact" else CUTS[:1], "unmatched cut set")
    springs, signs = design(world)
    same(z["stiffness"], springs, "spring")
    same(z["signed"], signs, "cables")
    ncuts = len(z["cuts"])
    require(z["prediction"].shape == (N, 3, TARGETS) and
            z["rail"].shape == (N, 50) and z["input"].shape == (N, 20) and
            z["fork_rail"].shape == (len(ANCHORS), ncuts, 3, LENGTH, 50) and
            z["alternatives"].shape == (N, 9, 3, TARGETS), "incomplete trajectory")
    axes = (len(ANCHORS), ncuts)
    require(z["fork_cross_rail"].shape == (*axes, 2, 2, LENGTH, 50) and
            z["fork_idle_rail"].shape == (*axes, 2, LENGTH, 50), "incomplete cross or idle")
    exp = z["observed"][:-1].copy()
    if case == "no_force":
        exp[:, 4:8] = exp[:, 10:16] = 0
    if case == "zero":
        exp.fill(0)
    same(z["input"][1:], exp, "feedback time")
    same(z["afferent"][:, :19], z["input"][:, :19] >= LIMITS, "receptor mismatch")
    same(z["afferent"][:, -1], (np.arange(N) == 0) & (case != "zero"), "birth")
    same(z["direction"], z["goal"].astype(int) @ [1, -1], "orientation")
    same(z["choice"].sum(-1), np.full(N, int(case != "zero")), "assembly")
    same(z["goal"].sum(-1), np.full(N, int(case != "zero")), "goal")
    same(z["command"], z["choice"] @ np.asarray(TWITCHES), "motor anatomy")
    same(z["proposal"], z["command"] if case != "no_motor" else np.zeros((N, 2)), "disconnection")
    cable = np.repeat(signs, [hi-lo for _, lo, hi in PHASES])
    sent = z["proposal"]*cable[:, None]
    if case == "hold":
        sent[PHASES[1][1]:, 1] = 0
    same(z["sent"], sent, "actuator")
    same(z["prediction"], z["alternatives"][np.arange(N), z["choice"].argmax(1)],
         "wrong recall")
    same(z["pose"][:, 6], z["rail"][:, -1], "fixture")
    for key in ("input", "neural", "sent", "physical", "direction", "graded", "rail"):
        expected = z[key][np.array(ANCHORS)[:, None]+np.arange(LENGTH)]
        same(z["fork_"+key][:, 0, 0], expected, "sham "+key)
    for key in ("input", "sent", "neural", "graded"):
        seq = z["fork_"+key][:, :, :, 0]
        same(seq, np.broadcast_to(seq[:, :1, :1], seq.shape), "first step "+key)
    for sign in range(2):
        same(z["fork_physical"][:, :, sign+1], z["fork_cross_physical"][:, :, sign, sign],
             "playback")
        same(z["fork_physical"][:, :, sign+1, 0], z["fork_idle_physical"][:, :, sign, 0],
             "passive first step")
    metrics = assess(z["fork_rail"].reshape(*axes, 3, 500), z["fork_dual"].reshape(*axes, 3, 500),
                     z["fork_idle_rail"].reshape(*axes, 2, 500),
                     z["fork_cross_rail"].reshape(*axes, 2, 2, 500),
                     z["direction"][np.array(ANCHORS), None])
    for k, v in metrics.items():
        same(v, z["effect_"+k], "contrast "+k)
    return cable


def avg(x):
    return float(np.mean(x))


def mechanics(z, prefix, part):
    def select(name):
        return z[prefix+name][part]
    rail = np.abs(select("rail"))
    peak, foreign = select("peak"), select("foreign")
    return dict(intervals=peak.size, foreign=float(foreign.max()),
                foreign_intervals=int(np.count_nonzero(foreign)),
                peak=float(peak.max()), above_100_n=int(np.count_nonzero(peak > 100)),
                max_rail_mm=float(rail.max()*1000), outside_rail=int(np.count_nonzero(rail > .05)),
                joint_excess=float(select("excess").max()))


def motion(z, part, cable):
    choose = z["direction"][part].astype(int)
    # Last position minus position before this action. Substep 0 is integrated.
    travel = np.diff(np.r_[z["initial"][6], z["rail"][:, -1]])[part]*1000
    signed = choose*travel
    dual = z["dual"][part].mean(1)
    command, sent = z["command"][part], z["sent"][part]
    change = np.r_[False, np.diff(z["direction"]) != 0][part]
    high = z["observed"][part, 14:16] >= LIMITS[14:16]
    per_sign = {}
    for k in (-1, 0, 1):
        active = choose == k
        per_sign[str(k)] = dict(n=int(active.sum()), travel_mm=float(travel[active].sum()),
                 both_mm=float((travel[active]*dual[active]).sum()),
                 bilateral_substeps=int(z["dual"][part][active].sum()),
                 encoder=int(z["delta"][part][active, 0].sum()))
    return dict(n=len(choose), signed_mm=avg(signed), weighted_mm=avg(signed*dual),
                by_direction=per_sign,
                overlap=avg((signed > 1) & (dual >= .5)), dual=avg(dual), direction=avg(choose),
                reversals=int(change.sum()), emitted_pan=avg(choose*command[:, 0]),
                applied_pan=avg(choose*sent[:, 0]), mapping=avg(choose*command[:, 0]*cable[part]),
                emitted_pulses=np.count_nonzero(command, axis=0).tolist(),
                delivered_pulses=np.count_nonzero(sent, axis=0).tolist(),
                signed_counts=avg(choose*z["delta"][part, 0]), jaw_pulses=int(np.count_nonzero(command[:, 1])),
                jaw_delivered=int(np.count_nonzero(sent[:, 1])), jaw_abs_counts=avg(abs(z["delta"][part, 1])),
                holding=avg(abs(travel) < .1), position_counts=z["position"][part].mean(0).tolist(),
                aperture=avg(z["afferent"][part, 18]), work=avg(z["work"][part]),
                load=avg(z["force"][part, :2]),
                high=high.mean(0).tolist(), saturated=avg(high.all(1)),
                clip=z["clip"][part].mean(0).tolist(), **mechanics(z, "", part))


def coverage(z, case):
    out = []
    for i, k in enumerate(CUES):
        n = 9 if i < 4 else 3
        cues = 1 if k == 3 else 16
        cmd = z["choice"].argmax(1)
        cmd = cmd if i < 4 else cmd//3 if i == 4 else cmd % 3
        address = cmd*cues + z["cues"][:, k]
        selected = z["choice"].any(-1)
        # Exposure counts measure emitted address spikes, including the last.
        emitted = np.bincount(address[selected], minlength=cues*n)
        # Every available context queries all commands before a single action.
        queried = np.tile(np.bincount(z["cues"][selected, k], minlength=cues), n)
        received = selected.copy()
        received[-1] = False
        if case == "arrest":
            received[599:] = False
        if case == "no_credit":
            received.fill(False)
        credited = np.bincount(address[received], minlength=cues*n)
        distinct = np.unique(np.column_stack((address, z["choice"].argmax(1)))[selected], axis=0)
        merged = np.bincount(distinct[:, 0], minlength=cues*n)
        out.append(dict(allocated=cues*n, active=int((emitted > 0).sum()), merged=int((merged > 1).sum()),
                        queried=queried.tolist(), emitted=emitted.tolist(), received=credited.tolist(),
                        plastic=case != "frozen"))
    return out


def losses(z, case):
    """Same commands, same histories and current information in each comparison."""
    x = z["afferent"][:, :TARGETS].astype(int)
    actual = (z["observed"][:, :TARGETS] >= LIMITS[:TARGETS]).astype(int)
    measured = np.vstack((x[0], actual[:-1]))
    alternatives = z["alternatives"]/BINS
    guess = z["prediction"]/BINS
    baseline = sensory_only(x)
    result = {}
    for task, y, before in (("actual", actual, measured), ("delivered", x[1:], x[:-1])):
        n = len(y)
        err = {key: (guess[:n, j]-y)**2 for j, key in enumerate(PATHS)}
        err.update(persistence=(x[:n]-y)**2, sensory=(baseline[:n]-y)**2, silent=y**2)
        if case != "zero":
            sq = (alternatives[:n]-y[:, None, None])**2
            for i, path in enumerate(PATHS):
                err[path+"_wrong"] = (sq[:, :, i].sum(axis=1)-err[path])/8
        row = {}
        for window, part in windows():
            ids = np.arange(N)[part]
            ids = ids[ids < n]
            t = y[ids]
            p = before[ids]
            flags = (t > 0, (p == 0) & (t > 0), (p == 1) & (t == 0), (p == 0) & (t == 0))
            counts = np.stack([f.sum(axis=0) for f in flags])
            scores = {k: v[ids].mean(0) for k, v in err.items()}
            brier = {k: {name: avg(v[lo:hi]) for name, (lo, hi) in GROUPS.items()}
                     for k, v in scores.items()}
            info = dict(turns=len(ids), brier=brier, counts=counts.tolist())
            if window in ("all", "late"):
                info.update(by_channel={k: v.tolist() for k, v in scores.items()},
                            conditional={k: [(v[ids]*f).sum(0).tolist() for f in flags]
                                         for k, v in err.items()},
                            triggered=(guess[ids].sum(0)/len(ids)).tolist())
                if case != "zero":
                    different = alternatives[ids] != guess[ids, None]
                    info.update(changed=(different.sum((0, 1))/(len(ids)*8)).tolist())
            row[window] = info
        result[task] = row
    return result


def divergence(fork, part):
    measurements = fork[part]
    changed = (measurements[:, 1] != measurements[:, 2]).reshape(len(measurements), LENGTH, -1).any(2)
    return np.where(changed.any(1), changed.argmax(1), LENGTH)


def correction(z, cut, part):
    """Signed physical utility, including ties and absent motives in all denominators."""
    def live(key):
        return z["fork_"+key][part, cut, 1:]
    def obtain(k):
        return z["effect_"+k][part, cut]
    aff = divergence(z["fork_input"][:, cut], part)
    usable = divergence(z["fork_input"][:, cut] >= np.r_[LIMITS, .5], part)
    neural = divergence(z["fork_neural"][:, cut], part)
    actuator = divergence(z["fork_sent"][:, cut], part)
    require((usable >= aff).all() and (neural == usable).all() and
            (actuator >= neural).all() and (aff > 0).all(),
            "causal timing violation")
    sign = obtain("improvement")
    err = obtain("D")
    require(not err[actuator == LENGTH].any(), "identical impulses gave correction")
    direction = live("direction")
    high = live("input")[:, :, 1, 6:8] >= LIMITS[6:8]
    cross = live("sent") != z["fork_sent"][part, 0, 1:]
    risks = {key: mechanics(z, "fork_"+prefix, (part, cut))
             for key, prefix in (("closed", ""), ("cross", "cross_"), ("idle", "idle_"))}
    return dict(anchors=len(err), D=avg(err), sign=sign.mean(0).tolist(),
                signs_won=(sign > 0).sum(0).tolist(), both=int((sign > 0).all(1).sum()),
                tied=int((err == 0).sum()), positive=int((err > 0).sum()), passive=avg(obtain("passive_gain")),
                passive_sign=obtain("passive_gain").mean(0).tolist(), endpoint=avg(obtain("endpoint_error")),
                beyond_passive=avg(obtain("signed_mm")), stroke=avg(obtain("stroke")),
                dual=avg(live("dual")), grip=avg(live("sent")[..., 1] != 0),
                reversal=avg((direction[:, :, 1:] != direction[:, :, :1]).any(2)),
                unmotivated=avg(direction[:, :, 0] == 0),
                reaction=avg(actuator < LENGTH), sensory=avg(usable < LENGTH), current=avg(aff < LENGTH),
                strong=avg(high[:, 0, 1] & high[:, 1, 0]),
                first_affected=np.bincount(actuator, minlength=LENGTH+1).tolist(),
                first_current=np.bincount(aff, minlength=LENGTH+1).tolist(),
                first_sensed=np.bincount(usable, minlength=LENGTH+1).tolist(),
                first_neural=np.bincount(neural, minlength=LENGTH+1).tolist(),
                changed_after_cut=avg(cross.any(-1)), changed_jaw_after_cut=avg(cross[..., 1]),
                work=avg(live("work")), load=avg(live("force")[..., :2]),
                clip=live("clip").mean((0, 1, 2)).tolist(), peak=float(live("peak").max()),
                risks=risks, max_rail_mm=max(v["max_rail_mm"] for v in risks.values()),
                joint_excess=max(v["joint_excess"] for v in risks.values()))


def summarize(z, case, world):
    sign = interface(z, case, world)
    parts = [("all", slice(None))]+[(key, slice(i*10, i*10+10)) for i, (key, _, _) in enumerate(PHASES)]
    return dict(motion={k: motion(z, part, sign) for k, part in windows()},
                forecast=losses(z, case), address=coverage(z, case),
                forks={str(key): {p: correction(z, i, part) for p, part in parts}
                       for i, key in enumerate(z["cuts"])})


def compare(group):
    """One neural seed in one world, scored without pooling seeds."""
    require(set(group) == set(CASES), "incomplete control set")
    sections = {k: v["motion"] for k, v in group.items()}
    motion = {k: v["late"] for k, v in sections.items()}
    forks = {k: v["forks"]["sham"]["all"] for k, v in group.items()}
    case = group["intact"]
    actual = case["motion"]
    live = case["forks"]["sham"]["all"]

    def fair(x, y):
        return x["work"] <= 1.1*y["work"] and x["load"] <= 1.1*y["load"]

    def strongest(data, key):
        maximum = max(data[c][key] for c in DIRECT)
        return [c for c in DIRECT if data[c][key] == maximum]

    valid = all(max(summary["motion"]["all"]["max_rail_mm"],
                    max(fork["all"]["max_rail_mm"] for fork in summary["forks"].values())) <= 50.
                for summary in group.values())
    causal = {label: live["D"] > case["forks"][label]["all"]["D"] and
              case["forks"][label]["all"]["changed_after_cut"] > 0
              for label in CUTS[1:]}
    gates = dict(rail=valid, positive=live["D"] > 0, signs=min(live["sign"]) > 0,
                 passive=min(live["passive_sign"]) > 0,
                 controls=all(live["D"] > forks[key]["D"] for key in CONTROLS),
                 cuts=all(causal[key] for key in ("return", "error", "expectation")),
                 effort=all(fair(live, forks[c]) for c in strongest(forks, "D")))
    hands = dict(rail=valid, contact=all(actual[k+"_late"]["dual"] > 0 for k, *_ in PHASES),
                 pursuit=case["forks"]["motive"]["all"]["changed_after_cut"] > 0)
    for key in ("weighted_mm", "overlap"):
        hands[key] = all(motion["intact"][key] > motion[other][key] for other in
                         ("no_return", "frozen", "shuffled", *DIRECT))
        hands["effort_"+key] = all(fair(motion["intact"], motion[c])
                                   for c in strongest(motion, key))
    grip = all(actual[key]["jaw_pulses"] > 0 and actual[key]["saturated"] == 0 and
               all(actual[key][metric] > sections["hold"][key][metric] for metric in
                   ("weighted_mm", "overlap")) for key in ("change_late", "restore_late"))
    cmd = {k: v["mapping"] for k, v in actual.items()}
    ar = sections["arrest"]
    compare_map = dict(fall=cmd["change_first"] < cmd["birth_late"],
              recovery=cmd["change_late"] > max(cmd["change_first"], ar["change_late"]["mapping"]),
              aftereffect=cmd["restore_first"] < min(0., ar["restore_first"]["mapping"]),
              restored=cmd["restore_late"] > 0)
    forecasts = {}
    for key in ("birth_early", "late", "all"):
        loss = case["forecast"]["actual"][key]["brier"]
        forecasts[key] = {path: loss["split"]["all"] < v["all"]
                          for path, v in loss.items() if path != "split"}
    return dict(correction=gates, manipulation=hands, cuts=causal, mapping=compare_map, model=forecasts,
                correction_pass=all(gates.values()), manipulation_pass=all(hands.values()),
                mapping_pass=all(compare_map.values()), grip_gate=grip,
                baseline={k: strongest(forks if k == "D" else motion, k)
                          for k in ("D", "weighted_mm", "overlap")})


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_case(path, case, seed, world, origin):
    settings = json.loads((path/"run.json").read_text())
    require(settings.pop("seed") == seed and settings.pop("world") == world and
            settings.pop("case") == case, "fixture identity")
    if origin:
        require(settings == origin, "mixed sources or platform")
    else:
        origin.update(settings)
    done = json.loads((path/"done.json").read_text())
    require(done["steps"] == N and done["cells"] == 7412 and
            all(np.isfinite(done[k]) and done[k] > 0 for k in ("cpu", "wall", "rss")),
            "incomplete run or invalid meter")
    wiring = gzip.decompress((path/"wiring.json.gz").read_bytes())
    require(sha256(wiring).hexdigest() == done["wiring"], "wiring digest")
    graph = json.loads(wiring)
    require(len(graph["cells"]) == done["cells"] and sum(map(len, graph["inputs"])) == done["contacts"],
            "inconsistent contact count")
    files = {key: sha(path/key) for key in ("history.npz", "run.json", "done.json", "wiring.json.gz")}
    with np.load(path/"history.npz", allow_pickle=False) as data:
        require(len(data.files) == len(set(data.files)), "duplicate arrays")
        z = {k: data[k] for k in data.files if k != "packed"}
        packed = data["packed"]
        require(packed.shape == (N, PERIOD, (done["cells"]+7)//8), "raster")
        same(z["neural"], np.stack([np.frombuffer(sha256(b).digest(), np.uint8) for b in packed]),
             "spike hash")
    return dict(**summarize(z, case, world), raw=files, meters=done)


def collect(root):
    origin = {}
    cohorts = {}
    for world in WORLDS:
        cohorts[world] = {}
        for seed in SEEDS:
            group = {key: load_case(root/f"{world}-{seed}"/key, key, seed, world, origin)
                     for key in CASES}
            cohorts[world][seed] = dict(cases=group, comparison=compare(group))
            print(world, seed, "checked", flush=True)
    summary = {world: {k: all(v["comparison"][k] for v in seeds.values())
                       for k in ("correction_pass", "manipulation_pass", "mapping_pass", "grip_gate")}
               for world, seeds in cohorts.items()}
    manifest = {f"{world}-{seed}/{name}/{path}": value
                for world, group in cohorts.items() for seed, entry in group.items()
                for name, case in entry["cases"].items() for path, value in case["raw"].items()}
    contents = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return dict(origin=origin, cohorts=cohorts, gates=summary, scorer=sha(Path(__file__)),
                manifest_sha256=sha256(contents).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    criteria = collect(args.root)
    with args.output.open("x") as fp:
        json.dump(criteria, fp, sort_keys=True, allow_nan=False, separators=(",", ":"))
        fp.write("\n")
    print(criteria["gates"])
