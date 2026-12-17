"""Repeat a fixed staircase of C3 drive moments under specified integrator refinements."""
import argparse
from hashlib import sha256
from pathlib import Path
import resource
import sys
import time
from xml.sax.saxutils import escape

import numpy as np

from scripts.armature_trace import identifier
from scripts.calibrate_armature import ROOT, SETUPS, canonical, fingerprint, hash_file, read, write
from src.controllable_body import filtered_xml
from src.somatic_body import ASSET
from scripts.release_dynamics import DIAGONAL, FACTORS, SIZES, cases, inspect, rig, simulate, xml
from src.indicator_body import FIXTURES, check


def inventory():
    for shift in SIZES:
        for factor in (FACTORS if not shift else (8,)):
            for i in range(len(FIXTURES)):
                yield i, shift, factor


def tag(i, shift, factor):
    return f"rig{i}-step{factor}-offset{shift}"


def recorded(root, i, name):
    folder = f"rig{i}"
    path = root/folder/(name+".npz")
    receipt = read(root/"record.json")
    label = root/f"{folder}.json"
    check(hash_file(label) == receipt["files"][folder], "changed C3 summary")
    summary = read(label)["cases"][name]
    check(hash_file(path) == summary["file"], "changed C3 archive")
    with np.load(path, allow_pickle=False) as f:
        x = dict(f)
        check(len(f.files) == len(x), "duplicate archive field")
    check(identifier(x) == summary["digest"] and summary["steps"] == 600
          and summary["cable"] == [1, 2] and summary["wire"] == list(range(4))
          and x["linked"].all() and not x["external"].any(), "invalid C3 assignment")
    return x


def assignment(source):
    # The compiled XML embeds an absolute meshdir. Require all original source
    # and asset digests and restore that literal path when checking C3's XML.
    ids = fingerprint()
    for name, expected in {**ids["sources"], **ids["prior"]["source"]}.items():
        check(hash_file(source/name) == expected, "C3 source mismatch "+name)
    assets = ASSET.parent/"assets"
    old = source/assets.relative_to(ROOT)
    def attr(value):
        return escape(str(value), {'"': "&quot;"})
    def original(setup):
        text = filtered_xml(setup)
        check(text.count(attr(assets)) == 1, "mesh path missing")
        return sha256(text.replace(attr(assets), attr(old)).encode()).hexdigest()
    ids["xml"] = [original(s) for s in SETUPS]
    return ids


def validate(root, source=ROOT):
    record, replay = read(root/"record.json"), read(root/"verify.json")
    check((record["operation"], replay["operation"]) == ("record", "verify")
          and hash_file(root/"record.json") == replay["original"]
          and record["source"] == replay["source"] == hash_file(root/"assignment.json")
          and record["files"] == replay["files"]
          and canonical(read(root/"assignment.json")) == canonical(assignment(source)),
          "original evidence mismatch")
    for i in range(len(FIXTURES)):
        for name in cases():
            recorded(root, i, name)
    return {k: hash_file(root/(k+".json")) for k in ("assignment", "record", "verify")}


def plan(root, source=ROOT):
    names = ("RELEASE_CHECK.md", "scripts/release_check.py", "scripts/release_dynamics.py",
             "tests/test_release.py")
    return dict(c3=validate(root, source), sources={name: hash_file(ROOT/name) for name in names},
                order=[tag(*p) for p in inventory()],
                layout={tag(i, shift, factor): dict(
                    xml=sha256(xml(FIXTURES[i], shift).encode()).hexdigest(),
                    trials=list(cases(bool(shift)))) for i, shift, factor in inventory()})


def exact(path, data, create):
    if create:
        write(path, data)
    check(path.read_text() == canonical(data)+"\n", "changed output "+path.name)
    return hash_file(path)


def check_endpoint(d, direction):
    return all(d["end"][key] == [direction] for key in ("stretch", "key", "dial"))


def stable(rows):
    base = rows[0, 8]
    if not base["peak"]:
        return False
    for entry in rows.values():
        peak = entry["peak"]
        if not peak:
            return False
        if any(peak[k] != base["peak"][k] for k in ("key", "kind")):
            return False
        if any((entry["peak_N"] > n) != (base["peak_N"] > n) for n in (5., 10.)):
            return False
        if abs(entry["peak_N"]-base["peak_N"]) > max(.25, .05*base["peak_N"]):
            return False
    return True


def contrasts(row, nominal):
    """Same placement and tape. Index clocks use SI seconds before subtraction."""
    x, y = row["peak"], nominal["peak"]
    paired = bool(x and y)
    def delta(k):
        a, b = row["seconds"][k], nominal["seconds"][k]
        return a-b if a is not None and b is not None else None
    return dict(peak=row["peak_N"]-nominal["peak_N"],
                impulse=row["impulse"]-nominal["impulse"],
                release_impulse=row["impulse_release"]-nominal["impulse_release"],
                minimum=row["key_low"]-nominal["key_low"],
                key_minimum_changed=row["at_low"] != nominal["at_low"],
                contact_set_changed=row["partners"] != nominal["partners"],
                peak_time=delta("peak"), load_time=delta("first_load"),
                count_time=delta("counted_load"), any_peak=bool(x),
                reference_peak=bool(y),
                changed_axes=x["axes"] != y["axes"] if paired else None,
                changed_key=x["key"] != y["key"] if paired else None,
                changed_kind=x["kind"] != y["kind"] if paired else None,
                axial_force=x["axial"]-y["axial"] if paired else None,
                axial_sign_changed=bool(np.sign(x["axial"]) != np.sign(y["axial"]))
                if paired else None,
                axial_impulses=(np.array(row["axial_impulse"])-nominal["axial_impulse"]).tolist())


def results(data):
    aggregate, by_trial = {}, {}
    check(list(data) == list(inventory()), "wrong panel order")
    for (i, shift, factor), caseset in data.items():
        check(sorted(caseset) == sorted(cases(bool(shift))), "wrong cases")
        who = f"{factor},{shift}"
        stat = aggregate.setdefault(who, dict(
            diagonal=0, large=0, early=0, above10=0, standard=0, loaded=0,
            contiguous=0, spaced_quiet=0, turns=0, loaded_turns=0, soft=0, peak=0.,
            clearance=1., limits=0, steps=0))
        for name, d in caseset.items():
            by_trial.setdefault((i, name), {})[shift, factor] = d
            stat["steps"] += d["steps"]
            stat["peak"] = max(stat["peak"], d["peak_N"])
            stat["soft"] += d["key_limit"] > 0
            stat["clearance"] = min(stat["clearance"], d["clearance"])
            stat["limits"] += d["arm_limit"]+d["dial_limit"]+d["support_clipped"]
            if name.startswith("mix"):
                stat["diagonal"] += 1
                stat["large"] += d["peak_N"] > 5.
                stat["early"] += d["above5_before180"]
                stat["above10"] += d["peak_N"] > 10.
            elif name.startswith("turn"):
                stat["turns"] += check_endpoint(d, int(name[-1]))
                stat["loaded_turns"] += bool(d["end"]["touch"])
            elif name.startswith("spaced"):
                stat["spaced_quiet"] += not d["any_dial"]
            elif name.endswith("-120"):
                stat["contiguous"] += int(name.split("-")[1]) in d["any_dial"]
            else:
                stat["standard"] += check_endpoint(d, int(name.split("-")[1]))
                stat["loaded"] += bool(d["end"]["touch"])
    check(sum(a["steps"] for a in aggregate.values()) == 1644000 and len(by_trial) == 140,
          "incomplete exposure")
    panels = {}
    for i in range(len(FIXTURES)):
        for mask in DIAGONAL:
            rows = by_trial[i, f"mix-{mask}"]
            check(len(rows) == 6, "diagonal coverage")
            panels[f"{i}-{mask}"] = dict(stable=stable(rows),
                overlap=all(r["peak_N"] > 5. for r in rows.values()),
                present=sum(bool(r["peak"]) for r in rows.values()))
    changes = {f"{i}-{name}": {f"{factor},{shift}": contrasts(row, trials[0, 8])
                                for (shift, factor), row in trials.items()}
               for (i, name), trials in by_trial.items()}
    return dict(aggregate=aggregate, panels=panels, changes=changes,
                recurrent=all(x["diagonal"] == 20 and x["large"] >= 10 and not x["early"]
                              for x in aggregate.values()),
                standard=all(a["standard"] == 20 for a in aggregate.values()),
                distinct=all(aggregate[f"{r},0"][k] == 20 for r in FACTORS
                             for k in ("contiguous", "spaced_quiet")))


def panel(root, output, operation, key, body, i, shift, factor):
    group = {}
    trace = None
    name = ""
    try:
        for name in cases(bool(shift)):
            trace = None
            reference = recorded(root, i, name)
            trace = simulate(body, reference, factor)
            group[name] = inspect(body, reference, factor, name, trace)
        digest = exact(output/(key+".json"), group, operation == "record")
    except Exception as error:
        path = output/f"failed-{operation}-{key}"
        path.mkdir()
        write(path/"attempt.json", dict(panel=key, trial=name, rig=i, offset=shift,
                                        factor=factor, reason=repr(error), completed=group))
        if trace is not None:
            with (path/"trace.npz").open("xb") as f:
                np.savez_compressed(f, **trace)
        raise
    return digest, group


def execute(root, output, operation, source=ROOT):
    start = time.perf_counter(), time.process_time()
    create = operation == "record"
    check(operation in ("record", "verify"), "bad operation")
    if create:
        output.mkdir()
    assignment = exact(output/"assignment.json", plan(root, source), create)
    scores, manifests = {}, {}
    for i, shift, factor in inventory():
        key = tag(i, shift, factor)
        body = rig(FIXTURES[i], shift, factor)
        manifests[key], group = panel(root, output, operation, key, body, i, shift, factor)
        scores[i, shift, factor] = group
        print(operation, key, len(group), manifests[key], flush=True)
    manifests["results"] = exact(output/"results.json", results(scores), create)
    check(assignment == exact(output/"assignment.json", plan(root, source), False), "source drift")
    receipt = dict(operation=operation, inputs=assignment, files=manifests,
                   wall=time.perf_counter()-start[0], cpu=time.process_time()-start[1],
                   rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   unit="bytes" if sys.platform == "darwin" else "KiB")
    if not create:
        original = read(output/"record.json")
        check(original["inputs"] == assignment and original["files"] == manifests
              and original["operation"] == "record", "changed record")
        receipt["record"] = hash_file(output/"record.json")
    write(output/(operation+".json"), receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c3", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("method", choices=("record", "verify"))
    parser.add_argument("--c3-source", type=Path, default=ROOT,
                        help="original C3 repository root for checking mesh paths and digests")
    args = parser.parse_args()
    execute(args.c3, args.out, args.method, args.c3_source.resolve())
