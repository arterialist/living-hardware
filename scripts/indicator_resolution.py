"""Post-C1 contact sensitivity using the C1 stepper and untouched distributions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.calibrate_indicator import DRIVE, hash_file, manifest
from src.indicator_body import (
    CONTACT_FIELDS, DT, FIXTURES, STEPS, Instrument, WIRE, check, mechanics, muscle, plugs,
)

RATES = (1, 2, 4, 8)
BASE = "b4d4d4292edaf1c9dc55c1cb9c27098a3b76f1767fe2b501adc397d7f15b2f1b"


def describe(z, name, scale):
    data, c = z.samples, z.contacts
    f = data[:, 14]
    mask = f > .15
    used = np.flatnonzero(mask)
    changes = np.diff(mask.astype(int))
    # The instantaneous test refers to concurrent pressure, not necessarily
    # contact with the terminal key. Preserve its partner explicitly too.
    q = int(name[-1])
    ix = (STEPS-1)*scale
    digest = sha256()
    for x in vars(z).values():
        digest.update(x.tobytes())
    return dict(key=name, digest=digest.hexdigest(), intended=q != 4,
                at358=float(f[ix]), final=float(f[-1]),
                last20=float(f[-10*scale:].mean()), last100=float(f[-50*scale:].mean()),
                impulse=float(f.sum()*DT/scale), peak=float(f.max()),
                peak_t=int(np.argmax(f)), first=int(used[0]) if len(used) else None,
                count=int(mask.sum()), lost=int((changes < 0).sum()),
                gaps=int((changes == 1).sum())-int(not mask[0] and bool(len(used))),
                contacts=len(c), geometry=int(c[-1, 2]) if len(c) and c[-1, 0] == len(f)-1 else -1,
                force_error=float(abs(f-np.bincount(c[:, 0].astype(int), weights=c[:, 3],
                                                    minlength=len(f))).max()))


def trials(setup, scale):
    a = Instrument(mechanics(setup))
    # Each invocation has its own fresh model. No active branch shares this change.
    # Start from precisely the original C1 birth and keep all state continuous.
    a.model.opt.timestep = DT/scale
    def step(b, key):
        for i, cmd in enumerate(DRIVE):
            branch = b.branch()
            name = key+str(i)
            row = branch._evolve(muscle(cmd), plugs(WIRE), np.zeros(4), STEPS*scale)
            yield name, row
            if len(name) < 3:
                yield from step(branch, name)
    yield from step(a, "")


def reference(folder, layout, c1):
    fp = folder/f"{layout}.npz"
    check(hash_file(fp) == c1["digest"], "C1 tape changed")
    with np.load(fp, allow_pickle=False) as raw:
        arrays = dict(raw)
    rows = {}
    for i, t in enumerate(c1["trials"]):
        if t["label"].startswith("plain-"):
            entry = {}
            for k in ("samples", "contacts"):
                ends = arrays[k+"_ends"]
                entry[k] = arrays[k][ends[i-1]:ends[i]]
            for k in ("torque", "q_final", "tap", "sensors"):
                entry[k] = arrays[k][i]
            rows[t["label"].split("-")[1]] = entry
    return rows


def calibration(folder, source, layout, verify):
    check(hash_file(source/"calibration.json") == BASE, "unknown calibration")
    c1 = json.loads((source/"calibration.json").read_text())
    check(c1["manifest"] == json.loads(json.dumps(manifest())), "different C1 apparatus")
    reference_rows = reference(source, layout, c1["results"][str(layout)])
    report = dict(C1=BASE, protocol=hash_file(ROOT/"CONTACT_TIMING.md"),
                  method=hash_file(Path(__file__)), layout=layout, results={}, contacts=CONTACT_FIELDS)
    previous = None
    for scale in RATES:
        angles, forces, pairs, meta = [], [], [], []
        for name, result in trials(FIXTURES[layout], scale):
            if scale == 1:
                for k, value in vars(result).items():
                    check(value.tobytes() == reference_rows[name][k].tobytes(), "apparent C1 drift")
            summary = describe(result, name, scale)
            angles.append(result.samples[:, :15].copy())
            forces.append(result.samples[:, 29:43].copy())
            pairs.append(result.contacts)
            if previous is not None:
                a, b = previous[len(meta), :, 14], result.samples[::2, 14]
                summary["matched_sup"] = float(abs(a-b).max())
                summary["matched_mae"] = float(abs(a-b).mean())
                summary["matched_bits"] = int(((a > .15) != (b > .15)).sum())
            meta.append(summary)
        check(len(meta) == 155 and {v["key"] for v in meta} == set(reference_rows),
              "incomplete prefix tree")
        path = folder/f"{layout}-{scale}.npz"
        arrays = dict(sensors=np.stack(angles).transpose(0, 2, 1).copy(),
                      controls=np.stack(forces).transpose(0, 2, 1).copy(),
                      contact_ends=np.cumsum([len(v) for v in pairs]),
                      contacts=np.asfortranarray(np.concatenate(pairs)))
        previous = arrays["sensors"].transpose(0, 2, 1)
        if not verify:
            with path.open("xb") as f:
                np.savez_compressed(f, **arrays)
        with np.load(path, allow_pickle=False) as raw:
            for k, array in arrays.items():
                check(raw[k].tobytes() == array.tobytes(), "changed exposure")
        report["results"][str(scale)] = dict(tape=hash_file(path), trials=meta)
    record = folder/f"{layout}.json"
    encoded = json.dumps(report, sort_keys=True, allow_nan=False)
    if not verify:
        with record.open("x") as f:
            f.write(encoded)
    check(record.read_text() == encoded, "changed sensitivity report")
    print(layout, verify, hash_file(record))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("C1", type=Path)
    ap.add_argument("layout", type=int, choices=range(len(FIXTURES)))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    calibration(args.folder, args.C1, args.layout, args.verify)
