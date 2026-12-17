"""A6b tables for interpretation after scoring. One row per setting, life or exposed receipt."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.calibrate_armature import canonical, read
from scripts.revisit_record import message, unpack
from scripts.twin_plan import FRESH, PAIRS, inventory
from scripts.twin_score import decisions, describe, distribution
from scripts.twin_study import lock
from src.indicator_body import check


def table(path, rows):
    with path.open("x", newline="") as target:
        fields = list(rows[0])
        writer = csv.DictWriter(target, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            check(set(row) == set(fields), "table structure")
            writer.writerow({k: canonical(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def report(root, analysis, dest):
    primary = read(analysis/"primary.json")
    fresh, settings, lives, payments, budget = [], [], [], [], []
    for i, pair in enumerate(PAIRS):
        manifest, receipts = lock(root, pair)
        summary = read(analysis/(pair.name+".json"))
        check(summary["execution"] == receipts, "receipt drift")
        if pair.seed in FRESH:
            fresh.append(summary)
        key = dict(index=i, block=str(i//32+1) if i < len(FRESH) else "historical",
                   **summary["assignment"])
        settings.append(dict(**key, **summary["measures"], **summary["initial"]))
        for row in summary["receipts"]:
            payments.append(dict(**key, **row))
        for e in receipts:
            budget.append(dict(**key, execution=e["mode"], cpu=e["cpu"], wall=e["total"],
                               peak_bytes=e["rss"], count=e["count"]))
        for job, entry in zip(inventory(pair), manifest["lives"], strict=True):
            ref = entry["file"]
            values = unpack(root/pair.name/ref["path"], ref["digest"])
            expected = describe(job, values, entry["lineage"])
            current = summary["trials"][job.name]
            check(canonical(current) == canonical(expected), "changed summary")
            m = message(values["mechanics"])
            check(m["substeps"] == 48000 and m["duration"] == 96, "horizon")
            lives.append(dict(**key, **current,
                              dose=sum(m["command_dose"]),
                              impulse=sum(m["effort"][::4]),
                              work=sum(m["absolute_work"][::4]),
                              contacted=int(m["contact_steps"] > 0),
                              contact_steps=m["contact_steps"], contact_impulse=m["contact_impulse"],
                              peak_pan=m["peak_speed"][0], peak_wrist=m["peak_speed"][4],
                              force_limit=sum(m["at_limit"][::4])))
    dist = distribution([r["measures"] for r in fresh])
    check(canonical(primary) == canonical(dict(distribution=dist, **decisions(fresh, dist))),
          "changed decision")
    dest.mkdir()
    for name, rows in (("births", settings), ("lives", lives), ("outcomes", payments),
                       ("resources", budget)):
        table(dest/(name+".csv"), rows)
        print(name, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.analysis, args.output)
