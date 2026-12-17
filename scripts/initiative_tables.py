"""A4a descriptive tables from verified results, independent of the live brain."""
import argparse
from collections import defaultdict
import csv
import json
from hashlib import sha256
from pathlib import Path


def save(root, name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (root/name).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict))
                        else v for k, v in row.items()})


def rivals(rows, *, frozen=False):
    """Exploratory causal references. The registered starts are over 300 ticks apart."""
    hits = [[0]*4 for _ in range(5)]
    last = [[.5]*4 for _ in range(5)]
    counts = [0]*5
    by_key = defaultdict(lambda: [0, 0, [71-2*j for j in range(8)]])
    previous = -1
    for row in rows:
        if row["q"] <= previous:
            raise ValueError("rival cannot yet use previous outcome")
        if row["outcome"] is None:
            continue
        a = row["candidate"]
        y = row["outcome"]
        p = [(v+.5)/(counts[a]+1) for v in hits[a]]
        losses = {name: sum((o-x)**2 for o, x in zip(y, f, strict=True))/4
                  for name, f in (("frequency", p), ("repeat", last[a]), ("quiet", [0]*4),
                                  ("paula", [v/8 for v in row["forecast"]]))}
        # Offline factorial decomposition on identical observations. At each
        # pointer, separate frequency, quantization and clipping in that order.
        for name, state in (("pooled", [2]*4), ("split", row["context"])):
            fraction = grid = bounded = 0.
            altered = 0
            for j, (bit, o) in enumerate(zip(state, y, strict=True)):
                slot = a, j, bit
                pos, n, weights = by_key[slot]
                continuous = (pos+.5)/(n+1)
                count = (8*(2*pos+1)+n+1)//(2*(n+1))
                measured = sum(w >= 64 for w in weights)
                altered += int(count != measured)
                if name == "split" and not frozen and measured != row["forecast"][j]:
                    raise ValueError("observed comparator count")
                fraction += (continuous-o)**2/4
                grid += (count/8-o)**2/4
                bounded += (measured/8-o)**2/4
                by_key[slot] = [pos+o, n+1, [min(128, max(0, w+16*o-2*t-1))
                                            for t, w in enumerate(weights)]]
            losses.update({name+"_fraction": fraction, name+"_grid": grid,
                           name+"_bounded": bounded, name+"_altered": altered})
        if (abs(losses["pooled_fraction"]-losses["frequency"]) > 1e-15
                or (not frozen and losses["split_bounded"] != losses["paula"])):
            raise ValueError("discrepant rival")
        yield dict(start=row["start"], candidate=a, **losses)
        previous = row["q"]+170
        counts[a] += 1
        last[a] = y
        hits[a] = [v+w for v, w in zip(hits[a], y, strict=True)]


def export(path, out):
    records = json.loads((path/"manifest.json").read_bytes())["studies"]
    totals, events, forecasts, exposures, comparisons = [], [], [], [], []
    for name, receipt in sorted(records.items()):
        body = (path/(name+"-result.json")).read_bytes()
        if sha256(body).hexdigest() != receipt["result"]:
            raise ValueError("wrong result receipt")
        data = json.loads(body)
        comparisons.extend(dict(life=name, **r)
                           for r in rivals(data["events"], frozen=name == "frozen"))
        for period in ("total", "first", "second"):
            s = data[period]
            totals.append(dict(life=name, period=period,
                               **{k: v for k, v in s.items() if k != "scores"}))
            for group, values in s["scores"].items():
                forecasts.append(dict(life=name, period=period, group=group, **values))
        for row in data["events"]:
            causal = row.get("fork")
            event = dict(life=name, **{k: v for k, v in row.items() if k not in
                                       ("peak", "after", "fork")})
            event.update(in_bout_N=row["peak"]["load"], peak_row=row["peak"]["tick"],
                         peak_axial_N=row["peak"]["axial"],
                         later_N=row["after"]["load"] if row["after"] else None,
                         later_row=row["after"]["tick"] if row["after"] else None)
            if row["candidate"] < 4:
                selected = row["forecast"][row["lead"]]
                event.update(intended_count=selected, high=selected >= 6,
                             unique_top=selected == max(row["forecast"])
                             and row["forecast"].count(selected) == 1)
            if causal:
                event.update(omission=causal["withheld"], contrast=causal["contrast"],
                             angular_change_rad=causal["delta"])
            events.append(event)
        for a in range(5):
            for j in range(4):
                for c in (0, 1):
                    exposures.append(dict(life=name, candidate=a, pointer=j, context=c,
                                          **{k: data["counts"][k][a][j][c] for k in
                                             ("returns", "paid", "changed")}))
    out.mkdir(exist_ok=False)
    for name, rows in (("totals", totals), ("events", events), ("forecasts", forecasts),
                       ("exposures", exposures), ("exploratory", comparisons)):
        save(out, name+".csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.data, args.out)
