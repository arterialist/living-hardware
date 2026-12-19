"""Independent reporting from archived measurements. No input to any live agent."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np

from .. import new_run
from .bench import COUNT, SEEDS, plant
from .contact import apparatus
from .exposure import POS_LEVELS, STEP_LEVELS
from .matched import SPEC
from .opportunity import CONTEXTS, STARTS, STEPS, THRESHOLDS, sha


def frequency_change(displacements: np.ndarray, margin: int) -> np.ndarray:
    def counts(x: np.ndarray) -> np.ndarray:
        d = np.diff(x[::16], axis=0)
        return np.stack([(d >= margin).sum(0), (d <= -margin).sum(0)])

    return (counts(displacements).min(0) >= 3) & (
        counts(displacements[len(displacements) // 2 :]).min(0) >= 1
    )


def summarize_motion(sources: list[Path]) -> tuple[list[dict], list[dict]]:
    runs, axes = [], []
    for design, path in zip("abc", sources, strict=True):
        rows = json.loads((path / "scores.json").read_text())
        ids = [(r["seed"], r["edition"]) for r in rows]
        if ids != [(s, h) for s in SEEDS for h in (0, 1)]:
            raise ValueError("incomplete movement cohort")
        for row in rows:
            seed, harness = row["seed"], row["edition"]
            for condition, r in row["conditions"].items():
                label = f"{seed}-{harness}-{condition}.npz"
                key = {
                    "design": design,
                    "seed": seed,
                    "harness": harness,
                    "condition": condition,
                }
                with np.load(path / label) as archive:
                    physical = np.vstack([archive["initial_q"], archive["q"][:-1, -1]])
                    motion = archive["encoder"]
                    spikes = np.unpackbits(archive["packed"], axis=1, bitorder="little")
                    lines = spikes[:, 1:97][:, np.argsort(archive["receptors"])]
                    active = np.ptp(lines, axis=0).reshape(2, 6, 8).sum((0, 1))
                change = abs(motion[-1] - motion[0])
                travel = np.ptp(motion, axis=0)
                drift = np.divide(change, travel, out=np.ones(6), where=travel > 0)
                repeated = frequency_change(motion, 2)
                exact = frequency_change(physical / COUNT, 2)
                four = frequency_change(motion, 4)
                for j in range(6):
                    axes.append(
                        dict(
                            **key,
                            axis=j,
                            **{
                                field: r[field][j]
                                for field in (
                                    "travel",
                                    "net_change",
                                    "excursion_positive",
                                    "excursion_negative",
                                    "late_positive",
                                    "late_negative",
                                    "rolling_both",
                                    "rolling_four",
                                    "physical_both",
                                    "peak_abs_correlation",
                                    "peak_lag_ticks",
                                )
                            },
                            drift=drift[j],
                            repeated_two=repeated[j],
                            repeated_four=four[j],
                            repeated_continuous=exact[j],
                        )
                    )
                runs.append(
                    dict(
                        **key,
                        intact_original=row["original"]
                        if condition == "intact"
                        else "",
                        both_motion_tests=(
                            row["original"]
                            and repeated.all()
                            and min(r["applied_positive"]) >= 10
                            and min(r["applied_negative"]) >= 10
                            and r["applied_ratio"] >= 0.10
                        )
                        if condition == "intact"
                        else "",
                        median_drift=np.median(drift),
                        min_travel=min(travel),
                        varied_position=active[:6].sum(),
                        varied_small_step=active[6],
                        varied_large_step=active[7],
                        **{
                            field: r[field]
                            for field in (
                                "motor_sd",
                                "contact",
                                "limit",
                                "clip",
                                "saturated",
                                "ratio",
                                "applied_ratio",
                                "silent",
                                "vs_intact_motor_ticks",
                            )
                        },
                        vs_sensory_cut_ticks=r.get("changed_motor_ticks", ""),
                    )
                )
    return runs, axes


def summarize_optics(path: Path) -> list[dict]:
    rows = json.loads((path / "scores.json").read_text())
    variants = {(r["design"], r["condition"]) for r in rows}
    if len(variants) != 12:
        raise ValueError("incomplete set of interventions")
    out = []
    for design, condition in sorted(variants):
        for seed in SEEDS:
            entries = [
                r
                for r in rows
                if (r["design"], r["condition"], r["seed"]) == (design, condition, seed)
            ]
            if sorted(r["edition"] for r in entries) != [0, 1]:
                raise ValueError("missing harness")
            for context in CONTEXTS:
                cases = [r["scores"][context] for r in entries]
                clean = np.asarray([c["clean"] for c in cases], bool)
                if clean.shape != (2, len(STARTS)):
                    raise ValueError("incomplete pair grid")
                for resolution in ("coarse", "fine"):
                    for cut in THRESHOLDS:
                        metrics = [c[resolution][str(cut)] for c in cases]
                        joint = np.array([m["both_and_interaction"] for m in metrics])
                        out.append(
                            {
                                "design": design,
                                "condition": condition,
                                "seed": seed,
                                "context": context,
                                "resolution": resolution,
                                "threshold": cut,
                                "pairs": clean.size,
                                "clean": clean.sum(),
                                "resolved": joint.sum(),
                                "resolved_clean": joint[clean].sum(),
                                "direct": sum(
                                    sum(m["first"]) + sum(m["second"]) for m in metrics
                                ),
                                "interaction": sum(
                                    sum(m["interaction"]) for m in metrics
                                ),
                                "actual_vs_hold": sum(
                                    np.sum(m["hold"]) for m in metrics
                                )
                                if context == "visited"
                                else "",
                            }
                        )
    return out


def history(sources: list[Path], images: Path) -> list[dict]:
    """Post hoc equality of the actual receptor events up to each start."""
    out = []
    runs = dict(zip("abc", sources, strict=True))
    for row in json.loads((images / "scores.json").read_text()):
        design, seed, edition, condition = (
            row[k] for k in ("design", "seed", "edition", "condition")
        )
        f = runs[design] / f"{seed}-{edition}-{condition}.npz"
        with np.load(f) as raw:
            receptors = np.unpackbits(raw["packed"], axis=1, bitorder="little")[:, 1:97]
            position = raw["receptors"] % 8 < 6
            enc = raw["encoder"]
        results = row["scores"]["visited"]["fine"]["32"]
        for j, (l, r) in enumerate(STARTS):
            out.append(
                {
                    "design": design,
                    "condition": condition,
                    "seed": seed,
                    "harness": edition,
                    "pair": j,
                    "resolved": results["both_and_interaction"][j],
                    "both_vs_hold": all(results["hold"][j]),
                    "same_encoder": np.array_equal(enc[l], enc[r]),
                    "same_position_code": np.array_equal(
                        receptors[l, position], receptors[r, position]
                    ),
                    **{
                        f"same_last_{k}": np.array_equal(
                            receptors[l + 1 - k : l + 1], receptors[r + 1 - k : r + 1]
                        )
                        for k in (1, 4, 8, 16)
                    },
                }
            )
    return out


def signed_images(path: Path, optics: Path, name: str, context: str) -> dict:
    """Post hoc image magnitude diagnostic, counted once per physical pair."""

    def interaction(archive):
        rgb = archive[context + "_fine"].astype(np.int16)
        direct = rgb[:, :, 0] - rgb[:, :, 1]
        return direct[:, 0] - direct[:, 1]

    with np.load(optics / name) as actual, np.load(path / name) as control:
        signal = interaction(actual)
        residual = signal - interaction(control)
        return {
            "changed_interactions_fine": np.count_nonzero(
                np.any(residual, axis=(1, 2, 3, 4))
            ),
            "interaction_energy_fine": np.sum(signal.astype(np.int64) ** 2),
            "residual_energy_fine": np.sum(residual.astype(np.int64) ** 2),
        }


def sensitivity(path: Path, optics: Path) -> list[dict]:
    """Separate the actual and surrogate detection from the residual test."""
    out = []
    for row in json.loads((path / "scores.json").read_text()):
        for context, result in row["scores"].items():
            clean = np.array(result["clean"])
            archive = (
                f"{row['design']}-{row['seed']}-{row['edition']}-{row['condition']}.npz"
            )
            physical = result["physical"]
            events = result["events"]
            common = {
                "design": row["design"],
                "condition": row["condition"],
                "seed": row["seed"],
                "harness": row["edition"],
                "context": context,
                "pairs": len(clean),
                "clean": clean.sum(),
                "peak_counts": max(physical["peak"]),
                "peak_interaction": max(physical["peak_interaction"]),
                **signed_images(path, optics, archive, context),
                "position_pass": sum(physical["joint"]),
                "position_clean": np.sum(np.array(physical["joint"])[clean]),
                "identical_event_sequences": np.sum(events["identical"]),
                "total_sequences": np.size(events["identical"]),
                **{
                    f"{which}_{count}": np.sum(events[which][count])
                    for which in ("position", "steps")
                    for count in ("differ", "union")
                },
            }
            for res in ("fine", "coarse"):
                for cut in THRESHOLDS:
                    item = result[res][str(cut)]
                    a, b, r = (
                        np.array(item[k]) for k in ("actual", "surrogate", "residual")
                    )
                    out.append(
                        {
                            **common,
                            "resolution": res,
                            "threshold": cut,
                            "actual": a.sum(),
                            "surrogate": b.sum(),
                            "shared": (a & b).sum(),
                            "disagree": (a != b).sum(),
                            "residual": r.sum(),
                            "residual_clean": r[clean].sum(),
                        }
                    )
    return out


def wall_contacts(path: Path) -> list[dict]:
    manifest = json.loads((path / "manifest.json").read_text())
    out = []
    for r in json.loads((path / "scores.json").read_text()):
        for i, side in enumerate(manifest["sides"][1:]):
            contacts = [
                name
                for k, name in enumerate(manifest["bodies"])
                if r["partners"][i] & (1 << k)
            ]
            out.append(
                {
                    **{
                        k: r[k]
                        for k in ("design", "condition", "seed", "edition", "start")
                    },
                    "side": side,
                    "loaded": r["load"][i],
                    "quiet_load": r["quiet_load"][i],
                    "clean": r["clean"][i],
                    "normal_peak_20ms": r["peak"][i],
                    "partners": "+".join(contacts),
                    "during": any(r["during"][i]),
                    "after": any(r["after"][i]),
                    "after_axes": " ".join(
                        str(j) for j, hit in enumerate(r["after"][i]) if hit
                    ),
                    "clear_during": any(r["during_air"]),
                    "clear_after": any(r["after_air"]),
                }
            )
    return out


def surface_receptors(path: Path) -> list[dict]:
    """Post hoc transducer check. The observer knows the sensor permutation."""
    rows = json.loads((path / "scores.json").read_text())
    lookup = {
        (r["design"], r["seed"], r["edition"], r["condition"], r["start"]): r
        for r in rows
    }
    panel = apparatus(plant())
    d = mj.MjData(panel)
    out = []
    for f in sorted(path.glob("*.npz")):
        design, seed, edition, condition = f.stem.split("-", 3)
        with np.load(f) as z:
            starts = z["starts"].ravel()
            states = z["states"].reshape(len(starts), 5, -1)
            raw = z["paths"]
            paths = raw.reshape(len(starts), *raw.shape[2:])
        for i, start in enumerate(starts):
            mj.mj_setState(panel, d, states[i, 0], SPEC)
            initial = np.rint(d.qpos / COUNT).astype(np.int32)
            positions = np.rint(paths[i, :, :, 1::2, :6] / COUNT).astype(np.int32)
            delta = np.diff(
                positions, axis=2, prepend=np.broadcast_to(initial, (5, 8, 1, 6))
            )
            magnitude = (abs(delta[..., None]) * 0.5 / STEP_LEVELS).astype(np.float32)
            changes = np.sign(delta) * (magnitude >= 0.5).sum(-1)
            recovered = initial + np.cumsum(changes, axis=2)
            row = lookup[(design, int(seed), int(edition), condition, start)]
            for side, j in np.argwhere(
                np.array(row["after"]) & np.array(row["load"])[:, None]
            ):
                key = (side + 1, [0, j + 1], slice(None), j)
                q = positions[key]
                events = changes[key]
                signed = (q[..., None] * COUNT * 0.5 / POS_LEVELS).astype(np.float32)
                pos = np.stack([signed >= 0.5, signed <= -0.5], axis=-1)
                out.append(
                    {
                        "design": design,
                        "condition": condition,
                        "seed": seed,
                        "harness": edition,
                        "start": start,
                        "side": side + 1,
                        "axis": j,
                        "same_post_position": np.array_equal(
                            pos[0, STEPS:], pos[1, STEPS:]
                        ),
                        "same_post_steps": np.array_equal(
                            events[0, STEPS:], events[1, STEPS:]
                        ),
                        "max_step": np.max(abs(delta[key])),
                        "history_recovered": np.array_equal(recovered[key], q),
                        "step_sum_full": events[0, :STEPS].sum(),
                        "step_sum_single": events[1, :STEPS].sum(),
                    }
                )
    return out


def save(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(sources: list[Path], optics: Path, coupling: Path, contact: Path) -> None:
    manifest = json.loads((optics / "manifest.json").read_text())
    for source in sources:
        if (
            sha(source / "manifest.json")
            != manifest["input"][source.name + "/manifest.json"]
        ):
            raise ValueError("movement and optics are from different experiments")
    if json.loads((coupling / "manifest.json").read_text())["manifest"] != sha(
        optics / "manifest.json"
    ):
        raise ValueError("optics and coupling are from different experiments")
    if json.loads((contact / "manifest.json").read_text())["source_manifest"] != sha(
        optics / "manifest.json"
    ):
        raise ValueError("contact and optics are from different studies")
    root = new_run("tables-")
    print(root, flush=True)
    shutil.copy(Path(__file__), root)
    runs, axes = summarize_motion(sources)
    save(root / "runs.csv", runs)
    save(root / "axes.csv", axes)
    save(root / "images.csv", summarize_optics(optics))
    save(root / "history.csv", history(sources, optics))
    save(root / "coupling.csv", sensitivity(coupling, optics))
    save(root / "contacts.csv", wall_contacts(contact))
    save(root / "surface_receptors.csv", surface_receptors(contact))
    (root / "sources.json").write_text(
        json.dumps(
            {
                path.name: sha(path / "scores.json")
                for path in sources + [optics, coupling, contact]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs=3, type=Path, help="01a 01b 01c")
    parser.add_argument("optics", type=Path, help="01d")
    parser.add_argument("coupling", type=Path, help="01e")
    parser.add_argument("contact", type=Path, help="01f")
    run(**vars(parser.parse_args()))
