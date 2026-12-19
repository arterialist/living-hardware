"""Open-loop feasibility of two hypothetical shutter edges. No agent or hardware."""

import json
from pathlib import Path

import numpy as np

from src.mirror_lab_env import MirrorLens, RGBMirrorCamera

from . import new_run
from .single_arm import OneArm


def summarize(points, axis, pulse):
    # Rows change under pitch, columns under pan. Fix both half-plane
    # apertures at the initial footprint for this nominal optical diagnostic.
    index = 1 - axis
    initial = np.nonzero(points[0])[index]
    if not len(initial):
        raise ValueError("No initial mark rays")
    coords = np.indices(points.shape[1:])[index]
    result = {"start": len(initial)}
    for name, side in [("lo", coords < initial.min()), ("hi", coords > initial.max())]:
        counts = points[:, side].sum(axis=1)
        # Short trials count only exposures after drive stops. The initial
        # exposure of the long trial is concealed by construction.
        if pulse == 50:
            counts[:51] = 0
        nonzero = np.flatnonzero(counts)
        result[name] = {
            "peak": int(counts.max()),
            "ms": 4 * len(nonzero),
            "first": int(4 * nonzero[0]) if len(nonzero) else None,
        }
    return result


def sweep(folder: Path, pulse: int):
    folder.mkdir()
    rows = []
    for lead, amp in [(-1, 0)] + [(i, a) for i in range(4) for a in (0.25, 0.5, 1.0)]:
        world = OneArm()
        world.set_mark("arm0", "cobalt")
        cams = {
            (x, width): RGBMirrorCamera(
                world.model,
                lens=MirrorLens(lateral=x / 1000),
                width=width,
                height=width * 16 // 26,
            )
            for x in (0, -20, 20)
            for width in (26, 104)
        }
        mark = world.model.geom("mark_arm0").id
        drive = np.zeros(4)
        if lead >= 0:
            drive[lead] = amp
        pos, contact = [], []
        points = {k: [] for k in cams}
        for t in range(251):
            if t:
                world.step(drive if t <= pulse else np.zeros(4))
            pos.append(world.data.qpos.copy())
            contact.append(world.data.ncon)
            for key, cam in cams.items():
                _, ids = cam.expose_with_ids(world.data)
                points[key].append(ids == mark)
        np.savez_compressed(
            folder / f"pose-{lead}-{amp}.npz",
            pose=np.array(pos),
            contacts=np.array(contact),
            **{f"view{x}_{y}": np.stack(p) for (x, y), p in points.items()},
        )
        for (x, width), seq in points.items():
            for ax in [0, 1] if lead < 0 else [lead // 2]:
                rows.append(
                    {
                        "x": x,
                        "width": width,
                        "axis": ax,
                        "lead": lead,
                        "drive": amp,
                        "contact": max(contact),
                        "travel": float(np.rad2deg(pos[-1][ax + 1] - pos[0][ax + 1])),
                        **summarize(np.stack(seq), ax, pulse),
                    }
                )
    (folder / "geometry.json").write_text(json.dumps(rows, indent=2))


def common_aperture(folder: Path, pulse: int):
    """Fix the angular boundaries at the nominal low-resolution pixel edges."""
    table = []
    for lead in (0, 1):
        with np.load(folder / f"pose-{lead}-1.0.npz") as trial:
            for width in (26, 104):
                points = trial[f"view0_{width}"]
                left, right = 18 * width // 26, 21 * width // 26
                if points[0, :, :left].any() or points[0, :, right:].any():
                    raise ValueError("Nominal mask leaks at rest")
                visible = points[51 if pulse == 50 else 1 :]
                table.append(
                    {
                        "lead": lead,
                        "width": width,
                        "left": int(visible[:, :, :left].sum((1, 2)).max()),
                        "right": int(visible[:, :, right:].sum((1, 2)).max()),
                    }
                )
    return table


if __name__ == "__main__":
    out = new_run("shutter-")
    print(out, flush=True)
    sweep(out / "long", 250)
    sweep(out / "short", 50)
    for profile, ticks in [("long", 250), ("short", 50)]:
        table = common_aperture(out / profile, ticks)
        (out / profile / "matched.json").write_text(json.dumps(table, indent=2))
        print(profile, table)
