"""01f. Test past and future cross-drive effects near a stationary surface."""

import argparse
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .. import new_run
from .bench import ASSET, COUNT, SEEDS, SUBSTEPS, fork, plant
from .coupling import DESIGNS
from .matched import SPEC, state
from .opportunity import STARTS, STEPS, sha

SIDES = ("clear", "+x", "-x", "+y", "-y")
GAP = 0.0005
HALF = 0.02
AFTER = 16
CHANNELS = [
    "q*6",
    "dq*6",
    "force*6",
    "ctrl*6",
    "contacts",
    "limit",
    "clipped",
    "normal_N",
    "partner_bits",
    "other_contact",
]
TICK_WINDOW = 10


def apparatus(base: mj.MjModel) -> mj.MjModel:
    tree = ET.parse(ASSET)
    tree.find("compiler").set("meshdir", str(ASSET.parent / "assets"))
    world = tree.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="bench",
        type="plane",
        pos="0 0 -.004",
        size=".8 .8 .05",
        rgba=".76 .77 .74 1",
    )
    stand = ET.SubElement(world, "body", mocap="true", name="surface", pos="2 0 .5")
    ET.SubElement(stand, "geom", type="box", size=f"{HALF} .7 .7", name="panel")
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    if m.nbody != base.nbody + 1 or m.nmocap != 1 or m.geom("panel").id != base.ngeom:
        raise ValueError("unexpected surface layout")
    for field in (
        "jnt_range",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
    ):
        np.testing.assert_array_equal(getattr(m, field), getattr(base, field))
    for field in (
        "geom_pos",
        "geom_quat",
        "geom_size",
        "body_mass",
        "body_pos",
        "body_inertia",
    ):
        np.testing.assert_array_equal(getattr(m, field)[:-1], getattr(base, field))
    return m


def restore(base, m, values):
    source = mj.MjData(base)
    mj.mj_setState(base, source, values, SPEC)
    np.testing.assert_array_equal(state(source), values)
    dest = mj.MjData(m)
    # Only mocap and applied-body-force sizes change when the wall is added.
    flags = int(SPEC) & ~int(
        mj.mjtState.mjSTATE_MOCAP_POS
        | mj.mjtState.mjSTATE_MOCAP_QUAT
        | mj.mjtState.mjSTATE_XFRC_APPLIED
    )
    x = np.empty(mj.mj_stateSize(base, flags))
    mj.mj_getState(base, source, x, flags)
    mj.mj_setState(m, dest, x, flags)
    dest.xfrc_applied[:-1] = source.xfrc_applied
    check = np.empty_like(x)
    mj.mj_getState(m, dest, check, flags)
    np.testing.assert_array_equal(check, x)
    np.testing.assert_array_equal(dest.xfrc_applied[:-1], source.xfrc_applied)
    return dest


def supports(d: mj.MjData) -> tuple[np.ndarray, np.ndarray]:
    temp = fork(d)
    m = d.model
    mj.mj_forward(m, temp)
    low, high = [], []
    for g in np.flatnonzero(m.geom_group == 3):
        rotation = temp.geom_xmat[g].reshape(3, 3)
        center = temp.geom_xpos[g]
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            idx = m.geom_dataid[g]
            i = m.mesh_vertadr[idx]
            vertices = m.mesh_vert[i : i + m.mesh_vertnum[idx]] @ rotation.T
            low.append(center + vertices.min(0))
            high.append(center + vertices.max(0))
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            extent = abs(rotation) @ m.geom_size[g]
            low.append(center - extent)
            high.append(center + extent)
        else:
            raise ValueError("unexpected arm collision primitive")
    return np.min(low, 0), np.max(high, 0)


def placements(d: mj.MjData):
    lo, hi = supports(d)
    if np.any(lo < [-0.7, -0.7, -0.2]) or np.any(hi > [0.7, 0.7, 1.2]):
        raise ValueError("arm extends beyond panel")
    yield fork(d)
    for axis in (0, 1):
        for sign in (1, -1):
            copy = fork(d)
            copy.mocap_pos[0] = [0.0, 0.0, 0.5]
            copy.mocap_pos[0, axis] = (hi[axis] if sign > 0 else lo[axis]) + sign * (
                HALF + GAP
            )
            if axis == 1:
                copy.mocap_quat[0] = np.array([1, 0, 0, 1]) / np.sqrt(2.0)
            check = fork(copy)
            m = d.model
            mj.mj_forward(m, check)
            wall = m.geom("panel").id
            distance = min(
                mj.mj_geomDistance(m, check, int(g), wall, 0.01, None)
                for g in np.flatnonzero(m.geom_group == 3)
            )
            if abs(distance - GAP) > 1e-5 or wall in check.contact.geom:
                raise ValueError(f"initial wall clearance {distance}")
            yield copy


def trajectory(initial: mj.MjData, sequence: np.ndarray):
    d = fork(initial)
    m = d.model
    wall = m.geom("panel").id
    lo, hi = m.actuator_ctrlrange.T
    trace = np.empty((len(sequence), SUBSTEPS, 30))
    wrench = np.empty(6)
    for i, command in enumerate(sequence):
        target = d.ctrl + command * COUNT
        d.ctrl[:] = np.clip(target, lo, hi)
        clip = (target != d.ctrl).any()
        for j in range(SUBSTEPS):
            mj.mj_step(m, d)
            normal, body, other = 0.0, 0, 0
            for idx in range(d.ncon):
                contact = d.contact[idx]
                u, v = contact.geom
                if wall in (u, v):
                    mj.mj_contactForce(m, d, idx, wrench)
                    normal += wrench[0]
                    body |= 1 << int(m.geom_bodyid[v if u == wall else u])
                else:
                    other += 1
            limit = (d.qpos < m.jnt_range[:, 0]) | (d.qpos > m.jnt_range[:, 1])
            trace[i, j] = (
                *d.qpos,
                *d.qvel,
                *d.actuator_force,
                *d.ctrl,
                d.ncon,
                limit.any(),
                clip,
                normal,
                body,
                other,
            )
    return trace.reshape(-1, 30)


def matched_paths(origin: mj.MjData, actions: np.ndarray) -> np.ndarray:
    sequence = np.pad(actions, ((0, AFTER), (0, 0)))
    masks = np.vstack([np.ones(6, int), np.eye(6, dtype=int), np.zeros(6, int)])
    paths = np.stack([trajectory(origin, sequence * mask) for mask in masks])
    actual = paths[0, :, 18:24]
    applied = np.diagonal(paths[1:7, :, 18:24], axis1=0, axis2=2)
    np.testing.assert_array_equal(actual, applied)
    np.testing.assert_array_equal(
        paths[-1, :, 18:24], np.broadcast_to(origin.ctrl, actual.shape)
    )
    if not np.isfinite(paths).all():
        raise ValueError("nonfinite observation")
    return paths


def agreement(x, y):
    return (abs(x) > 2) & (abs(y) >= 3) & (x * y > 0)


def sustained(x, mask):
    return (
        mask[..., 1:, :] & mask[..., :-1, :] & (x[..., 1:, :] * x[..., :-1, :] > 0)
    ).any(-2)


def score(paths: np.ndarray) -> dict:
    # side, branch (full, six isolated, hold), substep, channel
    joints = paths[:, :, 1::2, :6] / COUNT

    def difference(q):
        return q[:, 0] - np.diagonal(q[:, 1:7], axis1=1, axis2=3)

    d = difference(joints)
    m = difference(np.rint(joints))
    y = d[1:] - d[0]
    z = m[1:] - m[0]
    good = agreement(d[1:], m[1:]) & agreement(y, z) & (y * d[1:] > 0)
    times = paths[:, :, : STEPS * SUBSTEPS, 27]
    peaks = (
        np.lib.stride_tricks.sliding_window_view(times, TICK_WINDOW, axis=-1)
        .mean(-1)
        .max(-1)
    )
    if np.any(paths[0, :, :, 27:29]):
        raise ValueError("wall in clear replay")
    flags = np.stack(
        [
            (abs(paths[..., 12:18]) >= 3.5 - 1e-9).any(-1),
            paths[..., 25] > 0,
            paths[..., 26] > 0,
            paths[..., 29] > 0,
        ],
        axis=-1,
    ).any(-2)
    clean = ~(flags[1:].any((1, 2)) | flags[0].any())
    result = {
        "clean": clean.tolist(),
        "flags": flags.tolist(),
        "load": (peaks[1:, 0] > 0.15).tolist(),
        "quiet_load": (peaks[1:, -1] > 0.15).tolist(),
        "peak": peaks[1:, 0].tolist(),
        "partners": np.bitwise_or.reduce(
            paths[1:, 0, : STEPS * SUBSTEPS, 28].astype(int), axis=-1
        ).tolist(),
    }
    for name, span in (("during", slice(None, STEPS)), ("after", slice(STEPS, None))):
        valid = sustained(d[1:, span], good[:, span])
        air = sustained(d[0, span], agreement(d[0, span], m[0, span]))
        result[name] = valid.tolist()
        result[name + "_air"] = air.tolist()
    return result


def run(source: Path):
    root = new_run("contact-")
    print(root, flush=True)
    base = plant()
    panel = apparatus(base)
    files = [
        Path(__file__),
        Path(__file__).with_name("CONTACT.md"),
        Path(__file__).with_name("bench.py"),
        Path(__file__).with_name("opportunity.py"),
        Path(__file__).with_name("coupling.py"),
        ASSET,
    ]
    for f in files[:-1]:
        shutil.copy(f, root)
    meta = {
        "numpy": np.__version__,
        "mujoco": mj.__version__,
        "sides": SIDES,
        "gap_m": GAP,
        "axes": [
            "start pair",
            "early or late",
            "placement",
            "branch",
            "2 ms substep",
            "channel",
        ],
        "branches": [
            "full",
            "only 0",
            "only 1",
            "only 2",
            "only 3",
            "only 4",
            "only 5",
            "hold",
        ],
        "channels": CHANNELS,
        "flags": ["torque", "joint_limit", "clip", "other_contact"],
        "bodies": [panel.body(i).name for i in range(panel.nbody)],
        "files": {f.name: sha(f) for f in files},
        "inputs": {},
        "optics": source.name,
        "source_manifest": sha(source / "manifest.json"),
    }
    rows = []
    for seed in SEEDS:
        for edition in (0, 1):
            for design, condition in DESIGNS:
                name = f"{design}-{seed}-{edition}-{condition}.npz"
                f = source / name
                meta["inputs"][name] = sha(f)
                with np.load(f) as archive:
                    actions = archive["actions"]
                    states = archive["visited_states"]
                    measured = archive["visited_paths"]
                    np.testing.assert_array_equal(STARTS, archive["starts"])
                traces, origins = [], []
                for i, k in np.ndindex(STARTS.shape):
                    d = restore(base, panel, states[i, k])
                    copies = list(placements(d))
                    origins.append(np.stack([state(x) for x in copies]))
                    paths = np.stack([matched_paths(x, actions[i, k]) for x in copies])
                    for branch, prior in ((0, k), (-1, -1)):
                        np.testing.assert_array_equal(
                            paths[0, branch, : STEPS * SUBSTEPS, :27],
                            measured[i, k, prior],
                        )
                    traces.append(paths)
                    rows.append(
                        {
                            "seed": seed,
                            "edition": edition,
                            "design": design,
                            "condition": condition,
                            "start": int(STARTS[i, k]),
                            **score(paths),
                        }
                    )
                np.savez_compressed(
                    root / name,
                    paths=np.stack(traces).reshape(*STARTS.shape, *traces[0].shape),
                    starts=STARTS,
                    actions=actions,
                    states=np.stack(origins).reshape(*STARTS.shape, *origins[0].shape),
                )
                print(seed, edition, design, condition, flush=True)
        (root / "manifest.json").write_text(json.dumps(meta, indent=2))
        (root / f"scores-{seed}.json").write_text(
            json.dumps([r for r in rows if r["seed"] == seed], allow_nan=False)
        )
    (root / "scores.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="01d")
    run(parser.parse_args().source)
