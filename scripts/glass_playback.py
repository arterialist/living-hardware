"""Offline instrument for A7a. Read archives only after the experimental clocks stop."""
import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np

from scripts.calibrate_armature import canonical, read
from scripts.calibrate_indicator import hash_file
from scripts.glass_acquisition import Dyad
from scripts.glass_forecast import evidence
from scripts.glass_plan import EXCLUDED, JOBS, RATE, TICKS, TRIALS, queries
from scripts.glass_score import decisions, examine
from scripts.glass_study import fingerprint, lock, recover
from scripts.mirror_playback import array, placement
from src.indicator_body import check
from src.initiative_audit import bursts, equal
from src.looking_glass import Camera, EXTENT, FLOOR, GLASS, HEIGHT, WIDTH, scene
from src.visual_audit import audit
from src.visual_self import visual

STRIDE = 8


def solids(m):
    """Single copy of each local triangle mesh, with both measured kinematic trees."""
    check(not m.jnt_pos.any() and not m.qpos0.any() and (m.body_jntnum <= 1).all()
          and (m.jnt_type == mj.mjtJoint.mjJNT_HINGE).all(), "unsupported skeleton")
    nodes, shells, objects = [], {}, []
    for i in range(m.nbody):
        j = int(m.body_jntadr[i])
        nodes.append(dict(name=m.body(i).name, parent=int(m.body_parentid[i]), joint=j,
                          axis=m.jnt_axis[j].tolist() if j >= 0 else None,
                          **placement(m.body_pos[i], m.body_quat[i])))
    for i in range(m.ngeom):
        if m.geom_group[i] != 2:
            continue
        k, g = int(m.geom_dataid[i]), m.geom(i)
        check(k >= 0 and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH, "non-mesh shell")
        key = str(k)
        if key not in shells:
            v, f = m.mesh_vertadr[k], m.mesh_faceadr[k]
            vertices = m.mesh_vert[v:v+m.mesh_vertnum[k]]
            triangles = m.mesh_face[f:f+m.mesh_facenum[k]]
            check(triangles.min() >= 0 and triangles.max() < len(vertices), "mesh index")
            shells[key] = dict(v=array(vertices, "<f4"), f=array(triangles, "<u2"))
        objects.append(dict(id=i, mesh=key, body=int(m.geom_bodyid[i]),
                            motor=bool(m.geom_matid[i] == m.mat("black").id),
                            **placement(g.pos, g.quat)))
    check(m.geom(0).name == "table" and np.array_equal(m.geom_pos[0], (0, 0, FLOOR)),
          "unexpected tabletop")
    return dict(bodies=nodes, shells=shells, shapes=objects, floor=FLOOR, center=GLASS.tolist(),
                tabletop=m.geom_size[0, :2].tolist(),
                extent=EXTENT.tolist(), dt=.004, stride=STRIDE, exposure=RATE,
                width=WIDTH, height=HEIGHT, ticks=TICKS)


def rays(m, camera, z, q):
    """Validate the precise sampled image and selected two-leg path lengths in the client."""
    d = mj.MjData(m)
    checks = []
    reference = set(np.linspace(0, len(z.frames)-1, 17, dtype=int))
    # Record the first optical surface for EVERY ray in the viewer. No return is zero,
    # table is one, mesh i is i+1. Omit redundant lengths on the static background.
    labels = np.empty((len(z.frames), WIDTH*HEIGHT), np.uint8)
    lengths = []
    for k in range(len(z.frames)):
        d.qpos[:] = q[k*RATE//STRIDE]
        mj.mj_fwdPosition(m, d)
        equal(camera.expose(d), z.frames[k], "sample age")
        ids, distance, _ = camera.cast(d)
        check(ids.min() >= -1 and ids.max() < 255 and (distance[ids >= 0] > 0).all()
              and (distance[ids == -1] == -1).all(), "invalid first intersection")
        labels[k] = ids+1
        lengths.append(distance[ids > 0].astype("<f4"))
        if k not in reference:
            continue
        visible = np.flatnonzero(z.frames[k].reshape(-1) >= 128)
        check(len(visible) > 0, "no shell in reference sample")
        which = np.unique(np.r_[0, 47, WIDTH//2, (HEIGHT-1)*WIDTH, WIDTH*HEIGHT-1,
                               visible[np.linspace(0, len(visible)-1, 9, dtype=int)],
                               np.flatnonzero(ids == 0)[[0, -1]],
                               np.flatnonzero(ids < 0)[[0, -1]], 864])
        tests = [dict(pixel=int(i), glass=float(camera.depth[i]), travel=float(distance[i]),
                      hit=int(ids[i])) for i in which]
        checks.append(dict(frame=int(k), pos=d.geom_xpos.tolist(), basis=d.geom_xmat.tolist(),
                           rays=tests))
    return checks, array(labels, "|u1"), array(np.concatenate(lengths), "<f4")


def bits(a):
    return array(np.packbits(a, axis=-1, bitorder="little"), "|u1")


def brain(p, sig, z, j):
    stamps, actions, end, _ = bursts(z.action[:, j])
    impulses = np.column_stack((stamps, end, actions)).tolist()
    k, a = np.nonzero(sig.credit)
    paid = np.column_stack((k, a)).tolist()
    joins = np.column_stack(np.nonzero(sig.support)).tolist()
    return dict(impulses=impulses, paid=paid, supported=joins, cells=len(p.graph.cells),
                synapses=sum(map(len, p.graph.inputs)), forecast=bits(sig.forecast),
                missing=bits(sig.omitted), traces=bits(sig.readout),
                support=array(sig.matched.sum(2), "<u2"))


def choices(z, data, signals):
    """All acute comparisons. Show the realized image separately from a cut prediction."""
    if "standard" not in data:
        return []
    actual = {(int(r[0]), int(r[1])): index for index, r in enumerate(data["real"])}
    cuts = np.concatenate([data["interrupt"+str(j)+"_cuts"] for j in (0, 1)])
    index = {(r[0], r[1]): r.tolist() for r in cuts}
    records = []
    for n, r in enumerate(data["standard"]):
        k, j, body, _, _, a, b = map(int, r[:7])
        raw = z.frames[k].ravel()
        sig = signals[j]
        mask = sig.readout[k] & ~sig.forecast[k, 4] & (raw < 128)
        items = data["motion_standard_images"][n, :, 0]
        if a < 4:
            i = actual[k, j]
            items = data["motion_real_images"][i, :, 0]
            equal(items[a], z.frames[k+7], "real movement outcome")
        restored = ((items.reshape(5, -1) >= 128) & mask).sum(1)
        records.append(dict(frame=k, brain=j, body=body, cut=index[k, j],
                            lost=bits(mask[None, :]), before=a, after=b, real=a < 4,
                            results=array(items, "|u1"), counts=restored.tolist()))
    return records


def export(trial, case, z, data, proof):
    m, lens = scene(trial.lens), trial.lens
    cam = Camera(m, lens)
    p = [visual(s, JOBS[case]) for s in trial.phases(case)]
    sig = [audit(p[j], z.frames, z.packed[j]) for j in (0, 1)]
    grid = {k[7:]: v for k, v in data.items() if k.startswith("probes_")}
    for key, val in evidence(sig, z, grid).items():
        equal(data["observed_"+key], val, "changed comparison")
    joints = np.vstack((z.settling[-2, :12], z.physical[2*STRIDE-2:-2:2*STRIDE, :12]))
    check(joints.shape == (TICKS//STRIDE, 12), "incomplete pose series")
    ref, hit, distance = rays(m, cam, z, joints)
    check(max(abs(cam.eye-cam.virtual)) > .1, "camera behind mirror")
    obs = data["observed_exact_dot2"][:, 0, :, :, -1]
    pupil = dict(lens=asdict(lens), eye=cam.eye.tolist(), bounce=cam.virtual.tolist(),
                 axes=cam.axes.tolist(), face=cam.normal.tolist(), step=cam.pixel)
    return dict(id=trial.index, group=trial.group, seed=trial.phases(case),
                enrolled=trial.seeds, case=case,
                order=trial.order(case), cable=trial.cable, optical=pupil,
                pose=array(joints, "<f8"), verify=ref, proof=proof, hit=hit, distance=distance,
                frames=array(z.frames, "|u1"), probe=queries().tolist(),
                signed2=obs.tolist(),
                responses=bits(grid["images"][:, :4, -1].reshape(len(obs), 2, 4, -1) >= 128),
                brains=[brain(p[j], sig[j], z, j) for j in (0, 1)],
                choices=choices(z, data, sig))


def restore(folder, case, manifest):
    entry = next(x for x in manifest["trials"] if x["name"] == case)
    z = Dyad(**recover(folder/(case+"-body.npz"), entry["body"]))
    data = recover(folder/(case+"-evidence.npz"), entry["evidence"])
    proof = dict(body=entry["body"]["values"], electrical=entry["evidence"]["values"],
                 source=manifest["environment"], inventory=hash_file(folder/"inventory.json"))
    return z, data, proof


def preview(folder, output):
    """A fixed, excluded commissioning record. Never pooled into the score."""
    trial = EXCLUDED
    check(folder.name == trial.name, "use the excluded pair for commissioning")
    # The excluded commissioning tree can precede the technical repair. Bind to
    # its paired receipts and retain its distinct fingerprint in the export.
    manifest, _ = lock(folder.parent, trial, sources=read(folder/"environment.json"))
    main = {}
    for case in ("cross", "stay", "open", "synchronous"):
        z, data, proof = restore(folder, case, manifest)
        value = export(trial, case, z, data, proof)
        write_record(output, "pilot-"+case, value)
        main[case] = examine(trial, case, data)
        del data, value, z
    write_record(output, "manifest", dict(geometry=solids(scene()), pilot=True,
                 files=["pilot-"+c for c in main], studies=[main]))


def write_record(folder, key, value):
    with (folder/(key+".json")).open("x") as f:
        f.write(canonical(value))


def verified(root, analysis):
    """Every receipt and every score is required, including unsampled controls."""
    frozen = fingerprint()
    inventory = {t.name: lock(root, t, sources=frozen) for t in TRIALS}
    check(canonical({name: x[1] for name, x in inventory.items()})
          == canonical(read(analysis/"replications.json")), "changed replication record")
    groups = {}
    for trial in TRIALS:
        folder = root/trial.name
        scores = {}
        for item in inventory[trial.name][0]["trials"]:
            name = item["name"]
            with np.load(folder/item["evidence"]["file"], allow_pickle=False) as data:
                scores[name] = examine(trial, name, data)
        check(canonical(scores) == canonical(read(analysis/(trial.name+".json"))),
              "changed trial summary")
        groups.setdefault(trial.group, []).append(scores)
    check(len(groups["anchors"]) == 5, "missing historical anchors")
    blocks = [decisions(groups[k]) for k in ("fresh1", "fresh2")]
    admitted = {k: all(b["passed"][k] for b in blocks) for k in blocks[0]["passed"]}
    primary = dict(blocks=blocks, admitted=admitted)
    check(canonical(primary) == canonical(read(analysis/"primary.json")), "score drift")
    check(fingerprint() == frozen, "source changed during verification")
    matrix = []
    for unit in groups["fresh1"]+groups["fresh2"]:
        matrix.append([[person["late"]["A4"] for person in period]
                       for period in unit["cross"]["periods"]])
    return inventory, primary, matrix


def registered(root, analysis, output):
    """All 32 fresh pairs in registration order plus every control for the first pair."""
    inventory, primary, matrix = verified(root, analysis)
    records = []
    output.mkdir()
    for trial in TRIALS[:32]:
        folder = root/trial.name
        for case in JOBS if trial.index == 0 else ("cross",):
            key = f"{trial.index+1:02d}-{case}"
            z, data, proof = restore(folder, case, inventory[trial.name][0])
            proof["summary"] = hash_file(analysis/(trial.name+".json"))
            value = export(trial, case, z, data, proof)
            write_record(output, key, value)
            records.append(key)
            print(key, hash_file(output/(key+".json")), flush=True)
            del z, data, value
    write_record(output, "manifest", dict(geometry=solids(scene()), pilot=False,
                 files=records, studies=primary, matrix=matrix,
                 summary=hash_file(analysis/"primary.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    refs = parser.add_mutually_exclusive_group(required=True)
    refs.add_argument("--pilot", action="store_true")
    refs.add_argument("--analysis", type=Path)
    args = parser.parse_args()
    if args.pilot:
        args.output.mkdir()
        preview(args.root/EXCLUDED.name, args.output)
    else:
        registered(args.root, args.analysis, args.output)
