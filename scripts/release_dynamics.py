"""Numerical replay of prescribed moments. No agent or device interface."""
from copy import copy
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from scripts.armature_trace import identifier, snapshot
from scripts.calibrate_armature import first, levels
from src.contingency_body import HOME
from src.indicator_body import (
    CLEARANCE, COIL, CONTACTS, CONTACT_FIELDS, DRIVES, DT, FIELDS, FORCE, Instrument,
    GAIN, POINT, SENSOR, SLIDERS, SPEED, TIP, check, instrument_xml, mechanics,
)

SIZES = (0, -250, 250)  # micrometres
FACTORS = (1, 2, 4, 8)
DIAGONAL = (5, 6, 9, 10)
MOMENTS = 29+np.array(DRIVES)
CONTROL = np.array([1, 2, 4, 5])
N = 600


def cases(extra=False):
    yield from (f"single-{i}-180" for i in range(4))
    yield from (f"mix-{mask}" for mask in DIAGONAL)
    if not extra:
        yield from (f"single-{i}-120" for i in range(4))
        yield from (f"spaced-{i}" for i in range(4))
        yield from (f"turn-{i}-{j}" for i in range(4) for j in range(4) if i != j)


def design():
    for shift in SIZES:
        for factor in (FACTORS if not shift else (8,)):
            for name in cases(bool(shift)):
                yield shift, factor, name


def xml(setup, shift):
    check(shift in SIZES, "unassigned width")
    if shift == 0:
        return instrument_xml(setup)
    root = ET.fromstring(instrument_xml(setup))
    for name in SLIDERS:
        geom = root.find(f"./worldbody/body[@name='{name}']/geom[@name='{name}']")
        geom.set("size", f".003 {.017+shift/1e6:.9f} {.012+shift/1e6:.9f}")
    return ET.tostring(root, encoding="unicode")


def rig(setup, shift, factor):
    check(factor in FACTORS and (not shift or factor == 8), "unassigned substeps")
    original = mechanics(setup)
    model = mj.MjModel.from_xml_string(xml(setup, shift))
    for key in ("jnt_type", "jnt_axis", "jnt_range", "jnt_stiffness", "jnt_qposadr",
                "jnt_dofadr", "actuator_trnid", "actuator_gainprm", "actuator_biasprm",
                "dof_armature", "dof_damping", "body_mass", "body_pos", "geom_pos",
                "geom_quat", "geom_friction", "geom_solref", "geom_solimp", "geom_type",
                "sensor_adr", "sensor_type", "sensor_objid"):
        check(np.array_equal(getattr(original, key), getattr(model, key)), key+" drift")
    sizes = original.geom_size.copy()
    for name in SLIDERS:
        i = model.geom(name).id
        check(original.geom(name).id == i and model.joint(name).type[0] == mj.mjtJoint.mjJNT_SLIDE,
              "key address")
        sizes[i, 1:] += shift/1e6
    check(np.max(abs(sizes-model.geom_size)) < 1e-15 and model.na == 0
          and model.opt.disableflags == original.opt.disableflags, "changed preparation")
    # Start all trials at the same 2 ms settled state, then change only the integrator step.
    body = Instrument(model)
    model.opt.timestep = DT/factor
    return body


def geometry(center, origin, rotation, half, radius):
    """Independent sphere/box contact from pre-step world poses."""
    relative = np.einsum("nji,nj->ni", rotation, center-origin)
    excess = np.abs(relative) > half
    nearest = origin+np.einsum("nij,nj->ni", rotation, np.clip(relative, -half, half))
    direction = nearest-center
    norm = np.linalg.norm(direction, axis=1)
    check((norm > 0).all() and excess.any(1).all(), "center inside box")
    normal = direction/norm[:, None]
    return norm-radius, (nearest+center+radius*normal)/2, normal, excess


def simulate(body, reference, factor):
    """Each nominal drive and causal coil latch lasts exactly 2 ms."""
    m, d = body.model, copy(body.data)
    begin = snapshot(body)
    check(factor in FACTORS and m.opt.timestep*factor == DT, "unassigned step")
    x = reference["samples"]
    check(x.shape[0] == N and np.isfinite(x).all()
          and np.array_equal(d.qpos, reference["start"][1:15])
          and np.array_equal(d.qvel, reference["velocity"])
          and np.array_equal(d.sensordata, reference["before"])
          and np.array_equal(d.ctrl[CONTROL], HOME[CONTROL])
          and d.time == reference["start"][0] and not d.ncon
          and not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
          and not np.any(reference["activation"]) and not reference["before"][6:].any(),
          "initial conditions")
    sample = np.empty((N*factor, len(FIELDS)))
    poses, contacts = [], []
    applied = np.empty((N*factor, 4))
    constraint = np.empty((N*factor, 4))
    work = np.empty(6)
    latch = d.sensordata[6:10].copy()
    for t, moment in enumerate(x[:, MOMENTS]):
        d.ctrl[list(DRIVES)] = moment
        d.ctrl[6:] = latch
        for j in range(t*factor, (t+1)*factor):
            mj.mj_step(m, d)
            row = sample[j]
            row[SENSOR] = d.sensordata
            row[SPEED] = d.qvel
            row[FORCE] = d.actuator_force
            row[COIL] = d.ctrl[6:]
            row[POINT] = d.geom_xpos[body.tip]
            row[CONTACTS] = d.ncon
            row[CLEARANCE] = (d.geom_xpos[body.mobile, 2]-body.radii).min()+.004
            constraint[j] = d.qfrc_constraint[6:10]
            applied[j] = d.qfrc_actuator[10:14]
            for k in range(d.ncon):
                c = d.contact[k]
                mj.mj_contactForce(m, d, k, work)
                normal = c.frame.reshape(3, 3)
                f = normal.T@work[:3]
                contacts.append((j, *c.geom, work[0], *f, c.dist, *c.pos))
                a, b = c.geom
                key = b if a == body.tip else a
                poses.append((*d.geom_xpos[key], *d.geom_xmat[key], *normal[0]))
        latch[:] = sample[t*factor, 6:10]
    after = copy(body)
    after.data = d
    return dict(start=begin, end=snapshot(after), applied=applied,
                samples=sample, contacts=np.asarray(contacts).reshape(-1, len(CONTACT_FIELDS)),
                geometry=np.asarray(poses).reshape(-1, 15), constraint=constraint,
                final=d.qpos.copy(), warning=d.warning.number.copy())

def first_index(ticks):
    return int(ticks[0]) if len(ticks) else None


def exposure(mask, dt):
    return dict(first=first(mask), last=first_index(np.flatnonzero(mask)[::-1]),
                duration=float(mask.sum()*dt),
                rises=int((mask & ~np.r_[False, mask[:-1]]).sum()))


def contact_checks(body, data):
    """Test contact pairs, normal and signed axial load independently."""
    m = body.model
    x, c, g = (data[k] for k in ("samples", "contacts", "geometry"))
    indices = c[:, :3]
    check(indices.shape == (len(c), 3) and np.isfinite(indices).all()
          and (indices == np.floor(indices)).all() and (indices >= 0).all()
          and (indices[:, 0] < len(x)).all() and (indices[:, 1:] < len(m.geom_size)).all(),
          "invalid contact address")
    tick = c[:, 0].astype(int)
    check(np.array_equal(np.bincount(tick, minlength=len(x)), x[:, CONTACTS]), "multiplicity")
    load = np.bincount(tick, weights=c[:, 3], minlength=len(x))
    error = float(abs(load-x[:, 14]).max())
    check(error <= 1e-10 and (c[:, 3] >= 0).all(), "gauge disagreement")
    forward = c[:, 1] == body.tip
    keys = np.where(forward, c[:, 2], c[:, 1]).astype(int)
    check((forward | (c[:, 2] == body.tip)).all() and np.isin(keys, body.keys).all(),
          "unexpected collision partner")
    dist, point, normal, excess = geometry(x[tick, POINT], g[:, :3], g[:, 3:12].reshape(-1, 3, 3),
                                            m.geom_size[keys], TIP)
    sign = np.where(forward, 1., -1.)
    key = np.array([body.keys.index(k) for k in keys], dtype=int)
    spatial = np.r_[dist-c[:, 7], (point-c[:, 8:11]).ravel()]
    max_geom = float(abs(spatial).max(initial=0.))
    norm_error = float(abs(normal-sign[:, None]*g[:, 12:]).max(initial=0.))
    projected = np.einsum("ij,ij->i", c[:, 4:7], g[:, 12:])
    force_error = float(abs(projected-c[:, 3]).max(initial=0.))
    check(max(max_geom, norm_error, force_error) <= 1e-9, "reconstructed contact")
    axial = sign*np.einsum("ij,ij->i", c[:, 4:7], m.jnt_axis[key+6])
    contribution = np.zeros_like(data["constraint"])
    np.add.at(contribution, (tick, key), axial)
    within = (x[:, 6:10] > m.jnt_range[6:10, 0]) & (x[:, 6:10] < m.jnt_range[6:10, 1])
    difference = abs(data["constraint"]-contribution)
    err = float(difference[within].max(initial=0.))
    check(err <= 1e-9, "projected force")
    at = int(load.argmax())
    primary = {}
    local = np.einsum("nji,nj->ni", g[:, 3:12].reshape(-1, 3, 3), x[tick, POINT]-g[:, :3])
    if load[at] > 0:
        indices = np.flatnonzero(tick == at)
        i = indices[c[indices, 3].argmax()]
        primary = dict(tick=at, peak_ties=int((load == load[at]).sum()),
                       pair_ties=int((c[indices, 3] == c[i, 3]).sum()),
                       key=int(key[i]), normal=float(c[i, 3]), axial=float(axial[i]),
                       kind=("inside", "face", "edge", "corner")[int(excess[i].sum())],
                       axes=(np.sign(local[i])*excess[i]).astype(int).tolist(),
                       edges=(abs(local[i])-m.geom_size[keys[i]]).tolist(),
                       witness=c[indices].tolist())
    by_key = np.zeros_like(contribution)
    np.add.at(by_key, (tick, key), c[:, 3])
    times = [dict(contact=first_index(tick[key == i]), positive=first(f > 0.),
                  loaded=first(f > .15)) for i, f in enumerate(by_key.T)]
    return dict(peak=primary, normal_error=error, geometry_error=max_geom,
                normal_unit_error=norm_error, force_error=force_error, times=times,
                largest_pair=float(c[:, 3].max(initial=0.)),
                inside_stop_residual=float(difference[~within].max(initial=0.)),
                axial_error=err, tested_axes=int(within.sum()),
                contacts=len(c), partners=np.unique(key).tolist(),
                multiple=int((x[:, CONTACTS] > 1).sum()),
                normal_impulse=(np.bincount(key, weights=c[:, 3], minlength=4)*m.opt.timestep).tolist(),
                axial_impulse=(contribution.sum(0)*m.opt.timestep).tolist())


def inspect(body, reference, factor, name, data):
    m = body.model
    x = data["samples"]
    dt = m.opt.timestep
    for v in data.values():
        check(np.isfinite(v).all(), "invalid trace")
    check(not data["warning"].any() and x.shape == (N*factor, len(FIELDS)), "step warning")
    start, end_state = data["start"], data["end"]
    check(np.array_equal(start, snapshot(body))
          and np.array_equal(start[1:15], x[0, :14])
          and np.array_equal(start[15:29], reference["velocity"])
          and np.array_equal(start[-15:], reference["before"])
          and np.array_equal(end_state[1:15], data["final"])
          and np.array_equal(end_state[15:29], x[-1, SPEED])
          and np.array_equal(end_state[-15:], x[-1, SENSOR])
          and abs(end_state[0]-start[0]-DT*N) < 1e-10, "history boundaries")
    if factor == 1:
        for field in ("contacts", "final", "warning"):
            check(np.array_equal(data[field], reference[field]), "C3 replication "+field)
        check(np.array_equal(x, reference["samples"][:, :len(FIELDS)]), "C3 replication dynamics")
    expected = reference["samples"][:, MOMENTS]
    repeated = np.repeat(expected, factor, axis=0)
    check(np.array_equal(x[:, MOMENTS], repeated), "moment not held")
    integ = dt*x[:, MOMENTS].sum(0)
    check(np.max(abs(integ-DT*expected.sum(0))) <= 1e-12, "impulse changed")
    absolute = dt*abs(x[:, MOMENTS]).sum(0)
    check(np.max(abs(absolute-DT*abs(expected).sum(0))) <= 1e-12, "unsigned impulse")
    coils = np.vstack([reference["before"][6:10], x[::factor, 6:10][:-1]])
    check(np.array_equal(x[:, COIL], np.repeat(coils, factor, axis=0)) and
          np.array_equal(x[:, 35:39], x[:, COIL])
          and np.array_equal(data["applied"], GAIN*x[:, COIL]), "latch delay or clipping")
    q = np.vstack([x[:, :14], data["final"]])
    errors = np.abs(q[1:]-q[:-1]-dt*x[:, SPEED])
    check(errors.max() <= 1e-12, "integration order")
    out = (q < m.jnt_range[:, 0]) | (q > m.jnt_range[:, 1])
    original = reference["samples"]
    level = levels(x[::factor, SENSOR])
    at = 359 if name.startswith("turn") else 179
    end = {k: np.flatnonzero(a[at]).tolist() for k, a in level.items()}
    f = x[:, 14]
    mechanical = contact_checks(body, data)
    key_values = q[:, 6:10]
    low_key = int(key_values.argmin() % 4)
    support = 29+CONTROL
    initial = np.vstack([reference["velocity"], x[:-1, SPEED]])
    bias = m.actuator_biasprm[CONTROL]
    desired = HOME[CONTROL]*m.actuator_gainprm[CONTROL, 0] + (
        bias[:, 0]+bias[:, 1]*q[:-1, CONTROL]+bias[:, 2]*initial[:, CONTROL])
    effort = np.clip(desired, *m.actuator_forcerange[CONTROL].T)
    check(np.abs(x[:, support]-effort).max() <= 1e-12, "support dynamics")
    instants = dict(first_load=first(f > .15), first5=first(f > 5.), first10=first(f > 10.),
                    peak=mechanical["peak"].get("tick"), first_stop=first((key_values < -.001).any(1)))
    counted = first(level["touch"][:, 0])
    instants["counted_load"] = None if counted is None else factor*counted
    seconds = {k: j*dt if j is not None else None for k, j in instants.items()}
    offsets = {k: (j-180*factor)*dt if j is not None else None
               for k, j in instants.items()} if name.startswith("mix") else {}
    return dict(**mechanical, digest=identifier(data), end=end,
                seconds=seconds, relative_s=offsets, motion_error=float(errors.max()),
                fields=[[k, identifier({k: v})] for k, v in sorted(data.items())],
                witness=dict(indices=[0, at*factor, len(x)-1],
                             samples=x[[0, at*factor, -1]].tolist(),
                             final=data["final"].tolist()),
                motor_absolute=absolute.tolist(), support_clipped=int((desired != effort).sum()),
                at_low=low_key, overstop=float(max(-.001-key_values.min(), 0.)),
                impulse_release=float(f[180*factor:].sum()*dt),
                sensor_first=counted,
                crossings=dict(five=exposure(f > 5., dt), ten=exposure(f > 10., dt),
                               below=exposure((key_values[:-1] < -.001).any(1), dt)),
                fine_dial=np.flatnonzero(levels(x[:, SENSOR])["dial"].any(0)).tolist(),
                steps=len(x), resolution=dt, moments=integ.tolist(),
                five=first(f > 5.), ten=first(f > 10.), load=first(f > .15),
                load_on=int((f > .15).sum()), peak_N=float(f.max()),
                above5_before180=int((f[:factor*180] > 5.).sum()),
                impulse=float(f.sum()*dt), key_low=float(q[:, 6:10].min()),
                key_high=float(q[:, 6:10].max()), key_limit=int(out[:, 6:10].sum()),
                arm_limit=int(out[:, :6].sum()), dial_limit=int(out[:, 10:].sum()),
                clearance=float(x[:, CLEARANCE].min()),
                peak_actuator=float(abs(x[:, 29:35]).max()),
                peak_angle=x[:, 10:14].max(0).tolist(),
                any_dial=np.flatnonzero(level["dial"].any(0)).tolist(),
                peak_change=np.max(abs(x[::factor, :15]-original[:, :15]), axis=0).tolist())
