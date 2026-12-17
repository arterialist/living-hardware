"""A shared plane mirror and camera for two independent SO-ARM100s in MuJoCo.

This module has no PAULA dependency. Only Camera.expose() crosses the optical
boundary. Angles, ray normals, object identities and distances are unavailable
to the subject.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .contingency_body import HOME
from .indicator_body import ARM, ASSET, check
from .mirror_body import DT, SUBSTEPS, TAU, leads

ACTIVE = (0, 1)
SPACING = .23
FLOOR = -.006
GLASS = np.array([0., -.675, .207])
EXTENT = np.array([.43, .198])
WIDTH, HEIGHT = 48, 28
SETTLE = 1000


@dataclass(frozen=True)
class Lens:
    """Metres and degrees. Camera looks outward along −y toward the mirror."""
    lateral: float = 0.
    height: float = .207
    depth: float = -.43
    pan: float = 0.
    elevation: float = 6.
    mirror: float = 0.
    horizontal: float = 79.


def _fmt(x):
    return " ".join(str(float(z)) for z in x)


def _axes(lens):
    roll = np.deg2rad(lens.mirror)
    n = np.array([np.sin(roll), np.cos(roll), 0.])
    up = np.array([0., 0., 1.])
    return n, np.stack([np.cross(n, up), up])


def xml(lens):
    """Two copies of the unmarked meshes. Only the two active joints get coils."""
    root = ET.parse(ASSET).getroot()
    root.find("compiler").set("meshdir", str(ASSET.parent/"assets"))
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    base = world.find("body")
    world.remove(base)
    root.remove(root.find("actuator"))
    coils = ET.SubElement(root, "actuator")
    group = root.find("contact")
    group.clear()
    ET.SubElement(world, "geom", name="table", type="plane", size="1 1 .03",
                  pos=f"0 0 {FLOOR}", rgba=".13 .13 .13 1", group="1")
    # Render the front of a 4 mm mirror at GLASS. Its volume extends behind it.
    n, _ = _axes(lens)
    ET.SubElement(world, "geom", name="mirror", type="box", group="4",
                  size=_fmt([EXTENT[0], .002, EXTENT[1]]), pos=_fmt(GLASS-.002*n),
                  euler=_fmt([0, 0, -np.deg2rad(lens.mirror)]), rgba=".55 .58 .59 1")
    for side in range(2):
        label = f"arm{side}_"
        body = deepcopy(base)
        world.append(body)
        body.set("pos", _fmt([(2*side-1)*SPACING, 0, 0]))
        for obj in body.iter():
            if "name" in obj.attrib:
                obj.set("name", label+obj.get("name"))
        ET.SubElement(group, "exclude", body1=label+"Base", body2=label+"Rotation_Pitch")
        for i, part in enumerate(ARM):
            name = label+part
            joint = body.find(f".//joint[@name='{name}']")
            if i in ACTIVE:
                # Fixed spring preload offsets shoulder gravity near the neutral position.
                rest = HOME[i]-(.42/3 if i == 1 else 0.)
                joint.attrib.update(stiffness="3", damping="1.16", springref=str(rest))
                ET.SubElement(coils, "general", name=name, joint=name,
                              ctrllimited="true", ctrlrange="-1 1", forcelimited="true",
                              forcerange="-1 1", dyntype="filterexact", dynprm=str(TAU),
                              actearly="false", gaintype="fixed", gainprm="1", biastype="none")
            else:
                joint.attrib.update(stiffness="50", damping="4.6", springref=str(HOME[i]))
    return ET.tostring(root, encoding="unicode")


def scene(lens=Lens()):
    m = mj.MjModel.from_xml_string(xml(lens))
    check(m.nq == m.nv == 12 and m.nu == m.na == 4 and
          m.nsensordata == 0 and m.opt.timestep == DT and
          m.opt.integrator == mj.mjtIntegrator.mjINT_EULER and
          np.array_equal(m.actuator_trnid[:, 0], [0, 1, 6, 7]) and
          (m.actuator_dyntype == mj.mjtDyn.mjDYN_FILTEREXACT).all() and
          (m.actuator_dynprm[:, 0] == TAU).all() and not m.actuator_actearly.any() and
          (m.actuator_forcerange == [-1., 1.]).all() and
          (m.actuator_ctrlrange == [-1., 1.]).all(), "bad arms")
    return m


class Pair:
    """A mechanical boundary. Each spike row has its own fixed set of four leads."""
    def __init__(self, m, cable):
        self.model = m
        self.data = d = mj.MjData(m)
        self.coils = np.stack([leads(c) for c in cable])
        check(self.coils.shape == (2, 4, 2), "two independent assignments required")
        d.qpos[:] = np.tile(HOME, 2)
        self.settling = np.empty((SETTLE, 25))
        for row in self.settling:
            mj.mj_step(m, d)
            row[:12], row[12:24], row[-1] = d.qpos, d.qvel, d.ncon
        check(not self.settling[:, -1].any() and not d.act.any() and
              np.isfinite(self.settling).all() and np.max(abs(d.qvel)) < .005, "unsettled")

    def fork(self):
        b = copy(self)
        b.data = copy(self.data)
        return b

    def step(self, pulses):
        check(pulses.shape == (2, 4) and ((pulses == 0) | (pulses == 1)).all()
              and (pulses.sum(1) <= 1).all(), "bad muscle input")
        self.data.ctrl[:] = (pulses[:, :, None]*self.coils).sum(1).ravel()
        mj.mj_step(self.model, self.data, nstep=SUBSTEPS)


def _rays(m, d, origin, direction, groups):
    count = len(direction)
    index = np.empty(count, np.int32)
    distance = np.empty(count)
    normal = np.zeros_like(direction)
    mj.mj_multiRay(m, d, origin, direction.ravel(), groups, True, -1, index,
                   distance, normal.ravel(), count, 6.)
    return index, distance, normal


PRIMARY = np.array([0, 1, 1, 0, 1, 0], np.uint8)
REFLECTED = np.array([0, 1, 1, 0, 0, 0], np.uint8)
LIGHT = np.array([-.4, -.7, .6])
LIGHT /= np.linalg.norm(LIGHT)


class Camera:
    """Pinhole with square photosites and a single specular bounce.

    Intersect the actual mirror and check the first leg. Reflect both the
    pinhole and each direction. Virtual rays then follow precisely the
    reflected path beyond the verified surface point.
    """
    def __init__(self, m, lens=Lens(), width=WIDTH, height=HEIGHT):
        self.model, self.size = m, (height, width)
        self.normal, span = _axes(lens)
        self.id = m.geom("mirror").id
        n = self.normal
        self.eye = np.array([lens.lateral, lens.depth, lens.height])
        az, el = np.deg2rad([lens.pan, lens.elevation])
        axis = np.array([np.sin(az)*np.cos(el), -np.cos(az)*np.cos(el), np.sin(el)])
        right = np.cross(axis, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, axis)
        self.axes = np.stack([axis, right, up])
        r, c = np.mgrid[:height, :width].reshape(2, -1, 1)
        self.pixel = 2*np.tan(np.deg2rad(lens.horizontal)/2)/width
        rays = axis+self.pixel*((c+.5-width/2)*right+(height/2-r-.5)*up)
        self.rays = rays/np.linalg.norm(rays, axis=1, keepdims=True)
        self.depth = (GLASS-self.eye)@n/(self.rays@n)
        self.surface = self.eye+self.rays*self.depth[:, None]
        self.virtual = self.eye-2*((self.eye-GLASS)@n)*n
        self.reflection = self.rays-2*(self.rays@n)[:, None]*n
        check(np.isfinite(self.depth).all() and self.depth.min() > 0 and
              (abs((self.surface-GLASS)@span.T) < EXTENT).all() and
              np.max(abs(self.virtual+self.depth[:, None]*self.reflection-self.surface)) < 1.e-12,
              "aperture outside mirror")
        # Neutral studio illumination, shell and motor albedo from the original materials.
        self.diffuse = m.geom_rgba[:, :3].mean(1, dtype=float)
        material = m.geom_matid >= 0
        self.diffuse[material] = m.mat_rgba[m.geom_matid[material], :3].mean(1)

    def cast(self, d):
        m = self.model
        first, depth, _ = _rays(m, d, self.eye, self.rays, PRIMARY)
        check((first == self.id).all() and np.max(abs(depth-self.depth)) < 1.e-10,
              "primary path does not hit the mirror first")
        ids, distance, normals = _rays(m, d, self.virtual, self.reflection, REFLECTED)
        hit = ids >= 0
        check(np.all(distance[hit] > depth[hit]) and
              np.isfinite(normals[hit]).all(), "ray caught behind mirror")
        return ids, distance, normals

    def expose(self, d):
        ids, _, normals = self.cast(d)
        valid = ids >= 0
        irradiance = np.full(len(ids), .08)
        light = .62+.38*np.maximum(0., normals[valid]@LIGHT)
        irradiance[valid] = self.diffuse[ids[valid]]*light
        return np.rint(255*np.clip(irradiance, 0, 1)).astype(np.uint8).reshape(self.size)
