"""Realistic RGB planar-mirror MuJoCo environment for Dynamic PAULA Mirror Self-Recognition (Study M1).

Two identical, unmarked SO-ARM100 robotic arms sit side by side in front of one real
ray-traced planar mirror and share a single RGB pinhole camera.

Key scientific upgrades over the engineered A7a optical control:
  1. Full RGB color reflectance (standard 3-cone retina) instead of high-contrast binary luminance.
  2. Textured non-uniform studio backdrop and floor (breaks static brightness-threshold shortcuts).
  3. Dynamic illumination scaling (e.g. 0.55x dim / 1.45x bright) and camera/mirror tilt shifts.
  4. Optional autonomous moving non-self distractor behind the arms (tests agency specificity).
  5. Physical removable visual mark (crimson disk) attachable to arm0 wrist, arm1 wrist, or wall.
  6. Smooth continuous asynchronous torque drive (no rigid 24-tick digital pulse grid).

Zero PAULA dependency. Only raw uint8 RGB frames cross the optical boundary.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .contingency_body import HOME
from .indicator_body import ARM, ASSET, check
from .mirror_body import DT, SUBSTEPS, TAU, leads

ACTIVE = (0, 1)  # Pan (Rotation) and Shoulder Pitch — smooth 2-DOF continuous control
SPACING = 0.23
FLOOR = -0.006
GLASS = np.array([0.0, -0.675, 0.207], dtype=float)
EXTENT = np.array([0.46, 0.215], dtype=float)
WIDTH, HEIGHT = 48, 28
SETTLE = 1000

PRIMARY = np.array([0, 1, 1, 0, 1, 0], dtype=np.uint8)
REFLECTED = np.array([0, 1, 1, 0, 0, 0], dtype=np.uint8)
LIGHT_DIR = np.array([-0.38, -0.72, 0.58], dtype=float)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)

# Textured studio wall palette: supports both achromatic grey AND colorful tiles
# (testing that plastic familiarity habituation suppresses pre-existing wall colors!)
WALL_Y = 0.42
WALL_RGB_LIGHT = np.array([0.58, 0.58, 0.58], dtype=float)
WALL_RGB_MID = np.array([0.36, 0.36, 0.36], dtype=float)
WALL_RGB_DARK = np.array([0.19, 0.19, 0.19], dtype=float)
WALL_COLORFUL_PALETTE = (
    np.array([0.90, 0.10, 0.10], dtype=float),  # saturated crimson (same saturation as marks!)
    np.array([0.10, 0.24, 0.92], dtype=float),  # saturated cobalt
    np.array([0.10, 0.84, 0.22], dtype=float),  # saturated emerald
    np.array([0.92, 0.80, 0.10], dtype=float),  # saturated gold
)
# Multi-color physical marks (testing hue-agnostic novelty — NO hardcoded red detector!)
MARK_COLORS = {
    "crimson": np.array([0.92, 0.08, 0.08], dtype=float),
    "cobalt": np.array([0.08, 0.22, 0.94], dtype=float),
    "emerald": np.array([0.08, 0.86, 0.20], dtype=float),
    "gold": np.array([0.94, 0.82, 0.08], dtype=float),
}
MARK_RGB = MARK_COLORS["crimson"]
# Moving distractor (neutral grey by default, or saturated colored in strict control!)
DISTRACTOR_RGB = np.array([0.74, 0.74, 0.74], dtype=float)
DISTRACTOR_COLORED_RGB = np.array([0.92, 0.08, 0.08], dtype=float)


@dataclass(frozen=True)
class MirrorLens:
    """Camera and mirror geometry (metres and degrees)."""
    lateral: float = 0.0
    height: float = 0.200
    depth: float = -0.430
    pan: float = 0.0
    elevation: float = 3.5
    mirror_yaw: float = 0.0
    horizontal_fov: float = 64.0


def _fmt(x) -> str:
    return " ".join(str(float(z)) for z in x)


def _mirror_axes(lens: MirrorLens):
    roll = np.deg2rad(lens.mirror_yaw)
    n = np.array([np.sin(roll), np.cos(roll), 0.0], dtype=float)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    return n, np.stack([np.cross(n, up), up])


def build_xml(
    lens: MirrorLens = MirrorLens(),
    *,
    textured_backdrop: bool = True,
    colorful_backdrop: bool = False,
    with_distractor: bool = False,
    colored_distractor: bool = False,
) -> str:
    """Build two unmarked SO-ARM100s facing a planar mirror with removable marks & textured backdrop."""
    root = ET.parse(ASSET).getroot()
    root.find("compiler").set("meshdir", str(ASSET.parent / "assets"))
    kf = root.find("keyframe")
    if kf is not None:
        root.remove(kf)
    world = root.find("worldbody")
    base = world.find("body")
    world.remove(base)
    act = root.find("actuator")
    if act is not None:
        root.remove(act)
    coils = ET.SubElement(root, "actuator")
    group = root.find("contact")
    group.clear()

    # Table surface (group 1, visible in reflection)
    ET.SubElement(
        world, "geom", name="table", type="plane", size="1.5 1.5 .03",
        pos=f"0 0 {FLOOR}", rgba=".22 .22 .22 1", group="1",
    )

    # Textured studio back wall (patterned achromatic blocks behind the arms)
    if textured_backdrop:
        ET.SubElement(
            world, "geom", name="studio_wall_base", type="box", group="1",
            contype="0", conaffinity="0",
            size="1.2 .01 .65", pos=f"0 {WALL_Y} .30",
            rgba=_fmt((*WALL_RGB_MID, 1.0)),
        )
        # Non-symmetric realistic studio panel tiles (preserves real left-right contrast asymmetry!)
        tile_idx = 0
        for row_i, zc in enumerate([0.06, 0.18, 0.30, 0.42, 0.54]):
            for col_i, xc in enumerate([-0.78, -0.60, -0.42, -0.24, -0.06, 0.12, 0.30, 0.48, 0.66, 0.84]):
                if colorful_backdrop:
                    rgb = WALL_COLORFUL_PALETTE[(row_i * 3 + col_i) % len(WALL_COLORFUL_PALETTE)]
                else:
                    rgb = WALL_RGB_LIGHT if (row_i + col_i) % 2 == 0 else WALL_RGB_DARK
                ET.SubElement(
                    world, "geom", name=f"wall_tile_{tile_idx}", type="box", group="1",
                    contype="0", conaffinity="0",
                    size=".088 .006 .058", pos=_fmt([xc, WALL_Y - 0.012, zc]),
                    rgba=_fmt((*rgb, 1.0)),
                )
                tile_idx += 1

    # Wall-mounted control mark (hidden far behind wall until mark_target == 'wall')
    # Sized so its projected retinal area matches the arm-mounted mark (~8-12 px)
    wall_mark_body = ET.SubElement(world, "body", name="wall_mark_body", pos="0 2.0 0.25")
    ET.SubElement(
        wall_mark_body, "geom", name="mark_wall", type="sphere", group="1",
        contype="0", conaffinity="0", size=".052",
        rgba=_fmt((*MARK_RGB, 1.0)),
    )

    # Optional autonomous moving distractor (visual-only, zero collision)
    if with_distractor:
        dist_rgb = DISTRACTOR_COLORED_RGB if colored_distractor else DISTRACTOR_RGB
        dist_body = ET.SubElement(world, "body", name="distractor_body", pos="0.0 0.26 0.25")
        ET.SubElement(
            dist_body, "joint", name="distractor_slide", type="slide", axis="1 0 0",
            range="-0.38 0.38", damping="0.1",
        )
        ET.SubElement(
            dist_body, "geom", name="distractor_geom", type="box", group="1",
            contype="0", conaffinity="0", size=".035 .018 .055",
            rgba=_fmt((*dist_rgb, 1.0)),
        )

    # Mirror glass plane (group 4 — hit only by primary rays, invisible to reflected rays)
    n, _ = _mirror_axes(lens)
    ET.SubElement(
        world, "geom", name="mirror", type="box", group="4",
        contype="0", conaffinity="0",
        size=_fmt([EXTENT[0], 0.002, EXTENT[1]]), pos=_fmt(GLASS - 0.002 * n),
        euler=_fmt([0, 0, -np.deg2rad(lens.mirror_yaw)]), rgba=".55 .58 .59 1",
    )

    # Two identical unmarked SO-ARM100 arms, each with an initially invisible/hidden crimson mark geom
    for side in range(2):
        label = f"arm{side}_"
        body = deepcopy(base)
        world.append(body)
        body.set("pos", _fmt([(2 * side - 1) * SPACING, 0.0, 0.0]))
        for obj in body.iter():
            if "name" in obj.attrib:
                obj.set("name", label + obj.get("name"))
        ET.SubElement(group, "exclude", body1=label + "Base", body2=label + "Rotation_Pitch")

        # Attach removable physical mark as a 360-degree crimson collar/band on Wrist_Pitch_Roll
        # so it moves rigidly with both Pan & Pitch in the high-motion region and is never occluded.
        wrist = body.find(f".//body[@name='{label}Wrist_Pitch_Roll']")
        check(wrist is not None, f"missing {label}Wrist_Pitch_Roll")
        ET.SubElement(
            wrist, "geom", name=f"mark_arm{side}", type="sphere", group="1",
            contype="0", conaffinity="0",
            pos="0.0 0.0 0.0", size=".038",
            rgba=_fmt((*MARK_RGB, 1.0)),
        )

        for i, part in enumerate(ARM):
            name = label + part
            joint = body.find(f".//joint[@name='{name}']")
            if i in ACTIVE:
                rest = HOME[i] - (0.42 / 3.0 if i == 1 else 0.0)
                joint.attrib.update(stiffness="3", damping="1.16", springref=str(rest))
                ET.SubElement(
                    coils, "general", name=name, joint=name,
                    ctrllimited="true", ctrlrange="-1 1",
                    forcelimited="true", forcerange="-1 1",
                    dyntype="filterexact", dynprm=str(TAU),
                    actearly="false", gaintype="fixed", gainprm="1", biastype="none",
                )
            else:
                joint.attrib.update(stiffness="50", damping="4.6", springref=str(HOME[i]))

    return ET.tostring(root, encoding="unicode")


def make_scene(
    lens: MirrorLens = MirrorLens(),
    *,
    textured_backdrop: bool = True,
    colorful_backdrop: bool = False,
    with_distractor: bool = False,
    colored_distractor: bool = False,
) -> mj.MjModel:
    m = mj.MjModel.from_xml_string(
        build_xml(
            lens,
            textured_backdrop=textured_backdrop,
            colorful_backdrop=colorful_backdrop,
            with_distractor=with_distractor,
            colored_distractor=colored_distractor,
        )
    )
    check(m.nu == 4 and m.na == 4, f"expected 4 active actuators, got {m.nu}")
    return m


class MirrorPairWorld:
    """Two-arm MuJoCo world with continuous torque control, swappable cables, distractor, and marks."""

    def __init__(
        self,
        model: mj.MjModel,
        cable: tuple[tuple[int, int], tuple[int, int]] = ((1, 2), (1, 2)),
        *,
        with_distractor: bool = False,
        distractor_freq_hz: float = 0.65,
        distractor_phase: float = 0.0,
    ):
        self.model = model
        self.data = mj.MjData(model)
        self.with_distractor = bool(with_distractor)
        self.distractor_freq_hz = float(distractor_freq_hz)
        self.distractor_phase = float(distractor_phase)
        self.coils = np.stack([leads(c) for c in cable])  # [2, 4, 2]
        self.swapped = False
        self.mark_target = "none"
        self.mark_color = "crimson"
        self.step_count = 0

        # Resolve geom IDs for marks so we can toggle visibility cleanly without altering dynamics
        self._mark_ids = {
            "arm0": model.geom("mark_arm0").id,
            "arm1": model.geom("mark_arm1").id,
            "wall": model.geom("mark_wall").id,
        }
        self._wall_mark_bid = model.body("wall_mark_body").id
        self._arm_q_offset = 1 if self.with_distractor else 0
        self._dist_jid = model.joint("distractor_slide").id if self.with_distractor else -1

        # Hide all marks initially
        self.set_mark("none")

        # Initialize arms at neutral HOME pose and settle
        self.data.qpos[self._arm_q_offset : self._arm_q_offset + 12] = np.tile(HOME, 2)
        if self.with_distractor:
            self.data.qpos[0] = 0.0
        for _ in range(SETTLE):
            if self.with_distractor:
                self.data.qpos[0] = 0.0
                self.data.qvel[0] = 0.0
            mj.mj_step(self.model, self.data)

    def set_mark(self, target: str, color: str = "crimson") -> None:
        """Attach or remove physical visual mark ('none', 'arm0', 'arm1', 'wall', 'wall_behind_arm0').

        Uses group toggling (group=1 visible to reflected rays vs group=5 invisible to rays)
        so toggling a mark changes ZERO physics and produces a crisp optical attachment.
        """
        check(
            target in ("none", "arm0", "arm1", "wall", "wall_behind_arm0"),
            f"invalid mark target: {target}",
        )
        check(color in MARK_COLORS, f"invalid mark color: {color}")
        self.mark_target = target
        self.mark_color = color
        rgb = MARK_COLORS[color]
        vis_key = "wall" if target == "wall_behind_arm0" else target
        for k, gid in self._mark_ids.items():
            self.model.geom_group[gid] = 1 if k == vis_key else 5
            self.model.geom_rgba[gid, :3] = rgb
        if target == "wall":
            # Place wall mark at visible center height on the studio wall between the two arms
            self.model.body_pos[self._wall_mark_bid] = np.array([0.0, WALL_Y - 0.030, 0.24])
        elif target == "wall_behind_arm0":
            # Strict spatial-overlap stress test: static mark on the studio wall directly behind
            # Arm 0's moving wrist edge so Arm 0's sweeps genuinely occlude and disocclude it!
            self.model.body_pos[self._wall_mark_bid] = np.array([-SPACING - 0.04, WALL_Y - 0.030, 0.34])
        else:
            self.model.body_pos[self._wall_mark_bid] = np.array([0.0, 2.0, 0.24])
        mj.mj_forward(self.model, self.data)

    def set_swapped(self, swapped: bool) -> None:
        """Secretly cross (or restore) which brain drives which physical SO-ARM100."""
        self.swapped = bool(swapped)

    def fork(self) -> "MirrorPairWorld":
        b = copy(self)
        b.data = copy(self.data)
        return b

    def step(self, motor_drive: np.ndarray) -> None:
        """Advance MuJoCo by one 4 ms neural tick (SUBSTEPS=2 × 2 ms).

        `motor_drive`: shape (2, 4), continuous nonnegative agonist/antagonist spike drive in [0, 1]
        from [Brain 0, Brain 1] across 4 antagonist leads (pan+, pan-, pitch+, pitch-).
        """
        drive = np.asarray(motor_drive, dtype=float)
        check(drive.shape == (2, 4) and np.isfinite(drive).all(), "bad motor_drive")
        drive = np.clip(drive, 0.0, 1.0)
        # Route Brain 0/1 motor drives to physical Arm 0/1 (crossed if swapped)
        routed = drive[::-1] if self.swapped else drive
        # Compute net signed torque per joint: sum_lead drive[arm, lead] * coil[arm, lead, joint]
        ctrl = np.clip((routed[:, :, None] * self.coils).sum(axis=1), -1.0, 1.0).ravel()
        self.data.ctrl[:] = ctrl
        if self.with_distractor:
            t_s = self.step_count * (DT * SUBSTEPS)
            x_d = 0.28 * math.sin(2.0 * math.pi * self.distractor_freq_hz * t_s + self.distractor_phase)
            self.data.qpos[0] = x_d
            self.data.qvel[0] = 0.0
        mj.mj_step(self.model, self.data, nstep=SUBSTEPS)
        if self.with_distractor:
            t_s = (self.step_count + 1) * (DT * SUBSTEPS)
            self.data.qpos[0] = 0.28 * math.sin(2.0 * math.pi * self.distractor_freq_hz * t_s + self.distractor_phase)
            self.data.qvel[0] = 0.0
        self.step_count += 1

    def arm_qpos(self, arm_idx: int) -> np.ndarray:
        off = self._arm_q_offset + 6 * int(arm_idx)
        return self.data.qpos[off : off + 6].copy()

    def arm_qvel(self, arm_idx: int) -> np.ndarray:
        off = self._arm_q_offset + 6 * int(arm_idx)
        return self.data.qvel[off : off + 6].copy()


class RGBMirrorCamera:
    """Pinhole RGB camera viewing both SO-ARM100s strictly through the planar mirror."""

    def __init__(
        self,
        model: mj.MjModel,
        lens: MirrorLens = MirrorLens(),
        *,
        width: int = WIDTH,
        height: int = HEIGHT,
    ):
        self.model = model
        self.lens = lens
        self.width = int(width)
        self.height = int(height)
        self.size = (self.height, self.width)
        self.mirror_id = model.geom("mirror").id

        # Extract per-geom RGB diffuse albedos from MuJoCo materials / geom rgba
        self.diffuse_rgb = model.geom_rgba[:, :3].astype(float).copy()
        has_mat = model.geom_matid >= 0
        self.diffuse_rgb[has_mat] = model.mat_rgba[model.geom_matid[has_mat], :3].astype(float)
        self._mark_gids = [
            gid for gid in range(model.ngeom) if (model.geom(gid).name or "").startswith("mark_")
        ]

        self._build_rays(lens)

    def _build_rays(self, lens: MirrorLens) -> None:
        self.lens = lens
        self.normal, span = _mirror_axes(lens)
        n = self.normal
        self.eye = np.array([lens.lateral, lens.depth, lens.height], dtype=float)
        az, el = np.deg2rad([lens.pan, lens.elevation])
        axis = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)], dtype=float)
        right = np.cross(axis, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, axis)
        self.axes = np.stack([axis, right, up])

        r, c = np.mgrid[: self.height, : self.width].reshape(2, -1, 1)
        self.pixel_rad = 2.0 * np.tan(np.deg2rad(lens.horizontal_fov) / 2.0) / self.width
        rays = axis + self.pixel_rad * ((c + 0.5 - self.width / 2.0) * right + (self.height / 2.0 - r - 0.5) * up)
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        self.depth = ((GLASS - self.eye) @ n) / (self.rays @ n)
        self.surface = self.eye + self.rays * self.depth[:, None]
        self.virtual = self.eye - 2.0 * ((self.eye - GLASS) @ n) * n
        self.reflection = self.rays - 2.0 * (self.rays @ n)[:, None] * n
        check(
            np.isfinite(self.depth).all()
            and self.depth.min() > 0.0
            and (np.abs((self.surface - GLASS) @ span.T) < EXTENT).all(),
            "camera rays fell outside finite mirror face",
        )

    def set_lens(self, lens: MirrorLens) -> None:
        """Dynamically shift camera viewpoint / pan / tilt (e.g. generalization stress test)."""
        self._build_rays(lens)

    def expose_with_ids(
        self,
        data: mj.MjData,
        *,
        illumination: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (rgb_uint8 [H, W, 3], hit_geom_ids [H, W]).

        Note: `hit_geom_ids` is strictly for offline ground-truth diagnostics (e.g. verifying
        which arm occupies which pixels); it NEVER enters either PAULA brain.
        """
        m = self.model
        count = len(self.rays)
        ids = np.empty(count, dtype=np.int32)
        dist = np.empty(count, dtype=float)
        normals = np.zeros_like(self.reflection)
        mj.mj_multiRay(
            m, data, self.virtual, self.reflection.ravel(),
            REFLECTED, True, -1, ids, dist, normals.ravel(), count, 6.0,
        )
        valid = (ids >= 0) & (dist > self.depth)
        irradiance = np.full((count, 3), 0.14 * float(illumination), dtype=float)
        if valid.any():
            for mgid in self._mark_gids:
                self.diffuse_rgb[mgid] = m.geom_rgba[mgid, :3]
            shade = (0.56 + 0.44 * np.maximum(0.0, normals[valid] @ LIGHT_DIR)) * float(illumination)
            irradiance[valid] = self.diffuse_rgb[ids[valid]] * shade[:, None]
        rgb = np.rint(255.0 * np.clip(irradiance, 0.0, 1.0)).astype(np.uint8).reshape(self.height, self.width, 3)
        return rgb, ids.reshape(self.height, self.width)

    def expose(self, data: mj.MjData, *, illumination: float = 1.0) -> np.ndarray:
        """Return ONLY raw uint8 RGB pixels [H, W, 3] — the sole optical input to both brains."""
        rgb, _ = self.expose_with_ids(data, illumination=illumination)
        return rgb

    def arm_pixel_masks(self, data: mj.MjData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Diagnostic-only ground-truth boolean masks (arm0_mask, arm1_mask, mark_mask) [H, W]."""
        _, ids = self.expose_with_ids(data)
        arm0 = np.zeros(ids.shape, dtype=bool)
        arm1 = np.zeros(ids.shape, dtype=bool)
        mark = np.zeros(ids.shape, dtype=bool)
        for gid in np.unique(ids):
            if gid < 0:
                continue
            name = self.model.geom(int(gid)).name or ""
            bname = self.model.body(int(self.model.geom_bodyid[int(gid)])).name or ""
            if name.startswith("mark_"):
                mark |= ids == gid
                if "arm0" in name:
                    arm0 |= ids == gid
                elif "arm1" in name:
                    arm1 |= ids == gid
            elif bname.startswith("arm0_"):
                arm0 |= ids == gid
            elif bname.startswith("arm1_"):
                arm1 |= ids == gid
        return arm0, arm1, mark
