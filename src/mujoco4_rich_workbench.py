"""Rich Cluttered MuJoCo 4.0.0 Tabletop Workbench for SO-ARM100 Embodied PAULA Research.

Constructs a standards-compliant, physically detailed MuJoCo 4.0.0 scene using MjSpec
on top of DeepMind's official `assets/trs_so_arm100/so_arm100.xml`:
  - Textured workshop workbench surface + raised sorting tray + raised target shelf +
    clutter obstacles + movable clutter props with real <freejoint/> dynamics.
  - Three distinct graspable test objects with realistic SI mass, inertia, and friction:
      1. `fragile_cup` (0.035 kg, hollow open-top geometry, shatters if jaw force > 3.5 N)
      2. `heavy_block` (0.300 kg, high gravity load ~2.94 N, slips if grip is too weak)
      3. `slippery_cylinder` (0.150 kg, low friction mu=0.25, tests slip micro-adaptation)
  - Dual simulated cameras:
      1. `workspace_overview_cam` (fixed 3/4 overhead workspace view -> 89-D event spikes)
      2. `esp_mosaico_cam` (strap-on wrist camera on Fixed_Jaw -> 89-D event spikes)
  - Exact contact-force, tangential slip, and external wrench (`xfrc_applied`) support.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from esp_mosaico_camera import ESPMosaicoCamera, NeuromorphicEventEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_ARM_XML = str(REPO_ROOT / "assets" / "trs_so_arm100" / "so_arm100.xml")


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _lookat_quat(cam_pos: np.ndarray, target_pos: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Compute MuJoCo camera [w, x, y, z] quaternion looking from cam_pos toward target_pos."""
    fwd = target_pos - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    # In MuJoCo camera frame: -Z is forward, +X is right, +Y is up.
    z_axis = -fwd
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])  # 3x3
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat


def _add_box_geom(
    body: Any,
    *,
    name: str,
    size: list[float],
    pos: list[float],
    rgba: list[float],
    mass: float = 0.0,
    friction: list[float] | None = None,
    group: int = 0,
    contype: int = 1,
    conaffinity: int = 1,
    solref: list[float] | None = None,
    solimp: list[float] | None = None,
    condim: int = 4,
    material: str | None = None,
) -> Any:
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = size
    g.pos = pos
    g.rgba = rgba
    g.group = group
    g.contype = contype
    g.conaffinity = conaffinity
    if mass > 0.0:
        g.mass = mass
    elif contype == 0:
        g.mass = 0.0
        g.density = 0.0
    if friction is not None:
        g.friction = friction
    if solref is not None:
        g.solref = solref
    if solimp is not None:
        g.solimp = solimp
    if contype > 0:
        g.condim = condim
    if material is not None:
        g.material = material
    return g


def build_rich_workbench_spec() -> mujoco.MjSpec:
    """Build detailed cluttered MuJoCo 4.0.0 workbench on top of official SO-ARM100."""
    spec = mujoco.MjSpec.from_file(BASE_ARM_XML)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    # Replace hyper-stiff upstream solimp="2 1 0.01" on finger pads with realistic compliant rubber pads,
    # and tune Jaw servo kp=6.0 so grip force spans 1..12 N cleanly (separating 35g fragile vs 300g heavy!).
    fc_def = spec.find_default("finger_collision")
    if fc_def is not None:
        fc_def.geom.solref = [0.020, 1.0]
        fc_def.geom.solimp = [0.90, 0.96, 0.003, 0.5, 2.0]
    for g in spec.geoms:
        if g.name and ("jaw_pad" in g.name):
            g.solref = [0.020, 1.0]
            g.solimp = [0.90, 0.96, 0.003, 0.5, 2.0]
    for jnt in spec.joints:
        if jnt.name == "Jaw":
            jnt.frictionloss = 0.005
            jnt.armature = 0.01
            jnt.damping = [0.20, 0.0, 0.0]
    for act in spec.actuators:
        if act.name == "Jaw":
            act.gainprm[0] = 1.6
            act.biasprm[1] = -1.6
            act.forcerange = [-1.2, 1.2]

    # Visual / lighting / skybox
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.48]
    spec.visual.headlight.ambient = [0.22, 0.22, 0.25]
    spec.visual.headlight.specular = [0.15, 0.15, 0.15]

    sky = spec.add_texture()
    sky.name = "studio_sky"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.22, 0.28, 0.36]
    sky.rgb2 = [0.06, 0.08, 0.11]
    sky.width = 512
    sky.height = 512

    tex_bench = spec.add_texture()
    tex_bench.name = "workbench_grid_tex"
    tex_bench.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_bench.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex_bench.rgb1 = [0.68, 0.66, 0.62]
    tex_bench.rgb2 = [0.62, 0.60, 0.56]
    tex_bench.mark = mujoco.mjtMark.mjMARK_EDGE
    tex_bench.markrgb = [0.48, 0.47, 0.44]
    tex_bench.width = 256
    tex_bench.height = 256

    mat_bench = spec.add_material()
    mat_bench.name = "workbench_mat"
    mat_bench.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "workbench_grid_tex"
    mat_bench.texuniform = True
    mat_bench.texrepeat = [8.0, 8.0]
    mat_bench.reflectance = 0.08
    mat_bench.roughness = 0.65

    tex_tray = spec.add_texture()
    tex_tray.name = "tray_wood_tex"
    tex_tray.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_tray.builtin = mujoco.mjtBuiltin.mjBUILTIN_FLAT
    tex_tray.rgb1 = [0.46, 0.34, 0.22]
    tex_tray.width = 64
    tex_tray.height = 64

    mat_tray = spec.add_material()
    mat_tray.name = "tray_wood_mat"
    mat_tray.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tray_wood_tex"
    mat_tray.roughness = 0.72

    # Key & fill directional lights with crisp shadows
    l_key = spec.worldbody.add_light()
    l_key.name = "key_light"
    l_key.pos = [0.25, -0.45, 0.95]
    l_key.dir = [-0.25, 0.20, -1.0]
    l_key.diffuse = [0.85, 0.83, 0.80]
    l_key.specular = [0.25, 0.25, 0.25]
    l_key.castshadow = True

    l_fill = spec.worldbody.add_light()
    l_fill.name = "fill_light"
    l_fill.pos = [-0.45, -0.25, 0.65]
    l_fill.dir = [0.40, 0.05, -0.85]
    l_fill.diffuse = [0.35, 0.40, 0.48]
    l_fill.castshadow = False

    # Base floor plane (z = -0.008) & raised textured workbench tabletop (top at z = 0.002)
    floor = spec.worldbody.add_geom()
    floor.name = "lab_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.pos = [0.0, 0.0, -0.008]
    floor.size = [2.0, 2.0, 0.05]
    floor.rgba = [0.22, 0.24, 0.27, 1.0]
    floor.contype = 1
    floor.conaffinity = 1

    _add_box_geom(
        spec.worldbody,
        name="workbench_top",
        size=[0.42, 0.38, 0.005],
        pos=[0.0, -0.20, -0.003],  # top surface at z = +0.002
        rgba=[1.0, 1.0, 1.0, 1.0],
        friction=[0.95, 0.01, 0.001],
        solref=[0.006, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        material="workbench_mat",
    )

    # Dark anodized perimeter trim rails around front/sides of workbench
    for r_name, r_sz, r_pos in [
        ("bench_rail_front", [0.42, 0.008, 0.012], [0.0, -0.575, 0.006]),
        ("bench_rail_left", [0.008, 0.38, 0.012], [-0.415, -0.20, 0.006]),
        ("bench_rail_right", [0.008, 0.38, 0.012], [0.415, -0.20, 0.006]),
    ]:
        _add_box_geom(
            spec.worldbody,
            name=r_name,
            size=r_sz,
            pos=r_pos,
            rgba=[0.16, 0.18, 0.21, 1.0],
            friction=[0.8, 0.01, 0.001],
        )

    # Raised Wooden Sorting Tray (right-front: x=+0.17, y=-0.24, inner floor z=0.008)
    b_tray = spec.worldbody.add_body()
    b_tray.name = "sorting_tray"
    b_tray.pos = [0.17, -0.24, 0.002]
    _add_box_geom(
        b_tray,
        name="sorting_tray_floor",
        size=[0.075, 0.075, 0.003],
        pos=[0.0, 0.0, 0.003],
        rgba=[0.55, 0.42, 0.28, 1.0],
        material="tray_wood_mat",
        friction=[0.9, 0.01, 0.001],
    )
    for w_name, w_sz, w_pos in [
        ("tray_wall_n", [0.078, 0.004, 0.010], [0.0, 0.074, 0.010]),
        ("tray_wall_s", [0.078, 0.004, 0.010], [0.0, -0.074, 0.010]),
        ("tray_wall_e", [0.004, 0.070, 0.010], [0.074, 0.0, 0.010]),
        ("tray_wall_w", [0.004, 0.070, 0.010], [-0.074, 0.0, 0.010]),
    ]:
        _add_box_geom(
            b_tray,
            name=w_name,
            size=w_sz,
            pos=w_pos,
            rgba=[0.42, 0.30, 0.19, 1.0],
            material="tray_wood_mat",
            friction=[0.8, 0.01, 0.001],
        )

    # Raised Target Shelf / Pedestal (left-front: x=-0.17, y=-0.24, top at z=0.032)
    b_shelf = spec.worldbody.add_body()
    b_shelf.name = "target_shelf"
    b_shelf.pos = [-0.17, -0.24, 0.002]
    _add_box_geom(
        b_shelf,
        name="target_shelf_base",
        size=[0.070, 0.070, 0.014],
        pos=[0.0, 0.0, 0.014],
        rgba=[0.24, 0.30, 0.36, 1.0],
        friction=[0.9, 0.01, 0.001],
    )
    _add_box_geom(
        b_shelf,
        name="target_shelf_pad",
        size=[0.056, 0.056, 0.002],
        pos=[0.0, 0.0, 0.029],
        rgba=[0.12, 0.56, 0.48, 1.0],
        friction=[1.0, 0.01, 0.001],
    )

    # Movable Safety Obstacle Barrier (mocap=True so experiments can place it cleanly in path or park aside)
    b_obs = spec.worldbody.add_body()
    b_obs.name = "obstacle_barrier"
    b_obs.mocap = True
    b_obs.pos = [0.29, -0.44, 0.038]
    _add_box_geom(
        b_obs,
        name="obstacle_barrier_geom",
        size=[0.050, 0.016, 0.036],
        pos=[0.0, 0.0, 0.0],
        rgba=[0.92, 0.72, 0.10, 1.0],
        friction=[0.8, 0.01, 0.001],
        solref=[0.008, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
    )

    # =========================================================================
    # THREE DISTINCT GRASPABLE TEST OBJECTS (with real <freejoint/> physics!)
    # Placed initially in accessible positions around the workbench.
    # =========================================================================

    # 1. Fragile Thin-Walled Cup (35 g = 0.035 kg): hollow 8-wall octagonal cylinder ring + base
    #    Outer diameter ~3.8 cm (fits cleanly inside open SO-100 jaw), height 5.2 cm.
    b_cup = spec.worldbody.add_body()
    b_cup.name = "fragile_cup"
    b_cup.pos = [-0.075, -0.27, 0.002]
    b_cup.add_freejoint(name="fragile_cup_freejoint")
    # Base disk (7 g)
    g_cup_base = b_cup.add_geom()
    g_cup_base.name = "fragile_cup_base"
    g_cup_base.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_cup_base.size = [0.019, 0.003, 0.0]
    g_cup_base.pos = [0.0, 0.0, 0.003]
    g_cup_base.mass = 0.007
    g_cup_base.rgba = [0.95, 0.42, 0.36, 1.0]
    g_cup_base.friction = [0.85, 0.008, 0.0005]
    g_cup_base.condim = 4
    g_cup_base.solref = [0.012, 1.0]
    g_cup_base.solimp = [0.90, 0.96, 0.002, 0.5, 2.0]
    # 8 thin vertical wall staves forming real hollow interior cavity (28 g total -> 35 g cup)
    n_staves = 8
    r_mid = 0.0170
    for idx in range(n_staves):
        ang = (2.0 * math.pi * idx) / n_staves
        st = b_cup.add_geom()
        st.name = f"fragile_cup_wall_{idx}"
        st.type = mujoco.mjtGeom.mjGEOM_BOX
        st.size = [0.0022, 0.0076, 0.023]
        st.pos = [r_mid * math.cos(ang), r_mid * math.sin(ang), 0.027]
        st.quat = _euler_to_quat(0.0, 0.0, ang)
        st.mass = 0.028 / n_staves
        st.rgba = [0.96, 0.50, 0.44, 0.92]
        st.friction = [0.85, 0.008, 0.0005]
        st.condim = 4
        st.solref = [0.012, 1.0]
        st.solimp = [0.90, 0.96, 0.002, 0.5, 2.0]

    # 2. Heavy Dense Block (300 g = 0.300 kg): 3.8 x 3.8 x 5.2 cm machined steel block
    b_heavy = spec.worldbody.add_body()
    b_heavy.name = "heavy_block"
    b_heavy.pos = [0.0, -0.27, 0.002]
    b_heavy.add_freejoint(name="heavy_block_freejoint")
    _add_box_geom(
        b_heavy,
        name="heavy_block_col",
        size=[0.019, 0.019, 0.026],
        pos=[0.0, 0.0, 0.026],
        rgba=[0.22, 0.25, 0.29, 0.45],
        mass=0.300,
        friction=[0.78, 0.008, 0.0005],
        group=3,
        solref=[0.006, 1.0],
        solimp=[0.96, 0.99, 0.001, 0.5, 2.0],
    )
    _add_box_geom(
        b_heavy,
        name="heavy_block_vis",
        size=[0.019, 0.019, 0.026],
        pos=[0.0, 0.0, 0.026],
        rgba=[0.25, 0.28, 0.33, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    _add_box_geom(
        b_heavy,
        name="heavy_block_band_vis",
        size=[0.0195, 0.0195, 0.005],
        pos=[0.0, 0.0, 0.039],
        rgba=[0.90, 0.38, 0.08, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )

    # 3. Low-Friction Slippery Cylinder (150 g = 0.150 kg, mu=0.25): diameter 3.5 cm, height 5.4 cm
    b_slip = spec.worldbody.add_body()
    b_slip.name = "slippery_cylinder"
    b_slip.pos = [0.075, -0.27, 0.002]
    b_slip.add_freejoint(name="slippery_cylinder_freejoint")
    g_slip_c = b_slip.add_geom()
    g_slip_c.name = "slippery_cylinder_col"
    g_slip_c.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_slip_c.size = [0.0175, 0.027, 0.0]
    g_slip_c.pos = [0.0, 0.0, 0.027]
    g_slip_c.mass = 0.150
    g_slip_c.rgba = [0.14, 0.42, 0.90, 0.45]
    g_slip_c.friction = [0.25, 0.002, 0.0001]  # Explicitly low sliding & torsional friction!
    g_slip_c.condim = 4
    g_slip_c.group = 3
    g_slip_c.solref = [0.007, 1.0]
    g_slip_c.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    g_slip_v = b_slip.add_geom()
    g_slip_v.name = "slippery_cylinder_vis"
    g_slip_v.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_slip_v.size = [0.0175, 0.027, 0.0]
    g_slip_v.pos = [0.0, 0.0, 0.027]
    g_slip_v.rgba = [0.14, 0.44, 0.92, 1.0]
    g_slip_v.group = 2
    g_slip_v.contype = 0
    g_slip_v.conaffinity = 0
    g_slip_v.mass = 0.0
    g_slip_v.density = 0.0

    # =========================================================================
    # MOVABLE CLUTTER PROPS (real <freejoint/> clutter in peripheral workspace)
    # =========================================================================
    clutter_specs = [
        ("clutter_hex_nut", [-0.11, -0.37, 0.002], [0.015, 0.015, 0.010], 0.045, [0.42, 0.46, 0.50, 1.0]),
        ("clutter_spool", [0.11, -0.37, 0.002], [0.014, 0.014, 0.018], 0.055, [0.18, 0.62, 0.34, 1.0]),
        ("clutter_spacer", [0.02, -0.39, 0.002], [0.024, 0.012, 0.010], 0.040, [0.76, 0.34, 0.52, 1.0]),
    ]
    for cname, cpos, csz, cmass, crgba in clutter_specs:
        bc = spec.worldbody.add_body()
        bc.name = cname
        bc.pos = cpos
        bc.add_freejoint(name=f"{cname}_freejoint")
        _add_box_geom(
            bc,
            name=f"{cname}_geom",
            size=csz,
            pos=[0.0, 0.0, csz[2]],
            rgba=crgba,
            mass=cmass,
            friction=[0.65, 0.005, 0.0002],
        )

    # =========================================================================
    # DUAL CAMERAS: Fixed Workspace Overview + Strap-On Wrist ESP-Mosaico
    # =========================================================================
    jaw_body = spec.body("Fixed_Jaw")
    if jaw_body is None:
        raise RuntimeError("Could not locate Fixed_Jaw body in trs_so_arm100")

    _add_box_geom(
        jaw_body,
        name="esp_mosaico_body",
        size=[0.008, 0.014, 0.012],
        pos=[-0.042, -0.048, 0.0],
        rgba=[0.06, 0.36, 0.42, 1.0],
        mass=0.018,
        contype=0,
        conaffinity=0,
        group=2,
    )
    wrist_cam = jaw_body.add_camera()
    wrist_cam.name = "esp_mosaico_cam"
    wrist_cam.pos = [-0.050, -0.064, 0.0]
    wrist_cam.quat = [0.582583, -0.40075, -0.582579, -0.400747]
    wrist_cam.fovy = 76.0

    # Fixed 3/4 workspace overview camera (for both visual inspection & overhead event stream)
    ov_pos = np.array([0.0, -0.74, 0.50], dtype=np.float64)
    ov_tgt = np.array([0.0, -0.22, 0.06], dtype=np.float64)
    ov_cam = spec.worldbody.add_camera()
    ov_cam.name = "workspace_overview_cam"
    ov_cam.pos = ov_pos.tolist()
    ov_cam.quat = _lookat_quat(ov_pos, ov_tgt).tolist()
    ov_cam.fovy = 48.0

    # Side diagnostic inspection camera
    side_pos = np.array([0.46, -0.34, 0.24], dtype=np.float64)
    side_tgt = np.array([0.0, -0.26, 0.06], dtype=np.float64)
    side_cam = spec.worldbody.add_camera()
    side_cam.name = "side_inspection_cam"
    side_cam.pos = side_pos.tolist()
    side_cam.quat = _lookat_quat(side_pos, side_tgt).tolist()
    side_cam.fovy = 45.0

    return spec


OBJECT_SPECS = {
    "fragile_cup": {"mass_kg": 0.035, "crush_limit_n": 3.5, "default_pos": (-0.075, -0.27, 0.002)},
    "heavy_block": {"mass_kg": 0.300, "crush_limit_n": 999.0, "default_pos": (0.0, -0.27, 0.002)},
    "slippery_cylinder": {"mass_kg": 0.150, "crush_limit_n": 999.0, "default_pos": (0.075, -0.27, 0.002)},
}


class MuJoCo4RichWorkbenchEnv:
    """40 Hz cluttered MuJoCo 4.0.0 SO-ARM100 workbench with dual cameras, real objects & tactile physics."""

    def __init__(self, hz: float = 40.0, cam_size: tuple[int, int] = (32, 32)) -> None:
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.spec = build_rich_workbench_spec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))

        self.jaw_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        self.moving_jaw_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Moving_Jaw")
        self.lower_arm_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Lower_Arm")
        self.wrist_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Wrist_Pitch_Roll")

        self.fixed_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_1")
        self.moving_pad_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad_1")
        self.wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "esp_mosaico_cam")
        self.base_wrist_cam_quat = self.model.cam_quat[self.wrist_cam_id].copy()

        self.mocap_obs = int(
            self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_barrier")]
        )

        # Arm & jaw geom sets for exact force attribution
        self.arm_body_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in ("Base", "Rotation_Pitch", "Upper_Arm", "Lower_Arm", "Wrist_Pitch_Roll", "Fixed_Jaw", "Moving_Jaw")
        }
        self.fixed_jaw_geom_ids = {
            gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == self.jaw_body_id
        }
        self.moving_jaw_geom_ids = {
            gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == self.moving_jaw_body_id
        }
        self.jaw_geom_ids = self.fixed_jaw_geom_ids | self.moving_jaw_geom_ids
        self.arm_geom_ids = {
            gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) in self.arm_body_ids
        }

        self.object_body_ids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in OBJECT_SPECS
        }
        self.object_geom_ids = {
            name: {gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == bid}
            for name, bid in self.object_body_ids.items()
        }
        self.obs_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_barrier_geom")
        self.object_qpos_adr = {
            name: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_freejoint")])
            for name in OBJECT_SPECS
        }
        self.object_qvel_adr = {
            name: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_freejoint")])
            for name in OBJECT_SPECS
        }
        self.clutter_qpos_adr = {
            name: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_freejoint")])
            for name in ("clutter_hex_nut", "clutter_spool", "clutter_spacer")
        }

        # Standard observing pose (wrist pitched forward looking over tabletop) and top-down pinch-ready pose
        self.observe_q = np.array([0.0, -2.25, 2.25, 0.32, 0.0, 0.45], dtype=np.float64)
        self.grasp_ready_q = np.array([0.0, -1.65, 1.55, 1.05, -1.5708, 0.72], dtype=np.float64)

        # Dual simulated cameras (32x32 neuromorphic encoders + optional high-res inspection renderer)
        self.cam_size = (int(cam_size[0]), int(cam_size[1]))
        self.wrist_camera = ESPMosaicoCamera(
            source="mujoco",
            size=self.cam_size,
            mj_model=self.model,
            mj_data=self.data,
            cam_name="esp_mosaico_cam",
        )
        self.overview_encoder = NeuromorphicEventEncoder()
        self._cam_renderer: Any = None
        self.wrist_camera.open()
        self._cam_renderer = mujoco.Renderer(self.model, height=self.cam_size[0], width=self.cam_size[1])
        self.reset()

    def close(self) -> None:
        self.wrist_camera.close()
        if self._cam_renderer is not None:
            self._cam_renderer.close()
            self._cam_renderer = None

    def set_wrist_camera_flip(self, roll_deg: float = 0.0, yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> None:
        dq = _euler_to_quat(math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg))
        self.model.cam_quat[self.wrist_cam_id] = _quat_mul(self.base_wrist_cam_quat, dq)

    def set_obstacle_pos(self, pos: tuple[float, float, float]) -> None:
        self.data.mocap_pos[self.mocap_obs] = pos

    def set_object_pose(self, name: str, pos: tuple[float, float, float], quat: tuple[float, float, float, float] = (1, 0, 0, 0)) -> None:
        qa = self.object_qpos_adr[name]
        va = self.object_qvel_adr[name]
        self.data.qpos[qa : qa + 3] = pos
        self.data.qpos[qa + 3 : qa + 7] = quat
        self.data.qvel[va : va + 6] = 0.0

    def get_object_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.object_body_ids[name]].copy()

    def tip_midpoint(self) -> np.ndarray:
        return 0.5 * (self.data.geom_xpos[self.fixed_pad_id] + self.data.geom_xpos[self.moving_pad_id])

    def reset(
        self,
        *,
        q_init: np.ndarray | None = None,
        obs_pos: tuple[float, float, float] = (0.29, -0.44, 0.038),
        object_positions: dict[str, tuple[float, float, float]] | None = None,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_wrist_camera_flip(0.0, 0.0, 0.0)
        q0 = self.observe_q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[:6] = q0
        self.data.ctrl[:6] = q0
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self.set_obstacle_pos(obs_pos)
        for name, spec_d in OBJECT_SPECS.items():
            pos = object_positions[name] if (object_positions and name in object_positions) else spec_d["default_pos"]
            self.set_object_pose(name, pos)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        self.wrist_camera.encoder.reset()
        self.overview_encoder.reset()

    def _measure_contacts(self) -> dict[str, float]:
        """Measure exact MuJoCo contact normal & tangential forces (N) on jaws, objects, and barrier."""
        jaw_fixed_n = 0.0
        jaw_moving_n = 0.0
        jaw_tangential_n = 0.0
        obj_forces = {name: 0.0 for name in OBJECT_SPECS}
        arm_obs_n = 0.0
        arm_other_n = 0.0
        c_vec = np.zeros(6, dtype=np.float64)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            # Determine if one geom is on the arm
            arm_g = None
            other_g = None
            if g1 in self.arm_geom_ids and g2 not in self.arm_geom_ids:
                arm_g, other_g = g1, g2
            elif g2 in self.arm_geom_ids and g1 not in self.arm_geom_ids:
                arm_g, other_g = g2, g1
            if arm_g is None:
                continue

            mujoco.mj_contactForce(self.model, self.data, i, c_vec)
            fn = float(abs(c_vec[0]))
            ft = float(math.hypot(c_vec[1], c_vec[2]))

            if arm_g in self.fixed_jaw_geom_ids:
                jaw_fixed_n += fn
                jaw_tangential_n += ft
            elif arm_g in self.moving_jaw_geom_ids:
                jaw_moving_n += fn
                jaw_tangential_n += ft

            if other_g == self.obs_geom_id:
                arm_obs_n += fn
            matched_obj = False
            for name, gset in self.object_geom_ids.items():
                if other_g in gset:
                    obj_forces[name] += fn
                    matched_obj = True
                    break
            if not matched_obj and other_g != self.obs_geom_id:
                arm_other_n += fn

        return {
            "jaw_fixed_n": jaw_fixed_n,
            "jaw_moving_n": jaw_moving_n,
            "jaw_total_n": jaw_fixed_n + jaw_moving_n,
            "jaw_pinch_n": min(jaw_fixed_n, jaw_moving_n),
            "jaw_tangential_n": jaw_tangential_n,
            "arm_obstacle_n": arm_obs_n,
            "arm_other_n": arm_other_n,
            **{f"force_{k}_n": v for k, v in obj_forces.items()},
        }

    def get_proprio_obs(self, proprio_noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
        q = self.data.qpos[:6].astype(np.float32)
        qd = self.data.qvel[:6].astype(np.float32)
        tau = self.data.actuator_force[:6].astype(np.float32)
        err = (self.data.ctrl[:6] - self.data.qpos[:6]).astype(np.float32)
        obs = np.concatenate(
            [
                np.clip(q / 2.0, -3.0, 3.0),
                np.clip(qd / 3.0, -3.0, 3.0),
                np.clip(tau / 2.0, -3.0, 3.0),
                np.clip(err / 0.35, -3.0, 3.0),
            ]
        ).astype(np.float32)
        if proprio_noise_std > 0.0 and rng is not None:
            obs = obs + rng.normal(0.0, proprio_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def apply_external_wrench(self, body_name: str, force_xyz: tuple[float, float, float], torque_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        self.data.xfrc_applied[bid, :3] = force_xyz
        self.data.xfrc_applied[bid, 3:] = torque_xyz

    def clear_external_wrenches(self) -> None:
        self.data.xfrc_applied[:] = 0.0

    def step(
        self,
        target_q: np.ndarray,
        *,
        render_cameras: bool = False,
        blackout_wrist: bool = False,
        proprio_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        clipped = np.clip(
            target_q,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        self.data.ctrl[:6] = clipped

        peak_c: dict[str, float] = {}
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            cf = self._measure_contacts()
            if not peak_c:
                peak_c = dict(cf)
            else:
                for k, v in cf.items():
                    if v > peak_c[k]:
                        peak_c[k] = v

        obs_p = self.get_proprio_obs(proprio_noise_std=proprio_noise_std, rng=rng)
        eff = np.clip((clipped - self.data.qpos[:6]) / 0.4, -2.0, 2.0).astype(np.float32)

        # 6-D normalized tactile/contact vector (fixed jaw, moving jaw, tangential slip load, obs force, ext force sum)
        tactile = np.array(
            [
                min(peak_c["jaw_fixed_n"] / 4.0, 3.0),
                min(peak_c["jaw_moving_n"] / 4.0, 3.0),
                min(peak_c["jaw_tangential_n"] / 3.0, 3.0),
                min(peak_c["arm_obstacle_n"] / 5.0, 3.0),
                min(peak_c["arm_other_n"] / 5.0, 3.0),
                min(peak_c["jaw_pinch_n"] / 3.0, 3.0),
            ],
            dtype=np.float32,
        )

        if render_cameras:
            wrist_vis, _, _ = self.wrist_camera.read_spikes(blackout=blackout_wrist)
            assert self._cam_renderer is not None
            self._cam_renderer.update_scene(self.data, camera="workspace_overview_cam")
            ov_rgb = self._cam_renderer.render()
            ov_vis, _ = self.overview_encoder.encode(ov_rgb, blackout=False)
        else:
            wrist_vis = np.zeros(89, dtype=np.float32)
            ov_vis = np.zeros(89, dtype=np.float32)

        return {
            "proprio": obs_p,
            "efference": eff,
            "tactile": tactile,
            "wrist_vision": wrist_vis,
            "overview_vision": ov_vis,
            "contacts": peak_c,
            "tip_pos": self.tip_midpoint(),
        }

    def render_highres_views(self, out_dir: str | Path, prefix: str = "workbench", width: int = 640, height: int = 480) -> dict[str, str]:
        """Render high-resolution inspection PNGs of overview, side, and wrist views."""
        from PIL import Image

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}
        mujoco.mj_forward(self.model, self.data)
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        try:
            for cam_name in ("workspace_overview_cam", "side_inspection_cam", "esp_mosaico_cam"):
                renderer.update_scene(self.data, camera=cam_name)
                rgb = renderer.render()
                p = out_path / f"{prefix}_{cam_name}.png"
                Image.fromarray(rgb).save(p)
                saved[cam_name] = str(p)
        finally:
            renderer.close()
        return saved
