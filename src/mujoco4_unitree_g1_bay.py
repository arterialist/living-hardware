"""Detailed Unitree G1 (29-DOF) MuJoCo 4.0.0 Robotics Test Bay (`unitree_sdk2`-compatible).

Builds a physically realistic, standards-compliant robotics test bay via `MjSpec`
on top of DeepMind's official `assets/unitree_g1/scene_mjx.xml` (29 actuated DOFs,
33.34 kg, `<freejoint/>` floating base, ZERO invisible pelvis support or upright springs):
  - Textured lab bay floor (`mu=1.0`) with yellow safety lane markings.
  - Low-friction ice patch (`mu=0.12`, `x in [0.55, 1.35]`) with explicit foot-ice `<pair>` contacts.
  - Modular uneven terrain tiles (`6..14 mm`) + gentle `4.5°` sloped ramp (`mu=0.85`).
  - Lab safety rails, stanchions, and mobile target workbench stand (`z = 0.80 m`) with
    clutter props and dynamic red-orange reach target (`G3`).
  - Multi-angle cameras: `g1_head_cam` (mounted on `torso_link` head), `bay_overview_cam`,
    `bay_side_cam`, and `bay_front_cam`.
  - Exact `unitree_sdk2`-aligned `UnitreeG1LowState` (29 motor states, torso/pelvis IMU,
    real `mj_contactForce` foot/hand contact forces, raw `89-D` `NeuromorphicEventEncoder`
    head-cam spikes) and `UnitreeG1LowCmd` (`q`, `dq`, `kp`, `kd`, `tau`).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from esp_mosaico_camera import NeuromorphicEventEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_G1_SCENE_XML = str(REPO_ROOT / "assets" / "unitree_g1" / "scene_mjx.xml")

FOOT_GEOMS_L = ("left_foot1_collision", "left_foot2_collision", "left_foot3_collision", "left_foot_box_collision")
FOOT_GEOMS_R = ("right_foot1_collision", "right_foot2_collision", "right_foot3_collision", "right_foot_box_collision")
HAND_GEOMS_L = ("left_hand_collision", "left_wrist_collision")
HAND_GEOMS_R = ("right_hand_collision", "right_wrist_collision")

# Realistic Unitree G1 SDK2 PD gains (Nm/rad, Nm*s/rad) within hardware actuator force limits
DEFAULT_SDK2_KP = np.array(
    [
        120.0, 120.0, 100.0, 160.0, 45.0, 45.0,   # left leg (0..5)
        120.0, 120.0, 100.0, 160.0, 45.0, 45.0,   # right leg (6..11)
        120.0, 120.0, 120.0,                      # waist (12..14)
        60.0, 60.0, 50.0, 60.0, 20.0, 20.0, 20.0, # left arm (15..21)
        60.0, 60.0, 50.0, 60.0, 20.0, 20.0, 20.0, # right arm (22..28)
    ],
    dtype=np.float64,
)
DEFAULT_SDK2_KD = np.array(
    [
        3.5, 3.5, 3.0, 4.5, 2.2, 2.2,
        3.5, 3.5, 3.0, 4.5, 2.2, 2.2,
        3.5, 3.5, 3.5,
        2.0, 2.0, 1.8, 2.0, 1.0, 1.0, 1.0,
        2.0, 2.0, 1.8, 2.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float64,
)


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


def _lookat_quat(cam_pos: np.ndarray, target_pos: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    fwd = target_pos - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    z_axis = -fwd
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0])
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.reshape(-1))
    return quat


def _add_pair(spec: mujoco.MjSpec, name: str, geom1: str, geom2: str, *, friction: float = 0.9, condim: int = 3) -> None:
    p = spec.add_pair()
    p.name = name
    p.geomname1 = geom1
    p.geomname2 = geom2
    p.condim = condim
    p.solref = [0.015, 1.2]
    p.friction = [friction, friction, 0.005, 0.0001, 0.0001]


def build_unitree_g1_bay_spec() -> mujoco.MjSpec:
    """Construct the detailed Unitree G1 robotics test bay MjSpec."""
    spec = mujoco.MjSpec.from_file(BASE_G1_SCENE_XML)
    # Match DeepMind official scene_mjx.xml solver defaults (avoids elliptic foot-capsule snap artifacts)
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.impratio = 1.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    # Upgrade bay floor material + add realistic textures
    tex_bay = spec.add_texture()
    tex_bay.name = "bay_floor_tex"
    tex_bay.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_bay.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex_bay.rgb1 = [0.18, 0.22, 0.28]
    tex_bay.rgb2 = [0.13, 0.17, 0.22]
    tex_bay.mark = mujoco.mjtMark.mjMARK_EDGE
    tex_bay.markrgb = [0.32, 0.38, 0.46]
    tex_bay.width = 512
    tex_bay.height = 512

    mat_bay = spec.add_material()
    mat_bay.name = "bay_floor_mat"
    mat_bay.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "bay_floor_tex"
    mat_bay.texrepeat = [16.0, 16.0]
    mat_bay.texuniform = True
    mat_bay.reflectance = 0.12

    mat_ice = spec.add_material()
    mat_ice.name = "ice_patch_mat"
    mat_ice.rgba = [0.36, 0.72, 0.90, 0.94]
    mat_ice.specular = 0.25
    mat_ice.shininess = 0.45
    mat_ice.reflectance = 0.08

    mat_wood = spec.add_material()
    mat_wood.name = "stand_wood_mat"
    mat_wood.rgba = [0.58, 0.42, 0.26, 1.0]
    mat_wood.specular = 0.25

    mat_steel = spec.add_material()
    mat_steel.name = "bay_steel_mat"
    mat_steel.rgba = [0.30, 0.34, 0.39, 1.0]
    mat_steel.specular = 0.55

    mat_rail = spec.add_material()
    mat_rail.name = "safety_yellow_mat"
    mat_rail.rgba = [0.92, 0.72, 0.10, 1.0]
    mat_rail.specular = 0.35

    for g in spec.geoms:
        if g.name == "floor":
            g.material = "bay_floor_mat"
    for p in spec.pairs:
        if "foot" in p.name and "floor" in p.name:
            p.solref = [0.015, 1.2]

    wb = spec.worldbody

    # Overhead studio bay lights
    l1 = wb.add_light()
    l1.pos = [0.6, -1.8, 3.2]
    l1.dir = [0.0, 0.5, -0.85]
    l1.diffuse = [0.78, 0.78, 0.80]
    l1.castshadow = True

    l2 = wb.add_light()
    l2.pos = [-1.2, 1.8, 2.8]
    l2.dir = [0.4, -0.5, -0.75]
    l2.diffuse = [0.40, 0.42, 0.48]
    l2.castshadow = False

    # Visual-only yellow safety lane strips along walking corridor (y = +/-0.58m)
    for idx, y_lane in enumerate((-0.58, 0.58)):
        strip = wb.add_geom()
        strip.name = f"safety_lane_{idx}"
        strip.type = mujoco.mjtGeom.mjGEOM_BOX
        strip.size = [1.95, 0.025, 0.0005]
        strip.pos = [1.25, y_lane, 0.0006]
        strip.material = "safety_yellow_mat"
        strip.contype = 0
        strip.conaffinity = 0

    # Walkable low-friction ice patch (x in [0.76, 1.52], mu = 0.12, z_top = 0.003m)
    ice_g = wb.add_geom()
    ice_g.name = "ice_patch"
    ice_g.type = mujoco.mjtGeom.mjGEOM_BOX
    ice_g.size = [0.38, 0.48, 0.0015]
    ice_g.pos = [1.14, 0.0, 0.0015]
    ice_g.material = "ice_patch_mat"

    # Walkable modular uneven terrain plates (x in [1.60, 2.34], heights 5..12 mm)
    tile_specs = [
        ("uneven_tile_0", [1.70, -0.18, 0.003], [0.10, 0.22, 0.003], [0.36, 0.40, 0.45, 1.0]),
        ("uneven_tile_1", [1.70,  0.18, 0.005], [0.10, 0.22, 0.005], [0.44, 0.39, 0.33, 1.0]),
        ("uneven_tile_2", [1.92, -0.16, 0.006], [0.10, 0.24, 0.006], [0.38, 0.44, 0.39, 1.0]),
        ("uneven_tile_3", [1.92,  0.20, 0.0035], [0.10, 0.20, 0.0035], [0.42, 0.38, 0.44, 1.0]),
        ("uneven_tile_4", [2.16,  0.00, 0.005], [0.12, 0.42, 0.005], [0.35, 0.39, 0.44, 1.0]),
    ]
    walkable_geoms: list[tuple[str, float]] = [("ice_patch", 0.12)]
    for tname, tpos, tsize, trgba in tile_specs:
        tg = wb.add_geom()
        tg.name = tname
        tg.type = mujoco.mjtGeom.mjGEOM_BOX
        tg.pos = tpos
        tg.size = tsize
        tg.rgba = trgba
        walkable_geoms.append((tname, 0.88))

    # Gentle 4.5-degree sloped ramp at end of test lane (x in [2.32, 3.04])
    ramp_g = wb.add_geom()
    ramp_g.name = "sloped_ramp"
    ramp_g.type = mujoco.mjtGeom.mjGEOM_BOX
    ramp_g.pos = [2.68, 0.0, 0.015]
    ramp_g.size = [0.36, 0.46, 0.012]
    ramp_g.quat = _euler_to_quat(0.0, -0.078, 0.0)
    ramp_g.rgba = [0.44, 0.40, 0.35, 1.0]
    walkable_geoms.append(("sloped_ramp", 0.85))

    # Add explicit contact pairs for every walkable tile/ice/ramp with G1's foot capsules
    for gname, mu in walkable_geoms:
        for fgeom in FOOT_GEOMS_L[:3] + FOOT_GEOMS_R[:3]:
            _add_pair(spec, f"pair_{fgeom}_{gname}", fgeom, gname, friction=mu, condim=3)

    # Perimeter lab bay safety rails & stanchions (wide y = +/-1.32m so cameras inside bay are unobstructed)
    for side_idx, y_rail in enumerate((-1.32, 1.32)):
        for p_idx, x_post in enumerate((-0.65, 0.55, 1.75, 2.95)):
            post = wb.add_geom()
            post.name = f"rail_post_{side_idx}_{p_idx}"
            post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            post.pos = [x_post, y_rail, 0.45]
            post.size = [0.025, 0.45, 0.0]
            post.material = "bay_steel_mat"
            post.contype = 0
            post.conaffinity = 0
        for h_idx, z_bar in enumerate((0.45, 0.88)):
            bar = wb.add_geom()
            bar.name = f"rail_bar_{side_idx}_{h_idx}"
            bar.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            bar.pos = [1.15, y_rail, z_bar]
            bar.size = [0.018, 1.85, 0.0]
            bar.quat = _euler_to_quat(0.0, math.pi / 2.0, 0.0)
            bar.material = "safety_yellow_mat" if h_idx == 1 else "bay_steel_mat"
            bar.contype = 0
            bar.conaffinity = 0

    # Mobile lab workbench / target stand (positioned in front for G3, rolled aside for G1/G2)
    stand = wb.add_body()
    stand.name = "target_workbench"
    stand.pos = [-0.95, -0.95, 0.0]  # parked aside by default; moved via model.body_pos in G3!

    top_g = stand.add_geom()
    top_g.name = "workbench_top"
    top_g.type = mujoco.mjtGeom.mjGEOM_BOX
    top_g.pos = [0.0, 0.0, 0.72]
    top_g.size = [0.18, 0.34, 0.02]
    top_g.material = "stand_wood_mat"

    for leg_i, (lx, ly) in enumerate(((-0.14, -0.28), (-0.14, 0.28), (0.14, -0.28), (0.14, 0.28))):
        lg = stand.add_geom()
        lg.name = f"workbench_leg_{leg_i}"
        lg.type = mujoco.mjtGeom.mjGEOM_BOX
        lg.pos = [lx, ly, 0.35]
        lg.size = [0.022, 0.022, 0.35]
        lg.material = "bay_steel_mat"
        lg.contype = 0
        lg.conaffinity = 0

    # Clutter props on the workbench (for visual depth in head_cam)
    prop_b = stand.add_geom()
    prop_b.name = "workbench_blue_fixture"
    prop_b.type = mujoco.mjtGeom.mjGEOM_BOX
    prop_b.pos = [0.08, -0.25, 0.775]
    prop_b.size = [0.035, 0.04, 0.035]
    prop_b.rgba = [0.16, 0.42, 0.82, 1.0]

    prop_y = stand.add_geom()
    prop_y.name = "workbench_yellow_cup"
    prop_y.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    prop_y.pos = [0.08, 0.25, 0.78]
    prop_y.size = [0.032, 0.04, 0.0]
    prop_y.rgba = [0.92, 0.74, 0.14, 1.0]

    # Dynamic red-orange reach target body (moved per episode)
    tgt_b = wb.add_body()
    tgt_b.name = "reach_target_body"
    tgt_b.pos = [-0.95, -0.95, 0.775]
    tgt_g = tgt_b.add_geom()
    tgt_g.name = "reach_target_geom"
    tgt_g.type = mujoco.mjtGeom.mjGEOM_BOX
    tgt_g.size = [0.032, 0.032, 0.032]
    tgt_g.rgba = [0.92, 0.20, 0.14, 1.0]

    # Explicit hand/wrist pairs against workbench_top & reach_target_geom
    for hg in HAND_GEOMS_L + HAND_GEOMS_R:
        _add_pair(spec, f"pair_{hg}_wb", hg, "workbench_top", friction=0.8, condim=3)
        _add_pair(spec, f"pair_{hg}_tgt", hg, "reach_target_geom", friction=0.8, condim=3)

    # Head-mounted neuromorphic camera on torso_link (pitched down -24 deg toward hands & workbench)
    torso_b = spec.body("torso_link")
    head_cam = torso_b.add_camera()
    head_cam.name = "g1_head_cam"
    head_cam.pos = [0.075, 0.0, 0.43]
    head_cam.quat = _lookat_quat(np.array([0.075, 0.0, 0.43]), np.array([0.48, 0.0, 0.14]))
    head_cam.fovy = 68.0

    # External bay cameras for rendering & visual inspection (unobstructed inside bay)
    ov = wb.add_camera()
    ov.name = "bay_overview_cam"
    ov.pos = [1.85, -1.95, 1.65]
    ov.quat = _lookat_quat(np.array([1.85, -1.95, 1.65]), np.array([0.85, 0.0, 0.50]))
    ov.fovy = 52.0

    sc = wb.add_camera()
    sc.name = "bay_side_cam"
    sc.pos = [0.35, -1.24, 0.72]
    sc.quat = _lookat_quat(np.array([0.35, -1.24, 0.72]), np.array([0.25, 0.0, 0.65]))
    sc.fovy = 64.0

    fc = wb.add_camera()
    fc.name = "bay_front_cam"
    fc.pos = [2.15, 0.0, 0.95]
    fc.quat = _lookat_quat(np.array([2.15, 0.0, 0.95]), np.array([0.0, 0.0, 0.68]))
    fc.fovy = 45.0

    return spec


@dataclasses.dataclass
class UnitreeG1LowCmd:
    """`unitree_sdk2`-compatible LowCmd_ motor command (29-DOF)."""

    q: np.ndarray        # [29] desired joint positions (rad)
    dq: np.ndarray       # [29] desired joint velocities (rad/s)
    kp: np.ndarray       # [29] proportional stiffness (Nm/rad)
    kd: np.ndarray       # [29] damping (Nm*s/rad)
    tau: np.ndarray      # [29] feedforward torque (Nm)

    @classmethod
    def default(cls, q: np.ndarray) -> "UnitreeG1LowCmd":
        return cls(
            q=q.astype(np.float64).copy(),
            dq=np.zeros(29, dtype=np.float64),
            kp=DEFAULT_SDK2_KP.copy(),
            kd=DEFAULT_SDK2_KD.copy(),
            tau=np.zeros(29, dtype=np.float64),
        )


@dataclasses.dataclass
class UnitreeG1LowState:
    """`unitree_sdk2`-compatible LowState_ (29 motors, IMU, foot/hand contacts, head-cam spikes)."""

    timestamp: float
    motor_q: np.ndarray
    motor_dq: np.ndarray
    motor_tau_est: np.ndarray
    imu_quat: np.ndarray
    imu_gyro: np.ndarray
    imu_accel: np.ndarray
    upvector: np.ndarray
    left_foot_force_n: float
    right_foot_force_n: float
    left_hand_force_n: float
    right_hand_force_n: float
    pelvis_z: float
    pelvis_xy: np.ndarray
    com_xy: np.ndarray
    left_palm_pos: np.ndarray
    right_palm_pos: np.ndarray
    head_vision: np.ndarray  # 85-D raw NeuromorphicEventEncoder grid spikes (centroids strictly excluded!)

    def to_proprio_imu_vec(self, q_ref: np.ndarray) -> np.ndarray:
        """103-D normalized LowState proprio + IMU + normalized foot-contact vector."""
        return np.concatenate(
            [
                np.clip((self.motor_q - q_ref) / 1.0, -3.0, 3.0),         # 29
                np.clip(self.motor_dq / 5.0, -3.0, 3.0),                  # 29
                np.clip(self.motor_tau_est / 50.0, -3.0, 3.0),            # 29
                np.clip(self.imu_gyro / 3.0, -3.0, 3.0),                  # 3
                np.clip(self.imu_accel / 15.0, -3.0, 3.0),                # 3
                np.clip(self.upvector, -1.5, 1.5),                        # 3
                np.clip(self.imu_quat[1:4] * 3.0, -3.0, 3.0),             # 3
                np.array(
                    [
                        min(self.left_foot_force_n / 250.0, 2.5),
                        min(self.right_foot_force_n / 250.0, 2.5),
                        min(self.left_hand_force_n / 20.0, 2.5),
                        min(self.right_hand_force_n / 20.0, 2.5),
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)


class UnitreeG1TestBayEnv:
    """MuJoCo 4.0.0 Unitree G1 Test Bay Environment with real SDK2 schema & head-cam events."""

    def __init__(self, hz: float = 100.0, cam_wh: tuple[int, int] = (32, 32)) -> None:
        self.spec = build_unitree_g1_bay_spec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))
        assert self.model.nu == 29

        self.base_gainprm = self.model.actuator_gainprm.copy()
        self.base_biasprm = self.model.actuator_biasprm.copy()
        self.base_forcerange = self.model.actuator_forcerange.copy()

        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.wb_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_workbench")
        self.tgt_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "reach_target_body")

        self.left_palm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
        self.right_palm_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

        self._s_gyro = self._sensor_slice("gyro_pelvis")
        self._s_accel = self._sensor_slice("accelerometer_pelvis")
        self._s_quat = self._sensor_slice("orientation_pelvis")
        self._s_up = self._sensor_slice("upvector_pelvis")

        self._lfoot_gids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS_L}
        self._rfoot_gids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_GEOMS_R}
        self._lhand_gids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in HAND_GEOMS_L}
        self._rhand_gids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in HAND_GEOMS_R}

        # Balanced crouched athletic standing pose (CoM centered over foot support polygon x=+0.045m)
        self.q_stand = np.zeros(29, dtype=np.float64)
        self.q_stand[0], self.q_stand[3], self.q_stand[4] = -0.32, 0.62, -0.30
        self.q_stand[6], self.q_stand[9], self.q_stand[10] = -0.32, 0.62, -0.30
        self.q_stand[14] = 0.11  # subtle forward waist pitch centers CoM over foot mid-sole
        self.q_stand[15], self.q_stand[16], self.q_stand[18] = 0.25, 0.24, 0.95
        self.q_stand[22], self.q_stand[23], self.q_stand[25] = 0.25, -0.24, 0.95

        self.cam_w, self.cam_h = cam_wh
        self._renderer: mujoco.Renderer | None = None
        self.head_encoder = NeuromorphicEventEncoder(event_thresh=0.035, grid_size=4)
        self.head_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "g1_head_cam")

        self._fault_scales = np.ones(29, dtype=np.float64)
        self.reset()

    def _sensor_slice(self, name: str) -> slice:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return slice(adr, adr + dim)

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.cam_h, width=self.cam_w)
        return self._renderer

    def set_joint_fault(self, joint_indices: list[int], torque_scale: float = 0.40) -> None:
        self._fault_scales[:] = 1.0
        for idx in joint_indices:
            self._fault_scales[idx] = float(torque_scale)
            self.model.actuator_forcerange[idx] = self.base_forcerange[idx] * max(float(torque_scale), 1e-4)

    def clear_faults(self) -> None:
        self._fault_scales[:] = 1.0
        self.model.actuator_forcerange[:] = self.base_forcerange

    def configure_bay(
        self,
        *,
        workbench_active: bool = False,
        target_pos: tuple[float, float, float] = (0.42, -0.14, 0.775),
    ) -> None:
        if workbench_active:
            self.model.body_pos[self.wb_bid] = [0.52, 0.0, 0.0]
            self.model.body_pos[self.tgt_bid] = list(target_pos)
        else:
            self.model.body_pos[self.wb_bid] = [-0.95, -0.95, 0.0]
            self.model.body_pos[self.tgt_bid] = [-0.95, -0.95, 0.775]

    def reset(
        self,
        *,
        start_xy: tuple[float, float] = (0.0, 0.0),
        workbench_active: bool = False,
        target_pos: tuple[float, float, float] = (0.42, -0.14, 0.775),
        q_init: np.ndarray | None = None,
    ) -> UnitreeG1LowState:
        mujoco.mj_resetData(self.model, self.data)
        self.clear_faults()
        self.configure_bay(workbench_active=workbench_active, target_pos=target_pos)
        self.head_encoder.reset()

        q0 = self.q_stand if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[0:3] = [float(start_xy[0]), float(start_xy[1]), 0.82]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:] = q0
        self.data.ctrl[:] = q0
        self.data.xfrc_applied[:] = 0.0

        # Apply SDK2 default PD stiffness and snap feet flush onto ground (zero drop bounce!)
        self._apply_pd_gains(DEFAULT_SDK2_KP, DEFAULT_SDK2_KD)
        mujoco.mj_forward(self.model, self.data)
        l_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        r_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        min_foot_z = min(float(self.data.site_xpos[l_sid][2]), float(self.data.site_xpos[r_sid][2]))
        self.data.qpos[2] -= (min_foot_z + 0.001)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(12):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.read_low_state(render_head_cam=workbench_active)

    def _apply_pd_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        eff_kp = kp * self._fault_scales
        eff_kd = kd * self._fault_scales
        self.model.actuator_gainprm[:, 0] = eff_kp
        self.model.actuator_biasprm[:, 1] = -eff_kp
        self.model.actuator_biasprm[:, 2] = -eff_kd

    def _compute_contact_forces(self) -> tuple[float, float, float, float]:
        lf, rf, lh, rh = 0.0, 0.0, 0.0, 0.0
        buf = np.zeros(6, dtype=np.float64)
        for c_id in range(self.data.ncon):
            con = self.data.contact[c_id]
            g1, g2 = int(con.geom1), int(con.geom2)
            mujoco.mj_contactForce(self.model, self.data, c_id, buf)
            fn = float(abs(buf[0]))
            if g1 in self._lfoot_gids or g2 in self._lfoot_gids:
                lf += fn
            if g1 in self._rfoot_gids or g2 in self._rfoot_gids:
                rf += fn
            if g1 in self._lhand_gids or g2 in self._lhand_gids:
                lh += fn
            if g1 in self._rhand_gids or g2 in self._rhand_gids:
                rh += fn
        return lf, rf, lh, rh

    def read_low_state(self, *, render_head_cam: bool = False) -> UnitreeG1LowState:
        lf, rf, lh, rh = self._compute_contact_forces()
        if render_head_cam:
            ren = self._ensure_renderer()
            ren.update_scene(self.data, camera=self.head_cam_id)
            rgb = ren.render()
            hv, _ = self.head_encoder.encode(rgb)
            hv = hv[:85].copy()
        else:
            hv = np.zeros(85, dtype=np.float32)

        return UnitreeG1LowState(
            timestamp=float(self.data.time),
            motor_q=self.data.qpos[7:].copy(),
            motor_dq=self.data.qvel[6:].copy(),
            motor_tau_est=self.data.actuator_force.copy(),
            imu_quat=self.data.sensordata[self._s_quat].copy(),
            imu_gyro=self.data.sensordata[self._s_gyro].copy(),
            imu_accel=self.data.sensordata[self._s_accel].copy(),
            upvector=self.data.sensordata[self._s_up].copy(),
            left_foot_force_n=lf,
            right_foot_force_n=rf,
            left_hand_force_n=lh,
            right_hand_force_n=rh,
            pelvis_z=float(self.data.xpos[self.pelvis_bid][2]),
            pelvis_xy=self.data.xpos[self.pelvis_bid][:2].copy(),
            com_xy=self.data.subtree_com[self.pelvis_bid][:2].copy(),
            left_palm_pos=self.data.site_xpos[self.left_palm_sid].copy(),
            right_palm_pos=self.data.site_xpos[self.right_palm_sid].copy(),
            head_vision=hv,
        )

    def step(
        self,
        cmd: UnitreeG1LowCmd | np.ndarray,
        *,
        torso_push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
        hand_load_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
        render_head_cam: bool = False,
    ) -> UnitreeG1LowState:
        if isinstance(cmd, np.ndarray):
            q_des = cmd
            self._apply_pd_gains(DEFAULT_SDK2_KP, DEFAULT_SDK2_KD)
            q_eff = q_des
        else:
            self._apply_pd_gains(cmd.kp, cmd.kd)
            safe_kp = np.maximum(cmd.kp * self._fault_scales, 1.0)
            # Translate LowCmd (q, dq, tau) into position actuator target
            q_eff = cmd.q + (cmd.kd * self._fault_scales * cmd.dq + cmd.tau) / safe_kp

        self.data.ctrl[:] = np.clip(
            q_eff,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        self.data.xfrc_applied[:] = 0.0
        if any(abs(x) > 1e-6 for x in torso_push_force_n):
            self.data.xfrc_applied[self.torso_bid, 0:3] = torso_push_force_n
        if any(abs(x) > 1e-6 for x in hand_load_force_n):
            rw_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
            self.data.xfrc_applied[rw_bid, 0:3] = hand_load_force_n

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.read_low_state(render_head_cam=render_head_cam)

    def is_fallen(self, st: UnitreeG1LowState) -> bool:
        return st.pelvis_z < 0.48 or st.upvector[2] < 0.65

    def render_rgb(self, camera_name: str = "bay_overview_cam", width: int = 800, height: int = 600) -> np.ndarray:
        ren = mujoco.Renderer(self.model, height=height, width=width)
        ren.update_scene(self.data, camera=camera_name)
        img = ren.render().copy()
        ren.close()
        return img

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
