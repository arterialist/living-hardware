"""Multi-Corridor Unitree G1 Humanoid Detour & Delivery Bay (MuJoCo 4.0.0, `unitree_sdk2`).

Builds an asymmetric diamond-corridor robotics bay on top of DeepMind's official
29-DOF `assets/unitree_g1/scene_mjx.xml` (reusing `UnitreeG1LowCmd` / `UnitreeG1LowState`
from `mujoco4_unitree_g1_bay.py`):
  - Asymmetric Tolman diamond corridor:
      - Start junction `S`: `(-0.20, 0.00)` facing `+X`
      - Direct Short Corridor (2 hops): `S -> Short_Mid (1.05, 0.00) -> Goal (2.35, 0.00)`
      - Longer Detour Corridor (4 hops): `S -> Detour_A (0.05, 1.25) -> Detour_B (1.10, 1.35) -> Detour_C (2.15, 1.25) -> Goal (2.35, 0.00)`
  - Central steel/yellow divider wall (`x in [0.55, 1.65], y = +0.62`), wide `>= 0.70 m` openings at `S` and `Goal`.
  - Movable bright red/yellow physical safety barrier at `Short_Mid (1.05, 0.00)` when `barrier_active=True`,
    with explicit MuJoCo `<pair>` collisions against G1 torso/pelvis/legs/feet/hands.
  - Head-mounted neuromorphic camera (`g1_head_cam`) returning raw `85-D` `NeuromorphicEventEncoder`
    event spikes + visual contrast channel (`NO` oracle `barrier_active` flag exposed to agents!).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from esp_mosaico_camera import NeuromorphicEventEncoder
from mujoco4_unitree_g1_bay import (
    BASE_G1_SCENE_XML,
    DEFAULT_SDK2_KD,
    DEFAULT_SDK2_KP,
    FOOT_GEOMS_L,
    FOOT_GEOMS_R,
    HAND_GEOMS_L,
    HAND_GEOMS_R,
    UnitreeG1LowCmd,
    UnitreeG1LowState,
    _add_pair,
    _euler_to_quat,
    _lookat_quat,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

STATIONS: dict[str, tuple[float, float]] = {
    "S": (-0.20, 0.00),
    "Short_Mid": (1.05, 0.00),
    "Detour_A": (0.05, 1.25),
    "Detour_B": (1.10, 1.35),
    "Detour_C": (2.15, 1.25),
    "Goal": (2.35, 0.00),
}

G1_BODY_COLLISION_GEOMS = (
    "pelvis_collision",
    "torso_collision",
    "head_collision",
    "left_hip_collision",
    "right_hip_collision",
    "left_thigh_collision",
    "right_thigh_collision",
    "left_shin_collision",
    "right_shin_collision",
    "left_foot_box_collision",
    "right_foot_box_collision",
    "left_hand_collision",
    "right_hand_collision",
)


def build_unitree_g1_detour_bay_spec() -> mujoco.MjSpec:
    """Construct the asymmetric diamond-corridor Unitree G1 robotics bay MjSpec."""
    spec = mujoco.MjSpec.from_file(BASE_G1_SCENE_XML)
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.impratio = 1.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    tex_bay = spec.add_texture()
    tex_bay.name = "detour_floor_tex"
    tex_bay.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex_bay.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex_bay.rgb1 = [0.18, 0.22, 0.27]
    tex_bay.rgb2 = [0.13, 0.16, 0.21]
    tex_bay.mark = mujoco.mjtMark.mjMARK_EDGE
    tex_bay.markrgb = [0.30, 0.36, 0.44]
    tex_bay.width = 512
    tex_bay.height = 512

    mat_bay = spec.add_material()
    mat_bay.name = "detour_floor_mat"
    mat_bay.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "detour_floor_tex"
    mat_bay.texrepeat = [16.0, 16.0]
    mat_bay.texuniform = True
    mat_bay.reflectance = 0.10

    mat_steel = spec.add_material()
    mat_steel.name = "bay_wall_steel"
    mat_steel.rgba = [0.28, 0.32, 0.38, 1.0]
    mat_steel.specular = 0.45

    mat_yellow = spec.add_material()
    mat_yellow.name = "hazard_yellow"
    mat_yellow.rgba = [0.94, 0.74, 0.10, 1.0]
    mat_yellow.specular = 0.30

    mat_red = spec.add_material()
    mat_red.name = "barrier_red"
    mat_red.rgba = [0.90, 0.14, 0.12, 1.0]
    mat_red.specular = 0.35

    for g in spec.geoms:
        if g.name == "floor":
            g.material = "detour_floor_mat"
    for p in spec.pairs:
        if "foot" in p.name and "floor" in p.name:
            p.solref = [0.015, 1.2]

    wb = spec.worldbody

    l1 = wb.add_light()
    l1.pos = [1.0, -1.6, 3.6]
    l1.dir = [0.0, 0.45, -0.88]
    l1.diffuse = [0.80, 0.80, 0.82]
    l1.castshadow = True

    l2 = wb.add_light()
    l2.pos = [1.2, 2.2, 3.2]
    l2.dir = [-0.1, -0.55, -0.82]
    l2.diffuse = [0.42, 0.45, 0.50]
    l2.castshadow = False

    # Visual-only floor waypoint pads + station beacon pillars
    station_colors = {
        "S": [0.22, 0.52, 0.92, 0.92],
        "Short_Mid": [0.92, 0.62, 0.15, 0.90],
        "Detour_A": [0.16, 0.72, 0.82, 0.90],
        "Detour_B": [0.16, 0.72, 0.82, 0.90],
        "Detour_C": [0.16, 0.72, 0.82, 0.90],
        "Goal": [0.16, 0.84, 0.36, 0.95],
    }
    for sname, (sx, sy) in STATIONS.items():
        pad = wb.add_geom()
        pad.name = f"station_pad_{sname}"
        pad.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        pad.pos = [sx, sy, 0.0015]
        pad.size = [0.22, 0.0015, 0.0]
        pad.rgba = station_colors[sname]
        pad.contype = 0
        pad.conaffinity = 0

    # Delivery pedestal slightly beyond Goal (x = 2.75, y = 0.0) so it does not block Goal arrival
    ped = wb.add_body()
    ped.name = "goal_delivery_pedestal"
    ped.pos = [2.78, 0.0, 0.0]
    ped_col = ped.add_geom()
    ped_col.name = "goal_pedestal_base"
    ped_col.type = mujoco.mjtGeom.mjGEOM_BOX
    ped_col.pos = [0.0, 0.0, 0.38]
    ped_col.size = [0.18, 0.26, 0.38]
    ped_col.rgba = [0.18, 0.56, 0.32, 1.0]
    ped_col.contype = 0
    ped_col.conaffinity = 0
    ped_box = ped.add_geom()
    ped_box.name = "goal_beacon_cube"
    ped_box.type = mujoco.mjtGeom.mjGEOM_BOX
    ped_box.pos = [0.0, 0.0, 0.82]
    ped_box.size = [0.07, 0.07, 0.07]
    ped_box.rgba = [0.18, 0.92, 0.42, 1.0]
    ped_box.contype = 0
    ped_box.conaffinity = 0

    # Central divider wall separating Short Corridor (y ~ 0) from Detour Corridor (y ~ 1.25)
    divider_geoms: list[str] = []
    div_b = wb.add_body()
    div_b.name = "central_divider_wall"
    div_b.pos = [1.10, 0.62, 0.0]
    div_g = div_b.add_geom()
    div_g.name = "divider_wall_main"
    div_g.type = mujoco.mjtGeom.mjGEOM_BOX
    div_g.pos = [0.0, 0.0, 0.42]
    div_g.size = [0.55, 0.06, 0.42]
    div_g.material = "bay_wall_steel"
    divider_geoms.append("divider_wall_main")

    div_cap = div_b.add_geom()
    div_cap.name = "divider_wall_cap"
    div_cap.type = mujoco.mjtGeom.mjGEOM_BOX
    div_cap.pos = [0.0, 0.0, 0.86]
    div_cap.size = [0.56, 0.07, 0.025]
    div_cap.material = "hazard_yellow"
    div_cap.contype = 0
    div_cap.conaffinity = 0

    # Outer north wall & west/east boundary curbs (low south curb keeps 3/4 overview camera unobstructed)
    outer_specs = [
        ("north_outer_wall", [1.10, 1.98, 0.42], [1.95, 0.05, 0.42], "bay_wall_steel"),
        ("west_outer_wall", [-0.90, 0.62, 0.42], [0.05, 1.38, 0.42], "bay_wall_steel"),
        ("east_outer_wall", [3.08, 0.62, 0.42], [0.05, 1.38, 0.42], "bay_wall_steel"),
        ("south_curb_wall", [1.10, -0.78, 0.08], [1.95, 0.04, 0.08], "hazard_yellow"),
    ]
    for oname, opos, osize, omat in outer_specs:
        og = wb.add_geom()
        og.name = oname
        og.type = mujoco.mjtGeom.mjGEOM_BOX
        og.pos = opos
        og.size = osize
        og.material = omat
        divider_geoms.append(oname)

    # Movable bright red/yellow physical safety barrier (placed at Short_Mid (1.05, 0.0) when active)
    bar_b = wb.add_body()
    bar_b.name = "short_corridor_barrier"
    bar_b.pos = [-5.0, -5.0, 0.0]

    bar_main = bar_b.add_geom()
    bar_main.name = "barrier_core_geom"
    bar_main.type = mujoco.mjtGeom.mjGEOM_BOX
    bar_main.pos = [0.0, -0.06, 0.36]
    bar_main.size = [0.08, 0.64, 0.36]
    bar_main.material = "barrier_red"

    bar_stripe = bar_b.add_geom()
    bar_stripe.name = "barrier_top_stripe"
    bar_stripe.type = mujoco.mjtGeom.mjGEOM_BOX
    bar_stripe.pos = [0.0, -0.06, 0.74]
    bar_stripe.size = [0.09, 0.65, 0.03]
    bar_stripe.material = "hazard_yellow"
    bar_stripe.contype = 0
    bar_stripe.conaffinity = 0

    for g_body in G1_BODY_COLLISION_GEOMS:
        _add_pair(spec, f"pair_{g_body}_barrier", g_body, "barrier_core_geom", friction=0.85, condim=3)
        for w_name in divider_geoms:
            _add_pair(spec, f"pair_{g_body}_{w_name}", g_body, w_name, friction=0.85, condim=3)

    # Head-mounted neuromorphic camera on torso_link pitched slightly down toward corridor floor & barrier
    torso_b = spec.body("torso_link")
    head_cam = torso_b.add_camera()
    head_cam.name = "g1_head_cam"
    head_cam.pos = [0.075, 0.0, 0.43]
    head_cam.quat = _lookat_quat(np.array([0.075, 0.0, 0.43]), np.array([1.25, 0.0, 0.0]))
    head_cam.fovy = 72.0

    ov = wb.add_camera()
    ov.name = "bay_overview_cam"
    ov.pos = [1.05, -2.75, 2.75]
    ov.quat = _lookat_quat(np.array([1.05, -2.75, 2.75]), np.array([1.08, 0.58, 0.25]))
    ov.fovy = 54.0

    tc = wb.add_camera()
    tc.name = "bay_top_cam"
    tc.pos = [1.08, 0.58, 4.45]
    tc.quat = _lookat_quat(np.array([1.08, 0.58, 4.45]), np.array([1.08, 0.58, 0.0]), up=np.array([0.0, 1.0, 0.0]))
    tc.fovy = 54.0

    return spec


class UnitreeG1DetourBayEnv:
    """MuJoCo 4.0.0 Multi-Corridor Diamond Bay with unitree_sdk2 LowState/LowCmd & head-cam events."""

    def __init__(self, hz: float = 50.0, cam_wh: tuple[int, int] = (32, 32)) -> None:
        self.spec = build_unitree_g1_detour_bay_spec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))
        assert self.model.nu == 29

        self.base_forcerange = self.model.actuator_forcerange.copy()
        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.barrier_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "short_corridor_barrier")
        self.barrier_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "barrier_core_geom")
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

        self.q_stand = np.zeros(29, dtype=np.float64)
        self.q_stand[0], self.q_stand[3], self.q_stand[4] = -0.32, 0.62, -0.30
        self.q_stand[6], self.q_stand[9], self.q_stand[10] = -0.32, 0.62, -0.30
        self.q_stand[14] = 0.11
        self.q_stand[15], self.q_stand[16], self.q_stand[18] = 0.25, 0.24, 0.95
        self.q_stand[22], self.q_stand[23], self.q_stand[25] = 0.25, -0.24, 0.95

        self.cam_w, self.cam_h = cam_wh
        self._renderer: mujoco.Renderer | None = None
        self.head_encoder = NeuromorphicEventEncoder(event_thresh=0.030, grid_size=4)
        self.head_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "g1_head_cam")
        self._last_head_rgb: np.ndarray | None = None
        self.last_barrier_contact_n: float = 0.0

        self._fault_scales = np.ones(29, dtype=np.float64)
        self.reset(barrier_active=False)

    def _sensor_slice(self, name: str) -> slice:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return slice(int(self.model.sensor_adr[sid]), int(self.model.sensor_adr[sid]) + int(self.model.sensor_dim[sid]))

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.cam_h, width=self.cam_w)
        return self._renderer

    def set_barrier(self, active: bool) -> None:
        if active:
            self.model.body_pos[self.barrier_bid] = [1.05, 0.00, 0.0]
        else:
            self.model.body_pos[self.barrier_bid] = [-5.0, -5.0, 0.0]

    def reset(
        self,
        *,
        start_xy: tuple[float, float] = STATIONS["S"],
        yaw: float = 0.0,
        barrier_active: bool = False,
        q_init: np.ndarray | None = None,
    ) -> UnitreeG1LowState:
        mujoco.mj_resetData(self.model, self.data)
        self._fault_scales[:] = 1.0
        self.model.actuator_forcerange[:] = self.base_forcerange
        self.set_barrier(barrier_active)
        self.head_encoder.reset()

        q0 = self.q_stand if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[0:3] = [float(start_xy[0]), float(start_xy[1]), 0.82]
        self.data.qpos[3:7] = _euler_to_quat(0.0, 0.0, float(yaw))
        self.data.qpos[7:] = q0
        self.data.ctrl[:] = q0
        self.data.xfrc_applied[:] = 0.0

        self._apply_pd_gains(DEFAULT_SDK2_KP, DEFAULT_SDK2_KD)
        mujoco.mj_forward(self.model, self.data)
        l_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        r_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        min_fz = min(float(self.data.site_xpos[l_sid][2]), float(self.data.site_xpos[r_sid][2]))
        self.data.qpos[2] -= (min_fz + 0.001)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(12):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.read_low_state(render_head_cam=True)

    def _apply_pd_gains(self, kp: np.ndarray, kd: np.ndarray) -> None:
        eff_kp = kp * self._fault_scales
        eff_kd = kd * self._fault_scales
        self.model.actuator_gainprm[:, 0] = eff_kp
        self.model.actuator_biasprm[:, 1] = -eff_kp
        self.model.actuator_biasprm[:, 2] = -eff_kd

    def _compute_contact_forces(self) -> tuple[float, float, float, float, float]:
        lf, rf, lh, rh, bf = 0.0, 0.0, 0.0, 0.0, 0.0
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
            if g1 == self.barrier_gid or g2 == self.barrier_gid:
                bf += fn
        return lf, rf, lh, rh, bf

    def read_low_state(self, *, render_head_cam: bool = False) -> UnitreeG1LowState:
        lf, rf, lh, rh, bf = self._compute_contact_forces()
        self.last_barrier_contact_n = bf
        if render_head_cam:
            ren = self._ensure_renderer()
            ren.update_scene(self.data, camera=self.head_cam_id)
            rgb = ren.render()
            self._last_head_rgb = rgb.copy()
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

    def head_cam_event_obs(self) -> np.ndarray:
        """Return 85-D raw neuromorphic event spikes + 16x4 coarse R-minus-G contrast spike vector (no centroid/oracle)."""
        assert self._last_head_rgb is not None
        ren = self._ensure_renderer()
        ren.update_scene(self.data, camera=self.head_cam_id)
        rgb = ren.render()
        hv, _ = self.head_encoder.encode(rgb)
        # Raw 4x4 grid red-excess intensity channels (16-D) strictly from pixel RGB differences — zero centroids!
        f = rgb.astype(np.float32) / 255.0
        red_ex = np.clip(f[:, :, 0] - 0.5 * (f[:, :, 1] + f[:, :, 2]), 0.0, 1.0)
        h, w = red_ex.shape
        gh, gw = h // 4, w // 4
        grid16 = red_ex[: 4 * gh, : 4 * gw].reshape(4, gh, 4, gw).mean(axis=(1, 3)).reshape(-1)
        return np.concatenate([hv[:85], grid16.astype(np.float32)], axis=0)

    def step(self, cmd: UnitreeG1LowCmd | np.ndarray, *, render_head_cam: bool = False) -> UnitreeG1LowState:
        if isinstance(cmd, np.ndarray):
            q_eff = cmd
            self._apply_pd_gains(DEFAULT_SDK2_KP, DEFAULT_SDK2_KD)
        else:
            self._apply_pd_gains(cmd.kp, cmd.kd)
            safe_kp = np.maximum(cmd.kp * self._fault_scales, 1.0)
            q_eff = cmd.q + (cmd.kd * self._fault_scales * cmd.dq + cmd.tau) / safe_kp

        self.data.ctrl[:] = np.clip(q_eff, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.read_low_state(render_head_cam=render_head_cam)

    def is_fallen(self, st: UnitreeG1LowState) -> bool:
        return st.pelvis_z < 0.48 or st.upvector[2] < 0.65

    def render_rgb(self, camera_name: str = "bay_overview_cam", width: int = 960, height: int = 720) -> np.ndarray:
        ren = mujoco.Renderer(self.model, height=height, width=width)
        ren.update_scene(self.data, camera=camera_name)
        img = ren.render().copy()
        ren.close()
        return img

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
