"""MuJoCo 4.0.0 Tabletop Visuomotor Environment for Official trs_so_arm100 + Simulated ESP-Mosaico Wrist Cam.

Constructs a standards-compliant MuJoCo 4 scene using MjSpec on top of DeepMind's
official `trs_so_arm100/scene.xml`, adding:
  - Wrist-mounted `esp_mosaico_cam` (fovy=72 deg) + dark-teal visual camera housing on `Fixed_Jaw`
    looking straight forward along the jaws (-Y local axis), with runtime camera-strap bump support!
  - Bright red target block (`target_red`), bright blue target block (`target_blue`), and a
    controllable yellow obstacle barrier (`obstacle_yellow`) on the tabletop in front of the arm.
  - Exact contact force measurement (`mj_contactForce`) between arm geoms and tabletop objects,
    plus 24-D proprioceptive state + 6-D motor efference copy + 89-D neuromorphic visual spikes.
"""

from __future__ import annotations

import math
import pathlib
from typing import Any

import mujoco
import numpy as np

from esp_mosaico_camera import ESPMosaicoCamera

BASE_SCENE_XML = "/Users/arterialist/Projects/agi-research/paula-so100/assets/trs_so_arm100/scene.xml"


def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert XYZ intrinsic Euler angles (rad) to MuJoCo [w, x, y, z] quaternion."""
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


def build_tabletop_spec() -> mujoco.MjSpec:
    """Extend official trs_so_arm100/scene.xml via MuJoCo 4 MjSpec (strict SI units)."""
    spec = mujoco.MjSpec.from_file(BASE_SCENE_XML)

    # Attach ESP-Mosaico wrist camera & lightweight visual housing to Fixed_Jaw
    jaw_body = spec.body("Fixed_Jaw")
    if jaw_body is None:
        raise RuntimeError("Could not locate Fixed_Jaw body in trs_so_arm100")

    # Visual ESP-Mosaico camera module mounted cleanly on top of wrist housing (Fixed_Jaw local -X is world +Z!)
    cam_geom = jaw_body.add_geom()
    cam_geom.name = "esp_mosaico_body"
    cam_geom.type = mujoco.mjtGeom.mjGEOM_BOX
    cam_geom.size = [0.008, 0.014, 0.012]
    cam_geom.pos = [-0.032, -0.025, 0.0]
    cam_geom.rgba = [0.06, 0.36, 0.42, 1.0]
    cam_geom.contype = 0
    cam_geom.conaffinity = 0
    cam_geom.mass = 0.018  # ~18g real ESP32 camera module!

    # Wrist-mounted camera centered on top of Fixed_Jaw looking straight forward along jaws (-Y local)
    # with upright image (+Y_cam aligned with -X_jaw = world +Z)!
    cam = jaw_body.add_camera()
    cam.name = "esp_mosaico_cam"
    cam.pos = [-0.036, -0.030, 0.0]
    cam.quat = [0.582583, -0.40075, -0.582579, -0.400747]
    cam.fovy = 76.0

    # Add matte light-gray tabletop mat under the workspace for crisp color contrast
    mat_geom = spec.worldbody.add_geom()
    mat_geom.name = "tabletop_mat"
    mat_geom.type = mujoco.mjtGeom.mjGEOM_BOX
    mat_geom.size = [0.45, 0.45, 0.002]
    mat_geom.pos = [0.0, -0.25, 0.001]
    mat_geom.rgba = [0.82, 0.84, 0.86, 1.0]
    mat_geom.contype = 1
    mat_geom.conaffinity = 1

    # Add Target Red (left-front workspace, mocap=True so experiments can reposition cleanly OR dynamic)
    # Using mocap bodies with full collision enabled gives exact deterministic placement AND real
    # MuJoCo contact forces against the arm's collision meshes!
    b_red = spec.worldbody.add_body()
    b_red.name = "target_red"
    b_red.mocap = True
    b_red.pos = [-0.085, -0.32, 0.042]
    g_red = b_red.add_geom()
    g_red.name = "target_red_geom"
    g_red.type = mujoco.mjtGeom.mjGEOM_BOX
    g_red.size = [0.032, 0.032, 0.040]
    g_red.rgba = [0.92, 0.12, 0.10, 1.0]
    g_red.friction = [0.9, 0.01, 0.001]

    # Add Target Blue (right-front workspace)
    b_blue = spec.worldbody.add_body()
    b_blue.name = "target_blue"
    b_blue.mocap = True
    b_blue.pos = [0.085, -0.32, 0.042]
    g_blue = b_blue.add_geom()
    g_blue.name = "target_blue_geom"
    g_blue.type = mujoco.mjtGeom.mjGEOM_BOX
    g_blue.size = [0.032, 0.032, 0.040]
    g_blue.rgba = [0.10, 0.28, 0.94, 1.0]
    g_blue.friction = [0.9, 0.01, 0.001]

    # Add Yellow Obstacle Barrier (rigid physical barrier that can slide in front of a target or center!)
    b_obs = spec.worldbody.add_body()
    b_obs.name = "obstacle_yellow"
    b_obs.mocap = True
    b_obs.pos = [0.40, -0.30, 0.065]  # Parked out of the way initially
    g_obs = b_obs.add_geom()
    g_obs.name = "obstacle_yellow_geom"
    g_obs.type = mujoco.mjtGeom.mjGEOM_BOX
    g_obs.size = [0.055, 0.022, 0.065]
    g_obs.rgba = [0.96, 0.84, 0.08, 1.0]
    g_obs.friction = [0.9, 0.01, 0.001]

    return spec


class MuJoCo4TabletopVisuomotorEnv:
    """40 Hz tabletop visuomotor MuJoCo 4.0.0 environment with simulated ESP-Mosaico wrist camera."""

    def __init__(self, hz: float = 40.0, cam_size: tuple[int, int] = (32, 32)) -> None:
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.spec = build_tabletop_spec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))

        self.jaw_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        self.tip_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad_1")
        self.cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "esp_mosaico_cam")
        self.base_cam_quat = self.model.cam_quat[self.cam_id].copy()
        self.base_jaw_mass = float(self.model.body_mass[self.jaw_body_id])

        # Mocap body indices
        self.mocap_red = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_red")])
        self.mocap_blue = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_blue")])
        self.mocap_obs = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_yellow")])

        # Geom sets for exact contact force attribution
        self.geom_red = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_red_geom")
        self.geom_blue = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "target_blue_geom")
        self.geom_obs = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_yellow_geom")
        self.arm_geom_ids = {
            gid
            for gid in range(self.model.ngeom)
            if self.model.geom_bodyid[gid] not in (0,)
            and gid not in (self.geom_red, self.geom_blue, self.geom_obs)
        }

        # Tucked-back upright observing pose looking cleanly down & forward at tabletop workspace
        self.ready_q = np.array([0.0, -2.05, 2.15, 0.45, 0.0, 0.35], dtype=np.float64)

        self.camera = ESPMosaicoCamera(
            source="mujoco",
            size=cam_size,
            mj_model=self.model,
            mj_data=self.data,
            cam_name="esp_mosaico_cam",
        )
        self.camera.open()
        self.reset()

    def close(self) -> None:
        self.camera.close()

    def set_camera_bump_deg(self, yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> None:
        """Simulate a bumped/slipped ESP-Mosaico wrist-camera strap by rotating cam_quat."""
        dq = _euler_to_quat(math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg))
        self.model.cam_quat[self.cam_id] = _quat_mul(self.base_cam_quat, dq)

    def set_payload_kg(self, extra_kg: float) -> None:
        self.model.body_mass[self.jaw_body_id] = self.base_jaw_mass + float(extra_kg)

    def set_objects(
        self,
        *,
        red_pos: tuple[float, float, float] | None = None,
        blue_pos: tuple[float, float, float] | None = None,
        obs_pos: tuple[float, float, float] | None = None,
    ) -> None:
        if red_pos is not None:
            self.data.mocap_pos[self.mocap_red] = red_pos
        if blue_pos is not None:
            self.data.mocap_pos[self.mocap_blue] = blue_pos
        if obs_pos is not None:
            self.data.mocap_pos[self.mocap_obs] = obs_pos

    def reset(
        self,
        *,
        q_init: np.ndarray | None = None,
        red_pos: tuple[float, float, float] = (-0.09, -0.34, 0.042),
        blue_pos: tuple[float, float, float] = (0.09, -0.34, 0.042),
        obs_pos: tuple[float, float, float] = (0.45, -0.30, 0.065),
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_camera_bump_deg(0.0, 0.0, 0.0)
        self.set_payload_kg(0.0)
        q0 = self.ready_q if q_init is None else np.asarray(q_init, dtype=np.float64)
        self.data.qpos[:] = q0
        self.data.ctrl[:] = q0
        self.data.qfrc_applied[:] = 0.0
        self.set_objects(red_pos=red_pos, blue_pos=blue_pos, obs_pos=obs_pos)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(30):
            mujoco.mj_step(self.model, self.data)
        self.camera.encoder.reset()

    def tip_position(self) -> np.ndarray:
        return self.data.geom_xpos[self.tip_geom_id].copy()

    def get_contact_forces(self) -> dict[str, float]:
        """Return exact normal contact force (Newtons) between arm and each tabletop object."""
        f_red = 0.0
        f_blue = 0.0
        f_obs = 0.0
        f_total = 0.0
        c_vec = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            other = None
            if g1 in self.arm_geom_ids:
                other = g2
            elif g2 in self.arm_geom_ids:
                other = g1
            if other is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, c_vec)
            fn = float(np.linalg.norm(c_vec[:3]))
            if other == self.geom_red:
                f_red += fn
            elif other == self.geom_blue:
                f_blue += fn
            elif other == self.geom_obs:
                f_obs += fn
            if other in (self.geom_red, self.geom_blue, self.geom_obs):
                f_total += fn
        return {
            "force_red_n": f_red,
            "force_blue_n": f_blue,
            "force_obs_n": f_obs,
            "force_total_n": f_total,
        }

    def get_proprio_obs(self, proprio_noise_std: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
        q = self.data.qpos.astype(np.float32)
        qd = self.data.qvel.astype(np.float32)
        tau = self.data.actuator_force.astype(np.float32)
        err = (self.data.ctrl - self.data.qpos).astype(np.float32)
        obs = np.concatenate([
            np.clip(q / 2.0, -3.0, 3.0),
            np.clip(qd / 3.0, -3.0, 3.0),
            np.clip(tau / 2.0, -3.0, 3.0),
            np.clip(err / 0.35, -3.0, 3.0),
        ]).astype(np.float32)
        if proprio_noise_std > 0.0 and rng is not None:
            obs = obs + rng.normal(0.0, proprio_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def step(
        self,
        target_q: np.ndarray,
        *,
        blackout: bool = False,
        proprio_noise_std: float = 0.0,
        rng: np.random.Generator | None = None,
        render_vision: bool = True,
    ) -> dict[str, Any]:
        clipped = np.clip(
            target_q,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        self.data.ctrl[:] = clipped
        # Track peak contact force across physics substeps so fast impacts are never missed!
        peak_forces = {"force_red_n": 0.0, "force_blue_n": 0.0, "force_obs_n": 0.0, "force_total_n": 0.0}
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            cf = self.get_contact_forces()
            for k in peak_forces:
                if cf[k] > peak_forces[k]:
                    peak_forces[k] = cf[k]

        obs_p = self.get_proprio_obs(proprio_noise_std=proprio_noise_std, rng=rng)
        eff = np.clip((clipped - self.data.qpos) / 0.4, -2.0, 2.0).astype(np.float32)

        if render_vision:
            vis_vec, vis_info, rgb = self.camera.read_spikes(blackout=blackout)
        else:
            vis_vec = np.zeros(89, dtype=np.float32)
            vis_info = {}
            rgb = None

        return {
            "proprio": obs_p,
            "efference": eff,
            "vision": vis_vec,
            "vis_info": vis_info,
            "rgb": rgb,
            "contacts": peak_forces,
            "tip_pos": self.tip_position(),
        }
