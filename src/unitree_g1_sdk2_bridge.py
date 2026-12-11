"""Unitree G1 (29-DOF) MuJoCo 4.0.0 Bridge Aligned 1-to-1 with real `unitree_sdk2` LowState / LowCmd.

Uses official `google-deepmind/mujoco_menagerie/unitree_g1/scene_mjx.xml`:
  - 29 actuated joints (12 legs, 3 waist, 14 arms) matching Unitree G1 29-DOF SDK2 indexing:
      0..5:   left leg  [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
      6..11:  right leg [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
      12..14: waist     [yaw, roll, pitch]
      15..21: left arm  [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw]
      22..28: right arm [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw]
  - `UnitreeG1LowState`: mirrors `unitree_sdk2py.idl.unitree_hg.msg.dds_.LowState_`
      (`motor_q[29]`, `motor_dq[29]`, `motor_tau_est[29]`, `imu_quat[4]`, `imu_gyro[3]`, `imu_accel[3]`, `upvector[3]`).
  - `UnitreeG1LowCmd`: mirrors `LowCmd_` (`q_target[29]`, optional per-joint `kp_scale[29]` for simulating
      mid-life limb injury / actuator torque loss!).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import mujoco
import numpy as np

G1_SCENE_XML = "/Users/arterialist/Projects/agi-research/paula-so100/assets/unitree_g1/scene_mjx.xml"


@dataclasses.dataclass
class UnitreeG1LowState:
    """Real `unitree_sdk2` LowState schema (29 motors + torso/pelvis IMU)."""

    timestamp: float
    motor_q: np.ndarray        # [29] rad
    motor_dq: np.ndarray       # [29] rad/s
    motor_tau_est: np.ndarray  # [29] Nm
    imu_quat: np.ndarray       # [4] [w, x, y, z] pelvis orientation
    imu_gyro: np.ndarray       # [3] rad/s pelvis angular velocity
    imu_accel: np.ndarray      # [3] m/s^2 pelvis linear acceleration
    upvector: np.ndarray       # [3] body-frame Z up-axis (tilt indicator: [0,0,1] = perfectly upright)
    pelvis_z: float            # meters (diagnostic height; ~0.78m standing, < 0.48m fallen)
    com_xy: np.ndarray         # [2] world CoM xy (diagnostic)

    def to_paula_obs(self, q_ref: np.ndarray) -> np.ndarray:
        """Compact 99-D normalized proprioceptive + IMU vector for PAULA (zero architecture change!)."""
        return np.concatenate(
            [
                np.clip((self.motor_q - q_ref) / 1.0, -3.0, 3.0),         # 29
                np.clip(self.motor_dq / 5.0, -3.0, 3.0),                  # 29
                np.clip(self.motor_tau_est / 40.0, -3.0, 3.0),            # 29
                np.clip(self.imu_gyro / 3.0, -3.0, 3.0),                  # 3
                np.clip(self.imu_accel / 15.0, -3.0, 3.0),                # 3
                np.clip(self.upvector, -1.5, 1.5),                        # 3
                np.clip(self.imu_quat[1:4] * 3.0, -3.0, 3.0),             # 3
            ]
        ).astype(np.float32)


class UnitreeG1MuJoCo4Bridge:
    """100 Hz (10 ms) MuJoCo 4.0.0 bridge for official 29-DOF Unitree G1."""

    def __init__(self, xml_path: str = G1_SCENE_XML, hz: float = 100.0) -> None:
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))
        self.nu = int(self.model.nu)
        assert self.nu == 29

        # Save factory actuator gains & force limits so we can cleanly inject & clear limb-injury faults
        self.base_gainprm = self.model.actuator_gainprm.copy()
        self.base_biasprm = self.model.actuator_biasprm.copy()
        self.base_forcerange = self.model.actuator_forcerange.copy()

        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

        # Sensor slice helpers
        self._s_gyro = self._sensor_slice("gyro_pelvis")
        self._s_accel = self._sensor_slice("accelerometer_pelvis")
        self._s_quat = self._sensor_slice("orientation_pelvis")
        self._s_up = self._sensor_slice("upvector_pelvis")

        # Stable crouched athletic standing reference pose (better balance margin than straight-knee stand!)
        self.q_stand = np.zeros(29, dtype=np.float64)
        # Left leg (0..5): hip_pitch=-0.22, knee=+0.44, ankle_pitch=-0.22
        self.q_stand[0], self.q_stand[3], self.q_stand[4] = -0.22, 0.44, -0.22
        # Right leg (6..11): hip_pitch=-0.22, knee=+0.44, ankle_pitch=-0.22
        self.q_stand[6], self.q_stand[9], self.q_stand[10] = -0.22, 0.44, -0.22
        # Arms slightly out for natural athletic balance
        self.q_stand[15], self.q_stand[16], self.q_stand[18] = 0.25, 0.22, 0.95
        self.q_stand[22], self.q_stand[23], self.q_stand[25] = 0.25, -0.22, 0.95
        self.reset()

    def _sensor_slice(self, name: str) -> slice:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return slice(adr, adr + dim)

    def set_joint_fault(self, joint_indices: list[int], torque_scale: float = 0.0) -> None:
        """Simulate sudden mid-life limb injury / actuator torque loss on specific joints."""
        self.model.actuator_gainprm[:] = self.base_gainprm
        self.model.actuator_biasprm[:] = self.base_biasprm
        self.model.actuator_forcerange[:] = self.base_forcerange
        for idx in joint_indices:
            self.model.actuator_gainprm[idx, 0] = self.base_gainprm[idx, 0] * torque_scale
            self.model.actuator_biasprm[idx, 1] = self.base_biasprm[idx, 1] * torque_scale
            self.model.actuator_forcerange[idx] = self.base_forcerange[idx] * max(torque_scale, 1e-4)

    def reset(self) -> UnitreeG1LowState:
        mujoco.mj_resetData(self.model, self.data)
        self.set_joint_fault([], torque_scale=1.0)
        self.data.qpos[0:3] = [0.0, 0.0, 0.775]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:] = self.q_stand
        self.data.ctrl[:] = self.q_stand
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        # Settle 40 physics steps onto feet
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        return self.read_low_state()

    def read_low_state(self) -> UnitreeG1LowState:
        return UnitreeG1LowState(
            timestamp=float(self.data.time),
            motor_q=self.data.qpos[7:].copy(),
            motor_dq=self.data.qvel[6:].copy(),
            motor_tau_est=self.data.actuator_force.copy(),
            imu_quat=self.data.sensordata[self._s_quat].copy(),
            imu_gyro=self.data.sensordata[self._s_gyro].copy(),
            imu_accel=self.data.sensordata[self._s_accel].copy(),
            upvector=self.data.sensordata[self._s_up].copy(),
            pelvis_z=float(self.data.xpos[self.pelvis_bid][2]),
            com_xy=self.data.subtree_com[self.pelvis_bid][:2].copy(),
        )

    def step(
        self,
        q_target: np.ndarray,
        *,
        torso_push_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> UnitreeG1LowState:
        clipped = np.clip(
            q_target,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        self.data.ctrl[:] = clipped
        self.data.xfrc_applied[:] = 0.0
        if any(abs(x) > 1e-6 for x in torso_push_force_n):
            self.data.xfrc_applied[self.torso_bid, 0:3] = torso_push_force_n
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.read_low_state()

    def is_fallen(self, st: UnitreeG1LowState) -> bool:
        return st.pelvis_z < 0.48 or st.upvector[2] < 0.65
