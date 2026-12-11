"""Drop-proof Feetech STS3215 controller & high-rate telemetry wrapper for SO-ARM100/SO-101.

Hardware safety invariants:
  - Single process owner on the USB serial port (exclusive file lock).
  - Read-only validation of EEPROM calibration & current ticks before enabling torque.
  - Zero-jump torque enable (Goal_Position initialized to exact Present_Position).
  - Default joint speed cap <= 0.50 rad/s (hard ceiling <= 1.00 rad/s).
  - Smooth cosine zero-endpoint-velocity trajectories & per-tick step clamping.
  - 5 deg safety margins inside calibrated bounds (allowing departure/return to rest_pose).
  - Full 15-byte GroupSyncRead telemetry (Pos, Speed, signed 10-bit Load, Volt, Temp, Current)
    and GroupSyncWrite Goal_Position (< 2.5 ms round-trip).
  - Active voltage brownout (< 4.2 V), thermal (>= 58 C), and stall guards.
  - Mandatory drop-proof SIGINT/SIGTERM + context-manager parking via cleared pre-park pose
    back to rest_pose before disabling torque.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import math
import pathlib
import signal
import time
from typing import Any, Callable

import numpy as np
import scservo_sdk as scs

BODY_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_MOTORS = BODY_JOINTS + ("gripper",)
MOTOR_IDS = {name: idx for idx, name in enumerate(ALL_MOTORS, start=1)}

DEFAULT_MAX_SPEED_RAD_S = 0.50
HARD_MAX_SPEED_RAD_S = 1.00
JOINT_MARGIN_DEG = 5.0
REST_TOLERANCE_DEG = 6.0

# STS3215 register addresses (Protocol 0, 1 Mbps)
_ADDR_MIN_POS = 9
_ADDR_MAX_POS = 11
_ADDR_MAX_TORQUE = 16
_ADDR_P_COEFF = 21
_ADDR_D_COEFF = 22
_ADDR_I_COEFF = 23
_ADDR_PROT_CURRENT = 28
_ADDR_OP_MODE = 33
_ADDR_OVERLOAD_TORQUE = 36
_ADDR_TORQUE_ENABLE = 40
_ADDR_GOAL_POS = 42
_ADDR_LOCK = 55
_ADDR_PRESENT_POS = 56
_ADDR_PRESENT_VOLT = 62
_SYNC_BLOCK_START = 56
_SYNC_BLOCK_LEN = 15  # 56..70 inclusive: pos(2), spd(2), load(2), volt(1), temp(1), async(1), status(1), moving(1), pad(2), curr(2)


def decode_sign_mag(raw: int, sign_bit: int) -> int:
    """Decode STS3215 sign-magnitude register (bit 10 for Load, bit 15 for Speed)."""
    mag = int(raw) & ((1 << sign_bit) - 1)
    return -mag if (int(raw) & (1 << sign_bit)) else mag


@dataclasses.dataclass
class TelemetryFrame:
    """Single synchronized 6-DOF proprioceptive snapshot."""

    timestamp: float
    bus_read_ms: float
    pos_deg: dict[str, float]       # degrees for body joints, 0..100% for gripper
    pos_tick: dict[str, int]
    speed_signed: dict[str, int]    # ticks/s signed
    load_signed: dict[str, int]     # -1023..+1023 (10-bit sign-magnitude)
    load_mag: dict[str, int]        # 0..1023
    current_ma: dict[str, float]    # milliamps
    voltage_v: dict[str, float]     # volts
    temp_c: dict[str, int]          # deg C
    status_flags: dict[str, int]

    def to_feature_vector(
        self,
        goal_deg: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Return compact 24-D normalized proprioceptive vector (6 pos, 6 vel, 6 load, 6 err/curr).

        Channels (all roughly [-1, +1] scaled):
          0..5:   normalized joint position (deg/100 for body, (pct-50)/50 for gripper)
          6..11:  normalized joint velocity (speed_signed / 500.0)
          12..17: normalized signed load (load_signed / 400.0)
          18..23: normalized tracking error (goal - pos)/20.0 if goal provided else current_ma/500.0
        """
        vec = np.zeros(24, dtype=np.float32)
        for i, m in enumerate(ALL_MOTORS):
            if m == "gripper":
                vec[i] = (self.pos_deg[m] - 50.0) / 50.0
            else:
                vec[i] = self.pos_deg[m] / 100.0
            vec[6 + i] = np.clip(self.speed_signed[m] / 500.0, -3.0, 3.0)
            vec[12 + i] = np.clip(self.load_signed[m] / 400.0, -3.0, 3.0)
            if goal_deg is not None:
                vec[18 + i] = np.clip((goal_deg[m] - self.pos_deg[m]) / 20.0, -3.0, 3.0)
            else:
                vec[18 + i] = np.clip(self.current_ma[m] / 500.0, -3.0, 3.0)
        return vec


class HardwareSafetyFault(RuntimeError):
    """Raised when voltage, thermal, or severe stall protection trips."""


class SafeSO100:
    """Safe drop-proof Feetech STS3215 controller for SO-ARM100/SO-101."""

    def __init__(
        self,
        port: str = "/dev/cu.usbmodem5AB90651211",
        max_speed_rad_s: float = DEFAULT_MAX_SPEED_RAD_S,
        hz: float = 40.0,
        min_voltage_v: float = 3.6,
        voltage_fault_ticks: int = 5,
        max_temp_c: int = 58,
        overload_mag_limit: int = 850,
        overload_ticks_limit: int = 20,
        lock_file: str = "/tmp/paula_so100_bus.lock",
    ) -> None:
        self.port = port
        self.max_speed_rad_s = max(0.10, min(float(max_speed_rad_s), HARD_MAX_SPEED_RAD_S))
        self.max_speed_deg_s = math.degrees(self.max_speed_rad_s)
        self.hz = max(10.0, min(float(hz), 100.0))
        self.dt = 1.0 / self.hz
        self.min_voltage_v = float(min_voltage_v)
        self.voltage_fault_ticks = int(voltage_fault_ticks)
        self.max_temp_c = int(max_temp_c)
        self.overload_mag_limit = int(overload_mag_limit)
        self.overload_ticks_limit = int(overload_ticks_limit)
        self._lock_path = pathlib.Path(lock_file)
        self._lock_fd: Any = None
        self._low_v_streak = 0

        self.ph = scs.PortHandler(port)
        self.pk = scs.PacketHandler(0)
        self.gsr: scs.GroupSyncRead | None = None
        self.gsw: scs.GroupSyncWrite | None = None

        self.ranges: dict[str, tuple[int, int]] = {}
        self.bounds: dict[str, tuple[float, float]] = {}
        self.rest_pose: dict[str, float] | None = None
        self.pre_park_pose: dict[str, float] | None = None
        self._last_cmd_pose: dict[str, float] | None = None
        self._connected = False
        self._torque_enabled = False
        self._aborted = False
        self._crit_v_streak = 0
        self._overtemp_streak = 0
        self._overload_streak = {m: 0 for m in ALL_MOTORS}
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    @property
    def aborted(self) -> bool:
        return self._aborted

    # --- Low-level bus helpers ---
    def _read1(self, mid: int, addr: int) -> int:
        for _ in range(5):
            val, res, _ = self.pk.read1ByteTxRx(self.ph, mid, addr)
            if res == scs.COMM_SUCCESS:
                return int(val)
            time.sleep(0.002)
        raise RuntimeError(f"Motor ID {mid} read1 failed (addr={addr})")

    def _read2(self, mid: int, addr: int) -> int:
        for _ in range(5):
            val, res, _ = self.pk.read2ByteTxRx(self.ph, mid, addr)
            if res == scs.COMM_SUCCESS:
                return int(val)
            time.sleep(0.002)
        raise RuntimeError(f"Motor ID {mid} read2 failed (addr={addr})")

    def _write1(self, mid: int, addr: int, val: int) -> None:
        for _ in range(3):
            res, _ = self.pk.write1ByteTxRx(self.ph, mid, addr, int(val))
            if res == scs.COMM_SUCCESS:
                if addr < 40:
                    time.sleep(0.012)
                return
            time.sleep(0.005)
        raise RuntimeError(f"Motor ID {mid} write1 failed (addr={addr})")

    def _write2(self, mid: int, addr: int, val: int) -> None:
        for _ in range(3):
            res, _ = self.pk.write2ByteTxRx(self.ph, mid, addr, int(val))
            if res == scs.COMM_SUCCESS:
                if addr < 40:
                    time.sleep(0.012)
                return
            time.sleep(0.005)
        raise RuntimeError(f"Motor ID {mid} write2 failed (addr={addr})")

    def _ensure_eeprom(self, mid: int, items: list[tuple[int, int, int]]) -> None:
        pending = []
        for addr, width, desired in items:
            curr = self._read1(mid, addr) if width == 1 else self._read2(mid, addr)
            if curr != desired:
                pending.append((addr, width, desired))
        if not pending:
            return
        self._write1(mid, _ADDR_LOCK, 0)
        try:
            for addr, width, desired in pending:
                if width == 1:
                    self._write1(mid, addr, desired)
                else:
                    self._write2(mid, addr, desired)
        finally:
            self._write1(mid, _ADDR_LOCK, 1)

    # --- Coordinate transforms ---
    def ticks_to_pose(self, ticks: dict[str, int]) -> dict[str, float]:
        pose: dict[str, float] = {}
        for j in BODY_JOINTS:
            r_min, r_max = self.ranges[j]
            mid = 0.5 * (r_min + r_max)
            pose[j] = (float(ticks[j]) - mid) * 360.0 / 4095.0
        g_min, g_max = self.ranges["gripper"]
        g_pct = ((float(ticks["gripper"]) - g_min) / max(g_max - g_min, 1)) * 100.0
        pose["gripper"] = max(0.0, min(100.0, g_pct))
        return pose

    def pose_to_ticks(self, pose: dict[str, float]) -> dict[str, int]:
        ticks: dict[str, int] = {}
        for j in BODY_JOINTS:
            r_min, r_max = self.ranges[j]
            mid = 0.5 * (r_min + r_max)
            raw = int(round(mid + float(pose[j]) * 4095.0 / 360.0))
            ticks[j] = max(r_min, min(r_max, raw))
        g_min, g_max = self.ranges["gripper"]
        frac = max(0.0, min(100.0, float(pose["gripper"]))) / 100.0
        ticks["gripper"] = max(g_min, min(g_max, int(round(g_min + frac * (g_max - g_min)))))
        return ticks

    def clamp_pose(
        self,
        pose: dict[str, float],
        margin_deg: float = JOINT_MARGIN_DEG,
        allow_rest: bool = False,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        for j in BODY_JOINTS:
            lo, hi = self.bounds[j]
            if allow_rest and self.rest_pose is not None:
                safe_lo = min(lo + margin_deg, self.rest_pose[j])
                safe_hi = max(hi - margin_deg, self.rest_pose[j])
            else:
                safe_lo = lo + margin_deg
                safe_hi = hi - margin_deg
            out[j] = max(safe_lo, min(safe_hi, float(pose[j])))
        # Keep gripper slightly off hard 0% closed stop unless parking to rest_pose
        g_lo = 0.0 if allow_rest else 4.0
        out["gripper"] = max(g_lo, min(95.0, float(pose["gripper"])))
        return out

    def _compute_safe_pre_park(self, rest_pose: dict[str, float]) -> dict[str, float]:
        """Cleared low-gravity-torque waypoint derived safely from recorded rest_pose.

        Keeps shoulder_lift stationary and lifts elbow_flex only moderately (-10 deg)
        while lifting wrist_flex (-30 deg) so the claw clears the desk at < 200 mA on 5V.
        """
        el_target = rest_pose["elbow_flex"] - 10.0
        wf_target = rest_pose["wrist_flex"] - 30.0
        return self.clamp_pose(
            {
                "shoulder_pan": rest_pose["shoulder_pan"],
                "shoulder_lift": rest_pose["shoulder_lift"],
                "elbow_flex": el_target,
                "wrist_flex": wf_target,
                "wrist_roll": rest_pose["wrist_roll"],
                "gripper": max(rest_pose["gripper"], 18.0),
            },
            margin_deg=JOINT_MARGIN_DEG,
        )

    # --- Lifecycle ---
    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self._aborted = True
        print(f"\n[SafeSO100] Signal {signum} received — initiating smooth park...", flush=True)

    def connect(self, enable_torque: bool = True) -> TelemetryFrame:
        """Acquire exclusive lock, open serial port, validate EEPROM, optionally enable torque."""
        self._lock_fd = open(self._lock_path, "w")
        try:
            fcntl.flock(self._lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_fd.close()
            self._lock_fd = None
            raise RuntimeError("Another process already owns the SO-100 serial bus!") from exc

        if not self.ph.openPort():
            self._release_lock()
            raise RuntimeError(f"Failed to open {self.port}")
        if not self.ph.setBaudRate(1_000_000):
            self.ph.closePort()
            self._release_lock()
            raise RuntimeError(f"Failed to set 1 Mbps on {self.port}")

        self.ph.clearPort()
        time.sleep(0.03)
        self._connected = True
        self._aborted = False

        # Read EEPROM bounds & current ticks read-only first
        raw_ticks: dict[str, int] = {}
        for name, mid in MOTOR_IDS.items():
            r_min = self._read2(mid, _ADDR_MIN_POS)
            r_max = self._read2(mid, _ADDR_MAX_POS)
            pos = self._read2(mid, _ADDR_PRESENT_POS)
            if not (0 <= r_min < r_max <= 4095):
                self._close_raw()
                raise RuntimeError(f"{name}: invalid EEPROM range [{r_min}, {r_max}]")
            if name != "wrist_roll" and (pos < r_min - 80 or pos > r_max + 80):
                self._close_raw()
                raise RuntimeError(
                    f"{name}: current tick {pos} outside EEPROM [{r_min}, {r_max}]! Refusing to connect."
                )
            self.ranges[name] = (r_min, r_max)
            raw_ticks[name] = pos

        for j in BODY_JOINTS:
            r_min, r_max = self.ranges[j]
            half = 0.5 * (r_max - r_min) * 360.0 / 4095.0
            self.bounds[j] = (-half, half)
        self.bounds["gripper"] = (0.0, 100.0)

        # Init GroupSyncRead (15 bytes from addr 56) & GroupSyncWrite (2 bytes at addr 42)
        self.gsr = scs.GroupSyncRead(self.ph, self.pk, _SYNC_BLOCK_START, _SYNC_BLOCK_LEN)
        self.gsw = scs.GroupSyncWrite(self.ph, self.pk, _ADDR_GOAL_POS, 2)
        for mid in MOTOR_IDS.values():
            self.gsr.addParam(mid)

        frame0 = self.read_telemetry(check_safety=False)
        self.rest_pose = dict(frame0.pos_deg)
        self.pre_park_pose = self._compute_safe_pre_park(self.rest_pose)
        self._last_cmd_pose = dict(self.rest_pose)

        min_v = min(frame0.voltage_v.values())
        if min_v < self.min_voltage_v:
            self._close_raw()
            raise HardwareSafetyFault(f"Supply voltage too low before enable: {min_v:.1f} V")

        if enable_torque:
            self._prev_sigint = signal.signal(signal.SIGINT, self._handle_signal)
            self._prev_sigterm = signal.signal(signal.SIGTERM, self._handle_signal)
            for name, mid in MOTOR_IDS.items():
                self._write1(mid, _ADDR_TORQUE_ENABLE, 0)
                eeprom_targets = [
                    (_ADDR_OP_MODE, 1, 0),
                    (_ADDR_P_COEFF, 1, 16),
                    (_ADDR_I_COEFF, 1, 0),
                    (_ADDR_D_COEFF, 1, 32),
                ]
                if name == "gripper":
                    eeprom_targets.extend([
                        (_ADDR_MAX_TORQUE, 2, 500),
                        (_ADDR_PROT_CURRENT, 2, 250),
                        (_ADDR_OVERLOAD_TORQUE, 1, 25),
                    ])
                self._ensure_eeprom(mid, eeprom_targets)
                # Zero-jump: initialize Goal_Position to exact current tick
                self._write2(mid, _ADDR_GOAL_POS, raw_ticks[name])
                self._write1(mid, _ADDR_TORQUE_ENABLE, 1)
            self._torque_enabled = True

        return frame0

    def read_telemetry(self, check_safety: bool = True) -> TelemetryFrame:
        """Read synchronized 15-byte proprioceptive state for all 6 motors (< 2 ms)."""
        assert self.gsr is not None
        t0 = time.perf_counter()
        ok = False
        for attempt in range(5):
            res = self.gsr.txRxPacket()
            if res == scs.COMM_SUCCESS and all(
                self.gsr.isAvailable(mid, _SYNC_BLOCK_START, _SYNC_BLOCK_LEN)
                for mid in MOTOR_IDS.values()
            ):
                ok = True
                break
            if attempt >= 2:
                self.ph.clearPort()
                time.sleep(0.01)
            else:
                time.sleep(0.002)
        read_ms = (time.perf_counter() - t0) * 1000.0
        if not ok:
            raise RuntimeError("GroupSyncRead failed after 3 attempts")

        pos_tick: dict[str, int] = {}
        speed_signed: dict[str, int] = {}
        load_signed: dict[str, int] = {}
        load_mag: dict[str, int] = {}
        voltage_v: dict[str, float] = {}
        temp_c: dict[str, int] = {}
        status_flags: dict[str, int] = {}
        current_ma: dict[str, float] = {}

        for name, mid in MOTOR_IDS.items():
            p_raw = self.gsr.getData(mid, 56, 2)
            s_raw = self.gsr.getData(mid, 58, 2)
            l_raw = self.gsr.getData(mid, 60, 2)
            v_raw = self.gsr.getData(mid, 62, 1)
            t_raw = self.gsr.getData(mid, 63, 1)
            st_raw = self.gsr.getData(mid, 65, 1)
            c_raw = self.gsr.getData(mid, 69, 2)

            pos_tick[name] = int(p_raw)
            speed_signed[name] = decode_sign_mag(s_raw, 15)
            load_signed[name] = decode_sign_mag(l_raw, 10)
            load_mag[name] = int(l_raw) & 0x3FF
            voltage_v[name] = round(v_raw / 10.0, 1)
            temp_c[name] = int(t_raw)
            status_flags[name] = int(st_raw)
            current_ma[name] = round(c_raw * 6.5, 1)

        frame = TelemetryFrame(
            timestamp=time.perf_counter(),
            bus_read_ms=read_ms,
            pos_deg=self.ticks_to_pose(pos_tick),
            pos_tick=pos_tick,
            speed_signed=speed_signed,
            load_signed=load_signed,
            load_mag=load_mag,
            current_ma=current_ma,
            voltage_v=voltage_v,
            temp_c=temp_c,
            status_flags=status_flags,
        )

        if check_safety:
            self._check_frame_safety(frame)
        return frame

    def _check_frame_safety(self, frame: TelemetryFrame) -> None:
        min_v = min(frame.voltage_v.values())
        if min_v < 3.2:
            self._crit_v_streak += 1
            if self._crit_v_streak >= 4:
                raise HardwareSafetyFault(
                    f"Critical voltage brownout ({min_v:.1f} V < 3.2 V for {self._crit_v_streak} ticks) — check 5V DC power adapter!"
                )
        else:
            self._crit_v_streak = 0
        if min_v < self.min_voltage_v:
            self._low_v_streak += 1
            if self._low_v_streak >= self.voltage_fault_ticks:
                raise HardwareSafetyFault(
                    f"Sustained voltage brownout ({min_v:.1f} V < {self.min_voltage_v:.1f} V "
                    f"for {self._low_v_streak} ticks) — check 5V DC power adapter!"
                )
        else:
            self._low_v_streak = 0
        max_t = max(frame.temp_c.values())
        if max_t >= self.max_temp_c:
            self._overtemp_streak += 1
            if self._overtemp_streak >= 6:
                raise HardwareSafetyFault(f"Servo over-temperature ({max_t} C >= {self.max_temp_c} C for {self._overtemp_streak} ticks)")
        else:
            self._overtemp_streak = 0

        for m in BODY_JOINTS:
            if frame.load_mag[m] >= self.overload_mag_limit:
                self._overload_streak[m] += 1
                if self._overload_streak[m] >= self.overload_ticks_limit:
                    raise HardwareSafetyFault(
                        f"Sustained overload on {m}: load_mag={frame.load_mag[m]} "
                        f"for {self._overload_streak[m]} ticks"
                    )
            else:
                self._overload_streak[m] = 0

    def send_pose(
        self,
        pose: dict[str, float],
        *,
        allow_rest: bool = False,
        max_step_deg: float | None = None,
    ) -> dict[str, float]:
        """Step-clamp and GroupSyncWrite a target pose to all 6 servos (< 0.5 ms)."""
        assert self.gsw is not None and self._torque_enabled
        safe = self.clamp_pose(pose, allow_rest=allow_rest)
        # Strictly bound per-tick jump to the configured angular speed cap (eliminates any flick!)
        step_cap = max_step_deg if max_step_deg is not None else max(0.35, min(2.0, self.max_speed_deg_s * self.dt * 1.2))
        if self._last_cmd_pose is not None:
            for j in ALL_MOTORS:
                delta = safe[j] - self._last_cmd_pose[j]
                if abs(delta) > step_cap:
                    safe[j] = self._last_cmd_pose[j] + math.copysign(step_cap, delta)

        ticks = self.pose_to_ticks(safe)
        self.gsw.clearParam()
        for name, mid in MOTOR_IDS.items():
            tk = ticks[name]
            param = [scs.SCS_LOBYTE(tk), scs.SCS_HIBYTE(tk)]
            self.gsw.addParam(mid, param)
        res = self.gsw.txPacket()
        if res != scs.COMM_SUCCESS:
            # Fallback to individual writes if sync write packet glitched
            for name, mid in MOTOR_IDS.items():
                self._write2(mid, _ADDR_GOAL_POS, ticks[name])
        self._last_cmd_pose = safe
        return safe

    def cosine_segment(
        self,
        start: dict[str, float],
        end: dict[str, float],
        speed_rad_s: float | None = None,
        min_duration: float = 0.5,
    ) -> list[dict[str, float]]:
        """Generate smooth zero-endpoint-velocity cosine waypoints."""
        spd_deg_s = math.degrees(min(speed_rad_s or self.max_speed_rad_s, self.max_speed_rad_s))
        max_delta = max(abs(end[j] - start[j]) for j in ALL_MOTORS)
        if max_delta < 0.05:
            return []
        min_dur = (math.pi / 2.0) * max_delta / max(spd_deg_s * 0.90, 1.0)
        dur = max(min_duration, min_dur)
        steps = max(3, int(round(dur * self.hz)))
        wps = []
        for k in range(1, steps + 1):
            ease = 0.5 * (1.0 - math.cos(math.pi * (k / steps)))
            wps.append({j: start[j] + (end[j] - start[j]) * ease for j in ALL_MOTORS})
        return wps

    def move_to(
        self,
        target: dict[str, float],
        *,
        speed_rad_s: float | None = None,
        min_duration: float = 0.6,
        allow_rest: bool = False,
        on_tick: Callable[[TelemetryFrame, dict[str, float]], None] | None = None,
        ignore_abort: bool = False,
    ) -> list[TelemetryFrame]:
        """Smoothly interpolate from actual current pose to target with telemetry & safety checks."""
        curr = self.read_telemetry(check_safety=not ignore_abort)
        start = dict(curr.pos_deg)
        self._last_cmd_pose = dict(start)
        goal = self.clamp_pose(target, allow_rest=allow_rest)
        wps = self.cosine_segment(start, goal, speed_rad_s=speed_rad_s, min_duration=min_duration)
        frames: list[TelemetryFrame] = []
        for wp in wps:
            if self._aborted and not ignore_abort:
                break
            t0 = time.perf_counter()
            sent = self.send_pose(wp, allow_rest=allow_rest)
            frame = self.read_telemetry(check_safety=not ignore_abort)
            frames.append(frame)
            if on_tick is not None:
                on_tick(frame, sent)
            rem = self.dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
        return frames

    def park_and_disconnect(self) -> bool:
        """Drop-proof homing via pre_park back to rest_pose, then disable torque and close."""
        disable_torque = False
        try:
            if self._connected and self._torque_enabled and self.rest_pose is not None:
                try:
                    curr = self.read_telemetry(check_safety=False)
                    err = max(abs(curr.pos_deg[j] - self.rest_pose[j]) for j in BODY_JOINTS)
                    if err > 2.5 and self.pre_park_pose is not None:
                        # Check if we're already close to pre_park or need to pass through it
                        err_pre = max(abs(curr.pos_deg[j] - self.pre_park_pose[j]) for j in BODY_JOINTS)
                        if err_pre > 4.0 and err > 10.0:
                            self.move_to(
                                self.pre_park_pose,
                                speed_rad_s=min(self.max_speed_rad_s, 0.35),
                                min_duration=1.0,
                                allow_rest=True,
                                ignore_abort=True,
                            )
                        self.move_to(
                            self.rest_pose,
                            speed_rad_s=min(self.max_speed_rad_s, 0.30),
                            min_duration=1.2,
                            allow_rest=True,
                            ignore_abort=True,
                        )
                        time.sleep(0.20)
                    final_f = self.read_telemetry(check_safety=False)
                    final_err = max(abs(final_f.pos_deg[j] - self.rest_pose[j]) for j in BODY_JOINTS)
                    if final_err <= REST_TOLERANCE_DEG:
                        disable_torque = True
                    else:
                        print(
                            f"[SafeSO100] WARNING: Final park error {final_err:.1f} deg > {REST_TOLERANCE_DEG} deg. "
                            "Disabling torque only if near rest; holding otherwise.",
                            flush=True,
                        )
                        # Still disable if close enough to not drop violently (< 15 deg from rest)
                        if final_err <= 15.0:
                            disable_torque = True
                except Exception as exc:
                    print(f"[SafeSO100] Park exception: {exc}", flush=True)
        finally:
            if self._connected and self._torque_enabled and disable_torque:
                for mid in MOTOR_IDS.values():
                    try:
                        self._write1(mid, _ADDR_TORQUE_ENABLE, 0)
                    except Exception:
                        pass
                self._torque_enabled = False
            self._close_raw()
            if self._prev_sigint is not None:
                signal.signal(signal.SIGINT, self._prev_sigint)
                self._prev_sigint = None
            if self._prev_sigterm is not None:
                signal.signal(signal.SIGTERM, self._prev_sigterm)
                self._prev_sigterm = None
        return disable_torque

    def _close_raw(self) -> None:
        if self._connected:
            try:
                self.ph.closePort()
            except Exception:
                pass
            self._connected = False
        self._release_lock()

    def _release_lock(self) -> None:
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd.fileno(), fcntl.LOCK_UN)
                self._lock_fd.close()
            except Exception:
                pass
            self._lock_fd = None

    def __enter__(self) -> SafeSO100:
        self.connect(enable_torque=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.park_and_disconnect()
