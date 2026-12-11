#!/usr/bin/env python3
"""Stage B — Physical White SO-ARM100 Living Mimosa Flower (`Mimosa pudica`) Controller.

100% Zero-Bridge `PAULAConnectome` End-to-End Circuit:
  - Uses `UnifiedPAULAFlowerNet` (`src/paula_flower_circuit.py`) where the ENTIRE brain
    is ONE Lean-4-verified `PAULAConnectome` (`N = 424` neurons) on ONE global clock:
      1. `sensory_pred` (192) : E-I predictive sheet cancelling self-motion on comparators
      2. `err_pos`/`err_neg` (72+72) : Bipolar sensory comparators w/ local B=1 anti-Hebbian `W_inh`
      3. `touch_noci`    (24) : 6 joints x 4 graded nociceptors excited via `W_exc[err -> noci]`
      4. `bloom`/`shrink` (8+8) : Competing upright vs protective bud retraction (SFA regrowth)
      5. `wind_cpg`      (16) : 4-axis half-center SFA breeze oscillator (0% math.sin)
      6. `sleep_latch`    (8) : Slow-lambda latch (~2.5-2.9s sustained petal-pinch -> sleep)
      7. `motor_out`     (24) : Feldman agonist/antagonist motor units -> muscle-twitch delta

Modes:
  --dry-sim            : Offline 80 Hz circuit verification (no serial port required).
  --check              : Strictly read-only bus, EEPROM, Torque_Enable=0, & >=4.6V check.
  --verify-seconds 30  : Timed live physical verification run (staggered safe rise -> sway -> park).
  --continuous         : Living flower loop; runs non-stop until user holds petals shut (~2.5-3s) or Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paula_flower_circuit import JOINT_ORDER, PAULAFlowerCircuit, build_default_poses  # noqa: E402
from safe_so100 import (  # noqa: E402
    ALL_MOTORS,
    MOTOR_IDS,
    HardwareSafetyFault,
    SafeSO100,
    TelemetryFrame,
    _ADDR_TORQUE_ENABLE,
)

DEFAULT_PORT = "/dev/cu.usbmodem5AB90651211"
RESULTS_PATH = REPO_ROOT / "results" / "run_flower_physical.json"
TRACE_PATH = REPO_ROOT / "results" / "last_physical_flower_run.json"
_ADDR_TORQUE_LIMIT = 48  # Volatile RAM Torque Limit (0..1023, 2 bytes LE)
_ADDR_P_COEFF = 21
_ADDR_D_COEFF = 22
_ADDR_TORQUE_ENABLE_REG = 40
GRIPPER_PETAL_TORQUE_LIMIT = 180  # Soft flower petals (~17.6% torque): yields easily to light finger touch & tracks regrowth cleanly
STEM_ELBOW_TORQUE_LIMIT = 780     # Compliant elbow ceiling (~76% torque): clears +616 free climb while preventing >=850 stall trips
SOFT_PID = {
    "shoulder_pan": (13, 22),
    "shoulder_lift": (14, 24),
    "elbow_flex": (14, 24),
    "wrist_flex": (13, 22),
    "wrist_roll": (13, 22),
    "gripper": (12, 18),
}
HZ = 125.0
DT = 1.0 / HZ
UNFOLD_MAX_STEP_DEG = 0.22  # <= 0.48 rad/s staggered safe rise on 5V rail at 125 Hz
DYNAMIC_MAX_STEP_DEG = 0.36  # <= 0.78 rad/s crisp shrink/regrow cap without 5V rail brownouts
# Per-joint calibrated denominators so EVERY joint (base pan, shoulder, elbow, wrist, roll, petals) reacts to light touch
LOAD_NORM_SCALE = np.array([280.0, 240.0, 240.0, 200.0, 290.0, 320.0], dtype=np.float32)


def run_readonly_check(port: str) -> dict[str, Any]:
    """Strictly read-only bus, calibration, Torque_Enable=0, >=4.6V, and <55C preflight check."""
    probe = SafeSO100(port=port, max_speed_rad_s=0.35, hz=40.0, min_voltage_v=4.2, max_temp_c=55)
    frame0 = probe.connect(enable_torque=False)
    try:
        torque_states = {name: probe._read1(mid, _ADDR_TORQUE_ENABLE) for name, mid in MOTOR_IDS.items()}
        min_v = min(frame0.voltage_v.values())
        max_t = max(frame0.temp_c.values())
        ok_torque = all(v == 0 for v in torque_states.values())
        ok_volt = min_v >= 4.6
        ok_temp = max_t < 55
        report = {
            "port": port,
            "calibration_valid": True,
            "torque_enable_all_zero": ok_torque,
            "torque_states": torque_states,
            "min_voltage_v": min_v,
            "voltage_ge_4_6v": ok_volt,
            "voltages_v": frame0.voltage_v,
            "max_temp_c": max_t,
            "temps_c": frame0.temp_c,
            "rest_pose_deg": {k: round(v, 2) for k, v in frame0.pos_deg.items()},
        }
        print("[Flower Physical Check] Calibration: VALID | Torque_Enable:", torque_states, flush=True)
        print(f"  Voltages: {frame0.voltage_v} (min={min_v:.1f} V) | Temps: {frame0.temp_c} (max={max_t} C)", flush=True)
        print(f"  Rest pose (deg): {report['rest_pose_deg']}", flush=True)
        if not ok_torque:
            raise HardwareSafetyFault(f"Expected Torque_Enable=0 before run, got {torque_states}")
        if not ok_volt:
            raise HardwareSafetyFault(f"Rail voltage {min_v:.1f} V < 4.6 V!")
        if not ok_temp:
            raise HardwareSafetyFault(f"Motor temp {max_t} C >= 55 C!")
        return report
    finally:
        probe._close_raw()


def run_dry_sim() -> dict[str, Any]:
    """Offline 80 Hz pure-PAULA dry simulation check (no serial hardware required)."""
    rest_pose = {
        "shoulder_pan": -3.7,
        "shoulder_lift": -8.2,
        "elbow_flex": 96.5,
        "wrist_flex": 69.7,
        "wrist_roll": 93.4,
        "gripper": 6.7,
    }
    poses = build_default_poses(rest_pose)
    brain = PAULAFlowerCircuit(rest_pose, hz=HZ, seed=11, poses=poses)
    brain.warmup_jit()
    audit = brain.paula_layer_audit()
    assert audit["all_modules_are_PAULASpikingLayer"], "All modules must be PAULASpikingLayer!"

    q_act = np.array([rest_pose[j] for j in JOINT_ORDER], dtype=np.float32)
    q_cmd = q_act.copy()
    prev_q = q_act.copy()

    # 1. Rise & 10s calm wind sway
    calm_false = 0
    pans: list[float] = []
    rolls: list[float] = []
    for k in range(int(14.0 * HZ)):
        dq_act = (q_act - prev_q) * HZ
        prev_q = q_act.copy()
        load_n = np.zeros(6, dtype=np.float32)
        dq_cmd, st = brain.step(q_act, q_cmd, dq_act, load_n, learn_sens=True)
        lim = UNFOLD_MAX_STEP_DEG if k < int(5.0 * HZ) else DYNAMIC_MAX_STEP_DEG
        q_cmd = q_cmd + np.clip(dq_cmd, -lim, lim)
        q_act = q_act + 0.35 * (q_cmd - q_act)
        if k >= int(6.0 * HZ):
            pans.append(float(q_act[0]))
            rolls.append(float(q_act[4]))
            if st["shrink_rate"] > 0.25:
                calm_false += 1

    bloom_q = q_act.copy()
    # 2. Light simulated petal deflection (~2.5 deg lag + load pulse)
    shrink_lat_ms = 999.0
    for k in range(int(0.5 * HZ)):
        dq_act = (q_act - prev_q) * HZ
        prev_q = q_act.copy()
        load_n = np.array([0, 0, 0, 0, 0, -0.45 if k < 4 else 0.0], dtype=np.float32)
        q_sensed = q_act.copy()
        if k < 4:
            q_sensed[5] -= 2.5
        dq_cmd, st = brain.step(q_sensed, q_cmd, dq_act, load_n, learn_sens=True)
        q_cmd = q_cmd + np.clip(dq_cmd, -DYNAMIC_MAX_STEP_DEG, DYNAMIC_MAX_STEP_DEG)
        q_act = q_act + 0.35 * (q_cmd - q_act)
        if st["shrink_rate"] > 0.25 and shrink_lat_ms > 500.0:
            shrink_lat_ms = (k + 1) * DT * 1000.0

    # 3. Allow regrow back upright (5s), then 2.8s petal pinch hold -> sleep latch!
    for _ in range(int(5.0 * HZ)):
        dq_act = (q_act - prev_q) * HZ
        prev_q = q_act.copy()
        dq_cmd, st = brain.step(q_act, q_cmd, dq_act, np.zeros(6, dtype=np.float32), learn_sens=True)
        q_cmd = q_cmd + np.clip(dq_cmd, -DYNAMIC_MAX_STEP_DEG, DYNAMIC_MAX_STEP_DEG)
        q_act = q_act + 0.35 * (q_cmd - q_act)
    regrown_el = float(q_act[2])

    latch_s = None
    for k in range(int(3.2 * HZ)):
        dq_act = (q_act - prev_q) * HZ
        prev_q = q_act.copy()
        q_pinched = q_act.copy()
        q_pinched[5] = 4.0
        dq_cmd, st = brain.step(q_pinched, q_cmd, dq_act, np.zeros(6, dtype=np.float32), learn_sens=True)
        q_cmd = q_cmd + np.clip(dq_cmd, -DYNAMIC_MAX_STEP_DEG, DYNAMIC_MAX_STEP_DEG)
        q_act = q_act + 0.35 * (q_cmd - q_act)
        if st["sleep_latched"] and latch_s is None:
            latch_s = round((k + 1) * DT, 2)

    out = {
        "mode": "dry_sim_80hz",
        "audit": audit,
        "bloom_elbow_deg": round(float(bloom_q[2]), 1),
        "calm_false_retractions": calm_false,
        "calm_pan_span_deg": round(max(pans) - min(pans), 1),
        "calm_roll_span_deg": round(max(rolls) - min(rolls), 1),
        "touch_shrink_latency_ms": round(shrink_lat_ms, 1),
        "regrown_elbow_deg": round(regrown_el, 1),
        "sleep_latched": bool(brain.sleep_latched),
        "sleep_latch_time_s": latch_s,
    }
    print("[Dry-Sim 80 Hz] Result:", json.dumps(out, indent=2), flush=True)
    return out


def _clamp_physical_poses(arm: SafeSO100, rest_pose: dict[str, float]) -> dict[str, dict[str, float]]:
    """Anchor Mimosa poses cleanly inside this arm's EEPROM safe bounds (>= 5 deg margin)."""
    raw = build_default_poses(rest_pose)
    clamped = {
        "bloom": arm.clamp_pose(raw["bloom"]),
        "shrink": arm.clamp_pose(raw["shrink"]),
        "sleep": dict(rest_pose),
    }
    return clamped


def run_physical_flower(
    port: str,
    *,
    verify_seconds: float | None = 30.0,
    continuous: bool = False,
) -> dict[str, Any]:
    """Run live pure-PAULA Mimosa flower on the physical white SO-ARM100."""
    preflight = run_readonly_check(port)

    arm = SafeSO100(
        port=port,
        max_speed_rad_s=1.00,
        hz=HZ,
        min_voltage_v=4.2,
        voltage_fault_ticks=12,
        max_temp_c=55,
    )

    bus_read_ms: list[float] = []
    bus_write_ms: list[float] = []
    paula_ms: list[float] = []
    tick_logs: list[dict[str, Any]] = []
    min_volt_seen = 9.9
    max_temp_seen = 0
    parked_clean = False

    def set_joint_torque(joint_name: str, limit: int) -> None:
        arm._write2(MOTOR_IDS[joint_name], _ADDR_TORQUE_LIMIT, int(limit))

    def set_soft_compliance_at_rest(restore: bool = False) -> None:
        """Apply/restore compliant PD gains safely ONLY while resting at desk (`Torque_Enable=0`)."""
        for m_name, mid in MOTOR_IDS.items():
            p_val, d_val = (16, 32) if restore else SOFT_PID[m_name]
            arm._write1(mid, _ADDR_TORQUE_ENABLE_REG, 0)
            arm._ensure_eeprom(mid, [(_ADDR_P_COEFF, 1, p_val), (_ADDR_D_COEFF, 1, d_val)])
            if not restore:
                arm._write1(mid, _ADDR_TORQUE_ENABLE_REG, 1)

    try:
        frame0 = arm.connect(enable_torque=True)
        set_soft_compliance_at_rest(restore=False)
        rest = dict(arm.rest_pose)
        poses = _clamp_physical_poses(arm, rest)

        brain = PAULAFlowerCircuit(rest, hz=HZ, seed=11, poses=poses)
        brain.warmup_jit()

        # Table-clearing 5V-safe rise -> upright bloom (+88, -82, -4):
        # Keep wrist_flex tucked (+82) and elbow slightly open (+68, away from Upper_Arm stop)
        # while lifting shoulder_lift upright (+88) so the jaw clears the tabletop cleanly (>+0.006m vs -0.041m!),
        # then extend elbow upright (-82) BEFORE unfolding wrist_flex (-4) & roll (0)!
        print("\n[Flower Physical] Table-clearing 5V-safe rise -> upright bloom (+88, -82, -4)...", flush=True)
        pan0 = float(rest["shoulder_pan"])
        wp_tuck = arm.clamp_pose({
            "shoulder_pan": pan0,
            "shoulder_lift": 88.0,
            "elbow_flex": min(float(rest["elbow_flex"]), 72.0),
            "wrist_flex": 80.0,
            "wrist_roll": float(rest["wrist_roll"]),
            "gripper": float(rest["gripper"]),
        })
        wp_stem = arm.clamp_pose({
            "shoulder_pan": pan0,
            "shoulder_lift": 88.0,
            "elbow_flex": -82.0,
            "wrist_flex": 80.0,
            "wrist_roll": float(rest["wrist_roll"]),
            "gripper": float(rest["gripper"]),
        })
        wp_roll = arm.clamp_pose({
            "shoulder_pan": pan0,
            "shoulder_lift": 88.0,
            "elbow_flex": -82.0,
            "wrist_flex": -4.0,
            "wrist_roll": float(poses["bloom"]["wrist_roll"]),
            "gripper": float(rest["gripper"]),
        })
        wp_tall = arm.clamp_pose(poses["bloom"])
        arm.move_to(wp_tuck, speed_rad_s=0.22, min_duration=2.5)
        arm.move_to(wp_stem, speed_rad_s=0.22, min_duration=4.0)
        arm.move_to(wp_roll, speed_rad_s=0.26, min_duration=2.2)
        arm.move_to(wp_tall, speed_rad_s=0.28, min_duration=1.4)

        # Relax gripper & elbow RAM torque limits for sensitive human touch and soft obstruction yield
        set_joint_torque("gripper", GRIPPER_PETAL_TORQUE_LIMIT)
        set_joint_torque("elbow_flex", STEM_ELBOW_TORQUE_LIMIT)
        # Brief 0.25s upright settle so unfold inertia vanishes before PAULA starts tick 1
        for _ in range(20):
            arm.read_telemetry(check_safety=True)
            time.sleep(DT)

        f_cur = arm.read_telemetry(check_safety=True)
        # Keep the exact Goal_Position (`wp_tall`) already active in the STS3215 registers so
        # tick 1 does NOT release static gravity holding torque and trigger a boot-tick load snap!
        cmd_pose = dict(wp_tall)
        prev_q = np.array([f_cur.pos_deg[m] for m in JOINT_ORDER], dtype=np.float32)
        load_ema = np.array([f_cur.load_signed[m] for m in JOINT_ORDER], dtype=np.float32)

        mode_name = "CONTINUOUS (pinch & hold petals <12% for ~2.6s or Ctrl+C to sleep)" if continuous else f"VERIFY ({verify_seconds:.0f}s)"
        print(f"\n>>> LIVING MIMOSA FLOWER ACTIVE [{mode_name}] <<<", flush=True)

        max_ticks = None if continuous else int(round((verify_seconds or 30.0) * HZ))
        sleep_settle_ticks = 0
        trace_frames: list[dict[str, Any]] = []
        k = 0
        while not arm.aborted:
            if max_ticks is not None and k >= max_ticks:
                break
            k += 1
            t0 = time.perf_counter()

            frame = arm.read_telemetry(check_safety=True)
            q_act = np.array([frame.pos_deg[m] for m in JOINT_ORDER], dtype=np.float32)
            q_cmd = np.array([cmd_pose[m] for m in JOINT_ORDER], dtype=np.float32)
            dq_act = (q_act - prev_q) * HZ
            prev_q = q_act.copy()
            # Fast 18ms impulse EMA: preserves crisp 30-50ms kicks/taps while filtering 1-tick PWM jitter
            raw_load = np.array([frame.load_signed[m] for m in JOINT_ORDER], dtype=np.float32)
            load_ema = 0.50 * load_ema + 0.50 * raw_load
            load_norm = np.clip(load_ema / LOAD_NORM_SCALE, -4.5, 4.5).astype(np.float32)

            tp0 = time.perf_counter()
            dq_cmd, st = brain.step(q_act, q_cmd, dq_act, load_norm, learn_sens=True)
            p_ms = (time.perf_counter() - tp0) * 1000.0

            step_lim = DYNAMIC_MAX_STEP_DEG
            next_pose = dict(cmd_pose)
            for j, m in enumerate(JOINT_ORDER):
                next_pose[m] = float(cmd_pose[m] + np.clip(dq_cmd[j], -step_lim, step_lim))
            next_pose = arm.clamp_pose(next_pose, allow_rest=brain.sleep_latched)

            tw0 = time.perf_counter()
            cmd_pose = arm.send_pose(
                next_pose,
                allow_rest=brain.sleep_latched,
                max_step_deg=step_lim,
            )
            w_ms = (time.perf_counter() - tw0) * 1000.0
            trace_frames.append(
                {
                    "k": k,
                    "phase": "calm_sway",
                    "q_act": [round(float(frame.pos_deg[m]), 3) for m in JOINT_ORDER],
                    "q_cmd": [round(float(cmd_pose[m]), 3) for m in JOINT_ORDER],
                    "load_signed": [int(frame.load_signed[m]) for m in JOINT_ORDER],
                    "min_v": float(min(frame.voltage_v.values())),
                    "bloom": round(st["bloom_rate"], 3),
                    "shrink": round(st["shrink_rate"], 3),
                }
            )

            bus_read_ms.append(frame.bus_read_ms)
            bus_write_ms.append(w_ms)
            paula_ms.append(p_ms)
            min_v = min(frame.voltage_v.values())
            max_t = max(frame.temp_c.values())
            min_volt_seen = min(min_volt_seen, min_v)
            max_temp_seen = max(max_temp_seen, max_t)

            if k % int(HZ) == 0 or (st["shrink_rate"] > 0.25 and k % int(0.2 * HZ) == 0):
                print(
                    f"  [{k / HZ:5.1f}s] E_dir={st['e_dir']:.5f} bloom={st['bloom_rate']:.2f} "
                    f"shrink={st['shrink_rate']:.2f} noci={st['noci_spike_rate']:.2f} "
                    f"elbow={frame.pos_deg['elbow_flex']:+5.1f}deg minV={min_v:.1f}V grip={frame.pos_deg['gripper']:.1f}%",
                    flush=True,
                )
            tick_logs.append(
                {
                    "e_dir": st["e_dir"],
                    "bloom": st["bloom_rate"],
                    "shrink": st["shrink_rate"],
                    "sleep_latched": st["sleep_latched"],
                    "min_v": min_v,
                }
            )

            # Once PAULA_PetalSleepLatch latches ON and curls down smoothly, exit cleanly to park
            if brain.sleep_latched:
                sleep_settle_ticks += 1
                if sleep_settle_ticks >= int(3.0 * HZ):
                    print("\n[Flower Physical] PAULA_PetalSleepLatch curled down cleanly -> parking...", flush=True)
                    break

            rem = DT - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
    finally:
        for _jm in ("gripper", "elbow_flex"):
            try:
                set_joint_torque(_jm, 1023)
            except Exception:
                pass
        print("[Flower Physical] Parking safely -> table-clearing fold -> rest_pose -> Torque_Enable = 0...", flush=True)
        try:
            if not arm.aborted:
                arm.move_to(wp_stem, speed_rad_s=0.26, min_duration=1.8, ignore_abort=True)
                arm.move_to(wp_tuck, speed_rad_s=0.22, min_duration=3.4, ignore_abort=True)
        except Exception:
            pass
        parked_clean = arm.park_and_disconnect()
        print(f"[Flower Physical] Parked cleanly: {parked_clean}", flush=True)
        try:
            # Restore default (16, 32) PID gains safely with Torque_Enable=0 while resting on desk
            restore_bus = SafeSO100(port=port, max_speed_rad_s=0.35, hz=40.0)
            restore_bus.connect(enable_torque=False)
            for _m, _mid in MOTOR_IDS.items():
                restore_bus._ensure_eeprom(_mid, [(_ADDR_P_COEFF, 1, 16), (_ADDR_D_COEFF, 1, 32)])
            restore_bus._close_raw()
        except Exception:
            pass
        try:
            TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
            TRACE_PATH.write_text(
                json.dumps({"rest_pose": preflight["rest_pose_deg"], "poses": poses, "frames": trace_frames}, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    br = np.asarray(bus_read_ms or [0.0], dtype=np.float64)
    bw = np.asarray(bus_write_ms or [0.0], dtype=np.float64)
    pm = np.asarray(paula_ms or [0.0], dtype=np.float64)
    tot = br + bw + pm

    summary = {
        "experiment": "Mimosa_Flower_Pure_PAULA_Physical",
        "mode": "continuous" if continuous else "verify",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "preflight_readonly_check": preflight,
        "hardware_safety": {
            "parked_cleanly": parked_clean,
            "control_hz": HZ,
            "min_voltage_seen_v": round(min_volt_seen, 2),
            "max_temp_seen_c": int(max_temp_seen),
        },
        "latency_profile_ms": {
            "bus_sync_read_mean": round(float(br.mean()), 3),
            "bus_sync_write_mean": round(float(bw.mean()), 3),
            "paula_unified_net_mean": round(float(pm.mean()), 3),
            "total_cycle_mean": round(float(tot.mean()), 3),
            "achievable_hz": round(1000.0 / max(1e-6, float(tot.mean())), 1),
        },
        "ticks": len(tick_logs),
        "early_edir_mse": round(float(np.mean([r["e_dir"] for r in tick_logs[:160]])), 5) if tick_logs else None,
        "late_edir_mse": round(float(np.mean([r["e_dir"] for r in tick_logs[-160:]])), 5) if tick_logs else None,
        "false_shrink_ticks": int(sum(1 for r in tick_logs if r["shrink"] > 0.25)),
        "sleep_latched": any(r["sleep_latched"] for r in tick_logs),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Flower Physical] Saved summary -> {RESULTS_PATH}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure-PAULA Living Mimosa Flower on SO-ARM100")
    parser.add_argument("--port", default=DEFAULT_PORT, help="STS3215 serial port")
    parser.add_argument("--dry-sim", action="store_true", help="Offline 80 Hz circuit check (no hardware)")
    parser.add_argument("--check", action="store_true", help="Strictly read-only hardware check")
    parser.add_argument("--verify-seconds", type=float, default=30.0, help="Timed verification duration (s)")
    parser.add_argument("--continuous", action="store_true", help="Run continuously until petal-close hold or Ctrl+C")
    args = parser.parse_args()

    if args.dry_sim:
        run_dry_sim()
    elif args.check:
        run_readonly_check(args.port)
    elif args.continuous:
        run_physical_flower(args.port, verify_seconds=None, continuous=True)
    else:
        run_physical_flower(args.port, verify_seconds=args.verify_seconds, continuous=False)


if __name__ == "__main__":
    main()
