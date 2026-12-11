#!/usr/bin/env python3
"""Experiment R3: Closed-Loop Cue-Free Binary-Spiking ACC -> M_stress -> PFC Rule Switching on SO-ARM100.

100% PAULA+ALERM faithful (direct embodied hardware port of Exp 13C):
  - 0% backpropagation / autograd, 0% GPU, 0% external rule-switch cues
  - 0% Python `if m_stress > thresh:` rule-switching branches!
  - Motor commands are smoothly blended strictly by normalized firing rates of two competing
    binary-spiking PFC attractor pools (PFC_A vs PFC_B):
      Behavior A (PFC_A): Gentle horizontal shoulder_pan sweep (+/- 20 deg) + gripper pulse
      Behavior B (PFC_B): Gentle axial wrist_roll sweep (+/- 30 deg) + wrist_flex bob (+/- 9 deg)
  - Real physical environment contingency blocks (3 unannounced blocks x 8s = 24s per run @ 40 Hz):
      Block 1 (0..8s):   Rule A valid (all joints nominal)
      Block 2 (8..16s):  Rule A physically impaired (shoulder_pan torque-drop compliance mismatch;
                         vertical yaw axis -> zero gravity sag -> real physical tracking & E_dir spike!)
      Block 3 (16..24s): Rule B physically impaired (wrist_roll torque-drop compliance mismatch;
                         axial roll -> zero gravity sag -> real physical tracking & E_dir spike!)
  - Compares Intact Spiking ACC->M_stress->PFC vs Lesion_No_ACC_MStress (w_stress=0) directly on the
    physical SO-ARM100 arm!
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from paula_cerebellum import CerebellumConfig, OnlinePAULACerebellum, SpikingACCPFCExecutive
from safe_so100 import (
    ALL_MOTORS,
    MOTOR_IDS,
    SafeSO100,
    _ADDR_GOAL_POS,
    _ADDR_TORQUE_ENABLE,
)

RESULTS_PATH = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/exp_r3_spiking_rule_switching.json")


def pose_behavior_a(work: dict[str, float], t: float) -> dict[str, float]:
    p = dict(work)
    p["shoulder_pan"] = work["shoulder_pan"] + 20.0 * math.sin(1.8 * t)
    p["gripper"] = 42.0 + 12.0 * math.sin(1.8 * t)
    return p


def pose_behavior_b(work: dict[str, float], t: float) -> dict[str, float]:
    p = dict(work)
    p["wrist_roll"] = work["wrist_roll"] + 30.0 * math.sin(2.0 * t)
    p["wrist_flex"] = work["wrist_flex"] + 9.0 * math.sin(2.0 * t)
    p["gripper"] = 42.0
    return p


def run_condition(
    arm: SafeSO100,
    work: dict[str, float],
    *,
    label: str,
    lesion: bool,
    seed: int,
    hz: float = 40.0,
) -> dict[str, Any]:
    dt = 1.0 / hz
    block_ticks = int(round(6.0 * hz))  # 240 ticks = 6.0s per unannounced block
    total_ticks = 3 * block_ticks       # 720 ticks = 18.0s total

    cb = OnlinePAULACerebellum(CerebellumConfig(n_hidden=256, eta_pred=0.08, seed=seed))
    exec_circ = SpikingACCPFCExecutive(
        gamma_stress=0.94,
        w_stress=1.75,
        lesion_no_acc_m_stress=lesion,
        seed=seed,
    )

    pan_id = MOTOR_IDS["shoulder_pan"]
    roll_id = MOTOR_IDS["wrist_roll"]
    ADDR_TORQUE_LIMIT = 48  # RAM 2-byte Torque_Limit (0..1000); NOT overwritten by Goal_Position writes!
    pan_enabled = True
    roll_enabled = True

    def set_motor_impedance(mid: int, enable: bool, cur_tick: int) -> bool:
        if enable:
            arm._write2(mid, _ADDR_GOAL_POS, cur_tick)
            arm._write2(mid, ADDR_TORQUE_LIMIT, 1000)
            return True
        else:
            arm._write2(mid, ADDR_TORQUE_LIMIT, 0)
            return False

    arm.move_to(work, speed_rad_s=0.35, min_duration=1.0)
    print(f"\n[R3 Physical] Running {label} (seed={seed}, lesion={lesion}, 3x8s unannounced blocks)...", flush=True)

    alpha_a_hist: list[float] = []
    m_stress_hist: list[float] = []
    acc_spikes_hist: list[int] = []
    edir_hist: list[float] = []
    track_err_hist: list[float] = []
    loop_ms: list[float] = []

    t_sim = 0.0
    prev_sent: dict[str, float] | None = None
    prev_pos: dict[str, float] | None = None
    vel_mismatch_ema = 0.0
    try:
        for k in range(total_ticks):
            if arm.aborted:
                break
            t0 = time.perf_counter()
            t_sim += dt

            # Environment contingency state (unannounced to PAULA executive!)
            # Block 1 [0..319]:   nominal (all motors enabled)
            # Block 2 [320..639]: Rule A's shoulder_pan physically impaired (torque compliance drop)
            # Block 3 [640..959]: Rule B's wrist_roll physically impaired (shoulder_pan restored)
            want_pan = not (block_ticks <= k < 2 * block_ticks)
            want_roll = not (k >= 2 * block_ticks)

            if want_pan != pan_enabled or want_roll != roll_enabled:
                cur_f = arm.read_telemetry(check_safety=False)
                if want_pan != pan_enabled:
                    pan_enabled = set_motor_impedance(pan_id, want_pan, cur_f.pos_tick["shoulder_pan"])
                    # Sync command state on re-enable to prevent any flick!
                    if arm._last_cmd_pose is not None:
                        arm._last_cmd_pose["shoulder_pan"] = cur_f.pos_deg["shoulder_pan"]
                if want_roll != roll_enabled:
                    roll_enabled = set_motor_impedance(roll_id, want_roll, cur_f.pos_tick["wrist_roll"])
                    if arm._last_cmd_pose is not None:
                        arm._last_cmd_pose["wrist_roll"] = cur_f.pos_deg["wrist_roll"]

            # Strictly spike-rate blended motor command (ZERO Python `if` switch!)
            denom = exec_circ.rate_a + exec_circ.rate_b + 1e-6
            w_a = exec_circ.rate_a / denom
            w_b = exec_circ.rate_b / denom
            pa = pose_behavior_a(work, t_sim)
            pb = pose_behavior_b(work, t_sim)
            cmd = {m: w_a * pa[m] + w_b * pb[m] for m in ALL_MOTORS}

            sent = arm.send_pose(cmd)
            fr = arm.read_telemetry(check_safety=True)
            obs = fr.to_feature_vector(sent)
            eff = np.array(
                [
                    np.clip((sent[m] - fr.pos_deg[m]) / (50.0 if m == "gripper" else 25.0), -2.0, 2.0)
                    for m in ALL_MOTORS
                ],
                dtype=np.float32,
            )
            cb_st = cb.step(obs, eff, learn=(k < 180), learn_hidden=False, freeze_baseline=(k >= 180))

            # Real hardware *commanded-vs-actual motion* mismatch into binary-spiking ACC:
            # Measures whether the joint actually moves when commanded (so a stationary parked
            # joint in the inactive rule does NOT falsely keep M_stress elevated!).
            if prev_sent is not None and prev_pos is not None:
                d_cmd_pan = abs(sent["shoulder_pan"] - prev_sent["shoulder_pan"])
                d_act_pan = abs(fr.pos_deg["shoulder_pan"] - prev_pos["shoulder_pan"])
                d_cmd_roll = abs(sent["wrist_roll"] - prev_sent["wrist_roll"])
                d_act_roll = abs(fr.pos_deg["wrist_roll"] - prev_pos["wrist_roll"])
                # Shortfall when a joint is commanded to move but physically fails to follow
                pan_fail = max(0.0, d_cmd_pan - d_act_pan) / 0.45
                roll_fail = max(0.0, d_cmd_roll - d_act_roll) / 0.65
                phys_err = pan_fail + roll_fail
            else:
                phys_err = 0.0
            prev_sent = dict(sent)
            prev_pos = dict(fr.pos_deg)
            vel_mismatch_ema = 0.80 * vel_mismatch_ema + 0.20 * phys_err
            err_drive = max(0.0, 2.2 * max(0.0, vel_mismatch_ema - 0.35))

            ex_st = exec_circ.step(err_drive)
            alpha_a_hist.append(ex_st["alpha_a"])
            m_stress_hist.append(ex_st["m_stress"])
            acc_spikes_hist.append(ex_st["acc_spikes"])
            edir_hist.append(cb_st["e_dir"])
            track_err_hist.append(phys_err)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            loop_ms.append(elapsed_ms)
            rem = dt - (elapsed_ms / 1000.0)
            if rem > 0:
                time.sleep(rem)
    finally:
        # Always restore full Torque_Limit=1000 on all motors cleanly before moving/parking!
        cur_f = arm.read_telemetry(check_safety=False)
        if not pan_enabled:
            set_motor_impedance(pan_id, True, cur_f.pos_tick["shoulder_pan"])
        if not roll_enabled:
            set_motor_impedance(roll_id, True, cur_f.pos_tick["wrist_roll"])

    a = np.asarray(alpha_a_hist, dtype=np.float64)
    ms = np.asarray(m_stress_hist, dtype=np.float64)
    b1_rule_a = float(np.mean(a[60:block_ticks]))
    b2_rule_b = float(1.0 - np.mean(a[block_ticks + 100 : 2 * block_ticks]))
    b3_rule_a = float(np.mean(a[2 * block_ticks + 100 : 3 * block_ticks]))

    t_ab = next((i - block_ticks for i in range(block_ticks, 2 * block_ticks) if a[i] < 0.5), -1)
    t_ba = next((i - 2 * block_ticks for i in range(2 * block_ticks, 3 * block_ticks) if a[i] > 0.5), -1)

    rec = {
        "label": label,
        "seed": seed,
        "lesion_no_acc_m_stress": lesion,
        "block1_ruleA_occupancy": round(b1_rule_a, 4),
        "block2_ruleB_occupancy": round(b2_rule_b, 4),
        "block3_ruleA_occupancy": round(b3_rule_a, 4),
        "switched_A_to_B": t_ab >= 0,
        "switch_AB_latency_s": round(t_ab * dt, 2) if t_ab >= 0 else None,
        "switched_B_to_A": (t_ab >= 0) and (t_ba >= 0),
        "switch_BA_latency_s": round(t_ba * dt, 2) if (t_ab >= 0 and t_ba >= 0) else None,
        "peak_m_stress_b1": round(float(np.max(ms[:block_ticks])), 4),
        "peak_m_stress_b2": round(float(np.max(ms[block_ticks : 2 * block_ticks])), 4),
        "peak_m_stress_b3": round(float(np.max(ms[2 * block_ticks :])), 4),
        "mean_acc_spikes_b1": round(float(np.mean(acc_spikes_hist[:block_ticks])), 2),
        "mean_acc_spikes_b2": round(float(np.mean(acc_spikes_hist[block_ticks : 2 * block_ticks])), 2),
        "mean_acc_spikes_b3": round(float(np.mean(acc_spikes_hist[2 * block_ticks :])), 2),
        "mean_loop_ms": round(float(np.mean(loop_ms)), 3),
    }
    print(
        f"  -> {label}: B1(A)={rec['block1_ruleA_occupancy']:.3f} | "
        f"B2(B)={rec['block2_ruleB_occupancy']:.3f} (lat={rec['switch_AB_latency_s']}s) | "
        f"B3(A)={rec['block3_ruleA_occupancy']:.3f} (lat={rec['switch_BA_latency_s']}s) | "
        f"peak_Mstress=[{rec['peak_m_stress_b1']:.2f}, {rec['peak_m_stress_b2']:.2f}, {rec['peak_m_stress_b3']:.2f}]",
        flush=True,
    )
    return rec


def main() -> None:
    arm = SafeSO100(
        port="/dev/cu.usbmodem5AB90651211",
        max_speed_rad_s=0.45,
        hz=40.0,
        min_voltage_v=3.5,
        voltage_fault_ticks=6,
    )
    runs: list[dict[str, Any]] = []
    parked_clean = False
    try:
        arm.connect(enable_torque=True)
        rest = dict(arm.rest_pose)
        work = arm.clamp_pose(
            {
                "shoulder_pan": rest["shoulder_pan"],
                "shoulder_lift": rest["shoulder_lift"],
                "elbow_flex": rest["elbow_flex"] - 10.0,
                "wrist_flex": rest["wrist_flex"] - 28.0,
                "wrist_roll": rest["wrist_roll"],
                "gripper": 42.0,
            }
        )
        print("[R3] Staggered safe unfold to working pose...", flush=True)
        mid = dict(rest)
        mid["wrist_flex"] = work["wrist_flex"]
        mid["gripper"] = 42.0
        arm.move_to(mid, speed_rad_s=0.30, min_duration=1.2)
        arm.move_to(work, speed_rad_s=0.28, min_duration=1.4)

        # 2 seeds Intact + 2 seeds Lesion_No_ACC_MStress directly on the physical SO-ARM100
        for seed in [11, 23]:
            if arm.aborted:
                break
            runs.append(run_condition(arm, work, label=f"Intact_Spiking_ACC_MStress_PFC_s{seed}", lesion=False, seed=seed))
            time.sleep(1.0)
            if arm.aborted:
                break
            runs.append(run_condition(arm, work, label=f"Lesion_No_ACC_MStress_s{seed}", lesion=True, seed=seed))
            time.sleep(1.0)

        arm.move_to(work, speed_rad_s=0.30, min_duration=0.9)
    finally:
        parked_clean = arm.park_and_disconnect()

    intact = [r for r in runs if not r["lesion_no_acc_m_stress"]]
    lesion = [r for r in runs if r["lesion_no_acc_m_stress"]]
    out = {
        "experiment": "R3_Physical_CueFree_Spiking_ACC_MStress_PFC_RuleSwitching",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "parked_cleanly": parked_clean,
        "summary": {
            "intact_mean_b1_A": round(float(np.mean([r["block1_ruleA_occupancy"] for r in intact])), 4),
            "intact_mean_b2_B": round(float(np.mean([r["block2_ruleB_occupancy"] for r in intact])), 4),
            "intact_mean_b3_A": round(float(np.mean([r["block3_ruleA_occupancy"] for r in intact])), 4),
            "intact_switch_AB_rate": f"{sum(r['switched_A_to_B'] for r in intact)}/{len(intact)}",
            "intact_switch_BA_rate": f"{sum(r['switched_B_to_A'] for r in intact)}/{len(intact)}",
            "lesion_mean_b1_A": round(float(np.mean([r["block1_ruleA_occupancy"] for r in lesion])), 4),
            "lesion_mean_b2_B": round(float(np.mean([r["block2_ruleB_occupancy"] for r in lesion])), 4),
            "lesion_mean_b3_A": round(float(np.mean([r["block3_ruleA_occupancy"] for r in lesion])), 4),
            "lesion_switch_AB_rate": f"{sum(r['switched_A_to_B'] for r in lesion)}/{len(lesion)}",
        },
        "runs": runs,
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n=== EXPERIMENT R3 PHYSICAL SUMMARY ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
