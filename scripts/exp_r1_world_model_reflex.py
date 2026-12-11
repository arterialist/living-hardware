#!/usr/bin/env python3
"""Experiment R1: Real-Time B=1 Spiking Proprioceptive World Model & Millisecond Reflex on SO-ARM100.

100% PAULA+ALERM faithful (0% pretraining, 0% GPU, 0% backprop, 0% replay, B=1 online on CPU):
  Phase 1: Online B=1 proprioceptive world-model learning on 20s of live 40 Hz 6-DOF motion.
  Phase 2: Real physical disturbance detection battery (no synthetic fakes):
           (2A) Gripper physical jaw-stop contact (5 contact vs 5 intact trials)
           (2B) Distal actuator torque-drop / gravity-slip fault on wrist_flex (5 fault vs 5 intact)
           (2C) Dynamic gravity-load / inertia shift (elbow extension) + live B=1 re-adaptation
  Phase 3: Closed-loop millisecond contact reflex (PAULA Cerebellum @ 40 Hz) vs Slow VLA (5 Hz, 200 ms)
           measuring real physical reaction latency (ms) and peak contact load.
  Phase 4: Offline cross-validation of neuron-model's exact DeepPAULAPredictiveSubstrate on the
           recorded real-hardware stream.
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
import torch

torch.set_num_threads(2)

from frontier_lab.paula_spiking_network import DeepPAULAPredictiveSubstrate
from paula_cerebellum import CerebellumConfig, OnlinePAULACerebellum
from safe_so100 import (
    ALL_MOTORS,
    MOTOR_IDS,
    SafeSO100,
    TelemetryFrame,
    _ADDR_GOAL_POS,
    _ADDR_TORQUE_ENABLE,
)


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return 0.5
    all_v = np.concatenate([pos, neg])
    order = np.argsort(all_v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_v) + 1, dtype=np.float64)
    sv = all_v[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (ranks[order[i]] + ranks[order[j - 1]])
        i = j
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0) / float(n_p * n_n))


def free_air_pose(base: dict[str, float], t: float) -> dict[str, float]:
    """Smooth coupled multi-DOF free-air trajectory (<= 0.42 rad/s)."""
    p = dict(base)
    p["shoulder_pan"] = base["shoulder_pan"] + 22.0 * math.sin(1.25 * t)
    p["wrist_flex"] = base["wrist_flex"] + 11.0 * math.sin(1.85 * t + 0.4)
    p["wrist_roll"] = base["wrist_roll"] + 26.0 * math.sin(1.50 * t + 0.9)
    p["gripper"] = 38.0 + 16.0 * math.sin(1.60 * t)
    return p


def efference_vec(goal: dict[str, float], frame: TelemetryFrame) -> np.ndarray:
    eff = np.zeros(6, dtype=np.float32)
    for i, m in enumerate(ALL_MOTORS):
        scale = 50.0 if m == "gripper" else 25.0
        eff[i] = float(np.clip((goal[m] - frame.pos_deg[m]) / scale, -2.0, 2.0))
    return eff


def main() -> None:
    hz = 40.0
    dt = 1.0 / hz
    arm = SafeSO100(
        port="/dev/cu.usbmodem5AB90651211",
        max_speed_rad_s=0.45,
        hz=hz,
        min_voltage_v=3.5,
        voltage_fault_ticks=6,
    )
    cb = OnlinePAULACerebellum(CerebellumConfig(n_hidden=256, eta_pred=0.09, seed=11))

    # Buffers for raw real-hardware telemetry saving & offline DeepPAULAPredictiveSubstrate check
    train_obs_log: list[np.ndarray] = []
    train_edir: list[float] = []
    train_epersist: list[float] = []
    train_srate: list[float] = []
    bus_read_ms: list[float] = []
    bus_write_ms: list[float] = []
    paula_ms: list[float] = []

    contact_trials_obs: list[np.ndarray] = []
    intact_contact_obs: list[np.ndarray] = []
    contact_peak_ratios: list[float] = []
    intact_contact_ratios: list[float] = []
    contact_lat_ms: list[float] = []

    fault_trials_obs: list[np.ndarray] = []
    intact_fault_obs: list[np.ndarray] = []
    fault_peak_ratios: list[float] = []
    intact_fault_ratios: list[float] = []
    fault_lat_ms: list[float] = []

    shift_obs_list: list[np.ndarray] = []
    shift_pre_ratios: list[float] = []
    shift_early_edir: list[float] = []
    shift_late_edir: list[float] = []

    reflex_paula_results: list[dict[str, float]] = []
    reflex_vla_results: list[dict[str, float]] = []

    def step_tick(
        target_pose: dict[str, float],
        *,
        learn: bool = True,
        learn_hidden: bool = True,
        freeze_baseline: bool = False,
        allow_rest: bool = False,
    ) -> tuple[TelemetryFrame, dict[str, Any], np.ndarray]:
        t_start = time.perf_counter()
        tw0 = time.perf_counter()
        sent = arm.send_pose(target_pose, allow_rest=allow_rest)
        w_ms = (time.perf_counter() - tw0) * 1000.0

        frame = arm.read_telemetry(check_safety=True)
        obs = frame.to_feature_vector(sent)
        eff = efference_vec(sent, frame)

        tp0 = time.perf_counter()
        st = cb.step(obs, eff, learn=learn, learn_hidden=learn_hidden, freeze_baseline=freeze_baseline)
        p_ms = (time.perf_counter() - tp0) * 1000.0

        bus_read_ms.append(frame.bus_read_ms)
        bus_write_ms.append(w_ms)
        paula_ms.append(p_ms)

        rem = dt - (time.perf_counter() - t_start)
        if rem > 0:
            time.sleep(rem)
        return frame, st, obs

    parked_clean = False
    max_temp_seen = 0
    min_volt_seen = 9.9
    t_sim = 0.0

    try:
        f0 = arm.connect(enable_torque=True)
        rest = dict(arm.rest_pose)
        # Comfortable low-current cleared working pose
        work = arm.clamp_pose(
            {
                "shoulder_pan": rest["shoulder_pan"],
                "shoulder_lift": rest["shoulder_lift"],
                "elbow_flex": rest["elbow_flex"] - 22.0,
                "wrist_flex": rest["wrist_flex"] - 28.0,
                "wrist_roll": rest["wrist_roll"],
                "gripper": 38.0,
            }
        )
        print("[R1] Staggered safe unfold to working pose...", flush=True)
        mid_u = dict(rest)
        mid_u["wrist_flex"] = work["wrist_flex"]
        mid_u["gripper"] = 38.0
        arm.move_to(mid_u, speed_rad_s=0.30, min_duration=1.2)
        arm.move_to(work, speed_rad_s=0.28, min_duration=1.4)

        # Smoothly align to t=0 of free-air trajectory
        arm.move_to(free_air_pose(work, 0.0), speed_rad_s=0.35, min_duration=0.8)

        # =====================================================================
        # PHASE 1: Online B=1 World Model Learning (20s = 800 ticks @ 40 Hz)
        # =====================================================================
        print("[R1 Phase 1] Online B=1 spiking proprioceptive learning (20s / 800 ticks)...", flush=True)
        cb.reset_state()
        for k in range(800):
            if arm.aborted:
                break
            t_sim += dt
            fr, st, obs = step_tick(free_air_pose(work, t_sim), learn=True, learn_hidden=True)
            train_obs_log.append(obs)
            train_edir.append(st["e_dir"])
            train_epersist.append(st["e_persist"])
            train_srate.append(st["spike_rate"])
            max_temp_seen = max(max_temp_seen, max(fr.temp_c.values()))
            min_volt_seen = min(min_volt_seen, min(fr.voltage_v.values()))

        early_mse = float(np.mean(train_edir[20:140]))
        late_mse = float(np.mean(train_edir[560:800]))
        late_pers = float(np.mean(train_epersist[560:800]))
        drop_pct = 100.0 * (1.0 - late_mse / max(late_pers, 1e-8))
        print(
            f"  Phase 1 converged: early_E_dir={early_mse:.5f} -> late_E_dir={late_mse:.5f} "
            f"(persist={late_pers:.5f}, drop={drop_pct:+.1f}%) | spike_rate={np.mean(train_srate[560:]):.3f}",
            flush=True,
        )

        # =====================================================================
        # PHASE 2A: Real Physical Gripper Jaw-Stop Contact (5 contact vs 5 intact)
        # =====================================================================
        print("[R1 Phase 2A] Real physical gripper jaw-stop contact battery (5 contact vs 5 intact)...", flush=True)
        for trial in range(5):
            # Intact 1.5s trial (60 ticks)
            tr_obs = []
            tr_ratios = []
            for k in range(60):
                t_sim += dt
                fr, st, obs = step_tick(free_air_pose(work, t_sim), learn=False, freeze_baseline=True)
                tr_obs.append(obs)
                tr_ratios.append(st["surprise_ratio"])
            intact_contact_obs.append(np.stack(tr_obs, axis=0))
            intact_contact_ratios.append(float(np.max(tr_ratios[15:50])))

            # Contact 1.5s trial (60 ticks): smoothly close jaws to physical stop 0% at ticks 15..38
            tr_obs = []
            tr_ratios = []
            contact_onset_tick = None
            detect_tick = None
            for k in range(60):
                t_sim += dt
                tp = free_air_pose(work, t_sim)
                if 15 <= k < 38:
                    # Smooth close to 0% physical jaw stop (allow_rest=True permits 0% briefly)
                    frac = min(1.0, (k - 14) / 10.0)
                    tp["gripper"] = (1.0 - frac) * 35.0
                elif k >= 38:
                    tp["gripper"] = 38.0
                fr, st, obs = step_tick(tp, learn=False, freeze_baseline=True, allow_rest=True)
                tr_obs.append(obs)
                tr_ratios.append(st["surprise_ratio"])
                if k >= 15 and contact_onset_tick is None and fr.load_mag["gripper"] >= 90:
                    contact_onset_tick = k
                if contact_onset_tick is not None and detect_tick is None and st["surprise_ratio"] >= 2.2:
                    detect_tick = k
            contact_trials_obs.append(np.stack(tr_obs, axis=0))
            contact_peak_ratios.append(float(np.max(tr_ratios[15:50])))
            if contact_onset_tick is not None and detect_tick is not None:
                contact_lat_ms.append(float((detect_tick - contact_onset_tick) * dt * 1000.0))

            # Brief settle back to normal free air
            for _ in range(25):
                t_sim += dt
                step_tick(free_air_pose(work, t_sim), learn=False, freeze_baseline=True)

        auroc_contact = compute_auroc(contact_peak_ratios, intact_contact_ratios)
        print(
            f"  Phase 2A Contact: AUROC={auroc_contact:.3f} | "
            f"peak_ratio contact={np.mean(contact_peak_ratios):.2f}x vs intact={np.mean(intact_contact_ratios):.2f}x | "
            f"mean_detect_lat={np.mean(contact_lat_ms) if contact_lat_ms else -1:.1f} ms",
            flush=True,
        )

        # =====================================================================
        # PHASE 2B: Real Physical Distal Actuator Compliance / Torque-Drop Fault
        # =====================================================================
        print("[R1 Phase 2B] Real distal actuator torque-drop fault on wrist_flex (5 fault vs 5 intact)...", flush=True)
        wf_id = MOTOR_IDS["wrist_flex"]
        for trial in range(5):
            # Intact 1.5s trial
            tr_obs, tr_ratios = [], []
            for k in range(60):
                t_sim += dt
                fr, st, obs = step_tick(free_air_pose(work, t_sim), learn=False, freeze_baseline=True)
                tr_obs.append(obs)
                tr_ratios.append(st["surprise_ratio"])
            intact_fault_obs.append(np.stack(tr_obs, axis=0))
            intact_fault_ratios.append(float(np.max(tr_ratios[15:50])))

            # Fault 1.5s trial: drop wrist_flex torque for 12 ticks (300 ms) so gravity induces real slip
            tr_obs, tr_ratios = [], []
            detect_tick = None
            for k in range(60):
                t_sim += dt
                if k == 16:
                    arm._write1(wf_id, _ADDR_TORQUE_ENABLE, 0)
                elif k == 28:
                    # Zero-jump re-enable at actual current tick
                    cur_f = arm.read_telemetry(check_safety=False)
                    arm._write2(wf_id, _ADDR_GOAL_POS, cur_f.pos_tick["wrist_flex"])
                    arm._write1(wf_id, _ADDR_TORQUE_ENABLE, 1)
                fr, st, obs = step_tick(free_air_pose(work, t_sim), learn=False, freeze_baseline=True)
                tr_obs.append(obs)
                tr_ratios.append(st["surprise_ratio"])
                if k >= 16 and detect_tick is None and st["surprise_ratio"] >= 2.2:
                    detect_tick = k
            # Ensure torque guaranteed back ON
            arm._write1(wf_id, _ADDR_TORQUE_ENABLE, 1)
            fault_trials_obs.append(np.stack(tr_obs, axis=0))
            fault_peak_ratios.append(float(np.max(tr_ratios[16:50])))
            if detect_tick is not None:
                fault_lat_ms.append(float((detect_tick - 16) * dt * 1000.0))

            for _ in range(25):
                t_sim += dt
                step_tick(free_air_pose(work, t_sim), learn=False, freeze_baseline=True)

        auroc_fault = compute_auroc(fault_peak_ratios, intact_fault_ratios)
        print(
            f"  Phase 2B Actuator Fault: AUROC={auroc_fault:.3f} | "
            f"peak_ratio fault={np.mean(fault_peak_ratios):.2f}x vs intact={np.mean(intact_fault_ratios):.2f}x | "
            f"mean_detect_lat={np.mean(fault_lat_ms) if fault_lat_ms else -1:.1f} ms",
            flush=True,
        )

        # =====================================================================
        # PHASE 2C: Dynamic Gravity-Load / Inertia Shift + Online B=1 Re-Adaptation
        # =====================================================================
        print("[R1 Phase 2C] Dynamic inertia/gravity shift (elbow extension -14 deg) + live B=1 re-adaptation...", flush=True)
        work_ext = dict(work)
        work_ext["elbow_flex"] = work["elbow_flex"] - 14.0
        # Smooth transition to extended arm while measuring surprise spike (first 60 ticks frozen, next 220 ticks online B=1 learn)
        for k in range(280):
            t_sim += dt
            blend = min(1.0, (k + 1) / 30.0)
            tp = free_air_pose(work, t_sim)
            tp["elbow_flex"] = work["elbow_flex"] - 14.0 * blend
            fr, st, obs = step_tick(tp, learn=(k >= 60), learn_hidden=False, freeze_baseline=(k < 60))
            shift_obs_list.append(obs)
            if k < 60:
                shift_pre_ratios.append(st["surprise_ratio"])
            if 30 <= k < 70:
                shift_early_edir.append(st["e_dir"])
            if 200 <= k < 280:
                shift_late_edir.append(st["e_dir"])

        # Smoothly return elbow back to normal work pose
        arm.move_to(free_air_pose(work, t_sim), speed_rad_s=0.30, min_duration=1.2)
        shift_adapt_drop = 100.0 * (1.0 - float(np.mean(shift_late_edir)) / max(float(np.mean(shift_early_edir)), 1e-8))
        print(
            f"  Phase 2C Gravity Shift: peak_surprise={max(shift_pre_ratios):.2f}x | "
            f"re-adaptation E_dir: {np.mean(shift_early_edir):.5f} -> {np.mean(shift_late_edir):.5f} ({shift_adapt_drop:+.1f}%)",
            flush=True,
        )

        # =====================================================================
        # PHASE 3: Live Millisecond Contact Reflex (PAULA 40 Hz vs Slow VLA 5 Hz)
        # =====================================================================
        print("[R1 Phase 3] Closed-loop contact reflex: PAULA Cerebellum (40 Hz) vs Slow VLA (5 Hz / 200 ms)...", flush=True)
        hold_pose = dict(work)
        hold_pose["gripper"] = 45.0
        arm.move_to(hold_pose, speed_rad_s=0.35, min_duration=0.8)

        # Brief 1s settle so cerebellum knows stationary/closing dynamics
        for _ in range(40):
            step_tick(hold_pose, learn=True, learn_hidden=False)

        for mode in ("paula_cerebellum_40hz", "slow_vla_5hz"):
            for tr in range(4):
                # Start open at 45%
                p_open = dict(hold_pose)
                p_open["gripper"] = 45.0
                arm.move_to(p_open, speed_rad_s=0.40, min_duration=0.5)
                for _ in range(15):
                    step_tick(p_open, learn=False, freeze_baseline=True)

                g_cmd = 45.0
                contact_t0 = None
                react_t = None
                peak_load = 0
                triggered = False
                vla_ticks_since_infer = 0
                vla_pending_halt = False

                for k in range(55):
                    if not triggered:
                        g_cmd = max(0.0, g_cmd - 1.8)  # Steady close ~72%/s toward physical jaw stop
                    else:
                        g_cmd = min(45.0, g_cmd + 3.5)  # Reflex release back open

                    tp = dict(hold_pose)
                    tp["gripper"] = g_cmd
                    fr, st, _ = step_tick(tp, learn=False, freeze_baseline=True, allow_rest=True)
                    peak_load = max(peak_load, fr.load_mag["gripper"])

                    if contact_t0 is None and fr.load_mag["gripper"] >= 85:
                        contact_t0 = fr.timestamp

                    if mode == "paula_cerebellum_40hz":
                        if not triggered and contact_t0 is not None and (st["surprise_ratio"] >= 2.0 or st["e_load"] >= 0.025):
                            triggered = True
                            react_t = fr.timestamp
                    else:
                        # Simulated 5 Hz VLA (200 ms = 8 ticks inference latency before action update)
                        if contact_t0 is not None and not vla_pending_halt:
                            vla_pending_halt = True
                            vla_ticks_since_infer = 0
                        if vla_pending_halt and not triggered:
                            vla_ticks_since_infer += 1
                            if vla_ticks_since_infer >= 8:  # 200 ms VLA cycle
                                triggered = True
                                react_t = fr.timestamp

                lat_ms = (react_t - contact_t0) * 1000.0 if (contact_t0 and react_t) else -1.0
                rec = {"trial": tr, "reaction_ms": round(lat_ms, 1), "peak_gripper_load": int(peak_load)}
                if mode == "paula_cerebellum_40hz":
                    reflex_paula_results.append(rec)
                else:
                    reflex_vla_results.append(rec)
            # Re-open gripper cleanly after each mode
            arm.move_to(hold_pose, speed_rad_s=0.40, min_duration=0.5)

        p_lat = np.mean([r["reaction_ms"] for r in reflex_paula_results if r["reaction_ms"] >= 0])
        p_load = np.mean([r["peak_gripper_load"] for r in reflex_paula_results])
        v_lat = np.mean([r["reaction_ms"] for r in reflex_vla_results if r["reaction_ms"] >= 0])
        v_load = np.mean([r["peak_gripper_load"] for r in reflex_vla_results])
        print(
            f"  Phase 3 Reflex: PAULA 40Hz = {p_lat:.1f} ms (peak_load={p_load:.0f}) vs "
            f"Slow VLA 5Hz = {v_lat:.1f} ms (peak_load={v_load:.0f})",
            flush=True,
        )

    finally:
        parked_clean = arm.park_and_disconnect()

    # Save raw real-hardware dataset for offline cross-validation & reproducibility
    train_arr = np.stack(train_obs_log, axis=0)
    raw_npz = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/exp_r1_raw_telemetry.npz")
    np.savez_compressed(
        raw_npz,
        train_obs=train_arr,
        contact_obs=np.stack(contact_trials_obs, axis=0),
        intact_contact_obs=np.stack(intact_contact_obs, axis=0),
        fault_obs=np.stack(fault_trials_obs, axis=0),
        intact_fault_obs=np.stack(intact_fault_obs, axis=0),
        shift_obs=np.stack(shift_obs_list, axis=0),
    )

    # =========================================================================
    # PHASE 4: Cross-Validate neuron-model's exact DeepPAULAPredictiveSubstrate
    # =========================================================================
    print("[R1 Phase 4] Evaluating neuron-model DeepPAULAPredictiveSubstrate on recorded hardware data...", flush=True)
    # Slice 800-tick free-air stream into 20 non-overlapping 40-tick windows (1s each)
    win_len = 40
    n_wins = len(train_arr) // win_len
    X_win = train_arr[: n_wins * win_len].reshape(n_wins, win_len, 24)
    # Push-pull non-negative encoding (48-D) for spiking PAULA substrate
    def enc_pp(a: np.ndarray) -> np.ndarray:
        return np.concatenate([np.maximum(a, 0.0), np.maximum(-a, 0.0)], axis=-1).astype(np.float32)

    X_tr_pp = enc_pp(X_win[:15])
    X_te_pp = enc_pp(X_win[15:])
    sub = DeepPAULAPredictiveSubstrate(
        in_dim=48, h1_dim=128, h2_dim=64, horizons=(1, 3, 5), eta_pred=0.03, seed=11
    )
    X_tr_t = torch.from_numpy(X_tr_pp)
    with torch.no_grad():
        for ep in range(12):
            sub.train_step_predictive(X_tr_t, learn_pred=True, learn_hidden=True, lr_scale=1.0)
        mh = sub.evaluate_multi_horizon(X_te_pp, horizons=(1, 3, 5), batch_size=8)
        tr_c = sub.compute_surprise_trace(enc_pp(np.stack(contact_trials_obs, axis=0)), batch_size=5)
        tr_ic = sub.compute_surprise_trace(enc_pp(np.stack(intact_contact_obs, axis=0)), batch_size=5)
        tr_f = sub.compute_surprise_trace(enc_pp(np.stack(fault_trials_obs, axis=0)), batch_size=5)
        tr_if = sub.compute_surprise_trace(enc_pp(np.stack(intact_fault_obs, axis=0)), batch_size=5)

    deep_contact_auc = compute_auroc(tr_c["per_tick_mse"][:, 14:48].max(axis=1), tr_ic["per_tick_mse"][:, 14:48].max(axis=1))
    deep_fault_auc = compute_auroc(tr_f["per_tick_mse"][:, 15:48].max(axis=1), tr_if["per_tick_mse"][:, 15:48].max(axis=1))

    br = np.asarray(bus_read_ms)
    bw = np.asarray(bus_write_ms)
    pm = np.asarray(paula_ms)
    tot = br + bw + pm

    summary = {
        "experiment": "R1_RealTime_Spiking_Proprioceptive_WorldModel_and_Reflex",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": {
            "port": arm.port,
            "control_hz": hz,
            "parked_cleanly": parked_clean,
            "max_temp_c": max_temp_seen,
            "min_voltage_v": min_volt_seen,
        },
        "latency_profile_ms": {
            "bus_sync_read_mean": round(float(br.mean()), 3),
            "bus_sync_read_p95": round(float(np.percentile(br, 95)), 3),
            "bus_sync_write_mean": round(float(bw.mean()), 3),
            "paula_cerebellum_b1_mean": round(float(pm.mean()), 3),
            "paula_cerebellum_b1_p95": round(float(np.percentile(pm, 95)), 3),
            "total_closed_loop_mean": round(float(tot.mean()), 3),
            "total_closed_loop_p95": round(float(np.percentile(tot, 95)), 3),
            "achievable_closed_loop_hz": round(1000.0 / float(tot.mean()), 1),
        },
        "phase1_online_b1_convergence": {
            "ticks": len(train_edir),
            "early_e_dir_mse": round(early_mse, 6),
            "late_e_dir_mse": round(late_mse, 6),
            "late_persist_mse": round(late_pers, 6),
            "drop_vs_persist_pct": round(drop_pct, 2),
            "online_convergence_drop_pct": round(100.0 * (1.0 - late_mse / max(early_mse, 1e-8)), 2),
            "mean_spike_rate": round(float(np.mean(train_srate[560:])), 4),
        },
        "phase2_physical_disturbance_detection": {
            "gripper_jaw_contact": {
                "auroc": round(auroc_contact, 4),
                "mean_peak_surprise_ratio": round(float(np.mean(contact_peak_ratios)), 3),
                "intact_peak_surprise_ratio": round(float(np.mean(intact_contact_ratios)), 3),
                "mean_detect_latency_ms": round(float(np.mean(contact_lat_ms)), 1) if contact_lat_ms else None,
                "per_trial_lat_ms": contact_lat_ms,
            },
            "wrist_flex_torque_drop_fault": {
                "auroc": round(auroc_fault, 4),
                "mean_peak_surprise_ratio": round(float(np.mean(fault_peak_ratios)), 3),
                "intact_peak_surprise_ratio": round(float(np.mean(intact_fault_ratios)), 3),
                "mean_detect_latency_ms": round(float(np.mean(fault_lat_ms)), 1) if fault_lat_ms else None,
                "per_trial_lat_ms": fault_lat_ms,
            },
            "gravity_inertia_shift_readaptation": {
                "peak_surprise_ratio_on_shift": round(float(max(shift_pre_ratios)), 3),
                "early_shifted_e_dir": round(float(np.mean(shift_early_edir)), 6),
                "adapted_shifted_e_dir": round(float(np.mean(shift_late_edir)), 6),
                "online_readapt_drop_pct": round(shift_adapt_drop, 2),
            },
        },
        "phase3_closed_loop_reflex_vs_slow_vla": {
            "paula_cerebellum_40hz": {
                "mean_reaction_ms": round(float(p_lat), 1),
                "mean_peak_gripper_load": round(float(p_load), 1),
                "trials": reflex_paula_results,
            },
            "slow_vla_5hz_200ms": {
                "mean_reaction_ms": round(float(v_lat), 1),
                "mean_peak_gripper_load": round(float(v_load), 1),
                "trials": reflex_vla_results,
            },
            "speedup_factor": round(float(v_lat / max(p_lat, 1.0)), 2),
            "peak_load_reduction_pct": round(100.0 * (1.0 - float(p_load) / max(float(v_load), 1.0)), 1),
        },
        "phase4_deep_paula_predictive_substrate_crosscheck": {
            "h1_drop_vs_persist_pct": round(float(mh[1]["surprise_drop_vs_persist_pct"]), 2),
            "h3_drop_vs_persist_pct": round(float(mh[3]["surprise_drop_vs_persist_pct"]), 2),
            "h5_drop_vs_persist_pct": round(float(mh[5]["surprise_drop_vs_persist_pct"]), 2),
            "gripper_contact_auroc": round(deep_contact_auc, 4),
            "wrist_fault_auroc": round(deep_fault_auc, 4),
        },
    }

    out_path = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/exp_r1_world_model_reflex.json")
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== EXPERIMENT R1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
