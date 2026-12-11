#!/usr/bin/env python3
"""MuJoCo 4.0.0 Full PAULA+ALERM Suite on Official DeepMind trs_so_arm100 Model.

Validates the exact same PAULA+ALERM spiking substrate (0% backprop, 0% GPU, 0% replay)
in MuJoCo 4.0.0 on google-deepmind/mujoco_menagerie's trs_so_arm100 before/alongside
physical SO-ARM100 experiments:
  - M4-R1: Online B=1 Spiking Proprioceptive World Model, External Push/Payload/Jaw Contact
           Detection (AUROC & ms latency), Online Payload Re-Adaptation, and 40Hz Reflex vs 5Hz VLA.
  - M4-R3: Closed-Loop Cue-Free Binary-Spiking ACC -> M_stress -> PFC Autonomous Rule Switching
           (A -> B -> A, zero Python `if`-switches) against real MuJoCo 4 physical resistance torque,
           plus Lesion_No_ACC_M_Stress control across 3 seeds.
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

import mujoco
import numpy as np

from paula_cerebellum import CerebellumConfig, OnlinePAULACerebellum, SpikingACCPFCExecutive

SCENE_XML = "/Users/arterialist/Projects/agi-research/paula-so100/assets/trs_so_arm100/scene.xml"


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


class MuJoCo4SO100Env:
    """Thin 40 Hz proprioceptive wrapper around official trs_so_arm100 in MuJoCo 4."""

    def __init__(self, xml_path: str = SCENE_XML, hz: float = 40.0) -> None:
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.hz = hz
        self.dt = 1.0 / hz
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))
        self.jaw_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        self.base_jaw_mass = float(self.model.body_mass[self.jaw_body_id])
        self.home_q = np.array([0.0, -1.57, 1.57, 0.85, 0.0, 0.45], dtype=np.float64)
        self.reset()

    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.jaw_body_id] = self.base_jaw_mass
        self.data.qpos[:] = self.home_q
        self.data.ctrl[:] = self.home_q
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def set_payload_kg(self, extra_kg: float) -> None:
        self.model.body_mass[self.jaw_body_id] = self.base_jaw_mass + float(extra_kg)

    def get_obs(self) -> np.ndarray:
        """24-D normalized proprioception matching hardware SafeSO100 feature layout."""
        q = self.data.qpos.astype(np.float32)
        qd = self.data.qvel.astype(np.float32)
        tau = self.data.actuator_force.astype(np.float32)
        err = (self.data.ctrl - self.data.qpos).astype(np.float32)
        return np.concatenate([
            np.clip(q / 2.0, -3.0, 3.0),
            np.clip(qd / 3.0, -3.0, 3.0),
            np.clip(tau / 2.0, -3.0, 3.0),
            np.clip(err / 0.35, -3.0, 3.0),
        ]).astype(np.float32)

    def get_efference(self, target_q: np.ndarray) -> np.ndarray:
        return np.clip((target_q - self.data.qpos) / 0.4, -2.0, 2.0).astype(np.float32)

    def step(
        self,
        target_q: np.ndarray,
        qfrc_ext: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.data.ctrl[:] = np.clip(
            target_q,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        if qfrc_ext is not None:
            self.data.qfrc_applied[:] = qfrc_ext
        else:
            self.data.qfrc_applied[:] = 0.0
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        obs = self.get_obs()
        eff = self.get_efference(target_q)
        return obs, eff


def target_free_air(home: np.ndarray, t: float) -> np.ndarray:
    q = home.copy()
    q[0] += 0.42 * math.sin(1.25 * t)
    q[2] += 0.16 * math.sin(1.10 * t + 0.5)
    q[3] += 0.24 * math.sin(1.85 * t + 0.3)
    q[4] += 0.48 * math.sin(1.50 * t + 0.9)
    q[5] = 0.55 + 0.28 * math.sin(1.60 * t)
    return q


def run_m4_r1() -> dict[str, Any]:
    env = MuJoCo4SO100Env(hz=40.0)
    dt = env.dt
    cb = OnlinePAULACerebellum(CerebellumConfig(n_hidden=256, eta_pred=0.09, seed=11))

    # Phase 1: 20s (800 ticks) zero-pretraining B=1 online learning
    t_sim = 0.0
    e_dirs, e_pers, paula_ms, sim_ms = [], [], [], []
    for k in range(800):
        t_sim += dt
        tq = target_free_air(env.home_q, t_sim)
        ts0 = time.perf_counter()
        obs, eff = env.step(tq)
        sim_ms.append((time.perf_counter() - ts0) * 1000.0)
        tp0 = time.perf_counter()
        st = cb.step(obs, eff, learn=True, learn_hidden=True)
        paula_ms.append((time.perf_counter() - tp0) * 1000.0)
        e_dirs.append(st["e_dir"])
        e_pers.append(st["e_persist"])

    early_mse = float(np.mean(e_dirs[20:140]))
    late_mse = float(np.mean(e_dirs[560:800]))
    late_pers = float(np.mean(e_pers[560:800]))
    drop_pct = 100.0 * (1.0 - late_mse / max(late_pers, 1e-8))

    # Phase 2A: External Physical Push Disturbance (10 pushed vs 10 intact trials)
    push_peaks, intact_peaks, push_lats = [], [], []
    for _ in range(10):
        # Intact
        rs = []
        for k in range(60):
            t_sim += dt
            obs, eff = env.step(target_free_air(env.home_q, t_sim))
            st = cb.step(obs, eff, learn=False, freeze_baseline=True)
            rs.append(st["surprise_ratio"])
        intact_peaks.append(float(np.max(rs[15:50])))

        # Pushed (0.8 Nm physical disturbance torque on Rotation + Wrist_Pitch for 10 ticks = 250ms)
        rs = []
        det = None
        for k in range(60):
            t_sim += dt
            ext = np.array([0.85, 0.0, 0.0, -0.55, 0.0, 0.0]) if (16 <= k < 26) else None
            obs, eff = env.step(target_free_air(env.home_q, t_sim), qfrc_ext=ext)
            st = cb.step(obs, eff, learn=False, freeze_baseline=True)
            rs.append(st["surprise_ratio"])
            if k >= 16 and det is None and st["surprise_ratio"] >= 2.2:
                det = k
        push_peaks.append(float(np.max(rs[16:50])))
        if det is not None:
            push_lats.append(float((det - 16) * dt * 1000.0))
        for _ in range(20):
            t_sim += dt
            obs, eff = env.step(target_free_air(env.home_q, t_sim))
            cb.step(obs, eff, learn=False, freeze_baseline=True)

    push_auroc = compute_auroc(push_peaks, intact_peaks)

    # Phase 2B: Unannounced +200g Payload Mass Added to Gripper + Online B=1 Re-Adaptation
    env.set_payload_kg(0.200)
    pay_ratios, pay_early, pay_late = [], [], []
    for k in range(300):
        t_sim += dt
        obs, eff = env.step(target_free_air(env.home_q, t_sim))
        st = cb.step(obs, eff, learn=(k >= 60), learn_hidden=False, freeze_baseline=(k < 60))
        if k < 60:
            pay_ratios.append(st["surprise_ratio"])
        if 20 <= k < 60:
            pay_early.append(st["e_dir"])
        if 220 <= k < 300:
            pay_late.append(st["e_dir"])
    env.set_payload_kg(0.0)
    payload_adapt_pct = 100.0 * (1.0 - float(np.mean(pay_late)) / max(float(np.mean(pay_early)), 1e-8))

    # Phase 2C: Closed-Loop Contact Reflex (PAULA 40 Hz vs Slow VLA 5 Hz / 200 ms) on Jaw Clamp
    p_lats, p_forces, v_lats, v_forces = [], [], [], []
    for mode in ("paula_40hz", "vla_5hz"):
        for _ in range(6):
            env.reset()
            q_hold = env.home_q.copy()
            q_hold[5] = 0.65
            for _ in range(30):
                obs, eff = env.step(q_hold)
                cb.step(obs, eff, learn=True, learn_hidden=False)
            jaw_cmd = 0.65
            contact_tick = None
            react_tick = None
            peak_f = 0.0
            trig = False
            vla_cnt = 0
            for k in range(65):
                if not trig:
                    jaw_cmd = max(-0.174, jaw_cmd - 0.032)
                else:
                    jaw_cmd = min(0.65, jaw_cmd + 0.08)
                q_cmd = q_hold.copy()
                q_cmd[5] = jaw_cmd
                # Physical rigid object contact resistance when jaw closes below 0.05 rad
                ext = np.zeros(6)
                if env.data.qpos[5] < 0.05 and not trig:
                    ext[5] = 3.2 * (0.05 - env.data.qpos[5]) * 18.0
                obs, eff = env.step(q_cmd, qfrc_ext=ext)
                st = cb.step(obs, eff, learn=False, freeze_baseline=True)
                jf = abs(float(env.data.actuator_force[5]))
                peak_f = max(peak_f, jf)
                if contact_tick is None and env.data.qpos[5] < 0.05:
                    contact_tick = k
                if mode == "paula_40hz":
                    if not trig and contact_tick is not None and (st["surprise_ratio"] >= 2.0 or st["e_load"] >= 0.02):
                        trig = True
                        react_tick = k
                else:
                    if contact_tick is not None and not trig:
                        vla_cnt += 1
                        if vla_cnt >= 8:  # 200 ms @ 40 Hz
                            trig = True
                            react_tick = k
            lat = (react_tick - contact_tick) * dt * 1000.0 if (contact_tick is not None and react_tick is not None) else -1.0
            if mode == "paula_40hz":
                p_lats.append(lat); p_forces.append(peak_f)
            else:
                v_lats.append(lat); v_forces.append(peak_f)

    return {
        "mujoco_version": mujoco.__version__,
        "model": "google-deepmind/mujoco_menagerie/trs_so_arm100",
        "latency_ms": {
            "mujoco4_step_mean": round(float(np.mean(sim_ms)), 3),
            "paula_cerebellum_b1_mean": round(float(np.mean(paula_ms)), 3),
            "paula_cerebellum_b1_p95": round(float(np.percentile(paula_ms, 95)), 3),
        },
        "online_b1_world_model": {
            "early_e_dir": round(early_mse, 6),
            "late_e_dir": round(late_mse, 6),
            "late_persist": round(late_pers, 6),
            "drop_vs_persist_pct": round(drop_pct, 2),
        },
        "external_push_detection": {
            "auroc": round(push_auroc, 4),
            "push_peak_ratio": round(float(np.mean(push_peaks)), 2),
            "intact_peak_ratio": round(float(np.mean(intact_peaks)), 2),
            "mean_detect_latency_ms": round(float(np.mean(push_lats)), 1) if push_lats else None,
        },
        "payload_200g_shift_adaptation": {
            "peak_surprise_ratio": round(float(max(pay_ratios)), 2),
            "early_e_dir": round(float(np.mean(pay_early)), 6),
            "adapted_e_dir": round(float(np.mean(pay_late)), 6),
            "online_readapt_drop_pct": round(payload_adapt_pct, 2),
        },
        "contact_reflex_vs_slow_vla": {
            "paula_40hz_reaction_ms": round(float(np.mean(p_lats)), 1),
            "paula_40hz_peak_force_nm": round(float(np.mean(p_forces)), 3),
            "slow_vla_5hz_reaction_ms": round(float(np.mean(v_lats)), 1),
            "slow_vla_5hz_peak_force_nm": round(float(np.mean(v_forces)), 3),
            "force_reduction_pct": round(100.0 * (1.0 - float(np.mean(p_forces)) / max(float(np.mean(v_forces)), 1e-6)), 1),
        },
    }


def run_m4_r3() -> dict[str, Any]:
    """Closed-Loop Cue-Free Spiking ACC->M_stress->PFC A->B->A Switching in MuJoCo 4."""
    env = MuJoCo4SO100Env(hz=40.0)
    dt = env.dt
    results: dict[str, Any] = {}

    for label, lesion in [("Intact_Spiking_ACC_MStress_PFC", False), ("Lesion_No_ACC_MStress", True)]:
        b1_accs, b2_accs, b3_accs, lat_ab_s, lat_ba_s = [], [], [], [], []
        for seed in [11, 23, 44]:
            env.reset()
            exec_circ = SpikingACCPFCExecutive(lesion_no_acc_m_stress=lesion, seed=seed)
            hist_a = []
            t_sim = 0.0
            # 3 unannounced blocks x 240 ticks (6s each = 18s):
            # Block 1 [0..239]: Rule A valid (Rule B blocked by physical wrist-roll brake)
            # Block 2 [240..479]: Rule B valid (Rule A blocked by physical base-pan resistance!)
            # Block 3 [480..719]: Rule A valid again (Rule B blocked by physical wrist-roll resistance!)
            for k in range(720):
                t_sim += dt
                # Behavior A target: smooth horizontal base pan (Rotation)
                q_a = env.home_q.copy()
                q_a[0] += 0.50 * math.sin(1.8 * t_sim)
                # Behavior B target: smooth wrist-roll + vertical wrist-pitch bob
                q_b = env.home_q.copy()
                q_b[3] += 0.30 * math.sin(2.0 * t_sim)
                q_b[4] += 0.65 * math.sin(2.0 * t_sim)

                # Continuous spike-rate motor blending (ZERO Python `if` switch!)
                denom = exec_circ.rate_a + exec_circ.rate_b + 1e-6
                w_a = exec_circ.rate_a / denom
                w_b = exec_circ.rate_b / denom
                q_cmd = w_a * q_a + w_b * q_b

                # Physical environment obstacle: resists whichever motion rule is currently blocked
                ext = np.zeros(6)
                if 240 <= k < 480:
                    # Block 2: physical spring/damper blocking Rotation (Rule A)
                    ext[0] = -18.0 * (env.data.qpos[0] - env.home_q[0]) - 2.0 * env.data.qvel[0]
                else:
                    # Block 1 & 3: physical spring/damper blocking Wrist_Roll (Rule B)
                    ext[4] = -18.0 * (env.data.qpos[4] - env.home_q[4]) - 2.0 * env.data.qvel[4]

                obs, _ = env.step(q_cmd, qfrc_ext=ext)
                # Local proprioceptive tracking-error + load mismatch drives binary-spiking ACC!
                track_err = float(np.linalg.norm(obs[18:24]))
                load_err = float(np.linalg.norm(obs[12:18]))
                err_drive = max(0.0, 2.2 * track_err + 0.45 * load_err - 0.35)
                st = exec_circ.step(err_drive)
                hist_a.append(st["alpha_a"])

            b1_accs.append(float(np.mean(hist_a[80:240])))          # Should be ~1.0 (Rule A)
            b2_accs.append(1.0 - float(np.mean(hist_a[360:480])))   # Should be ~1.0 (Rule B)
            b3_accs.append(float(np.mean(hist_a[600:720])))         # Should be ~1.0 (Rule A back!)
            t_ab = next((k - 240 for k in range(240, 480) if hist_a[k] < 0.5), -1)
            t_ba = next((k - 480 for k in range(480, 720) if hist_a[k] > 0.5), -1)
            if t_ab >= 0:
                lat_ab_s.append(round(t_ab * dt, 2))
            if t_ba >= 0:
                lat_ba_s.append(round(t_ba * dt, 2))

        results[label] = {
            "block1_ruleA_occupancy": round(float(np.mean(b1_accs)), 4),
            "block2_ruleB_occupancy": round(float(np.mean(b2_accs)), 4),
            "block3_ruleA_occupancy": round(float(np.mean(b3_accs)), 4),
            "switch_AB_success_seeds": f"{len(lat_ab_s)}/3",
            "switch_BA_success_seeds": f"{len(lat_ba_s)}/3",
            "switch_AB_latency_s": lat_ab_s,
            "switch_BA_latency_s": lat_ba_s,
        }
    return results


def main() -> None:
    print(f"[MuJoCo {mujoco.__version__}] Running PAULA+ALERM R1 & R3 on official trs_so_arm100...", flush=True)
    r1 = run_m4_r1()
    r3 = run_m4_r3()
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "M4_R1_WorldModel_and_Reflex": r1,
        "M4_R3_Spiking_ACC_MStress_PFC_RuleSwitching": r3,
    }
    out = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/exp_mujoco4_paula_suite.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
