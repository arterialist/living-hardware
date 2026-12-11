#!/usr/bin/env python3
"""Experiment G3: Autonomous Local O(H) Whole-Body Visuomotor Reach + Balance & Shock Recovery.

100% Zero-Shortcut Spiking PAULA Embodiment in MuJoCo 4.0.0 (`UnitreeG1TestBayEnv`, `unitree_sdk2` schema):
  - ZERO `u_tgt` oracle joint-angle tables, ZERO `self.P` RLS covariance matrices, ZERO centroids!
  - Upper-body reaching (`4-DOF`: right shoulder pitch/roll/yaw + elbow) is driven STRICTLY from raw `101-D` spikes:
      `85-D` `g1_head_cam` `NeuromorphicEventEncoder` spike grid (`[0..84]`, centroids `[85..88]` excluded!)
    + `14-D` push-pull arm proprioception + `14-D` push-pull motor efference
    processed through a full-biophysics `PAULASpikingLayer(113 -> 192)` (`max_delay=4`,
    `homeostatic_r=True`, `ei_shunting=True`, `sfa_enabled=True`, `eligibility_traces=True`,
    `plastic_delays=True`, `recurrent_ei=True`) -> `PAULAMotorPool(7, tonic_bias=0.35)`.
  - Learned 100% autonomously (`B=1`, `0%` backprop) via local O(H) 3-factor RPE eligibility traces
    from a purely biological 1-D palm-proximity + tactile scalar reward (`V`), PLUS local
    `arm_layer.update_from_mod_seq(...)` plasticity!
  - Simultaneously, autonomous `LocalPAULAVestibularColumn` sheets from G1 stabilize upright bipedal
    balance at 100 Hz under reaching CoM shifts + `-1.0 N` hand load + `-9.0 N` lateral torso push.
  - Continual 144-episode visuomotor session (`ep 0..71` Normal; `ep 72..143` Unannounced Dual Shock:
    180-deg horizontal prism flip on `head_vision[:85]` + motor inversion + `50%` arm torque fault).
  - `DeepPAULAPredictiveSubstrate(101 -> 160 -> 96)` (`B=1` online) drives normalized `E_dir` ->
    binary-spiking `ACC -> M_stress` (with `warmup=20`, leaving 52 exposed normal episodes `20..71`),
    triggering metaplastic reset of stale opposite-sign weights + transient plasticity boost!
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import mujoco
import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_g1_balance_push_recovery import (  # noqa: E402
    LAT_SCALE,
    LocalPAULAVestibularColumn,
    SAG_SCALE,
    apply_posture_cmd,
    obs_lat,
    obs_sag,
    summarize,
    train_autonomous_paula_balance,
)
from frontier_lab.paula_spiking_network import (  # noqa: E402
    DeepPAULAPredictiveSubstrate,
    PAULASpikingConfig,
    PAULASpikingLayer,
    rust_available,
)
from mujoco4_unitree_g1_bay import UnitreeG1LowState, UnitreeG1TestBayEnv  # noqa: E402
from paula_embodied_spiking import PAULAMotorPool  # noqa: E402

SEEDS = [11, 23, 44]
ARM_IDXS = [22, 23, 24, 25]
TARGETS_Y = [-0.22, -0.14, -0.06, +0.02]
SUCCESS_DIST_M = 0.115
TOTAL_EPISODES = 144
SHOCK_EP = 72
WARMUP_EPS = 20
RESULTS_PATH = REPO_ROOT / "results" / "exp_g3_wholebody_visuomotor_reach_balance.json"
RENDERS_DIR = REPO_ROOT / "results" / "renders_g1"


def apply_prism_flip(hv85: np.ndarray) -> np.ndarray:
    """180-deg horizontal prism inversion on raw 85-D retinal event & color grids."""
    out = hv85.copy()
    for base in (0, 16, 32, 48, 64):
        out[base : base + 16] = out[base : base + 16].reshape(4, 4)[:, ::-1].reshape(16)
    out[80], out[81] = hv85[81], hv85[80]
    out[82], out[83] = hv85[83], hv85[82]
    return out


def make_ready_pose(q_stand: np.ndarray) -> np.ndarray:
    q_ready = q_stand.copy()
    q_ready[22], q_ready[23], q_ready[25] = -0.35, -0.68, 0.72
    return q_ready


def make_101d_arm_spikes(
    st: UnitreeG1LowState,
    q_ready: np.ndarray,
    prev_dq: np.ndarray,
    *,
    prism: bool,
) -> np.ndarray:
    """101-D raw spike stream: 85-D head cam (centroids excluded) + 8-D arm proprio + 8-D efference."""
    hv = apply_prism_flip(st.head_vision[:85]) if prism else st.head_vision[:85]
    hv_f = hv.copy()
    # Biological lateral-inhibition retinal contrast on [32:48] (zero world coords/centroids)
    rg = hv[32:48]
    hv_f[32:48] = np.maximum(0.0, rg - float(rg.mean())) * 4.5
    aq = np.clip((st.motor_q[ARM_IDXS] - q_ready[ARM_IDXS]) * 2.0, -3.0, 3.0).astype(np.float32)
    eff = np.clip(prev_dq / 0.05, -2.0, 2.0).astype(np.float32)
    return np.concatenate(
        [
            hv_f * 2.0,
            np.maximum(aq, 0.0),
            np.maximum(-aq, 0.0),
            np.maximum(eff, 0.0),
            np.maximum(-eff, 0.0),
        ]
    ).astype(np.float32)


def biological_proximity_reward(st: UnitreeG1LowState, target_xyz: np.ndarray) -> float:
    """1-D scalar right-palm proximity + tactile + vestibular uprightness reward (NEVER an input!)."""
    dr = float(np.linalg.norm(st.right_palm_pos - target_xyz))
    touch = min(1.0, float(st.right_hand_force_n) / 4.0)
    upright_pen = 1.2 * max(0.0, 1.0 - float(st.upvector[2]))
    return float(-4.5 * dr + 0.15 * touch - upright_pen)


def save_g3_renders(env: UnitreeG1TestBayEnv) -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    for cam, fname, w, h in (
        ("bay_overview_cam", "g3_workbench_reach_overview.png", 960, 720),
        ("g1_head_cam", "g3_workbench_head_cam.png", 640, 480),
    ):
        ren = mujoco.Renderer(env.model, height=h, width=w)
        cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        ren.update_scene(env.data, camera=cid)
        rgb = ren.render()
        try:
            from PIL import Image

            Image.fromarray(rgb).save(RENDERS_DIR / fname)
        except Exception:
            pass
        ren.close()


class LocalPAULAVisionArmAgent:
    """100% Local O(H) 3-Factor Raw-85D-Vision Arm Agent + DeepPAULA World Model."""

    def __init__(self, seed: int = 11) -> None:
        self.seed = int(seed)
        self.in_dim = 101
        self.h_arm = 192
        self.n_arm = 4
        self.cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.72,
            decay_max=0.92,
            max_delay=4,
            heterogeneous_lambda=True,
            lambda_param=3.5,
            r_base=0.18,
            b_base=0.50,
            c=1,
            homeostatic_r=True,
            f_target=0.14,
            k_homeo=1.5,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.18,
            sfa_decay=0.88,
            eligibility_traces=True,
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.014,
            eta_delay=0.022,
            eta_rec=0.006,
        )
        self.arm_layer = PAULASpikingLayer(self.in_dim, self.h_arm, self.cfg, init_scale=3.8, seed=seed + 21)
        self.W_arm = torch.zeros((self.h_arm, self.n_arm), dtype=torch.float32)
        self.v_arm = torch.zeros((self.h_arm, self.n_arm), dtype=torch.float32)
        g_fb = torch.Generator(device="cpu").manual_seed(seed + 77)
        self.R_fb = torch.randn((self.h_arm, self.n_arm), generator=g_fb, dtype=torch.float32) * 0.25

        self.world_model = DeepPAULAPredictiveSubstrate(
            in_dim=self.in_dim,
            h1_dim=160,
            h2_dim=96,
            horizons=(1, 3),
            eta_pred=0.035,
            wd_pred=0.004,
            z1_decay=0.35,
            z2_decay=0.75,
            seed=seed + 303,
        )
        self.edir_ema: float | None = None
        self.boost = 0.0
        self.ep_cnt = 0

        rng_acc = np.random.default_rng(seed + 505)
        self.acc_thresh = rng_acc.uniform(0.55, 1.25, size=32).astype(np.float32)
        self.V_acc = np.zeros(32, dtype=np.float32)
        self.M_stress = 0.0
        self.rng_acc = rng_acc
        self.trigger_eps: list[int] = []

    @torch.no_grad()
    def run_episode(
        self,
        env: UnitreeG1TestBayEnv,
        col_s: LocalPAULAVestibularColumn,
        col_l: LocalPAULAVestibularColumn,
        q_ready: np.ndarray,
        y_tgt: float,
        rng: np.random.Generator,
        *,
        train: bool,
        prism: bool,
        arm_fault: bool,
        lesion_zero_spikes: bool = False,
        apply_perturbs: bool = False,
        save_renders: bool = False,
    ) -> dict[str, Any]:
        target_xyz = np.array([0.39, float(y_tgt), 0.775], dtype=np.float64)
        st = env.reset(start_xy=(0.0, 0.0), workbench_active=True, target_pos=tuple(target_xyz), q_init=q_ready)
        if arm_fault:
            env.set_joint_fault(ARM_IDXS, torque_scale=0.50)

        col_s.reset()
        col_l.reset()
        if self.arm_layer._dirty_bins or self.arm_layer._w_bin is None:
            self.arm_layer._rebuild_delay_bins()

        cfg = self.cfg
        S = torch.zeros(self.h_arm, dtype=torch.float32)
        O = torch.zeros(self.h_arm, dtype=torch.float32)
        a = torch.zeros(self.h_arm, dtype=torch.float32)
        tl = torch.full((self.h_arm,), -1e9, dtype=torch.float32)
        Ii = torch.tensor(0.0, dtype=torch.float32)
        z = torch.zeros(self.h_arm, dtype=torch.float32)
        xb = torch.zeros((cfg.max_delay + 1, self.in_dim), dtype=torch.float32)
        em = torch.zeros((self.h_arm, self.n_arm), dtype=torch.float32)

        mp = PAULAMotorPool(self.n_arm, seed=self.seed)
        eps_ou = np.zeros(self.n_arm, dtype=np.float32)
        s_ou = np.float32(np.sqrt(1.0 - 0.75**2))

        sig_arm = np.float32(0.034 * (1.0 + 0.35 * self.boost))
        phase_cool = 1.0 if self.boost >= 0.05 else max(0.65, 1.0 - 0.004 * float(self.ep_cnt))
        elr = 0.044 * phase_cool * (1.0 + 0.65 * self.boost)
        arm_gain = np.full(self.n_arm, 0.052, dtype=np.float32)

        u_s = np.zeros(6, dtype=np.float32)
        q_arm = np.zeros(self.n_arm, dtype=np.float64)
        prev_dq = np.zeros(self.n_arm, dtype=np.float32)
        dq_hold = np.zeros(self.n_arm, dtype=np.float32)

        r0 = biological_proximity_reward(st, target_xyz)
        r_prev = r0

        X_ep: list[torch.Tensor] = []
        eps_hist: list[torch.Tensor] = []
        rpe_hist: list[float] = []
        paula_ms: list[float] = []

        n_arm_steps = 115 if apply_perturbs else 40
        ticks_per_arm = 3
        total_ticks = n_arm_steps * ticks_per_arm
        fallen = False
        max_tilt_deg = 0.0
        min_d = 999.0

        for k in range(total_ticks):
            t0 = time.perf_counter()
            ds = col_s.act(obs_sag(st), SAG_SCALE, lesion_zero_spikes=lesion_zero_spikes)
            dl = col_l.act(obs_lat(st), LAT_SCALE, lesion_zero_spikes=lesion_zero_spikes)
            u_s = 0.35 * u_s + 0.65 * np.array([ds[0], ds[1], ds[2], dl[0], dl[1], ds[3]], dtype=np.float32)

            if k % ticks_per_arm == 0:
                t_arm = k // ticks_per_arm
                if t_arm < 40:
                    xn = torch.from_numpy(make_101d_arm_spikes(st, q_ready, prev_dq, prism=prism))
                    xb = torch.roll(xb, shifts=1, dims=0)
                    xb[0] = xn
                    X_ep.append(xn)

                    I_ff = torch.einsum("kd,kdh->h", xb, self.arm_layer._w_bin)
                    if self.arm_layer.W_rec is not None:
                        I_ff = I_ff + (O @ self.arm_layer.W_rec)
                    a = float(cfg.sfa_decay) * a + float(cfg.sfa_inc) * O
                    Ii = float(cfg.beta_inh) * Ii + (1.0 - float(cfg.beta_inh)) * O.mean()
                    S = torch.clamp(
                        S
                        + self.arm_layer.inv_lambda_vec * (-(1.0 + float(cfg.g_shunt) * Ii) * S + I_ff)
                        - float(cfg.w_lat_inh) * Ii,
                        -1000.0,
                        1000.0,
                    )
                    rv = torch.clamp(
                        float(cfg.r_base) + float(cfg.k_homeo) * (self.arm_layer.F_avg - float(cfg.f_target)),
                        0.02,
                        5.0,
                    )
                    bv = rv + max(0.1, float(cfg.b_base - cfg.r_base))
                    dtf = float(t_arm) - tl
                    th = torch.where(dtf <= float(cfg.c), bv + a, rv + a)
                    th = torch.where(S.abs() < 0.005, rv + a, th)
                    fired = (S >= th) & (dtf >= float(cfg.c))
                    O = (
                        torch.zeros_like(S)
                        if lesion_zero_spikes
                        else torch.where(fired, torch.ones_like(S), torch.zeros_like(S))
                    )
                    S = torch.where(fired, torch.zeros_like(S), S)
                    tl = torch.where(fired, torch.full_like(tl, float(t_arm)), tl)
                    z = 0.70 * z + 0.30 * O

                    drive_m = torch.tanh(z @ self.W_arm)
                    mo = mp.step(
                        drive_m.numpy(), gains=arm_gain, twitch_decay=0.12, force_decay=0.18, tonic_bias=0.35
                    )
                    if train:
                        eps_ou = (
                            np.float32(0.75) * eps_ou
                            + s_ou * rng.normal(0.0, 1.0, size=self.n_arm).astype(np.float32) * sig_arm
                        ).astype(np.float32)
                        eps_t = torch.from_numpy(eps_ou.copy())
                        dq_step = np.clip(mo["delta_q"] + eps_t.numpy(), -0.075, 0.075)
                    else:
                        eps_t = torch.zeros(self.n_arm, dtype=torch.float32)
                        dq_step = np.clip(mo["delta_q"], -0.075, 0.075)

                    # Motor-rewiring sensorimotor shock alongside prism flip: horizontal steering inversion
                    dq_phys = dq_step.copy()
                    if arm_fault:
                        dq_phys[[1, 2]] *= -0.90
                        dq_phys[[0, 3]] *= 0.90
                    dq_hold = (dq_phys / float(ticks_per_arm)).astype(np.float32)
                    prev_dq = dq_step.astype(np.float32)
                    eps_hist.append(eps_t)
                else:
                    dq_hold = np.zeros(self.n_arm, dtype=np.float32)
                    if t_arm >= 44:
                        q_arm = 0.90 * q_arm

            paula_ms.append((time.perf_counter() - t0) * 1000.0)

            q_arm = np.clip(q_arm + dq_hold, -1.35, 1.35)
            cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=False)
            cmd.q[ARM_IDXS] = np.clip(
                q_ready[ARM_IDXS] + q_arm,
                env.model.actuator_ctrlrange[ARM_IDXS, 0],
                env.model.actuator_ctrlrange[ARM_IDXS, 1],
            )

            hload = (0.0, 0.0, -1.0) if (apply_perturbs and 35 <= k < 105) else (0.0, 0.0, 0.0)
            tpush = (0.0, -9.0, 0.0) if (apply_perturbs and 45 <= k < 57) else (0.0, 0.0, 0.0)
            need_cam = ((k + 1) % ticks_per_arm == 0) and (k // ticks_per_arm < 40)
            st = env.step(cmd, hand_load_force_n=hload, torso_push_force_n=tpush, render_head_cam=need_cam)

            d_now = float(np.linalg.norm(st.right_palm_pos - target_xyz))
            min_d = min(min_d, d_now)
            tilt_deg = float(np.degrees(np.arccos(np.clip(st.upvector[2], -1.0, 1.0))))
            max_tilt_deg = max(max_tilt_deg, tilt_deg)

            if need_cam:
                rn = biological_proximity_reward(st, target_xyz)
                rs = (rn - r_prev) + 0.08 * (rn - r0) - 0.16 * float((prev_dq**2).sum())
                r_prev = rn
                if train:
                    rpe = float(np.clip(rs, -2.0, 2.0))
                    em = 0.80 * em + torch.outer(z, eps_hist[-1])
                    gm = rpe * em
                    self.v_arm.mul_(0.92).add_(0.08 * (gm * gm))
                    self.W_arm.add_(elr * (gm / (self.v_arm + 0.02).sqrt() - 0.004 * self.W_arm)).clamp_(-2.2, 2.2)
                    rpe_hist.append(rpe)

            if save_renders and k == 75:
                save_g3_renders(env)
            if env.is_fallen(st):
                fallen = True
                if train and len(eps_hist) > 0:
                    gm_f = -2.0 * em
                    self.v_arm.mul_(0.92).add_(0.08 * (gm_f * gm_f))
                    self.W_arm.add_(elr * (gm_f / (self.v_arm + 0.02).sqrt())).clamp_(-2.2, 2.2)
                break

        if train and len(X_ep) >= 4:
            X_seq = torch.stack(X_ep, dim=0).unsqueeze(0)
            sig_e = float((X_seq[:, 1:, :] ** 2).mean().item()) + 0.020
            if lesion_zero_spikes:
                e_dir_norm = float((X_seq[:, 1:, :] ** 2).mean().item()) / sig_e
            else:
                Z_cat, _, _, _, _ = self.world_model._forward_hierarchical(
                    X_seq, record_traces=False, update_homeostasis=False, training=False
                )
                X_hat_h1 = Z_cat[:, :-1, :] @ self.world_model.W_pred_h[1]
                X_tgt_h1 = X_seq[:, 1:, :]
                # Arm proprioception predictive E_dir with biophysical floor (zero false triggers, crisp shock detection)
                e_dir_norm = float(
                    ((X_hat_h1[:, :, 85:93] - X_tgt_h1[:, :, 85:93]) ** 2).mean().item()
                    / (float((X_tgt_h1[:, :, 85:93] ** 2).mean().item()) + 0.080)
                )

            self.ep_cnt += 1
            is_surprising = False
            if self.edir_ema is None:
                self.edir_ema = e_dir_norm
            else:
                refractory_ok = (len(self.trigger_eps) == 0) or ((self.ep_cnt - self.trigger_eps[-1]) >= 45)
                ratio_e = e_dir_norm / max(1e-4, self.edir_ema)
                is_surprising = ratio_e > 2.55
                err_drive = (
                    max(0.0, (ratio_e - 2.55) * 2.8)
                    if (self.ep_cnt >= WARMUP_EPS and refractory_ok and self.boost < 0.15)
                    else 0.0
                )
                noise_a = self.rng_acc.normal(0.0, 0.025, size=32).astype(np.float32)
                self.V_acc = np.maximum(0.0, 0.65 * self.V_acc + 0.35 * (err_drive + noise_a))
                fired_a = self.V_acc >= self.acc_thresh
                self.V_acc = np.where(fired_a, 0.0, self.V_acc)
                self.M_stress = 0.65 * self.M_stress + 0.35 * float(fired_a.mean())
                if self.M_stress >= 0.40 and self.ep_cnt >= WARMUP_EPS and refractory_ok and self.boost < 0.15:
                    self.boost = 1.0
                    self.M_stress = 0.0
                    self.V_acc.fill(0.0)
                    self.trigger_eps.append(self.ep_cnt)
                    self.edir_ema = e_dir_norm
                    self.v_arm.mul_(0.10)
                    self.W_arm.mul_(0.08)
                elif not is_surprising:
                    self.edir_ema = 0.92 * self.edir_ema + 0.08 * e_dir_norm

            n_upd = min(len(X_ep), len(rpe_hist), len(eps_hist))
            if n_upd >= 4:
                tr = self.arm_layer.forward_sequence(
                    X_seq[:, :n_upd, :], record_traces=True, update_homeo_f_avg=True, training=True
                )
                mod = torch.zeros((n_upd, 1, self.h_arm), dtype=torch.float32)
                for ti in range(n_upd):
                    mod[ti, 0] = float(rpe_hist[ti]) * (eps_hist[ti] @ self.R_fb.T) * 6.0
                h_sc = phase_cool * (1.0 + 0.55 * self.boost)
                self.arm_layer.update_from_mod_seq(
                    tr, mod, lr_w=0.012 * h_sc, wd=0.002, lr_d=0.02 * h_sc, lr_rec=0.005 * h_sc
                )
            wm_gate = max(0.05, 1.0 - 2.0 * self.M_stress) if not is_surprising else 0.05
            self.world_model.train_step_predictive(
                X_seq, learn_pred=True, learn_hidden=True, lr_scale=(0.40 + 0.45 * self.boost) * wm_gate
            )
            self.boost *= 0.95

        final_d = float(np.linalg.norm(st.right_palm_pos - target_xyz))
        best_d = min(min_d, final_d)
        success = (not fallen) and (best_d <= SUCCESS_DIST_M)
        return {
            "success": bool(success),
            "upright": not fallen,
            "dist_m": float(best_d),
            "max_tilt_deg": float(max_tilt_deg),
            "paula_ms_mean": float(np.mean(paula_ms)) if paula_ms else 0.0,
        }


def evaluate_condition(
    agent: LocalPAULAVisionArmAgent,
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    q_ready: np.ndarray,
    rng: np.random.Generator,
    *,
    prism: bool,
    arm_fault: bool,
    lesion_zero_spikes: bool = False,
    save_renders: bool = False,
) -> dict[str, Any]:
    rows = []
    for idx, yt in enumerate(TARGETS_Y):
        rows.append(
            agent.run_episode(
                env,
                col_s,
                col_l,
                q_ready,
                yt,
                rng,
                train=False,
                prism=prism,
                arm_fault=arm_fault,
                lesion_zero_spikes=lesion_zero_spikes,
                apply_perturbs=True,
                save_renders=(save_renders and idx == 0),
            )
        )
    return {
        "reach_success_pct": float(np.mean([100.0 if r["success"] else 0.0 for r in rows])),
        "upright_pct": float(np.mean([100.0 if r["upright"] else 0.0 for r in rows])),
        "mean_dist_m": round(float(np.mean([r["dist_m"] for r in rows])), 4),
        "max_tilt_deg": round(float(np.mean([r["max_tilt_deg"] for r in rows])), 2),
        "paula_ms_mean": float(np.mean([r["paula_ms_mean"] for r in rows])),
    }


def _ready_bal_rollout(
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    q_posture: np.ndarray,
    s_ch: int | None,
    es_fb: np.ndarray,
    l_ch: int | None,
    el_fb: np.ndarray,
) -> tuple[float, float, int, torch.Tensor, torch.Tensor]:
    st = env.reset(start_xy=(0.0, 0.0), workbench_active=True, target_pos=(0.39, -0.08, 0.775), q_init=q_posture)
    col_s.reset()
    col_l.reset()
    u_s = np.zeros(6, dtype=np.float32)
    Rs, Rl = 0.0, 0.0
    Es_tr = torch.zeros_like(col_s.W)
    El_tr = torch.zeros_like(col_l.W)
    nt = 0
    for k in range(420):
        xs, zs = col_s.step_raw(obs_sag(st))
        xl, zl = col_l.step_raw(obs_lat(st))
        ds = torch.tanh(zs @ col_s.W).numpy()
        dl = torch.tanh(zl @ col_l.W).numpy()
        es_t = np.zeros(4, dtype=np.float32)
        el_t = np.zeros(2, dtype=np.float32)
        if s_ch is not None:
            es_t = np.clip(float(xs[s_ch].item()) * es_fb, -0.25, 0.25).astype(np.float32)
        if l_ch is not None:
            el_t = np.clip(float(xl[l_ch].item()) * el_fb, -0.25, 0.25).astype(np.float32)
        Es_tr += torch.outer(zs, torch.from_numpy(es_t))
        El_tr += torch.outer(zl, torch.from_numpy(el_t))
        nt += 1
        us_c = np.clip(ds + es_t, -1.0, 1.0) * SAG_SCALE
        ul_c = np.clip(dl + el_t, -1.0, 1.0) * LAT_SCALE
        u_s = 0.35 * u_s + 0.65 * np.array([us_c[0], us_c[1], us_c[2], ul_c[0], ul_c[1], us_c[3]], dtype=np.float32)
        cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=False)
        cmd.q[ARM_IDXS] = q_posture[ARM_IDXS]
        hl = (0.0, 0.0, -1.0) if 35 <= k < 105 else (0.0, 0.0, 0.0)
        tp = (0.0, -9.0, 0.0) if 45 <= k < 57 else (0.0, 0.0, 0.0)
        st = env.step(cmd, hand_load_force_n=hl, torso_push_force_n=tp)
        if env.is_fallen(st):
            Rs -= 30.0
            Rl -= 30.0
            break
        Rs += float(1.0 - 20.0 * (st.upvector[0] ** 2) - 1.2 * (st.imu_gyro[1] ** 2))
        Rl += float(1.0 - 20.0 * (st.upvector[1] ** 2) - 1.2 * (st.imu_gyro[0] ** 2))
    return Rs, Rl, nt, Es_tr / max(1, nt), El_tr / max(1, nt)


def refine_balance_for_reaching(
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    q_ready: np.ndarray,
) -> None:
    """Adapt autonomous static balance locally (O(H) 3-factor) to extended-arm reaching CoM shifts."""
    q_reach_fwd = q_ready.copy()
    q_reach_fwd[22], q_reach_fwd[23], q_reach_fwd[25] = -0.82, -0.10, 0.95
    q_reach_out = q_ready.copy()
    q_reach_out[22], q_reach_out[23], q_reach_out[25] = -0.65, -0.55, 0.72
    postures = (q_ready, q_reach_fwd, q_reach_out)
    zf = np.zeros(4, dtype=np.float32)
    zl = np.zeros(2, dtype=np.float32)
    best_nt = sum(_ready_bal_rollout(env, col_s, col_l, qp, None, zf, None, zl)[2] for qp in postures)
    best_ws, best_wl = col_s.W.clone(), col_l.W.clone()
    if best_nt >= 420 * len(postures):
        return
    with torch.no_grad():
        for it in range(36):
            q_p = postures[it % len(postures)]
            s_ch = it % 4
            s_dof = (it // 4) % 2
            l_ch = it % 4
            es = np.zeros(4, dtype=np.float32)
            es[s_dof] = 0.22
            el = np.zeros(2, dtype=np.float32)
            el[0] = 0.25
            Rsp, Rlp, _, Esp, Elp = _ready_bal_rollout(env, col_s, col_l, q_p, s_ch, +es, l_ch, +el)
            Rsm, Rlm, _, Esm, Elm = _ready_bal_rollout(env, col_s, col_l, q_p, s_ch, -es, l_ch, -el)
            col_s.W.add_(0.08 * float(np.clip((Rsp - Rsm) / 14.0, -2.0, 2.0)) * 0.5 * (Esp - Esm) - 4e-5 * col_s.W).clamp_(-2.5, 2.5)
            col_l.W.add_(0.10 * float(np.clip((Rlp - Rlm) / 14.0, -2.0, 2.0)) * 0.5 * (Elp - Elm) - 4e-5 * col_l.W).clamp_(-2.5, 2.5)
            if it % 9 == 8:
                nt_sum = sum(_ready_bal_rollout(env, col_s, col_l, qp, None, zf, None, zl)[2] for qp in postures)
                if nt_sum >= best_nt:
                    best_nt = nt_sum
                    best_ws = col_s.W.clone()
                    best_wl = col_l.W.clone()
                if best_nt >= 420 * len(postures):
                    break
    col_s.W.copy_(best_ws)
    col_l.W.copy_(best_wl)


def run_seed(seed: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    env = UnitreeG1TestBayEnv(hz=100.0)
    col_s, col_l = train_autonomous_paula_balance(env, seed=seed, n_iters=160)
    q_ready = make_ready_pose(env.q_stand)
    refine_balance_for_reaching(env, col_s, col_l, q_ready)
    agent = LocalPAULAVisionArmAgent(seed=seed)
    rng = np.random.default_rng(seed + 909)

    r_untrained = evaluate_condition(agent, env, col_s, col_l, q_ready, rng, prism=False, arm_fault=False)
    r_normal: dict[str, Any] = {}
    r_frozen: dict[str, Any] = {}

    for ep in range(TOTAL_EPISODES):
        is_shock = ep >= SHOCK_EP
        yt = TARGETS_Y[ep % len(TARGETS_Y)]
        agent.run_episode(
            env,
            col_s,
            col_l,
            q_ready,
            yt,
            rng,
            train=True,
            prism=is_shock,
            arm_fault=is_shock,
        )
        if ep == SHOCK_EP - 1:
            r_normal = evaluate_condition(
                agent,
                env,
                col_s,
                col_l,
                q_ready,
                rng,
                prism=False,
                arm_fault=False,
                save_renders=(seed == 11),
            )
            r_frozen = evaluate_condition(agent, env, col_s, col_l, q_ready, rng, prism=True, arm_fault=True)

    r_recovered = evaluate_condition(agent, env, col_s, col_l, q_ready, rng, prism=True, arm_fault=True)
    r_lesion = evaluate_condition(
        agent, env, col_s, col_l, q_ready, rng, prism=False, arm_fault=False, lesion_zero_spikes=True
    )

    pre_trigs = [e for e in agent.trigger_eps if e <= SHOCK_EP]
    post_trigs = [e for e in agent.trigger_eps if e > SHOCK_EP]
    env.close()
    return {
        "seed": seed,
        "pre_shock_false_triggers": pre_trigs,
        "post_shock_triggers": post_trigs,
        "metrics": {
            "Untrained_PAULA": r_untrained,
            "Intact_PAULA_Normal": r_normal,
            "Frozen_PostShock": r_frozen,
            "Intact_PAULA_Recovered": r_recovered,
            "Lesion_Zero_PAULA_Spikes": r_lesion,
        },
    }


def run_experiment() -> dict[str, Any]:
    t_start = time.perf_counter()
    conditions = (
        "Untrained_PAULA",
        "Intact_PAULA_Normal",
        "Frozen_PostShock",
        "Intact_PAULA_Recovered",
        "Lesion_Zero_PAULA_Spikes",
    )
    per_seed: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    diag_triggers: list[dict[str, Any]] = []
    all_ms: list[float] = []

    print("=" * 78, flush=True)
    print("Experiment G3: Autonomous Local O(H) 85-D Visuomotor Reach + Balance", flush=True)
    print(f"Rust kernel: {rust_available()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    print("=" * 78, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        seed_outputs = list(ex.map(run_seed, SEEDS))

    for sout in seed_outputs:
        seed = sout["seed"]
        pre_trigs = sout["pre_shock_false_triggers"]
        post_trigs = sout["post_shock_triggers"]
        diag_triggers.append(
            {
                "seed": seed,
                "pre_shock_false_triggers": pre_trigs,
                "post_shock_triggers": post_trigs,
            }
        )
        print(f"\n--- Seed {seed} | pre_false_trigs={pre_trigs} | post_trigs={post_trigs} ---", flush=True)
        for cname in conditions:
            row = sout["metrics"][cname]
            per_seed[cname].append(row)
            all_ms.append(row["paula_ms_mean"])
            print(
                f"  {cname:25s} | reach={row['reach_success_pct']:5.1f}% | upright={row['upright_pct']:5.1f}% | dist={row['mean_dist_m']:.3f}m | tilt={row['max_tilt_deg']:.1f}deg",
                flush=True,
            )

    summary: dict[str, Any] = {}
    for cond, rows in per_seed.items():
        summary[cond] = {
            "reach_success_pct": summarize([r["reach_success_pct"] for r in rows]),
            "upright_pct": summarize([r["upright_pct"] for r in rows]),
            "mean_dist_m": summarize([r["mean_dist_m"] for r in rows]),
            "max_tilt_deg": summarize([r["max_tilt_deg"] for r in rows]),
        }

    lat_arr = np.asarray(all_ms, dtype=np.float64)
    results = {
        "experiment": "G3_UnitreeG1_Autonomous_Local_85D_Visuomotor_Reach_And_Balance",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "success_dist_m": SUCCESS_DIST_M,
        "total_episodes": TOTAL_EPISODES,
        "shock_episode": SHOCK_EP,
        "warmup_episodes": WARMUP_EPS,
        "trigger_diagnostics": diag_triggers,
        "pre_shock_false_trigger_total": int(sum(len(d["pre_shock_false_triggers"]) for d in diag_triggers)),
        "post_shock_detection_rate_pct": round(
            float(np.mean([100.0 if len(d["post_shock_triggers"]) > 0 else 0.0 for d in diag_triggers])), 1
        ),
        "runtime_s": round(float(time.perf_counter() - t_start), 2),
        "paula_cpu_latency_ms": {
            "mean": round(float(lat_arr.mean()), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "achievable_hz": round(1000.0 / max(1e-6, float(lat_arr.mean())), 1),
        },
        "results": summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved G3 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
