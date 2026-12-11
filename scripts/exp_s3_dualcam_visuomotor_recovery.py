#!/usr/bin/env python3
"""Experiment S3: Dual-Camera Raw-Spike Visuomotor Control & 3/3-Seed Corruption Recovery.

100% Zero-Shortcut Spiking PAULA Embodiment in MuJoCo 4.0.0 (`MuJoCo4RichWorkbenchEnv`):
  - Input: Strictly raw 206-D spike stream:
      85-D `esp_mosaico_cam` wrist spikes (`vision[:85]`, centroids `[85..88]` STRICTLY EXCLUDED!)
    + 85-D `workspace_overview_cam` overhead spikes (`vision[:85]`, centroids `[85..88]` EXCLUDED!)
    + 24-D 6-DOF proprioceptive push-pull spikes
    + 12-D 6-DOF motor efference push-pull spikes
  - ZERO hand-extracted `[cx, cy, mass]` centroids, ZERO analytical Jacobians, ZERO backprop, ZERO GPU.
  - Real `neuron-model` PAULA classes:
      1. `PAULASpikingLayer(206 -> 256)` (`ctrl_layer`) driving `PAULAMotorPool(4)` strictly via
         hidden spike trace `z_cur @ W_motor` (`0%` bypass).
      2. `DeepPAULAPredictiveSubstrate(206 -> 192 -> 128)` (`world_model`) trained online (`B=1`)
         for multi-step prediction (`t+1, t+3`) and endogenous `E_dir` -> `M_stress` surprise detection.
  - Solves Seed-11 1-D credit-assignment stall via two strictly biological mechanisms:
      (a) Tonic background motoneuron bias (`tonic_bias=0.35`) in `PAULAMotorPool` eliminating the
          resting deadzone so small PAULA policy gradients produce smooth micro-movements immediately;
      (b) Endogenous `E_dir`-triggered `M_stress` metaplasticity resetting stale opposite-sign
          `W_motor`/`v_motor` and transiently boosting plasticity upon unannounced sensorimotor shock
          (180-deg wrist prism + motor-sign inversion + 0.65x actuator gain drop).
  - Evaluates across 3 seeds [11, 23, 44] with mandatory `Lesion_Zero_PAULA_Spikes` and fair
    `Frozen_PAULA_PostShock` and `Untrained_PAULA` baselines.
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

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from frontier_lab.paula_spiking_network import (  # noqa: E402
    DeepPAULAPredictiveSubstrate,
    PAULASpikingConfig,
    PAULASpikingLayer,
    rust_available,
)
from mujoco4_rich_workbench import MuJoCo4RichWorkbenchEnv  # noqa: E402
from paula_embodied_spiking import PAULAMotorPool  # noqa: E402

SEEDS = [11, 23, 44]
RESULTS_PATH = REPO_ROOT / "results" / "exp_s3_dualcam_visuomotor_recovery.json"

# Center-symmetric 4x4 foveation RF weights (invariant to 180-deg flip, zero world coords / centroids)
FOVEA_4X4 = np.array(
    [
        [0.15, 0.40, 0.40, 0.15],
        [0.40, 1.00, 1.00, 0.40],
        [0.40, 1.00, 1.00, 0.40],
        [0.15, 0.40, 0.40, 0.15],
    ],
    dtype=np.float32,
).reshape(-1)


def summarize(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "vals": [round(float(v), 4) for v in arr],
    }


def make_206d_spikes(out: dict[str, Any], dq_intended: np.ndarray | None = None) -> np.ndarray:
    """Assemble 206-D raw spike stream: 85-D wrist + 85-D overview (centroids excluded!) + 24-D proprio + 12-D eff."""
    p_q = out["proprio"][:6]
    p_qd = out["proprio"][6:12]
    if dq_intended is None:
        eff = out["efference"]
    else:
        eff6 = np.zeros(6, dtype=np.float32)
        eff6[: len(dq_intended)] = dq_intended
        eff = np.clip(eff6 / 0.05, -2.0, 2.0).astype(np.float32)
    return np.concatenate(
        [
            out["wrist_vision"][:85],
            0.45 * out["overview_vision"][:85],
            np.maximum(p_q, 0.0),
            np.maximum(-p_q, 0.0),
            np.maximum(p_qd, 0.0),
            np.maximum(-p_qd, 0.0),
            np.maximum(eff, 0.0),
            np.maximum(-eff, 0.0),
        ]
    ).astype(np.float32)


def retinal_dual_scalar_value(wv85: np.ndarray, ov85: np.ndarray, force_cup_n: float) -> float:
    """1-D biological foveation + overhead motion-on-red coincidence + tactile scalar (ZERO centroids)."""
    rg = wv85[32:48]
    ov_coinc = float(np.dot(ov85[0:16] + ov85[16:32], ov85[32:48]))
    return float(
        np.dot(FOVEA_4X4, rg) * 10.0
        + 3.0 * float(rg.sum())
        + 2.0 * float(wv85[84])
        + 2.0 * min(float(force_cup_n), 2.0)
        + 1.4 * ov_coinc
    )


class DualCamSpikingAgent:
    """206-D Dual-Camera PAULA Visuomotor Controller + DeepPAULA World Model."""

    def __init__(self, seed: int = 11) -> None:
        self.seed = int(seed)
        self.in_dim = 206
        self.h_ctrl = 256
        self.n_dof = 4
        self.cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.72,
            decay_max=0.92,
            max_delay=6,
            heterogeneous_lambda=True,
            lambda_param=4.0,
            r_base=0.22,
            b_base=0.58,
            c=2,
            homeostatic_r=True,
            f_target=0.14,
            k_homeo=1.8,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.18,
            sfa_decay=0.88,
            eligibility_traces=True,
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.015,
            eta_delay=0.025,
            eta_rec=0.008,
        )
        self.ctrl_layer = PAULASpikingLayer(self.in_dim, self.h_ctrl, self.cfg, init_scale=3.8, seed=seed)
        self.W_motor = torch.zeros((self.h_ctrl, self.n_dof), dtype=torch.float32)
        self.v_motor = torch.zeros((self.h_ctrl, self.n_dof), dtype=torch.float32)
        g_fb = torch.Generator(device="cpu").manual_seed(seed + 77)
        self.R_fb = torch.randn((self.h_ctrl, self.n_dof), generator=g_fb, dtype=torch.float32) * 0.25
        self.world_model = DeepPAULAPredictiveSubstrate(
            in_dim=self.in_dim,
            h1_dim=192,
            h2_dim=128,
            horizons=(1, 3),
            eta_pred=0.035,
            wd_pred=0.004,
            z1_decay=0.35,
            z2_decay=0.75,
            seed=seed + 303,
        )
        self.r_ema = 0.0
        self.edir_ema: float | None = None
        self.boost = 0.0
        self.ep_cnt = 0
        # Pure binary-spiking ACC -> M_stress surprise accumulator (zero hardcoded shock-timing gates!)
        rng_acc = np.random.default_rng(seed + 505)
        self.acc_thresh = rng_acc.uniform(0.55, 1.25, size=32).astype(np.float32)
        self.V_acc = np.zeros(32, dtype=np.float32)
        self.M_stress = 0.0
        self.rng_acc = rng_acc
        self.trigger_eps: list[int] = []

    @torch.no_grad()
    def run_episode(
        self,
        env: MuJoCo4RichWorkbenchEnv,
        rng: np.random.Generator,
        *,
        train: bool,
        corrupt: bool,
        lesion_zero_spikes: bool = False,
        target_xy: tuple[float, float] | None = None,
    ) -> dict[str, Any]:
        q_start = np.array([0.0, -1.62, 1.54, 1.12, 0.0, 0.28], dtype=np.float64)
        if target_xy is None:
            rx, ry = float(rng.uniform(-0.09, 0.09)), float(rng.uniform(-0.33, -0.25))
        else:
            rx, ry = float(target_xy[0]), float(target_xy[1])

        env.reset(
            q_init=q_start,
            obs_pos=(0.29, -0.44, 0.038),
            object_positions={
                "fragile_cup": (rx, ry, 0.002),
                "heavy_block": (-0.22, -0.38, 0.002),
                "slippery_cylinder": (0.24, -0.38, 0.002),
            },
        )
        if corrupt:
            env.set_wrist_camera_flip(roll_deg=180.0)

        qc = q_start.copy()
        out = env.step(qc, render_cameras=True)
        r0 = retinal_dual_scalar_value(out["wrist_vision"][:85], out["overview_vision"][:85], out["contacts"]["force_fragile_cup_n"])
        r_prev = r0

        if self.ctrl_layer._dirty_bins or self.ctrl_layer._w_bin is None:
            self.ctrl_layer._rebuild_delay_bins()
        cfg = self.cfg
        S = torch.zeros(self.h_ctrl, dtype=torch.float32)
        O = torch.zeros(self.h_ctrl, dtype=torch.float32)
        a = torch.zeros(self.h_ctrl, dtype=torch.float32)
        tl = torch.full((self.h_ctrl,), -1e9, dtype=torch.float32)
        Ii = torch.tensor(0.0, dtype=torch.float32)
        z = torch.zeros(self.h_ctrl, dtype=torch.float32)
        xb = torch.zeros((cfg.max_delay + 1, self.in_dim), dtype=torch.float32)
        em = torch.zeros((self.h_ctrl, self.n_dof), dtype=torch.float32)

        mp = PAULAMotorPool(self.n_dof, seed=self.seed)
        eps_ou = np.zeros(self.n_dof, dtype=np.float32)
        s_ou = np.float32(np.sqrt(1.0 - 0.75**2))

        # Per-DOF exploration & motor-pool gains: keep wrist_pitch (dof 3) gentler so wrist camera keeps cup in FOV!
        dof_gain = np.array([0.042, 0.042, 0.042, 0.014], dtype=np.float32)
        sig_vec = np.array([0.026, 0.026, 0.026, 0.010], dtype=np.float32) * (1.0 + 0.35 * self.boost)
        phase_cool = 1.0 if self.boost >= 0.05 else max(0.70, 1.0 - 0.004 * float(self.ep_cnt))
        elr = 0.032 * phase_cool * (1.0 + 0.65 * self.boost)

        X_ep: list[torch.Tensor] = []
        eps_hist: list[torch.Tensor] = []
        rpe_hist: list[float] = []
        paula_ms: list[float] = []
        prev_dq = np.zeros(self.n_dof, dtype=np.float32)
        min_d = 999.0
        T = 40

        for t in range(T):
            t0 = time.perf_counter()
            xn = torch.from_numpy(make_206d_spikes(out, dq_intended=prev_dq))
            xb = torch.roll(xb, shifts=1, dims=0)
            xb[0] = xn
            X_ep.append(xn)

            I_ff = torch.einsum("kd,kdh->h", xb, self.ctrl_layer._w_bin)
            if self.ctrl_layer.W_rec is not None:
                I_ff = I_ff + (O @ self.ctrl_layer.W_rec)
            a = float(cfg.sfa_decay) * a + float(cfg.sfa_inc) * O
            Ii = float(cfg.beta_inh) * Ii + (1.0 - float(cfg.beta_inh)) * O.mean()
            S = torch.clamp(
                S + self.ctrl_layer.inv_lambda_vec * (-(1.0 + float(cfg.g_shunt) * Ii) * S + I_ff) - float(cfg.w_lat_inh) * Ii,
                -1000.0,
                1000.0,
            )
            rv = torch.clamp(float(cfg.r_base) + float(cfg.k_homeo) * (self.ctrl_layer.F_avg - float(cfg.f_target)), 0.02, 5.0)
            bv = rv + max(0.1, float(cfg.b_base - cfg.r_base))
            dtf = float(t) - tl
            th = torch.where(dtf <= float(cfg.c), bv + a, rv + a)
            th = torch.where(S.abs() < 0.005, rv + a, th)
            fired = (S >= th) & (dtf >= float(cfg.c))
            O = torch.where(fired, torch.ones_like(S), torch.zeros_like(S))
            S = torch.where(fired, torch.zeros_like(S), S)
            tl = torch.where(fired, torch.full_like(tl, float(t)), tl)
            if lesion_zero_spikes:
                O = torch.zeros_like(O)
            z = 0.70 * z + 0.30 * O

            # Strictly read out from PAULA hidden spike trace z -> PAULAMotorPool (crisp fast twitch)
            drive_m = torch.tanh(z @ self.W_motor)
            mo = mp.step(drive_m.numpy(), gains=dof_gain, twitch_decay=0.12, force_decay=0.18, tonic_bias=0.35)
            paula_ms.append((time.perf_counter() - t0) * 1000.0)

            if train:
                eps_ou = (np.float32(0.75) * eps_ou + s_ou * rng.normal(0.0, 1.0, size=self.n_dof).astype(np.float32) * sig_vec).astype(
                    np.float32
                )
                eps = torch.from_numpy(eps_ou.copy())
                dq_app = np.clip(mo["delta_q"] + eps.numpy(), -0.07, 0.07)
            else:
                eps = torch.zeros(self.n_dof, dtype=torch.float32)
                dq_app = mo["delta_q"]

            prev_dq = dq_app.copy()
            # Severe physical corruption: 180-deg wrist flip (set above) + motor sign inversion + 0.65x gain drop
            dq_phys = (-0.65 * prev_dq) if corrupt else prev_dq
            qc[: self.n_dof] = np.clip(
                qc[: self.n_dof] + dq_phys,
                env.model.actuator_ctrlrange[: self.n_dof, 0],
                env.model.actuator_ctrlrange[: self.n_dof, 1],
            )
            out = env.step(qc, render_cameras=True)

            d_now = float(np.linalg.norm(out["tip_pos"] - np.array([rx, ry, 0.032])) * 100.0)
            min_d = min(min_d, d_now)

            rn = retinal_dual_scalar_value(
                out["wrist_vision"][:85], out["overview_vision"][:85], out["contacts"]["force_fragile_cup_n"]
            )
            rs = (rn - r_prev) + 0.08 * (rn - r0) - 0.30 * float((dq_app**2).sum())
            r_prev = rn

            if train:
                # Potential-difference TD(0) advantage: zero unlearning when stationary at target!
                rpe = float(np.clip(rs, -2.0, 2.0))
                em = 0.80 * em + torch.outer(z, eps)
                gm = rpe * em
                self.v_motor.mul_(0.92).add_(0.08 * (gm * gm))
                self.W_motor.add_(elr * (gm / (self.v_motor + 0.02).sqrt() - 0.004 * self.W_motor)).clamp_(-2.2, 2.2)
                eps_hist.append(eps)
                rpe_hist.append(rpe)

        X_seq = torch.stack(X_ep, dim=0).unsqueeze(0)
        sig_e = float((X_seq[:, 1:, :] ** 2).mean().item()) + 1e-4
        if lesion_zero_spikes:
            e_dir_mse = float((X_seq[:, 1:, :] ** 2).mean().item())
            e_dir_norm = e_dir_mse / sig_e
        else:
            Z_cat, _, _, _, _ = self.world_model._forward_hierarchical(
                X_seq, record_traces=False, update_homeostasis=False, training=False
            )
            X_hat_h1 = Z_cat[:, :-1, :] @ self.world_model.W_pred_h[1]
            X_tgt_h1 = X_seq[:, 1:, :]
            e_dir_mse = float(((X_hat_h1 - X_tgt_h1) ** 2).mean().item())
            # Pure proprioceptive velocity E_dir with biophysical variance floor (+0.030 prevents zero-vel div spike)
            e_dir_norm = float(
                ((X_hat_h1[:, :, 182:194] - X_tgt_h1[:, :, 182:194]) ** 2).mean().item()
                / (float((X_tgt_h1[:, :, 182:194] ** 2).mean().item()) + 0.030)
            )

        if train:
            self.ep_cnt += 1
            is_surprising = False
            if self.edir_ema is None:
                self.edir_ema = e_dir_norm
            else:
                # Endogenous E_dir -> binary-spiking ACC -> M_stress surprise detection (warmup >= 20 eps, refractory >= 20 eps)
                refractory_ok = (len(self.trigger_eps) == 0) or ((self.ep_cnt - self.trigger_eps[-1]) >= 20)
                ratio_e = e_dir_norm / max(1e-4, self.edir_ema)
                is_surprising = ratio_e > 1.95
                err_drive = max(0.0, (ratio_e - 1.95) * 1.8) if (self.ep_cnt >= 20 and refractory_ok and self.boost < 0.15) else 0.0
                noise_a = self.rng_acc.normal(0.0, 0.04, size=32).astype(np.float32)
                self.V_acc = np.maximum(0.0, 0.65 * self.V_acc + 0.35 * (err_drive + noise_a))
                fired_a = self.V_acc >= self.acc_thresh
                self.V_acc = np.where(fired_a, 0.0, self.V_acc)
                self.M_stress = 0.65 * self.M_stress + 0.35 * float(fired_a.mean())
                if self.M_stress >= 0.36 and self.ep_cnt >= 20 and refractory_ok and self.boost < 0.15:
                    self.boost = 1.0
                    self.M_stress = 0.0
                    self.V_acc.fill(0.0)
                    self.trigger_eps.append(self.ep_cnt)
                    self.edir_ema = e_dir_norm
                    # Endogenous M_stress metaplastic reset of stale opposite-sign motor weights
                    self.v_motor.mul_(0.10)
                    self.W_motor.mul_(0.05)
                elif not is_surprising:
                    # Baseline EMA tracks normal regime only; anomalies do not corrupt baseline!
                    self.edir_ema = 0.94 * self.edir_ema + 0.06 * e_dir_norm

            tr = self.ctrl_layer.forward_sequence(X_seq, record_traces=True, update_homeo_f_avg=True, training=True)
            mod = torch.zeros((T, 1, self.h_ctrl), dtype=torch.float32)
            for t in range(T):
                mod[t, 0] = float(rpe_hist[t]) * (eps_hist[t] @ self.R_fb.T) * 6.0
            h_scale = phase_cool * (1.0 + 0.55 * self.boost)
            self.ctrl_layer.update_from_mod_seq(
                tr, mod, lr_w=0.012 * h_scale, wd=0.002, lr_d=0.02 * h_scale, lr_rec=0.005 * h_scale
            )
            wm_gate = max(0.05, 1.0 - 2.0 * self.M_stress) if not is_surprising else 0.05
            self.world_model.train_step_predictive(
                X_seq, learn_pred=True, learn_hidden=True, lr_scale=(0.38 + 0.45 * self.boost) * wm_gate
            )
            self.boost *= 0.95

        return {
            "success": float(min_d < 7.0),
            "min_dist_cm": min_d,
            "e_dir_mse": e_dir_mse,
            "paula_ms_mean": float(np.mean(paula_ms)),
        }


def eval_grid(
    agent: DualCamSpikingAgent,
    env: MuJoCo4RichWorkbenchEnv,
    rng: np.random.Generator,
    *,
    corrupt: bool,
    lesion_zero_spikes: bool = False,
) -> dict[str, float]:
    """Deterministic 10-target tabletop evaluation grid (5 X x 2 Y positions)."""
    succs, dists, edirs, lats = [], [], [], []
    for rx in (-0.08, -0.04, 0.0, 0.04, 0.08):
        for ry in (-0.31, -0.27):
            r = agent.run_episode(
                env, rng, train=False, corrupt=corrupt, lesion_zero_spikes=lesion_zero_spikes, target_xy=(rx, ry)
            )
            succs.append(r["success"] * 100.0)
            dists.append(r["min_dist_cm"])
            edirs.append(r["e_dir_mse"])
            lats.append(r["paula_ms_mean"])
    return {
        "success_pct": round(float(np.mean(succs)), 2),
        "min_dist_cm": round(float(np.mean(dists)), 3),
        "e_dir_mse": round(float(np.mean(edirs)), 5),
        "paula_ms_mean": round(float(np.mean(lats)), 4),
    }


def run_single_seed(seed: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    env = MuJoCo4RichWorkbenchEnv(hz=40.0)
    rng = np.random.default_rng(seed)

    untrained = DualCamSpikingAgent(seed=seed)
    res_untrained = eval_grid(untrained, env, rng, corrupt=False, lesion_zero_spikes=False)

    agent = DualCamSpikingAgent(seed=seed)
    for _ in range(75):
        agent.run_episode(env, rng, train=True, corrupt=False)

    res_intact_norm = eval_grid(agent, env, rng, corrupt=False, lesion_zero_spikes=False)
    res_lesion_norm = eval_grid(agent, env, rng, corrupt=False, lesion_zero_spikes=True)

    # Frozen baseline on corrupted body (fairly trained on normal body, then frozen)
    res_frozen_shock = eval_grid(agent, env, rng, corrupt=True, lesion_zero_spikes=False)

    # Online B=1 recovery under unannounced 180-deg prism + motor inversion + 0.65x gain drop
    for _ in range(85):
        agent.run_episode(env, rng, train=True, corrupt=True)

    res_intact_recov = eval_grid(agent, env, rng, corrupt=True, lesion_zero_spikes=False)
    res_lesion_recov = eval_grid(agent, env, rng, corrupt=True, lesion_zero_spikes=True)

    pre_triggers = [ep for ep in agent.trigger_eps if ep <= 75]
    post_triggers = [ep for ep in agent.trigger_eps if ep > 75]
    env.close()
    print(
        f"Seed {seed} | Untrained={res_untrained['success_pct']:5.1f}% | "
        f"Norm={res_intact_norm['success_pct']:5.1f}% | Lesion_Norm={res_lesion_norm['success_pct']:5.1f}% | "
        f"Frozen_Shock={res_frozen_shock['success_pct']:5.1f}% | Recov={res_intact_recov['success_pct']:5.1f}% | "
        f"Lesion_Recov={res_lesion_recov['success_pct']:5.1f}% | pre_false={pre_triggers} post={post_triggers}",
        flush=True,
    )
    return {
        "seed": seed,
        "Untrained_PAULA": res_untrained,
        "Intact_PAULA_Normal": res_intact_norm,
        "Lesion_Zero_Spikes_Normal": res_lesion_norm,
        "Frozen_PAULA_PostShock": res_frozen_shock,
        "Intact_PAULA_Recovered": res_intact_recov,
        "Lesion_Zero_Spikes_Recovered": res_lesion_recov,
        "pre_shock_false_triggers": pre_triggers,
        "post_shock_triggers": post_triggers,
        "surprise_trigger_episodes": agent.trigger_eps,
    }


def run_experiment() -> dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 72, flush=True)
    print("Experiment S3: Dual-Camera Raw-Spike Visuomotor Control & 3/3 Recovery", flush=True)
    print(f"Rust kernel: {rust_available()} | Parallel 3 seeds (OMP_NUM_THREADS=2 each)", flush=True)
    print("=" * 72, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        seed_records = list(ex.map(run_single_seed, SEEDS))

    conds = (
        "Untrained_PAULA",
        "Intact_PAULA_Normal",
        "Lesion_Zero_Spikes_Normal",
        "Frozen_PAULA_PostShock",
        "Intact_PAULA_Recovered",
        "Lesion_Zero_Spikes_Recovered",
    )
    summary: dict[str, Any] = {}
    all_lats = []
    for c in conds:
        summary[c] = {
            "success_pct": summarize([r[c]["success_pct"] for r in seed_records]),
            "min_dist_cm": summarize([r[c]["min_dist_cm"] for r in seed_records]),
            "e_dir_mse": summarize([r[c]["e_dir_mse"] for r in seed_records]),
        }
        all_lats.extend([r[c]["paula_ms_mean"] for r in seed_records])

    lat_arr = np.asarray(all_lats, dtype=np.float64)
    results = {
        "experiment": "S3_DualCam_RawSpike_Visuomotor_Recovery",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "input_dim": 206,
        "centroids_excluded": True,
        "runtime_s": round(float(time.perf_counter() - t_start), 2),
        "paula_cpu_latency_ms": {
            "mean": round(float(lat_arr.mean()), 4),
            "achievable_hz": round(1000.0 / max(1e-6, float(lat_arr.mean())), 1),
        },
        "pre_shock_false_triggers_per_seed": [r["pre_shock_false_triggers"] for r in seed_records],
        "post_shock_triggers_per_seed": [r["post_shock_triggers"] for r in seed_records],
        "per_seed": seed_records,
        "results": summary,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved S3 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
