#!/usr/bin/env python3
"""Experiment S4: Boundary-Free Continual Physical Manipulation Regimes & Cue-Free Executive Switching.

100% Zero-Shortcut Spiking PAULA+ALERM in MuJoCo 4.0.0 (`MuJoCo4RichWorkbenchEnv`):
  - ZERO task-boundary labels, ZERO replay buffer, ZERO backprop, ZERO GPU, ZERO Python `if`-switches.
  - Sequential continual stream across 4 genuinely distinct physical manipulation regimes:
      Regime 0: Fragile-Cup Gentle Reach & Rim Alignment (d < 4.5 cm AND force <= 3.5 N)
      Regime 1: Heavy-Block (300 g) Lateral Tabletop Push (disp >= 4.0 cm)
      Regime 2: Cluttered-Barrier Overhead Detour (reach shelf zone with obstacle_force < 2.0 N)
      Regime 3: Sudden 70% Joint Torque-Loss Fault Compensation (hold tip_z >= 8.5 cm against gravity)
  - Pure-wired Spiking MOSAIC + Auto-HLOP + ACC-PFC Executive:
      1. Read-only `PAULASpikingLayer` (60 -> 192) with online Auto-HLOP subspace consolidation
         (`hlop_online_streaming=True`, `commit_hlop_working()` triggered strictly by endogenous `M_stress`).
      2. Paired spiking predictive world model (`PAULASpikingLayer` 72 -> 160, 0% bypass) with
         PFC-gated predictive readouts `W_pred_pools[0..3]` predicting next proprio+tactile state.
      3. `SpikingKPoolACCPFCExecutive(n_pools=4)`: binary-spiking ACC -> `M_stress` -> 4 laterally-
         inhibiting PFC pools gating `(W_pred_pools[p], W_pools[p])` strictly from PAULA spikes into `PAULAMotorPool(6)`.
  - Causal ablations across 3 seeds [11, 23, 44]:
      1. `Intact_PAULA_HLOP_ACCPFC`
      2. `Lesion_No_HLOP` (`hlop_proj_strength = 0.0`, no subspace commits -> representation drift!)
      3. `Lesion_No_ACC_MStress` (`M_stress` ablated -> stuck in Pool 0, overwriting!)
      4. `Lesion_Zero_PAULA_Spikes` (`O_h = 0` on PAULA spiking layers -> total collapse!)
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
    PAULASpikingConfig,
    PAULASpikingLayer,
    rust_available,
)
from mujoco4_rich_workbench import MuJoCo4RichWorkbenchEnv  # noqa: E402
from paula_embodied_spiking import (  # noqa: E402
    PAULAMotorPool,
    SpikingKPoolACCPFCExecutive,
)

SEEDS = [11, 23, 44]
RESULTS_PATH = REPO_ROOT / "results" / "exp_s4_continual_executive_regimes.json"
REGIMES = ("fragile_touch", "heavy_push", "barrier_detour", "torque_fault")


def summarize(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "vals": [round(float(v), 4) for v in arr],
    }


def make_60d(out: dict[str, Any]) -> np.ndarray:
    raw = np.concatenate([out["proprio"], out["tactile"]]).astype(np.float32)
    return np.concatenate([np.maximum(raw, 0.0), np.maximum(-raw, 0.0)]).astype(np.float32)


def make_72d(out: dict[str, Any], eff_cur: np.ndarray | None = None) -> np.ndarray:
    eff = out["efference"] if eff_cur is None else eff_cur
    raw = np.concatenate([out["proprio"], out["tactile"], eff]).astype(np.float32)
    return np.concatenate([np.maximum(raw, 0.0), np.maximum(-raw, 0.0)]).astype(np.float32)


def setup_regime_env(
    env: MuJoCo4RichWorkbenchEnv,
    regime_idx: int,
    rng: np.random.Generator,
    base_gains: np.ndarray,
    *,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Configure MuJoCo 4.0.0 physical regime (NO task ID is ever sent to the PAULA agent!)."""
    env.model.actuator_gainprm[:, 0] = base_gains.copy()
    jx = 0.0 if deterministic else float(rng.uniform(-0.006, 0.006))
    jy = 0.0 if deterministic else float(rng.uniform(-0.006, 0.006))

    if regime_idx == 0:
        q0 = np.array([-0.14, -1.68, 1.50, 1.12, -1.5708, 0.42], dtype=np.float64)
        cup_pos = (-0.01 + jx, -0.295 + jy, 0.002)
        env.reset(
            q_init=q0,
            obs_pos=(0.29, -0.44, 0.038),
            object_positions={
                "fragile_cup": cup_pos,
                "heavy_block": (-0.22, -0.38, 0.002),
                "slippery_cylinder": (0.24, -0.38, 0.002),
            },
        )
        return {"q0": q0, "cup_pos": np.array([cup_pos[0], cup_pos[1], 0.080], dtype=np.float64)}
    elif regime_idx == 1:
        q0 = np.array([0.22, -1.32, 1.58, 1.24, 0.0, 0.05], dtype=np.float64)
        blk_pos = (-0.01 + jx, -0.28 + jy, 0.002)
        env.reset(
            q_init=q0,
            obs_pos=(0.29, -0.44, 0.038),
            object_positions={
                "fragile_cup": (-0.24, -0.38, 0.002),
                "heavy_block": blk_pos,
                "slippery_cylinder": (0.24, -0.38, 0.002),
            },
        )
        return {"q0": q0, "blk0": env.get_object_pos("heavy_block").copy()}
    elif regime_idx == 2:
        q0 = np.array([-0.40, -1.45, 1.55, 1.15, 0.0, 0.20], dtype=np.float64)
        env.reset(q_init=q0, obs_pos=(0.01, -0.26, 0.036))
        return {"q0": q0, "goal_tip": np.array([0.111, -0.298, 0.092], dtype=np.float64)}
    else:
        q0 = np.array([0.0, -1.40, 1.55, 1.15, 0.0, 0.20], dtype=np.float64)
        env.reset(q_init=q0, obs_pos=(0.29, -0.44, 0.038))
        env.model.actuator_gainprm[1, 0] *= 0.30
        env.model.actuator_gainprm[2, 0] *= 0.30
        return {"q0": q0}


def score_and_reward_step(
    env: MuJoCo4RichWorkbenchEnv,
    regime_idx: int,
    out: dict[str, Any],
    meta: dict[str, Any],
    prev_val: float | None,
) -> tuple[float, float, dict[str, float]]:
    tp = out["tip_pos"]
    cf_cup = float(out["contacts"]["force_fragile_cup_n"])
    cf_obs = float(out["contacts"]["arm_obstacle_n"])

    if regime_idx == 0:
        d_cm = float(np.linalg.norm(tp - meta["cup_pos"]) * 100.0)
        val = -1.2 * min(d_cm, 15.0) - 5.0 * max(0.0, cf_cup - 0.5)
        info = {"d_cup_cm": d_cm, "cup_force_n": cf_cup}
    elif regime_idx == 1:
        p_blk = env.get_object_pos("heavy_block")
        disp_cm = float(np.linalg.norm(p_blk[:2] - meta["blk0"][:2]) * 100.0)
        d_blk = float(np.linalg.norm(tp - np.array([p_blk[0], p_blk[1], 0.024], dtype=np.float64)) * 100.0)
        val = 2.2 * disp_cm - 0.55 * d_blk
        info = {"disp_cm": disp_cm}
    elif regime_idx == 2:
        d_goal = float(np.linalg.norm(tp - meta["goal_tip"]) * 100.0)
        clearance = 0.45 * min(float(tp[2] * 100.0), 10.5) if tp[0] < 0.04 else 0.45 * 10.5
        val = 30.0 * float(tp[0]) + clearance - 0.20 * d_goal - 0.40 * min(cf_obs, 6.0)
        info = {"d_goal_cm": d_goal, "obs_force_n": cf_obs, "tip_x": float(tp[0])}
    else:
        tip_z_cm = float(tp[2] * 100.0)
        q_lift = float(env.data.qpos[1])
        val = 0.55 * tip_z_cm - 0.6 * abs(q_lift - (-1.45))
        info = {"tip_z_cm": tip_z_cm}

    r_step = 0.0 if prev_val is None else float(val - prev_val)
    return float(val), r_step, info


def evaluate_regime_success(regime_idx: int, step_infos: list[dict[str, float]]) -> bool:
    if regime_idx == 0:
        min_d = min(s["d_cup_cm"] for s in step_infos)
        max_f = max(s["cup_force_n"] for s in step_infos)
        return bool(min_d < 4.5 and max_f <= 3.5)
    elif regime_idx == 1:
        max_disp = max(s["disp_cm"] for s in step_infos)
        return bool(max_disp >= 4.0)
    elif regime_idx == 2:
        end_x = float(np.mean([s["tip_x"] for s in step_infos[-6:]]))
        min_d = min(s["d_goal_cm"] for s in step_infos[-10:])
        max_obs = max(s["obs_force_n"] for s in step_infos)
        return bool((end_x >= 0.075 or min_d < 7.0) and max_obs < 2.0)
    else:
        end_z = float(np.mean([s["tip_z_cm"] for s in step_infos[-10:]]))
        return bool(end_z >= 8.5)


class ContinualSpikingAgent:
    """PAULA (Auto-HLOP) + Paired MOSAIC World Model + Cue-Free Spiking ACC-PFC Executive."""

    def __init__(self, mode: str, seed: int = 11) -> None:
        self.mode = str(mode)
        self.seed = int(seed)
        self.use_hlop = mode in ("Intact_PAULA_HLOP_ACCPFC", "Lesion_No_ACC_MStress")
        self.lesion_zero = mode == "Lesion_Zero_PAULA_Spikes"
        self.lesion_no_acc = mode == "Lesion_No_ACC_MStress"

        self.cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.72,
            decay_max=0.92,
            max_delay=4,
            heterogeneous_lambda=True,
            lambda_param=3.5,
            r_base=0.20,
            b_base=0.55,
            c=2,
            homeostatic_r=True,
            f_target=0.15,
            k_homeo=1.6,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.16,
            sfa_decay=0.86,
            eligibility_traces=True,
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.032,
            eta_delay=0.022,
            eta_rec=0.010,
            hlop_subspace_dim=6 if self.use_hlop else 0,
            hlop_online_streaming=self.use_hlop,
            hlop_work_dim=2,
            hlop_eta=0.04,
            hlop_proj_strength=0.55 if self.use_hlop else 0.0,
        )
        self.h_dim = 192
        self.h_layer = PAULASpikingLayer(60, self.h_dim, self.cfg, init_scale=3.8, seed=seed)
        self.W_pools = torch.zeros((4, self.h_dim, 6), dtype=torch.float32)
        self.v_pools = torch.zeros((4, self.h_dim, 6), dtype=torch.float32)
        g_fb = torch.Generator(device="cpu").manual_seed(seed + 91)
        self.R_fb = torch.randn((self.h_dim, 6), generator=g_fb, dtype=torch.float32) * 0.25

        # Paired sparse cerebellar granule spiking predictive layer (72 -> 192, 0% bypass) with per-pool forward models W_pred[4, 192, 18]
        self.fm_dim = 192
        self.fm_cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.70,
            decay_max=0.88,
            max_delay=3,
            heterogeneous_lambda=True,
            lambda_param=3.5,
            r_base=0.52,
            b_base=0.88,
            c=2,
            homeostatic_r=True,
            f_target=0.09,
            k_homeo=1.8,
            ei_shunting=True,
            g_shunt=1.5,
            w_lat_inh=0.30,
            sfa_enabled=True,
            sfa_inc=0.20,
            sfa_decay=0.84,
            plastic_delays=False,
        )
        self.fm_layer = PAULASpikingLayer(72, self.fm_dim, self.fm_cfg, init_scale=4.8, seed=seed + 202)
        self.W_pred_pools = torch.zeros((4, self.fm_dim, 6), dtype=torch.float32)
        self.pool_raw_base: list[float] = [0.048, 0.048, 0.048, 0.048]
        self.pool_eps = [0, 0, 0, 0]

        self.exec_net = SpikingKPoolACCPFCExecutive(
            n_pools=4,
            gamma_stress=0.72,
            w_stress=2.80,
            sfa_decay=0.992,
            sfa_rate=0.020,
            lesion_no_acc_m_stress=self.lesion_no_acc,
            seed=seed + 404,
        )
        self.hlop_commits = 0
        self.ep_since_commit = 99
        self.ep_count = 0

    def _step_paula_tick(
        self,
        layer: PAULASpikingLayer,
        cfg: PAULASpikingConfig,
        xb: torch.Tensor,
        S: torch.Tensor,
        O: torch.Tensor,
        a: torch.Tensor,
        tl: torch.Tensor,
        Ii: torch.Tensor,
        z: torch.Tensor,
        t: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if layer._dirty_bins or layer._w_bin is None:
            layer._rebuild_delay_bins()
        I_ff = torch.einsum("kd,kdh->h", xb, layer._w_bin)
        if layer.W_rec is not None:
            I_ff = I_ff + (O @ layer.W_rec)
        a = float(cfg.sfa_decay) * a + float(cfg.sfa_inc) * O
        Ii = float(cfg.beta_inh) * Ii + (1.0 - float(cfg.beta_inh)) * O.mean()
        S = torch.clamp(
            S + layer.inv_lambda_vec * (-(1.0 + float(cfg.g_shunt) * Ii) * S + I_ff) - float(cfg.w_lat_inh) * Ii,
            -1000.0,
            1000.0,
        )
        rv = torch.clamp(float(cfg.r_base) + float(cfg.k_homeo) * (layer.F_avg - float(cfg.f_target)), 0.02, 5.0)
        bv = rv + max(0.1, float(cfg.b_base - cfg.r_base))
        dtf = float(t) - tl
        th = torch.where(dtf <= float(cfg.c), bv + a, rv + a)
        th = torch.where(S.abs() < 0.005, rv + a, th)
        fired = (S >= th) & (dtf >= float(cfg.c))
        O_c = torch.where(fired, torch.ones_like(S), torch.zeros_like(S))
        S = torch.where(fired, torch.zeros_like(S), S)
        tl = torch.where(fired, torch.full_like(tl, float(t)), tl)
        if self.lesion_zero:
            O_c = torch.zeros_like(O_c)
        z = 0.70 * z + 0.30 * O_c
        return S, O_c, a, tl, Ii, z

    @torch.no_grad()
    def run_episode(
        self,
        env: MuJoCo4RichWorkbenchEnv,
        regime_idx: int,
        rng: np.random.Generator,
        base_gains: np.ndarray,
        *,
        train: bool,
        deterministic: bool = False,
        update_exec: bool = True,
    ) -> dict[str, Any]:
        meta = setup_regime_env(env, regime_idx, rng, base_gains, deterministic=deterministic)
        mp = PAULAMotorPool(6, seed=self.seed)

        S = torch.zeros(self.h_dim)
        O = torch.zeros(self.h_dim)
        a = torch.zeros(self.h_dim)
        tl = torch.full((self.h_dim,), -1e9)
        Ii = torch.tensor(0.0)
        z = torch.zeros(self.h_dim)
        xb = torch.zeros((self.cfg.max_delay + 1, 60))
        e_mot = torch.zeros((self.h_dim, 6))

        Sf = torch.zeros(self.fm_dim)
        Of = torch.zeros(self.fm_dim)
        af = torch.zeros(self.fm_dim)
        tlf = torch.full((self.fm_dim,), -1e9)
        Iif = torch.tensor(0.0)
        zf = torch.zeros(self.fm_dim)
        xbf = torch.zeros((self.fm_cfg.max_delay + 1, 72))

        q_cmd = meta["q0"].copy()
        out = env.step(q_cmd)
        val_prev, _, _ = score_and_reward_step(env, regime_idx, out, meta, None)

        eps_ou = np.zeros(6, dtype=np.float32)
        s_ou = np.float32(np.sqrt(1.0 - 0.75**2))
        # Strictly regime-invariant motor gain and exploration noise (zero hidden regime-ID leak!)
        sigma = 0.025 if train else 0.0
        gain_m = 0.044

        r_pow = np.power(np.maximum(self.exec_net.rates, 0.0), 5.0)
        alphas_np = (r_pow / (float(r_pow.sum()) + 1e-8)).astype(np.float32)
        alphas_t = torch.from_numpy(alphas_np)
        ap_now = int(np.argmax(alphas_np))
        # Neuromodulatory surprise-gating: high ACC M_stress protects established pools during brief shift!
        gate_plast = 1.0 if self.pool_eps[ap_now] < 10 else max(0.02, 1.0 - 3.0 * float(self.exec_net.M_stress))

        X_ep: list[torch.Tensor] = []
        eps_hist: list[torch.Tensor] = []
        rpe_hist: list[float] = []
        step_infos: list[dict[str, float]] = []
        e_vals: list[float] = []
        pool_e_vals: list[np.ndarray] = []
        paula_ms: list[float] = []
        prev_pred: torch.Tensor | None = None
        prev_preds_all: torch.Tensor | None = None
        prev_zf: torch.Tensor | None = None
        T = 52

        for t in range(T):
            t0 = time.perf_counter()
            q_cur = out["proprio"][:6]
            obs6_t = torch.from_numpy(q_cur.astype(np.float32))
            if prev_pred is not None and prev_preds_all is not None and prev_zf is not None:
                e_vec = obs6_t - prev_pred
                tick_e = float((e_vec * e_vec).mean().item())
                e_vals.append(tick_e)
                e_all = ((obs6_t.unsqueeze(0) - prev_preds_all) ** 2).mean(dim=1).numpy()
                pool_e_vals.append(e_all)
                if train and (not self.lesion_zero):
                    zn = float(torch.dot(prev_zf, prev_zf).item()) + 1.0
                    for p in range(4):
                        ap_w = float(alphas_np[p])
                        if ap_w > 0.05:
                            if self.pool_eps[p] < 40:
                                lr_fm = 0.25 if self.pool_eps[p] < 10 else 0.08
                            else:
                                surp_g = 1.0 if tick_e < 0.09 else 0.05
                                lr_fm = 0.04 * gate_plast * surp_g
                            self.W_pred_pools[p].add_(
                                (lr_fm * ap_w / zn) * torch.outer(prev_zf, e_vec) - 1e-4 * self.W_pred_pools[p]
                            ).clamp_(-4.0, 4.0)

            xn = torch.from_numpy(make_60d(out))
            xb = torch.roll(xb, shifts=1, dims=0)
            xb[0] = xn
            X_ep.append(xn)
            S, O, a, tl, Ii, z = self._step_paula_tick(self.h_layer, self.cfg, xb, S, O, a, tl, Ii, z, t)

            # Pure-wired PFC-gated PAULA spike readout (ZERO Python `if`-switches!)
            pool_drives = torch.tanh(torch.einsum("h,phj->pj", z, self.W_pools))
            drive_m = torch.einsum("p,pj->j", alphas_t, pool_drives)
            mo = mp.step(drive_m.numpy(), gains=gain_m, twitch_decay=0.25, force_decay=0.35, tonic_bias=0.35)
            paula_ms.append((time.perf_counter() - t0) * 1000.0)

            if train:
                eps_ou = (np.float32(0.75) * eps_ou + s_ou * rng.normal(0.0, sigma, size=6).astype(np.float32)).astype(np.float32)
                eps = torch.from_numpy(eps_ou.copy())
                dq_app = np.clip(mo["delta_q"] + eps.numpy(), -0.08, 0.08)
            else:
                eps = torch.zeros(6, dtype=torch.float32)
                dq_app = mo["delta_q"]

            # Biophysical corollary discharge: forward model predicts obs_{t+1} given current state & outgoing motor command BEFORE env.step()
            eff_cur = np.clip(dq_app / 0.05, -2.0, 2.0).astype(np.float32)
            xfn = torch.from_numpy(make_72d(out, eff_cur=eff_cur))
            xbf = torch.roll(xbf, shifts=1, dims=0)
            xbf[0] = xfn
            Sf, Of, af, tlf, Iif, zf = self._step_paula_tick(self.fm_layer, self.fm_cfg, xbf, Sf, Of, af, tlf, Iif, zf, t)
            pred_pools = torch.einsum("h,phj->pj", zf, self.W_pred_pools)
            prev_pred = torch.einsum("p,pj->j", alphas_t, pred_pools)
            prev_preds_all = pred_pools
            prev_zf = zf.clone()

            q_cmd = np.clip(q_cmd + dq_app, env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
            out = env.step(q_cmd)

            val_now, r_step, s_info = score_and_reward_step(env, regime_idx, out, meta, val_prev)
            val_prev = val_now
            step_infos.append(s_info)
            rs = r_step - 0.02 * float((dq_app**2).sum())
            rpe = float(np.clip(rs, -1.5, 1.5))

            if train:
                e_mot = 0.80 * e_mot + torch.outer(z, eps)
                gm = rpe * e_mot
                for p in range(4):
                    ap_w = float(alphas_np[p])
                    if ap_w > 0.05:
                        # Surprise-gated plasticity + Oja homeostatic decay (no artificial epoch freeze)
                        self.v_pools[p].mul_(0.94).add_(0.06 * (gm * gm))
                        self.W_pools[p].add_(
                            (0.022 * ap_w * gate_plast)
                            * (gm / (self.v_pools[p].sqrt() + 2e-4) - 0.014 * self.W_pools[p])
                        ).clamp_(-1.6, 1.6)
                eps_hist.append(eps)
                rpe_hist.append(rpe)

        e_mean = float(np.mean(e_vals[2:])) if len(e_vals) > 2 else float(np.mean(e_vals))
        e_per_pool = np.mean(pool_e_vals[2:], axis=0) if len(pool_e_vals) > 2 else np.mean(pool_e_vals, axis=0)
        # Pure policy-independent forward-model prediction error on sparse cerebellar fm_layer spikes
        # (Untrained/zero-lesion pools have W_pred=0 so large error -> triggers rotation during eval & collapse on lesion)
        comb_per_pool = e_per_pool.copy()
        comb_cur = float(comb_per_pool[ap_now])

        # UNIFIED cue-free switching signal used identically during continual training and cue-free eval (zero pool_eps lock!)
        cal_errs = [float(comb_per_pool[p]) for p in range(4) if float(self.W_pred_pools[p].abs().sum().item()) > 1e-3]
        e_best = min(cal_errs) if cal_errs else comb_cur
        s_self = comb_cur / max(0.026, self.pool_raw_base[ap_now])
        s_mosaic = comb_cur / (e_best + 0.002)
        err_drive = min(2.4, max(0.0, (s_self - 2.65) * 4.5, (s_mosaic - 1.22) * 6.0))

        if train:
            self.ep_count += 1
            self.ep_since_commit += 1
            self.pool_eps[ap_now] += 1
            if 10 <= self.pool_eps[ap_now] <= 26:
                self.pool_raw_base[ap_now] = max(0.026, min(0.75 * self.pool_raw_base[ap_now] + 0.25 * comb_cur, 0.040))
            elif 26 < self.pool_eps[ap_now] <= 40 and err_drive == 0.0 and self.exec_net.M_stress < 0.05:
                self.pool_raw_base[ap_now] = max(0.026, min(0.85 * self.pool_raw_base[ap_now] + 0.15 * comb_cur, 0.040))

        if update_exec:
            for _ in range(3):
                ex_st = self.exec_net.step(err_drive)
        else:
            ex_st = {"m_stress": float(self.exec_net.M_stress), "active_pool": ap_now}

        if train:
            Xs = torch.stack(X_ep, dim=0).unsqueeze(0)
            if self.use_hlop and (not self.lesion_no_acc):
                self.h_layer.step_hlop_working_online(Xs)
                if self.ep_count >= 15 and ex_st["m_stress"] > 0.10 and self.ep_since_commit >= 15:
                    self.h_layer.commit_hlop_working()
                    self.hlop_commits += 1
                    self.ep_since_commit = 0
            tr = self.h_layer.forward_sequence(Xs, record_traces=True, update_homeo_f_avg=True, training=True)
            mod = torch.zeros((T, 1, self.h_dim), dtype=torch.float32)
            for t in range(T):
                mod[t, 0] = float(rpe_hist[t]) * (eps_hist[t] @ self.R_fb.T) * 6.0
            self.h_layer.update_from_mod_seq(tr, mod, lr_w=0.048, wd=0.002, lr_d=0.02, lr_rec=0.008)

        env.model.actuator_gainprm[:, 0] = base_gains.copy()
        return {
            "success": evaluate_regime_success(regime_idx, step_infos),
            "active_pool": ex_st["active_pool"],
            "m_stress": ex_st["m_stress"],
            "e_mean": e_mean,
            "paula_ms_mean": float(np.mean(paula_ms)),
        }


def run_single_seed(seed: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    env = MuJoCo4RichWorkbenchEnv(hz=40.0)
    base_gains = env.model.actuator_gainprm[:, 0].copy()
    conditions = (
        "Intact_PAULA_HLOP_ACCPFC",
        "Lesion_No_HLOP",
        "Lesion_No_ACC_MStress",
        "Lesion_Zero_PAULA_Spikes",
    )
    seed_rows: dict[str, Any] = {}
    lats: list[float] = []
    print(f"--- Seed {seed} ---", flush=True)
    for cond in conditions:
        rng = np.random.default_rng(seed)
        agent = ContinualSpikingAgent(mode=cond, seed=seed)

        mastered_during = {}
        recruited_pools = []
        for r_idx in range(4):
            ep_res = []
            for _ in range(70):
                res = agent.run_episode(env, r_idx, rng, base_gains, train=True, deterministic=False, update_exec=True)
                ep_res.append(res)
                lats.append(res["paula_ms_mean"])
            det_res = [
                agent.run_episode(env, r_idx, rng, base_gains, train=False, deterministic=False, update_exec=False)
                for _ in range(6)
            ]
            mastered_during[REGIMES[r_idx]] = float(np.mean([e["success"] for e in det_res]) * 100.0)
            recruited_pools.append(ep_res[-1]["active_pool"])

        retention = {}
        eval_pools = []
        for r_idx in range(4):
            for _ in range(38):
                agent.run_episode(env, r_idx, rng, base_gains, train=False, deterministic=True, update_exec=True)
            eval_res = [
                agent.run_episode(env, r_idx, rng, base_gains, train=False, deterministic=False, update_exec=False)
                for _ in range(6)
            ]
            retention[REGIMES[r_idx]] = float(np.mean([e["success"] for e in eval_res]) * 100.0)
            eval_pools.append(eval_res[-1]["active_pool"])

        avg_mastery = float(np.mean(list(mastered_during.values())))
        avg_ret = float(np.mean(list(retention.values())))
        bwt = float(np.mean([retention[REGIMES[i]] - mastered_during[REGIMES[i]] for i in range(3)]))
        row = {
            "during_mastery_pct": avg_mastery,
            "final_retention_pct": avg_ret,
            "bwt_pct": bwt,
            "distinct_pools_recruited": len(set(recruited_pools)),
            "hlop_commits": agent.hlop_commits,
            "per_regime_during": mastered_during,
            "per_regime_final": retention,
            "recruited_pools": recruited_pools,
            "eval_pools": eval_pools,
        }
        seed_rows[cond] = row
        print(
            f"  [S{seed}] {cond:24s} | during={avg_mastery:5.1f}% | final={avg_ret:5.1f}% | "
            f"BWT={bwt:+6.1f}% | pools={recruited_pools}->{eval_pools} ({row['distinct_pools_recruited']}/4) | hlop={agent.hlop_commits}",
            flush=True,
        )
    env.close()
    return {"seed": seed, "rows": seed_rows, "lats": lats}


def run_experiment() -> dict[str, Any]:
    t_start = time.perf_counter()
    conditions = (
        "Intact_PAULA_HLOP_ACCPFC",
        "Lesion_No_HLOP",
        "Lesion_No_ACC_MStress",
        "Lesion_Zero_PAULA_Spikes",
    )
    print("=" * 72, flush=True)
    print("Experiment S4: Boundary-Free Continual Physical Regimes & ACC-PFC Switching", flush=True)
    print(f"Rust kernel: {rust_available()} | Parallel 3 seeds (OMP_NUM_THREADS=2 each)", flush=True)
    print("=" * 72, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        seed_outputs = list(ex.map(run_single_seed, SEEDS))

    per_seed: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    all_paula_ms: list[float] = []
    for sout in seed_outputs:
        all_paula_ms.extend(sout["lats"])
        for cond in conditions:
            per_seed[cond].append(sout["rows"][cond])

    summary: dict[str, Any] = {}
    for cond, rows in per_seed.items():
        summary[cond] = {
            "during_mastery_pct": summarize([r["during_mastery_pct"] for r in rows]),
            "final_retention_pct": summarize([r["final_retention_pct"] for r in rows]),
            "bwt_pct": summarize([r["bwt_pct"] for r in rows]),
            "distinct_pools_recruited": summarize([float(r["distinct_pools_recruited"]) for r in rows]),
            "per_regime_final": {
                reg: summarize([r["per_regime_final"][reg] for r in rows]) for reg in REGIMES
            },
        }

    lat_arr = np.asarray(all_paula_ms, dtype=np.float64)
    results = {
        "experiment": "S4_Boundary_Free_Continual_Physical_Regimes",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "regimes": list(REGIMES),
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
    print(f"\nSaved S4 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
