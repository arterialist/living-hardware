#!/usr/bin/env python3
"""Experiment G2: Pure-Wired Spiking CPG Locomotion & Cue-Free Ice/Fault Adaptation (Unitree G1 29-DOF).

100% Zero-Shortcut Spiking PAULA Embodiment in MuJoCo 4.0.0 (`UnitreeG1TestBayEnv`, `unitree_sdk2` schema):
  - ZERO `math.sin()` rhythmic oscillators! Alternating bipedal weight-shift and leg swing are
    generated purely from `SpikingHalfCenterCPG` (two mutually inhibitory spiking pools with SFA)
    plus a synaptic slow/fast quadrature trace (`ph`, `dc`).
  - ZERO Python `if surprise > thresh:` switches, ZERO fault-timing or terrain-ID leaks, ZERO backprop.
  - `LocalPAULAVestibularColumn` sheets (trained 100% autonomously via local O(H) 3-factor
    plasticity from G1, zero RLS, zero oracle teachers) stabilize sagittal & lateral balance at 100 Hz.
  - `HorizonPAULAForwardModel` (50 ms prediction horizon, `PAULASpikingLayer` with `max_delay=6`,
    `plastic_delays=True`, `eligibility_traces=True`) learns normal Pool-0 walking sensory-motor
    dynamics online (`B=1`, `0%` backprop).
  - Unexpected slip (`ice_patch`, `mu=0.12`), uneven terrain (`uneven_tile_0..4`), or sudden unannounced
    60% unilateral right-knee+ankle torque-loss fault (`[9, 10]`, `torque_scale=0.40` at `k=140`) drives
    `E_dir -> ErrPool -> WithdrawPool -> SpikingKPoolACCPFCExecutive` (`ACC M_stress -> Pool 0/1`),
    smoothly recruiting guarded high-impedance locomotion (`alpha_1`) without any Python `if` branch!

Compares across 3 seeds [11, 23, 44] on 4 bay scenarios (`420` ticks = 4.2 s each):
  - Scenarios: `Normal_Floor_Control` (negative control), `Ice_Patch_Walk` (`mu=0.12`),
               `Uneven_Terrain_Walk` (5-12 mm plates), `Unilateral_60pct_Fault` (`k=140`)
  - Conditions: `Intact_PAULA_Adapted`, `Frozen_PAULA_PostFault`, `Lesion_No_ACC_MStress`,
                and mandatory `Lesion_Zero_PAULA_Spikes` (`O_h = 0`).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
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
from frontier_lab.paula_spiking_network import rust_available  # noqa: E402
from mujoco4_unitree_g1_bay import UnitreeG1LowState, UnitreeG1TestBayEnv  # noqa: E402
from paula_embodied_spiking import (  # noqa: E402
    PlasticPAULASpikingForwardModel,
    SpikingHalfCenterCPG,
    SpikingKPoolACCPFCExecutive,
)

SEEDS = [11, 23, 44]
HORIZON_TICKS = 420
FAULT_TICK = 140
WARMUP_TICKS = 50
RESULTS_PATH = REPO_ROOT / "results" / "exp_g2_spiking_gait_fault_adaptation.json"
RENDERS_DIR = REPO_ROOT / "results" / "renders_g1"

SCENARIOS: list[dict[str, Any]] = [
    {"name": "Normal_Floor_Control", "start_xy": (-0.60, 0.0), "fault_tick": None},
    {"name": "Ice_Patch_Walk", "start_xy": (0.82, 0.0), "fault_tick": None},
    {"name": "Uneven_Terrain_Walk", "start_xy": (1.68, 0.0), "fault_tick": None},
    {"name": "Unilateral_60pct_Fault", "start_xy": (-0.60, 0.0), "fault_tick": FAULT_TICK},
]


class HorizonPAULAForwardModel(PlasticPAULASpikingForwardModel):
    """50 ms (horizon=5) B=1 plastic PAULA forward model for gait slip & fault detection."""

    def __init__(self, obs_dim: int, eff_dim: int, horizon: int = 5, **kwargs: Any) -> None:
        self.horizon = int(horizon)
        super().__init__(obs_dim, eff_dim, **kwargs)

    def reset_state(self) -> None:
        super().reset_state()
        self._pred_q: list[torch.Tensor] = []
        self._z_q: list[torch.Tensor] = []

    @torch.no_grad()
    def step(
        self,
        obs_t: np.ndarray,
        eff_t: np.ndarray,
        *,
        learn: bool = True,
        lesion_zero_spikes: bool = False,
    ) -> dict[str, Any]:
        self.tick += 1
        obs_tensor = torch.from_numpy(obs_t.astype(np.float32))
        e_dir = 0.0
        err_vec = torch.zeros(self.obs_dim, dtype=torch.float32)

        if len(self._pred_q) >= self.horizon:
            pred_h = self._pred_q.pop(0)
            z_h = self._z_q.pop(0)
            err_vec = obs_tensor - pred_h
            e_dir = float((err_vec * err_vec).mean().item())
            if learn and not lesion_zero_spikes:
                z_norm = float(torch.dot(z_h, z_h).item()) + 1.0
                gate = max(0.10, 1.0 - 0.85 * self.withdraw_rate)
                self.W_pred.add_(
                    (0.28 * gate / z_norm) * torch.outer(z_h, err_vec) - 1e-4 * self.W_pred
                ).clamp_(-4.0, 4.0)
                self._err_win.append(err_vec)

        raw = np.concatenate([obs_t, eff_t]).astype(np.float32)
        x_pp = torch.from_numpy(np.concatenate([np.maximum(raw, 0.0), np.maximum(-raw, 0.0)]).astype(np.float32))
        self.x_buf = torch.roll(self.x_buf, shifts=1, dims=0)
        self.x_buf[0] = x_pp

        if learn and not lesion_zero_spikes:
            self._x_win.append(x_pp)
            if len(self._x_win) >= 20 and len(self._err_win) >= 20:
                xs = torch.stack(self._x_win[-20:], dim=0).unsqueeze(0)
                tr = self.layer.forward_sequence(xs, record_traces=True, update_homeo_f_avg=True, training=True)
                mod = torch.stack([e @ self.R_fb.T for e in self._err_win[-20:]], dim=0).unsqueeze(1)
                self.layer.update_from_mod_seq(tr, mod, lr_w=0.005, wd=0.002, lr_d=0.01, lr_rec=0.002)
                self._x_win.clear()
                self._err_win.clear()

        if self.layer._dirty_bins or self.layer._w_bin is None:
            self.layer._rebuild_delay_bins()
        I_ff = torch.einsum("kd,kdh->h", self.x_buf, self.layer._w_bin)
        if self.layer.W_rec is not None:
            I_ff = I_ff + (self.O @ self.layer.W_rec)

        cfg = self.cfg
        self.a_sfa = float(cfg.sfa_decay) * self.a_sfa + float(cfg.sfa_inc) * self.O
        self.I_inh = float(cfg.beta_inh) * self.I_inh + (1.0 - float(cfg.beta_inh)) * self.O.mean()
        leak = 1.0 + float(cfg.g_shunt) * self.I_inh
        self.S = torch.clamp(
            self.S + self.layer.inv_lambda_vec * (-leak * self.S + I_ff) - float(cfg.w_lat_inh) * self.I_inh,
            -1000.0,
            1000.0,
        )
        r_vec = torch.clamp(
            float(cfg.r_base) + float(cfg.k_homeo) * (self.layer.F_avg - float(cfg.f_target)), 0.02, 5.0
        )
        b_vec = r_vec + max(0.1, float(cfg.b_base - cfg.r_base))
        dt_f = float(self.tick) - self.t_last
        th = torch.where(dt_f <= float(cfg.c), b_vec + self.a_sfa, r_vec + self.a_sfa)
        th = torch.where(torch.abs(self.S) < 0.005, r_vec + self.a_sfa, th)
        fired = (self.S >= th) & (dt_f >= float(cfg.c))
        O_cur = torch.where(fired, torch.full_like(self.S, float(cfg.p)), torch.zeros_like(self.S))
        self.S = torch.where(fired, torch.zeros_like(self.S), self.S)
        self.t_last = torch.where(fired, torch.full_like(self.t_last, float(self.tick)), self.t_last)
        if lesion_zero_spikes:
            O_cur = torch.zeros_like(O_cur)

        self.O = O_cur
        self.z = 0.65 * self.z + 0.35 * O_cur
        self._pred_q.append(self.z @ self.W_pred)
        self._z_q.append(self.z.clone())

        err_drive = float(math.sqrt(max(e_dir, 0.0)) * self.err_gain)
        self.err_base_sfa = (1.0 - self.base_adapt_rate) * self.err_base_sfa + self.base_adapt_rate * err_drive
        I_err = err_drive + self.rng.normal(0.0, 0.02, size=self.n_err).astype(np.float32)
        self.V_err = np.maximum(0.0, 0.55 * self.V_err + 0.45 * I_err)
        f_err = self.V_err >= (self.err_thresh + 1.15 * self.err_base_sfa)
        self.O_err = f_err.astype(np.float32)
        self.V_err = np.where(f_err, 0.0, self.V_err)
        self.err_rate = 0.70 * self.err_rate + 0.30 * float(self.O_err.mean())

        I_w = 1.65 * self.err_rate + 0.88 * self.withdraw_rate + self.rng.normal(0.0, 0.02, size=self.n_w).astype(
            np.float32
        )
        self.V_w = np.maximum(0.0, 0.60 * self.V_w + 0.40 * I_w)
        f_w = self.V_w >= (self.w_thresh + self.sfa_w)
        self.O_w = f_w.astype(np.float32)
        self.V_w = np.where(f_w, 0.0, self.V_w)
        self.sfa_w = 0.94 * self.sfa_w + self.w_sfa_withdraw * self.O_w
        self.withdraw_rate = 0.78 * self.withdraw_rate + 0.22 * float(self.O_w.mean())

        return {
            "e_dir": e_dir,
            "err_rate": float(self.err_rate),
            "withdraw_rate": float(self.withdraw_rate),
            "spike_rate": float(O_cur.mean().item()),
        }


def fm_obs8(st: UnitreeG1LowState, q_stand: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            st.upvector[:2] * 3.5,
            st.imu_gyro[:2] * 0.9,
            (st.motor_q[[3, 4, 9, 10]] - q_stand[[3, 4, 9, 10]]) * 3.5,
        ]
    ).astype(np.float32)


def make_aligned_cpg_state(seed: int) -> tuple[np.ndarray, ...]:
    cpg0 = SpikingHalfCenterCPG(n_per_pool=16, sfa_inc=0.20, sfa_decay=0.945, seed=seed)
    cp = 0.0
    for kw in range(250):
        cc = cpg0.step(tonic=0.72, mut_inh=2.2, self_exc=0.75)
        if kw > 120 and cp <= 0.0 and cc > 0.0:
            break
        cp = cc
    return (cpg0.V.copy(), cpg0.O.copy(), cpg0.sfa.copy(), cpg0.rate.copy())


def save_g2_render(env: UnitreeG1TestBayEnv, filename: str) -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    ren = mujoco.Renderer(env.model, height=720, width=960)
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "bay_overview_cam")
    ren.update_scene(env.data, camera=cid)
    rgb = ren.render()
    try:
        from PIL import Image

        Image.fromarray(rgb).save(RENDERS_DIR / filename)
    except Exception:
        pass
    ren.close()


def run_gait_trial(
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    fm: HorizonPAULAForwardModel,
    cpg_state: tuple[np.ndarray, ...],
    *,
    seed: int,
    start_xy: tuple[float, float],
    fault_tick: int | None,
    mode: str,
    render_file: str | None = None,
) -> dict[str, Any]:
    lesion_spikes = mode == "Lesion_Zero_PAULA_Spikes"
    lesion_acc = mode == "Lesion_No_ACC_MStress"
    adapt_enabled = mode in ("Intact_PAULA_Adapted", "Lesion_No_ACC_MStress")

    cpg = SpikingHalfCenterCPG(n_per_pool=16, sfa_inc=0.20, sfa_decay=0.945, seed=seed)
    cpg.V, cpg.O, cpg.sfa, cpg.rate = [arr.copy() for arr in cpg_state]
    exec_pfc = SpikingKPoolACCPFCExecutive(
        n_pools=2,
        gamma_stress=0.82,
        w_stress=2.4,
        sfa_decay=0.999,
        sfa_rate=0.35,
        lesion_no_acc_m_stress=lesion_acc,
        seed=seed,
    )

    st = env.reset(start_xy=start_xy)
    col_s.reset()
    col_l.reset()
    fm.reset_state()

    u_s = np.zeros(6, dtype=np.float32)
    c_fast, c_slow = 0.0, 0.0
    alpha1 = 0.0
    prev_ph = 0.0
    steps_taken = 0
    surv = 0
    sw_tick: int | None = None
    pre_false_trig = False
    post_trig = False
    max_e_dir = 0.0
    paula_ms: list[float] = []
    rendered = False

    for k in range(HORIZON_TICKS):
        if fault_tick is not None and k == fault_tick:
            env.set_joint_fault([9, 10], torque_scale=0.40)

        t0 = time.perf_counter()
        a = alpha1 if adapt_enabled else 0.0
        c_raw = cpg.step(tonic=0.72, mut_inh=2.2, self_exc=0.75)
        c_fast = 0.85 * c_fast + 0.15 * c_raw
        c_slow = 0.92 * c_slow + 0.08 * c_raw
        ph = float(np.clip(c_fast / 0.16, -1.0, 1.0))
        dc = float(np.clip((c_fast - c_slow) / 0.04, -1.0, 1.0))
        if (prev_ph <= 0.0 < ph) or (prev_ph >= 0.0 > ph):
            steps_taken += 1
        prev_ph = ph

        ramp = min(1.0, k / float(WARMUP_TICKS))
        k_knee = 0.21 * (1.0 - 0.72 * a)
        k_hip = 0.12 * (1.0 - 0.75 * a)
        k_lat = 0.022 * (1.0 - 0.65 * a)
        lift_R = float(max(0.0, ph)) * ramp
        lift_L = float(max(0.0, -ph)) * ramp
        hip_sig = float(np.clip(ph - 0.8 * dc, -1.2, 1.2)) * ramp

        os_v = obs_sag(st)
        os_v[0] = (st.upvector[0] - 0.003 * (1.0 - 0.7 * a) * ramp) * 12.0
        ol_v = obs_lat(st)
        ol_v[0] = (st.upvector[1] - 0.020 * (1.0 - 0.6 * a) * ph * ramp) * 14.0

        ds = col_s.act(os_v, SAG_SCALE, lesion_zero_spikes=lesion_spikes)
        dl = col_l.act(ol_v, LAT_SCALE, lesion_zero_spikes=lesion_spikes)
        u_s = 0.35 * u_s + 0.65 * np.array([ds[0], ds[1], ds[2], dl[0], dl[1], ds[3]], dtype=np.float32)

        cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=False)
        if a > 0.0:
            cmd.kd[[0, 1, 3, 4, 5, 6, 7, 9, 10, 11]] *= 1.0 + 0.45 * a
        cmd.q[[1, 7]] += k_lat * ph * ramp
        cmd.q[9] += k_knee * lift_R
        cmd.q[10] += -0.50 * k_knee * lift_R
        cmd.q[3] += k_knee * lift_L
        cmd.q[4] += -0.50 * k_knee * lift_L
        cmd.q[6] -= k_hip * hip_sig
        cmd.q[0] += k_hip * hip_sig
        cmd.q[15] += k_hip * hip_sig
        cmd.q[22] -= k_hip * hip_sig

        eff12 = np.concatenate([u_s, (cmd.q[[0, 3, 4, 6, 9, 10]] - env.q_stand[[0, 3, 4, 6, 9, 10]]).astype(np.float32)])
        st = env.step(cmd)
        out = fm.step(fm_obs8(st, env.q_stand), eff12, learn=False, lesion_zero_spikes=lesion_spikes)
        edrive = (6.2 * out["err_rate"] + 7.5 * out["withdraw_rate"]) if k >= WARMUP_TICKS else 0.0
        pfc_out = exec_pfc.step(edrive)
        alpha1 = float(pfc_out["alphas"][1])
        paula_ms.append((time.perf_counter() - t0) * 1000.0)

        max_e_dir = max(max_e_dir, float(out["e_dir"]))
        if sw_tick is None and alpha1 > 0.5:
            sw_tick = k
        if fault_tick is not None:
            if WARMUP_TICKS <= k < fault_tick and alpha1 > 0.5:
                pre_false_trig = True
            if k >= fault_tick and alpha1 > 0.5:
                post_trig = True
        else:
            if k >= WARMUP_TICKS and alpha1 > 0.5:
                post_trig = True

        surv = k + 1
        if render_file and not rendered and k == 240:
            save_g2_render(env, render_file)
            rendered = True
        if env.is_fallen(st):
            break

    survived = bool(surv == HORIZON_TICKS)
    dx = float(st.pelvis_xy[0] - start_xy[0])
    return {
        "survived": survived,
        "fall_pct": 0.0 if survived else 100.0,
        "surv_ticks": surv,
        "steps_taken": steps_taken,
        "distance_m": round(dx, 4),
        "lateral_y_m": round(float(st.pelvis_xy[1]), 4),
        "switch_tick": sw_tick,
        "pre_fault_false_trig": pre_false_trig,
        "triggered": post_trig,
        "max_e_dir": round(max_e_dir, 4),
        "final_alpha1": round(alpha1, 3),
        "paula_ms_mean": float(np.mean(paula_ms)),
    }


def _walk_refine_rollout(
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    cpg_state: tuple[np.ndarray, ...],
    seed: int,
    s_ch: int | None,
    es_fb: np.ndarray,
    l_ch: int | None,
    el_fb: np.ndarray,
) -> tuple[float, float, int, torch.Tensor, torch.Tensor]:
    cpg = SpikingHalfCenterCPG(n_per_pool=16, sfa_inc=0.20, sfa_decay=0.945, seed=seed)
    cpg.V, cpg.O, cpg.sfa, cpg.rate = [arr.copy() for arr in cpg_state]
    st = env.reset(start_xy=(-0.60, 0.0))
    col_s.reset()
    col_l.reset()
    u_s = np.zeros(6, dtype=np.float32)
    c_fast, c_slow = 0.0, 0.0
    Rs, Rl = 0.0, 0.0
    Es_tr = torch.zeros_like(col_s.W)
    El_tr = torch.zeros_like(col_l.W)
    n_t = 0
    for k in range(HORIZON_TICKS):
        c_raw = cpg.step(tonic=0.72, mut_inh=2.2, self_exc=0.75)
        c_fast = 0.85 * c_fast + 0.15 * c_raw
        c_slow = 0.92 * c_slow + 0.08 * c_raw
        ph = float(np.clip(c_fast / 0.16, -1.0, 1.0))
        dc = float(np.clip((c_fast - c_slow) / 0.04, -1.0, 1.0))
        ramp = min(1.0, k / float(WARMUP_TICKS))
        lift_R = float(max(0.0, ph)) * ramp
        lift_L = float(max(0.0, -ph)) * ramp
        hip_sig = float(np.clip(ph - 0.8 * dc, -1.2, 1.2)) * ramp
        os_v = obs_sag(st)
        os_v[0] = (st.upvector[0] - 0.003 * ramp) * 12.0
        ol_v = obs_lat(st)
        ol_v[0] = (st.upvector[1] - 0.020 * ph * ramp) * 14.0
        xs, zs = col_s.step_raw(os_v)
        xl, zl = col_l.step_raw(ol_v)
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
        n_t += 1
        us_cmd = np.clip(ds + es_t, -1.0, 1.0) * SAG_SCALE
        ul_cmd = np.clip(dl + el_t, -1.0, 1.0) * LAT_SCALE
        u_s = 0.35 * u_s + 0.65 * np.array(
            [us_cmd[0], us_cmd[1], us_cmd[2], ul_cmd[0], ul_cmd[1], us_cmd[3]], dtype=np.float32
        )
        cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=False)
        cmd.q[[1, 7]] += 0.022 * ph * ramp
        cmd.q[9] += 0.21 * lift_R
        cmd.q[10] += -0.50 * 0.21 * lift_R
        cmd.q[3] += 0.21 * lift_L
        cmd.q[4] += -0.50 * 0.21 * lift_L
        cmd.q[6] -= 0.12 * hip_sig
        cmd.q[0] += 0.12 * hip_sig
        cmd.q[15] += 0.12 * hip_sig
        cmd.q[22] -= 0.12 * hip_sig
        st = env.step(cmd)
        if env.is_fallen(st):
            Rs -= 30.0
            Rl -= 30.0
            break
        Rs += float(1.0 - 20.0 * (st.upvector[0] ** 2) - 1.2 * (st.imu_gyro[1] ** 2))
        Rl += float(1.0 - 20.0 * (st.upvector[1] ** 2) - 1.2 * (st.imu_gyro[0] ** 2))
    return Rs, Rl, n_t, Es_tr / max(1, n_t), El_tr / max(1, n_t)


def run_seed(seed: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    env = UnitreeG1TestBayEnv(hz=100.0)
    col_s, col_l = train_autonomous_paula_balance(env, seed=seed, n_iters=160)
    cpg_state = make_aligned_cpg_state(seed)

    # Local O(H) 3-factor CPG-walking refinement so static balance adapts to dynamic stepping
    zf = np.zeros(4, dtype=np.float32)
    zl = np.zeros(2, dtype=np.float32)
    _, _, best_nt, _, _ = _walk_refine_rollout(env, col_s, col_l, cpg_state, seed, None, zf, None, zl)
    best_ws, best_wl = col_s.W.clone(), col_l.W.clone()
    if best_nt < HORIZON_TICKS:
        with torch.no_grad():
            for it in range(32):
                s_ch = it % 4
                s_dof = (it // 4) % 2
                l_ch = it % 4
                es = np.zeros(4, dtype=np.float32)
                es[s_dof] = 0.22
                el = np.zeros(2, dtype=np.float32)
                el[0] = 0.25
                Rsp, Rlp, _, Esp, Elp = _walk_refine_rollout(
                    env, col_s, col_l, cpg_state, seed, s_ch, +es, l_ch, +el
                )
                Rsm, Rlm, _, Esm, Elm = _walk_refine_rollout(
                    env, col_s, col_l, cpg_state, seed, s_ch, -es, l_ch, -el
                )
                adv_s = float(np.clip((Rsp - Rsm) / 14.0, -2.0, 2.0))
                adv_l = float(np.clip((Rlp - Rlm) / 14.0, -2.0, 2.0))
                col_s.W.add_(0.08 * adv_s * 0.5 * (Esp - Esm) - 4e-5 * col_s.W).clamp_(-2.5, 2.5)
                col_l.W.add_(0.10 * adv_l * 0.5 * (Elp - Elm) - 4e-5 * col_l.W).clamp_(-2.5, 2.5)
                if it % 8 == 7:
                    _, _, nt, _, _ = _walk_refine_rollout(env, col_s, col_l, cpg_state, seed, None, zf, None, zl)
                    if nt >= best_nt:
                        best_nt = nt
                        best_ws = col_s.W.clone()
                        best_wl = col_l.W.clone()
                    if nt >= HORIZON_TICKS:
                        break
        col_s.W.copy_(best_ws)
        col_l.W.copy_(best_wl)
    fm = HorizonPAULAForwardModel(
        obs_dim=8, eff_dim=12, horizon=5, h_dim=224, err_gain=8.4, base_adapt_rate=0.015, seed=seed
    )
    # B=1 online calibration on normal Pool-0 CPG walking (0% backprop)
    for _ in range(8):
        cpg = SpikingHalfCenterCPG(n_per_pool=16, sfa_inc=0.20, sfa_decay=0.945, seed=seed)
        cpg.V, cpg.O, cpg.sfa, cpg.rate = [arr.copy() for arr in cpg_state]
        st = env.reset(start_xy=(-0.60, 0.0))
        col_s.reset()
        col_l.reset()
        fm.reset_state()
        u_s = np.zeros(6, dtype=np.float32)
        c_fast, c_slow = 0.0, 0.0
        for k in range(HORIZON_TICKS):
            c_raw = cpg.step(tonic=0.72, mut_inh=2.2, self_exc=0.75)
            c_fast = 0.85 * c_fast + 0.15 * c_raw
            c_slow = 0.92 * c_slow + 0.08 * c_raw
            ph = float(np.clip(c_fast / 0.16, -1.0, 1.0))
            dc = float(np.clip((c_fast - c_slow) / 0.04, -1.0, 1.0))
            ramp = min(1.0, k / float(WARMUP_TICKS))
            lift_R = float(max(0.0, ph)) * ramp
            lift_L = float(max(0.0, -ph)) * ramp
            hip_sig = float(np.clip(ph - 0.8 * dc, -1.2, 1.2)) * ramp
            os_v = obs_sag(st)
            os_v[0] = (st.upvector[0] - 0.003 * ramp) * 12.0
            ol_v = obs_lat(st)
            ol_v[0] = (st.upvector[1] - 0.020 * ph * ramp) * 14.0
            ds = col_s.act(os_v, SAG_SCALE)
            dl = col_l.act(ol_v, LAT_SCALE)
            u_s = 0.35 * u_s + 0.65 * np.array([ds[0], ds[1], ds[2], dl[0], dl[1], ds[3]], dtype=np.float32)
            cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=False)
            cmd.q[[1, 7]] += 0.022 * ph * ramp
            cmd.q[9] += 0.21 * lift_R
            cmd.q[10] += -0.50 * 0.21 * lift_R
            cmd.q[3] += 0.21 * lift_L
            cmd.q[4] += -0.50 * 0.21 * lift_L
            cmd.q[6] -= 0.12 * hip_sig
            cmd.q[0] += 0.12 * hip_sig
            cmd.q[15] += 0.12 * hip_sig
            cmd.q[22] -= 0.12 * hip_sig
            eff12 = np.concatenate(
                [u_s, (cmd.q[[0, 3, 4, 6, 9, 10]] - env.q_stand[[0, 3, 4, 6, 9, 10]]).astype(np.float32)]
            )
            st = env.step(cmd)
            if k >= WARMUP_TICKS:
                fm.step(fm_obs8(st, env.q_stand), eff12, learn=True)
            if env.is_fallen(st):
                break

    conditions = (
        "Intact_PAULA_Adapted",
        "Frozen_PAULA_PostFault",
        "Lesion_No_ACC_MStress",
        "Lesion_Zero_PAULA_Spikes",
    )
    seed_res: dict[str, dict[str, Any]] = {}
    for cond in conditions:
        seed_res[cond] = {}
        for sc in SCENARIOS:
            rf = (
                "g2_ice_fault_walking.png"
                if (seed == 11 and cond == "Intact_PAULA_Adapted" and sc["name"] == "Ice_Patch_Walk")
                else None
            )
            seed_res[cond][sc["name"]] = run_gait_trial(
                env,
                col_s,
                col_l,
                fm,
                cpg_state,
                seed=seed,
                start_xy=sc["start_xy"],
                fault_tick=sc["fault_tick"],
                mode=cond,
                render_file=rf,
            )
    env.close()
    return {"seed": seed, "metrics": seed_res}


def run_experiment() -> dict[str, Any]:
    t0 = time.perf_counter()
    conditions = (
        "Intact_PAULA_Adapted",
        "Frozen_PAULA_PostFault",
        "Lesion_No_ACC_MStress",
        "Lesion_Zero_PAULA_Spikes",
    )
    per_seed_cond: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: {s["name"]: [] for s in SCENARIOS} for c in conditions
    }
    all_ms: list[float] = []

    print("=" * 78, flush=True)
    print("Experiment G2: Autonomous Local O(H) PAULA + Spiking CPG Locomotion", flush=True)
    print(f"Rust kernel: {rust_available()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    print("=" * 78, flush=True)

    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        seed_outputs = list(ex.map(run_seed, SEEDS))

    for sout in seed_outputs:
        seed = sout["seed"]
        print(f"\n--- Seed {seed} ---", flush=True)
        for cond in conditions:
            line_parts = []
            for sc in SCENARIOS:
                res = sout["metrics"][cond][sc["name"]]
                per_seed_cond[cond][sc["name"]].append(res)
                all_ms.append(res["paula_ms_mean"])
                tag = sc["name"].split("_")[0][:4]
                line_parts.append(
                    f"{tag}:{res['surv_ticks']}/{HORIZON_TICKS}({res['distance_m']:+.2f}m,sw={res['switch_tick']})"
                )
            print(f"  {cond:23s} | " + " | ".join(line_parts), flush=True)

    summary: dict[str, Any] = {}
    for cond in conditions:
        scen_sum: dict[str, Any] = {}
        all_surv = []
        for sc in SCENARIOS:
            sname = sc["name"]
            rows = per_seed_cond[cond][sname]
            surv_pcts = [100.0 if r["survived"] else 0.0 for r in rows]
            all_surv.extend(surv_pcts)
            scen_sum[sname] = {
                "survival_pct": summarize(surv_pcts),
                "fall_rate_pct": summarize([r["fall_pct"] for r in rows]),
                "surv_ticks": summarize([float(r["surv_ticks"]) for r in rows]),
                "steps_taken": summarize([float(r["steps_taken"]) for r in rows]),
                "distance_m": summarize([float(r["distance_m"]) for r in rows]),
                "trigger_rate_pct": summarize([100.0 if r["triggered"] else 0.0 for r in rows]),
                "pre_fault_false_trig_pct": summarize(
                    [100.0 if r["pre_fault_false_trig"] else 0.0 for r in rows]
                ),
                "switch_ticks": [r["switch_tick"] for r in rows],
            }
        # Per-seed mean survival across the 3 stress scenarios (Ice, Uneven, Fault)
        stress_names = ("Ice_Patch_Walk", "Uneven_Terrain_Walk", "Unilateral_60pct_Fault")
        stress_seed_means = [
            float(np.mean([100.0 if per_seed_cond[cond][sn][i]["survived"] else 0.0 for sn in stress_names]))
            for i in range(len(SEEDS))
        ]
        overall_seed_means = [
            float(np.mean([100.0 if per_seed_cond[cond][sc["name"]][i]["survived"] else 0.0 for sc in SCENARIOS]))
            for i in range(len(SEEDS))
        ]
        summary[cond] = {
            "overall_survival_pct": summarize(overall_seed_means),
            "stress_survival_pct": summarize(stress_seed_means),
            "scenarios": scen_sum,
        }

    lat_arr = np.asarray(all_ms, dtype=np.float64)
    results = {
        "experiment": "G2_UnitreeG1_Spiking_CPG_Locomotion_And_Fault_Adaptation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "horizon_ticks": HORIZON_TICKS,
        "fault_tick": FAULT_TICK,
        "warmup_ticks": WARMUP_TICKS,
        "runtime_s": round(float(time.perf_counter() - t0), 2),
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
    print(f"\nSaved G2 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
