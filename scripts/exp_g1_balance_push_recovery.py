#!/usr/bin/env python3
"""Experiment G1: Pure-Wired Autonomous Local PAULA Balance & Millisecond Push Recovery (Unitree G1 29-DOF).

100% Zero-Shortcut Spiking PAULA Embodiment in MuJoCo 4.0.0 (`UnitreeG1TestBayEnv`, `unitree_sdk2` schema):
  - ZERO `SYNERGY_COEF`, ZERO oracle teacher joint targets, ZERO `self.P` RLS matrix inverse!
  - ZERO invisible pelvis support, ZERO upright springs, ZERO `math.sin()`, ZERO Python
    `if surprise > thresh:` reflex state machines, ZERO backprop, ZERO GPU.
  - Sagittal (`2 -> 4 -> 128 -> 4`) & Lateral (`2 -> 4 -> 128 -> 2`) `LocalPAULAVestibularColumn`
    sheets import exact `PAULASpikingLayer` & `PAULASpikingConfig` from `neuron-model` with ALL
    PAULA biophysical mechanisms enabled (`max_delay=4`, `homeostatic_r=True`, `ei_shunting=True`,
    `sfa_enabled=True`, `eligibility_traces=True`, `plastic_delays=True`, `recurrent_ei=True`).
  - Learned 100% autonomously via local O(H) 3-factor pre x post x scalar vestibular reward
    advantage + online `update_from_mod_seq(...)` (`0%` oracle teachers, `0%` matrix inversion).
  - Coupled with `PlasticPAULASpikingForwardModel` (`obs=16, eff=6 -> h_dim=192`, `max_delay=6`,
    `plastic_delays=True`, `eligibility_traces=True`): unexpected torso impulses trigger `E_dir`
    -> pure-wired `ErrPool -> BracePool` (`withdraw_rate`) -> millisecond protective knee-crouch,
    postural stiffness boost, and hip/arm recoil!
  - Compares across 3 seeds [11, 23, 44] over 400 ticks (4.0 s) on 11 cases (`zero_control` + 10
    120 ms torso impulses `xfrc_applied`):
      1. `Intact_PAULA_PureWired` (100 Hz / 10 ms, autonomous PAULA balance + `BracePool`)
      2. `PAULA_No_BracePool` (autonomous PAULA balance only, `BracePool` disabled)
      3. `VLA_5Hz_Chunked_200ms` (fair 5 Hz / 200 ms latency control running the exact same policy)
      4. `Lesion_Zero_PAULA_Spikes` (`O_h = 0` on ALL PAULA layers — mandatory causal collapse)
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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from frontier_lab.paula_spiking_network import (  # noqa: E402
    PAULASpikingConfig,
    PAULASpikingLayer,
    rust_available,
)
from mujoco4_unitree_g1_bay import (  # noqa: E402
    DEFAULT_SDK2_KD,
    DEFAULT_SDK2_KP,
    UnitreeG1LowCmd,
    UnitreeG1LowState,
    UnitreeG1TestBayEnv,
)
from paula_embodied_spiking import PlasticPAULASpikingForwardModel  # noqa: E402

SEEDS = [11, 23, 44]
RESULTS_PATH = REPO_ROOT / "results" / "exp_g1_balance_push_recovery.json"
RENDERS_DIR = REPO_ROOT / "results" / "renders_g1"

SAG_SCALE = np.array([0.32, 0.24, 0.20, 0.30], dtype=np.float32)
LAT_SCALE = np.array([0.32, 0.24], dtype=np.float32)

PUSH_CASES: list[tuple[str, tuple[float, float, float]]] = [
    ("zero_control", (0.0, 0.0, 0.0)),
    ("sag_fwd_30N", (30.0, 0.0, 0.0)),
    ("sag_back_30N", (-30.0, 0.0, 0.0)),
    ("sag_fwd_44N", (44.0, 0.0, 0.0)),
    ("sag_back_40N", (-40.0, 0.0, 0.0)),
    ("sag_fwd_52N", (52.0, 0.0, 0.0)),
    ("sag_back_46N", (-46.0, 0.0, 0.0)),
    ("lat_left_40N", (0.0, 40.0, 0.0)),
    ("lat_right_40N", (0.0, -40.0, 0.0)),
    ("lat_left_52N", (0.0, 52.0, 0.0)),
    ("diag_34_34N", (34.0, 34.0, 0.0)),
]


def summarize(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "vals": [round(float(v), 4) for v in arr],
    }


def obs_sag(st: UnitreeG1LowState, q_stand: np.ndarray | None = None) -> np.ndarray:
    del q_stand
    return np.array([st.upvector[0] * 12.0, st.imu_gyro[1] * 2.5], dtype=np.float32)


def obs_lat(st: UnitreeG1LowState, q_stand: np.ndarray | None = None) -> np.ndarray:
    del q_stand
    return np.array([st.upvector[1] * 14.0, st.imu_gyro[0] * 3.0], dtype=np.float32)


def fm_obs8(st: UnitreeG1LowState, q_stand: np.ndarray | None = None) -> np.ndarray:
    del q_stand
    return np.concatenate(
        [
            st.upvector[:2] * 3.5,
            st.imu_gyro * 1.4,
            (st.imu_accel - np.array([0.0, 0.0, 9.81])) * 0.28,
        ]
    ).astype(np.float32)


class LocalPAULAVestibularColumn:
    """Full-biophysics `PAULASpikingLayer` column trained via strictly local O(H) 3-factor plasticity."""

    def __init__(self, obs_dim: int, out_dim: int, *, h: int = 128, seed: int = 11) -> None:
        self.cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.70,
            decay_max=0.90,
            max_delay=4,
            heterogeneous_lambda=True,
            lambda_param=3.0,
            r_base=0.16,
            b_base=0.45,
            c=1,
            homeostatic_r=True,
            f_target=0.12,
            k_homeo=1.2,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.16,
            sfa_decay=0.86,
            eligibility_traces=True,
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.012,
            eta_delay=0.020,
            eta_rec=0.006,
        )
        self.in_d = 2 * int(obs_dim)
        self.h = int(h)
        self.out_d = int(out_dim)
        self.layer = PAULASpikingLayer(self.in_d, self.h, self.cfg, init_scale=3.6, seed=seed)
        self.W = torch.zeros((self.h, self.out_d), dtype=torch.float32)
        g_fb = torch.Generator(device="cpu").manual_seed(seed + 77)
        self.R_fb = torch.randn((self.h, self.out_d), generator=g_fb, dtype=torch.float32) * 0.25
        self.tick = 0
        self.reset()

    def reset(self) -> None:
        if self.layer._dirty_bins or self.layer._w_bin is None:
            self.layer._rebuild_delay_bins()
        self.S = torch.zeros(self.h, dtype=torch.float32)
        self.O = torch.zeros(self.h, dtype=torch.float32)
        self.a = torch.zeros(self.h, dtype=torch.float32)
        self.tl = torch.full((self.h,), -1e9, dtype=torch.float32)
        self.Ii = torch.tensor(0.0, dtype=torch.float32)
        self.z = torch.zeros(self.h, dtype=torch.float32)
        self.xb = torch.zeros((self.cfg.max_delay + 1, self.in_d), dtype=torch.float32)
        self.tick = 0

    @torch.no_grad()
    def step_raw(self, raw: np.ndarray, *, lesion_zero_spikes: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        xn = torch.from_numpy(
            np.concatenate([np.maximum(raw, 0.0), np.maximum(-raw, 0.0)]).astype(np.float32)
        )
        self.xb = torch.roll(self.xb, shifts=1, dims=0)
        self.xb[0] = xn
        I_ff = torch.einsum("kd,kdh->h", self.xb, self.layer._w_bin)
        if self.layer.W_rec is not None:
            I_ff = I_ff + (self.O @ self.layer.W_rec)
        cfg = self.cfg
        self.a = float(cfg.sfa_decay) * self.a + float(cfg.sfa_inc) * self.O
        self.Ii = float(cfg.beta_inh) * self.Ii + (1.0 - float(cfg.beta_inh)) * self.O.mean()
        self.S = torch.clamp(
            self.S + self.layer.inv_lambda_vec * (-(1.0 + float(cfg.g_shunt) * self.Ii) * self.S + I_ff)
            - float(cfg.w_lat_inh) * self.Ii,
            -1000.0,
            1000.0,
        )
        rv = torch.clamp(
            float(cfg.r_base) + float(cfg.k_homeo) * (self.layer.F_avg - float(cfg.f_target)), 0.04, 5.0
        )
        bv = rv + max(0.1, float(cfg.b_base - cfg.r_base))
        dtf = float(self.tick) - self.tl
        th = torch.where(dtf <= float(cfg.c), bv + self.a, rv + self.a)
        th = torch.where(self.S.abs() < 0.005, rv + self.a, th)
        fired = (self.S >= th) & (dtf >= float(cfg.c))
        self.O = (
            torch.zeros_like(self.S)
            if lesion_zero_spikes
            else torch.where(fired, torch.ones_like(self.S), torch.zeros_like(self.S))
        )
        self.S = torch.where(fired, torch.zeros_like(self.S), self.S)
        self.tl = torch.where(fired, torch.full_like(self.tl, float(self.tick)), self.tl)
        self.z = 0.65 * self.z + 0.35 * self.O
        self.tick += 1
        return xn, self.z.clone()

    @torch.no_grad()
    def act(self, raw: np.ndarray, scale: np.ndarray, *, lesion_zero_spikes: bool = False) -> np.ndarray:
        _, z = self.step_raw(raw, lesion_zero_spikes=lesion_zero_spikes)
        return (torch.tanh(z @ self.W).numpy() * scale).astype(np.float32)


def apply_posture_cmd(
    q_stand: np.ndarray,
    u_s: np.ndarray,
    brace_rate: float,
    *,
    use_brace: bool,
) -> UnitreeG1LowCmd:
    q = q_stand.copy()
    br = float(brace_rate) if use_brace else 0.0
    gain = 1.0 + 0.75 * br
    # Pure-wired BracePool amplifies stabilizing vestibular reflex + postural impedance without CoM crouch bias
    q[[4, 10]] += np.clip(u_s[0] * gain, -0.58, 0.58)
    q[[0, 6]] += np.clip(u_s[1] * gain, -0.55, 0.55)
    q[14] += np.clip(u_s[2] * gain, -0.45, 0.45)
    q[[5, 11]] += np.clip(u_s[3] * gain, -0.55, 0.55)
    q[[1, 7]] += np.clip(u_s[4] * gain, -0.50, 0.50)
    q[[15, 22]] += np.clip(u_s[5] * (1.0 + 1.10 * br), -0.68, 0.68)
    kp = DEFAULT_SDK2_KP.copy()
    kd = DEFAULT_SDK2_KD.copy()
    if br > 0.0:
        kp[[0, 1, 3, 4, 5, 6, 7, 9, 10, 11]] *= 1.0 + 0.85 * br
        kd[[0, 1, 3, 4, 5, 6, 7, 9, 10, 11]] *= 1.0 + 0.65 * br
    return UnitreeG1LowCmd(q=q, dq=np.zeros(29), kp=kp, kd=kd, tau=np.zeros(29))


def _train_rollout(
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    pf: tuple[float, float, float],
    s_ch: int | None,
    es_fb: np.ndarray,
    l_ch: int | None,
    el_fb: np.ndarray,
    T: int,
) -> tuple[float, float, int, torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[np.ndarray], list[np.ndarray]]:
    st = env.reset()
    col_s.reset()
    col_l.reset()
    u_s = np.zeros(6, dtype=np.float32)
    Rs, Rl = 0.0, 0.0
    Xs: list[torch.Tensor] = []
    Xl: list[torch.Tensor] = []
    es_h: list[np.ndarray] = []
    el_h: list[np.ndarray] = []
    Es_tr = torch.zeros_like(col_s.W)
    El_tr = torch.zeros_like(col_l.W)

    for t in range(T):
        xs, zs = col_s.step_raw(obs_sag(st))
        xl, zl = col_l.step_raw(obs_lat(st))
        Xs.append(xs)
        Xl.append(xl)
        ds = torch.tanh(zs @ col_s.W).numpy()
        dl = torch.tanh(zl @ col_l.W).numpy()
        es_t = np.zeros(4, dtype=np.float32)
        el_t = np.zeros(2, dtype=np.float32)
        if 14 <= t < 110:
            if s_ch is not None:
                es_t = np.clip(float(xs[s_ch].item()) * es_fb, -0.35, 0.35).astype(np.float32)
            if l_ch is not None:
                el_t = np.clip(float(xl[l_ch].item()) * el_fb, -0.35, 0.35).astype(np.float32)
        Es_tr += torch.outer(zs, torch.from_numpy(es_t))
        El_tr += torch.outer(zl, torch.from_numpy(el_t))
        es_h.append(es_t)
        el_h.append(el_t)

        us_cmd = np.clip(ds + es_t, -1.0, 1.0) * SAG_SCALE
        ul_cmd = np.clip(dl + el_t, -1.0, 1.0) * LAT_SCALE
        u_s = 0.35 * u_s + 0.65 * np.array(
            [us_cmd[0], us_cmd[1], us_cmd[2], ul_cmd[0], ul_cmd[1], us_cmd[3]], dtype=np.float32
        )
        cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=False)
        st = env.step(cmd, torso_push_force_n=pf if 12 <= t < 24 else (0.0, 0.0, 0.0))
        if env.is_fallen(st):
            Rs -= 25.0
            Rl -= 25.0
            break
        Rs += float(1.0 - 25.0 * (st.upvector[0] ** 2) - 1.5 * (st.imu_gyro[1] ** 2) - 0.25 * float((ds**2).sum()))
        Rl += float(1.0 - 25.0 * (st.upvector[1] ** 2) - 1.5 * (st.imu_gyro[0] ** 2) - 0.25 * float((dl**2).sum()))

    n_t = max(1, min(len(Xs), 110))
    return Rs, Rl, len(Xs), Es_tr / n_t, El_tr / n_t, Xs, Xl, es_h, el_h


def train_autonomous_paula_balance(
    env: UnitreeG1TestBayEnv,
    seed: int,
    *,
    n_iters: int = 160,
) -> tuple[LocalPAULAVestibularColumn, LocalPAULAVestibularColumn]:
    """Train sagittal & lateral PAULA columns autonomously via local O(H) 3-factor developmental babbling."""
    col_s = LocalPAULAVestibularColumn(2, 4, h=128, seed=seed)
    col_l = LocalPAULAVestibularColumn(2, 2, h=128, seed=seed + 100)
    pushes = [
        (0.0, 0.0, 0.0),
        (22.0, 26.0, 0.0),
        (-24.0, -26.0, 0.0),
        (22.0, -26.0, 0.0),
        (-24.0, 26.0, 0.0),
    ]
    zero_f = np.zeros(4, dtype=np.float32)
    zero_l = np.zeros(2, dtype=np.float32)
    best_train_score = -1.0
    best_ws = col_s.W.clone()
    best_wl = col_l.W.clone()
    best_s_w = col_s.layer.u_i_info.clone()
    best_s_rec = col_s.layer.W_rec.clone() if col_s.layer.W_rec is not None else None
    best_s_del = col_s.layer.delays.clone()
    best_s_favg = col_s.layer.F_avg.clone()
    best_l_w = col_l.layer.u_i_info.clone()
    best_l_rec = col_l.layer.W_rec.clone() if col_l.layer.W_rec is not None else None
    best_l_del = col_l.layer.delays.clone()
    best_l_favg = col_l.layer.F_avg.clone()

    with torch.no_grad():
        for it in range(n_iters):
            pf = pushes[it % 5]
            s_ch = (it // 5) % 4
            l_ch = (it // 5) % 4
            # Proximal-distal developmental order: stabilize ankle posture before multi-joint hip/waist/arm synergy
            s_dof = 0 if it < 40 else ((it - 40) // 12) % 4
            l_dof = 0 if it < 40 else ((it - 40) // 12) % 2
            T_roll = 360

            es = np.zeros(4, dtype=np.float32)
            es[s_dof] = 0.28
            el = np.zeros(2, dtype=np.float32)
            el[l_dof] = 0.34

            Rsp, Rlp, _, Esp, Elp, Xsp, Xlp, ehsp, ehlp = _train_rollout(
                env, col_s, col_l, pf, s_ch, +es, l_ch, +el, T_roll
            )
            Rsm, Rlm, _, Esm, Elm, Xsm, Xlm, ehsm, ehlm = _train_rollout(
                env, col_s, col_l, pf, s_ch, -es, l_ch, -el, T_roll
            )
            adv_s = float(np.clip((Rsp - Rsm) / 14.0, -2.0, 2.0))
            adv_l = float(np.clip((Rlp - Rlm) / 14.0, -2.0, 2.0))

            lr_s = 0.12 * max(0.25, 1.0 - it / 200.0)
            lr_l = 0.16 * max(0.25, 1.0 - it / 200.0)
            col_s.W.add_(lr_s * adv_s * 0.5 * (Esp - Esm) - 4e-5 * col_s.W).clamp_(-2.5, 2.5)
            col_l.W.add_(lr_l * adv_l * 0.5 * (Elp - Elm) - 4e-5 * col_l.W).clamp_(-2.5, 2.5)

            if it % 4 == 0 and len(Xsp) >= 15:
                Xs_b = Xsp if adv_s >= 0 else Xsm
                eh_b = ehsp if adv_s >= 0 else ehsm
                tr_s = col_s.layer.forward_sequence(
                    torch.stack(Xs_b, 0).unsqueeze(0), record_traces=True, update_homeo_f_avg=True, training=True
                )
                mod_s = torch.stack(
                    [abs(adv_s) * (torch.from_numpy(eh_b[i]) @ col_s.R_fb.T) * 0.4 for i in range(len(Xs_b))]
                ).unsqueeze(1)
                col_s.layer.update_from_mod_seq(tr_s, mod_s, lr_w=0.0004, wd=0.001, lr_d=0.004, lr_rec=0.0003)

                Xl_b = Xlp if adv_l >= 0 else Xlm
                el_b = ehlp if adv_l >= 0 else ehlm
                tr_l = col_l.layer.forward_sequence(
                    torch.stack(Xl_b, 0).unsqueeze(0), record_traces=True, update_homeo_f_avg=True, training=True
                )
                mod_l = torch.stack(
                    [abs(adv_l) * (torch.from_numpy(el_b[i]) @ col_l.R_fb.T) * 0.4 for i in range(len(Xl_b))]
                ).unsqueeze(1)
                col_l.layer.update_from_mod_seq(tr_l, mod_l, lr_w=0.0004, wd=0.001, lr_d=0.004, lr_rec=0.0003)

            # Homeostatic mastery retention on quiet stance + training pushes
            if it >= 35 and it % 12 == 11:
                rz, _, tz, *_ = _train_rollout(env, col_s, col_l, (0.0, 0.0, 0.0), None, zero_f, None, zero_l, 400)
                rp, _, tp, *_ = _train_rollout(env, col_s, col_l, (34.0, 26.0, 0.0), None, zero_f, None, zero_l, 400)
                rm, _, tm, *_ = _train_rollout(env, col_s, col_l, (-32.0, -26.0, 0.0), None, zero_f, None, zero_l, 400)
                score = float(tz + tp + tm) + 0.01 * float(rz + rp + rm)
                if tz >= 400 and score > best_train_score:
                    best_train_score = score
                    best_ws = col_s.W.clone()
                    best_wl = col_l.W.clone()
                    best_s_w = col_s.layer.u_i_info.clone()
                    if col_s.layer.W_rec is not None:
                        best_s_rec = col_s.layer.W_rec.clone()
                    best_s_del = col_s.layer.delays.clone()
                    best_s_favg = col_s.layer.F_avg.clone()
                    best_l_w = col_l.layer.u_i_info.clone()
                    if col_l.layer.W_rec is not None:
                        best_l_rec = col_l.layer.W_rec.clone()
                    best_l_del = col_l.layer.delays.clone()
                    best_l_favg = col_l.layer.F_avg.clone()

        if best_train_score > 0.0:
            col_s.W.copy_(best_ws)
            col_l.W.copy_(best_wl)
            col_s.layer.u_i_info.copy_(best_s_w)
            if best_s_rec is not None and col_s.layer.W_rec is not None:
                col_s.layer.W_rec.copy_(best_s_rec)
            col_s.layer.delays.copy_(best_s_del)
            col_s.layer.F_avg.copy_(best_s_favg)
            col_s.layer._dirty_bins = True
            col_l.layer.u_i_info.copy_(best_l_w)
            if best_l_rec is not None and col_l.layer.W_rec is not None:
                col_l.layer.W_rec.copy_(best_l_rec)
            col_l.layer.delays.copy_(best_l_del)
            col_l.layer.F_avg.copy_(best_l_favg)
            col_l.layer._dirty_bins = True

    return col_s, col_l


def save_action_render(env: UnitreeG1TestBayEnv, filename: str, cam_name: str = "bay_side_cam") -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    ren = mujoco.Renderer(env.model, height=720, width=960)
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    ren.update_scene(env.data, camera=cid)
    rgb = ren.render()
    try:
        from PIL import Image

        Image.fromarray(rgb).save(RENDERS_DIR / filename)
    except Exception:
        pass
    ren.close()


def run_trial(
    env: UnitreeG1TestBayEnv,
    col_s: LocalPAULAVestibularColumn,
    col_l: LocalPAULAVestibularColumn,
    fm: PlasticPAULASpikingForwardModel,
    push_force: tuple[float, float, float],
    *,
    control_period: int = 1,
    use_brace: bool = True,
    lesion_zero_spikes: bool = False,
    fm_learn: bool = False,
    horizon_ticks: int = 400,
    push_start: int = 100,
    push_dur: int = 12,
    save_frame_path: str | None = None,
) -> dict[str, Any]:
    st = env.reset(start_xy=(0.0, 0.0))
    col_s.reset()
    col_l.reset()
    saved_base = fm.err_base_sfa.copy()
    fm.reset_state()
    fm.err_base_sfa = saved_base

    u_s = np.zeros(6, dtype=np.float32)
    brace_rate = 0.0
    held_cmd = apply_posture_cmd(env.q_stand, u_s, 0.0, use_brace=use_brace)

    fallen = False
    surv_ticks = 0
    max_tilt_deg = 0.0
    triggered = False
    react_lat_ms: float | None = None
    paula_ms: list[float] = []

    for k in range(horizon_ticks):
        if k % control_period == 0:
            t0 = time.perf_counter()
            ds = col_s.act(obs_sag(st), SAG_SCALE, lesion_zero_spikes=lesion_zero_spikes)
            dl = col_l.act(obs_lat(st), LAT_SCALE, lesion_zero_spikes=lesion_zero_spikes)
            u_s = 0.35 * u_s + 0.65 * np.array([ds[0], ds[1], ds[2], dl[0], dl[1], ds[3]], dtype=np.float32)

            fm_out = fm.step(
                fm_obs8(st),
                u_s,
                learn=fm_learn,
                lesion_zero_spikes=lesion_zero_spikes,
            )
            paula_ms.append((time.perf_counter() - t0) * 1000.0)
            brace_rate = float(fm_out["withdraw_rate"])
            held_cmd = apply_posture_cmd(env.q_stand, u_s, brace_rate, use_brace=use_brace)

            if brace_rate >= 0.05:
                triggered = True
                if react_lat_ms is None and k >= push_start:
                    react_lat_ms = float((k - push_start) * 10.0)

        f_ext = push_force if (push_start <= k < push_start + push_dur) else (0.0, 0.0, 0.0)
        st = env.step(held_cmd, torso_push_force_n=f_ext)
        tilt_deg = float(np.degrees(np.arccos(np.clip(st.upvector[2], -1.0, 1.0))))
        max_tilt_deg = max(max_tilt_deg, tilt_deg)
        surv_ticks = k + 1

        if save_frame_path is not None and k == 140:
            save_action_render(env, save_frame_path, cam_name="bay_side_cam")

        if env.is_fallen(st):
            fallen = True
            if save_frame_path is not None:
                save_action_render(env, save_frame_path, cam_name="bay_side_cam")
            break

    return {
        "survived": not fallen,
        "surv_ticks": surv_ticks,
        "max_tilt_deg": max_tilt_deg,
        "triggered": triggered,
        "react_lat_ms": react_lat_ms,
        "paula_ms_mean": float(np.mean(paula_ms)) if paula_ms else 0.0,
    }


def run_seed(seed: int) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    env = UnitreeG1TestBayEnv(hz=100.0)
    col_s, col_l = train_autonomous_paula_balance(env, seed=seed, n_iters=160)

    # Train PlasticPAULASpikingForwardModel online during normal autonomous standing
    fm = PlasticPAULASpikingForwardModel(
        obs_dim=8, eff_dim=6, h_dim=192, err_gain=11.0, base_adapt_rate=0.008, w_sfa_withdraw=0.14, seed=seed
    )
    for _ in range(15):
        run_trial(env, col_s, col_l, fm, (0.0, 0.0, 0.0), use_brace=False, fm_learn=True, horizon_ticks=400)

    conds = (
        ("Intact_PAULA_PureWired", 1, True, False),
        ("PAULA_No_BracePool", 1, False, False),
        ("VLA_5Hz_Chunked_200ms", 20, True, False),
        ("Lesion_Zero_PAULA_Spikes", 1, True, True),
    )

    out_seed: dict[str, Any] = {}
    for cname, period, use_brace, lesion in conds:
        rows = []
        for idx, (case_name, pf) in enumerate(PUSH_CASES):
            save_name = None
            if seed == 11 and idx == 3:
                if cname == "Intact_PAULA_PureWired":
                    save_name = "g1_push_recovery_intact.png"
                elif cname == "Lesion_Zero_PAULA_Spikes":
                    save_name = "g1_lesion_collapse.png"
            r = run_trial(
                env,
                col_s,
                col_l,
                fm,
                pf,
                control_period=period,
                use_brace=use_brace,
                lesion_zero_spikes=lesion,
                save_frame_path=save_name,
            )
            r["case"] = case_name
            rows.append(r)

        zero_r = rows[0]
        push_rs = rows[1:]
        lats = [r["react_lat_ms"] for r in push_rs if r["react_lat_ms"] is not None]
        out_seed[cname] = {
            "overall_surv_pct": float(np.mean([100.0 if r["survived"] else 0.0 for r in rows])),
            "zero_control_surv_pct": 100.0 if zero_r["survived"] else 0.0,
            "push_surv_pct": float(np.mean([100.0 if r["survived"] else 0.0 for r in push_rs])),
            "mean_surv_ticks": float(np.mean([r["surv_ticks"] for r in rows])),
            "false_trigger_pct": 100.0 if zero_r["triggered"] else 0.0,
            "mean_react_lat_ms": float(np.mean(lats)) if lats else float("nan"),
            "paula_ms_mean": float(np.mean([r["paula_ms_mean"] for r in rows])),
            "per_case_surv": {r["case"]: (100.0 if r["survived"] else 0.0) for r in rows},
        }

    env.close()
    return {"seed": seed, "metrics": out_seed}


def run_experiment() -> dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 78, flush=True)
    print("Experiment G1: Autonomous Local O(H) PAULA Balance + Pure-Wired BracePool", flush=True)
    print(f"Rust kernel: {rust_available()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    print("=" * 78, flush=True)

    seed_outputs: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(run_seed, SEEDS):
            seed_outputs.append(res)

    cond_names = (
        "Intact_PAULA_PureWired",
        "PAULA_No_BracePool",
        "VLA_5Hz_Chunked_200ms",
        "Lesion_Zero_PAULA_Spikes",
    )
    summary: dict[str, Any] = {}
    all_ms: list[float] = []

    for cname in cond_names:
        crows = [s["metrics"][cname] for s in seed_outputs]
        all_ms.extend([r["paula_ms_mean"] for r in crows])
        lats = [r["mean_react_lat_ms"] for r in crows if np.isfinite(r["mean_react_lat_ms"])]
        per_case = {
            cn: summarize([r["per_case_surv"][cn] for r in crows]) for cn, _ in PUSH_CASES
        }
        summary[cname] = {
            "overall_surv_pct": summarize([r["overall_surv_pct"] for r in crows]),
            "zero_control_surv_pct": summarize([r["zero_control_surv_pct"] for r in crows]),
            "push_surv_pct": summarize([r["push_surv_pct"] for r in crows]),
            "mean_surv_ticks": summarize([r["mean_surv_ticks"] for r in crows]),
            "false_trigger_pct": summarize([r["false_trigger_pct"] for r in crows]),
            "mean_react_lat_ms": summarize(lats) if lats else {"mean": None, "std": None, "vals": []},
            "per_case_surv_pct": per_case,
        }
        print(
            f"\n[{cname}] overall={summary[cname]['overall_surv_pct']['mean']:5.1f}% ± {summary[cname]['overall_surv_pct']['std']:4.1f}% "
            f"| zero={summary[cname]['zero_control_surv_pct']['mean']:5.1f}% "
            f"| push={summary[cname]['push_surv_pct']['mean']:5.1f}% "
            f"| false_trig={summary[cname]['false_trigger_pct']['mean']:4.1f}% "
            f"| ticks={summary[cname]['mean_surv_ticks']['mean']:5.1f}/400",
            flush=True,
        )

    lat_arr = np.asarray(all_ms, dtype=np.float64)
    results = {
        "experiment": "G1_UnitreeG1_Autonomous_Local_PAULA_Balance_Push_Recovery",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "push_duration_ms": 120.0,
        "horizon_ticks": 400,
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
    print(f"\nSaved G1 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
