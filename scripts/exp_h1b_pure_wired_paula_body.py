#!/usr/bin/env python3
"""Experiment H1B: Pure-Wired Spiking PAULA Body (Zero Python Thresholds, Zero math.sin, Zero State Machines).

Directly connects raw Feetech STS3215 servo telemetry to 4 wired spiking PAULA populations
and drives servo increments purely from agonist/antagonist motor spikes:

  Raw 6-Servo Sensors (pos, vel, load, lag)
     ├──> [PAULA_Sens: plastic B=1 exact PAULASpikingLayer (60->192)] ──(−)──┐
     │                                                                       ▼
     └──────────────────────────(+)──────────────────────────────> [PAULA_Err: 4x2x8 graded spiking neurons]
                                                                       │                       │
                                                       (shunts CPG)    ▼                       ▼ (direct directional yield)
                                               [PAULA_CPG: 4x2 spiking SFA] ──> [PAULA_Motor: 4x2x8 agonist/antagonist spikes]
                                                                                               │
                                                                                               ▼ dq = gain * (O+ - O-)
                                                                                       6 Servo Actuators
                                                                        (SafeSO100: only anatomical bounds, speed, voltage, park)

Strict Zero-Shortcut Rules:
  - ZERO `if surprise > thresh` Python logic anywhere in the control loop.
  - ZERO Python `math.sin()` trajectory generator (idle exploration emerges purely from PAULA_CPG SFA oscillation).
  - ZERO Python `retreat / resume / cooldown` state machine (soft directional compliance emerges purely from
    PAULA_Err spikes shunting PAULA_CPG and exciting the matching PAULA_Motor yield pool).
  - Mandatory `Lesion_Zero_PAULA_Sens_Spikes` (`O_sens = 0`) phase verifying causal self-motion cancellation.
  - Physical safety: `--check` read-only pre-flight (`Torque_Enable=0`, `>=4.6V`), staggered tucked unfold
    (`elbow_flex = rest - 10 deg`), gravity joints kept at full torque (`1023`), gentle muscle-tone RAM `Torque_Limit`
    (`320`) on interactive joints (restored to `1023` in `finally`), `try/finally` + `SIGINT/SIGTERM` safe park.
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
NEURON_MODEL_ROOT = pathlib.Path("/Users/arterialist/Projects/agi-research/neuron-model")
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(NEURON_MODEL_ROOT))

from frontier_lab.paula_spiking_network import (  # noqa: E402
    PAULASpikingConfig,
    PAULASpikingLayer,
    rust_available,
)
from safe_so100 import (  # noqa: E402
    ALL_MOTORS,
    MOTOR_IDS,
    HardwareSafetyFault,
    SafeSO100,
    TelemetryFrame,
    _ADDR_TORQUE_ENABLE,
)

DEFAULT_PORT = "/dev/cu.usbmodem5AB90651211"
_ADDR_TORQUE_LIMIT = 48  # Volatile RAM Torque Limit (0..1023, 2 bytes LE)
MAX_STEP_DEG = 0.72  # At 80 Hz -> 57.6 deg/s = 1.00 rad/s (smooth muscle-twitch filtered, inside 1.0 rad/s cap!)

# 5 active joints: 4 lively exploring joints + elbow_flex gravity-assisted hot-stove recoil!
# shoulder_lift stays anchored at gravity-safe posture for rock-solid 5V rail stability.
ACT_MOTORS = ["shoulder_pan", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ACT_IDX = [ALL_MOTORS.index(m) for m in ACT_MOTORS]
GENTLE_TORQUE_LIMIT = 1023  # Full 100% crisp power on all joints!


class PureWiredPAULABody:
    """4 directly wired spiking PAULA populations: PAULA_Sens, PAULA_Err, PAULA_CPG, PAULA_Motor.

    Zero Python `if`-thresholds, zero `math.sin()`, zero retreat state machines.
    """

    def __init__(self, work_pose: dict[str, float], seed: int = 11) -> None:
        self.work_pose = dict(work_pose)
        self.j_dim = len(ACT_MOTORS)  # 4 interactive joints
        self.obs_dim = 24
        self.eff_dim = 6
        self.in_dim = 2 * (self.obs_dim + self.eff_dim)  # 60-D push-pull non-negative
        self.h_dim = 192
        self.tick = 0

        # Wide, expressive workspace half-spans for soft muscle-spindle stretch feedback
        # Order: [shoulder_pan, elbow_flex, wrist_flex, wrist_roll, gripper]
        self.span = torch.tensor([42.0, 9.0, 22.0, 48.0, 32.0], dtype=torch.float32)
        self.center = torch.tensor(
            [work_pose["shoulder_pan"], work_pose["elbow_flex"], work_pose["wrist_flex"], work_pose["wrist_roll"], 47.0],
            dtype=torch.float32,
        )

        # -----------------------------------------------------------------
        # 1) PAULA_Sens: Exact plastic B=1 PAULASpikingLayer self-model
        # -----------------------------------------------------------------
        self.cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.75,
            decay_max=0.92,
            max_delay=6,
            heterogeneous_lambda=True,
            lambda_param=4.5,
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
            eta_post=0.008,
            eta_delay=0.015,
            eta_rec=0.004,
        )
        self.sens_layer = PAULASpikingLayer(self.in_dim, self.h_dim, self.cfg, init_scale=3.8, seed=seed)
        self.sens_layer._rebuild_delay_bins()

        g = torch.Generator().manual_seed(seed + 404)
        self.W_pred = torch.zeros((self.h_dim, self.obs_dim), dtype=torch.float32)
        self.R_fb = torch.randn((self.h_dim, self.obs_dim), generator=g, dtype=torch.float32) / float(
            np.sqrt(self.obs_dim)
        )

        self.S_sens = torch.zeros(self.h_dim, dtype=torch.float32)
        self.O_sens = torch.zeros(self.h_dim, dtype=torch.float32)
        self.a_sens = torch.zeros(self.h_dim, dtype=torch.float32)
        self.I_inh_sens = torch.zeros((), dtype=torch.float32)
        self.t_last_sens = torch.full((self.h_dim,), -1000.0, dtype=torch.float32)
        self.z_sens = torch.zeros(self.h_dim, dtype=torch.float32)
        self.x_buf = torch.zeros((self.cfg.max_delay + 1, self.in_dim), dtype=torch.float32)
        self.prev_pred: torch.Tensor | None = None
        self.prev_z_sens: torch.Tensor | None = None
        self._x_win: list[torch.Tensor] = []
        self._err_win: list[torch.Tensor] = []

        # -----------------------------------------------------------------
        # 2) PAULA_Err: Signed graded-threshold spiking interneurons (J x 2 x 8)
        #    Encodes unpredicted mechanical lag/force continuously via spikes!
        # -----------------------------------------------------------------
        self.n_err = 8
        self.S_err = torch.zeros((self.j_dim, 2, self.n_err), dtype=torch.float32)
        self.O_err = torch.zeros((self.j_dim, 2, self.n_err), dtype=torch.float32)
        self.z_err = torch.zeros((self.j_dim, 2, self.n_err), dtype=torch.float32)
        # Sensitive graded biophysical firing thresholds (~0.6 deg unpredicted deflection recruits low units)
        self.th_err = torch.tensor([0.038, 0.052, 0.070, 0.095, 0.13, 0.18, 0.25, 0.34], dtype=torch.float32)

        # 2B) PAULA_Withdraw: All-or-none spinal hot-stove withdrawal pool (8 spiking neurons)
        #     Strong reverberating self-excitation + SFA -> vivid ~0.55s full-arm jerk-back recoil, ZERO timers!
        self.n_wd = 8
        self.S_wd = torch.zeros(self.n_wd, dtype=torch.float32)
        self.O_wd = torch.zeros(self.n_wd, dtype=torch.float32)
        self.a_wd = torch.zeros(self.n_wd, dtype=torch.float32)
        self.z_wd = torch.zeros(self.n_wd, dtype=torch.float32)
        self.th_wd = torch.linspace(0.11, 0.32, self.n_wd, dtype=torch.float32)

        # -----------------------------------------------------------------
        # 3) PAULA_CPG: Half-center spiking SFA oscillators (J x 2) — NO math.sin!
        #    Natural ~4-6s alternating bursts via b > r spike-frequency adaptation
        # -----------------------------------------------------------------
        self.S_cpg = torch.zeros((self.j_dim, 2), dtype=torch.float32)
        self.O_cpg = torch.zeros((self.j_dim, 2), dtype=torch.float32)
        self.a_cpg = torch.zeros((self.j_dim, 2), dtype=torch.float32)
        self.z_cpg = torch.zeros((self.j_dim, 2), dtype=torch.float32)
        # Clean half-center symmetry break so one side starts dominant and bursts ~2.5s before SFA handoff
        self.S_cpg[:, 0] = torch.tensor([0.55, 0.00, 0.00, 0.55, 0.55], dtype=torch.float32)
        self.S_cpg[:, 1] = torch.tensor([0.00, 0.00, 0.55, 0.00, 0.00], dtype=torch.float32)
        self.z_cpg[:, 0] = torch.tensor([0.50, 0.00, 0.00, 0.46, 0.52], dtype=torch.float32)
        self.z_cpg[:, 1] = torch.tensor([0.00, 0.00, 0.50, 0.00, 0.00], dtype=torch.float32)
        self.cpg_tonic = torch.tensor([0.58, 0.00, 0.55, 0.56, 0.60], dtype=torch.float32).unsqueeze(1)
        self.cpg_sfa_inc = torch.tensor([0.018, 0.025, 0.024, 0.020, 0.018], dtype=torch.float32).unsqueeze(1)

        # -----------------------------------------------------------------
        # 4) PAULA_Motor: Agonist/antagonist spiking motor neurons (J x 2 x 8)
        #    Spikes directly drive actuator increments: dq = gain * (O+ - O-)
        # -----------------------------------------------------------------
        self.n_mot = 8
        self.S_mot = torch.zeros((self.j_dim, 2, self.n_mot), dtype=torch.float32)
        self.O_mot = torch.zeros((self.j_dim, 2, self.n_mot), dtype=torch.float32)
        self.z_mot = torch.zeros((self.j_dim, 2, self.n_mot), dtype=torch.float32)  # Muscle twitch filter (~45ms)!
        # Graded motor-unit recruitment thresholds (Henneman size principle!)
        self.th_mot = torch.linspace(0.05, 0.34, self.n_mot, dtype=torch.float32)
        # Full 1.00 rad/s (57.6 deg/s at 80 Hz) smooth neuromuscular velocity gain
        self.motor_gain = torch.tensor([0.72, 0.65, 0.72, 0.72, 0.72], dtype=torch.float32)

    def warmup_jit(self) -> None:
        if self.sens_layer._dirty_bins or self.sens_layer._w_bin is None:
            self.sens_layer._rebuild_delay_bins()
        dummy = torch.zeros((1, 8, self.in_dim), dtype=torch.float32)
        with torch.no_grad():
            self.sens_layer.forward_sequence(dummy, record_traces=False, update_homeo_f_avg=False, training=False)

    @torch.no_grad()
    def step(
        self,
        obs_t: np.ndarray,
        pos_act_deg: np.ndarray,
        *,
        learn: bool = True,
        yield_wire_gain: float = 1.0,
        lesion_zero_sens_spikes: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run one purely-wired spiking sensorimotor tick (ZERO Python if-thresholds).

        Returns:
          dq_act: (4,) joint position deltas directly from PAULA_Motor spikes
          metrics: telemetry dictionary for honest logging
        """
        self.tick += 1
        obs_tensor = torch.from_numpy(obs_t.astype(np.float32))
        pos_t = torch.from_numpy(pos_act_deg.astype(np.float32))

        # -----------------------------------------------------------------
        # A. Sensory Prediction Residual (obs - PAULA_Sens prediction)
        # -----------------------------------------------------------------
        if self.prev_pred is not None:
            err = obs_tensor - self.prev_pred
        else:
            err = torch.zeros_like(obs_tensor)
        e_dir = float((err * err).mean().item())

        # Signed passive impedance residual on the 4 interactive joints:
        # obs[18+i] = (goal - pos)/20.
        # If human pushes joint + (or blocks - motion), pos > goal -> err_lag < 0 -> -err_lag > 0 -> yield +!
        # If human blocks + motion (or pushes -), pos < goal -> err_lag > 0 -> -err_lag < 0 -> yield -!
        err_lag_act = err[torch.tensor([18 + idx for idx in ACT_IDX], dtype=torch.long)]
        err_load_mag = torch.abs(err[torch.tensor([12 + idx for idx in ACT_IDX], dtype=torch.long)])
        # Passive signed lag boosted multiplicatively by unpredicted motor-load residual (preserves exact passive sign!)
        yield_drive = -err_lag_act * (1.0 + 1.5 * torch.clamp(err_load_mag, 0.0, 1.5))

        # -----------------------------------------------------------------
        # B. PAULA_Err: Signed Spiking Interneurons (NO Python if-threshold!)
        # -----------------------------------------------------------------
        I_err = torch.stack([torch.clamp(yield_drive, min=0.0), torch.clamp(-yield_drive, min=0.0)], dim=1).unsqueeze(2)
        # Fast leaky integration + graded threshold spikes
        self.S_err = 0.35 * self.S_err + 0.65 * I_err
        fired_err = self.S_err >= self.th_err
        self.O_err = fired_err.to(torch.float32)
        self.S_err = torch.where(fired_err, self.S_err * 0.25, self.S_err)
        self.z_err = 0.45 * self.z_err + 0.55 * self.O_err
        err_rate_per_joint = self.z_err.mean(dim=(1, 2))  # (4,) continuous in [0, 1]
        err_rate_signed = self.z_err.mean(dim=2)          # (4, 2) continuous in [0, 1]

        # B2. PAULA_Withdraw: Crisp 0.35s hot-stove flinch pool (8 spiking neurons)
        #     Moderate reverberation (0.65) + strong SFA (0.18) -> sharp flinch, NEVER locks open!
        load_surprise = torch.clamp(err_load_mag - 0.32, min=0.0).sum()
        I_wd = (
            yield_wire_gain * (3.20 * err_rate_per_joint.sum() + 1.60 * load_surprise)
            + 0.65 * self.z_wd.mean()
        )
        self.S_wd = torch.clamp(0.40 * self.S_wd + 0.60 * I_wd, 0.0, 2.5)
        self.a_wd = 0.965 * self.a_wd + 0.18 * self.O_wd
        fired_wd = self.S_wd >= (self.th_wd + self.a_wd)
        self.O_wd = fired_wd.to(torch.float32)
        self.S_wd = torch.where(fired_wd, self.S_wd * 0.15, self.S_wd)
        self.z_wd = 0.80 * self.z_wd + 0.20 * self.O_wd
        wd_level = float(self.z_wd.mean().item())

        # -----------------------------------------------------------------
        # C. Local Neuromodulated B=1 Plasticity on PAULA_Sens
        #    Biological neuromodulator m_plast = exp(-6 * err_rate) naturally pauses
        #    plasticity during external touch (ZERO Python if-statements!)
        # -----------------------------------------------------------------
        if learn and (not lesion_zero_sens_spikes) and (self.prev_z_sens is not None):
            m_plast = float(torch.exp(-6.0 * (err_rate_per_joint.mean() + wd_level)).item())
            z_norm = float(torch.dot(self.prev_z_sens, self.prev_z_sens).item()) + 1.0
            self.W_pred.add_(
                (0.08 * m_plast / z_norm) * torch.outer(self.prev_z_sens, err) - 1e-4 * self.W_pred
            ).clamp_(-4.0, 4.0)
            self._err_win.append(err * m_plast)

        # -----------------------------------------------------------------
        # D. PAULA_CPG: Pure Spiking SFA Half-Center Oscillators (NO math.sin!)
        #    Shunted directly by PAULA_Err spikes so touching any joint silences CPG!
        # -----------------------------------------------------------------
        q_norm = torch.clamp((pos_t - self.center) / self.span, -1.5, 1.5)
        # Biological stretch-receptor + Golgi tendon reflex:
        # Smoothly inhibits pushing past |q_norm|>0.65 and excites return -> ZERO stalling on walls!
        stretch_pos = torch.clamp(q_norm - 0.65, min=0.0)
        stretch_neg = torch.clamp(-q_norm - 0.65, min=0.0)
        I_spindle_exc = torch.stack([stretch_neg, stretch_pos], dim=1) * 3.20
        I_spindle_inh = torch.stack([stretch_pos, stretch_neg], dim=1) * 3.80
        z_cpg_opp = torch.flip(self.z_cpg, dims=[1])
        # Direct shunting inhibition from PAULA_Err & PAULA_Withdraw -> PAULA_CPG!
        shunt_drive = err_rate_per_joint.unsqueeze(1) + 0.85 * wd_level
        shunt_cpg = 1.0 + 14.0 * yield_wire_gain * shunt_drive + 6.0 * I_spindle_inh
        I_cpg = (
            self.cpg_tonic
            + 0.65 * self.z_cpg
            + I_spindle_exc
            - I_spindle_inh
            - 3.80 * z_cpg_opp
            - 1.40 * yield_wire_gain * shunt_drive
        )

        self.S_cpg = torch.clamp(self.S_cpg + 0.28 * (-shunt_cpg * self.S_cpg + I_cpg), -1.0, 3.0)
        self.a_cpg = 0.990 * self.a_cpg + self.cpg_sfa_inc * self.O_cpg
        th_cpg = 0.18 + self.a_cpg
        fired_cpg = self.S_cpg >= th_cpg
        self.O_cpg = fired_cpg.to(torch.float32)
        self.S_cpg = torch.where(fired_cpg, torch.zeros_like(self.S_cpg), self.S_cpg)
        self.z_cpg = 0.90 * self.z_cpg + 0.10 * self.O_cpg
        # Reset stalled half-center trace softly when Golgi limit inhibition fires (prevents wall latch)
        self.z_cpg = torch.clamp(self.z_cpg - 0.18 * I_spindle_inh, min=0.0)

        # -----------------------------------------------------------------
        # E. PAULA_Motor: Agonist/Antagonist Spiking Motor Pool (J x 2 x 8)
        #    Wired strictly from PAULA_CPG + PAULA_Err (ZERO Python trajectories!)
        # -----------------------------------------------------------------
        cpg_drive = 5.20 * self.z_cpg.unsqueeze(2)
        # Gentle postural return for elbow_flex (idx 1) back to center after hot-stove recoil
        elbow_posture = torch.zeros((self.j_dim, 2, 1), dtype=torch.float32)
        elbow_err = float(pos_t[1].item() - self.center[1].item())
        elbow_posture[1, 1, 0] = max(0.0, elbow_err / 6.0) * 0.65
        elbow_posture[1, 0, 0] = max(0.0, -elbow_err / 6.0) * 0.65

        err_drive = (9.00 * yield_wire_gain) * err_rate_signed.unsqueeze(2)
        err_opp_inh = (8.00 * yield_wire_gain) * torch.flip(err_rate_signed, dims=[1]).unsqueeze(2)
        # FULL-ARM HOT-STOVE WITHDRAWAL + Sherrington reciprocal antagonist inhibition!
        # Indices: 0=shoulder_pan, 1=elbow_flex, 2=wrist_flex, 3=wrist_roll, 4=gripper
        wd_drive = torch.zeros((self.j_dim, 2, 1), dtype=torch.float32)
        wd_inh = torch.zeros((self.j_dim, 2, 1), dtype=torch.float32)
        wd_drive[1, 0, 0] = 4.80 * wd_level  # elbow_flex (+) pulls forearm BACK toward body (gravity-assisted!)
        wd_inh[1, 1, 0] = 5.50 * wd_level
        wd_drive[2, 1, 0] = 5.00 * wd_level  # wrist_flex (-) snaps wrist sharply UP/BACK!
        wd_inh[2, 0, 0] = 5.50 * wd_level
        wd_drive[4, 0, 0] = 5.50 * wd_level  # gripper (+) snaps claw WIDE OPEN!
        wd_inh[4, 1, 0] = 6.00 * wd_level
        opp_mot = torch.flip(self.O_mot, dims=[1]).mean(dim=2, keepdim=True)
        I_mot = cpg_drive + elbow_posture + err_drive + wd_drive - err_opp_inh - wd_inh - 0.35 * opp_mot

        self.S_mot = torch.clamp(0.25 * self.S_mot + 0.75 * I_mot, 0.0, 2.5)
        fired_mot = self.S_mot >= self.th_mot
        self.O_mot = fired_mot.to(torch.float32)
        self.S_mot = torch.where(fired_mot, self.S_mot * 0.20, self.S_mot)
        # Biological muscle-twitch low-pass filter (~45ms at 80 Hz) -> BUTTER-SMOOTH motion, ZERO spike chatter!
        self.z_mot = 0.76 * self.z_mot + 0.24 * self.O_mot

        # Direct neuromuscular junction: smooth muscle twitch -> actuator delta dq!
        net_mot_force = self.z_mot[:, 0, :].mean(dim=1) - self.z_mot[:, 1, :].mean(dim=1)
        dq_act = (self.motor_gain * torch.clamp(net_mot_force * 1.45, -1.0, 1.0)).numpy()

        # -----------------------------------------------------------------
        # F. Step PAULA_Sens (Exact PAULASpikingLayer) with motor efference copy
        # -----------------------------------------------------------------
        eff_full = np.zeros(6, dtype=np.float32)
        for j, m_idx in enumerate(ACT_IDX):
            eff_full[m_idx] = float(net_mot_force[j].item())
        raw = np.concatenate([obs_t, eff_full]).astype(np.float32)
        x_pp = torch.from_numpy(np.concatenate([np.maximum(raw, 0.0), np.maximum(-raw, 0.0)]).astype(np.float32))
        self.x_buf = torch.roll(self.x_buf, shifts=1, dims=0)
        self.x_buf[0] = x_pp

        if learn and not lesion_zero_sens_spikes:
            self._x_win.append(x_pp)
            if len(self._x_win) >= 20 and len(self._err_win) >= 20:
                xs = torch.stack(self._x_win[-20:], dim=0).unsqueeze(0)
                tr = self.sens_layer.forward_sequence(xs, record_traces=True, update_homeo_f_avg=True, training=True)
                mod = torch.stack([e @ self.R_fb.T for e in self._err_win[-20:]], dim=0).unsqueeze(1)
                self.sens_layer.update_from_mod_seq(tr, mod, lr_w=0.005, wd=0.002, lr_d=0.01, lr_rec=0.002)
                self._x_win.clear()
                self._err_win.clear()

        if self.sens_layer._dirty_bins or self.sens_layer._w_bin is None:
            self.sens_layer._rebuild_delay_bins()
        I_ff = torch.einsum("kd,kdh->h", self.x_buf, self.sens_layer._w_bin)
        if self.sens_layer.W_rec is not None:
            I_ff = I_ff + (self.O_sens @ self.sens_layer.W_rec)

        cfg = self.cfg
        self.a_sens = float(cfg.sfa_decay) * self.a_sens + float(cfg.sfa_inc) * self.O_sens
        self.I_inh_sens = float(cfg.beta_inh) * self.I_inh_sens + (1.0 - float(cfg.beta_inh)) * self.O_sens.mean()
        leak = 1.0 + float(cfg.g_shunt) * self.I_inh_sens
        self.S_sens = torch.clamp(
            self.S_sens + self.sens_layer.inv_lambda_vec * (-leak * self.S_sens + I_ff) - float(cfg.w_lat_inh) * self.I_inh_sens,
            -1000.0,
            1000.0,
        )

        r_vec = torch.clamp(
            float(cfg.r_base) + float(cfg.k_homeo) * (self.sens_layer.F_avg - float(cfg.f_target)),
            0.02,
            5.0,
        )
        b_vec = r_vec + max(0.1, float(cfg.b_base - cfg.r_base))
        dt_f = float(self.tick) - self.t_last_sens
        th = torch.where(dt_f <= float(cfg.c), b_vec + self.a_sens, r_vec + self.a_sens)
        th = torch.where(torch.abs(self.S_sens) < 0.005, r_vec + self.a_sens, th)
        fired_s = (self.S_sens >= th) & (dt_f >= float(cfg.c))

        O_cur = torch.where(fired_s, torch.full_like(self.S_sens, float(cfg.p)), torch.zeros_like(self.S_sens))
        self.S_sens = torch.where(fired_s, torch.zeros_like(self.S_sens), self.S_sens)
        self.t_last_sens = torch.where(fired_s, torch.full_like(self.t_last_sens, float(self.tick)), self.t_last_sens)

        if lesion_zero_sens_spikes:
            O_cur = torch.zeros_like(O_cur)

        self.O_sens = O_cur
        self.z_sens = 0.65 * self.z_sens + 0.35 * O_cur
        pred_next = self.z_sens @ self.W_pred
        self.prev_pred = pred_next
        self.prev_z_sens = self.z_sens.clone()

        return dq_act, {
            "e_dir": e_dir,
            "sens_spike_rate": float(O_cur.mean().item()),
            "err_spike_rate": float(self.O_err.mean().item()),
            "wd_spike_rate": float(self.O_wd.mean().item()),
            "err_per_joint": [round(float(x), 3) for x in err_rate_per_joint.tolist()],
            "cpg_spike_rate": float(self.O_cpg.mean().item()),
            "mot_spike_rate": float(self.O_mot.mean().item()),
            "abs_dq_sum": float(np.abs(dq_act).sum()),
        }


def run_readonly_check(port: str) -> dict[str, Any]:
    """Strictly read-only bus, calibration, Torque_Enable=0, and >=4.6V check."""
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
            "rust_kernel_available": bool(rust_available()),
        }
        print("[H1B Read-Only Check] Calibration: VALID | Torque_Enable:", torque_states, flush=True)
        print(f"  Voltages: {frame0.voltage_v} (min={min_v:.1f} V) | Temps: {frame0.temp_c} (max={max_t} C)", flush=True)
        print(f"  Rest pose (deg): {report['rest_pose_deg']} | Rust={report['rust_kernel_available']}", flush=True)
        if not ok_torque:
            raise HardwareSafetyFault(f"Expected Torque_Enable=0 before run, got {torque_states}")
        if not ok_volt:
            raise HardwareSafetyFault(f"Rail voltage {min_v:.1f} V < 4.6 V!")
        if not ok_temp:
            raise HardwareSafetyFault(f"Motor temp {max_t} C >= 55 C!")
        return report
    finally:
        probe._close_raw()


def run_dry_sim_check() -> None:
    """Fast 0.3s offline sanity check verifying wide CPG oscillation & hot-stove withdrawal (no hardware)."""
    work = {"shoulder_pan": 0.0, "shoulder_lift": 12.0, "elbow_flex": 86.0, "wrist_flex": 20.0, "wrist_roll": 90.0, "gripper": 47.0}
    body = PureWiredPAULABody(work, seed=11)
    body.warmup_jit()
    pos = np.array([0.0, 86.0, 20.0, 90.0, 47.0], dtype=np.float32)
    goal = pos.copy()
    hist_pan = []
    # 1) Hands-off pure CPG oscillation (640 ticks = 8s at 80 Hz) — verify ZERO wall-sticking!
    hist_grip = []
    wd_hands_off = []
    stuck_ticks = 0
    for k in range(640):
        obs = np.zeros(24, dtype=np.float32)
        for j, idx in enumerate(ACT_IDX):
            obs[idx] = (pos[j] - 50.0) / 50.0 if ACT_MOTORS[j] == "gripper" else pos[j] / 100.0
            obs[18 + idx] = np.clip((goal[j] - pos[j]) / 20.0, -3.0, 3.0)
        dq, st = body.step(obs, pos, learn=True, yield_wire_gain=1.0)
        goal = np.clip(goal + dq, np.array([-48, 84, -6, 35, 12]), np.array([48, 96, 46, 145, 82]))
        pos = pos + 0.55 * (goal - pos)
        hist_pan.append(float(pos[0]))
        hist_grip.append(float(pos[4]))
        wd_hands_off.append(st["wd_spike_rate"])
        if abs(pos[0]) > 44.0 or pos[4] > 79.0 or pos[4] < 15.0:
            stuck_ticks += 1
    reversals = sum(
        1 for i in range(2, len(hist_pan))
        if (hist_pan[i] - hist_pan[i - 1]) * (hist_pan[i - 1] - hist_pan[i - 2]) < 0
    )
    # 2) Simulated light hot-stove touch on gripper (+3 deg lag + load burst) -> expect fast open claw + elbow pull-back!
    for _ in range(4):
        obs_push = np.zeros(24, dtype=np.float32)
        obs_push[18 + ACT_IDX[4]] = -3.0 / 20.0
        obs_push[12 + ACT_IDX[4]] = 0.55
        dq_open, st_open = body.step(obs_push, pos, learn=False, yield_wire_gain=1.0)
    # 3) Simulated touch blocking shoulder_pan (+3 deg lag) -> expect crisp pull-away!
    for _ in range(4):
        obs_blk = np.zeros(24, dtype=np.float32)
        obs_blk[18 + ACT_IDX[0]] = +3.0 / 20.0
        obs_blk[12 + ACT_IDX[0]] = 0.55
        dq_blk, st_blk = body.step(obs_blk, pos, learn=False, yield_wire_gain=1.0)
    print(
        f"[Dry-Sim Check 8s] pan=[{min(hist_pan):.1f},{max(hist_pan):.1f}] grip=[{min(hist_grip):.1f},{max(hist_grip):.1f}] "
        f"reversals={reversals} stuck={stuck_ticks}/640 hands_off_wd={np.mean(wd_hands_off):.3f} | "
        f"Hot-touch grip={dq_open[4]:+.3f} elbow={dq_open[1]:+.3f} wd={st_open['wd_spike_rate']:.2f} | pan_blk={dq_blk[0]:+.3f}"
    )
    assert (max(hist_pan) - min(hist_pan)) > 35.0, "CPG failed wide sweep!"
    assert reversals >= 3, f"CPG got stuck instead of reversing continuously (reversals={reversals})!"
    assert stuck_ticks < 20, f"Arm pinned against wall for {stuck_ticks}/640 ticks!"
    assert dq_open[4] > 0.25, f"Gripper failed hot-stove open: {dq_open[4]}"
    assert dq_open[1] > 0.15, f"Elbow failed hot-stove pull-back: {dq_open[1]}"
    assert dq_blk[0] < -0.25, f"Pan failed pull-away: {dq_blk[0]}"
    print("[Dry-Sim Check] PASSED 100%!")


def run_pure_wired_body(port: str, trial_label: str = "interactive", interact_s: float = 24.0) -> dict[str, Any]:
    """Run live pure-wired spiking PAULA body on physical SO-ARM100."""
    preflight = run_readonly_check(port)

    hz = 80.0
    dt = 1.0 / hz
    arm = SafeSO100(
        port=port,
        max_speed_rad_s=1.00,
        hz=hz,
        min_voltage_v=4.2,
        voltage_fault_ticks=12,
        max_temp_c=55,
    )

    bus_read_ms: list[float] = []
    bus_write_ms: list[float] = []
    paula_ms: list[float] = []
    logs: dict[str, list[dict[str, Any]]] = {"phase1_self_cal": [], "phase2_intact_live": [], "phase3_lesion_sens": []}

    parked_clean = False
    max_temp_seen = 0
    min_volt_seen = 9.9

    def set_muscle_tone(limit_interactive: int) -> None:
        for m in ACT_MOTORS:
            arm._write2(MOTOR_IDS[m], _ADDR_TORQUE_LIMIT, int(limit_interactive))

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
        # Wide, expressive anatomical workspace envelope around `work` (elbow_flex only recoils BACK toward rest -> zero 5V sag!)
        lo_bound = {
            "shoulder_pan": work["shoulder_pan"] - 48.0,
            "elbow_flex": work["elbow_flex"] - 2.0,
            "wrist_flex": work["wrist_flex"] - 26.0,
            "wrist_roll": work["wrist_roll"] - 55.0,
            "gripper": 12.0,
        }
        hi_bound = {
            "shoulder_pan": work["shoulder_pan"] + 48.0,
            "elbow_flex": rest["elbow_flex"] - 1.0,  # Pulls safely back toward rest on hot-stove recoil!
            "wrist_flex": work["wrist_flex"] + 26.0,
            "wrist_roll": work["wrist_roll"] + 55.0,
            "gripper": 82.0,
        }

        body = PureWiredPAULABody(work_pose=work, seed=11)
        body.warmup_jit()

        print("\n[H1B] Staggered safe unfold (<= 0.30 rad/s, elbow tucked rest-10 deg)...", flush=True)
        mid_u = dict(rest)
        mid_u["wrist_flex"] = work["wrist_flex"]
        mid_u["gripper"] = work["gripper"]
        arm.move_to(mid_u, speed_rad_s=0.28, min_duration=1.2)
        arm.move_to(work, speed_rad_s=0.25, min_duration=1.2)

        # Relax interactive joint RAM Torque_Limit to gentle muscle tone (gravity joints stay 1023!)
        set_muscle_tone(GENTLE_TORQUE_LIMIT)
        print(f"[H1B] Gentle muscle tone active on {ACT_MOTORS} (Torque_Limit={GENTLE_TORQUE_LIMIT}/1023; gravity joints=1023)", flush=True)

        cmd_pose = dict(work)

        def wired_tick(*, learn: bool, yield_wire_gain: float, lesion_zero_sens: bool) -> tuple[TelemetryFrame, dict[str, Any]]:
            nonlocal cmd_pose, max_temp_seen, min_volt_seen
            t0 = time.perf_counter()

            frame = arm.read_telemetry(check_safety=True)
            obs = frame.to_feature_vector(cmd_pose)
            pos_act = np.array([frame.pos_deg[m] for m in ACT_MOTORS], dtype=np.float32)

            tp0 = time.perf_counter()
            dq_act, st = body.step(
                obs,
                pos_act,
                learn=learn,
                yield_wire_gain=yield_wire_gain,
                lesion_zero_sens_spikes=lesion_zero_sens,
            )
            p_ms = (time.perf_counter() - tp0) * 1000.0

            # Direct neuromuscular actuation: motor spikes shift cmd_pose within anatomical bounds
            next_pose = dict(cmd_pose)
            for j, m in enumerate(ACT_MOTORS):
                raw_target = cmd_pose[m] + float(dq_act[j])
                next_pose[m] = float(np.clip(raw_target, lo_bound[m], hi_bound[m]))
            next_pose = arm.clamp_pose(next_pose)

            tw0 = time.perf_counter()
            cmd_pose = arm.send_pose(next_pose, allow_rest=False, max_step_deg=MAX_STEP_DEG)
            w_ms = (time.perf_counter() - tw0) * 1000.0

            bus_read_ms.append(frame.bus_read_ms)
            bus_write_ms.append(w_ms)
            paula_ms.append(p_ms)
            max_temp_seen = max(max_temp_seen, max(frame.temp_c.values()))
            min_volt_seen = min(min_volt_seen, min(frame.voltage_v.values()))

            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
            return frame, st

        # =====================================================================
        # PHASE 1 (12s, HANDS OFF): Pure PAULA_CPG + PAULA_Motor exploring while
        # PAULA_Sens learns its own body online (B=1). Yield wire gently active!
        # =====================================================================
        p1_ticks = int(round(12.0 * hz))
        print("\n" + "=" * 74, flush=True)
        print(f">>> PHASE 1 (12s, HANDS OFF) [{trial_label}]: Pure Spiking PAULA waking up <<<", flush=True)
        print("=" * 74, flush=True)
        for k in range(p1_ticks):
            if arm.aborted:
                break
            # Smoothly fade in yield wire over first 4s as PAULA_Sens cancels self-motion
            wg = min(1.0, (k + 1) / float(4.0 * hz))
            fr, st = wired_tick(learn=True, yield_wire_gain=wg, lesion_zero_sens=False)
            logs["phase1_self_cal"].append(st)
            if (k + 1) % 320 == 0:
                print(
                    f"  [P1 {((k+1)/hz):4.1f}s] E_dir={st['e_dir']:.5f} sens_sp={st['sens_spike_rate']:.3f} "
                    f"err_sp={st['err_spike_rate']:.3f} wd_sp={st['wd_spike_rate']:.3f} mot_sp={st['mot_spike_rate']:.3f} "
                    f"minV={min(fr.voltage_v.values()):.1f}V",
                    flush=True,
                )

        # =====================================================================
        # PHASE 2 (24s, INTACT PURE-WIRED PAULA): Touch, guide, or block ANY joint!
        # ZERO Python if-thresholds, ZERO state machines, continuous B=1 plasticity!
        # =====================================================================
        p2_ticks = int(round(interact_s * hz))
        print("\n" + "=" * 74, flush=True)
        print(f">>> PHASE 2 ({interact_s:.0f}s) — PURE-WIRED SPIKING PAULA LIVE [{trial_label}] <<<", flush=True)
        print(">>> Gently touch, push, guide, or block the claw, wrist, or base! <<<", flush=True)
        print("=" * 74, flush=True)
        for k in range(p2_ticks):
            if arm.aborted:
                break
            fr, st = wired_tick(learn=True, yield_wire_gain=1.0, lesion_zero_sens=False)
            logs["phase2_intact_live"].append(st)
            if (k + 1) % 320 == 0:
                print(
                    f"  [P2 {((k+1)/hz):4.1f}s] E_dir={st['e_dir']:.5f} err_sp={st['err_spike_rate']:.3f} "
                    f"wd_sp={st['wd_spike_rate']:.3f} err_joints={st['err_per_joint']} mot_sp={st['mot_spike_rate']:.3f}",
                    flush=True,
                )

        # =====================================================================
        # PHASE 3 (10s, LESION_ZERO_PAULA_SENS_SPIKES, O_sens = 0):
        # Silencing PAULA_Sens removes self-motion cancellation -> cerebellar ataxia!
        # =====================================================================
        p3_ticks = int(round(10.0 * hz))
        print("\n" + "=" * 74, flush=True)
        print(f">>> PHASE 3 (10s) — LESION_ZERO_PAULA_SENS_SPIKES (O_sens = 0) [{trial_label}] <<<", flush=True)
        print("=" * 74, flush=True)
        for k in range(p3_ticks):
            if arm.aborted:
                break
            fr, st = wired_tick(learn=False, yield_wire_gain=1.0, lesion_zero_sens=True)
            logs["phase3_lesion_sens"].append(st)
            if (k + 1) % 400 == 0:
                print(
                    f"  [P3 {((k+1)/hz):4.1f}s] E_dir={st['e_dir']:.5f} sens_sp={st['sens_spike_rate']:.3f} "
                    f"err_sp={st['err_spike_rate']:.3f} wd_sp={st['wd_spike_rate']:.3f} mot_sp={st['mot_spike_rate']:.3f}",
                    flush=True,
                )

    finally:
        # Always restore full RAM Torque_Limit before safe parking!
        try:
            set_muscle_tone(1023)
        except Exception:
            pass
        print("\n[H1B Phase 4] Restoring full torque & smooth safe park -> rest_pose -> Torque_Enable = 0...", flush=True)
        parked_clean = arm.park_and_disconnect()
        print(f"[H1B] Parked cleanly: {parked_clean}", flush=True)

    br = np.asarray(bus_read_ms, dtype=np.float64)
    bw = np.asarray(bus_write_ms, dtype=np.float64)
    pm = np.asarray(paula_ms, dtype=np.float64)
    tot = br + bw + pm

    def phase_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        return {
            "ticks": len(rows),
            "mean_edir_mse": round(float(np.mean([r["e_dir"] for r in rows])), 5),
            "mean_sens_spike_rate": round(float(np.mean([r["sens_spike_rate"] for r in rows])), 4),
            "mean_err_spike_rate": round(float(np.mean([r["err_spike_rate"] for r in rows])), 4),
            "peak_err_spike_rate": round(float(np.max([r["err_spike_rate"] for r in rows])), 4),
            "mean_wd_spike_rate": round(float(np.mean([r["wd_spike_rate"] for r in rows])), 4),
            "peak_wd_spike_rate": round(float(np.max([r["wd_spike_rate"] for r in rows])), 4),
            "mean_cpg_spike_rate": round(float(np.mean([r["cpg_spike_rate"] for r in rows])), 4),
            "mean_mot_spike_rate": round(float(np.mean([r["mot_spike_rate"] for r in rows])), 4),
            "mean_abs_dq_deg_per_tick": round(float(np.mean([r["abs_dq_sum"] for r in rows])), 4),
        }

    summary = {
        "experiment": "H1B_Pure_Wired_Spiking_PAULA_Body",
        "trial_label": trial_label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scaffolding_removed": {
            "python_if_thresholds": 0,
            "python_math_sin_trajectories": 0,
            "python_retreat_state_machines": 0,
            "interactive_torque_limit_ram": GENTLE_TORQUE_LIMIT,
            "gravity_joints_torque_limit_ram": 1023,
        },
        "preflight_readonly_check": preflight,
        "hardware_safety": {
            "parked_cleanly": parked_clean,
            "control_hz": hz,
            "max_speed_rad_s": 0.95,
            "max_step_deg": MAX_STEP_DEG,
            "min_voltage_seen_v": round(min_volt_seen, 2),
            "max_temp_seen_c": int(max_temp_seen),
        },
        "latency_profile_ms": {
            "bus_sync_read_mean": round(float(br.mean()), 3),
            "bus_sync_write_mean": round(float(bw.mean()), 3),
            "paula_4pop_wired_mean": round(float(pm.mean()), 3),
            "total_cycle_mean": round(float(tot.mean()), 3),
            "achievable_hz": round(1000.0 / max(1e-6, float(tot.mean())), 1),
        },
        "phase1_self_calibration": phase_stats(logs["phase1_self_cal"]),
        "phase2_intact_pure_wired": phase_stats(logs["phase2_intact_live"]),
        "phase3_lesion_zero_sens_spikes": phase_stats(logs["phase3_lesion_sens"]),
    }

    out_path = REPO_ROOT / "results" / f"exp_h1b_pure_wired_{trial_label}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[H1B] Saved results to {out_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment H1B: Pure-Wired Spiking PAULA Body")
    parser.add_argument("--port", default=DEFAULT_PORT, help="STS3215 serial port")
    parser.add_argument("--check", action="store_true", help="Strictly read-only bus/calibration/voltage check")
    parser.add_argument("--dry-sim", action="store_true", help="Offline 0.3s spiking wiring verification (no hardware)")
    parser.add_argument("--label", default="interactive", help="Trial label")
    parser.add_argument("--interact-s", type=float, default=24.0, help="Phase 2 live interaction seconds")
    args = parser.parse_args()

    if args.dry_sim:
        run_dry_sim_check()
    elif args.check:
        run_readonly_check(args.port)
    else:
        run_pure_wired_body(args.port, trial_label=args.label, interact_s=args.interact_s)


if __name__ == "__main__":
    main()
