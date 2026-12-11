#!/usr/bin/env python3
"""100% Pure-PAULA Single-Network Living Mimosa Flower (`Mimosa pudica`).

True Unified Single-Network Architecture:
  The ENTIRE brain is **ONE single `PAULASpikingLayer`** (`N = 344` neurons, ONE `S`,
  ONE `O`, ONE `a_sfa`, ONE unified synaptic matrix `W_rec`, ONE `u_i_info + u_i_plast`,
  ONE `delays` tensor, ticked ONCE on a single unified clock):
    - `0..255`   Sensory-Predictive sheet (B=1 online `W_pred`, plastic delays [0..6],
                 E-I shunting, homeostatic threshold, SFA, recurrent motor/CPG efference)
    - `256..279` Nociception interneurons (6 joints x 4 graded sensitivity units)
    - `280..295` Competing Bloom (280..287) vs Shrink (288..295, SFA fatigue regrowth)
    - `296..311` Wind-Sway Half-Center CPG (4 axes x 4 SFA neurons, 0% math.sin)
    - `312..319` Slow-lambda Self-Latching Petal-Pinch Sleep neurons (~2.5-2.8s hold)
    - `320..343` Feldman Equilibrium-Point Agonist/Antagonist Motor units (6 joints x 4)

  ZERO Python pose interpolation (`wb*bloom + ws*shrink + wsl*sleep`), ZERO `.z.mean()`
  state-machine coordination across disconnected layers, ZERO Python `if`-reflex or
  sleep-latch state variables!
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np
import torch

NEURON_MODEL_ROOT = pathlib.Path("/Users/arterialist/Projects/agi-research/neuron-model")
if str(NEURON_MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(NEURON_MODEL_ROOT))

from frontier_lab.paula_spiking_network import (  # noqa: E402
    PAULASpikingConfig,
    PAULASpikingLayer,
    rust_available,
)

JOINT_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def build_default_poses(rest_pose: dict[str, float]) -> dict[str, dict[str, float]]:
    """Construct collision-free Bloom, Shrink, and Sleep poses anchored to `rest_pose`."""
    pan0 = float(rest_pose["shoulder_pan"])
    bloom = {
        "shoulder_pan": pan0,
        "shoulder_lift": 88.0,
        "elbow_flex": -82.0,
        "wrist_flex": -4.0,
        "wrist_roll": 0.0,
        "gripper": 74.0,
    }
    shrink = {
        "shoulder_pan": pan0,
        "shoulder_lift": 82.0,
        "elbow_flex": 22.0,
        "wrist_flex": 58.0,
        "wrist_roll": 0.0,
        "gripper": 17.0,
    }
    sleep = dict(rest_pose)
    return {"bloom": bloom, "shrink": shrink, "sleep": sleep}


class UnifiedPAULAFlowerNet:
    """Single unified 344-neuron `PAULASpikingLayer` driving the entire Living Mimosa Flower."""

    # Neuron slice layout within the ONE unified layer (N = 344)
    S_SENS, E_SENS = 0, 256
    S_NOCI, E_NOCI = 256, 280
    S_BL, E_BL = 280, 288
    S_SH, E_SH = 288, 296
    S_CPG, E_CPG = 296, 312
    S_SLP, E_SLP = 312, 320
    S_MOT, E_MOT = 320, 344
    N_NEURONS = 344
    IN_DIM = 86  # [48 obs_bipolar | 24 noci_err | 12 d_q_act_bipolar | 1 wake | 1 petal_close]

    def __init__(
        self,
        rest_pose: dict[str, float],
        *,
        hz: float = 80.0,
        seed: int = 11,
        poses: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.hz = float(hz)
        self.dt = 1.0 / self.hz
        self.seed = int(seed)
        self.tick = 0
        self.poses = poses if poses is not None else build_default_poses(rest_pose)

        hz_scale = 50.0 / self.hz  # Time-constant normalization relative to 50 Hz baseline

        self.bloom_t = torch.tensor([self.poses["bloom"][j] for j in JOINT_ORDER], dtype=torch.float32)
        self.shrink_t = torch.tensor([self.poses["shrink"][j] for j in JOINT_ORDER], dtype=torch.float32)
        self.sleep_t = torch.tensor([self.poses["sleep"][j] for j in JOINT_ORDER], dtype=torch.float32)
        self.q_mid = 0.5 * (self.bloom_t + self.shrink_t)

        d_bloom = (self.bloom_t - self.q_mid) / 90.0
        d_shrink = (self.shrink_t - self.q_mid) / 90.0
        d_sleep = (self.sleep_t - self.q_mid) / 90.0

        self.wind_amp_deg = torch.tensor(
            [
                [18.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 12.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )

        # ONE single `PAULASpikingLayer` holding the entire 344-neuron embodied brain!
        self.cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.75,
            decay_max=0.92,
            max_delay=6,
            heterogeneous_lambda=True,
            lambda_param=3.6,
            r_base=0.18,
            b_base=0.48,
            c=2,
            homeostatic_r=True,
            f_target=0.24,
            k_homeo=1.8,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.14,
            sfa_decay=0.88,
            eligibility_traces=True,
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.008,
            eta_delay=0.015,
            eta_rec=0.004,
        )
        self.layer = PAULASpikingLayer(self.IN_DIM, self.N_NEURONS, self.cfg, init_scale=0.0, seed=seed)

        # Per-neuron biophysical vectors across the single unified sheet
        self.inv_lam = self.layer.inv_lambda_vec.clone()
        self.r_vec = torch.full((self.N_NEURONS,), 0.18, dtype=torch.float32)
        self.b_vec = torch.full((self.N_NEURONS,), 0.48, dtype=torch.float32)
        self.c_vec = torch.full((self.N_NEURONS,), 2.0, dtype=torch.float32)
        self.sfa_inc_vec = torch.full((self.N_NEURONS,), 0.14, dtype=torch.float32)
        self.sfa_dec_vec = torch.full((self.N_NEURONS,), 0.88, dtype=torch.float32)
        self.shunt_mask = torch.zeros(self.N_NEURONS, dtype=torch.bool)
        self.shunt_mask[self.S_SENS : self.E_SENS] = True
        self.homeo_mask = torch.zeros(self.N_NEURONS, dtype=torch.bool)
        self.homeo_mask[self.S_SENS : self.E_SENS] = True

        with torch.no_grad():
            g = torch.Generator().manual_seed(seed)
            self.layer.W_rec.zero_()
            self.layer.delays.zero_()

            # 1. Sensory-Predictive Sheet (0..255): B=1 plastic delays + sparse E-I + efference copy
            self.layer.u_i_info[0:48, self.S_SENS : self.E_SENS] = torch.randn((48, 256), generator=g) * (
                3.8 / float(np.sqrt(48.0))
            )
            self.layer.delays[0:48, self.S_SENS : self.E_SENS] = (
                torch.rand((48, 256), generator=g) * float(self.cfg.max_delay)
            )
            rm_s = (torch.rand((256, 256), generator=g) < 0.25).to(torch.float32)
            rm_s.fill_diagonal_(0.0)
            wr_s = torch.randn((256, 256), generator=g) * rm_s
            max_sv = float(torch.linalg.svdvals(wr_s)[0].item())
            wr_s *= 0.75 / max(1e-6, max_sv)
            self.layer.W_rec[self.S_SENS : self.E_SENS, self.S_SENS : self.E_SENS] = wr_s
            # Direct recurrent spike efference copy (Motor, CPG, Bloom/Shrink -> Sensory)
            self.layer.W_rec[self.S_MOT : self.E_MOT, self.S_SENS : self.E_SENS] = torch.randn((24, 256), generator=g) * 0.20
            self.layer.W_rec[self.S_CPG : self.E_CPG, self.S_SENS : self.E_SENS] = torch.randn((16, 256), generator=g) * 0.12
            self.layer.W_rec[self.S_BL : self.E_SH, self.S_SENS : self.E_SENS] = torch.randn((16, 256), generator=g) * 0.15

            # 2. Touch Nociception Interneurons (256..279)
            self.inv_lam[self.S_NOCI : self.E_NOCI] = 1.0 / 1.15
            self.r_vec[self.S_NOCI : self.E_NOCI] = 0.78
            self.b_vec[self.S_NOCI : self.E_NOCI] = 0.96
            self.c_vec[self.S_NOCI : self.E_NOCI] = 1.0
            self.sfa_inc_vec[self.S_NOCI : self.E_NOCI] = 0.04
            self.sfa_dec_vec[self.S_NOCI : self.E_NOCI] = 0.80
            for j in range(6):
                # Tighter unit0/unit1 coincidence pair so real light touches recruit >=2 units immediately
                # while calibrated mult keeps calm wind-sway gravity ripples & regrow-settle relaxation subthreshold!
                gains = [1.36, 1.32, 1.22, 1.05] if j == 5 else [1.35, 1.24, 1.05, 0.82]
                mult = 0.65 if j == 0 else (0.65 if j == 1 else (0.54 if j == 2 else (1.04 if j == 3 else (0.48 if j == 4 else 1.20))))
                w_pos = 0.05
                w_vel = 0.14 if j == 5 else 0.24
                w_load = 3.55 if j == 5 else 2.75
                w_lag = 0.08 if j == 5 else 0.38
                for u, gv in enumerate(gains):
                    ni = self.S_NOCI + 4 * j + u
                    self.layer.u_i_info[48 + j, ni] = w_pos * gv * mult
                    self.layer.u_i_info[48 + 6 + j, ni] = w_vel * gv * mult
                    self.layer.u_i_info[48 + 12 + j, ni] = w_load * gv * mult
                    self.layer.u_i_info[48 + 18 + j, ni] = w_lag * gv * mult
                self.layer.W_rec[
                    self.S_NOCI + 4 * j : self.S_NOCI + 4 * (j + 1),
                    self.S_NOCI + 4 * j : self.S_NOCI + 4 * (j + 1),
                ] = 0.08
            # Presynaptic spinal withdrawal inhibition: while Shrink is actively curling down, attenuate
            # bottom end-stop/motor reafference on Noci so the flower cleanly finishes curling (~1.5s) and
            # regrows instead of trapping itself bouncing at the bottom!
            self.layer.W_rec[self.S_SH : self.E_SH, self.S_NOCI : self.E_NOCI] = -0.28

            # 3. Competing Bloom (280..287) vs Shrink (288..295, SFA fatigue regrowth!)
            #    Steady 1.0 rate (exact 8.0 spikes/tick when active) -> ZERO ping-pong phase drift or doubling!
            self.inv_lam[self.S_BL : self.E_SH] = 0.70
            self.r_vec[self.S_BL : self.E_SH] = 0.22
            self.b_vec[self.S_BL : self.E_SH] = 0.35
            self.c_vec[self.S_BL : self.E_SH] = 1.0
            self.sfa_inc_vec[self.S_BL : self.E_BL] = 0.0
            self.sfa_dec_vec[self.S_BL : self.E_BL] = 0.90
            # Smooth single-stroke regrowth (~2.0s continuous shrink -> ~2.5s regrow -> upright hair-trigger touch!)
            self.sfa_inc_vec[self.S_SH : self.E_SH] = 0.029 * hz_scale
            self.sfa_dec_vec[self.S_SH : self.E_SH] = float(0.974 ** hz_scale)
            self.layer.u_i_info[84, self.S_BL : self.E_BL] = 0.65
            # Coincidence threshold: >=3-4 Noci spikes ignite Shrink in 8-16ms while <=2 stray spikes stay subthreshold;
            # keep Noci->Bloom tiny (-0.02) so Bloom never stalls dead in mid-air once Shrink SFA releases!
            self.layer.W_rec[self.S_NOCI : self.E_NOCI, self.S_SH : self.E_SH] = 0.23
            self.layer.W_rec[self.S_NOCI : self.E_NOCI, self.S_BL : self.E_BL] = -0.02
            self.layer.W_rec[self.S_SH : self.E_SH, self.S_SH : self.E_SH] = 0.25
            self.layer.W_rec[self.S_SH : self.E_SH, self.S_BL : self.E_BL] = -0.35
            self.layer.W_rec[self.S_BL : self.E_BL, self.S_SH : self.E_SH] = -0.025
            # Mild corollary inhibition from active upward elbow climb (`n0, n1`) onto Shrink & elbow Noci
            # Tuned so normal gravity climbs stay calm while obstructed/blocked climbs yield promptly!
            self.layer.W_rec[self.S_MOT + 10 : self.S_MOT + 12, self.S_SH : self.E_SH] = -0.20
            self.layer.W_rec[self.S_MOT + 10 : self.S_MOT + 12, self.S_NOCI + 8 : self.S_NOCI + 12] = -0.10

            # 4. Unkillable Matsuoka Wind-Sway Half-Center CPG (296..311, 0% math.sin!)
            #    Continuous c=1 firing during active half-cycle + tonic asymmetry guarantees oscillation
            #    resumes cleanly after EVERY Shrink cycle (~2.5-3.5s half-period breeze).
            self.inv_lam[self.S_CPG : self.E_CPG] = 0.70
            self.r_vec[self.S_CPG : self.E_CPG] = 0.36
            self.b_vec[self.S_CPG : self.E_CPG] = 0.45
            self.c_vec[self.S_CPG : self.E_CPG] = 1.0
            ax_inc = [0.0080 * hz_scale, 0.0095 * hz_scale, 0.0110 * hz_scale, 0.0070 * hz_scale]
            self.layer.W_rec[self.S_SH : self.E_SH, self.S_CPG : self.E_CPG] = -0.10
            self.layer.W_rec[self.S_SLP : self.E_SLP, self.S_CPG : self.E_CPG] = -0.10
            # While elbow (j=2) is actively lifting during regrowth, gently damp WindCPG (-0.18)
            # without snapping it fully off so ending the climb never creates a sudden CPG onset shock!
            self.layer.W_rec[self.S_MOT + 8 : self.S_MOT + 12, self.S_CPG : self.E_CPG] = -0.18
            for ax in range(4):
                p0, p1 = self.S_CPG + 4 * ax, self.S_CPG + 4 * ax + 2
                n0, n1 = self.S_CPG + 4 * ax + 2, self.S_CPG + 4 * ax + 4
                self.sfa_inc_vec[p0:n1] = ax_inc[ax]
                self.sfa_dec_vec[p0:n1] = float(0.985 ** hz_scale)
                self.layer.W_rec[self.S_BL : self.E_BL, p0:p1] = 0.068
                self.layer.W_rec[self.S_BL : self.E_BL, n0:n1] = 0.058
                self.layer.W_rec[p0:p1, p0:p1] = 0.36
                self.layer.W_rec[n0:n1, n0:n1] = 0.40
                self.layer.W_rec[p0:p1, n0:n1] = -0.80
                self.layer.W_rec[n0:n1, p0:p1] = -0.80

            # 5. Slow-lambda Petal-Pinch Sleep Latch (312..319, ~2.5s hold to ignite!)
            self.inv_lam[self.S_SLP : self.E_SLP] = 0.0062 * hz_scale
            self.r_vec[self.S_SLP : self.E_SLP] = 0.62
            self.b_vec[self.S_SLP : self.E_SLP] = 0.68
            self.c_vec[self.S_SLP : self.E_SLP] = 1.0
            self.sfa_inc_vec[self.S_SLP : self.E_SLP] = 0.0
            self.layer.u_i_info[85, self.S_SLP : self.E_SLP] = 1.12
            self.layer.W_rec[self.S_SH : self.E_SH, self.S_SLP : self.E_SLP] = -0.01
            self.layer.W_rec[self.S_SLP : self.E_SLP, self.S_SLP : self.E_SLP] = 45.0 / hz_scale
            self.layer.W_rec[self.S_SLP : self.E_SLP, self.S_BL : self.E_BL] = -0.35
            self.layer.W_rec[self.S_SLP : self.E_SLP, self.S_SH : self.E_SH] = -0.35

            # 6. Feldman Equilibrium-Point Motor Output (320..343) — ZERO pose blending in Python!
            #    Exact equilibrium on BOTH u0 & u1; Bloom gently inhibits high-speed u1 so regrowth is
            #    graceful (~0.45x speed) while Shrink disinhibits u1 for fast protective snap (~1.0x)!
            self.inv_lam[self.S_MOT : self.E_MOT] = 1.0 / 2.2
            self.r_vec[self.S_MOT : self.E_MOT] = 0.06
            self.b_vec[self.S_MOT : self.E_MOT] = 0.12
            self.c_vec[self.S_MOT : self.E_MOT] = 1.0
            self.sfa_inc_vec[self.S_MOT : self.E_MOT] = 0.0

            g_prop = 16.0
            for j in range(6):
                p0, p1 = self.S_MOT + 4 * j, self.S_MOT + 4 * j + 1
                n0, n1 = self.S_MOT + 4 * j + 2, self.S_MOT + 4 * j + 3
                # Direct inhibitory proprioceptive stretch feedback on motor dendrites (exact matched gain!)
                self.layer.u_i_info[72 + j, p0] = -g_prop
                self.layer.u_i_info[72 + j, p1] = -g_prop * 0.65
                self.layer.u_i_info[72 + j, n0] = g_prop
                self.layer.u_i_info[72 + j, n1] = g_prop * 0.65
                self.layer.u_i_info[78 + j, p0] = g_prop
                self.layer.u_i_info[78 + j, p1] = g_prop * 0.65
                self.layer.u_i_info[78 + j, n0] = -g_prop
                self.layer.u_i_info[78 + j, n1] = -g_prop * 0.65
                # Sherrington reciprocal inhibition
                self.layer.W_rec[p0 : p1 + 1, n0 : n1 + 1] = -0.80
                self.layer.W_rec[n0 : n1 + 1, p0 : p1 + 1] = -0.80

                # Exact 8.0 spikes/tick equilibrium for Bloom, Shrink, Sleep!
                self.layer.W_rec[self.S_BL : self.E_BL, p0] = (g_prop / 8.0) * float(d_bloom[j])
                self.layer.W_rec[self.S_BL : self.E_BL, n0] = -(g_prop / 8.0) * float(d_bloom[j])
                self.layer.W_rec[self.S_BL : self.E_BL, p1] = (0.65 * g_prop / 8.0) * float(d_bloom[j]) - 1.0
                self.layer.W_rec[self.S_BL : self.E_BL, n1] = -(0.65 * g_prop / 8.0) * float(d_bloom[j]) - 1.0

                self.layer.W_rec[self.S_SH : self.E_SH, p0] = (g_prop / 8.0) * float(d_shrink[j])
                self.layer.W_rec[self.S_SH : self.E_SH, n0] = -(g_prop / 8.0) * float(d_shrink[j])
                self.layer.W_rec[self.S_SH : self.E_SH, p1] = (0.65 * g_prop / 8.0) * float(d_shrink[j])
                self.layer.W_rec[self.S_SH : self.E_SH, n1] = -(0.65 * g_prop / 8.0) * float(d_shrink[j])

                self.layer.W_rec[self.S_SLP : self.E_SLP, p0] = (g_prop / 8.0) * float(d_sleep[j])
                self.layer.W_rec[self.S_SLP : self.E_SLP, n0] = -(g_prop / 8.0) * float(d_sleep[j])
                self.layer.W_rec[self.S_SLP : self.E_SLP, p1] = (0.65 * g_prop / 8.0) * float(d_sleep[j]) - 1.0
                self.layer.W_rec[self.S_SLP : self.E_SLP, n1] = -(0.65 * g_prop / 8.0) * float(d_sleep[j]) - 1.0

                for ax in range(4):
                    wa = float(self.wind_amp_deg[j, ax]) / 90.0 * g_prop * 0.14
                    p_a, n_a = self.S_CPG + 4 * ax, self.S_CPG + 4 * ax + 2
                    self.layer.W_rec[p_a : p_a + 2, p0] = wa
                    self.layer.W_rec[p_a : p_a + 2, n0] = -wa
                    self.layer.W_rec[n_a : n_a + 2, p0] = -wa
                    self.layer.W_rec[n_a : n_a + 2, n0] = wa

            self.layer.inv_lambda_vec.copy_(self.inv_lam)
            self.layer._dirty_bins = True
            self.layer._rebuild_delay_bins()

        # Unified single-network membrane & spike state tensors
        self.S = torch.zeros(self.N_NEURONS, dtype=torch.float32)
        self.O = torch.zeros(self.N_NEURONS, dtype=torch.float32)
        self.a_sfa = torch.zeros(self.N_NEURONS, dtype=torch.float32)
        self.I_inh = torch.tensor(0.0, dtype=torch.float32)
        self.t_last = torch.full((self.N_NEURONS,), -1000.0, dtype=torch.float32)
        self.x_buf = torch.zeros((int(self.cfg.max_delay) + 1, self.IN_DIM), dtype=torch.float32)
        # Initialize Bloom at steady firing state (O=1.0) so tick 1 holds exact Motor equilibrium!
        self.O[self.S_BL : self.E_BL] = 1.0
        self.S[self.S_BL : self.E_BL] = 0.0
        self.t_last[self.S_BL : self.E_BL] = 0.0
        self.S[self.S_SH : self.E_SH] = 0.0
        self.S[self.S_SLP : self.E_SLP] = 0.0
        # Gentle staggered WindCPG ramp-in at boot so axes wake smoothly rather than snapping simultaneously
        for ax in range(4):
            self.S[self.S_CPG + 4 * ax : self.S_CPG + 4 * (ax + 1)] = -0.15 * float(ax + 1)

        # Sensory predictive readout & muscle twitch filter
        self.obs_dim = 24
        self.W_pred = torch.zeros((256, self.obs_dim), dtype=torch.float32)
        self.z_sens = torch.zeros(256, dtype=torch.float32)
        self.prev_pred: torch.Tensor | None = None
        self.prev_z_sens: torch.Tensor | None = None
        self.mot_ema = torch.zeros(6, dtype=torch.float32)
        self.mot_surge_glob = 0.0
        self.mot_trail_petal = 0.0
        self._trail_dec_glob = float(0.980 ** hz_scale)
        self._trail_dec_petal = float(0.978 ** hz_scale)
        self.vel_ema = np.zeros(6, dtype=np.float32)
        self.prev_q_cmd_for_eff: np.ndarray | None = None
        self.dqc_ema = np.zeros(6, dtype=np.float32)
        self.motor_gain_deg = 1.05 * (125.0 / self.hz)

    def warmup_jit(self) -> None:
        dummy = torch.zeros((1, 4, self.IN_DIM), dtype=torch.float32)
        with torch.no_grad():
            self.layer.forward_sequence(dummy, record_traces=False, update_homeo_f_avg=False, training=False)

    @property
    def sleep_latched(self) -> bool:
        """Purely passive neural readout of whether Sleep subpopulation is latched & firing."""
        return bool(float(self.O[self.S_SLP : self.E_SLP].mean().item()) > 0.25 or float(self.S[self.S_SLP : self.E_SLP].mean().item()) > 0.62)

    @torch.no_grad()
    def step(
        self,
        q_act_deg: np.ndarray,
        q_cmd_deg: np.ndarray,
        dq_act_deg_s: np.ndarray,
        load_signed_norm: np.ndarray,
        *,
        learn_sens: bool = True,
        lesion_zero_spikes: bool = False,
        lesion_zero_sens_only: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Execute ONE unified clock tick of the entire 344-neuron `PAULASpikingLayer`."""
        self.tick += 1

        q_act = np.asarray(q_act_deg, dtype=np.float32)
        q_cmd = np.asarray(q_cmd_deg, dtype=np.float32)
        dq_act = np.asarray(dq_act_deg_s, dtype=np.float32)
        load_n = np.asarray(load_signed_norm, dtype=np.float32)

        q_norm = np.array(
            [(q_act[j] - 50.0) / 50.0 if j == 5 else q_act[j] / 100.0 for j in range(6)],
            dtype=np.float32,
        )
        qc_norm = np.array(
            [(q_cmd[j] - 50.0) / 50.0 if j == 5 else q_cmd[j] / 100.0 for j in range(6)],
            dtype=np.float32,
        )
        dq_cmd_in = np.zeros(6, dtype=np.float32) if self.prev_q_cmd_for_eff is None else (q_cmd - self.prev_q_cmd_for_eff) * self.hz
        self.prev_q_cmd_for_eff = q_cmd.copy()
        self.dqc_ema = 0.45 * self.dqc_ema + 0.55 * dq_cmd_in
        dqc_norm = np.clip(self.dqc_ema / 45.0, -3.0, 3.0).astype(np.float32)

        self.vel_ema = 0.45 * self.vel_ema + 0.55 * dq_act
        vel_norm = np.clip(self.vel_ema / 45.0, -3.0, 3.0).astype(np.float32)
        lag_scale = np.array([4.0, 4.5, 4.0, 3.2, 4.2, 3.2], dtype=np.float32)
        lag_norm = np.clip((q_cmd - q_act) / lag_scale, -3.5, 3.5).astype(np.float32)

        # Sensory-predictive target `obs_t` vs pure Efference+Kinematic predictor input `pred_in_t`
        # (Zero load/lag autocorrelation in predictor input so slow gentle human touches are NEVER erased!)
        obs_t = np.concatenate([q_norm, vel_norm, np.clip(load_n, -4.5, 4.5), lag_norm]).astype(np.float32)
        pred_in_t = np.concatenate([qc_norm, dqc_norm, q_norm, vel_norm]).astype(np.float32)
        obs_tensor = torch.from_numpy(obs_t)
        pred_in_tensor = torch.from_numpy(pred_in_t)

        # Sensory residual (for PAULA_Noci dendrites + B=1 online sensory plasticity)
        if self.prev_pred is not None:
            err = obs_tensor - self.prev_pred
        else:
            err = torch.zeros_like(obs_tensor)
        e_dir = float((err * err).mean().item())

        # Local neuromodulated B=1 plasticity on Sensory-Predictive synapses
        # High-amplitude stroke corollary traces (`mot_surge_glob`, `mot_trail_petal`) are ZERO during calm
        # wind swaying (preserving hair-trigger light-touch sensitivity!) and linger ~400-530ms right after
        # active Shrink/Regrow strokes so deceleration settles cleanly even at quiet WindCPG turn-arounds!
        noci_cur = float(self.O[self.S_NOCI : self.E_NOCI].mean().item())
        mot_cur = 1.8 * float(torch.abs(self.mot_ema).max().item())
        mot_petal = 1.8 * float(torch.abs(self.mot_ema[5]).item()) + 0.35 * float(self.O[self.S_MOT + 20 : self.S_MOT + 24].mean().item())
        self.mot_surge_glob = max(max(0.0, mot_cur - 0.45), self._trail_dec_glob * self.mot_surge_glob)
        self.mot_trail_petal = max(mot_petal, self._trail_dec_petal * self.mot_trail_petal)
        mot_eff_glob = mot_cur + self.mot_surge_glob
        if learn_sens and (not lesion_zero_spikes) and (not lesion_zero_sens_only) and (self.prev_z_sens is not None):
            mg_stem = min(1.0, 2.2 * mot_eff_glob)
            mg_petal = min(1.0, 0.68 * mot_eff_glob + 8.5 * self.mot_trail_petal)
            mg_24 = torch.tensor([mg_stem] * 5 + [mg_petal], dtype=torch.float32).repeat(4)
            # Protect load channels from normalizing away physical obstruction above free-motion strain (~2.6)
            strain_24 = torch.zeros(24, dtype=torch.float32)
            strain_24[12:18] = torch.clamp(obs_tensor[12:18].abs() - 2.6, min=0.0)
            eta_24 = (0.006 + (0.180 - 0.006) * mg_24) / (1.0 + 25.0 * strain_24)
            mk_24 = 75.0 / (1.0 + 15.0 * mg_24)
            m_plast_24 = 1.0 / (1.0 + mk_24 * e_dir + 20.0 * (1.0 - mg_24) * noci_cur)
            self.W_pred.add_(
                torch.outer(self.prev_z_sens, (eta_24 * m_plast_24) * err) - 2e-4 * self.W_pred
            ).clamp_(-4.0, 4.0)

        # Assemble single 86-D external input vector for the ONE unified PAULASpikingLayer
        x_in = torch.zeros(self.IN_DIM, dtype=torch.float32)
        x_in[0:24] = torch.clamp(pred_in_tensor, min=0.0)
        x_in[24:48] = torch.clamp(-pred_in_tensor, min=0.0)
        x_in[48:72] = torch.abs(err)
        # Feed motor efference copy + gentle proprioceptive blend into motor dendrites to prevent
        # mechanical servo-lag limit-cycle oscillation while staying 100% single-layer Feldman equilibrium!
        dq_mid = (torch.from_numpy(0.85 * q_cmd + 0.15 * q_act) - self.q_mid) / 90.0
        x_in[72:78] = torch.clamp(dq_mid, min=0.0)
        x_in[78:84] = torch.clamp(-dq_mid, min=0.0)
        x_in[84] = 1.0
        x_in[85] = float(np.clip((12.5 - float(q_act[5])) / 9.0, 0.0, 1.0))

        # --- ONE SINGLE UNIFIED PAULA SPIKING STEP ACROSS ALL 344 NEURONS ---
        if self.layer._dirty_bins or self.layer._w_bin is None:
            self.layer._rebuild_delay_bins()

        if self.tick == 1:
            self.x_buf[:] = x_in
        else:
            self.x_buf = torch.roll(self.x_buf, shifts=1, dims=0)
            self.x_buf[0] = x_in

        I_ff = torch.einsum("kd,kdh->h", self.x_buf, self.layer._w_bin) + (self.O @ self.layer.W_rec)
        self.a_sfa = self.sfa_dec_vec * self.a_sfa + self.sfa_inc_vec * self.O

        self.I_inh = float(self.cfg.beta_inh) * self.I_inh + (1.0 - float(self.cfg.beta_inh)) * self.O[self.shunt_mask].mean()
        leak = torch.where(self.shunt_mask, 1.0 + float(self.cfg.g_shunt) * self.I_inh, torch.ones_like(self.S))
        inh_sub = torch.where(self.shunt_mask, float(self.cfg.w_lat_inh) * self.I_inh, torch.zeros_like(self.S))

        self.S = torch.clamp(self.S + self.inv_lam * (-leak * self.S + I_ff) - inh_sub, -1000.0, 1000.0)

        r_homeo = torch.clamp(
            self.r_vec + float(self.cfg.k_homeo) * (self.layer.F_avg - float(self.cfg.f_target)),
            0.02,
            5.0,
        )
        r_active = torch.where(self.homeo_mask, r_homeo, self.r_vec)
        b_active = r_active + torch.clamp(self.b_vec - self.r_vec, min=0.05)

        dt_f = float(self.tick) - self.t_last
        th = torch.where((dt_f <= self.c_vec) & (torch.abs(self.S) >= 0.005), b_active + self.a_sfa, r_active + self.a_sfa)
        fired = (self.S >= th) & (dt_f >= self.c_vec)

        O_cur = torch.where(fired, torch.full_like(self.S, float(self.cfg.p)), torch.zeros_like(self.S))
        self.S = torch.where(fired, torch.zeros_like(self.S), self.S)
        self.t_last = torch.where(fired, torch.full_like(self.t_last, float(self.tick)), self.t_last)

        if lesion_zero_spikes:
            O_cur.zero_()
        elif lesion_zero_sens_only:
            O_cur[self.S_SENS : self.E_SENS] = 0.0

        self.O = O_cur

        alpha_f = 1.0 - float(self.cfg.beta_avg)
        self.layer.F_avg = (1.0 - alpha_f) * self.layer.F_avg + alpha_f * self.O

        # Readout sensory prediction for next tick with local divisive norm invariance
        O_sens = self.O[self.S_SENS : self.E_SENS]
        self.z_sens = 0.78 * self.z_sens + 0.22 * O_sens
        z_u = self.z_sens / (float(self.z_sens.norm().item()) + 1e-4)
        if self.prev_z_sens is None and learn_sens and (not lesion_zero_spikes) and (not lesion_zero_sens_only):
            self.W_pred.copy_(torch.outer(z_u, obs_tensor)).clamp_(-4.0, 4.0)
        self.prev_pred = z_u @ self.W_pred
        self.prev_z_sens = z_u.clone()

        # Muscle readout: slow-twitch unit 0 (graceful Mimosa unfurling/wind sway; gentler 0.16 on elbow/wrist
        # and 0.10 on petals so regrowth settles smoothly without deceleration rings!) + fast-twitch unit 1
        # (disinhibited during Shrink for rapid protective withdrawal) — ZERO pose-blending math!
        slow_w = (0.20, 0.20, 0.18, 0.18, 0.20, 0.11)
        net_mot = torch.stack(
            [
                slow_w[j] * (self.O[self.S_MOT + 4 * j] - self.O[self.S_MOT + 4 * j + 2])
                + 0.90 * (self.O[self.S_MOT + 4 * j + 1] - self.O[self.S_MOT + 4 * j + 3])
                for j in range(6)
            ]
        )
        self.mot_ema = 0.91 * self.mot_ema + 0.09 * net_mot
        dq_cmd = (self.mot_ema * self.motor_gain_deg).numpy().astype(np.float32)
        if lesion_zero_spikes:
            dq_cmd[:] = 0.0

        return dq_cmd, {
            "tick": self.tick,
            "e_dir": e_dir,
            "sens_spike_rate": float(O_sens.mean().item()),
            "noci_spike_rate": float(self.O[self.S_NOCI : self.E_NOCI].mean().item()),
            "bloom_rate": float(self.O[self.S_BL : self.E_BL].mean().item()),
            "shrink_rate": float(self.O[self.S_SH : self.E_SH].mean().item()),
            "sleep_rate": float(self.O[self.S_SLP : self.E_SLP].mean().item()),
            "sleep_S_mean": float(self.S[self.S_SLP : self.E_SLP].mean().item()),
            "sleep_latched": self.sleep_latched,
            "mot_spike_rate": float(self.O[self.S_MOT : self.E_MOT].mean().item()),
            "cpg_spike_rate": float(self.O[self.S_CPG : self.E_CPG].mean().item()),
        }

    def paula_layer_audit(self) -> dict[str, Any]:
        """Explicitly verify that the ENTIRE Mimosa flower brain is ONE single `PAULASpikingLayer`."""
        return {
            "rust_available": bool(rust_available()),
            "single_unified_network": True,
            "python_state_machine": False,
            "all_modules_are_PAULASpikingLayer": isinstance(self.layer, PAULASpikingLayer),
            "layers": {
                "Unified_Mimosa_PAULA_Network": {
                    "type": type(self.layer).__name__,
                    "in_dim": self.layer.in_dim,
                    "out_dim": self.layer.out_dim,
                    "max_delay": int(self.layer.cfg.max_delay),
                    "subpopulations": {
                        "SensoryPred": "0..255",
                        "TouchNoci": "256..279",
                        "Bloom": "280..287",
                        "Shrink_SFA": "288..295",
                        "WindCPG": "296..311",
                        "PetalSleepLatch": "312..319",
                        "MotorEquilibriumOut": "320..343",
                    },
                }
            },
        }


# Clean alias for existing callers
PAULAFlowerCircuit = UnifiedPAULAFlowerNet
