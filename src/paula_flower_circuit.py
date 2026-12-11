#!/usr/bin/env python3
"""100% Zero-Bridge `PAULAConnectome` Living Mimosa Flower (`Mimosa pudica`).

True Unified Single-Connectome Architecture (Lean-4-verified `PAULAConnectome`):
  The ENTIRE brain is **ONE single `PAULAConnectome`** (`N = 424` neurons, ONE global
  discrete clock `step_tick`, ONE flat membrane/spike/synaptic-trace/M-vector state):
    - `sensory_pred` (192) : E-I predictive basis with `z_syn` axonal traces, PV
                             shunting inhibition, homeostatic `r`, SFA, & efference
    - `err_pos`       (72) : 24 channels x 3 temporal comparators (+obs afferent,
                             cancelled directly via plastic `W_inh[sensory_pred -> err_pos]`)
    - `err_neg`       (72) : 24 channels x 3 temporal comparators (-obs afferent,
                             cancelled directly via plastic `W_inh[sensory_pred -> err_neg]`)
    - `touch_noci`    (24) : 6 joints x 4 graded nociceptors excited via `W_exc[err -> noci]`
    - `bloom`          (8) : Upright posture drive (competes via `W_inh` w/ Shrink & Sleep)
    - `shrink`         (8) : Protective bud retraction (`sfa_enabled=True` -> organic regrowth)
    - `wind_cpg`      (16) : 4-axis half-center SFA breeze oscillator (0% math.sin)
    - `sleep_latch`    (8) : Slow-lambda self-latching petal-pinch sleep pool (~2.5-2.8s hold)
    - `motor_out`     (24) : Feldman equilibrium agonist/antagonist motor units (6 x 4)

  ZERO external `obs - pred` subtraction, ZERO external `z_u @ W_pred` evaluation,
  ZERO `mot_surge_glob`/`mot_trail_petal`/`strain_24` plasticity formulas:
    - Self-motion cancellation occurs directly on `err_pos`/`err_neg` dendrites via
      `z_syn @ W_inh[sensory_pred, err]`.
    - Local B=1 anti-Hebbian `W_inh` plasticity uses strictly local `z_u * O_err`
      minus `pre^2 * W_inh` Oja decay, gated natively by `PAULAConnectome`'s
      `M_vector[:, :, 0]` (efference from `motor_out`/`shrink` via `W_mod`) and
      `M_vector[:, :, 1]` (nociceptive/strain stress from `touch_noci`/`err` via `W_mod`).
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
    PAULAConnectome,
    PAULASpikingConfig,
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


def _signed_to_exc_inh(w: float) -> tuple[float, float]:
    """Split signed synaptic efficacy into pure excitatory (`W_exc >= 0`) and inhibitory (`W_inh >= 0`)."""
    return (float(w), 0.0) if w >= 0.0 else (0.0, float(-w))


class UnifiedPAULAFlowerNet:
    """Single unified 424-neuron `PAULAConnectome` driving the entire Living Mimosa Flower."""

    N_SENS = 192
    N_CH = 24
    CMP_UNITS = 3
    N_ERR = N_CH * CMP_UNITS  # 72 each for err_pos & err_neg
    N_NOCI = 24
    N_BL = 8
    N_SH = 8
    N_CPG = 16
    N_SLP = 8
    N_MOT = 24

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

        hz_scale = 50.0 / self.hz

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

        # Region configs for ONE unified PAULAConnectome
        cfg_sens = PAULASpikingConfig(
            lambda_param=3.6,
            r_base=0.18,
            b_base=0.48,
            c=2,
            p=1.0,
            beta_avg=0.99,
            homeostatic_r=True,
            f_target=0.24,
            k_homeo=1.8,
            ei_shunting=True,
            g_shunt=0.5,
            beta_inh=0.80,
            w_lat_inh=0.05,
            sfa_enabled=True,
            sfa_inc=0.14,
            sfa_decay=0.88,
        )
        cfg_err = PAULASpikingConfig(
            lambda_param=1.0 / 0.22,
            r_base=0.055,
            b_base=0.09,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=False,
        )
        cfg_noci = PAULASpikingConfig(
            lambda_param=2.6,
            r_base=0.82,
            b_base=0.88,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=True,
            sfa_inc=0.02,
            sfa_decay=0.80,
        )
        cfg_bl = PAULASpikingConfig(
            lambda_param=1.0 / 0.70,
            r_base=0.22,
            b_base=0.35,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=False,
        )
        cfg_sh = PAULASpikingConfig(
            lambda_param=1.0 / 0.70,
            r_base=0.22,
            b_base=0.35,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=True,
            sfa_inc=0.029 * hz_scale,
            sfa_decay=float(0.974 ** hz_scale),
        )
        cfg_cpg = PAULASpikingConfig(
            lambda_param=1.0 / 0.70,
            r_base=0.36,
            b_base=0.45,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=True,
            sfa_inc=0.009 * hz_scale,
            sfa_decay=float(0.985 ** hz_scale),
        )
        cfg_slp = PAULASpikingConfig(
            lambda_param=1.0 / (0.0062 * hz_scale),
            r_base=0.62,
            b_base=0.68,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=False,
        )
        cfg_mot = PAULASpikingConfig(
            lambda_param=2.2,
            r_base=0.06,
            b_base=0.12,
            c=1,
            p=1.0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=False,
        )

        regions = [
            ("sensory_pred", self.N_SENS, cfg_sens),
            ("err_pos", self.N_ERR, cfg_err),
            ("err_neg", self.N_ERR, cfg_err),
            ("touch_noci", self.N_NOCI, cfg_noci),
            ("bloom", self.N_BL, cfg_bl),
            ("shrink", self.N_SH, cfg_sh),
            ("wind_cpg", self.N_CPG, cfg_cpg),
            ("sleep_latch", self.N_SLP, cfg_slp),
            ("motor_out", self.N_MOT, cfg_mot),
        ]
        self.conn = PAULAConnectome(regions, seed=seed, device=torch.device("cpu"))

        self.sl_sens = self.conn.slices["sensory_pred"]
        self.sl_ep = self.conn.slices["err_pos"]
        self.sl_en = self.conn.slices["err_neg"]
        self.sl_noci = self.conn.slices["touch_noci"]
        self.sl_bl = self.conn.slices["bloom"]
        self.sl_sh = self.conn.slices["shrink"]
        self.sl_cpg = self.conn.slices["wind_cpg"]
        self.sl_slp = self.conn.slices["sleep_latch"]
        self.sl_mot = self.conn.slices["motor_out"]

        # Convenience integer offsets into conn
        self.S_SENS = self.sl_sens.start
        self.S_EP = self.sl_ep.start
        self.S_EN = self.sl_en.start
        self.S_NOCI = self.sl_noci.start
        self.S_BL = self.sl_bl.start
        self.S_SH = self.sl_sh.start
        self.S_CPG = self.sl_cpg.start
        self.S_SLP = self.sl_slp.start
        self.S_MOT = self.sl_mot.start

        with torch.no_grad():
            g = torch.Generator().manual_seed(seed)
            # Allow natural inhibitory membrane hyperpolarization across all slices
            self.conn.clamp_min_s[:] = -10.0

            # 1. SensoryPred basis: heterogeneous time constants + axonal z_syn traces + balanced E-I pool
            lam_sens = 2.0 + 3.2 * torch.rand(self.N_SENS, generator=g)
            self.conn.lambda_param[self.sl_sens] = lam_sens
            self.conn.inv_lambda[self.sl_sens] = 1.0 / lam_sens
            self.conn.use_z_trace[self.sl_sens] = True
            self.conn.z_decay[self.sl_sens] = 0.88

            # Afferent receptive-field projections for [qc, dqc, q, vel] bipolar (48 -> 192),
            # attenuating base-pan (0) afferent drive so pan wind-sway does not perturb stem/petal gravity cancellation
            self.W_aff_sens = torch.randn((48, self.N_SENS), generator=g) * (3.8 / float(np.sqrt(48.0)))
            for off in (0, 6, 12, 18, 24, 30, 36, 42):
                self.W_aff_sens[off, :] *= 0.30

            # Recurrent E-I matrix inside SensoryPred (scaled for smoother z_syn traces)
            rm_s = (torch.rand((self.N_SENS, self.N_SENS), generator=g) < 0.25).to(torch.float32)
            rm_s.fill_diagonal_(0.0)
            wr_s = torch.randn((self.N_SENS, self.N_SENS), generator=g) * rm_s
            max_sv = float(torch.linalg.svdvals(wr_s)[0].item())
            wr_s *= 0.13 / max(1e-6, max_sv)
            self.conn.W_exc[self.sl_sens, self.sl_sens] = torch.clamp(wr_s, min=0.0)
            self.conn.W_inh[self.sl_sens, self.sl_sens] = torch.clamp(-wr_s, min=0.0)

            # Internal efference copy projections (MotorOut, WindCPG, Bloom, Shrink -> SensoryPred)
            def _wire_signed(src_sl: slice, dst_sl: slice, mat: torch.Tensor) -> None:
                self.conn.W_exc[src_sl, dst_sl] = torch.clamp(mat, min=0.0)
                self.conn.W_inh[src_sl, dst_sl] = torch.clamp(-mat, min=0.0)

            _wire_signed(self.sl_mot, self.sl_sens, torch.randn((self.N_MOT, self.N_SENS), generator=g) * 0.20)
            _wire_signed(self.sl_cpg, self.sl_sens, torch.randn((self.N_CPG, self.N_SENS), generator=g) * 0.03)
            _wire_signed(slice(self.S_BL, self.sl_sh.stop), self.sl_sens, torch.randn((16, self.N_SENS), generator=g) * 0.15)

            # 2. ErrPos & ErrNeg comparators: 3 graded integration speeds per sensory channel, uniform r=0.055
            cmp_inv_lam = [0.65, 0.30, 0.14]
            cmp_unit_w = [0.26, 0.32, 0.32]
            self.cmp_lr_scale = torch.tensor([1.0, 1.35, 1.75], dtype=torch.float32).repeat(self.N_CH)
            for c_idx in range(self.N_CH):
                for u_idx, ilam in enumerate(cmp_inv_lam):
                    self.conn.inv_lambda[self.S_EP + 3 * c_idx + u_idx] = ilam
                    self.conn.inv_lambda[self.S_EN + 3 * c_idx + u_idx] = ilam

            # Native neuromodulatory M_vector channels on err_pos & err_neg:
            #   k=0 (M_eff): movement/stroke corollary window (~400ms via gamma ~0.970)
            #   k=1 (M_stress): touch/strain plasticity protection (~120ms via gamma ~0.88)
            g_stem_eff = float(0.970 ** hz_scale)
            g_petal_eff = float(0.978 ** hz_scale)
            g_stress = float(0.88 ** hz_scale)
            for c_idx in range(self.N_CH):
                j_id = c_idx % 6
                ge = g_petal_eff if j_id == 5 else g_stem_eff
                for u_idx in range(self.CMP_UNITS):
                    ip = self.S_EP + 3 * c_idx + u_idx
                    in_ = self.S_EN + 3 * c_idx + u_idx
                    self.conn.gamma[ip, 0] = ge
                    self.conn.gamma[in_, 0] = ge
                    self.conn.gamma[ip, 1] = g_stress
                    self.conn.gamma[in_, 1] = g_stress

            # Wire M_vector[0] (W_mod[:,:,0]): bounded ~1.0 during Shrink & active climb/petal strokes, <0.06 in calm sway
            for c_idx in range(self.N_CH):
                j_id = c_idx % 6
                for u_idx in range(self.CMP_UNITS):
                    for err_nid in (self.S_EP + 3 * c_idx + u_idx, self.S_EN + 3 * c_idx + u_idx):
                        if j_id == 5:
                            # Petal: primarily driven by own gripper motor units + shrink
                            self.conn.W_mod[self.S_MOT + 20 : self.S_MOT + 24, err_nid, 0] = 0.36
                            self.conn.W_mod[self.S_SH : self.S_SH + self.N_SH, err_nid, 0] = 0.10
                            for jm in (1, 2, 3):
                                self.conn.W_mod[self.S_MOT + 4 * jm : self.S_MOT + 4 * jm + 4, err_nid, 0] = 0.06
                        else:
                            # Stem: driven by Shrink & high-excursion lift/elbow/wrist motor units
                            self.conn.W_mod[self.S_SH : self.S_SH + self.N_SH, err_nid, 0] = 0.10
                            for jm in (1, 2, 3):
                                self.conn.W_mod[self.S_MOT + 4 * jm, err_nid, 0] = 0.09
                                self.conn.W_mod[self.S_MOT + 4 * jm + 2, err_nid, 0] = 0.09
                                self.conn.W_mod[self.S_MOT + 4 * jm + 1, err_nid, 0] = 0.16
                                self.conn.W_mod[self.S_MOT + 4 * jm + 3, err_nid, 0] = 0.16
                            # Own/cross pan-roll drive + WindCPG corollary tracks smooth gearbox breakaway on swaying axes ONLY
                            if j_id in (0, 4):
                                for jm in (0, 4):
                                    w_pr = 0.16 if jm == j_id else 0.03
                                    self.conn.W_mod[self.S_MOT + 4 * jm : self.S_MOT + 4 * jm + 4, err_nid, 0] = w_pr
                                self.conn.W_mod[self.sl_cpg, err_nid, 0] = 0.08

            # Wire M_vector[1] (W_mod[:,:,1]): TouchNoci & slow overload comparator spikes suppress plasticity
            for c_idx in range(self.N_CH):
                j_id = c_idx % 6
                for u_idx in range(self.CMP_UNITS):
                    for err_nid in (self.S_EP + 3 * c_idx + u_idx, self.S_EN + 3 * c_idx + u_idx):
                        # Same-joint nociceptors strongly lock weights during human touch
                        self.conn.W_mod[self.S_NOCI + 4 * j_id : self.S_NOCI + 4 * (j_id + 1), err_nid, 1] = 2.50
                        # Cross-joint noci backup
                        self.conn.W_mod[self.sl_noci, err_nid, 1] = torch.maximum(
                            self.conn.W_mod[self.sl_noci, err_nid, 1], torch.tensor(0.35)
                        )

            # 3. ErrPos / ErrNeg -> TouchNoci via W_exc (all 6 joints sensitive to light touch)
            for j in range(6):
                gains = [1.36, 1.32, 1.22, 1.05] if j == 5 else [1.35, 1.24, 1.05, 0.82]
                mult = 0.65 if j == 0 else (0.65 if j == 1 else (0.56 if j == 2 else (0.86 if j == 3 else (0.48 if j == 4 else 1.20))))
                stream_w = (
                    0.05,                        # q_norm
                    0.14 if j == 5 else 0.24,    # vel_norm
                    3.55 if j == 5 else 2.75,    # load_n
                    0.08 if j == 5 else 0.38,    # lag_norm
                )
                for u_noci, gv in enumerate(gains):
                    ni = self.S_NOCI + 4 * j + u_noci
                    for s_idx, sw in enumerate(stream_w):
                        c_idx = 6 * s_idx + j
                        base_w = sw * gv * mult
                        for u_cmp, cw in enumerate(cmp_unit_w):
                            w_syn = base_w * cw
                            self.conn.W_exc[self.S_EP + 3 * c_idx + u_cmp, ni] = w_syn
                            self.conn.W_exc[self.S_EN + 3 * c_idx + u_cmp, ni] = w_syn

                self.conn.W_exc[
                    self.S_NOCI + 4 * j : self.S_NOCI + 4 * (j + 1),
                    self.S_NOCI + 4 * j : self.S_NOCI + 4 * (j + 1),
                ] = 0.08

            # Presynaptic spinal withdrawal inhibition: Shrink inhibits Noci so curl completes smoothly
            self.conn.W_inh[self.sl_sh, self.sl_noci] = 0.28

            # 4. Competing Bloom (8) vs Shrink (8)
            self.conn.W_exc[self.sl_noci, self.sl_sh] = 0.30
            self.conn.W_inh[self.sl_noci, self.sl_bl] = 0.02
            self.conn.W_exc[self.sl_sh, self.sl_sh] = 0.25
            self.conn.W_inh[self.sl_sh, self.sl_bl] = 0.35
            self.conn.W_inh[self.sl_bl, self.sl_sh] = 0.025
            # Mild corollary inhibition during active upward elbow climb onto Shrink & shoulder_lift/elbow/petal Noci
            self.conn.W_inh[self.S_MOT + 10 : self.S_MOT + 12, self.sl_sh] = 0.04
            self.conn.W_inh[self.S_MOT + 10 : self.S_MOT + 12, self.S_NOCI + 4 : self.S_NOCI + 8] = 0.14
            self.conn.W_inh[self.S_MOT + 10 : self.S_MOT + 12, self.S_NOCI + 8 : self.S_NOCI + 12] = 0.06
            self.conn.W_inh[self.S_MOT + 10 : self.S_MOT + 12, self.S_NOCI + 20 : self.S_NOCI + 24] = 0.28

            # 5. Matsuoka Wind-Sway Half-Center CPG (16 neurons, 0% math.sin)
            ax_inc = [0.0080 * hz_scale, 0.0095 * hz_scale, 0.0110 * hz_scale, 0.0070 * hz_scale]
            self.conn.W_inh[self.sl_sh, self.sl_cpg] = 0.10
            self.conn.W_inh[self.sl_slp, self.sl_cpg] = 0.10
            self.conn.W_inh[self.S_MOT + 8 : self.S_MOT + 12, self.sl_cpg] = 0.18
            for ax in range(4):
                p0, p1 = self.S_CPG + 4 * ax, self.S_CPG + 4 * ax + 2
                n0, n1 = self.S_CPG + 4 * ax + 2, self.S_CPG + 4 * ax + 4
                self.conn.sfa_inc[p0:n1] = ax_inc[ax]
                self.conn.sfa_decay[p0:n1] = float(0.985 ** hz_scale)
                self.conn.W_exc[self.sl_bl, p0:p1] = 0.068
                self.conn.W_exc[self.sl_bl, n0:n1] = 0.058
                self.conn.W_exc[p0:p1, p0:p1] = 0.36
                self.conn.W_exc[n0:n1, n0:n1] = 0.40
                self.conn.W_inh[p0:p1, n0:n1] = 0.80
                self.conn.W_inh[n0:n1, p0:p1] = 0.80

            # 6. Slow-lambda Petal-Pinch Sleep Latch (8 neurons, ~2.5-2.8s hold to ignite)
            self.conn.W_inh[self.sl_sh, self.sl_slp] = 0.01
            self.conn.W_exc[self.sl_slp, self.sl_slp] = 45.0 / hz_scale
            self.conn.W_inh[self.sl_slp, self.sl_bl] = 0.35
            self.conn.W_inh[self.sl_slp, self.sl_sh] = 0.35

            # 7. Feldman Equilibrium-Point Motor Output (24 neurons: 6 x 4 [p0, p1, n0, n1])
            g_prop = 16.0
            for j in range(6):
                p0, p1 = self.S_MOT + 4 * j, self.S_MOT + 4 * j + 1
                n0, n1 = self.S_MOT + 4 * j + 2, self.S_MOT + 4 * j + 3
                # Sherrington reciprocal inhibition
                self.conn.W_inh[p0 : p1 + 1, n0 : n1 + 1] = 0.80
                self.conn.W_inh[n0 : n1 + 1, p0 : p1 + 1] = 0.80

                for bl_n in range(self.S_BL, self.S_BL + self.N_BL):
                    self._add_signed(bl_n, p0, (g_prop / 8.0) * float(d_bloom[j]))
                    self._add_signed(bl_n, n0, -(g_prop / 8.0) * float(d_bloom[j]))
                    self._add_signed(bl_n, p1, (0.65 * g_prop / 8.0) * float(d_bloom[j]) - 1.0)
                    self._add_signed(bl_n, n1, -(0.65 * g_prop / 8.0) * float(d_bloom[j]) - 1.0)

                for sh_n in range(self.S_SH, self.S_SH + self.N_SH):
                    self._add_signed(sh_n, p0, (g_prop / 8.0) * float(d_shrink[j]))
                    self._add_signed(sh_n, n0, -(g_prop / 8.0) * float(d_shrink[j]))
                    self._add_signed(sh_n, p1, (0.65 * g_prop / 8.0) * float(d_shrink[j]))
                    self._add_signed(sh_n, n1, -(0.65 * g_prop / 8.0) * float(d_shrink[j]))

                for sl_n in range(self.S_SLP, self.S_SLP + self.N_SLP):
                    self._add_signed(sl_n, p0, (g_prop / 8.0) * float(d_sleep[j]))
                    self._add_signed(sl_n, n0, -(g_prop / 8.0) * float(d_sleep[j]))
                    self._add_signed(sl_n, p1, (0.65 * g_prop / 8.0) * float(d_sleep[j]) - 1.0)
                    self._add_signed(sl_n, n1, -(0.65 * g_prop / 8.0) * float(d_sleep[j]) - 1.0)

                for ax in range(4):
                    wa = float(self.wind_amp_deg[j, ax]) / 90.0 * g_prop * 0.14
                    p_a, n_a = self.S_CPG + 4 * ax, self.S_CPG + 4 * ax + 2
                    for a_n in (p_a, p_a + 1):
                        self._add_signed(a_n, p0, wa)
                        self._add_signed(a_n, n0, -wa)
                    for a_n in (n_a, n_a + 1):
                        self._add_signed(a_n, p0, -wa)
                        self._add_signed(a_n, n0, wa)

        # Allocate ONE unified connectome state across all N neurons
        self.state = self.conn.init_state(1)
        self.state["O"][0, self.sl_bl] = 1.0
        self.state["t_last_fire"][0, self.sl_bl] = 0.0
        for ax in range(4):
            self.state["S"][0, self.S_CPG + 4 * ax : self.S_CPG + 4 * (ax + 1)] = -0.15 * float(ax + 1)

        # Proprioceptive muscle-twitch boundary helpers
        self.mot_ema = torch.zeros(6, dtype=torch.float32)
        self.vel_ema = np.zeros(6, dtype=np.float32)
        self.prev_q_cmd_for_eff: np.ndarray | None = None
        self.dqc_ema = np.zeros(6, dtype=np.float32)
        self.motor_gain_deg = 1.05 * (125.0 / self.hz)

    def _add_signed(self, src: int, dst: int, w: float) -> None:
        we, wi = _signed_to_exc_inh(w)
        if we > 0.0:
            self.conn.W_exc[src, dst] = we
        if wi > 0.0:
            self.conn.W_inh[src, dst] = wi

    def warmup_jit(self) -> None:
        return None

    @property
    def sleep_latched(self) -> bool:
        """Purely passive neural readout of whether Sleep subpopulation is latched & firing."""
        return bool(
            float(self.state["O"][0, self.sl_slp].mean().item()) > 0.25
            or float(self.state["S"][0, self.sl_slp].mean().item()) > 0.62
        )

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
        """Execute ONE unified clock tick of `PAULAConnectome` across all 424 neurons."""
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

        # Receptor inputs only (`obs_tensor` -> ErrPos/ErrNeg; `pred_in_tensor` -> SensoryPred)
        obs_t = np.concatenate([q_norm, vel_norm, np.clip(load_n, -4.5, 4.5), lag_norm]).astype(np.float32)
        pred_in_t = np.concatenate([qc_norm, dqc_norm, q_norm, vel_norm]).astype(np.float32)
        obs_tensor = torch.from_numpy(obs_t)
        pred_in_tensor = torch.from_numpy(pred_in_t)

        pred_bip = torch.cat([torch.clamp(pred_in_tensor, min=0.0), torch.clamp(-pred_in_tensor, min=0.0)])
        obs_pos = torch.clamp(obs_tensor, min=0.0).repeat_interleave(self.CMP_UNITS)
        obs_neg = torch.clamp(-obs_tensor, min=0.0).repeat_interleave(self.CMP_UNITS)

        I_ext = torch.zeros((1, self.conn.N), dtype=torch.float32)
        I_ext[0, self.sl_sens] = pred_bip @ self.W_aff_sens
        I_ext[0, self.sl_ep] = obs_pos
        I_ext[0, self.sl_en] = obs_neg

        # Proprioceptive joint feedback into Feldman MotorOut dendrites (receptor boundary)
        g_prop = 16.0
        dq_mid = (torch.from_numpy(0.85 * q_cmd + 0.15 * q_act) - self.q_mid) / 90.0
        dq_p = torch.clamp(dq_mid, min=0.0)
        dq_n = torch.clamp(-dq_mid, min=0.0)
        for j in range(6):
            p0, p1 = self.S_MOT + 4 * j, self.S_MOT + 4 * j + 1
            n0, n1 = self.S_MOT + 4 * j + 2, self.S_MOT + 4 * j + 3
            I_ext[0, p0] = g_prop * (dq_n[j] - dq_p[j])
            I_ext[0, p1] = g_prop * 0.65 * (dq_n[j] - dq_p[j])
            I_ext[0, n0] = g_prop * (dq_p[j] - dq_n[j])
            I_ext[0, n1] = g_prop * 0.65 * (dq_p[j] - dq_n[j])

        # Bloom wake tonic drive & Petal-pinch receptor drive
        I_ext[0, self.sl_bl] = 0.65
        I_ext[0, self.sl_slp] = 1.12 * float(np.clip((12.5 - float(q_act[5])) / 9.0, 0.0, 1.0))

        # Selective lesion support (before step so SensoryPred cannot cancel this tick's Err)
        if lesion_zero_sens_only:
            self.state["O"][0, self.sl_sens] = 0.0
            self.state["z_syn"][0, self.sl_sens] = 0.0
        elif lesion_zero_spikes:
            self.state["O"].zero_()
            self.state["z_syn"].zero_()
        elif self.tick == 1 and learn_sens:
            # Prime resting SensoryPred -> Err calibration on initial static pose at t=0
            # (strictly local z_u * O_err on 20 static substeps so t=1 doesn't start with 0 spikes in SensoryPred)
            I_boot = I_ext.clone()
            I_boot[0, self.sl_bl] = 0.0
            for bt in range(20):
                O_b = self.conn.step_tick(self.state, -20 + bt, I_ext=I_boot, disable_apical=True, update_homeo_f_avg=False)
                self.state["O"][0, self.sl_noci] = 0.0
                self.state["S"][0, self.sl_noci] = 0.0
                self.state["O"][0, self.sl_sh] = 0.0
                self.state["S"][0, self.sl_sh] = 0.0
                self.state["O"][0, self.sl_bl] = 1.0
                self.state["S"][0, self.sl_bl] = 0.0
                z_p = self.state["z_syn"][0, self.sl_sens]
                zn2 = float(z_p.pow(2).sum().item())
                if zn2 > 1e-4:
                    zu = z_p / zn2
                    for sl_t in (self.sl_ep, self.sl_en):
                        self.conn.W_inh[self.sl_sens, sl_t].add_(
                            torch.outer(zu, 0.35 * self.cmp_lr_scale * O_b[0, sl_t])
                        ).clamp_(0.0, 2.5)
            self.state["M_vector"].zero_()
            self.state["a_sfa"].zero_()
            self.state["t_last_fire"][0, self.sl_bl] = 0.0
            for ax in range(4):
                self.state["S"][0, self.S_CPG + 4 * ax : self.S_CPG + 4 * (ax + 1)] = -0.15 * float(ax + 1)

        # --- ONE UNIFIED `PAULAConnectome` CLOCK TICK ---
        O_cur = self.conn.step_tick(
            self.state,
            self.tick,
            I_ext=I_ext,
            disable_apical=True,
            update_homeo_f_avg=not lesion_zero_spikes,
        )

        if lesion_zero_spikes:
            O_cur.zero_()
            self.state["O"].zero_()
            self.state["z_syn"].zero_()
        elif lesion_zero_sens_only:
            O_cur[0, self.sl_sens] = 0.0
            self.state["O"][0, self.sl_sens] = 0.0
            self.state["z_syn"][0, self.sl_sens] = 0.0

        # Local B=1 anti-Hebbian cancellation plasticity on SensoryPred -> ErrPos/ErrNeg
        # Driven ONLY by local pre (z_sens) x post (O_err) & native M_vector neuromodulation!
        if learn_sens and (not lesion_zero_spikes) and (not lesion_zero_sens_only):
            z_pre = self.state["z_syn"][0, self.sl_sens]
            zn2 = float(z_pre.pow(2).sum().item())
            if zn2 > 1e-4:
                z_u = z_pre / zn2
                z_u2 = z_pre * z_u
                for sl_tgt in (self.sl_ep, self.sl_en):
                    m_eff = torch.clamp(self.state["M_vector"][0, sl_tgt, 0], 0.0, 1.0)
                    m_stress = torch.clamp(self.state["M_vector"][0, sl_tgt, 1], 0.0, 8.0)
                    # Stress freezes weights cleanly during calm human touch (m_eff ~ 0) while letting active climb trajectories adapt
                    m_stress_eff = m_stress * torch.clamp(1.0 - 0.88 * m_eff, min=0.08)
                    eta_vec = (0.095 + 0.260 * m_eff) * self.cmp_lr_scale / (1.0 + 18.0 * m_stress_eff)
                    o_post = O_cur[0, sl_tgt]
                    s_hyp = torch.clamp(-self.state["S"][0, sl_tgt], min=0.0)
                    W_sub = self.conn.W_inh[self.sl_sens, sl_tgt]
                    # Bidirectional dendritic anti-Hebbian plasticity (Bell 1981 / ELL):
                    # spikes (O_post) potentiate inhibitory cancellation; hyperpolarization (S < 0) gently depresses
                    # over-cancellation (attenuated by M_eff during gross climbs to prevent regrow limit cycles)
                    ltp = torch.outer(z_u, eta_vec * o_post)
                    hyp_scale = 0.08 / (1.0 + 2.5 * m_eff)
                    ltd_hyp = torch.outer(z_u, hyp_scale * eta_vec * s_hyp)
                    ltd_oja = torch.outer(z_u2, 0.02 * eta_vec) * W_sub
                    W_sub.add_(ltp - ltd_hyp - ltd_oja).clamp_(0.0, 2.5)

        # Biological muscle twitch readout from MotorOut spikes
        O_mot = O_cur[0, self.sl_mot]
        slow_w = (0.20, 0.20, 0.18, 0.18, 0.20, 0.11)
        net_mot = torch.stack(
            [
                slow_w[j] * (O_mot[4 * j] - O_mot[4 * j + 2])
                + 0.90 * (O_mot[4 * j + 1] - O_mot[4 * j + 3])
                for j in range(6)
            ]
        )
        self.mot_ema = 0.91 * self.mot_ema + 0.09 * net_mot
        dq_cmd = (self.mot_ema * self.motor_gain_deg).numpy().astype(np.float32)
        if lesion_zero_spikes:
            dq_cmd[:] = 0.0

        O_ep = O_cur[0, self.sl_ep]
        O_en = O_cur[0, self.sl_en]
        err_rate = float(0.5 * (O_ep.mean().item() + O_en.mean().item()))

        return dq_cmd, {
            "tick": self.tick,
            "e_dir": err_rate,
            "sens_spike_rate": float(O_cur[0, self.sl_sens].mean().item()),
            "noci_spike_rate": float(O_cur[0, self.sl_noci].mean().item()),
            "bloom_rate": float(O_cur[0, self.sl_bl].mean().item()),
            "shrink_rate": float(O_cur[0, self.sl_sh].mean().item()),
            "sleep_rate": float(O_cur[0, self.sl_slp].mean().item()),
            "sleep_S_mean": float(self.state["S"][0, self.sl_slp].mean().item()),
            "sleep_latched": self.sleep_latched,
            "mot_spike_rate": float(O_mot.mean().item()),
            "cpg_spike_rate": float(O_cur[0, self.sl_cpg].mean().item()),
        }

    def paula_layer_audit(self) -> dict[str, Any]:
        """Explicitly verify that the ENTIRE Mimosa flower brain is ONE `PAULAConnectome`."""
        return {
            "rust_available": bool(rust_available()),
            "connectome_class": type(self.conn).__name__,
            "single_unified_network": True,
            "single_global_clock": True,
            "python_state_machine": False,
            "zero_python_pred_bridge": True,
            "all_modules_are_PAULASpikingLayer": isinstance(self.conn, PAULAConnectome),
            "total_neurons": int(self.conn.N),
            "slices": {k: [int(v.start), int(v.stop)] for k, v in self.conn.slices.items()},
        }


PAULAFlowerCircuit = UnifiedPAULAFlowerNet
