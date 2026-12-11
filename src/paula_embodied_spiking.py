"""Pure-Wired Spiking PAULA Sensorimotor & Reflex Building Blocks (0% Backprop, 0% Shortcuts).

Strictly imports read-only `neuron-model` PAULA classes (`PAULASpikingLayer`,
`PAULASpikingConfig`, `PAULASpikingNetwork`, `DeepPAULAPredictiveSubstrate`) and provides
pure-wired biological circuit components with:
  - ZERO `math.sin()` trajectories (rhythms emerge from Model-H spiking CPGs via SFA)
  - ZERO Python `if surprise > thresh:` reflex state machines (withdrawal emerges from
    spiking Error -> Withdrawal interneuron pools with self-excitation + SFA fatigue)
  - ZERO mossy/input bypasses in predictive forward models (`pred_next = z_h @ W_pred`)
  - Agonist/antagonist Model-H motor pools (`PAULAMotorPool`) with Sherrington reciprocal
    inhibition and second-order biological muscle-twitch filtering.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from frontier_lab.paula_spiking_network import (
    DeepPAULAPredictiveSubstrate,
    PAULASpikingConfig,
    PAULASpikingLayer,
    PAULASpikingNetwork,
)


class PAULAMotorPool:
    """Agonist/Antagonist Model-H Spiking Motor Pool with Sherrington Reciprocal Inhibition.

    Each DOF `j` has `n_per_side` agonist (+) and `n_per_side` antagonist (-) LIF neurons.
    Opposite pools mutually inhibit one another (Sherrington reciprocal inhibition), and
    binary spikes pass through a biological muscle-twitch filter to yield smooth torque/pos deltas.
    """

    def __init__(self, n_dof: int = 6, n_per_side: int = 8, seed: int = 11) -> None:
        self.n_dof = int(n_dof)
        self.n_per_side = int(n_per_side)
        rng = np.random.default_rng(seed)
        self.thresh_pos = rng.uniform(0.32, 0.58, size=(self.n_dof, self.n_per_side)).astype(np.float32)
        self.thresh_neg = self.thresh_pos.copy()
        self.reset()

    def reset(self) -> None:
        self.V_pos = np.zeros((self.n_dof, self.n_per_side), dtype=np.float32)
        self.V_neg = np.zeros((self.n_dof, self.n_per_side), dtype=np.float32)
        self.O_pos = np.zeros((self.n_dof, self.n_per_side), dtype=np.float32)
        self.O_neg = np.zeros((self.n_dof, self.n_per_side), dtype=np.float32)
        self.twitch_pos = np.zeros(self.n_dof, dtype=np.float32)
        self.twitch_neg = np.zeros(self.n_dof, dtype=np.float32)
        self.force_out = np.zeros(self.n_dof, dtype=np.float32)

    def step(
        self,
        drive: np.ndarray,
        *,
        gains: np.ndarray | float = 0.06,
        recip_inh: float = 0.65,
        twitch_decay: float = 0.72,
        tonic_bias: float = 0.0,
        force_decay: float = 0.65,
    ) -> dict[str, Any]:
        """Advance agonist/antagonist spiking pools 1 tick given signed neural drive `drive[n_dof]`."""
        d = np.asarray(drive, dtype=np.float32)
        tb = np.float32(tonic_bias)
        drive_pos = np.maximum(d, 0.0)[:, None] + tb
        drive_neg = np.maximum(-d, 0.0)[:, None] + tb

        # Sherrington reciprocal inhibition from opposite pool's spikes
        r_pos_prev = self.O_pos.mean(axis=1, keepdims=True)
        r_neg_prev = self.O_neg.mean(axis=1, keepdims=True)

        I_pos = drive_pos - recip_inh * r_neg_prev
        I_neg = drive_neg - recip_inh * r_pos_prev

        self.V_pos = np.maximum(0.0, 0.55 * self.V_pos + 0.45 * I_pos)
        self.V_neg = np.maximum(0.0, 0.55 * self.V_neg + 0.45 * I_neg)

        f_pos = self.V_pos >= self.thresh_pos
        f_neg = self.V_neg >= self.thresh_neg
        self.O_pos = f_pos.astype(np.float32)
        self.O_neg = f_neg.astype(np.float32)
        self.V_pos = np.where(f_pos, 0.0, self.V_pos)
        self.V_neg = np.where(f_neg, 0.0, self.V_neg)

        # Two-stage muscle-twitch filter (calcium release -> cross-bridge tension)
        a = float(twitch_decay)
        fd = float(force_decay)
        self.twitch_pos = a * self.twitch_pos + (1.0 - a) * self.O_pos.mean(axis=1)
        self.twitch_neg = a * self.twitch_neg + (1.0 - a) * self.O_neg.mean(axis=1)
        self.force_out = fd * self.force_out + (1.0 - fd) * (self.twitch_pos - self.twitch_neg)

        delta_q = self.force_out * np.asarray(gains, dtype=np.float32)
        return {
            "delta_q": delta_q,
            "o_pos_rate": self.O_pos.mean(axis=1),
            "o_neg_rate": self.O_neg.mean(axis=1),
            "twitch_net": self.force_out.copy(),
        }


class SpikingHalfCenterCPG:
    """Pure-wired Model-H Half-Center Oscillator (0% math.sin!).

    Two mutually inhibitory spiking pools with Spike-Frequency Adaptation (SFA)
    generate smooth, self-sustaining biological alternating rhythms purely from spikes.
    """

    def __init__(self, n_per_pool: int = 16, sfa_inc: float = 0.28, sfa_decay: float = 0.92, seed: int = 11) -> None:
        self.n = int(n_per_pool)
        self.sfa_inc = float(sfa_inc)
        self.sfa_decay = float(sfa_decay)
        self.rng = np.random.default_rng(seed)
        base_th = np.linspace(0.32, 0.46, self.n, dtype=np.float32)
        self.thresh = np.stack([base_th, base_th], axis=0)
        self.reset()

    def reset(self) -> None:
        self.V = np.zeros((2, self.n), dtype=np.float32)
        self.O = np.zeros((2, self.n), dtype=np.float32)
        self.sfa = np.zeros((2, self.n), dtype=np.float32)
        self.rate = np.array([0.45, 0.05], dtype=np.float32)

    def step(self, tonic: float = 0.56, mut_inh: float = 2.20, self_exc: float = 0.60) -> float:
        noise = self.rng.normal(0.0, 0.03, size=(2, self.n)).astype(np.float32)
        I0 = tonic + self_exc * self.rate[0] - mut_inh * self.rate[1] + noise[0]
        I1 = tonic + self_exc * self.rate[1] - mut_inh * self.rate[0] + noise[1]
        self.V[0] = np.maximum(0.0, 0.65 * self.V[0] + 0.35 * I0)
        self.V[1] = np.maximum(0.0, 0.65 * self.V[1] + 0.35 * I1)
        fired = self.V >= (self.thresh + self.sfa)
        self.O = fired.astype(np.float32)
        self.V = np.where(fired, 0.0, self.V)
        self.sfa = self.sfa_decay * self.sfa + self.sfa_inc * self.O
        self.rate = 0.88 * self.rate + 0.12 * self.O.mean(axis=1)
        return float(self.rate[0] - self.rate[1])


class PlasticPAULASpikingForwardModel:
    """B=1 plastic PAULA spiking sheet predicting next-step proprio/tactile state (ZERO bypass!).

    Imports `PAULASpikingLayer` & `PAULASpikingConfig` from `neuron-model`.
    Computes `pred_next = z_h @ W_pred` strictly from PAULA hidden spikes `z_h`,
    and drives a pure-wired binary-spiking `ErrPool -> WithdrawPool` reflex circuit
    (ZERO Python `if surprise > thresh:` branches!).
    """

    def __init__(
        self,
        obs_dim: int,
        eff_dim: int,
        *,
        h_dim: int = 192,
        n_err: int = 24,
        n_withdraw: int = 16,
        err_gain: float = 6.0,
        base_adapt_rate: float = 0.012,
        w_sfa_withdraw: float = 0.085,
        seed: int = 11,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.eff_dim = int(eff_dim)
        self.in_dim = 2 * (self.obs_dim + self.eff_dim)
        self.h_dim = int(h_dim)
        self.err_gain = float(err_gain)
        self.base_adapt_rate = float(base_adapt_rate)
        self.w_sfa_withdraw = float(w_sfa_withdraw)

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
        self.layer = PAULASpikingLayer(self.in_dim, self.h_dim, self.cfg, init_scale=3.8, seed=seed)
        self.W_pred = torch.zeros((self.h_dim, self.obs_dim), dtype=torch.float32)
        g_fb = torch.Generator(device="cpu").manual_seed(seed + 77)
        self.R_fb = torch.randn((self.h_dim, self.obs_dim), generator=g_fb, dtype=torch.float32) * 0.10

        self.rng = np.random.default_rng(seed + 101)
        self.n_err = int(n_err)
        self.n_w = int(n_withdraw)
        self.err_thresh = self.rng.uniform(0.45, 0.85, size=self.n_err).astype(np.float32)
        self.w_thresh = self.rng.uniform(0.32, 0.55, size=self.n_w).astype(np.float32)
        self.reset_state()

    def reset_state(self) -> None:
        self.S = torch.zeros(self.h_dim, dtype=torch.float32)
        self.O = torch.zeros(self.h_dim, dtype=torch.float32)
        self.a_sfa = torch.zeros(self.h_dim, dtype=torch.float32)
        self.t_last = torch.full((self.h_dim,), -1e9, dtype=torch.float32)
        self.I_inh = torch.tensor(0.0, dtype=torch.float32)
        self.z = torch.zeros(self.h_dim, dtype=torch.float32)
        self.x_buf = torch.zeros((self.cfg.max_delay + 1, self.in_dim), dtype=torch.float32)
        self.prev_pred: torch.Tensor | None = None
        self.prev_z: torch.Tensor | None = None
        self.tick = 0
        self._x_win: list[torch.Tensor] = []
        self._err_win: list[torch.Tensor] = []

        # Pure-wired Error -> Withdrawal spiking interneurons (zero Python `if` triggers!)
        self.V_err = np.zeros(self.n_err, dtype=np.float32)
        self.O_err = np.zeros(self.n_err, dtype=np.float32)
        self.err_base_sfa = np.full(self.n_err, 0.15, dtype=np.float32)
        self.err_rate = 0.0

        self.V_w = np.zeros(self.n_w, dtype=np.float32)
        self.O_w = np.zeros(self.n_w, dtype=np.float32)
        self.sfa_w = np.zeros(self.n_w, dtype=np.float32)
        self.withdraw_rate = 0.0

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

        if self.prev_pred is not None and self.prev_z is not None:
            err_vec = obs_tensor - self.prev_pred
            e_dir = float((err_vec * err_vec).mean().item())
            if learn and not lesion_zero_spikes:
                z_norm = float(torch.dot(self.prev_z, self.prev_z).item()) + 1.0
                # Gate plasticity softly by reciprocal of withdrawal rate (biophysical surprise protection!)
                gate = max(0.10, 1.0 - 0.85 * self.withdraw_rate)
                self.W_pred.add_((0.26 * gate / z_norm) * torch.outer(self.prev_z, err_vec) - 1e-4 * self.W_pred).clamp_(
                    -4.0, 4.0
                )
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
        pred_next = self.z @ self.W_pred
        self.prev_pred = pred_next
        self.prev_z = self.z.clone()

        # Pure-wired spiking ErrPool -> WithdrawPool (ZERO Python `if` reflex triggers!)
        err_drive = float(math.sqrt(max(e_dir, 0.0)) * self.err_gain)
        # Slow dendritic homeostatic adaptation tracks steady baseline error
        self.err_base_sfa = (1.0 - self.base_adapt_rate) * self.err_base_sfa + self.base_adapt_rate * err_drive
        I_err = err_drive + self.rng.normal(0.0, 0.02, size=self.n_err).astype(np.float32)
        self.V_err = np.maximum(0.0, 0.55 * self.V_err + 0.45 * I_err)
        f_err = self.V_err >= (self.err_thresh + 1.10 * self.err_base_sfa)
        self.O_err = f_err.astype(np.float32)
        self.V_err = np.where(f_err, 0.0, self.V_err)
        self.err_rate = 0.70 * self.err_rate + 0.30 * float(self.O_err.mean())

        # WithdrawPool: driven by ErrPool spikes + brief self-excitation, terminated naturally by SFA!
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
            "err_vec": err_vec.numpy(),
            "err_rate": float(self.err_rate),
            "withdraw_rate": float(self.withdraw_rate),
            "spike_rate": float(O_cur.mean().item()),
            "z_h": self.z.clone(),
        }


class SpikingKPoolACCPFCExecutive:
    """K-Pool Cue-Free Binary-Spiking ACC -> M_stress -> Competing Spiking PFC Attractors.

    Generalizes SpikingACCPFCExecutive to K>=2 regimes with ZERO Python `if`-switches:
    elevated ACC M_stress fatigues ONLY the currently firing PFC attractor via activity-dependent
    SFA, causing lateral inhibition to switch cleanly to the least-fatigued rival pool.
    """

    def __init__(
        self,
        n_pools: int = 3,
        *,
        n_acc: int = 32,
        n_pfc: int = 32,
        gamma_stress: float = 0.93,
        w_stress: float = 1.85,
        sfa_decay: float = 0.9975,
        sfa_rate: float = 0.03,
        lesion_no_acc_m_stress: bool = False,
        seed: int = 11,
    ) -> None:
        self.k_pools = int(n_pools)
        self.n_acc = int(n_acc)
        self.n_pfc = int(n_pfc)
        self.gamma_stress = float(gamma_stress)
        self.w_stress = 0.0 if lesion_no_acc_m_stress else float(w_stress)
        self.sfa_decay = float(sfa_decay)
        self.sfa_rate = float(sfa_rate)
        self.lesion = bool(lesion_no_acc_m_stress)
        self.rng = np.random.default_rng(seed)

        self.acc_thresh = self.rng.uniform(0.55, 1.35, size=self.n_acc).astype(np.float32)
        self.pfc_thresh = self.rng.uniform(0.28, 0.42, size=(self.k_pools, self.n_pfc)).astype(np.float32)
        self.reset(initial_pool=0)

    def reset(self, initial_pool: int = 0) -> None:
        self.V_acc = np.zeros(self.n_acc, dtype=np.float32)
        self.O_acc = np.zeros(self.n_acc, dtype=np.float32)
        self.M_stress = 0.0

        self.V_pfc = np.zeros((self.k_pools, self.n_pfc), dtype=np.float32)
        self.O_pfc = np.zeros((self.k_pools, self.n_pfc), dtype=np.float32)
        self.sfa_pfc = np.zeros((self.k_pools, self.n_pfc), dtype=np.float32)
        self.rates = np.zeros(self.k_pools, dtype=np.float32)
        self.rates[int(initial_pool) % self.k_pools] = 0.65

    def step(self, error_drive: float) -> dict[str, Any]:
        noise_acc = self.rng.normal(0.0, 0.05, size=self.n_acc).astype(np.float32)
        self.V_acc = np.maximum(0.0, 0.65 * self.V_acc + 0.35 * (float(error_drive) + noise_acc))
        fired_acc = self.V_acc >= self.acc_thresh
        self.O_acc = fired_acc.astype(np.float32)
        self.V_acc = np.where(fired_acc, 0.0, self.V_acc)
        acc_rate = float(self.O_acc.mean())

        self.M_stress = self.gamma_stress * self.M_stress + (1.0 - self.gamma_stress) * acc_rate
        stress_mod = self.w_stress * self.M_stress
        # Suprathreshold ACC norepinephrine release: residual sub-threshold M_stress does not fatigue new pool
        stress_eff = max(0.0, stress_mod - 0.30)

        # Strictly M_stress-gated fatigue (bounded at 2.35 > 2.20 winner input, < 2.60 rescue drive)
        self.sfa_pfc = np.clip(
            self.sfa_decay * self.sfa_pfc + self.sfa_rate * (10.0 * stress_eff * self.O_pfc),
            0.0,
            2.35,
        )

        # Inner WTA settling substeps: winner locked at 1.0 when M_stress=0, flips cleanly on M_stress>0
        for _ in range(3):
            total_rate = float(self.rates.sum())
            tonic = 0.30 + 6.60 * max(0.0, 0.35 - total_rate)
            for p in range(self.k_pools):
                other_rate = total_rate - float(self.rates[p])
                noise_p = self.rng.normal(0.0, 0.025, size=self.n_pfc).astype(np.float32)
                bias_p = 0.005 * (self.k_pools - p) / float(self.k_pools)
                I_p = tonic + bias_p + 1.90 * float(self.rates[p]) - 2.20 * other_rate + noise_p
                self.V_pfc[p] = np.maximum(0.0, 0.55 * self.V_pfc[p] + 0.45 * I_p)
            fired_p = self.V_pfc >= (self.pfc_thresh + self.sfa_pfc)
            self.O_pfc = fired_p.astype(np.float32)
            self.V_pfc = np.where(fired_p, 0.0, self.V_pfc)
            self.rates = 0.80 * self.rates + 0.20 * self.O_pfc.mean(axis=1)

        alphas = self.rates / (float(self.rates.sum()) + 1e-6)
        return {
            "acc_rate": acc_rate,
            "m_stress": float(self.M_stress),
            "rates": self.rates.copy(),
            "alphas": alphas.copy(),
            "active_pool": int(np.argmax(alphas)),
        }


__all__ = [
    "DeepPAULAPredictiveSubstrate",
    "PAULAMotorPool",
    "PAULASpikingConfig",
    "PAULASpikingLayer",
    "PAULASpikingNetwork",
    "PlasticPAULASpikingForwardModel",
    "SpikingHalfCenterCPG",
    "SpikingKPoolACCPFCExecutive",
]
