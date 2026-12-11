#!/usr/bin/env python3
"""Experiment S2: Pure-Wired Hot-Stove Perturbation Reflex & Cluttered-Obstacle Compliance.

100% Zero-Shortcut Spiking PAULA Embodiment in MuJoCo 4.0.0 (`MuJoCo4RichWorkbenchEnv`):
  - ZERO `math.sin()` trajectories: multi-target tabletop sweep is driven by `SpikingHalfCenterCPG`
    + `PAULAMotorPool` (agonist/antagonist Model-H spikes + Sherrington reciprocal inhibition).
  - ZERO Python `if surprise > thresh:` reflex triggers:
      1. `PlasticPAULASpikingForwardModel` (`PAULASpikingLayer`, 72 -> 192, 0% bypass, 0% backprop)
         learns self-motion sensory prediction online (`B=1`).
      2. A second `PAULASpikingLayer` cortical error sheet (`PAULACorticalErrorSheet`, 60 -> 64)
         encodes push-pull sensory prediction residual `obs_t - pred_t` strictly via PAULA spikes.
      3. `WithdrawPool` (16 LIF interneurons with SFA fatigue) receives ONLY PAULA error-sheet
         spikes `z_err` and blends directly into `PAULAMotorPool` retreat vs CPG transport.
  - Explicit Zero-Perturbation Negative Control (`Intact_PAULA_ZeroPerturb_Control`) verifies
    near-zero false withdrawals when untouched.
  - Mandatory `Lesion_Zero_PAULA_Spikes` (`O_h = 0` on both PAULA layers) proves hidden spikes
    causally drive both self-motion cancellation and perturbation/obstacle withdrawal.
  - Fair `VLA_5Hz_Chunked_200ms` baseline executes the identical reactive policy at 5 Hz (200 ms).
"""

from __future__ import annotations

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
    PlasticPAULASpikingForwardModel,
    SpikingHalfCenterCPG,
)

SEEDS = [11, 23, 44]
RESULTS_PATH = REPO_ROOT / "results" / "exp_s2_perturbation_reflex_compliance.json"


def summarize(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "vals": [round(float(v), 4) for v in arr],
    }


class PAULACorticalErrorSheet:
    """PAULA spiking sensory-error sheet (`PAULASpikingLayer` 60 -> 64, 0% bypass)."""

    def __init__(self, seed: int = 11) -> None:
        cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.55,
            decay_max=0.78,
            max_delay=0,
            heterogeneous_lambda=True,
            lambda_param=2.5,
            r_base=0.18,
            b_base=0.45,
            c=1,
            homeostatic_r=True,
            f_target=0.12,
            k_homeo=1.4,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.12,
            sfa_decay=0.82,
            plastic_delays=False,
        )
        self.layer = PAULASpikingLayer(60, 64, cfg, init_scale=3.8, init_delay_mode="zero", seed=seed + 303)
        self.layer._rebuild_delay_bins()
        self.base_rate_ema = 0.08
        self.reset_state()

    def reset_state(self) -> None:
        self.S = torch.zeros(64, dtype=torch.float32)
        self.O = torch.zeros(64, dtype=torch.float32)
        self.a = torch.zeros(64, dtype=torch.float32)
        self.z = torch.zeros(64, dtype=torch.float32)

    @torch.no_grad()
    def step(
        self,
        err_vec: np.ndarray,
        *,
        calibrate_baseline: bool = False,
        lesion_zero_spikes: bool = False,
    ) -> float:
        ev = err_vec.copy()
        ev[6:12] *= 2.5
        ev[24:30] *= 3.0
        xp = torch.from_numpy(np.concatenate([np.maximum(ev, 0.0), np.maximum(-ev, 0.0)]).astype(np.float32))
        I_ff = torch.einsum("d,dh->h", xp, self.layer._w_bin[0])
        self.a = 0.84 * self.a + 0.16 * self.O
        self.S = torch.clamp(self.S + self.layer.inv_lambda_vec * (-self.S + I_ff), -100.0, 100.0)
        r_v = torch.clamp(0.22 + 1.4 * (self.layer.F_avg - 0.12), 0.05, 3.0)
        fired = self.S >= (r_v + self.a)
        O_c = torch.where(fired, torch.ones_like(self.S), torch.zeros_like(self.S))
        self.S = torch.where(fired, torch.zeros_like(self.S), self.S)
        if lesion_zero_spikes:
            O_c = torch.zeros_like(O_c)
        self.O = O_c
        self.z = 0.45 * self.z + 0.55 * O_c
        rate = float(self.z.mean().item())
        if calibrate_baseline and not lesion_zero_spikes:
            self.layer.F_avg = 0.99 * self.layer.F_avg + 0.01 * O_c
            self.base_rate_ema = 0.98 * self.base_rate_ema + 0.02 * rate
        return rate


def run_episode(
    env: MuJoCo4RichWorkbenchEnv,
    fm: PlasticPAULASpikingForwardModel,
    err_sheet: PAULACorticalErrorSheet,
    rng: np.random.Generator,
    *,
    scenario: str,
    lesion: bool,
    is_5hz: bool,
    seed: int,
    trial_idx: int,
) -> dict[str, Any]:
    """Run one transport episode under `zero_perturb`, `impulse`, or `obstacle`."""
    q_base = np.array([0.0, -1.62, 1.55, 1.15, -1.5708, 0.28], dtype=np.float64)
    q_retreat = np.array([0.0, -2.08, 1.32, 0.88, -1.5708, 0.28], dtype=np.float64)

    obs_pos = (0.055, -0.285, 0.052) if scenario == "obstacle" else (0.29, -0.44, 0.038)
    env.reset(q_init=q_base, obs_pos=obs_pos)
    fm.reset_state()
    err_sheet.reset_state()

    cpg = SpikingHalfCenterCPG(seed=seed + 37 * trial_idx)
    mp = PAULAMotorPool(6, seed=seed)
    rng_w = np.random.default_rng(seed + 101)
    V_w = np.zeros(16, dtype=np.float32)
    th_w = rng_w.uniform(0.28, 0.46, size=16).astype(np.float32)
    sfa_w = np.zeros(16, dtype=np.float32)
    rw = 0.0

    # Settle PAULA recurrent state at starting pose before sweep begins (no tick-index hacks in reflex!)
    q_cmd = q_base.copy()
    out = env.step(q_cmd)
    for _ in range(4):
        obs30 = np.concatenate([out["proprio"], out["tactile"]]).astype(np.float32)
        fm.step(obs30, out["efference"], learn=False, lesion_zero_spikes=lesion)
        out = env.step(q_cmd)

    imp_onset = int(rng.integers(45, 75))
    imp_sign = float(rng.choice([-1.0, 1.0]))
    chunk_ticks = 8 if is_5hz else 1
    held_drive = np.zeros(6, dtype=np.float32)

    paula_ms: list[float] = []
    e_dir_vals: list[float] = []
    z_err_vals: list[float] = []
    peak_obs_n = 0.0
    obs_impulse_ns = 0.0
    obs_contact_ticks = 0
    obs_hit_tick: int | None = None
    withdraw_ticks = 0
    first_withdraw_tick: int | None = None
    imp_react_tick: int | None = None
    obs_react_tick: int | None = None
    pan_hist: list[float] = []
    z_tip_hist: list[float] = []

    for k in range(160):
        if scenario == "impulse" and imp_onset <= k < (imp_onset + 8):
            env.apply_external_wrench("Moving_Jaw", (22.0 * imp_sign, 14.0, -18.0))
        else:
            env.clear_external_wrenches()

        cv = cpg.step()
        qt = q_base.copy()
        qt[0] = 2.4 * cv
        qt[1] = -1.62 + 0.30 * abs(cv)

        if k % chunk_ticks == 0:
            dn = np.clip((qt - q_cmd) * 7.0, -1.0, 1.0)
            dr = np.clip((q_retreat - q_cmd) * 10.0, -1.0, 1.0)
            blend = min(1.0, 2.5 * rw)
            held_drive = ((1.0 - blend) * dn + blend * dr).astype(np.float32)

        mo = mp.step(held_drive, gains=0.035)
        q_cmd = np.clip(q_cmd + mo["delta_q"], env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
        out = env.step(q_cmd)

        t0 = time.perf_counter()
        obs30 = np.concatenate([out["proprio"], out["tactile"]]).astype(np.float32)
        st = fm.step(obs30, out["efference"], learn=False, lesion_zero_spikes=lesion)
        z_err_rate = err_sheet.step(st["err_vec"], calibrate_baseline=False, lesion_zero_spikes=lesion)

        if k % chunk_ticks == 0:
            # Pure-wired cortical surprise -> WithdrawPool (threshold anchored cleanly by calibrated resting rate)
            drive_w = max(0.0, z_err_rate - (err_sheet.base_rate_ema + 0.045))
            I_w = 3.6 * drive_w + 0.62 * rw
            V_w = np.maximum(0.0, 0.50 * V_w + 0.50 * I_w)
            f_w = V_w >= (th_w + sfa_w)
            V_w = np.where(f_w, 0.0, V_w)
            sfa_w = 0.93 * sfa_w + 0.085 * f_w.astype(np.float32)
            rw = 0.65 * rw + 0.35 * float(f_w.mean())
        paula_ms.append((time.perf_counter() - t0) * 1000.0)

        e_dir_vals.append(st["e_dir"])
        z_err_vals.append(z_err_rate)
        pan_hist.append(float(env.data.qpos[0]))
        z_tip_hist.append(float(out["tip_pos"][2]))

        if rw > 0.15:
            withdraw_ticks += 1
            if first_withdraw_tick is None:
                first_withdraw_tick = k
            if scenario == "impulse" and k >= imp_onset and imp_react_tick is None:
                imp_react_tick = k
            if scenario == "obstacle" and obs_hit_tick is not None and k >= obs_hit_tick and obs_react_tick is None:
                obs_react_tick = k

        fo = float(out["contacts"]["arm_obstacle_n"])
        if fo > 0.5:
            obs_contact_ticks += 1
            if obs_hit_tick is None:
                obs_hit_tick = k
        peak_obs_n = max(peak_obs_n, fo)
        obs_impulse_ns += fo * env.dt

    env.clear_external_wrenches()
    z_base_tip = float(np.median(z_tip_hist[:15]))
    retract_cm = float((max(z_tip_hist) - z_base_tip) * 100.0)
    pan_range = float(max(pan_hist) - min(pan_hist))

    imp_lat_ms = float((imp_react_tick - imp_onset) * env.dt * 1000.0) if imp_react_tick is not None else None
    obs_lat_ms = (
        float((obs_react_tick - obs_hit_tick) * env.dt * 1000.0)
        if (obs_react_tick is not None and obs_hit_tick is not None)
        else None
    )

    return {
        "scenario": scenario,
        "withdrew": bool(withdraw_ticks >= 3),
        "withdraw_ticks": int(withdraw_ticks),
        "retract_cm": round(retract_cm, 2),
        "pan_range_rad": round(pan_range, 3),
        "peak_obs_n": round(peak_obs_n, 2),
        "obs_impulse_ns": round(obs_impulse_ns, 3),
        "obs_contact_ticks": int(obs_contact_ticks),
        "imp_lat_ms": imp_lat_ms,
        "obs_lat_ms": obs_lat_ms,
        "e_dir_mean": float(np.mean(e_dir_vals)),
        "z_err_max": float(np.max(z_err_vals)),
        "paula_ms_mean": float(np.mean(paula_ms)),
    }


def run_experiment() -> dict[str, Any]:
    t_start = time.perf_counter()
    env = MuJoCo4RichWorkbenchEnv(hz=40.0)
    q_base = np.array([0.0, -1.62, 1.55, 1.15, -1.5708, 0.28], dtype=np.float64)

    conditions = (
        "Intact_PAULA_Perturbed",
        "Intact_PAULA_ZeroPerturb_Control",
        "Lesion_Zero_PAULA_Spikes",
        "VLA_5Hz_Chunked_200ms",
    )
    per_seed: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    cancel_check_by_seed: list[dict[str, float]] = []
    all_paula_ms: list[float] = []

    print("=" * 72, flush=True)
    print("Experiment S2: Pure-Wired Perturbation Reflex & Obstacle Compliance", flush=True)
    print(f"Rust kernel: {rust_available()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    print("=" * 72, flush=True)

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        fm = PlasticPAULASpikingForwardModel(
            obs_dim=30, eff_dim=6, h_dim=192, err_gain=5.5, base_adapt_rate=0.015, w_sfa_withdraw=0.09, seed=seed
        )
        err_sheet = PAULACorticalErrorSheet(seed=seed)

        # Measure uncalibrated self-motion prediction error BEFORE B=1 learning
        env.reset(q_init=q_base, obs_pos=(0.29, -0.44, 0.038))
        fm.reset_state()
        cpg_u = SpikingHalfCenterCPG(seed=seed)
        mp_u = PAULAMotorPool(6, seed=seed)
        qc = q_base.copy()
        untrained_edirs = []
        for _ in range(80):
            cv = cpg_u.step()
            qt = q_base.copy()
            qt[0] = 2.4 * cv
            qt[1] = -1.62 + 0.30 * abs(cv)
            mo = mp_u.step(np.clip((qt - qc) * 7.0, -1, 1), gains=0.035)
            qc = np.clip(qc + mo["delta_q"], env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
            out = env.step(qc)
            st = fm.step(np.concatenate([out["proprio"], out["tactile"]]), out["efference"], learn=False)
            untrained_edirs.append(st["e_dir"])

        # Online B=1 self-motion calibration (18 free-sweep episodes, 0% backprop)
        for ep in range(18):
            env.reset(q_init=q_base, obs_pos=(0.29, -0.44, 0.038))
            fm.reset_state()
            err_sheet.reset_state()
            cpg = SpikingHalfCenterCPG(seed=seed + ep)
            mp = PAULAMotorPool(6, seed=seed)
            qc = q_base.copy()
            out = env.step(qc)
            for _ in range(4):
                fm.step(np.concatenate([out["proprio"], out["tactile"]]), out["efference"], learn=False)
                out = env.step(qc)
            for k in range(120):
                cv = cpg.step()
                qt = q_base.copy()
                qt[0] = 2.4 * cv
                qt[1] = -1.62 + 0.30 * abs(cv)
                mo = mp.step(np.clip((qt - qc) * 7.0, -1, 1), gains=0.035)
                qc = np.clip(qc + mo["delta_q"], env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
                out = env.step(qc)
                st = fm.step(np.concatenate([out["proprio"], out["tactile"]]), out["efference"], learn=True)
                err_sheet.step(st["err_vec"], calibrate_baseline=(ep >= 10))

        print(f"\n--- Seed {seed} (baseline cortical err rate={err_sheet.base_rate_ema:.3f}) ---", flush=True)
        seed_zero_edir = None
        for cond in conditions:
            is_ctrl = cond == "Intact_PAULA_ZeroPerturb_Control"
            lesion = cond == "Lesion_Zero_PAULA_Spikes"
            is_5hz = cond == "VLA_5Hz_Chunked_200ms"

            if is_ctrl:
                eps = [
                    run_episode(env, fm, err_sheet, rng, scenario="zero_perturb", lesion=False, is_5hz=False, seed=seed, trial_idx=i)
                    for i in range(6)
                ]
                false_w_pct = float(np.mean([e["withdrew"] for e in eps]) * 100.0)
                seed_zero_edir = float(np.mean([e["e_dir_mean"] for e in eps]))
                row = {
                    "false_withdraw_pct": false_w_pct,
                    "pan_range_rad": float(np.mean([e["pan_range_rad"] for e in eps])),
                    "withdraw_ticks": float(np.mean([e["withdraw_ticks"] for e in eps])),
                    "e_dir_mean": seed_zero_edir,
                }
                per_seed[cond].append(row)
                all_paula_ms.extend([e["paula_ms_mean"] for e in eps])
                print(
                    f"  {cond:33s} | false_withdraw={false_w_pct:5.1f}% | "
                    f"pan_sweep={row['pan_range_rad']:.3f}rad | e_dir={seed_zero_edir:.4f}",
                    flush=True,
                )
            else:
                imp_eps = [
                    run_episode(env, fm, err_sheet, rng, scenario="impulse", lesion=lesion, is_5hz=is_5hz, seed=seed, trial_idx=i)
                    for i in range(6)
                ]
                obs_eps = [
                    run_episode(env, fm, err_sheet, rng, scenario="obstacle", lesion=lesion, is_5hz=is_5hz, seed=seed, trial_idx=10 + i)
                    for i in range(6)
                ]
                all_paula_ms.extend([e["paula_ms_mean"] for e in imp_eps + obs_eps])
                imp_w = float(np.mean([e["withdrew"] for e in imp_eps]) * 100.0)
                obs_w = float(np.mean([e["withdrew"] for e in obs_eps]) * 100.0)
                imp_lats = [e["imp_lat_ms"] for e in imp_eps if e["imp_lat_ms"] is not None]
                obs_lats = [e["obs_lat_ms"] for e in obs_eps if e["obs_lat_ms"] is not None]
                row = {
                    "impulse_withdraw_pct": imp_w,
                    "impulse_retract_cm": float(np.mean([e["retract_cm"] for e in imp_eps])),
                    "impulse_latency_ms": float(np.mean(imp_lats)) if imp_lats else None,
                    "obstacle_yield_pct": obs_w,
                    "obstacle_peak_n": float(np.mean([e["peak_obs_n"] for e in obs_eps])),
                    "obstacle_impulse_ns": float(np.mean([e["obs_impulse_ns"] for e in obs_eps])),
                    "obstacle_contact_ticks": float(np.mean([e["obs_contact_ticks"] for e in obs_eps])),
                    "obstacle_latency_ms": float(np.mean(obs_lats)) if obs_lats else None,
                }
                per_seed[cond].append(row)
                lat_str = f"{row['obstacle_latency_ms']:.1f}ms" if row["obstacle_latency_ms"] is not None else "NONE"
                ilat_str = f"{row['impulse_latency_ms']:.1f}ms" if row["impulse_latency_ms"] is not None else "NONE"
                print(
                    f"  {cond:33s} | imp_w={imp_w:5.1f}% (lat={ilat_str}, lift={row['impulse_retract_cm']:.1f}cm) | "
                    f"obs_yield={obs_w:5.1f}% (lat={lat_str}, peak={row['obstacle_peak_n']:.1f}N, imp={row['obstacle_impulse_ns']:.2f}Ns)",
                    flush=True,
                )

        u_mse = float(np.mean(untrained_edirs))
        drop_pct = (u_mse - float(seed_zero_edir or 0.0)) / max(1e-8, u_mse) * 100.0
        cancel_check_by_seed.append({"untrained_edir": u_mse, "intact_zero_edir": float(seed_zero_edir or 0.0), "cancel_drop_pct": drop_pct})

    env.close()

    summary: dict[str, Any] = {}
    for cond, rows in per_seed.items():
        if cond == "Intact_PAULA_ZeroPerturb_Control":
            summary[cond] = {
                "false_withdraw_pct": summarize([r["false_withdraw_pct"] for r in rows]),
                "pan_range_rad": summarize([r["pan_range_rad"] for r in rows]),
                "e_dir_mean": summarize([r["e_dir_mean"] for r in rows]),
            }
        else:
            il = [r["impulse_latency_ms"] for r in rows if r["impulse_latency_ms"] is not None]
            ol = [r["obstacle_latency_ms"] for r in rows if r["obstacle_latency_ms"] is not None]
            summary[cond] = {
                "impulse_withdraw_pct": summarize([r["impulse_withdraw_pct"] for r in rows]),
                "impulse_retract_cm": summarize([r["impulse_retract_cm"] for r in rows]),
                "impulse_latency_ms": summarize(il) if il else None,
                "obstacle_yield_pct": summarize([r["obstacle_yield_pct"] for r in rows]),
                "obstacle_peak_n": summarize([r["obstacle_peak_n"] for r in rows]),
                "obstacle_impulse_ns": summarize([r["obstacle_impulse_ns"] for r in rows]),
                "obstacle_contact_ticks": summarize([r["obstacle_contact_ticks"] for r in rows]),
                "obstacle_latency_ms": summarize(ol) if ol else None,
            }

    lat_arr = np.asarray(all_paula_ms, dtype=np.float64)
    results = {
        "experiment": "S2_Pure_Wired_Perturbation_Reflex_and_Obstacle_Compliance",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "runtime_s": round(float(time.perf_counter() - t_start), 2),
        "self_motion_cancellation": {
            "untrained_e_dir": summarize([c["untrained_edir"] for c in cancel_check_by_seed]),
            "intact_e_dir": summarize([c["intact_zero_edir"] for c in cancel_check_by_seed]),
            "surprise_drop_pct": summarize([c["cancel_drop_pct"] for c in cancel_check_by_seed]),
        },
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
    print(f"\nSaved S2 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
