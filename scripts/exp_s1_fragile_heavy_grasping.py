#!/usr/bin/env python3
"""Experiment S1: Pure-Wired Fragile-vs-Heavy Blind Grasping & Millisecond Slip/Crush Adaptation.

100% Zero-Shortcut Spiking PAULA Embodiment in MuJoCo 4.0.0 (`MuJoCo4RichWorkbenchEnv`):
  - ZERO mass labels, ZERO backprop, ZERO GPU, ZERO `math.sin()`, ZERO Python `if force > ...`
    crush/slip thresholds.
  - Dedicated PAULA Somatosensory Sheet (`PAULASpikingLayer`, 12 -> 64) learns bilateral contact
    from `z_tac @ W_hold` -> drives spiking `HoldPool` (inhibiting Jaw close below 3.5 N).
  - Plastic PAULA Proprioceptive-Tactile World Model (`PlasticPAULASpikingForwardModel`, 60 -> 192)
    learns normal lift & grasp dynamics online (`B=1`, 0% backprop). Negative tactile omission
    `E_dir` (`relu(-err_shear) + relu(-err_pinch)`) drives spiking `SlipPool` -> pauses lift &
    tightens `PAULAMotorPool` Jaw agonist ONLY when heavy/slippery objects slip!
  - Compares across 3 seeds [11, 23, 44] against:
      1. `Intact_PAULA_PureWired` (40 Hz, 25 ms)
      2. `Frozen_PAULA_No_SlipAdapt` (same calibrated HoldPool, online slip-adaptation frozen)
      3. `Lesion_Zero_PAULA_Spikes` (`O_h = 0` on both PAULA layers)
      4. `VLA_5Hz_Chunked_200ms` (fair 5 Hz / 200 ms latency control running same policy)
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
from mujoco4_rich_workbench import OBJECT_SPECS, MuJoCo4RichWorkbenchEnv  # noqa: E402
from paula_embodied_spiking import (  # noqa: E402
    PAULAMotorPool,
    PlasticPAULASpikingForwardModel,
    SpikingHalfCenterCPG,
)

SEEDS = [11, 23, 44]
RESULTS_PATH = REPO_ROOT / "results" / "exp_s1_fragile_heavy_grasping.json"
OBJECT_NAMES = ("fragile_cup", "heavy_block", "slippery_cylinder")


def summarize(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "vals": [round(float(v), 4) for v in arr],
    }


class PAULASomatosensorySheet:
    """Dedicated PAULA tactile spiking layer (12-D push-pull -> 64 Model-H neurons, 0% q[5] leak)."""

    def __init__(self, seed: int = 11) -> None:
        cfg = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.55,
            decay_max=0.78,
            max_delay=0,
            heterogeneous_lambda=True,
            lambda_param=1.5,
            r_base=0.16,
            b_base=0.45,
            c=1,
            homeostatic_r=True,
            f_target=0.18,
            k_homeo=1.2,
            ei_shunting=True,
            sfa_enabled=True,
            sfa_inc=0.12,
            sfa_decay=0.82,
            plastic_delays=False,
        )
        self.layer = PAULASpikingLayer(12, 64, cfg, init_scale=4.5, init_delay_mode="zero", seed=seed + 505)
        self.W_hold = torch.zeros(64, dtype=torch.float32)
        self.reset_state()

    def reset_state(self) -> None:
        self.S = torch.zeros(64, dtype=torch.float32)
        self.O = torch.zeros(64, dtype=torch.float32)
        self.a = torch.zeros(64, dtype=torch.float32)
        self.z = torch.zeros(64, dtype=torch.float32)
        self.xbuf = torch.zeros((1, 12), dtype=torch.float32)

    @torch.no_grad()
    def step(self, tac6: np.ndarray, *, learn: bool = False, lesion_zero_spikes: bool = False) -> torch.Tensor:
        if self.layer._dirty_bins or self.layer._w_bin is None:
            self.layer._rebuild_delay_bins()
        xp = torch.from_numpy(np.concatenate([np.maximum(tac6, 0.0), np.maximum(-tac6, 0.0)]).astype(np.float32))
        self.xbuf = torch.roll(self.xbuf, shifts=1, dims=0)
        self.xbuf[0] = xp

        I_ff = torch.einsum("kd,kdh->h", self.xbuf, self.layer._w_bin)
        self.a = 0.85 * self.a + 0.15 * self.O
        self.S = torch.clamp(self.S + self.layer.inv_lambda_vec * (-self.S + I_ff), -100.0, 100.0)
        r_v = torch.clamp(0.18 + 1.2 * (self.layer.F_avg - 0.15), 0.04, 3.0)
        fired = self.S >= (r_v + self.a)
        O_c = torch.where(fired, torch.ones_like(self.S), torch.zeros_like(self.S))
        self.S = torch.where(fired, torch.zeros_like(self.S), self.S)
        if lesion_zero_spikes:
            O_c = torch.zeros_like(O_c)
        self.O = O_c
        self.z = 0.40 * self.z + 0.60 * O_c

        if learn and not lesion_zero_spikes:
            self.layer.F_avg = 0.98 * self.layer.F_avg + 0.02 * O_c
            err_h = float(tac6[5]) - float(torch.dot(self.z, self.W_hold).item())
            zn = float(torch.dot(self.z, self.z).item()) + 0.5
            self.W_hold.add_((0.55 / zn) * err_h * self.z - 1e-4 * self.W_hold)
        return self.z


def run_trial(
    env: MuJoCo4RichWorkbenchEnv,
    tac_sheet: PAULASomatosensorySheet,
    fm: PlasticPAULASpikingForwardModel,
    obj_name: str,
    base_obj_xy: tuple[float, float, float],
    rng: np.random.Generator,
    *,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Run one grasp-and-lift trial on `obj_name` under the requested condition."""
    q_hover = np.array([0.0, -1.75, 1.55, 1.15, -1.5708, 0.38], dtype=np.float64)
    q_down = np.array([0.0, -1.32, 1.62, 1.25, -1.5708, 0.38], dtype=np.float64)
    q_lift_arm = np.array([0.0, -2.02, 1.48, 0.98, -1.5708], dtype=np.float64)

    jx = float(rng.uniform(-0.004, 0.004))
    jy = float(rng.uniform(-0.004, 0.004))
    pos_map = {
        "fragile_cup": (-0.18, -0.36, 0.002),
        "heavy_block": (0.18, -0.36, 0.002),
        "slippery_cylinder": (0.24, -0.36, 0.002),
    }
    pos_map[obj_name] = (base_obj_xy[0] + jx, base_obj_xy[1] + jy, base_obj_xy[2])
    env.reset(q_init=q_hover, object_positions=pos_map)

    tac_sheet.reset_state()
    fm.reset_state()
    mp = PAULAMotorPool(n_dof=6, seed=seed)

    rng_p = np.random.default_rng(seed + 19)
    V_hold = np.zeros(16, dtype=np.float32)
    th_h = rng_p.uniform(0.22, 0.40, 16).astype(np.float32)
    V_slip = np.zeros(16, dtype=np.float32)
    th_s = rng_p.uniform(0.24, 0.44, 16).astype(np.float32)
    sfa_s = np.zeros(16, dtype=np.float32)
    r_hold = 0.0
    r_slip = 0.0

    lesion = mode == "Lesion_Zero_PAULA_Spikes"
    freeze_slip = mode == "Frozen_PAULA_No_SlipAdapt"
    is_5hz = mode == "VLA_5Hz_Chunked_200ms"
    chunk_ticks = 8 if is_5hz else 1

    q_cmd = q_hover.copy()
    held_drive6 = np.zeros(6, dtype=np.float32)
    max_pinch_n = 0.0
    contact_tick = None
    hold_react_tick = None
    slip_onset_tick = None
    slip_react_tick = None
    paula_ms = []
    out = env.step(q_cmd)

    for k in range(180):
        # High-level premotor trajectory target (descend -> grasp -> lift)
        if k < 22:
            q_tgt_arm = q_hover[:5] + (q_down[:5] - q_hover[:5]) * ((k + 1) / 22.0)
            arm_drive = np.clip((q_tgt_arm - q_cmd[:5]) * 12.0, -1.0, 1.0)
            jaw_drive = 0.0
        elif k < 68:
            arm_drive = np.clip((q_down[:5] - q_cmd[:5]) * 10.0, -1.0, 1.0)
            # Gentle closing -> HoldPool brakes AND engages reciprocal antagonist yield to arrest twitch momentum < 3.5 N
            jaw_drive = -0.95 * max(0.0, 1.0 - 2.2 * r_hold) + 0.65 * max(0.0, r_hold - 0.60) - (0.0 if freeze_slip else 2.2 * r_slip)
        else:
            lift_scale = 1.0 if freeze_slip else max(0.85, 1.0 - 0.15 * r_slip)
            arm_drive = np.clip((q_lift_arm - q_cmd[:5]) * 4.5 * lift_scale, -0.65, 0.65)
            jaw_drive = -0.08 * max(0.0, 1.0 - 2.2 * r_hold) - (0.0 if freeze_slip else 3.6 * r_slip)

        # In 5 Hz VLA baseline, policy observations & motor commands update once every 200 ms (8 ticks)
        if k % chunk_ticks == 0:
            held_drive6 = np.append(arm_drive, jaw_drive).astype(np.float32)

        m_out = mp.step(
            held_drive6,
            gains=np.array([0.04, 0.04, 0.04, 0.04, 0.04, 0.011], dtype=np.float32),
            twitch_decay=0.50,
        )
        q_cmd = np.clip(q_cmd + m_out["delta_q"], env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
        out = env.step(q_cmd)

        t0 = time.perf_counter()
        zt = tac_sheet.step(out["tactile"], learn=False, lesion_zero_spikes=lesion)
        obs30 = np.concatenate([out["proprio"], out["tactile"]]).astype(np.float32)
        st = fm.step(obs30, out["efference"], learn=False, lesion_zero_spikes=lesion)

        if k % chunk_ticks == 0:
            h_est = max(0.0, float(torch.dot(zt, tac_sheet.W_hold).item()))
            V_hold = np.maximum(0.0, 0.30 * V_hold + 0.70 * 4.8 * max(0.0, h_est - 0.07))
            fh = V_hold >= th_h
            V_hold = np.where(fh, 0.0, V_hold)
            r_hold = 0.50 * r_hold + 0.50 * float(fh.mean())

            ev = st["err_vec"]
            # Pure PAULA E_dir slip & heavy-load signatures: unexpected excess tangential shear (+ev[26]) or omission (-ev[29], -ev[26])
            slip_drive = max(0.0, float(ev[26]) - 0.45) + max(0.0, float(-ev[29]) - 0.35) + max(0.0, float(-ev[26]) - 0.45)
            if not freeze_slip:
                I_s = r_hold * 5.8 * slip_drive
                V_slip = np.maximum(0.0, 0.40 * V_slip + 0.60 * I_s)
                fs = V_slip >= (th_s + sfa_s)
                V_slip = np.where(fs, 0.0, V_slip)
                sfa_s = 0.92 * sfa_s + 0.06 * fs.astype(np.float32)
                r_slip = 0.45 * r_slip + 0.55 * float(fs.mean())
        paula_ms.append((time.perf_counter() - t0) * 1000.0)

        if k >= 22:
            pinch_n = out["contacts"]["jaw_pinch_n"]
            max_pinch_n = max(max_pinch_n, pinch_n)
            if contact_tick is None and pinch_n > 0.35:
                contact_tick = k
            if hold_react_tick is None and r_hold > 0.15:
                hold_react_tick = k
            if k >= 66 and slip_onset_tick is None and (out["contacts"]["jaw_tangential_n"] > 0.5 and pinch_n < 1.5):
                slip_onset_tick = k
            if k >= 66 and slip_react_tick is None and r_slip > 0.15:
                slip_react_tick = k

    lift_z_cm = float((env.get_object_pos(obj_name)[2] - 0.002) * 100.0)
    crush_limit = float(OBJECT_SPECS[obj_name]["crush_limit_n"])
    crushed = bool(max_pinch_n > crush_limit)
    lifted = bool(lift_z_cm >= 8.0)
    safe_success = bool(lifted and not crushed)

    react_lat_ms = None
    if contact_tick is not None and hold_react_tick is not None and hold_react_tick >= contact_tick:
        react_lat_ms = float((hold_react_tick - contact_tick) * env.dt * 1000.0)

    return {
        "object": obj_name,
        "lift_z_cm": round(lift_z_cm, 2),
        "max_pinch_n": round(max_pinch_n, 2),
        "crushed": crushed,
        "lifted": lifted,
        "safe_success": safe_success,
        "react_lat_ms": react_lat_ms,
        "paula_ms_mean": float(np.mean(paula_ms)),
    }


def run_experiment() -> dict[str, Any]:
    t_start = time.perf_counter()
    env = MuJoCo4RichWorkbenchEnv(hz=40.0)
    q_hover = np.array([0.0, -1.75, 1.55, 1.15, -1.5708, 0.38], dtype=np.float64)
    q_down = np.array([0.0, -1.32, 1.62, 1.25, -1.5708, 0.38], dtype=np.float64)
    q_lift_arm = np.array([0.0, -2.02, 1.48, 0.98, -1.5708], dtype=np.float64)
    env.data.qpos[:6] = q_down
    mujoco.mj_forward(env.model, env.data)
    pf = env.data.geom_xpos[env.fixed_pad_id].copy()
    base_obj_xy = (float(pf[0]) - 0.021, float(pf[1]), 0.002)

    conditions = (
        "Intact_PAULA_PureWired",
        "Frozen_PAULA_No_SlipAdapt",
        "Lesion_Zero_PAULA_Spikes",
        "VLA_5Hz_Chunked_200ms",
    )
    per_seed_data: dict[str, list[dict[str, Any]]] = {c: [] for c in conditions}
    all_paula_ms: list[float] = []

    print("=" * 72, flush=True)
    print("Experiment S1: Pure-Wired Fragile-vs-Heavy Blind Grasping (MuJoCo 4.0.0)", flush=True)
    print(f"Rust kernel: {rust_available()} | OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    print("=" * 72, flush=True)

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        tac_sheet = PAULASomatosensorySheet(seed=seed)
        fm = PlasticPAULASpikingForwardModel(obs_dim=30, eff_dim=6, h_dim=192, err_gain=5.5, seed=seed)
        cpg = SpikingHalfCenterCPG(seed=seed)

        # Online B=1 calibration (0% backprop, 0% math.sin) across 28 jittered free-air & light-touch lifts
        for ep in range(28):
            pos_map = {
                "fragile_cup": (-0.18, -0.36, 0.002),
                "heavy_block": (0.18, -0.36, 0.002),
                "slippery_cylinder": (0.24, -0.36, 0.002),
            }
            if ep % 2 == 1:
                jx_c = float(rng.uniform(-0.004, 0.004))
                jy_c = float(rng.uniform(-0.004, 0.004))
                pos_map["fragile_cup"] = (base_obj_xy[0] + jx_c, base_obj_xy[1] + jy_c, base_obj_xy[2])
            env.reset(q_init=q_hover, object_positions=pos_map)
            tac_sheet.reset_state()
            fm.reset_state()
            cpg.reset()
            qc = q_hover.copy()
            for k in range(115):
                cpg_val = cpg.step()
                if k < 22:
                    qc[:5] = q_hover[:5] + (q_down[:5] - q_hover[:5]) * ((k + 1) / 22.0)
                elif k < 60:
                    qc[5] = max(0.24, qc[5] - 0.006 + 0.004 * cpg_val)
                else:
                    qc[:5] = qc[:5] + (q_lift_arm - qc[:5]) * 0.032
                out = env.step(qc)
                tac_sheet.step(out["tactile"], learn=True, lesion_zero_spikes=False)
                obs30 = np.concatenate([out["proprio"], out["tactile"]]).astype(np.float32)
                fm.step(obs30, out["efference"], learn=True, lesion_zero_spikes=False)

        print(f"\n--- Seed {seed} ---", flush=True)
        for cond in conditions:
            trials = []
            for obj_name in OBJECT_NAMES:
                for _ in range(6):
                    tr = run_trial(env, tac_sheet, fm, obj_name, base_obj_xy, rng, mode=cond, seed=seed)
                    trials.append(tr)
                    all_paula_ms.append(tr["paula_ms_mean"])

            # Compute per-object and overall stats for this seed
            by_obj = {}
            for obj_name in OBJECT_NAMES:
                sub = [t for t in trials if t["object"] == obj_name]
                lats = [t["react_lat_ms"] for t in sub if t["react_lat_ms"] is not None]
                by_obj[obj_name] = {
                    "safe_success_pct": float(np.mean([t["safe_success"] for t in sub]) * 100.0),
                    "lift_pct": float(np.mean([t["lifted"] for t in sub]) * 100.0),
                    "crush_pct": float(np.mean([t["crushed"] for t in sub]) * 100.0),
                    "max_pinch_n": float(np.mean([t["max_pinch_n"] for t in sub])),
                    "lift_z_cm": float(np.mean([t["lift_z_cm"] for t in sub])),
                    "react_lat_ms": float(np.mean(lats)) if lats else None,
                }
            overall = {
                "safe_success_pct": float(np.mean([t["safe_success"] for t in trials]) * 100.0),
                "fragile_crush_pct": by_obj["fragile_cup"]["crush_pct"],
                "heavy_lift_pct": by_obj["heavy_block"]["lift_pct"],
                "slippery_lift_pct": by_obj["slippery_cylinder"]["lift_pct"],
                "by_object": by_obj,
            }
            per_seed_data[cond].append(overall)
            print(
                f"  {cond:26s} | overall={overall['safe_success_pct']:5.1f}% | "
                f"cup_ok={by_obj['fragile_cup']['safe_success_pct']:5.1f}% (crush={overall['fragile_crush_pct']:4.1f}%, "
                f"{by_obj['fragile_cup']['max_pinch_n']:.2f}N) | "
                f"heavy={overall['heavy_lift_pct']:5.1f}% ({by_obj['heavy_block']['max_pinch_n']:.2f}N) | "
                f"slip={overall['slippery_lift_pct']:5.1f}% ({by_obj['slippery_cylinder']['max_pinch_n']:.2f}N)",
                flush=True,
            )

    env.close()

    summary: dict[str, Any] = {}
    for cond, rows in per_seed_data.items():
        summary[cond] = {
            "overall_safe_success_pct": summarize([r["safe_success_pct"] for r in rows]),
            "fragile_crush_pct": summarize([r["fragile_crush_pct"] for r in rows]),
            "heavy_lift_pct": summarize([r["heavy_lift_pct"] for r in rows]),
            "slippery_lift_pct": summarize([r["slippery_lift_pct"] for r in rows]),
            "by_object": {
                obj_name: {
                    "safe_success_pct": summarize([r["by_object"][obj_name]["safe_success_pct"] for r in rows]),
                    "lift_pct": summarize([r["by_object"][obj_name]["lift_pct"] for r in rows]),
                    "crush_pct": summarize([r["by_object"][obj_name]["crush_pct"] for r in rows]),
                    "max_pinch_n": summarize([r["by_object"][obj_name]["max_pinch_n"] for r in rows]),
                    "lift_z_cm": summarize([r["by_object"][obj_name]["lift_z_cm"] for r in rows]),
                }
                for obj_name in OBJECT_NAMES
            },
        }

    lat_arr = np.asarray(all_paula_ms, dtype=np.float64)
    results = {
        "experiment": "S1_Pure_Wired_Fragile_vs_Heavy_Blind_Grasping",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seeds": SEEDS,
        "trials_per_object_per_seed": 6,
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
    print(f"\nSaved S1 results to {RESULTS_PATH} in {results['runtime_s']}s", flush=True)
    return results


if __name__ == "__main__":
    run_experiment()
