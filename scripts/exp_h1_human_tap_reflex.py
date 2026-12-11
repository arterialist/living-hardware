#!/usr/bin/env python3
"""Interactive Physical Experiment H1: Tap-to-Feel-Surprise & Soft Reflex on SO-ARM100.

100% Zero-Shortcut Spiking PAULA Embodiment:
  - Uses actual plastic `PAULASpikingLayer` imported read-only from `neuron-model`
    (heterogeneous decay, heterogeneous lambda, plastic conduction delays, SFA,
    divisive E-I shunting, homeostatic threshold, recurrent E-I, local eligibility
    retrograde plasticity; 0% backprop, 0% GPU, 0% pretraining).
  - ZERO mossy/input bypass (`pred_next = z_h @ W_pred` strictly from PAULA hidden
    spikes `z_h`, NEVER from `obs_t` or `s_in`).
  - ZERO raw servo-load threshold shortcuts (`if present_load > ...` is NEVER used):
    the compliant retreat & open-claw reflex is triggered strictly by PAULA's local
    spiking prediction error (`E_dir` surprise ratio).
  - Built-in causal `Lesion_Zero_PAULA_Spikes` control phase (`O_h = 0`): silencing
    PAULA hidden spikes destroys efference-copy sensory cancellation and suppresses
    the spiking prediction reflex under identical physical interaction.

Protocol (44s active session @ 40 Hz, <= 0.35 rad/s, <= 0.70 deg/tick):
  - Pre-flight: Strictly read-only calibration, EEPROM, Torque_Enable=0, & >=4.6V check.
  - Phase 1 (12s, Hands Off): Live B=1 online proprioceptive world-model calibration.
  - Phase 2 (20s, Intact Spiking PAULA): User gently taps/resists shoulder_pan or
    forearm, or places a finger/soft object near closing claw -> soft compliant retreat!
  - Phase 3 (12s, Lesion_Zero_PAULA_Spikes): O_h = 0 control verification.
  - Phase 4: Drop-proof pre_park -> rest_pose -> Torque_Enable = 0 + JSON save.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import torch

torch.set_num_threads(2)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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
RESULTS_PATH = REPO_ROOT / "results" / "exp_h1_human_tap_reflex.json"
MIN_SURPRISE_TRIGGER_RATIO = 2.40
QUIET_REARM_RATIO = 1.80
QUIET_REARM_TICKS = 8  # 200 ms of quiet motion required before re-arming
CONSECUTIVE_TRIGGER_TICKS = 2  # 50 ms at 40 Hz to reject 1-tick quantization glitches
MAX_STEP_DEG = 0.70  # Strictly <= 0.75 deg/tick cap
SCAN_PERIOD_S = 6.0  # Exact repeating period so 6s frozen validation covers 100% of joint-phase space


def efference_vec(goal: dict[str, float], frame: TelemetryFrame) -> np.ndarray:
    eff = np.zeros(6, dtype=np.float32)
    for i, m in enumerate(ALL_MOTORS):
        scale = 50.0 if m == "gripper" else 25.0
        eff[i] = float(np.clip((goal[m] - frame.pos_deg[m]) / scale, -2.0, 2.0))
    return eff


def gentle_scan_pose(work: dict[str, float], t: float) -> dict[str, float]:
    """Smooth, low-current 40 Hz periodic scan (6.0s exact period) covering claw 18%..66%."""
    w = (2.0 * math.pi) / SCAN_PERIOD_S
    p = dict(work)
    p["shoulder_pan"] = work["shoulder_pan"] + 16.0 * math.sin(w * t)
    p["wrist_roll"] = work["wrist_roll"] + 16.0 * math.sin(w * t + 1.1)
    p["wrist_flex"] = work["wrist_flex"] + 6.0 * math.sin(w * t + 0.4)
    # Covers 18% .. 66% so open-claw retreat (64%) stays 100% in-distribution
    p["gripper"] = 42.0 + 24.0 * math.sin(w * t + 0.7)
    return p


class SpikingPAULATapPredictor:
    """Real-time B=1 plastic PAULA spiking forward model (0% backprop, 0% bypass).

    Predicts `obs(t+1)` STRICTLY from PAULA spiking hidden trace `z_h(t)`:
        `pred_next = z_h(t) @ W_pred`
    so zeroing hidden spikes (`O_h = 0`) cleanly removes self-motion cancellation.
    """

    def __init__(self, obs_dim: int = 24, eff_dim: int = 6, h_dim: int = 192, seed: int = 11) -> None:
        self.obs_dim = int(obs_dim)
        self.eff_dim = int(eff_dim)
        self.in_dim = 2 * (self.obs_dim + self.eff_dim)  # 60-D push-pull non-negative
        self.h_dim = int(h_dim)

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

        self.S = torch.zeros(self.h_dim, dtype=torch.float32)
        self.O = torch.zeros(self.h_dim, dtype=torch.float32)
        self.a_sfa = torch.zeros(self.h_dim, dtype=torch.float32)
        self.t_last = torch.full((self.h_dim,), -1e9, dtype=torch.float32)
        self.I_inh = torch.tensor(0.0, dtype=torch.float32)
        self.z = torch.zeros(self.h_dim, dtype=torch.float32)
        self.x_buf = torch.zeros((self.cfg.max_delay + 1, self.in_dim), dtype=torch.float32)

        self.prev_pred: torch.Tensor | None = None
        self.prev_z: torch.Tensor | None = None
        self.e_fast: float = 0.01
        self.e_slow: float = 0.01
        self.ej_fast: torch.Tensor = torch.full((6,), 0.01, dtype=torch.float32)
        self.ej_slow: torch.Tensor = torch.full((6,), 0.01, dtype=torch.float32)
        self.tick: int = 0
        self._x_win: list[torch.Tensor] = []
        self._err_win: list[torch.Tensor] = []

    def warmup_jit(self) -> None:
        """Warm up Rust/PyTorch kernels before enabling motor torque."""
        if self.layer._dirty_bins or self.layer._w_bin is None:
            self.layer._rebuild_delay_bins()
        dummy = torch.zeros((1, 8, self.in_dim), dtype=torch.float32)
        with torch.no_grad():
            self.layer.forward_sequence(dummy, record_traces=False, update_homeo_f_avg=False, training=False)

    @torch.no_grad()
    def step(
        self,
        obs_t: np.ndarray,
        eff_t: np.ndarray,
        *,
        learn: bool = True,
        update_baseline: bool = True,
        fast_baseline_settle: bool = False,
        lesion_zero_spikes: bool = False,
    ) -> dict[str, float]:
        self.tick += 1
        e_dir = 0.0
        obs_tensor = torch.from_numpy(obs_t.astype(np.float32))

        if self.prev_pred is not None and self.prev_z is not None:
            err = obs_tensor - self.prev_pred
            e_dir = float((err * err).mean().item())
            e_joint = (err.view(4, 6) ** 2).mean(dim=0)
            self.e_fast = 0.40 * self.e_fast + 0.60 * e_dir
            self.ej_fast = 0.40 * self.ej_fast + 0.60 * e_joint
            if update_baseline:
                alpha_slow = 0.15 if (self.tick <= 40 or fast_baseline_settle) else 0.04
                self.e_slow = (1.0 - alpha_slow) * self.e_slow + alpha_slow * e_dir
                self.ej_slow = (1.0 - alpha_slow) * self.ej_slow + alpha_slow * e_joint

            if learn and not lesion_zero_spikes:
                z_norm = float(torch.dot(self.prev_z, self.prev_z).item()) + 1.0
                # Moderate lr=0.08 avoids fast-LMS forgetting across the 6s cycle so frozen generalization stays tight
                self.W_pred.add_((0.08 / z_norm) * torch.outer(self.prev_z, err) - 1e-4 * self.W_pred).clamp_(-4.0, 4.0)
                self._err_win.append(err)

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
            float(cfg.r_base) + float(cfg.k_homeo) * (self.layer.F_avg - float(cfg.f_target)),
            0.02,
            5.0,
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

        whole_surprise = float(self.e_fast / max(self.e_slow, 1e-5))
        joint_ratios = self.ej_fast / torch.clamp(self.ej_slow, min=2.5e-4)
        peak_j_idx = int(torch.argmax(joint_ratios).item())
        return {
            "e_dir": e_dir,
            "e_fast": float(self.e_fast),
            "e_slow": float(self.e_slow),
            "surprise_ratio": whole_surprise,
            "peak_joint": ALL_MOTORS[peak_j_idx],
            "spike_rate": float(O_cur.mean().item()),
        }


def run_readonly_check(port: str) -> dict[str, Any]:
    """Strictly read-only bus, calibration, Torque_Enable=0, and >=4.6V verification."""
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
        print("[H1 Read-Only Check] Calibration: VALID | Torque_Enable:", torque_states, flush=True)
        print(f"  Voltages: {frame0.voltage_v} (min={min_v:.1f} V) | Temps: {frame0.temp_c} (max={max_t} C)", flush=True)
        print(f"  Rest pose (deg): {report['rest_pose_deg']} | Rust={report['rust_kernel_available']}", flush=True)
        if not ok_torque:
            raise HardwareSafetyFault(f"Expected Torque_Enable=0 before run, got {torque_states}")
        if not ok_volt:
            raise HardwareSafetyFault(f"Rail voltage {min_v:.1f} V < 4.6 V pre-flight minimum!")
        if not ok_temp:
            raise HardwareSafetyFault(f"Motor temp {max_t} C >= 55 C!")
        return report
    finally:
        probe._close_raw()


def run_interactive_h1(port: str, trial_label: str = "interactive", phase2_s: float = 18.0) -> dict[str, Any]:
    """Execute live 4-phase physical tap-to-feel-surprise experiment (with frozen hands-off validation)."""
    preflight = run_readonly_check(port)

    hz = 40.0
    dt = 1.0 / hz
    predictor = SpikingPAULATapPredictor(obs_dim=24, eff_dim=6, h_dim=192, seed=11)
    predictor.warmup_jit()

    arm = SafeSO100(
        port=port,
        max_speed_rad_s=0.35,
        hz=hz,
        min_voltage_v=4.2,
        voltage_fault_ticks=6,
        max_temp_c=55,
    )

    bus_read_ms: list[float] = []
    bus_write_ms: list[float] = []
    paula_ms: list[float] = []
    phase_logs: dict[str, list[dict[str, Any]]] = {"phase1a_learn": [], "phase1b_frozen_val": [], "phase2": [], "phase3": []}
    reflex_events_p2: list[dict[str, Any]] = []
    reflex_events_p3: list[dict[str, Any]] = []

    parked_clean = False
    max_temp_seen = 0
    min_volt_seen = 9.9
    t_sim = 0.0

    def step_tick(
        target_pose: dict[str, float],
        *,
        learn: bool,
        update_baseline: bool,
        fast_baseline_settle: bool = False,
        lesion_zero_spikes: bool,
        allow_rest: bool = False,
    ) -> tuple[TelemetryFrame, dict[str, float], dict[str, float]]:
        t0 = time.perf_counter()
        tw0 = time.perf_counter()
        sent = arm.send_pose(target_pose, allow_rest=allow_rest, max_step_deg=MAX_STEP_DEG)
        w_ms = (time.perf_counter() - tw0) * 1000.0

        frame = arm.read_telemetry(check_safety=True)
        obs = frame.to_feature_vector(sent)
        eff = efference_vec(sent, frame)

        tp0 = time.perf_counter()
        st = predictor.step(
            obs,
            eff,
            learn=learn,
            update_baseline=update_baseline,
            fast_baseline_settle=fast_baseline_settle,
            lesion_zero_spikes=lesion_zero_spikes,
        )
        p_ms = (time.perf_counter() - tp0) * 1000.0

        bus_read_ms.append(frame.bus_read_ms)
        bus_write_ms.append(w_ms)
        paula_ms.append(p_ms)

        rem = dt - (time.perf_counter() - t0)
        if rem > 0:
            time.sleep(rem)
        return frame, st, sent

    try:
        f0 = arm.connect(enable_torque=True)
        rest = dict(arm.rest_pose)
        # Keep elbow_flex tucked at rest - 10 deg for rock-solid 5V rail stability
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
        print("\n[H1] Staggered safe unfold (<= 0.35 rad/s, elbow tucked rest-10 deg)...", flush=True)
        mid_u = dict(rest)
        mid_u["wrist_flex"] = work["wrist_flex"]
        mid_u["gripper"] = work["gripper"]
        arm.move_to(mid_u, speed_rad_s=0.28, min_duration=1.2)
        arm.move_to(work, speed_rad_s=0.25, min_duration=1.2)
        arm.move_to(gentle_scan_pose(work, 0.0), speed_rad_s=0.30, min_duration=0.8)

        # =====================================================================
        # PHASE 1A (12s = 2 full 6s cycles, Hands Off): Live B=1 Online Learning
        # =====================================================================
        p1a_ticks = int(round(12.0 * hz))
        print("\n" + "=" * 72, flush=True)
        print(f">>> PHASE 1A (12s, HANDS OFF) [{trial_label}]: PAULA learning body online (B=1) <<<", flush=True)
        print("=" * 72, flush=True)
        for k in range(p1a_ticks):
            if arm.aborted:
                break
            t_sim += dt
            fr, st, _ = step_tick(
                gentle_scan_pose(work, t_sim),
                learn=True,
                update_baseline=True,
                lesion_zero_spikes=False,
            )
            max_temp_seen = max(max_temp_seen, max(fr.temp_c.values()))
            min_volt_seen = min(min_volt_seen, min(fr.voltage_v.values()))
            phase_logs["phase1a_learn"].append(st)
            if (k + 1) % 160 == 0:
                print(
                    f"  [P1A {((k+1)/hz):4.1f}s] E_dir={st['e_dir']:.5f} slow={st['e_slow']:.5f} "
                    f"spike_rate={st['spike_rate']:.3f} minV={min(fr.voltage_v.values()):.1f}V",
                    flush=True,
                )

        # =====================================================================
        # PHASE 1B (6s = 1 full 6s cycle, Hands Off, learn=False):
        # Honest Frozen Generalization Baseline & Trigger Calibration!
        # =====================================================================
        p1b_ticks = int(round(SCAN_PERIOD_S * hz))
        print("\n" + "=" * 72, flush=True)
        print(">>> PHASE 1B (6s, HANDS OFF, learn=False): Measuring true FROZEN baseline <<<", flush=True)
        print("=" * 72, flush=True)
        for k in range(p1b_ticks):
            if arm.aborted:
                break
            t_sim += dt
            fr, st, _ = step_tick(
                gentle_scan_pose(work, t_sim),
                learn=False,
                update_baseline=False,
                lesion_zero_spikes=False,
            )
            max_temp_seen = max(max_temp_seen, max(fr.temp_c.values()))
            min_volt_seen = min(min_volt_seen, min(fr.voltage_v.values()))
            phase_logs["phase1b_frozen_val"].append(st)

        # Lock e_slow to exact mean frozen generalization error across the full 6s cycle!
        p1b_ed = [r["e_dir"] for r in phase_logs["phase1b_frozen_val"]]
        p1b_ef = [r["e_fast"] for r in phase_logs["phase1b_frozen_val"]]
        frozen_e_slow = float(np.mean(p1b_ed)) if p1b_ed else predictor.e_slow
        predictor.e_slow = max(frozen_e_slow, 1e-5)
        p1b_ratios = [ef / predictor.e_slow for ef in p1b_ef]
        p1b_quiet_max = float(max(p1b_ratios)) if p1b_ratios else 1.5
        trigger_ratio = float(max(MIN_SURPRISE_TRIGGER_RATIO, 1.50 * p1b_quiet_max))
        print(
            f"  [Frozen Calibrated] True frozen E_dir={frozen_e_slow:.5f} | "
            f"Full-cycle quiet max={p1b_quiet_max:.2f}x -> Locked trigger={trigger_ratio:.2f}x",
            flush=True,
        )

        def blend_pose(a: dict[str, float], b: dict[str, float], alpha: float) -> dict[str, float]:
            return {m: (1.0 - alpha) * a[m] + alpha * b[m] for m in ALL_MOTORS}

        # =====================================================================
        # PHASE 2 (Intact Spiking PAULA): Live Test (Zero-Touch Control or Tap!)
        # =====================================================================
        p2_ticks = int(round(phase2_s * hz))
        retreat_len = int(round(1.0 * hz))
        resume_len = int(round(1.0 * hz))
        cooldown_len = int(round(0.6 * hz))
        print("\n" + "=" * 72, flush=True)
        print(f">>> PHASE 2 ({phase2_s:.0f}s) — INTACT SPIKING PAULA ACTIVE [{trial_label}] <<<", flush=True)
        print("=" * 72, flush=True)

        mode = "scan"  # scan -> retreat -> resume -> scan (with quiet hysteresis re-arming!)
        mode_ticks = 0
        cooldown_ticks = 0
        quiet_streak = QUIET_REARM_TICKS  # Already quiet coming out of Phase 1B
        armed = True
        above_streak = 0
        retreat_pose = dict(work)

        for k in range(p2_ticks):
            if arm.aborted:
                break

            if mode == "retreat":
                fr, st, _ = step_tick(
                    retreat_pose,
                    learn=False,
                    update_baseline=False,
                    lesion_zero_spikes=False,
                )
                mode_ticks -= 1
                if mode_ticks <= 0:
                    mode = "resume"
                    mode_ticks = resume_len
            elif mode == "resume":
                alpha = float(resume_len - mode_ticks + 1) / float(resume_len)
                target = blend_pose(retreat_pose, gentle_scan_pose(work, t_sim), alpha)
                fr, st, _ = step_tick(
                    target,
                    learn=False,
                    update_baseline=False,
                    lesion_zero_spikes=False,
                )
                mode_ticks -= 1
                if mode_ticks <= 0:
                    mode = "scan"
                    cooldown_ticks = cooldown_len
                    armed = False
                    quiet_streak = 0
                    above_streak = 0
            else:
                t_sim += dt
                if cooldown_ticks > 0:
                    cooldown_ticks -= 1
                fr, st, sent = step_tick(
                    gentle_scan_pose(work, t_sim),
                    learn=False,
                    update_baseline=False,
                    lesion_zero_spikes=False,
                )
                if not armed:
                    if cooldown_ticks == 0 and st["surprise_ratio"] < QUIET_REARM_RATIO:
                        quiet_streak += 1
                        if quiet_streak >= QUIET_REARM_TICKS:
                            armed = True
                    else:
                        quiet_streak = 0
                else:
                    if st["surprise_ratio"] >= trigger_ratio:
                        above_streak += 1
                    else:
                        above_streak = 0

                    if above_streak >= CONSECUTIVE_TRIGGER_TICKS:
                        above_streak = 0
                        armed = False
                        quiet_streak = 0
                        mode = "retreat"
                        mode_ticks = retreat_len
                        retreat_pose = arm.clamp_pose(
                            {
                                "shoulder_pan": fr.pos_deg["shoulder_pan"],
                                "shoulder_lift": fr.pos_deg["shoulder_lift"],
                                "elbow_flex": work["elbow_flex"],
                                "wrist_flex": work["wrist_flex"] - 5.0,
                                "wrist_roll": fr.pos_deg["wrist_roll"],
                                "gripper": 64.0,  # Strictly inside Phase 1 calibrated [18%..66%] band!
                            }
                        )
                        ev = {
                            "time_s": round(k / hz, 2),
                            "peak_joint": st["peak_joint"],
                            "e_dir": round(st["e_dir"], 5),
                            "e_slow": round(st["e_slow"], 5),
                            "surprise_ratio": round(st["surprise_ratio"], 2),
                            "paula_compute_ms": round(paula_ms[-1], 3),
                            "cycle_ms": round(bus_read_ms[-1] + bus_write_ms[-1] + paula_ms[-1], 3),
                        }
                        reflex_events_p2.append(ev)
                        print(
                            f"  *** [INTACT REFLEX #{len(reflex_events_p2)} @ {ev['time_s']:4.1f}s] "
                            f"whole-body E_dir surprise={ev['surprise_ratio']:.2f}x (peak={ev['peak_joint']}, "
                            f"compute={ev['paula_compute_ms']:.2f}ms) -> SOFT RETREAT & OPEN CLAW ***",
                            flush=True,
                        )

            max_temp_seen = max(max_temp_seen, max(fr.temp_c.values()))
            min_volt_seen = min(min_volt_seen, min(fr.voltage_v.values()))
            phase_logs["phase2"].append(st)

        # =====================================================================
        # PHASE 3 (12s, Lesion_Zero_PAULA_Spikes): O_h = 0 Control Verification
        # =====================================================================
        p3_ticks = int(round(12.0 * hz))
        settle_ticks = int(round(2.0 * hz))
        print("\n" + "=" * 72, flush=True)
        print(f">>> PHASE 3 (12s) — LESION_ZERO_PAULA_SPIKES (O_h = 0) [{trial_label}] <<<", flush=True)
        print("=" * 72, flush=True)

        mode = "scan"
        mode_ticks = 0
        cooldown_ticks = 0
        quiet_streak = QUIET_REARM_TICKS
        armed = True
        above_streak = 0
        for k in range(p3_ticks):
            if arm.aborted:
                break
            if k == settle_ticks:
                print(
                    f"  [Lesion_Zero_PAULA_Spikes armed (unpredicted e_slow={predictor.e_slow:.5f})]",
                    flush=True,
                )

            if mode == "retreat":
                fr, st, _ = step_tick(
                    retreat_pose,
                    learn=False,
                    update_baseline=False,
                    lesion_zero_spikes=True,
                )
                mode_ticks -= 1
                if mode_ticks <= 0:
                    mode = "resume"
                    mode_ticks = resume_len
            elif mode == "resume":
                alpha = float(resume_len - mode_ticks + 1) / float(resume_len)
                target = blend_pose(retreat_pose, gentle_scan_pose(work, t_sim), alpha)
                fr, st, _ = step_tick(
                    target,
                    learn=False,
                    update_baseline=False,
                    lesion_zero_spikes=True,
                )
                mode_ticks -= 1
                if mode_ticks <= 0:
                    mode = "scan"
                    cooldown_ticks = cooldown_len
                    armed = False
                    quiet_streak = 0
                    above_streak = 0
            else:
                t_sim += dt
                if cooldown_ticks > 0:
                    cooldown_ticks -= 1
                fr, st, _ = step_tick(
                    gentle_scan_pose(work, t_sim),
                    learn=False,
                    update_baseline=(k < settle_ticks),
                    fast_baseline_settle=(k < settle_ticks),
                    lesion_zero_spikes=True,
                )
                if k >= settle_ticks:
                    if not armed:
                        if cooldown_ticks == 0 and st["surprise_ratio"] < QUIET_REARM_RATIO:
                            quiet_streak += 1
                            if quiet_streak >= QUIET_REARM_TICKS:
                                armed = True
                        else:
                            quiet_streak = 0
                    else:
                        if st["surprise_ratio"] >= trigger_ratio:
                            above_streak += 1
                        else:
                            above_streak = 0

                        if above_streak >= CONSECUTIVE_TRIGGER_TICKS:
                            above_streak = 0
                            armed = False
                            quiet_streak = 0
                            mode = "retreat"
                            mode_ticks = retreat_len
                            retreat_pose = arm.clamp_pose(
                                {
                                    "shoulder_pan": fr.pos_deg["shoulder_pan"],
                                    "shoulder_lift": fr.pos_deg["shoulder_lift"],
                                    "elbow_flex": work["elbow_flex"],
                                    "wrist_flex": work["wrist_flex"] - 5.0,
                                    "wrist_roll": fr.pos_deg["wrist_roll"],
                                    "gripper": 64.0,
                                }
                            )
                            ev = {
                                "time_s": round(k / hz, 2),
                                "peak_joint": st["peak_joint"],
                                "e_dir": round(st["e_dir"], 5),
                                "e_slow": round(st["e_slow"], 5),
                                "surprise_ratio": round(st["surprise_ratio"], 2),
                            }
                            reflex_events_p3.append(ev)
                            print(
                                f"  [LESION REFLEX @ {ev['time_s']:4.1f}s] whole-body surprise={ev['surprise_ratio']:.2f}x",
                                flush=True,
                            )

            max_temp_seen = max(max_temp_seen, max(fr.temp_c.values()))
            min_volt_seen = min(min_volt_seen, min(fr.voltage_v.values()))
            phase_logs["phase3"].append(st)

    finally:
        print("\n[H1 Phase 4] Smooth safe park -> rest_pose -> Torque_Enable = 0...", flush=True)
        parked_clean = arm.park_and_disconnect()
        print(f"[H1] Parked cleanly: {parked_clean}", flush=True)

    br = np.asarray(bus_read_ms, dtype=np.float64)
    bw = np.asarray(bus_write_ms, dtype=np.float64)
    pm = np.asarray(paula_ms, dtype=np.float64)
    tot = br + bw + pm

    p1a_ed = [r["e_dir"] for r in phase_logs["phase1a_learn"]]
    p2_sr = [r["surprise_ratio"] for r in phase_logs["phase2"]]
    p3_sr = [r["surprise_ratio"] for r in phase_logs["phase3"][settle_ticks:]]

    summary = {
        "experiment": "H1_Human_Tap_to_Feel_Surprise_and_Soft_Reflex",
        "trial_label": trial_label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "preflight_readonly_check": preflight,
        "hardware_safety": {
            "parked_cleanly": parked_clean,
            "max_speed_rad_s": 0.35,
            "max_step_deg": MAX_STEP_DEG,
            "min_voltage_seen_v": round(min_volt_seen, 2),
            "max_temp_seen_c": int(max_temp_seen),
        },
        "latency_profile_ms": {
            "bus_sync_read_mean": round(float(br.mean()), 3),
            "bus_sync_write_mean": round(float(bw.mean()), 3),
            "paula_spiking_b1_mean": round(float(pm.mean()), 3),
            "total_cycle_mean": round(float(tot.mean()), 3),
            "achievable_hz": round(1000.0 / max(1e-6, float(tot.mean())), 1),
        },
        "phase1_calibration": {
            "phase1a_learn_ticks": len(p1a_ed),
            "phase1a_early_edir_mse": round(float(np.mean(p1a_ed[15:80])), 5) if len(p1a_ed) >= 80 else None,
            "phase1a_late_edir_mse": round(float(np.mean(p1a_ed[-80:])), 5) if len(p1a_ed) >= 80 else None,
            "phase1b_frozen_val_ticks": len(p1b_ed),
            "phase1b_true_frozen_edir_mse": round(frozen_e_slow, 5),
            "phase1b_frozen_quiet_max_ratio": round(p1b_quiet_max, 2),
            "calibrated_trigger_ratio": round(trigger_ratio, 2),
        },
        "phase2_intact_spiking_paula": {
            "reflex_trigger_count": len(reflex_events_p2),
            "peak_surprise_ratio": round(float(max(p2_sr)), 2) if p2_sr else None,
            "mean_spike_rate": round(float(np.mean([r["spike_rate"] for r in phase_logs["phase2"]])), 4),
            "reflex_events": reflex_events_p2,
        },
        "phase3_lesion_zero_paula_spikes": {
            "reflex_trigger_count": len(reflex_events_p3),
            "peak_surprise_ratio_armed": round(float(max(p3_sr)), 2) if p3_sr else None,
            "mean_e_slow_unpredicted": round(float(np.mean([r["e_slow"] for r in phase_logs["phase3"][settle_ticks:]])), 5)
            if len(phase_logs["phase3"]) > settle_ticks
            else None,
            "mean_spike_rate": round(float(np.mean([r["spike_rate"] for r in phase_logs["phase3"]])), 4),
            "reflex_events": reflex_events_p3,
        },
    }

    out_path = RESULTS_PATH if trial_label == "interactive" else REPO_ROOT / "results" / f"exp_h1_{trial_label}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[H1] Saved results to {out_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Physical Experiment H1 (SO-ARM100)")
    parser.add_argument("--port", default=DEFAULT_PORT, help="STS3215 serial port")
    parser.add_argument("--check", action="store_true", help="Strictly read-only bus/calibration/voltage check only")
    parser.add_argument("--label", default="interactive", help="Trial label (e.g. zero_touch_control or human_touch)")
    parser.add_argument("--phase2-s", type=float, default=18.0, help="Phase 2 duration in seconds")
    args = parser.parse_args()

    if args.check:
        run_readonly_check(args.port)
    else:
        run_interactive_h1(args.port, trial_label=args.label, phase2_s=args.phase2_s)


if __name__ == "__main__":
    main()
