#!/usr/bin/env python3
"""Experiment R2: Boundary-Free, Zero-Replay Continual Proprioceptive Learning on Physical SO-ARM100.

100% PAULA+ALERM faithful (imports Exp 13B PAULASpikingNetwork strictly read-only from neuron-model):
  - Collects real physical 40 Hz 6-DOF STS3215 proprioceptive windows across 4 sequential
    behavioral tasks (8 classes, 2 classes/task) on the desk SO-ARM100 arm:
      Task 0: Left vs Right Base Panning (Classes 0, 1)
      Task 1: Slow-Up vs Fast-Down Wrist Nodding (Classes 2, 3)
      Task 2: CW-Open vs CCW-Tight Wrist Roll & Gripper Flutter (Classes 4, 5)
      Task 3: In-Phase vs Anti-Phase Coupled 4-DOF Lissajous (Classes 6, 7)
  - Streams windows strictly sequentially (Task 0 -> 1 -> 2 -> 3) with 0% replay buffer,
    0% SVD, 0% backprop, 0% test-time task IDs, and 0% training boundary hooks in CL14 & CL15!
  - Evaluates across 3 seeds [11, 23, 44] comparing:
      CL4_FrozenHidden_DriftFree
      CL7_LiveHidden_Baseline
      CL12_OracleBoundary_HLOP
      CL14_BoundaryFree_AutoHLOP
      CL15_BoundaryFree_AutoHLOP_AutoGenSleep
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

torch.set_num_threads(2)

from frontier_lab.exp10d_disjoint_assembly_continual import _make_cil_net_v10
from frontier_lab.exp7b_zero_replay_continual_paula import compute_forgetting, summarize_dicts
from frontier_lab.paula_spiking_network import PAULASpikingNetwork
from safe_so100 import SafeSO100

SEEDS = [11, 23, 44]
DATA_PATH = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/so100_4task_8class_proprio.npz")
RESULTS_PATH = pathlib.Path("/Users/arterialist/Projects/agi-research/paula-so100/results/exp_r2_continual_hardware.json")


def regime_pose(work: dict[str, float], cls_id: int, t: float) -> dict[str, float]:
    """8 physically distinct, gentle (<= 0.45 rad/s), low-current multi-DOF behaviors."""
    p = dict(work)
    if cls_id == 0:  # Task 0: Left-biased pan
        p["shoulder_pan"] = work["shoulder_pan"] - 20.0 + 11.0 * math.sin(1.6 * t)
        p["gripper"] = 40.0
    elif cls_id == 1:  # Task 0: Right-biased pan
        p["shoulder_pan"] = work["shoulder_pan"] + 20.0 + 11.0 * math.sin(1.6 * t)
        p["gripper"] = 40.0
    elif cls_id == 2:  # Task 1: Slow upward-biased wrist nod
        p["wrist_flex"] = work["wrist_flex"] - 14.0 + 8.0 * math.sin(1.3 * t)
        p["elbow_flex"] = work["elbow_flex"] - 3.0 * math.sin(1.3 * t)
        p["gripper"] = 35.0
    elif cls_id == 3:  # Task 1: Faster downward-biased wrist bob
        p["wrist_flex"] = work["wrist_flex"] + 11.0 + 9.0 * math.sin(2.5 * t)
        p["elbow_flex"] = work["elbow_flex"] + 3.0 * math.sin(2.5 * t)
        p["gripper"] = 35.0
    elif cls_id == 4:  # Task 2: CW wrist roll + wide open gripper pulse
        p["wrist_roll"] = work["wrist_roll"] + 26.0 + 16.0 * math.sin(1.8 * t)
        p["gripper"] = 58.0 + 14.0 * math.sin(2.2 * t)
    elif cls_id == 5:  # Task 2: CCW wrist roll + narrow gripper flutter
        p["wrist_roll"] = work["wrist_roll"] - 26.0 + 16.0 * math.sin(1.8 * t)
        p["gripper"] = 28.0 + 10.0 * math.sin(2.8 * t)
    elif cls_id == 6:  # Task 3: In-phase coupled 4-DOF diagonal wave
        p["shoulder_pan"] = work["shoulder_pan"] + 16.0 * math.sin(1.7 * t)
        p["wrist_flex"] = work["wrist_flex"] + 10.0 * math.sin(1.7 * t)
        p["wrist_roll"] = work["wrist_roll"] + 20.0 * math.sin(1.7 * t)
        p["gripper"] = 45.0 + 12.0 * math.sin(1.7 * t)
    elif cls_id == 7:  # Task 3: Anti-phase coupled 4-DOF Lissajous
        p["shoulder_pan"] = work["shoulder_pan"] + 16.0 * math.sin(1.7 * t)
        p["wrist_flex"] = work["wrist_flex"] - 10.0 * math.cos(2.3 * t)
        p["wrist_roll"] = work["wrist_roll"] - 20.0 * math.sin(1.7 * t)
        p["gripper"] = 45.0 - 12.0 * math.cos(2.3 * t)
    return p


def collect_hardware_dataset() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    hz = 40.0
    dt = 1.0 / hz
    win_len = 30
    stride = 6  # ~450 ticks per class -> ~70 overlapping 0.75s real hardware windows/class (split chronologically into train/test!)
    ticks_per_class = 420  # 10.5s per class (~84s total gentle motion)

    arm = SafeSO100(
        port="/dev/cu.usbmodem5AB90651211",
        max_speed_rad_s=0.45,
        hz=hz,
        min_voltage_v=3.5,
        voltage_fault_ticks=6,
    )
    X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
    parked_clean = False
    max_temp = 0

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
                "gripper": 40.0,
            }
        )
        print("[R2] Staggered safe unfold to working pose...", flush=True)
        mid = dict(rest)
        mid["wrist_flex"] = work["wrist_flex"]
        mid["gripper"] = 40.0
        arm.move_to(mid, speed_rad_s=0.30, min_duration=1.2)
        arm.move_to(work, speed_rad_s=0.28, min_duration=1.4)

        for cls_id in range(8):
            if arm.aborted:
                break
            print(f"[R2 Collect] Recording real hardware Class {cls_id} (Task {cls_id // 2}) — 10.5s @ 40 Hz...", flush=True)
            arm.move_to(regime_pose(work, cls_id, 0.0), speed_rad_s=0.35, min_duration=0.9)
            raw_obs = []
            t_sim = 0.0
            for _ in range(ticks_per_class):
                t0 = time.perf_counter()
                t_sim += dt
                sent = arm.send_pose(regime_pose(work, cls_id, t_sim))
                fr = arm.read_telemetry(check_safety=True)
                max_temp = max(max_temp, max(fr.temp_c.values()))
                raw_obs.append(fr.to_feature_vector(sent))
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)

            seq = np.stack(raw_obs, axis=0)  # [420, 24]
            # Strictly chronological split (first 300 ticks train, last 120 ticks held-out test — zero leakage!)
            seq_tr = seq[:290]
            seq_te = seq[305:]  # 15-tick temporal gap between train and test!

            def slice_pp(s: np.ndarray) -> np.ndarray:
                wins = [s[i : i + win_len] for i in range(0, len(s) - win_len + 1, stride)]
                arr = np.stack(wins, axis=0)
                return np.concatenate([np.maximum(arr, 0.0), np.maximum(-arr, 0.0)], axis=-1).astype(np.float32)

            wt = slice_pp(seq_tr)
            we = slice_pp(seq_te)
            X_tr_list.append(wt)
            y_tr_list.append(np.full(len(wt), cls_id, dtype=np.int64))
            X_te_list.append(we)
            y_te_list.append(np.full(len(we), cls_id, dtype=np.int64))
            print(f"  Class {cls_id}: {len(wt)} train windows, {len(we)} held-out test windows | max_temp={max_temp} C", flush=True)

        arm.move_to(work, speed_rad_s=0.30, min_duration=0.9)
    finally:
        parked_clean = arm.park_and_disconnect()

    data = {
        "X_train": np.concatenate(X_tr_list, axis=0),
        "y_train": np.concatenate(y_tr_list, axis=0),
        "X_test": np.concatenate(X_te_list, axis=0),
        "y_test": np.concatenate(y_te_list, axis=0),
    }
    np.savez_compressed(DATA_PATH, **data)
    meta = {
        "parked_cleanly": parked_clean,
        "max_temp_c": max_temp,
        "train_shape": list(data["X_train"].shape),
        "test_shape": list(data["X_test"].shape),
    }
    return data, meta


def run_exp13b_on_hardware_data(data: dict[str, np.ndarray]) -> dict[str, Any]:
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_te, y_te = data["X_test"], data["y_test"]
    num_classes = 8
    n_tasks = 4
    cls_per_task = 2
    epochs_per_task = 12
    batch_size = 16
    max_delay = 10

    rungs = [
        "CL4_FrozenHidden_DriftFree",
        "CL7_LiveHidden_Baseline",
        "CL12_OracleBoundary_HLOP",
        "CL14_BoundaryFree_AutoHLOP",
        "CL15_BoundaryFree_AutoHLOP_AutoGenSleep",
    ]
    per_rung_rows: dict[str, list[dict[str, Any]]] = {r: [] for r in rungs}

    print(
        f"\n=== [Exp R2 Real SO-ARM100] 4-Task CIL (8 physical regimes, train={X_tr.shape}, test={X_te.shape}, "
        "0% replay, 0% SVD, 0% backprop, 0% boundary hooks in CL14/15) ===",
        flush=True,
    )

    for s in SEEDS:
        print(f"--- Seed {s} ---", flush=True)
        rng = np.random.default_rng(s + 909)
        flat_stream: list[tuple[np.ndarray, np.ndarray]] = []
        eval_ends: list[int] = []
        for tid in range(n_tasks):
            lo, hi = tid * cls_per_task, (tid + 1) * cls_per_task
            tm = (y_tr >= lo) & (y_tr < hi)
            xt, yt = X_tr[tm], y_tr[tm]
            for _ in range(epochs_per_task):
                perm = rng.permutation(len(xt))
                for s0 in range(0, len(xt), batch_size):
                    idx = perm[s0 : s0 + batch_size]
                    if len(idx) > 0:
                        flat_stream.append((xt[idx], yt[idx]))
            eval_ends.append(len(flat_stream))
        t0_mask = y_tr < cls_per_task

        for rung in rungs:
            t0 = time.perf_counter()
            base_rung = (
                "CL4_FrozenHidden_DriftFree"
                if rung == "CL4_FrozenHidden_DriftFree"
                else "CL7_Round9_LiveHidden_SurpriseRecruit"
            )
            net = _make_cil_net_v10(
                base_rung,
                in_dim=X_tr.shape[2],
                num_classes=num_classes,
                max_delay=max_delay,
                seed=s,
            )
            if rung in ("CL12_OracleBoundary_HLOP", "CL14_BoundaryFree_AutoHLOP", "CL15_BoundaryFree_AutoHLOP_AutoGenSleep"):
                cfg_h = net.cfg
                cfg_h.hlop_subspace_dim = 40
                cfg_h.hlop_eta = 0.03
                cfg_h.hlop_proj_strength = 0.85
                if rung in ("CL14_BoundaryFree_AutoHLOP", "CL15_BoundaryFree_AutoHLOP_AutoGenSleep"):
                    cfg_h.hlop_online_streaming = True
                    cfg_h.hlop_work_dim = 6
                    cfg_h.surprise_trigger_delta = 0.12
                    cfg_h.surprise_min_steps = 45
                    cfg_h.surprise_warmup_steps = 20
                if rung == "CL15_BoundaryFree_AutoHLOP_AutoGenSleep":
                    cfg_h.wake_pred_observer = True
                    cfg_h.eta_pred_aux = 0.015
                    cfg_h.auto_sleep_enabled = True
                    cfg_h.auto_sleep_mode = "generative_src"
                    cfg_h.auto_sleep_steps = 25
                    cfg_h.auto_sleep_noise_std = 0.18
                    cfg_h.auto_sleep_lr_ro = 0.006
                    cfg_h.auto_sleep_lr_hid = 0.0012
                net = PAULASpikingNetwork(
                    X_tr.shape[2], [256], num_classes, cfg=cfg_h, learn_hidden=True, hid_init_scale=4.0, seed=s
                )

            net.pretrain_predictive_unsupervised(X_tr[t0_mask], epochs=6, batch_size=16, seed=s)

            R = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            sp_list = []
            prev_end = 0
            for tid, end_idx in enumerate(eval_ends):
                seg_batches = flat_stream[prev_end:end_idx]
                for b_i, (xb_np, yb_np) in enumerate(seg_batches):
                    ep_approx = int((b_i * epochs_per_task) / max(1, len(seg_batches)))
                    lrs = (
                        0.70
                        if rung in ("CL14_BoundaryFree_AutoHLOP", "CL15_BoundaryFree_AutoHLOP_AutoGenSleep")
                        else (0.4 + 0.6 * 0.5 * (1.0 + float(np.cos(np.pi * ep_approx / max(1, epochs_per_task)))))
                    )
                    st = net.train_step_online(torch.from_numpy(xb_np), torch.from_numpy(yb_np), lr_scale=lrs)
                    sp_list.append(st["spikes"])

                if rung == "CL12_OracleBoundary_HLOP":
                    lo, hi = tid * cls_per_task, (tid + 1) * cls_per_task
                    tr_m = (y_tr >= lo) & (y_tr < hi)
                    net.consolidate_hlop_subspace(X_tr[tr_m], n_new=6, steps=25, batch_size=32)

                preds = net.predict_scores(X_te, batch_size=32).argmax(axis=1)
                for ev_tid in range(tid + 1):
                    elo, ehi = ev_tid * cls_per_task, (ev_tid + 1) * cls_per_task
                    em = (y_te >= elo) & (y_te < ehi)
                    R[tid, ev_tid] = float((preds[em] == y_te[em]).mean() * 100.0) if np.any(em) else 0.0
                prev_end = end_idx

            dt_s = time.perf_counter() - t0
            final_row = R[n_tasks - 1, :].tolist()
            used_dims = float(net.hidden_layers[0]._hlop_used) if net.hidden_layers else 0.0
            n_trig = float(len(net.auto_trigger_steps))
            rec = {
                "cl_acc": float(np.mean(final_row)),
                "cl_forget": compute_forgetting(R),
                "task0_final": float(R[n_tasks - 1, 0]),
                "per_task_final_acc": final_row,
                "mean_spikes": float(np.mean(sp_list)),
                "n_auto_triggers": n_trig,
                "hlop_used_dims": used_dims,
                "time_s": round(dt_s, 1),
            }
            per_rung_rows[rung].append(rec)
            print(
                f"  {rung:42s}: cl_acc={rec['cl_acc']:.2f}% | forget={rec['cl_forget']:.2f}% | "
                f"task0={rec['task0_final']:.2f}% | trig={int(n_trig)} dims={int(used_dims)} | t={dt_s:.1f}s",
                flush=True,
            )

    return {r: summarize_dicts(rows) for r, rows in per_rung_rows.items()}


def main() -> None:
    if "--eval-only" in sys.argv and DATA_PATH.is_file():
        d = dict(np.load(DATA_PATH))
        meta = {"source": "cached_hardware_npz", "train_shape": list(d["X_train"].shape), "test_shape": list(d["X_test"].shape)}
    else:
        d, meta = collect_hardware_dataset()

    suite = run_exp13b_on_hardware_data(d)
    out = {
        "experiment": "R2_BoundaryFree_ZeroReplay_Continual_SO100_Hardware",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware_collection": meta,
        "seeds": SEEDS,
        "results": suite,
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Experiment R2 results -> {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
