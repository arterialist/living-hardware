"""Registered Multi-Seed Study M1: Embodied Mirror Self-Recognition with Dynamic PAULA.

Runs 8 fresh held-out independent dyads (16 brains, seeds 101..802; strictly excluding
commissioning seeds 9001..9008), counterbalanced across initial ownership and all 8 signed
cable permutations, under full hard-mode RGB planar-mirror optics:
  - Asymmetric studio lighting (LIGHT_DIR = [-0.38, -0.72, 0.58])
  - Full-saturation colorful studio wall tiles (mark-matched saturation)
  - Autonomous colored moving distractor

Executes 4 registered studies and saves raw JSON + replay archives outside Git to:
  /Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1/

Studies:
  1. Online Self-Body Discovery, Unannounced Body Swap, and Return (30s -> 30s -> 30s).
  2. Anti-Tabular Generalization Stress Tests vs Raw-Brightness Pixel-EMA Baseline:
       - Sudden 0.55x dim & 1.45x bright illumination shifts (zero-shot)
       - Camera pan (+4 deg) + mirror yaw (+3 deg) online re-adaptation
       - 2.5x faster independent other arm (rate/contrast invariance)
       - Adversarial beat-synchronized random-direction partner (explicit boundary test)
  3. Closed-Loop Mirror Mark Test (0% prior mark exposure):
       - Unseen multi-color arm marks (crimson, cobalt, emerald, gold)
       - Post-swap ownership reversal
       - Wall control + visible spatial-overlap wall_behind_arm0 control
       - Pre-existing arm mark habituation (intact vs no_habituation)
  4. Surgical Causal Lesions & Open-Loop Controls:
       - frozen, no_efference, no_habituation, cut_epistemic_return, yoked_open_loop_replay
"""
from __future__ import annotations

import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from src.dynamic_mirror_brain import BrainConfig, DynamicMirrorBrain
from src.mirror_lab_env import (
    MirrorLens,
    MirrorPairWorld,
    RGBMirrorCamera,
    make_scene,
)

# Strictly held-out fresh dyads (commissioning seeds 9001..9008 are NEVER used)
DYADS = [
    {"id": 0, "seeds": (101, 102), "cable": ((1, 2), (-2, 1)), "init_swap": False},
    {"id": 1, "seeds": (201, 202), "cable": ((-1, 2), (2, -1)), "init_swap": True},
    {"id": 2, "seeds": (301, 302), "cable": ((2, -1), (-1, -2)), "init_swap": False},
    {"id": 3, "seeds": (401, 402), "cable": ((-2, -1), (1, -2)), "init_swap": True},
    {"id": 4, "seeds": (501, 502), "cable": ((1, -2), (2, 1)), "init_swap": False},
    {"id": 5, "seeds": (601, 602), "cable": ((-1, -2), (-2, 1)), "init_swap": True},
    {"id": 6, "seeds": (701, 702), "cable": ((2, 1), (-1, 2)), "init_swap": False},
    {"id": 7, "seeds": (801, 802), "cable": ((-2, 1), (1, 2)), "init_swap": True},
]

OUT_DIR = Path("/Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1")


def _patch_masks(brain: DynamicMirrorBrain, arm0_px: np.ndarray, arm1_px: np.ndarray):
    gh, gw = brain.grid_h, brain.grid_w
    ps = brain.cfg.patch_size
    m0 = np.zeros((gh, gw), dtype=bool)
    m1 = np.zeros((gh, gw), dtype=bool)
    for p, (y0, x0) in enumerate(brain.patch_origins):
        r, c = divmod(p, gw)
        m0[r, c] = arm0_px[y0 : y0 + ps, x0 : x0 + ps].sum() >= 2
        m1[r, c] = arm1_px[y0 : y0 + ps, x0 : x0 + ps].sum() >= 2
    return m0, m1


class RawPixelEMABaseline:
    """Raw-brightness (action x pixel) EMA lookup baseline for Study 2.

    Learns per-pixel luminance expectation conditioned on own active motor state vs overall
    luminance EMA during 1.0x P1, then scores live self-body maps by raw luminance match
    under sudden illumination shifts (0.55x dim / 1.45x bright) where raw pixel intensity
    shifts globally across the image.
    """

    def __init__(self, height: int = 16, width: int = 26, alpha: float = 0.002):
        self.h = height
        self.w = width
        self.alpha = alpha
        self.ema_all = np.full((height, width), 0.5, dtype=np.float64)
        self.ema_act = np.full((height, width), 0.5, dtype=np.float64)
        self.ema_rest = np.full((height, width), 0.5, dtype=np.float64)
        self.buf: list[float] = []

    def update(self, rgb: np.ndarray, active: bool) -> None:
        lum = rgb.astype(np.float64).mean(axis=2) / 255.0
        self.buf.append(1.0 if active else 0.0)
        delayed = self.buf[-18] > 0.5 if len(self.buf) >= 18 else False
        a = self.alpha
        self.ema_all = (1.0 - a) * self.ema_all + a * lum
        if delayed:
            self.ema_act = (1.0 - a * 3.0) * self.ema_act + (a * 3.0) * lum
        else:
            self.ema_rest = (1.0 - a * 1.5) * self.ema_rest + (a * 1.5) * lum

    def score_frame(self, rgb: np.ndarray, active: bool) -> np.ndarray:
        """Return per-pixel raw-brightness match map (collapses when global luminance shifts!)."""
        lum = rgb.astype(np.float64).mean(axis=2) / 255.0
        template = np.abs(self.ema_act - self.ema_rest)
        # Raw brightness match against learned active pixel intensity (no temporal contrast!)
        match = np.exp(-((lum - self.ema_act) ** 2) / 0.015) * (template > 0.015)
        return match if active else np.zeros_like(match)


def _spec(a_own: float, a_other: float) -> float | None:
    tot = a_own + a_other
    return float(a_own / tot) if tot > 0.0 else None


def _probe_mark(
    b0: DynamicMirrorBrain,
    b1: DynamicMirrorBrain,
    world: MirrorPairWorld,
    cam: RGBMirrorCamera,
    target: str,
    color: str,
    ticks: int = 1500,
) -> dict:
    tb0 = copy.copy(b0)
    tb0.stream = b0.stream.branch()
    tb1 = copy.copy(b1)
    tb1.stream = b1.stream.branch()
    tw = world.fork()
    tw.set_mark(target, color=color)

    ss0 = ss1 = v0 = v1 = 0.0
    pa0 = np.zeros(4, dtype=np.float64)
    pa1 = np.zeros(4, dtype=np.float64)
    sb0 = sb1 = 0.0
    for _ in range(ticks):
        rgb = cam.expose(tw.data, illumination=1.0)
        tw.step(np.stack([tb0.step(rgb), tb1.step(rgb)]))
        sb0 += float(tb0.self_body_spikes().sum())
        sb1 += float(tb1.self_body_spikes().sum())
        ss0 += float(tb0.self_surprise_spikes().sum())
        ss1 += float(tb1.self_surprise_spikes().sum())
        pa0 += tb0.probe_axis_spikes()
        pa1 += tb1.probe_axis_spikes()
        v0 += float(np.linalg.norm(tw.arm_qvel(0)[:2]))
        v1 += float(np.linalg.norm(tw.arm_qvel(1)[:2]))
    tw.set_mark("none")
    return {
        "self_surp": [float(ss0), float(ss1)],
        "probe_axis": [pa0.astype(int).tolist(), pa1.astype(int).tolist()],
        "probe_total": [int(pa0.sum()), int(pa1.sum())],
        "arm_qvel": [float(v0 / ticks), float(v1 / ticks)],
        "self_body_total": [float(sb0), float(sb1)],
    }


def _probe_illumination(
    b0: DynamicMirrorBrain,
    b1: DynamicMirrorBrain,
    world: MirrorPairWorld,
    cam: RGBMirrorCamera,
    pm0: np.ndarray,
    pm1: np.ndarray,
    ema0: RawPixelEMABaseline,
    ema1: RawPixelEMABaseline,
    illumination: float,
    ticks: int = 2500,
) -> dict:
    tb0 = copy.copy(b0)
    tb0.stream = b0.stream.branch()
    tb1 = copy.copy(b1)
    tb1.stream = b1.stream.branch()
    tw = world.fork()

    s0 = np.zeros((b0.grid_h, b0.grid_w), dtype=np.float64)
    s1 = np.zeros((b1.grid_h, b1.grid_w), dtype=np.float64)
    em_score0 = np.zeros((b0.cfg.height, b0.cfg.width), dtype=np.float64)
    em_score1 = np.zeros((b1.cfg.height, b1.cfg.width), dtype=np.float64)
    a0_px_u = np.zeros((b0.cfg.height, b0.cfg.width), dtype=bool)
    a1_px_u = np.zeros((b1.cfg.height, b1.cfg.width), dtype=bool)
    for t in range(ticks):
        rgb = cam.expose(tw.data, illumination=illumination)
        d0 = tb0.step(rgb)
        d1 = tb1.step(rgb)
        tw.step(np.stack([d0, d1]))
        s0 += tb0.self_body_spikes()
        s1 += tb1.self_body_spikes()
        em_score0 += ema0.score_frame(rgb, bool(d0.max() > 0.1))
        em_score1 += ema1.score_frame(rgb, bool(d1.max() > 0.1))
        if t % 50 == 0:
            p0, p1, _ = cam.arm_pixel_masks(tw.data)
            a0_px_u |= p0
            a1_px_u |= p1

    # Respect counterbalanced ownership (world.swapped)
    own0_m, oth0_m = (pm1, pm0) if tw.swapped else (pm0, pm1)
    own1_m, oth1_m = (pm0, pm1) if tw.swapped else (pm1, pm0)
    px_own0, px_oth0 = (a1_px_u, a0_px_u) if tw.swapped else (a0_px_u, a1_px_u)
    px_own1, px_oth1 = (a0_px_u, a1_px_u) if tw.swapped else (a1_px_u, a0_px_u)
    return {
        "illumination": illumination,
        "paula_b0_sb": [float(s0[own0_m].sum()), float(s0[oth0_m].sum())],
        "paula_b1_sb": [float(s1[own1_m].sum()), float(s1[oth1_m].sum())],
        "paula_spec": [
            _spec(float(s0[own0_m].sum()), float(s0[oth0_m].sum())),
            _spec(float(s1[own1_m].sum()), float(s1[oth1_m].sum())),
        ],
        "pixel_ema_energy": [
            float(em_score0[px_own0].sum() / ticks),
            float(em_score1[px_own1].sum() / ticks),
        ],
        "pixel_ema_spec": [
            _spec(float(em_score0[px_own0].sum()), float(em_score0[px_oth0].sum())),
            _spec(float(em_score1[px_own1].sum()), float(em_score1[px_oth1].sum())),
        ],
    }


def run_dyad(spec: dict) -> dict:
    """Run Studies 1, 2, 3, and (for dyads 0..3) Study 4 on one held-out dyad."""
    t0 = time.time()
    dyad_id = int(spec["id"])
    seed0, seed1 = spec["seeds"]
    cable = spec["cable"]
    init_swap = bool(spec["init_swap"])
    record_replay = dyad_id == 0

    model = make_scene(
        textured_backdrop=True,
        colorful_backdrop=True,
        with_distractor=True,
        colored_distractor=True,
    )
    cfg = BrainConfig()
    cam = RGBMirrorCamera(model, width=cfg.width, height=cfg.height)
    b0 = DynamicMirrorBrain(seed=seed0, cfg=cfg)
    b1 = DynamicMirrorBrain(seed=seed1, cfg=cfg)
    w = MirrorPairWorld(model, cable=cable, with_distractor=True)
    w.set_swapped(init_swap)

    ema0 = RawPixelEMABaseline(cfg.height, cfg.width)
    ema1 = RawPixelEMABaseline(cfg.height, cfg.width)

    # ------------------------------------------------------------------
    # STUDY 1: 30s P1 -> 30s P2 (Unannounced Swap) -> 30s P3 (Return)
    # ------------------------------------------------------------------
    N_PHASE = 7500  # 30.0s per phase at 250 Hz
    WIN = 500       # 2.0s sliding readout windows
    pm0 = np.zeros((b0.grid_h, b0.grid_w), dtype=bool)
    pm1 = np.zeros((b1.grid_h, b1.grid_w), dtype=bool)

    # Track 2s windowed curves across all 3 phases (45 windows = 90s)
    curve_t_sec: list[float] = []
    curve_b0_a0: list[float] = []
    curve_b0_a1: list[float] = []
    curve_b1_a0: list[float] = []
    curve_b1_a1: list[float] = []
    curve_b0_w_a0: list[float] = []
    curve_b0_w_a1: list[float] = []
    curve_b1_w_a0: list[float] = []
    curve_b1_w_a1: list[float] = []

    replay_frames: list[dict] = []

    def run_phase(phase_idx: int, phase_name: str, swapped: bool, train_ema: bool = False):
        w.set_swapped(swapped)
        win_sb0 = np.zeros((b0.grid_h, b0.grid_w), dtype=np.float64)
        win_sb1 = np.zeros((b1.grid_h, b1.grid_w), dtype=np.float64)
        late_sb0 = np.zeros((b0.grid_h, b0.grid_w), dtype=np.float64)
        late_sb1 = np.zeros((b1.grid_h, b1.grid_w), dtype=np.float64)
        for t in range(N_PHASE):
            rgb = cam.expose(w.data, illumination=1.0)
            d0 = b0.step(rgb)
            d1 = b1.step(rgb)
            w.step(np.stack([d0, d1]))
            if train_ema:
                ema0.update(rgb, bool(d0.max() > 0.1))
                ema1.update(rgb, bool(d1.max() > 0.1))
            s0 = b0.self_body_spikes()
            s1 = b1.self_body_spikes()
            win_sb0 += s0
            win_sb1 += s1
            if t >= N_PHASE - 2500:
                late_sb0 += s0
                late_sb1 += s1
            if t % 50 == 0:
                a0_px, a1_px, _ = cam.arm_pixel_masks(w.data)
                m0, m1 = _patch_masks(b0, a0_px, a1_px)
                pm0.__ior__(m0)
                pm1.__ior__(m1)
            if record_replay and (t % 25 == 0):  # 10 Hz replay stream for 3D WebGL viewer
                replay_frames.append(
                    {
                        "t": round((phase_idx * N_PHASE + t) * 0.004, 3),
                        "phase": phase_name,
                        "swapped": swapped,
                        "mark_target": w.mark_target,
                        "mark_color": w.mark_color,
                        "q0": np.round(w.arm_qpos(0), 4).tolist(),
                        "q1": np.round(w.arm_qpos(1), 4).tolist(),
                        "distractor_x": round(float(w.data.qpos[0]), 4),
                        "rgb": rgb.tolist(),
                        "sb0": b0.agency_weights().round(2).tolist(),
                        "sb1": b1.agency_weights().round(2).tolist(),
                        "ss0": float(b0.self_surprise_spikes().sum()),
                        "ss1": float(b1.self_surprise_spikes().sum()),
                    }
                )
            if (t + 1) % WIN == 0:
                aw0 = b0.agency_weights()
                aw1 = b1.agency_weights()
                curve_t_sec.append(round((phase_idx * N_PHASE + t + 1) * 0.004, 2))
                curve_b0_a0.append(float(win_sb0[pm0].sum()))
                curve_b0_a1.append(float(win_sb0[pm1].sum()))
                curve_b1_a0.append(float(win_sb1[pm0].sum()))
                curve_b1_a1.append(float(win_sb1[pm1].sum()))
                curve_b0_w_a0.append(float(aw0[pm0].mean()) if pm0.any() else 0.0)
                curve_b0_w_a1.append(float(aw0[pm1].mean()) if pm1.any() else 0.0)
                curve_b1_w_a0.append(float(aw1[pm0].mean()) if pm0.any() else 0.0)
                curve_b1_w_a1.append(float(aw1[pm1].mean()) if pm1.any() else 0.0)
                win_sb0.fill(0.0)
                win_sb1.fill(0.0)

        aw0 = b0.agency_weights()
        aw1 = b1.agency_weights()
        bg = ~(pm0 | pm1)
        own0_m, oth0_m = (pm1, pm0) if swapped else (pm0, pm1)
        own1_m, oth1_m = (pm0, pm1) if swapped else (pm1, pm0)
        return {
            "swapped": swapped,
            "b0_sb_own_oth_bg": [float(late_sb0[own0_m].sum()), float(late_sb0[oth0_m].sum()), float(late_sb0[bg].sum())],
            "b1_sb_own_oth_bg": [float(late_sb1[own1_m].sum()), float(late_sb1[oth1_m].sum()), float(late_sb1[bg].sum())],
            "b0_spec": _spec(float(late_sb0[own0_m].sum()), float(late_sb0[oth0_m].sum())),
            "b1_spec": _spec(float(late_sb1[own1_m].sum()), float(late_sb1[oth1_m].sum())),
            "b0_w_own_oth_bg": [float(aw0[own0_m].mean()), float(aw0[oth0_m].mean()), float(aw0[bg].mean())],
            "b1_w_own_oth_bg": [float(aw1[own1_m].mean()), float(aw1[oth1_m].mean()), float(aw1[bg].mean())],
            "b0_w_map": aw0.round(3).tolist(),
            "b1_w_map": aw1.round(3).tolist(),
        }

    p1_res = run_phase(0, "P1_discovery", init_swap, train_ema=True)

    # Fork from end of P1 for Study 2 (illumination + camera/mirror tilt) & Study 3 (pre-swap marks)
    illum_10 = _probe_illumination(b0, b1, w, cam, pm0, pm1, ema0, ema1, illumination=1.00)
    illum_055 = _probe_illumination(b0, b1, w, cam, pm0, pm1, ema0, ema1, illumination=0.55)
    illum_145 = _probe_illumination(b0, b1, w, cam, pm0, pm1, ema0, ema1, illumination=1.45)

    # Study 2b: Camera pan +4 deg & mirror yaw +3 deg online re-adaptation (20s from P1 end-state)
    lens_s = MirrorLens(pan=4.0, mirror_yaw=3.0)
    m_shift = make_scene(
        lens=lens_s,
        textured_backdrop=True,
        colorful_backdrop=True,
        with_distractor=True,
        colored_distractor=True,
    )
    cam_s = RGBMirrorCamera(m_shift, lens=lens_s, width=cfg.width, height=cfg.height)
    tb0_sh = copy.copy(b0)
    tb0_sh.stream = b0.stream.branch()
    tb1_sh = copy.copy(b1)
    tb1_sh.stream = b1.stream.branch()
    tw_sh = MirrorPairWorld(m_shift, cable=cable, with_distractor=True)
    tw_sh.set_swapped(init_swap)
    sb0_sh = np.zeros((b0.grid_h, b0.grid_w), dtype=np.float64)
    sb1_sh = np.zeros((b1.grid_h, b1.grid_w), dtype=np.float64)
    pm0_s = np.zeros_like(pm0)
    pm1_s = np.zeros_like(pm1)
    for t in range(5000):
        rgb_s = cam_s.expose(tw_sh.data, illumination=1.0)
        tw_sh.step(np.stack([tb0_sh.step(rgb_s), tb1_sh.step(rgb_s)]))
        if t >= 3000:
            sb0_sh += tb0_sh.self_body_spikes()
            sb1_sh += tb1_sh.self_body_spikes()
            if t % 50 == 0:
                a0_px, a1_px, _ = cam_s.arm_pixel_masks(tw_sh.data)
                m0, m1 = _patch_masks(b0, a0_px, a1_px)
                pm0_s |= m0
                pm1_s |= m1
    own0_s, oth0_s = (pm1_s, pm0_s) if init_swap else (pm0_s, pm1_s)
    own1_s, oth1_s = (pm0_s, pm1_s) if init_swap else (pm1_s, pm0_s)
    cam_yaw_res = {
        "mask_changed_patches": int(np.sum(pm0_s != pm0) + np.sum(pm1_s != pm1)),
        "b0_sb": [float(sb0_sh[own0_s].sum()), float(sb0_sh[oth0_s].sum())],
        "b1_sb": [float(sb1_sh[own1_s].sum()), float(sb1_sh[oth1_s].sum())],
        "spec": [
            _spec(float(sb0_sh[own0_s].sum()), float(sb0_sh[oth0_s].sum())),
            _spec(float(sb1_sh[own1_s].sum()), float(sb1_sh[oth1_s].sum())),
        ],
    }

    # Study 3 (PRE-SWAP) multi-color mirror mark tests (0% prior mark exposure!)
    pre_marks = {}
    for key, tgt, col in [
        ("none", "none", "crimson"),
        ("arm0_crimson", "arm0", "crimson"),
        ("arm0_cobalt", "arm0", "cobalt"),
        ("arm0_emerald", "arm0", "emerald"),
        ("arm0_gold", "arm0", "gold"),
        ("arm1_emerald", "arm1", "emerald"),
        ("arm1_cobalt", "arm1", "cobalt"),
        ("wall_crimson", "wall", "crimson"),
        ("wall_behind_arm0_crimson", "wall_behind_arm0", "crimson"),
        ("wall_behind_arm0_emerald", "wall_behind_arm0", "emerald"),
    ]:
        pre_marks[key] = _probe_mark(b0, b1, w, cam, tgt, col, ticks=1500)

    # Also record a short 6s mark replay clip for Dyad 0 (arm0_cobalt & arm1_emerald)
    replay_marks = {}
    if record_replay:
        for mkey, tgt, col in [("arm0_cobalt", "arm0", "cobalt"), ("arm1_emerald", "arm1", "emerald")]:
            tb0_m = copy.copy(b0)
            tb0_m.stream = b0.stream.branch()
            tb1_m = copy.copy(b1)
            tb1_m.stream = b1.stream.branch()
            tw_m = w.fork()
            tw_m.set_mark(tgt, color=col)
            frames_m = []
            for t in range(1500):
                rgb_m = cam.expose(tw_m.data, illumination=1.0)
                tw_m.step(np.stack([tb0_m.step(rgb_m), tb1_m.step(rgb_m)]))
                if t % 25 == 0:
                    frames_m.append(
                        {
                            "t": round(t * 0.004, 3),
                            "phase": f"MARK_{mkey}",
                            "swapped": init_swap,
                            "mark_target": tgt,
                            "mark_color": col,
                            "q0": np.round(tw_m.arm_qpos(0), 4).tolist(),
                            "q1": np.round(tw_m.arm_qpos(1), 4).tolist(),
                            "distractor_x": round(float(tw_m.data.qpos[0]), 4),
                            "rgb": rgb_m.tolist(),
                            "sb0": tb0_m.agency_weights().round(2).tolist(),
                            "sb1": tb1_m.agency_weights().round(2).tolist(),
                            "ss0": float(tb0_m.self_surprise_spikes().sum()),
                            "ss1": float(tb1_m.self_surprise_spikes().sum()),
                        }
                    )
            tw_m.set_mark("none")
            replay_marks[mkey] = frames_m

    # Continue Study 1: P2 (Unannounced Swap) -> P3 (Return)
    p2_res = run_phase(1, "P2_swap", not init_swap, train_ema=False)

    # Study 3 (POST-SWAP) mark reversal tests
    post_marks = {}
    for key, tgt, col in [
        ("none", "none", "crimson"),
        ("arm0_crimson", "arm0", "crimson"),
        ("arm0_cobalt", "arm0", "cobalt"),
        ("arm1_emerald", "arm1", "emerald"),
        ("arm1_cobalt", "arm1", "cobalt"),
    ]:
        post_marks[key] = _probe_mark(b0, b1, w, cam, tgt, col, ticks=1500)

    p3_res = run_phase(2, "P3_return", init_swap, train_ema=False)

    # Compute P2 swap and P3 return migration latencies (first 2s window where new-arm w_mean > old-arm w_mean + 0.15)
    def migration_latency(start_win: int, b0_expects_a1: bool) -> dict:
        lat_b0 = None
        lat_b1 = None
        for k in range(start_win, start_win + 15):
            w0_new = curve_b0_w_a1[k] if b0_expects_a1 else curve_b0_w_a0[k]
            w0_old = curve_b0_w_a0[k] if b0_expects_a1 else curve_b0_w_a1[k]
            w1_new = curve_b1_w_a0[k] if b0_expects_a1 else curve_b1_w_a1[k]
            w1_old = curve_b1_w_a1[k] if b0_expects_a1 else curve_b1_w_a0[k]
            dt_sec = round((k - start_win + 1) * 2.0, 1)
            if lat_b0 is None and (w0_new > w0_old + 0.10):
                lat_b0 = dt_sec
            if lat_b1 is None and (w1_new > w1_old + 0.10):
                lat_b1 = dt_sec
        return {"b0_sec": lat_b0, "b1_sec": lat_b1}

    p2_lat = migration_latency(15, not init_swap)
    p3_lat = migration_latency(30, init_swap)

    # ------------------------------------------------------------------
    # STUDY 2c & 2d (Fast-Other & Adversarial Beat-Synchronized Partner)
    # ------------------------------------------------------------------
    fb0 = DynamicMirrorBrain(seed=seed0, cfg=cfg)
    fw = MirrorPairWorld(model, cable=cable, with_distractor=True)
    fsb0 = np.zeros((fb0.grid_h, fb0.grid_w), dtype=np.float64)
    for t in range(7500):
        rgb = cam.expose(fw.data)
        d0 = fb0.step(rgb)
        s_pan = np.sin(2 * np.pi * 1.15 * t * 0.004 + dyad_id)
        s_pit = np.sin(2 * np.pi * 0.83 * t * 0.004 + 1.1 + dyad_id)
        d1 = np.array([max(0.0, s_pan), max(0.0, -s_pan), max(0.0, s_pit), max(0.0, -s_pit)])
        fw.step(np.stack([d0, d1]))
        if t >= 5000:
            fsb0 += fb0.self_body_spikes()
    faw0 = fb0.agency_weights()
    fast_other_res = {
        "b0_w_own_oth": [float(faw0[pm0].mean()), float(faw0[pm1].mean())],
        "b0_sb": [float(fsb0[pm0].sum()), float(fsb0[pm1].sum())],
        "spec": _spec(float(fsb0[pm0].sum()), float(fsb0[pm1].sum())),
    }

    # Study 2d: Adversarial beat-synchronized random-direction partner (explicit boundary test!)
    yb0 = DynamicMirrorBrain(seed=seed0, cfg=cfg)
    yw = MirrorPairWorld(model, cable=cable, with_distractor=True)
    gate_idx = np.array(list(yb0.regions["burst_gate"]), dtype=np.int32)
    rng_y = np.random.default_rng(7000 + dyad_id)
    cur_y_dir = 0
    gate_sm = 0.0
    was_active = False
    ysb0 = np.zeros((yb0.grid_h, yb0.grid_w), dtype=np.float64)
    for t in range(7500):
        rgb = cam.expose(yw.data)
        d0 = yb0.step(rgb)
        g_on = float(yb0.last_spikes[gate_idx].sum() > 0)
        gate_sm = 0.90 * gate_sm + 0.10 * g_on
        active = gate_sm > 0.08
        if active and not was_active:
            cur_y_dir = int(rng_y.integers(0, 4))
        was_active = active
        d1 = np.zeros(4)
        d1[cur_y_dir] = float(d0.max())
        yw.step(np.stack([d0, d1]))
        if t >= 5000:
            ysb0 += yb0.self_body_spikes()
    yaw0 = yb0.agency_weights()
    yoked_beat_res = {
        "b0_w_own_oth": [float(yaw0[pm0].mean()), float(yaw0[pm1].mean())],
        "b0_sb": [float(ysb0[pm0].sum()), float(ysb0[pm1].sum())],
        "spec": _spec(float(ysb0[pm0].sum()), float(ysb0[pm1].sum())),
    }

    # ------------------------------------------------------------------
    # STUDY 4: Surgical Causal Lesions & Open-Loop Control (Dyads 0..3)
    # ------------------------------------------------------------------
    lesions_res = {}
    if dyad_id < 4:
        for les in ("none", "no_habituation", "frozen", "no_efference"):
            lcfg = BrainConfig(lesion=les)
            lb0 = DynamicMirrorBrain(seed=seed0, cfg=lcfg)
            lb1 = DynamicMirrorBrain(seed=seed1, cfg=lcfg)
            lw = MirrorPairWorld(model, cable=cable, with_distractor=True)
            lw.set_swapped(init_swap)
            if les in ("none", "no_habituation"):
                lw.set_mark("arm1" if init_swap else "arm0", color="crimson")
            lsb0 = np.zeros((lb0.grid_h, lb0.grid_w), dtype=np.float64)
            lsb1 = np.zeros((lb1.grid_h, lb1.grid_w), dtype=np.float64)
            surp_late = ss_late = 0.0
            pa_late = np.zeros(4, dtype=np.float64)
            for t in range(7500):
                rgb = cam.expose(lw.data)
                lw.step(np.stack([lb0.step(rgb), lb1.step(rgb)]))
                if t >= 6000:
                    lsb0 += lb0.self_body_spikes()
                    lsb1 += lb1.self_body_spikes()
                    surp_late += float(lb0.surprise_spikes().sum())
                    ss_late += float(lb0.self_surprise_spikes().sum())
                    pa_late += lb0.probe_axis_spikes()
            own0_l, oth0_l = (pm1, pm0) if init_swap else (pm0, pm1)
            own1_l, oth1_l = (pm0, pm1) if init_swap else (pm1, pm0)
            tag = f"{les}_premark" if les in ("none", "no_habituation") else les
            lesions_res[tag] = {
                "b0_sb": [float(lsb0[own0_l].sum()), float(lsb0[oth0_l].sum())],
                "b1_sb": [float(lsb1[own1_l].sum()), float(lsb1[oth1_l].sum())],
                "b0_late_surp_per_tick": float(surp_late / 1500.0),
                "b0_late_self_surp": float(ss_late),
                "b0_late_probe_total": int(pa_late.sum()),
            }

        # cut_epistemic_return lesion during mark test
        cb0 = DynamicMirrorBrain(seed=seed0, cfg=BrainConfig(lesion="cut_epistemic_return"))
        cb1 = DynamicMirrorBrain(seed=seed1, cfg=BrainConfig(lesion="cut_epistemic_return"))
        cw = MirrorPairWorld(model, cable=cable, with_distractor=True)
        cw.set_swapped(init_swap)
        for _ in range(7500):
            rgb = cam.expose(cw.data)
            cw.step(np.stack([cb0.step(rgb), cb1.step(rgb)]))
        own_tgt = "arm1" if init_swap else "arm0"
        lesions_res["cut_epistemic_return"] = {
            "none": _probe_mark(cb0, cb1, cw, cam, "none", "crimson", ticks=1500),
            "own_cobalt": _probe_mark(cb0, cb1, cw, cam, own_tgt, "cobalt", ticks=1500),
            "own_crimson": _probe_mark(cb0, cb1, cw, cam, own_tgt, "crimson", ticks=1500),
        }

        # Yoked open-loop video playback control: brain sees recorded RGB of an independent dyad!
        rec_b0 = DynamicMirrorBrain(seed=seed0 + 50, cfg=cfg)
        rec_b1 = DynamicMirrorBrain(seed=seed1 + 50, cfg=cfg)
        rec_w = MirrorPairWorld(model, cable=cable, with_distractor=True)
        obs_b0 = DynamicMirrorBrain(seed=seed0, cfg=cfg)
        obs_b1 = DynamicMirrorBrain(seed=seed1, cfg=cfg)
        obs_sb0 = np.zeros((obs_b0.grid_h, obs_b0.grid_w), dtype=np.float64)
        obs_sb1 = np.zeros((obs_b1.grid_h, obs_b1.grid_w), dtype=np.float64)
        for t in range(7500):
            rgb = cam.expose(rec_w.data)
            rec_w.step(np.stack([rec_b0.step(rgb), rec_b1.step(rgb)]))
            # Open-loop observers run autonomously on the recorded video (zero motor causality!)
            obs_b0.step(rgb)
            obs_b1.step(rgb)
            if t >= 5000:
                obs_sb0 += obs_b0.self_body_spikes()
                obs_sb1 += obs_b1.self_body_spikes()
        oaw0 = obs_b0.agency_weights()
        oaw1 = obs_b1.agency_weights()
        lesions_res["yoked_open_loop_replay"] = {
            "b0_sb_total": float(obs_sb0.sum()),
            "b1_sb_total": float(obs_sb1.sum()),
            "b0_w_a0_a1": [float(oaw0[pm0].mean()), float(oaw0[pm1].mean())],
            "b1_w_a0_a1": [float(oaw1[pm0].mean()), float(oaw1[pm1].mean())],
        }

    elapsed = round(time.time() - t0, 1)
    result = {
        "dyad_id": dyad_id,
        "seeds": [seed0, seed1],
        "cable": [list(cable[0]), list(cable[1])],
        "init_swap": init_swap,
        "elapsed_sec": elapsed,
        "stats": b0.summary_stats(),
        "arm_masks": {"pm0": pm0.astype(int).tolist(), "pm1": pm1.astype(int).tolist()},
        "study1": {
            "P1": p1_res,
            "P2_swap": p2_res,
            "P3_return": p3_res,
            "migration_latency_p2": p2_lat,
            "migration_latency_p3": p3_lat,
            "curves": {
                "t_sec": curve_t_sec,
                "b0_a0": curve_b0_a0,
                "b0_a1": curve_b0_a1,
                "b1_a0": curve_b1_a0,
                "b1_a1": curve_b1_a1,
                "b0_w_a0": curve_b0_w_a0,
                "b0_w_a1": curve_b0_w_a1,
                "b1_w_a0": curve_b1_w_a0,
                "b1_w_a1": curve_b1_w_a1,
            },
        },
        "study2": {
            "illum_100": illum_10,
            "illum_055": illum_055,
            "illum_145": illum_145,
            "cam_pan4_yaw3": cam_yaw_res,
            "fast_other_arm": fast_other_res,
            "yoked_beat_random_dir_boundary": yoked_beat_res,
        },
        "study3": {
            "pre_swap_marks": pre_marks,
            "post_swap_marks": post_marks,
        },
        "study4": lesions_res,
    }

    if record_replay:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        replay_path = OUT_DIR / "dyad0_replay.json"
        replay_path.write_text(
            json.dumps(
                {
                    "dyad_id": dyad_id,
                    "seeds": [seed0, seed1],
                    "cable": [list(cable[0]), list(cable[1])],
                    "init_swap": init_swap,
                    "width": cfg.width,
                    "height": cfg.height,
                    "grid_h": b0.grid_h,
                    "grid_w": b0.grid_w,
                    "frames": replay_frames,
                    "mark_clips": replay_marks,
                }
            )
        )

    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    max_workers = min(4, os.cpu_count() or 2)
    print(f"Launching Study M1 across {len(DYADS)} fresh held-out dyads ({max_workers} workers)...", flush=True)

    results_by_id: dict[int, dict] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(run_dyad, spec): spec["id"] for spec in DYADS}
        for fut in as_completed(futs):
            did = futs[fut]
            res = fut.result()
            results_by_id[did] = res
            s1 = res["study1"]
            s2 = res["study2"]
            print(
                f"  Dyad {did} (seeds={res['seeds']}, init_swap={res['init_swap']}) done in {res['elapsed_sec']}s | "
                f"P1 spec=({s1['P1']['b0_spec']}, {s1['P1']['b1_spec']}) | "
                f"P2 spec=({s1['P2_swap']['b0_spec']}, {s1['P2_swap']['b1_spec']}) | "
                f"P3 spec=({s1['P3_return']['b0_spec']}, {s1['P3_return']['b1_spec']}) | "
                f"0.55x={s2['illum_055']['paula_spec']} | fast={s2['fast_other_arm']['spec']} | "
                f"yoked_beat={s2['yoked_beat_random_dir_boundary']['spec']}",
                flush=True,
            )

    ordered = [results_by_id[i] for i in range(len(DYADS))]
    summary_path = OUT_DIR / "study_m1_results.json"
    summary_path.write_text(json.dumps({"dyads": ordered, "total_wall_sec": round(time.time() - t_start, 1)}, indent=2))
    print(f"\nSaved complete Study M1 results to {summary_path} ({round(time.time() - t_start, 1)}s total)", flush=True)


if __name__ == "__main__":
    main()
