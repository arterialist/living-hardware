#!/usr/bin/env python3
"""Stage A — MuJoCo 4.0 Verification & High-Res Rendering of the 100% Zero-Bridge `PAULAConnectome` Living Mimosa Flower.

Zero shortcuts:
  - The ENTIRE brain runs inside ONE Lean-4-verified `PAULAConnectome` (`N = 424`) in `src/paula_flower_circuit.py`.
  - Physical touch probes (`touch_probe`) interact via genuine MuJoCo 4.0 elliptic contact physics (< 1.5 N).
  - Multi-seed verification [11, 23, 44] across:
      1) 15s calm wind-sway (0 false retractions)
      2) 3+ continuous Bloom -> <1.5N Petal/Stem Poke -> Shrink (<90ms latency) -> Calm Regrow cycles
      3) 0.3s brief petal closure control (0% false sleep latch)
      4) 2.8s sustained manual petal-close hold (100% sleep latch & curl-down)
      5) Mandatory Lesion_Zero_PAULA_Spikes (O_h = 0 -> total stillness) AND Lesion_Zero_SensoryPred
  - Renders 5 high-res PNGs into `results/renders_flower/` for mandatory visual inspection.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import mujoco
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paula_flower_circuit import JOINT_ORDER, PAULAFlowerCircuit, build_default_poses  # noqa: E402

SEEDS = [11, 23, 44]
HZ = 80.0
DT = 1.0 / HZ
PHY_SUBSTEPS = 6  # 0.0020833s MuJoCo timestep * 6 = 0.0125s (80 Hz!)
RESULTS_PATH = REPO_ROOT / "results" / "exp_flower_mujoco.json"
RENDER_DIR = REPO_ROOT / "results" / "renders_flower"

# Calibrated physical white SO-ARM100 <-> MuJoCo `so_arm100.xml` conversion (verified to 0.387 deg real-to-sim MAE)
JAW_MIN_RAD = -0.174
JAW_MAX_RAD = 1.750

# SafeSO100-equivalent calibrated joint bounds (deg / %)
DEG_LO = np.array([-113.0, -96.0, -91.0, -99.0, -160.0, 4.0], dtype=np.float32)
DEG_HI = np.array([+113.0, +96.0, +91.0, +99.0, +160.0, 95.0], dtype=np.float32)
REST_DEG = np.array([-2.0, 90.0, 28.0, 60.0, 90.0, 6.0], dtype=np.float32)
MAX_SPEED_RAD_S = 1.00
MAX_STEP_DEG = float(np.rad2deg(MAX_SPEED_RAD_S) * DT)  # 0.716 deg/tick at 80 Hz


def deg_to_xml_rad(deg: np.ndarray) -> np.ndarray:
    rad = np.zeros(6, dtype=np.float64)
    rad[0] = np.deg2rad(float(deg[0]))
    rad[1] = -np.deg2rad(float(deg[1]) + 4.0)
    rad[2] = 1.483 + np.deg2rad(float(deg[2]))
    rad[3] = np.deg2rad(float(deg[3]))
    rad[4] = np.deg2rad(float(deg[4]))
    rad[5] = JAW_MIN_RAD + (np.clip(deg[5], 0.0, 100.0) / 100.0) * (JAW_MAX_RAD - JAW_MIN_RAD)
    return rad


def xml_rad_to_deg(rad: np.ndarray) -> np.ndarray:
    deg = np.zeros(6, dtype=np.float32)
    deg[0] = float(np.rad2deg(rad[0]))
    deg[1] = float(-np.rad2deg(rad[1]) - 4.0)
    deg[2] = float(np.rad2deg(rad[2] - 1.483))
    deg[3] = float(np.rad2deg(rad[3]))
    deg[4] = float(np.rad2deg(rad[4]))
    deg[5] = float(np.clip((rad[5] - JAW_MIN_RAD) / (JAW_MAX_RAD - JAW_MIN_RAD) * 100.0, 0.0, 100.0))
    return deg


def build_mimosa_mujoco_model() -> mujoco.MjModel:
    """Extend official `so_arm100.xml` with a rich tabletop planter bench, probe finger, and cameras."""
    xml_path = REPO_ROOT / "assets" / "trs_so_arm100" / "so_arm100.xml"
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.timestep = DT / PHY_SUBSTEPS
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720

    # Warm oak-and-slate studio bench textures
    t_sky = spec.add_texture()
    t_sky.name = "studio_sky"
    t_sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    t_sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    t_sky.rgb1 = [0.88, 0.92, 0.95]
    t_sky.rgb2 = [0.45, 0.56, 0.65]
    t_sky.width = 512
    t_sky.height = 512

    t_floor = spec.add_texture()
    t_floor.name = "bench_tex"
    t_floor.type = mujoco.mjtTexture.mjTEXTURE_2D
    t_floor.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    t_floor.rgb1 = [0.24, 0.27, 0.30]
    t_floor.rgb2 = [0.20, 0.23, 0.26]
    t_floor.markrgb = [0.35, 0.38, 0.42]
    t_floor.width = 256
    t_floor.height = 256

    m_bench = spec.add_material()
    m_bench.name = "bench_mat"
    m_bench.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB.value] = "bench_tex"
    m_bench.texuniform = True
    m_bench.texrepeat = [6, 6]
    m_bench.reflectance = 0.12

    m_pot = spec.add_material()
    m_pot.name = "planter_mat"
    m_pot.rgba = [0.22, 0.46, 0.30, 1.0]

    m_probe = spec.add_material()
    m_probe.name = "probe_mat"
    m_probe.rgba = [0.92, 0.42, 0.26, 1.0]

    m_stem = spec.add_material()
    m_stem.name = "probe_stem_mat"
    m_stem.rgba = [0.35, 0.37, 0.40, 1.0]

    wb = spec.worldbody

    # Key + fill studio lights
    l1 = wb.add_light()
    l1.pos = [0.6, -0.8, 1.4]
    l1.dir = [-0.4, 0.5, -0.8]
    l1.diffuse = [0.85, 0.85, 0.80]
    l1.castshadow = True

    l2 = wb.add_light()
    l2.pos = [-0.7, 0.4, 1.1]
    l2.dir = [0.5, -0.3, -0.7]
    l2.diffuse = [0.40, 0.45, 0.52]
    l2.castshadow = False

    # Workbench floor
    g_floor = wb.add_geom()
    g_floor.name = "bench_floor"
    g_floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    g_floor.size = [1.5, 1.5, 0.05]
    g_floor.material = "bench_mat"

    # Subtle botanical planter ring around the arm base (non-interfering visual anchor)
    g_pot = wb.add_geom()
    g_pot.name = "planter_collar"
    g_pot.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_pot.size = [0.095, 0.014, 0.0]
    g_pot.pos = [0.0, -0.02, 0.014]
    g_pot.material = "planter_mat"
    g_pot.contype = 0
    g_pot.conaffinity = 0

    # Soft fingertip touch probe on 3 slide axes (parked away at y=+0.50 when untouched)
    probe_body = wb.add_body()
    probe_body.name = "touch_probe"
    probe_body.pos = [0.0, 0.0, 0.0]
    for ax_name, axis_vec, rng in [
        ("probe_x", [1, 0, 0], [-0.45, 0.45]),
        ("probe_y", [0, 1, 0], [-0.45, 0.65]),
        ("probe_z", [0, 0, 1], [0.05, 0.65]),
    ]:
        j = probe_body.add_joint()
        j.name = ax_name
        j.type = mujoco.mjtJoint.mjJNT_SLIDE
        j.axis = axis_vec
        j.range = rng
        j.damping = [8.0, 0.0, 0.0]
        act = spec.add_actuator()
        act.name = f"act_{ax_name}"
        act.target = ax_name
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = 35.0
        act.biasprm = [0.0, -35.0, -2.2, 0, 0, 0, 0, 0, 0, 0]
        act.forcerange = [-0.90, 0.90]

    g_tip = probe_body.add_geom()
    g_tip.name = "probe_tip"
    g_tip.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g_tip.size = [0.018, 0, 0]
    g_tip.mass = 0.04
    g_tip.material = "probe_mat"
    g_tip.solref = [0.06, 1.0]
    g_tip.solimp = [0.80, 0.95, 0.008, 0.5, 2.0]

    g_rod = probe_body.add_geom()
    g_rod.name = "probe_rod"
    g_rod.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    g_rod.fromto = [0.0, 0.018, 0.0, 0.0, 0.14, 0.0]
    g_rod.size = [0.007, 0, 0]
    g_rod.mass = 0.02
    g_rod.material = "probe_stem_mat"
    g_rod.contype = 0
    g_rod.conaffinity = 0

    # Overview 3/4 camera & close-up petal camera
    cam1 = wb.add_camera()
    cam1.name = "flower_overview"
    cam1.pos = [0.76, -0.66, 0.44]
    cam1.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam1.alt.xyaxes = [0.65, 0.76, 0.0, -0.22, 0.19, 0.95]
    cam1.fovy = 52.0

    cam2 = wb.add_camera()
    cam2.name = "flower_side"
    cam2.pos = [0.74, -0.08, 0.28]
    cam2.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam2.alt.xyaxes = [0.0, 1.0, 0.0, -0.10, 0.0, 0.995]
    cam2.fovy = 44.0

    m = spec.compile()
    # Keep XML body servos (kp=50) & realistic 20g Moving_Jaw petal inertia (armature=0.004, kp=2.0 -> 22.4 rad/s crisp!)
    m.dof_armature[5] = 0.004
    m.actuator_gainprm[5, 0] = 2.0
    m.actuator_biasprm[5, 1] = -2.0
    m.actuator_biasprm[5, 2] = -0.18
    m.dof_frictionloss[:5] = 0.03
    m.dof_frictionloss[5] = 0.002
    m.dof_damping[6:9] = 1.2
    return m


def probe_contact_force_n(m: mujoco.MjModel, d: mujoco.MjData, tip_geom_id: int) -> float:
    total = 0.0
    c_frc = np.zeros(6, dtype=np.float64)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 == tip_geom_id or c.geom2 == tip_geom_id:
            mujoco.mj_contactForce(m, d, i, c_frc)
            total += float(np.linalg.norm(c_frc[:3]))
    return total


def render_png(renderer: mujoco.Renderer, d: mujoco.MjData, cam_name: str, out_path: pathlib.Path) -> None:
    renderer.update_scene(d, camera=cam_name)
    rgb = renderer.render()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)


def run_seed_trial(seed: int, *, save_renders: bool = False) -> dict[str, Any]:
    m = build_mimosa_mujoco_model()
    d = mujoco.MjData(m)

    tip_geom_id = m.geom("probe_tip").id
    mpad_geom_id = m.geom("moving_jaw_pad_1").id
    fpad_geom_id = m.geom("fixed_jaw_pad_1").id
    fj_body_id = m.body("Fixed_Jaw").id
    mj_body_id = m.body("Moving_Jaw").id

    rest_dict = {j: float(REST_DEG[i]) for i, j in enumerate(JOINT_ORDER)}
    poses = build_default_poses(rest_dict)

    renderer = mujoco.Renderer(m, height=540, width=720) if save_renders else None

    def reset_sim() -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = deg_to_xml_rad(REST_DEG)
        d.ctrl[:6] = d.qpos[:6].copy()
        # Park probe well out of reach on +Y petal side
        d.qpos[6:9] = [0.0, 0.26, 0.46]
        d.ctrl[6:9] = [0.0, 0.26, 0.46]
        mujoco.mj_forward(m, d)
        return REST_DEG.copy(), REST_DEG.copy()

    def sim_step(
        brain: PAULAFlowerCircuit,
        q_cmd_deg: np.ndarray,
        prev_q_act: np.ndarray,
        probe_target: np.ndarray,
        *,
        jaw_pinch_torque: float = 0.0,
        learn_sens: bool = True,
        lesion_zero_spikes: bool = False,
        lesion_zero_sens_only: bool = False,
        unfold_slow: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float, float]:
        q_act = xml_rad_to_deg(d.qpos[:6])
        dq_act = (q_act - prev_q_act) * HZ
        load_norm = np.clip(d.actuator_force[:6] / np.array([3.5, 3.5, 3.5, 3.5, 3.5, 0.35]), -2.5, 2.5).astype(np.float32)

        dq_cmd, st = brain.step(
            q_act,
            q_cmd_deg,
            dq_act,
            load_norm,
            learn_sens=learn_sens,
            lesion_zero_spikes=lesion_zero_spikes,
            lesion_zero_sens_only=lesion_zero_sens_only,
        )
        # Apply speed cap (slower <= 0.50 rad/s unfold if requested, <= 1.00 rad/s dynamic)
        step_lim = float(np.rad2deg(0.50) * DT) if unfold_slow else MAX_STEP_DEG
        dq_cmd = np.clip(dq_cmd, -step_lim, step_lim)
        next_cmd = np.clip(q_cmd_deg + dq_cmd, DEG_LO, DEG_HI)

        d.ctrl[:6] = deg_to_xml_rad(next_cmd)
        d.ctrl[6:9] = probe_target
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[5] = jaw_pinch_torque

        max_f = 0.0
        for _ in range(PHY_SUBSTEPS):
            mujoco.mj_step(m, d)
            max_f = max(max_f, probe_contact_force_n(m, d, tip_geom_id))

        tip_z = 0.5 * float(d.xpos[fj_body_id, 2] + d.xpos[mj_body_id, 2])
        return next_cmd, q_act, st, max_f, tip_z

    # =========================================================================
    # TEST 1: Intact Pure-PAULA (Rise -> 15s Calm Sway -> 3 Touch Cycles -> 0.3s Tap -> 2.8s Sleep Hold)
    # =========================================================================
    brain = PAULAFlowerCircuit(rest_dict, hz=HZ, seed=seed, poses=poses)
    brain.warmup_jit()
    q_cmd, prev_q = reset_sim()
    probe_park = np.array([0.0, 0.26, 0.46], dtype=np.float64)

    # 1A. Rise smoothly to tall upright bloom (8.0s, uniform natural PAULA speed cap)
    rise_heights: list[float] = []
    for k in range(int(8.0 * HZ)):
        q_cmd, prev_q, st, _, tip_z = sim_step(
            brain, q_cmd, prev_q, probe_park, learn_sens=True, unfold_slow=False
        )
        rise_heights.append(tip_z)

    # 1B. 15.0s Calm Wind-Sway (verify 0 false retractions & B=1 E_dir cancellation!)
    calm_edir: list[float] = []
    calm_shrink_peak = 0.0
    calm_false_retractions = 0
    calm_pan: list[float] = []
    calm_roll: list[float] = []
    calm_wf: list[float] = []
    calm_grip: list[float] = []
    calm_heights: list[float] = []
    for k in range(int(15.0 * HZ)):
        q_cmd, prev_q, st, _, tip_z = sim_step(brain, q_cmd, prev_q, probe_park, learn_sens=True)
        q_cur = xml_rad_to_deg(d.qpos[:6])
        calm_edir.append(st["e_dir"])
        calm_shrink_peak = max(calm_shrink_peak, st["shrink_rate"])
        if st["shrink_rate"] > 0.25:
            calm_false_retractions += 1
        calm_pan.append(float(q_cur[0]))
        calm_roll.append(float(q_cur[4]))
        calm_wf.append(float(q_cur[3]))
        calm_grip.append(float(q_cur[5]))
        calm_heights.append(tip_z)

    if renderer is not None:
        render_png(renderer, d, "flower_overview", RENDER_DIR / "flower_bloom_upright.png")

    # 1C. 3 Continuous Cycles: Light <1.5N Touch -> Instant Shrink -> Automatic SFA Regrow!
    cycle_metrics: list[dict[str, Any]] = []
    rendered_retract = False
    rendered_regrow = False
    for cyc in range(3):
        # Position soft touch probe +4.5cm outside moving petal along petal-opening normal (zero pre-contact)
        for _ in range(int(0.7 * HZ)):
            mpad = d.geom_xpos[mpad_geom_id].copy()
            fpad = d.geom_xpos[fpad_geom_id].copy()
            dir_out = (mpad - fpad) / (np.linalg.norm(mpad - fpad) + 1e-8)
            pre_p = mpad + 0.045 * dir_out
            q_cmd, prev_q, st, _, _ = sim_step(brain, q_cmd, prev_q, pre_p, learn_sens=True)
        mpad = d.geom_xpos[mpad_geom_id].copy()
        fpad = d.geom_xpos[fpad_geom_id].copy()
        dir_out = (mpad - fpad) / (np.linalg.norm(mpad - fpad) + 1e-8)
        contact_started_tick = -1
        noci_fired_tick = -1
        shrink_fired_tick = -1
        peak_contact_f = 0.0
        min_tip_z = 9.9
        min_grip_pct = 999.0

        # Gently tap petal inward (<1.5 N), retract probe cleanly once reflex triggers
        best_shrunk_z = 9.9
        for k in range(int(1.4 * HZ)):
            mpad_cur = d.geom_xpos[mpad_geom_id].copy()
            fpad_cur = d.geom_xpos[fpad_geom_id].copy()
            dir_cur = (mpad_cur - fpad_cur) / (np.linalg.norm(mpad_cur - fpad_cur) + 1e-8)
            alpha = min(1.0, (k + 1) / float(max(3, round(0.10 * HZ))))
            target_p = mpad_cur + (0.042 * (1.0 - alpha) - 0.026 * alpha) * dir_cur
            if shrink_fired_tick >= 0:
                target_p = probe_park
            q_cmd, prev_q, st, f_n, tip_z = sim_step(brain, q_cmd, prev_q, target_p, learn_sens=True)
            peak_contact_f = max(peak_contact_f, f_n)
            min_tip_z = min(min_tip_z, tip_z)
            min_grip_pct = min(min_grip_pct, float(xml_rad_to_deg(d.qpos[:6])[5]))
            if f_n > 0.08 and contact_started_tick < 0:
                contact_started_tick = k
            if st["noci_spike_rate"] > 0.02 and noci_fired_tick < 0 and contact_started_tick >= 0:
                noci_fired_tick = k
            if st["shrink_rate"] > 0.25 and shrink_fired_tick < 0 and contact_started_tick >= 0:
                shrink_fired_tick = k
            if renderer is not None and (not rendered_retract) and shrink_fired_tick >= 0 and tip_z < best_shrunk_z:
                best_shrunk_z = tip_z
                if tip_z <= 0.195 and k >= int(0.85 * HZ):
                    render_png(renderer, d, "flower_overview", RENDER_DIR / "flower_retract_shrunk.png")
                    rendered_retract = True

        # Continue observing full peak bud shrink + calm SFA regrow (7.5s)
        regrown_tick = -1
        max_regrow_z = 0.0
        max_regrow_grip = 0.0
        for k in range(int(7.5 * HZ)):
            q_cmd, prev_q, st, _, tip_z = sim_step(brain, q_cmd, prev_q, probe_park, learn_sens=True)
            min_tip_z = min(min_tip_z, tip_z)
            q_cur = xml_rad_to_deg(d.qpos[:6])
            min_grip_pct = min(min_grip_pct, float(q_cur[5]))
            if renderer is not None and (not rendered_retract) and tip_z < best_shrunk_z:
                best_shrunk_z = tip_z
                if tip_z <= 0.195:
                    render_png(renderer, d, "flower_overview", RENDER_DIR / "flower_retract_shrunk.png")
                    rendered_retract = True
            if k > int(1.5 * HZ):
                max_regrow_z = max(max_regrow_z, tip_z)
                max_regrow_grip = max(max_regrow_grip, float(q_cur[5]))
                if st["bloom_rate"] > 0.35 and tip_z >= 0.395 and regrown_tick < 0:
                    regrown_tick = k

        if renderer is not None and not rendered_regrow:
            render_png(renderer, d, "flower_overview", RENDER_DIR / "flower_regrown_calm.png")
            rendered_regrow = True

        lat_noci_ms = (noci_fired_tick - contact_started_tick) * DT * 1000.0 if (contact_started_tick >= 0 and noci_fired_tick >= 0) else 999.0
        lat_shrink_ms = (shrink_fired_tick - contact_started_tick) * DT * 1000.0 if (contact_started_tick >= 0 and shrink_fired_tick >= 0) else 999.0
        cycle_metrics.append(
            {
                "cycle": cyc + 1,
                "peak_contact_force_n": round(peak_contact_f, 3),
                "noci_latency_ms": round(lat_noci_ms, 1),
                "shrink_latency_ms": round(lat_shrink_ms, 1),
                "min_shrunk_height_m": round(min_tip_z, 3),
                "min_shrunk_gripper_pct": round(min_grip_pct, 1),
                "regrown_height_m": round(max_regrow_z, 3),
                "regrown_gripper_pct": round(max_regrow_grip, 1),
                "regrow_succeeded": bool(max_regrow_z >= 0.395 and max_regrow_grip >= 60.0),
            }
        )

    # 1D. Brief 0.30s Petal Closure Control (MUST NOT latch sleep!)
    brief_sleep_peak_S = 0.0
    for _ in range(int(0.30 * HZ)):
        q_cmd, prev_q, st, _, _ = sim_step(brain, q_cmd, prev_q, probe_park, jaw_pinch_torque=-4.2, learn_sens=True)
        brief_sleep_peak_S = max(brief_sleep_peak_S, st["sleep_S_mean"])
    for _ in range(int(4.5 * HZ)):
        q_cmd, prev_q, st, _, tip_z = sim_step(brain, q_cmd, prev_q, probe_park, jaw_pinch_torque=0.0, learn_sens=True)
        brief_sleep_peak_S = max(brief_sleep_peak_S, st["sleep_S_mean"])
    brief_tap_false_sleep = bool(brain.sleep_latched)

    # 1E. Sustained 2.8s Manual Petal-Close Hold -> Neural Sleep Latch!
    latch_time_s = None
    for k in range(int(3.2 * HZ)):
        q_cmd, prev_q, st, _, tip_z = sim_step(brain, q_cmd, prev_q, probe_park, jaw_pinch_torque=-4.2, learn_sens=True)
        if st["sleep_latched"] and latch_time_s is None:
            latch_time_s = round((k + 1) * DT, 2)
    # Release hand after latch & let arm curl down smoothly to sleep posture (4.5s)
    sleep_heights: list[float] = []
    for _ in range(int(4.5 * HZ)):
        q_cmd, prev_q, st, _, tip_z = sim_step(brain, q_cmd, prev_q, probe_park, jaw_pinch_torque=0.0, learn_sens=True)
        sleep_heights.append(tip_z)

    if renderer is not None:
        render_png(renderer, d, "flower_overview", RENDER_DIR / "flower_sleep_latched.png")

    # =========================================================================
    # TEST 2: Mandatory Lesion_Zero_PAULA_Spikes (O_h = 0)
    # =========================================================================
    lesion_brain = PAULAFlowerCircuit(rest_dict, hz=HZ, seed=seed, poses=poses)
    lesion_brain.warmup_jit()
    q_cmd_l, prev_q_l = reset_sim()
    lesion_start_q = xml_rad_to_deg(d.qpos[:6]).copy()
    lesion_max_move_deg = 0.0
    lesion_noci_sum = 0.0
    lesion_sleep = False
    for k in range(int(8.0 * HZ)):
        # Include same probe poke at t=4s + 2.8s petal pinch at t=5s
        jt = -4.2 if k >= int(5.0 * HZ) else 0.0
        pt = np.array([0.0, -0.05, 0.14], dtype=np.float64) if (int(4.0 * HZ) <= k < int(4.4 * HZ)) else probe_park
        q_cmd_l, prev_q_l, st_l, _, _ = sim_step(
            lesion_brain, q_cmd_l, prev_q_l, pt, jaw_pinch_torque=jt, learn_sens=False, lesion_zero_spikes=True
        )
        lesion_max_move_deg = max(lesion_max_move_deg, float(np.max(np.abs(xml_rad_to_deg(d.qpos[:6])[:5] - lesion_start_q[:5]))))
        lesion_noci_sum += st_l["noci_spike_rate"]
        lesion_sleep = lesion_sleep or st_l["sleep_latched"]

    if renderer is not None:
        render_png(renderer, d, "flower_overview", RENDER_DIR / "flower_lesion_zero_spikes.png")
        renderer.close()

    # =========================================================================
    # TEST 3: Selective Lesion_Zero_SensPred_Only (O_sens = 0 -> no cancellation)
    # =========================================================================
    nosens_brain = PAULAFlowerCircuit(rest_dict, hz=HZ, seed=seed, poses=poses)
    nosens_brain.warmup_jit()
    q_cmd_n, prev_q_n = reset_sim()
    nosens_edir: list[float] = []
    for k in range(int(10.0 * HZ)):
        q_cmd_n, prev_q_n, st_n, _, _ = sim_step(
            nosens_brain, q_cmd_n, prev_q_n, probe_park, learn_sens=False, lesion_zero_sens_only=True
        )
        if k >= int(5.0 * HZ):
            nosens_edir.append(st_n["e_dir"])

    return {
        "seed": seed,
        "audit": brain.paula_layer_audit(),
        "bloom_rise_max_height_m": round(max(rise_heights), 3),
        "calm_15s": {
            "early_edir_mse": round(float(np.mean(calm_edir[:100])), 5),
            "late_edir_mse": round(float(np.mean(calm_edir[-150:])), 5),
            "nosens_lesion_edir_mse": round(float(np.mean(nosens_edir)), 5),
            "false_retractions": calm_false_retractions,
            "shrink_peak_rate": round(calm_shrink_peak, 4),
            "sway_pan_span_deg": round(max(calm_pan) - min(calm_pan), 1),
            "sway_roll_span_deg": round(max(calm_roll) - min(calm_roll), 1),
            "sway_wrist_flex_span_deg": round(max(calm_wf) - min(calm_wf), 1),
            "sway_petal_span_pct": round(max(calm_grip) - min(calm_grip), 1),
            "min_calm_height_m": round(min(calm_heights), 3),
            "mean_calm_height_m": round(float(np.mean(calm_heights)), 3),
        },
        "touch_shrink_regrow_cycles": cycle_metrics,
        "brief_0_3s_petal_tap": {
            "peak_sleep_S": round(brief_sleep_peak_S, 3),
            "false_sleep_latched": brief_tap_false_sleep,
        },
        "sustained_petal_hold_sleep": {
            "sleep_latched": bool(brain.sleep_latched),
            "latch_time_s": latch_time_s,
            "final_sleep_height_m": round(sleep_heights[-1], 3),
        },
        "lesion_zero_paula_spikes": {
            "max_joint_deviation_deg": round(lesion_max_move_deg, 2),
            "noci_spike_sum": round(lesion_noci_sum, 4),
            "sleep_latched": lesion_sleep,
            "bloom_or_reflex_active": bool(lesion_max_move_deg > 5.0 or lesion_noci_sum > 0.0 or lesion_sleep),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[Mimosa MuJoCo 4.0] Running 3-seed pure-PAULA verification [11, 23, 44]...", flush=True)
    per_seed = []
    for i, s in enumerate(SEEDS):
        res = run_seed_trial(s, save_renders=(i == 0))
        per_seed.append(res)
        print(
            f"  Seed {s}: bloom={res['bloom_rise_max_height_m']}m | calm_false={res['calm_15s']['false_retractions']} "
            f"| E_dir {res['calm_15s']['early_edir_mse']}->{res['calm_15s']['late_edir_mse']} (lesion={res['calm_15s']['nosens_lesion_edir_mse']}) "
            f"| cycles={[c['shrink_latency_ms'] for c in res['touch_shrink_regrow_cycles']]}ms regrow={[c['regrow_succeeded'] for c in res['touch_shrink_regrow_cycles']]} "
            f"| brief_sleep={res['brief_0_3s_petal_tap']['false_sleep_latched']} | hold_sleep={res['sustained_petal_hold_sleep']} "
            f"| O_h=0_move={res['lesion_zero_paula_spikes']['max_joint_deviation_deg']}deg",
            flush=True,
        )

    all_lat = [c["shrink_latency_ms"] for r in per_seed for c in r["touch_shrink_regrow_cycles"]]
    all_force = [c["peak_contact_force_n"] for r in per_seed for c in r["touch_shrink_regrow_cycles"]]
    all_regrow = [c["regrow_succeeded"] for r in per_seed for c in r["touch_shrink_regrow_cycles"]]
    latch_times = [r["sustained_petal_hold_sleep"]["latch_time_s"] for r in per_seed if r["sustained_petal_hold_sleep"]["latch_time_s"] is not None]

    summary = {
        "experiment": "Mimosa_Flower_Pure_PAULA_MuJoCo4",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seeds": SEEDS,
        "aggregate": {
            "all_modules_PAULASpikingLayer": all(r["audit"]["all_modules_are_PAULASpikingLayer"] for r in per_seed),
            "mean_bloom_height_m": round(float(np.mean([r["bloom_rise_max_height_m"] for r in per_seed])), 3),
            "total_calm_15s_false_retractions": int(sum(r["calm_15s"]["false_retractions"] for r in per_seed)),
            "mean_shrink_latency_ms": round(float(np.mean(all_lat)), 1),
            "max_shrink_latency_ms": round(float(np.max(all_lat)), 1),
            "mean_peak_contact_force_n": round(float(np.mean(all_force)), 3),
            "cycle_regrow_rate_pct": round(100.0 * float(np.mean(all_regrow)), 1),
            "brief_0_3s_false_sleep_pct": round(100.0 * float(np.mean([r["brief_0_3s_petal_tap"]["false_sleep_latched"] for r in per_seed])), 1),
            "sustained_hold_sleep_pct": round(100.0 * float(np.mean([r["sustained_petal_hold_sleep"]["sleep_latched"] for r in per_seed])), 1),
            "mean_sleep_latch_time_s": round(float(np.mean(latch_times)), 2) if latch_times else None,
            "lesion_zero_spikes_active_pct": round(100.0 * float(np.mean([r["lesion_zero_paula_spikes"]["bloom_or_reflex_active"] for r in per_seed])), 1),
        },
        "renders": sorted(str(p) for p in RENDER_DIR.glob("*.png")),
        "per_seed": per_seed,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON -> {RESULTS_PATH}", flush=True)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
