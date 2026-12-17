"""Continuous-time Dynamic PAULA Connectome for Embodied Mirror Self-Recognition (Study M1).

100% unmodified PAULA neuron dynamics compiled to `StreamKernel` and bit-exact
equivalent to `neuron/neuron.py` (`Graph.reference(native=False)`):
  - ZERO global synchronous clocks (no PERIOD=24 tick grid, no frame counters).
  - ZERO stateless lambda=1 logic gates (all non-receptor neurons have tau >= 3.0, c >= 2).
  - ZERO (action x pixel) raw-brightness lookup tables.
  - ZERO color-specific or mark-specific detectors (4 symmetric primate opponent channels
    paired with plastic PAULA familiarity/habituation -> hue-agnostic predictive surprise).
  - ZERO Python if-statements making perceptual, ownership, or motor decisions.
  - ZERO runtime random numbers injected into the brain.

Core Bayesian / Predictive-Coding Neuroscience Architecture:
  1. Multi-threshold RGB cone photoreceptors + 1 constant DC metabolic tonic input.
  2. Retinal ganglion layer:
       - Biphasic ON/OFF temporal-contrast motion cells (static-wall & illumination invariant).
       - Local 2x2 symmetric primate color-opponent ganglion cells (R-cyan, G-magenta, B-yellow, Y-blue).
  3. Plastic sensory familiarity / predictive cancellation HabDrive(lp, f) -> Hab(lp, f) -> Surprise(p):
       - Learns online via unmodified PAULA reward_hebb what colors/features normally appear
         at each 2x2 local RF (habituating full-saturation colorful studio backdrops &
         pre-existing arm marks to silence).
       - Biphasic ON-transient SurpriseON(p) isolates newly appearing / co-moving anomalies.
  4. Intrinsic episodic half-center motor CPG (ActiveGate <-> RestGate + 4 mutually exclusive
     antagonist motor pools -> 0.000 multi-pool overlap, zero global clock, zero runtime RNG).
  5. Rate- & contrast-invariant Bayesian temporal visuomotor agency Agency(p) -> SelfBody(p):
       - Presynaptic plastic synapse = visual Motion(p) (fixed=0.0 strictly!).
       - Postsynaptic teacher = delayed pooled own motor efference Eff_any.
       - Unmodified PAULA reward_hebb converges to P(Eff_any | Motion(p)), which is ~0.50-0.60
         on own arm regardless of lighting/contrast/speed, and ~P(Eff_any) (~0.10-0.23) on the
         other arm or fast moving distractor — even if the other arm moves much faster!
       - Exact unlearned reference EffRef provides spike-for-spike zero-offset cancellation
         on SelfBody(p), yielding strict 0/0 on frozen and no_efference lesions.
       - Explicit documented scope limit: because Agency(p) uses scalar Eff_any temporal
         contingency rather than velocity-signed optical flow, a beat-synchronized random-direction
         partner shares P(Eff_any | Motion) and is tested explicitly as a boundary falsification!
  6. Co-moving self-anomaly & causal-axis contingency probing:
       - SelfSurprise(p) = tight co-motion coincidence of SurpriseON(p) AND SelfBody(p)
         (rejects static wall marks even directly behind Arm 0 and non-contingent distractors).
       - ProbeAxis(m) binds SelfSurprise(p) to the active causal motor efference Eff(m),
         recruiting the specific causal antagonist axis (m, m^1) for contingency probing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from neuron.streams.graph import Cell, Graph

LesionKind = Literal[
    "none",
    "frozen",
    "no_efference",
    "no_habituation",
    "cut_epistemic_return",
]


@dataclass(frozen=True)
class BrainConfig:
    width: int = 26
    height: int = 16
    patch_size: int = 4
    patch_stride: int = 2
    cone_thresholds: tuple[float, ...] = (0.17, 0.42, 0.68)
    # Bayesian P(Eff_any | Motion) plasticity on Agency(p)
    agency_eta: float = 0.0050
    agency_rho: float = 0.10
    agency_w0: float = 0.0
    efference_lags: tuple[int, ...] = (12, 26)
    # Plasticity on visual Familiarity/Habituation Hab(lp, f) (2x2 local RFs)
    hab_eta: float = 0.00075
    hab_rho: float = 0.00003
    lesion: LesionKind = "none"


def patch_grid(cfg: BrainConfig) -> tuple[int, int, list[tuple[int, int]]]:
    """Return (grid_h, grid_w, [(y0, x0), ...]) for overlapping spatial RFs."""
    ys = list(range(0, cfg.height - cfg.patch_size + 1, cfg.patch_stride))
    xs = list(range(0, cfg.width - cfg.patch_size + 1, cfg.patch_stride))
    origins = [(y0, x0) for y0 in ys for x0 in xs]
    return len(ys), len(xs), origins


class DynamicMirrorBrain:
    """Single unified continuous-time dynamic PAULA connectome for one robot arm."""

    def __init__(self, seed: int, cfg: BrainConfig = BrainConfig()):
        self.seed = int(seed)
        self.cfg = cfg
        self.rng = np.random.default_rng(self.seed)

        self.grid_h, self.grid_w, self.patch_origins = patch_grid(cfg)
        self.n_patches = self.grid_h * self.grid_w
        self.loc_h, self.loc_w = cfg.height // 2, cfg.width // 2
        self.n_local = self.loc_h * self.loc_w
        self.n_levels = len(cfg.cone_thresholds)
        self.n_feat_channels = 4  # symmetric primate opponent channels: R-cyan, G-mag, B-yel, Y-B
        self.n_motor_pools = 4    # Pan+, Pan-, Pitch+, Pitch-
        self.n_motor_per_pool = 10

        self.graph = Graph()
        self.regions: dict[str, range] = {}
        self._build_connectome()
        self.stream = self.graph.compile()

        # Preallocated receptor input buffer (raw RGB cone currents + 1 constant DC tonic)
        self._input_buf = np.zeros(len(self.graph.receptors), dtype=np.float32)
        self._input_buf[-1] = 1.0

        # Region index arrays for fast zero-branch readout of live neural spikes
        self._motor_idx = np.array(
            [list(self.regions[f"motor_{d}"]) for d in range(self.n_motor_pools)],
            dtype=np.int32,
        )
        self._eff_idx = np.array(list(self.regions["efference"]), dtype=np.int32)
        self._motion_idx = np.array(list(self.regions["motion"]), dtype=np.int32)
        self._agency_idx = np.array(list(self.regions["agency"]), dtype=np.int32)
        self._self_body_idx = np.array(list(self.regions["self_body"]), dtype=np.int32)
        self._feat_idx = np.array(list(self.regions["feat"]), dtype=np.int32)
        self._hab_idx = np.array(list(self.regions["hab"]), dtype=np.int32)
        self._surprise_idx = np.array(list(self.regions["surprise"]), dtype=np.int32)
        self._self_surprise_idx = np.array(list(self.regions["self_surprise"]), dtype=np.int32)
        self._probe_axis_idx = np.array(list(self.regions["probe_axis"]), dtype=np.int32)

        self.last_spikes = np.zeros(len(self.graph.cells), dtype=np.uint8)
        self.tick = 0

    def _build_connectome(self) -> None:
        g = self.graph
        cfg = self.cfg
        P = self.n_patches
        H, W = cfg.height, cfg.width
        K = self.n_levels
        F = self.n_feat_channels
        M = self.n_motor_pools

        # ------------------------------------------------------------------
        # 1. Multi-threshold RGB cone photoreceptors + 1 constant DC tonic
        # ------------------------------------------------------------------
        cone_ids = np.empty((H, W, 3, K), dtype=np.int32)
        for k, th in enumerate(cfg.cone_thresholds):
            reg = g.sensors(f"cones_L{k}", H * W * 3, threshold=float(th))
            self.regions[f"cones_L{k}"] = reg
            cone_ids[:, :, :, k] = np.arange(reg.start, reg.stop, dtype=np.int32).reshape(H, W, 3)
        tonic_reg = g.sensors("tonic", 1, threshold=0.5)
        self.regions["tonic"] = tonic_reg
        tonic_id = tonic_reg.start

        # ------------------------------------------------------------------
        # 2. Retinal Ganglion Layer:
        #    (a) Biphasic ON/OFF temporal contrast -> Motion(p)
        #    (b) Local 2x2 primate color-opponent ganglion cells Feat(lp, 0..3).
        #        Computing opponency AND familiarity habituation at 2x2 resolution
        #        prevents bright adjacent wall tiles from linearly cancelling or
        #        pre-habituating a novel contrasting mark on the arm!
        # ------------------------------------------------------------------
        on_reg = g.population("on_chg", P, Cell(threshold=0.65, tau=3.0, refractory=2))
        off_reg = g.population("off_chg", P, Cell(threshold=0.65, tau=3.0, refractory=2))
        mot_reg = g.population("motion", P, Cell(threshold=0.55, tau=4.0, refractory=2))
        L = self.n_local
        feat_reg = g.population("feat", L * F, Cell(threshold=0.80, tau=3.0, refractory=2))
        for k_name, reg in [
            ("on_chg", on_reg),
            ("off_chg", off_reg),
            ("motion", mot_reg),
            ("feat", feat_reg),
        ]:
            self.regions[k_name] = reg

        ps = cfg.patch_size
        w_chg = 0.36
        opp_weights = (
            (+0.90, -0.48, -0.48),  # f=0: L - (M+S)/2  (red-on)
            (-0.48, +0.90, -0.48),  # f=1: M - (L+S)/2  (green-on)
            (-0.48, -0.48, +0.90),  # f=2: S - (L+M)/2  (blue-on)
            (+0.48, +0.48, -1.00),  # f=3: (L+M)/2 - S  (yellow-on)
        )

        # Local 2x2 retinal ganglion color-opponent receptive fields
        for lr in range(self.loc_h):
            for lc in range(self.loc_w):
                lp = lr * self.loc_w + lc
                sub_cones = cone_ids[2 * lr : 2 * lr + 2, 2 * lc : 2 * lc + 2]
                for py in range(2):
                    for px in range(2):
                        for k in range(K):
                            r_id = int(sub_cones[py, px, 0, k])
                            g_id = int(sub_cones[py, px, 1, k])
                            b_id = int(sub_cones[py, px, 2, k])
                            for f_idx, (wr, wg, wb) in enumerate(opp_weights):
                                fid = feat_reg.start + lp * F + f_idx
                                g.connect(r_id, fid, wr, delay=0)
                                g.connect(g_id, fid, wg, delay=0)
                                g.connect(b_id, fid, wb, delay=0)

        for p, (y0, x0) in enumerate(self.patch_origins):
            on_id = on_reg.start + p
            off_id = off_reg.start + p
            mot_id = mot_reg.start + p
            patch_cones = cone_ids[y0 : y0 + ps, x0 : x0 + ps]
            for py in range(ps):
                for px in range(ps):
                    for k in range(K):
                        r_id = int(patch_cones[py, px, 0, k])
                        g_id = int(patch_cones[py, px, 1, k])
                        b_id = int(patch_cones[py, px, 2, k])
                        for cid in (r_id, g_id, b_id):
                            g.connect(cid, on_id, w_chg, delay=0)
                            g.connect(cid, on_id, -w_chg, delay=6)
                            g.connect(cid, off_id, -w_chg, delay=0)
                            g.connect(cid, off_id, w_chg, delay=6)
            g.connect(on_id, mot_id, 2.40, delay=0)
            g.connect(off_id, mot_id, 2.40, delay=0)

        # ------------------------------------------------------------------
        # 3. Plastic Sensory Familiarity / Predictive Cancellation (2x2 local RFs):
        #    HabDrive(lp, f) (tau=4, c=5) fires sparsely (~1/6 ticks) on sustained color
        #    presence to teach Hab(lp, f) (w: 0 -> 1 over ~10-15s via unmodified PAULA
        #    reward_hebb). At w=0 (novel mark or no_habituation), Feat->Hab delivers 0
        #    current so novel colors pass uncancelled into SurpriseCh(lp, f) -> Surprise(p).
        #    At w->1 (habituated colorful wall or pre-existing mark), Feat fires Hab
        #    1-for-1 and cancels delay-matched Feat->SurpriseCh cleanly on arrival!
        # ------------------------------------------------------------------
        hab_eta = 0.0 if cfg.lesion in ("frozen", "no_habituation") else float(cfg.hab_eta)
        hab_rho = 0.0 if cfg.lesion in ("frozen", "no_habituation") else float(cfg.hab_rho)
        hab_drv_reg = g.population(
            "hab_drive",
            L * F,
            Cell(threshold=0.78, tau=4.0, refractory=5),
        )
        hab_reg = g.population(
            "hab",
            L * F,
            Cell(threshold=0.95, eta=hab_eta, rho=hab_rho, tau=3.0, refractory=2),
        )
        surp_ch_reg = g.population("surprise_ch", L * F, Cell(threshold=0.65, tau=3.0, refractory=2))
        surp_reg = g.population("surprise", P, Cell(threshold=0.60, tau=4.0, refractory=2))
        for k_name, reg in [
            ("hab_drive", hab_drv_reg),
            ("hab", hab_reg),
            ("surprise_ch", surp_ch_reg),
            ("surprise", surp_reg),
        ]:
            self.regions[k_name] = reg

        for lp in range(L):
            for f_idx in range(F):
                fid = feat_reg.start + lp * F + f_idx
                hd_id = hab_drv_reg.start + lp * F + f_idx
                hid = hab_reg.start + lp * F + f_idx
                sc_id = surp_ch_reg.start + lp * F + f_idx
                g.connect(fid, hd_id, 2.50, delay=0)
                g.connect(hd_id, hid, 0.0, delay=0, release=0.05, fixed=62.0)
                # Plastic familiarity synapse (strictly fixed=0.0 -> 0 firing at w=0..0.35, 1-for-1 at w->1!)
                g.connect(fid, hid, 0.0, delay=0, release=2.80, fixed=0.0)
                # Delay-matched feedforward excitation vs learned predictive cancellation
                g.connect(fid, sc_id, 2.20, delay=1)
                g.connect(hid, sc_id, -3.80, delay=0)

        for p, (y0, x0) in enumerate(self.patch_origins):
            sp_id = surp_reg.start + p
            lr0, lc0 = y0 // 2, x0 // 2
            for dr in range(ps // 2):
                for dc in range(ps // 2):
                    lp = (lr0 + dr) * self.loc_w + (lc0 + dc)
                    for f_idx in range(F):
                        g.connect(surp_ch_reg.start + lp * F + f_idx, sp_id, 2.40, delay=0)

        # ------------------------------------------------------------------
        # 4. Intrinsic Continuous Asynchronous Motor CPG (4 antagonist pools)
        #    Sparse episodic half-center pacemaker (ActiveGate <-> RestGate)
        #    drives 4 mutually competing motor pools (1 crisp direction per bout,
        #    ~10% duty cycle per pool -> massive Bayesian P(Eff | MT) SNR gap!).
        #    Zero global clock, zero runtime RNG.
        # ------------------------------------------------------------------
        gate_tau = float(self.rng.uniform(7.0, 9.5))
        active_g0 = float(self.rng.uniform(0.9922, 0.9940))
        rest_g0 = float(self.rng.uniform(0.9980, 0.9988))
        gate_act_reg = g.population(
            "burst_gate",
            6,
            Cell(
                threshold=0.85,
                tau=gate_tau,
                refractory=2,
                gamma=(active_g0, 0.980),
                threshold_rise=3.80,
                teaching_drop=0.65,
            ),
        )
        gate_rst_reg = g.population(
            "burst_rest",
            6,
            Cell(
                threshold=0.85,
                tau=gate_tau,
                refractory=2,
                gamma=(rest_g0, 0.980),
                threshold_rise=3.80,
                teaching_drop=0.0,
            ),
        )
        gate_fat_reg = g.population("burst_gate_fat", 2, Cell(threshold=0.65, tau=10.0, refractory=2))
        self.regions["burst_gate"] = gate_act_reg
        self.regions["burst_rest"] = gate_rst_reg
        self.regions["burst_gate_fat"] = gate_fat_reg

        act_fat_id, rst_fat_id = gate_fat_reg.start, gate_fat_reg.start + 1
        gate_fat_mod = float(self.rng.uniform(4.10, 4.40))
        gate_asym = float(self.rng.choice([-0.015, 0.015]))
        for k, gid in enumerate(gate_act_reg):
            g.connect(tonic_id, gid, float(1.75 + gate_asym + self.rng.uniform(-0.02, 0.02)), delay=0)
            for k2, gid2 in enumerate(gate_act_reg):
                if k2 != k:
                    g.connect(gid2, gid, float(self.rng.uniform(0.05, 0.09)), delay=int(self.rng.integers(1, 5)))
            for rid in gate_rst_reg:
                g.connect(rid, gid, -2.40, delay=0)
            g.connect(gid, act_fat_id, 1.30, delay=0)
            g.connect(act_fat_id, gid, 0.0, delay=1, mod=(gate_fat_mod, 0.0))
            g.connect(rst_fat_id, gid, 0.34, delay=1)
        for k, rid in enumerate(gate_rst_reg):
            g.connect(tonic_id, rid, float(1.75 - gate_asym + self.rng.uniform(-0.02, 0.02)), delay=0)
            for k2, rid2 in enumerate(gate_rst_reg):
                if k2 != k:
                    g.connect(rid2, rid, float(self.rng.uniform(0.05, 0.09)), delay=int(self.rng.integers(1, 5)))
            for gid in gate_act_reg:
                g.connect(gid, rid, -2.40, delay=0)
            g.connect(rid, rst_fat_id, 1.30, delay=0)
            g.connect(rst_fat_id, rid, 0.0, delay=1, mod=(gate_fat_mod, 0.0))
            g.connect(act_fat_id, rid, 0.34, delay=1)

        motor_regs: list[range] = []
        # All 4 motor pools share matched intrinsic parameters so none starves;
        # small symmetry-breaking biases + fatigue rebound rotate bouts across all 4!
        perm = self.rng.permutation(M)
        pool_bias = np.array([-0.018, -0.006, 0.006, 0.018])[perm]
        pool_g0 = float(self.rng.uniform(0.9985, 0.9991))
        pool_tau = float(self.rng.uniform(3.2, 4.0))
        pool_fat_mod = float(self.rng.uniform(4.20, 4.55))

        for d in range(M):
            m_reg = g.population(
                f"motor_{d}",
                self.n_motor_per_pool,
                Cell(
                    threshold=0.85,
                    tau=pool_tau,
                    refractory=2,
                    gamma=(pool_g0, 0.975),
                    threshold_rise=3.60,
                    teaching_drop=0.45,
                ),
            )
            self.regions[f"motor_{d}"] = m_reg
            motor_regs.append(m_reg)

        fatigue_reg = g.population("fatigue", M, Cell(threshold=0.65, tau=12.0, refractory=2))
        # Sustained winner-only efference copy (tau=12, threshold=1.10, refractory=6 + mutual & RestGate
        # inhibition): fires ONLY for the single sustained winning motor pool (0.000 multi-pool
        # overlap, zero startup-volley leak, zero stray rest spikes!).
        eff_reg = g.population(
            "efference",
            M,
            Cell(
                threshold=1.10,
                tau=12.0,
                refractory=6,
            ),
        )
        self.regions["fatigue"] = fatigue_reg
        self.regions["efference"] = eff_reg

        for d in range(M):
            fat_id = fatigue_reg.start + d
            eff_id = eff_reg.start + d
            for k, mid in enumerate(motor_regs[d]):
                w_ton = float(2.15 + pool_bias[d] + self.rng.uniform(-0.015, 0.015))
                g.connect(tonic_id, mid, w_ton, delay=0)
                for rid in gate_rst_reg:
                    for dl in (0, 1, 2, 3):
                        g.connect(rid, mid, -2.80, delay=dl)
                for k2, mid2 in enumerate(motor_regs[d]):
                    if k2 != k:
                        g.connect(mid2, mid, float(self.rng.uniform(0.08, 0.12)), delay=int(self.rng.integers(1, 4)))
                # Mutual 4-way winner-take-all across all motor pools: 1 clean direction per bout!
                for d_other in range(M):
                    if d_other != d:
                        for omid in motor_regs[d_other]:
                            g.connect(omid, mid, -2.80, delay=0)
                g.connect(mid, fat_id, 1.30, delay=0)
                g.connect(mid, eff_id, 1.20, delay=0)
                fat_mod = float(pool_fat_mod + self.rng.uniform(-0.08, 0.08))
                g.connect(fat_id, mid, 0.0, delay=1, mod=(fat_mod, 0.0))
                # Fatigue of recently-used pools nudges other pools to win the next bout
                for d_other in range(M):
                    if d_other != d:
                        g.connect(fatigue_reg.start + d_other, mid, 0.25, delay=int(self.rng.integers(1, 6)))
            for rid in gate_rst_reg:
                g.connect(rid, eff_id, -3.00, delay=0)
            for d_other in range(M):
                if d_other != d:
                    for omid in motor_regs[d_other]:
                        g.connect(omid, eff_id, -0.60, delay=0)
            g.connect(fat_id, gate_act_reg.start + (d % 2), float(self.rng.uniform(-0.03, 0.03)), delay=int(self.rng.integers(6, 36)))

        # ------------------------------------------------------------------
        # 6. Rate- & Contrast-Invariant Bayesian Visuomotor Agency: P(Eff_any | Motion(p))
        #    Eff_any pools the 4 mutually-exclusive own motor efference channels (0.000
        #    overlap, ~22% sparse episodic duty cycle).
        #    Presynaptic plastic synapse = visual Motion(p) (fixed=0.0 strictly!).
        #    Postsynaptic teacher = delayed own Eff_any (lags 12, 26 ticks).
        #    Because w updates ONLY on Motion(p) arrivals, w converges to P(Eff_any | Motion(p)):
        #      - Own arm: ~0.50-0.60 across every own-arm patch (invariant to 0.55x dim!)
        #      - Other arm / fast colored distractor: ~P(Eff_any) ~ 0.10-0.23, EVEN IF
        #        the other arm moves 5x faster or has 3x higher contrast!
        # ------------------------------------------------------------------
        eff_any_reg = g.population(
            "eff_any",
            1,
            Cell(threshold=0.55, tau=3.0, refractory=5),
        )
        self.regions["eff_any"] = eff_any_reg
        eff_any_id = eff_any_reg.start
        for m_pool in range(M):
            g.connect(eff_reg.start + m_pool, eff_any_id, 1.80, delay=0)

        eta = 0.0 if cfg.lesion == "frozen" else float(cfg.agency_eta)
        rho = 0.0 if cfg.lesion == "frozen" else float(cfg.agency_rho)
        # Strict exact discrete-time bounds on Agency(p):
        # 1) Peak-voltage bound at Eff_any=0, w=1.0, max physical Motion rate (1 spike / 2 ticks):
        #      S_peak = (release / tau) / (1 - (1 - 1/tau)^2) = (1.98 / 3.0) / (5/9) = 1.188 < 1.26
        #    -> STRICTLY IMPOSSIBLE to self-fire or phantom-lock when Eff_any=0!
        # 2) Worst-case threshold bound at max physical Eff_any rate (2 spikes / 5 ticks across 2 lags):
        #      m1_peak = (0.06 * 4.20) * (1 + 0.94^2) / (1 - 0.94^5) = 1.784
        #      r_min = 1.26 - 0.62 * 1.784 = +0.154 > 0 ALWAYS!
        # 3) Active Eff_any bout readout (m1_bout ~ 1.05 -> r_on ~ 0.61):
        #      Motion(w=0.80) burst reaches 0.95 >> 0.61 -> vigorous extra spikes on own arm,
        #      while Motion(w=0.20) peak = 0.238 << 0.61 -> exact 0 on non-owned patches!
        # 4) Three-factor break-even: p* = 1 / (2 + 1.05) = 0.328 (with rho=0.10 -> ~0.34,
        #    cleanly bisecting OTHER [0.09..0.23] vs OWN [0.45..0.60]!).
        agency_reg = g.population(
            "agency",
            P,
            Cell(
                threshold=1.26,
                eta=eta,
                rho=rho,
                tau=3.0,
                refractory=2,
                gamma=(0.85, 0.94),
                threshold_rise=0.0,
                teaching_drop=0.62,
            ),
        )
        self.regions["agency"] = agency_reg

        mt_w0 = float(cfg.agency_w0)
        eff_present = cfg.lesion != "no_efference"
        for p in range(P):
            ag_id = agency_reg.start + p
            # Presynaptic plastic visual motion Motion(p): STRICTLY fixed = 0.0!
            g.connect(
                mot_reg.start + p,
                ag_id,
                mt_w0,
                delay=0,
                release=1.98,
                mod=(0.0, 0.0),
                fixed=0.0,
            )
            if eff_present:
                for lag in cfg.efference_lags:
                    g.connect(
                        eff_any_id,
                        ag_id,
                        0.0,
                        delay=int(lag),
                        release=0.05,
                        mod=(0.0, 4.20),
                        fixed=84.0,
                    )

        # Exact unlearned efference reference copy EffRef (1 neuron)
        eff_ref_reg = g.population(
            "eff_ref",
            1,
            Cell(
                threshold=1.26,
                tau=3.0,
                refractory=2,
                gamma=(0.85, 0.94),
                threshold_rise=0.0,
                teaching_drop=0.62,
            ),
        )
        self.regions["eff_ref"] = eff_ref_reg
        ref_id = eff_ref_reg.start
        if eff_present:
            for lag in cfg.efference_lags:
                g.connect(eff_any_id, ref_id, 0.0, delay=int(lag), release=0.05, mod=(0.0, 4.20), fixed=84.0)
        else:
            g.connect(tonic_id, ref_id, 0.0, delay=0)

        # Live Online Self-Body Ownership Map SelfBody(p) + Global Competitive SelfNorm
        # Strict worst-case M1 bound: r >= 0.24 - 0.05 * 0.60 = +0.210 > 0 ALWAYS!
        sb_reg = g.population(
            "self_body",
            P,
            Cell(
                threshold=0.24,
                tau=5.0,
                refractory=3,
                gamma=(0.90, 0.992),
                threshold_rise=0.25,
                teaching_drop=0.05,
            ),
        )
        norm_reg = g.population("self_norm", 4, Cell(threshold=1.80, tau=10.0, refractory=2))
        self.regions["self_body"] = sb_reg
        self.regions["self_norm"] = norm_reg

        for r in range(self.grid_h):
            for c in range(self.grid_w):
                p = r * self.grid_w + c
                sb_id = sb_reg.start + p
                # Exact spike-for-spike cancellation of unlearned Agency:
                # +2.20 vs -2.25 (same delay=0!) -> strict 0 on frozen/no_eff/other!
                g.connect(ref_id, sb_id, -2.25, delay=0)
                g.connect(agency_reg.start + p, sb_id, 2.20, delay=0, mod=(0.0, 0.30))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w:
                        g.connect(sb_reg.start + nr * self.grid_w + nc, sb_id, 0.16, delay=1)
                for nid in norm_reg:
                    g.connect(sb_id, nid, 0.40, delay=0)
                    g.connect(nid, sb_id, -0.18, delay=0, mod=(0.25, 0.0))

        # ------------------------------------------------------------------
        # 6. Co-Moving Self-Anomaly & Causal-Axis Contingency Probing:
        #    SelfSurprise(p) = strict pure-modulatory coincidence of Surprise(p) AND SelfBody(p)
        #    (gamma[1]=0.92 ~ 50ms co-motion window; center patch ONLY so static wall marks
        #    at adjacent edge patches do not bleed into SelfSurprise!).
        #    ProbeAxis(m) recruits the specific causal antagonist axis (m, m^1) whose
        #    delayed Eff(m) coincided with SelfSurprise(p)!
        # ------------------------------------------------------------------
        # Strict exact discrete-time peak bounds on SelfSurprise(p):
        # 1) SelfBody=0, max physical Surprise rate (1/2):
        #      S_peak = (2.38/4.0)/(1-(3/4)^2) = 1.360 < 1.400 -> STRICT ZERO outside SelfBody!
        # 2) Worst-case exact discrete-time m1 peak (center SelfBody only, c=3, gamma=0.78, mod=2.40):
        #      m1_peak = (0.22 * 2.40) / (1 - 0.78^3) = 1.005
        #      r_min = 1.40 - 1.10 * 1.005 = +0.295 > 0 ALWAYS!
        # 3) Surprise=0, any SelfBody activity (w_sb = 0.0 strictly):
        #      S_peak = 0.000 < r_min = +0.295 -> STRICT ZERO without Surprise!
        ss_reg = g.population(
            "self_surprise",
            P,
            Cell(
                threshold=1.40,
                tau=4.0,
                refractory=3,
                gamma=(0.0, 0.78),
                teaching_drop=1.10,
            ),
        )
        # 4 motor-specific probing pools (one per motor pool m): binds SelfSurprise(p) to
        # the delayed causal motor Eff(m) that moved the surprised self-patch!
        # Strict exact discrete-time bounds:
        # 1) Worst-case Eff(m) m1_peak (2 lags, c=6, gamma=0.985, mod=1.40):
        #      m1_peak = (0.015 * 1.40) * (1 + 0.985) / (1 - 0.985^6) = 0.482
        #      r_min = 1.10 - 1.65 * 0.482 = +0.305 > 0 ALWAYS!
        # 2) Non-causal bound at Eff=0: 3 simultaneous patches of SelfSurprise (w=0.85, c=3, tau=6)
        #      S_peak = (3*0.85/6.0)/(1-(5/6)^3) = 1.009 < 1.10 -> STRICTLY ZERO non-causal firing!
        # 3) Multi-spike evidence integration (tau=6, w=0.85): sparse residual spikes stay
        #      below r_on (~0.60), while sustained co-moving arm-mark bursts fire briskly!
        probe_axis_reg = g.population(
            "probe_axis",
            M,
            Cell(
                threshold=1.10,
                tau=6.0,
                refractory=3,
                gamma=(0.0, 0.985),
                teaching_drop=1.65,
            ),
        )
        self.regions["self_surprise"] = ss_reg
        self.regions["probe_axis"] = probe_axis_reg

        for r in range(self.grid_h):
            for c in range(self.grid_w):
                p = r * self.grid_w + c
                ss_id = ss_reg.start + p
                g.connect(surp_reg.start + p, ss_id, 2.38, delay=0)
                g.connect(sb_reg.start + p, ss_id, 0.0, delay=0, release=0.0, mod=(0.0, 2.40))
                for m_pool in range(M):
                    g.connect(ss_id, probe_axis_reg.start + m_pool, 0.85, delay=0)

        for m_pool in range(M):
            pa_id = probe_axis_reg.start + m_pool
            if eff_present:
                for lag in cfg.efference_lags:
                    g.connect(eff_reg.start + m_pool, pa_id, 0.0, delay=int(lag), release=0.0, mod=(0.0, 1.40))
            # Cross-axis lateral competition so the causal axis suppresses the orthogonal axis
            for other_m in range(M):
                if (other_m // 2) != (m_pool // 2):
                    g.connect(probe_axis_reg.start + other_m, pa_id, -1.20, delay=0)

        if cfg.lesion != "cut_epistemic_return":
            for m_pool in range(M):
                pa_id = probe_axis_reg.start + m_pool
                # Learned-axis contingency probing: wakes ActiveGate, suppresses RestGate,
                # and drives ONLY the causal antagonist axis (m_pool, m_pool ^ 1) to actively
                # test mark co-motion!
                for gid in gate_act_reg:
                    g.connect(pa_id, gid, 2.20, delay=1, mod=(0.0, 0.70))
                for rid in gate_rst_reg:
                    g.connect(pa_id, rid, -3.60, delay=1)
                for target_m in (m_pool, m_pool ^ 1):
                    for mid in motor_regs[target_m]:
                        g.connect(pa_id, mid, 1.60, delay=1, mod=(0.0, 1.05))
                    g.connect(pa_id, fatigue_reg.start + target_m, 0.95, delay=1)

    def encode_frame(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Pack raw uint8 RGB [H, W, 3] directly into cone photoreceptor currents (zero preprocessing)."""
        flat = rgb_uint8.astype(np.float32).ravel() * (1.0 / 255.0)
        n = flat.size
        for k in range(self.n_levels):
            self._input_buf[k * n : (k + 1) * n] = flat
        self._input_buf[-1] = 1.0
        return self._input_buf

    def step(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Advance the entire dynamic PAULA connectome by one 4 ms tick.

        Returns continuous motor drive shape (4,) in [0, 1] directly from motor spike counts.
        """
        inp = self.encode_frame(rgb_uint8)
        act = self.stream.run(inp[None, :], period=1)
        self.last_spikes = act.spikes()[0]
        self.tick += 1
        motor_counts = self.last_spikes[self._motor_idx].sum(axis=1)
        return np.clip(motor_counts.astype(np.float64) / 1.5, 0.0, 1.0)

    def self_body_spikes(self) -> np.ndarray:
        return self.last_spikes[self._self_body_idx].reshape(self.grid_h, self.grid_w)

    def surprise_spikes(self) -> np.ndarray:
        return self.last_spikes[self._surprise_idx].reshape(self.grid_h, self.grid_w)

    def self_surprise_spikes(self) -> np.ndarray:
        return self.last_spikes[self._self_surprise_idx].reshape(self.grid_h, self.grid_w)

    def probe_axis_spikes(self) -> np.ndarray:
        return self.last_spikes[self._probe_axis_idx].astype(np.float64)

    def agency_weights(self) -> np.ndarray:
        """Non-destructively snapshot current plastic Motion -> Agency(p) weights."""
        # Port 0 on each Agency(p) is the single plastic Motion(p) synapse!
        ports = [(int(cid), 0) for cid in self._agency_idx]
        probe = self.stream.branch()
        zero_inp = np.zeros((1, len(self.graph.receptors)), dtype=np.float32)
        act = probe.run(zero_inp, period=1, trace=ports)
        return act.trace[0, :, 8].reshape(self.grid_h, self.grid_w).copy()

    def hab_weights(self) -> np.ndarray:
        """Non-destructively snapshot current plastic Feat -> Hab(lp, f) familiarity weights."""
        # Port 1 on each Hab(lp, f) is the plastic Feat(lp, f) synapse (port 0 is HabDrive teacher)
        ports = [(int(cid), 1) for cid in self._hab_idx]
        probe = self.stream.branch()
        zero_inp = np.zeros((1, len(self.graph.receptors)), dtype=np.float32)
        act = probe.run(zero_inp, period=1, trace=ports)
        return act.trace[0, :, 8].reshape(self.loc_h, self.loc_w, self.n_feat_channels).copy()

    def summary_stats(self) -> dict[str, int]:
        n_plastic_agency = self.n_patches
        n_plastic_hab = self.n_local * self.n_feat_channels
        return {
            "total_neurons": len(self.graph.cells),
            "receptors": len(self.graph.receptors),
            "dynamic_neurons": len(self.graph.cells) - len(self.graph.receptors),
            "synapses": sum(len(x) for x in self.graph.inputs),
            "plastic_agency_synapses": n_plastic_agency,
            "plastic_hab_synapses": n_plastic_hab,
            "patches": self.n_patches,
        }
