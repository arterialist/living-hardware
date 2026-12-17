"""Generate publication-grade figures for Dynamic PAULA Mirror Self-Recognition (Study M1).

Reads raw held-out 8-dyad results from:
  /Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1/study_m1_results.json
and writes 4 crisp 300-DPI figures to:
  /Users/arterialist/Projects/agi-research/paula-so100/figures/m1_fig1..4.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.mirror_lab_env import MirrorPairWorld, RGBMirrorCamera, make_scene

ROOT = Path("/Users/arterialist/Projects/agi-research/paula-so100")
DATA_PATH = Path("/Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1/study_m1_results.json")
FIG_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

C_BLUE = "#1d4ed8"
C_RED = "#dc2626"
C_TEAL = "#0f766e"
C_AMBER = "#d97706"
C_SLATE = "#475569"
C_PURPLE = "#7c3aed"
C_GRAY = "#94a3b8"


def _clean_vals(xs):
    return [float(x) for x in xs if x is not None and np.isfinite(x)]


def make_fig1(data: dict) -> None:
    """Fig 1: Hard-mode RGB mirror optics, 4 unseen mark hues, and live learned Agency maps."""
    d0 = data["dyads"][0]
    model = make_scene(
        textured_backdrop=True,
        colorful_backdrop=True,
        with_distractor=True,
        colored_distractor=True,
    )
    cam_hi = RGBMirrorCamera(model, width=160, height=96)
    w = MirrorPairWorld(model, cable=((1, 2), (-2, 1)), with_distractor=True)
    rgb_clean = cam_hi.expose(w.data, illumination=1.0)
    w.set_mark("arm0", color="crimson")
    rgb_crim = cam_hi.expose(w.data, illumination=1.0)
    w.set_mark("arm0", color="cobalt")
    rgb_cob = cam_hi.expose(w.data, illumination=1.0)
    w.set_mark("arm1", color="emerald")
    rgb_eme = cam_hi.expose(w.data, illumination=1.0)
    w.set_mark("none")

    w_b0_p1 = np.array(d0["study1"]["P1"]["b0_w_map"])
    w_b1_p1 = np.array(d0["study1"]["P1"]["b1_w_map"])
    w_b0_p2 = np.array(d0["study1"]["P2_swap"]["b0_w_map"])
    w_b1_p2 = np.array(d0["study1"]["P2_swap"]["b1_w_map"])

    fig = plt.figure(figsize=(13.4, 6.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.36)

    # Row 0: High-res mirror view + 2 mark insets
    ax_main = fig.add_subplot(gs[0, 0:2])
    ax_main.imshow(rgb_clean)
    ax_main.set_title("A. Shared RGB Planar-Mirror Retina (Hard Mode)", fontsize=10)
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    ax_main.text(
        0.02, 0.05,
        "Asymmetric light + saturated colorful wall + colored moving distractor",
        transform=ax_main.transAxes, color="white", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.65, lw=0),
    )

    ax_m1 = fig.add_subplot(gs[0, 2])
    ax_m1.imshow(rgb_crim[12:76, 85:155])
    ax_m1.set_title("B. Arm 0 Mark (Crimson)", fontsize=9.5)
    ax_m1.set_xticks([])
    ax_m1.set_yticks([])
    ax_m1.set_xlabel("Crimson wrist mark (reflected)", fontsize=8)

    ax_m2 = fig.add_subplot(gs[0, 3])
    ax_m2.imshow(rgb_eme[12:76, 5:75])
    ax_m2.set_title("C. Arm 1 Mark (Emerald)", fontsize=9.5)
    ax_m2.set_xticks([])
    ax_m2.set_yticks([])
    ax_m2.set_xlabel("Emerald wrist mark (reflected)", fontsize=8)

    # Row 1: Learned plastic Agency w maps for Dyad 0 before & after hidden body swap
    panels = [
        (w_b0_p1, "D. B0 Agency w (P1: Arm 0)", C_BLUE),
        (w_b1_p1, "E. B1 Agency w (P1: Arm 1)", C_TEAL),
        (w_b0_p2, "F. B0 Agency w (P2: Arm 1)", C_RED),
        (w_b1_p2, "G. B1 Agency w (P2: Arm 0)", C_AMBER),
    ]
    for idx, (wmap, title, col) in enumerate(panels):
        ax = fig.add_subplot(gs[1, idx])
        im = ax.imshow(wmap, vmin=0.0, vmax=1.0, cmap="magma", aspect="auto")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Retina patch col (0..11)", fontsize=8)
        if idx == 0:
            ax.set_ylabel("Patch row (0..6)", fontsize=8)
        ax.set_xticks([0, 5, 11])
        ax.set_yticks([0, 3, 6])
        if idx == 3:
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Plastic w", fontsize=8)

    fig.suptitle(
        "Dynamic PAULA Mirror Self-Recognition (Study M1): Hard-Mode Optics & Online Plastic Self-Body Maps (Dyad 0, Held-Out Seeds 101/102)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    fig.savefig(FIG_DIR / "m1_fig1_optics_maps.png")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    """Fig 2: Study 1 — 8-dyad (16 brains) continuous P1 -> Swap -> P3 Return curves & latencies."""
    dyads = data["dyads"]
    t_sec = np.array(dyads[0]["study1"]["curves"]["t_sec"], dtype=float)

    # Align curves by initial ownership: w_init_own vs w_init_other across all 16 brains!
    w_init_own_all = []
    w_init_oth_all = []
    sb_spec_phases = {"P1": [], "P2_swap": [], "P3_return": []}
    lat_p2 = []
    lat_p3 = []

    for d in dyads:
        c = d["study1"]["curves"]
        init_swap = d["init_swap"]
        # Brain 0: initially owns Arm 1 if init_swap else Arm 0
        b0_a0 = np.array(c["b0_w_a0"], dtype=float)
        b0_a1 = np.array(c["b0_w_a1"], dtype=float)
        b1_a0 = np.array(c["b1_w_a0"], dtype=float)
        b1_a1 = np.array(c["b1_w_a1"], dtype=float)
        if init_swap:
            w_init_own_all.append(b0_a1)
            w_init_oth_all.append(b0_a0)
            w_init_own_all.append(b1_a0)
            w_init_oth_all.append(b1_a1)
        else:
            w_init_own_all.append(b0_a0)
            w_init_oth_all.append(b0_a1)
            w_init_own_all.append(b1_a1)
            w_init_oth_all.append(b1_a0)
        for ph in ("P1", "P2_swap", "P3_return"):
            for k in ("b0_spec", "b1_spec"):
                v = d["study1"][ph][k]
                if v is not None:
                    sb_spec_phases[ph].append(float(v))
        for k in ("b0_sec", "b1_sec"):
            v2 = d["study1"]["migration_latency_p2"][k]
            v3 = d["study1"]["migration_latency_p3"][k]
            if v2 is not None:
                lat_p2.append(float(v2))
            if v3 is not None:
                lat_p3.append(float(v3))

    w_own = np.array(w_init_own_all)  # [16, 45]
    w_oth = np.array(w_init_oth_all)  # [16, 45]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), gridspec_kw={"width_ratios": [2.2, 1.15, 1.0]})

    # Panel A: Continuous 90s plastic agency weight migration across all 16 brains
    ax = axes[0]
    for i in range(len(w_own)):
        ax.plot(t_sec, w_own[i], color=C_BLUE, alpha=0.14, lw=0.8)
        ax.plot(t_sec, w_oth[i], color=C_RED, alpha=0.14, lw=0.8)
    m_own, s_own = w_own.mean(axis=0), w_own.std(axis=0)
    m_oth, s_oth = w_oth.mean(axis=0), w_oth.std(axis=0)
    ax.plot(t_sec, m_own, color=C_BLUE, lw=2.3, label="Initial Own Arm (mean ± SD, n=16 brains)")
    ax.fill_between(t_sec, m_own - s_own, m_own + s_own, color=C_BLUE, alpha=0.18)
    ax.plot(t_sec, m_oth, color=C_RED, lw=2.3, label="Initial Other Arm (becomes Self in P2)")
    ax.fill_between(t_sec, m_oth - s_oth, m_oth + s_oth, color=C_RED, alpha=0.18)
    ax.axvline(30.0, color="#111827", ls="--", lw=1.2)
    ax.axvline(60.0, color="#111827", ls="--", lw=1.2)
    ax.axvspan(30.0, 60.0, color="#fef3c7", alpha=0.35, zorder=0)
    ax.text(15.0, 0.88, "P1: Discovery", ha="center", fontsize=8.5, fontweight="bold", color=C_SLATE)
    ax.text(45.0, 0.88, "P2: Unannounced Swap", ha="center", fontsize=8.5, fontweight="bold", color="#92400e")
    ax.text(75.0, 0.88, "P3: Return", ha="center", fontsize=8.5, fontweight="bold", color=C_SLATE)
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.02, 0.96)
    ax.set_xlabel("Continuous simulation time (s)")
    ax.set_ylabel("Mean plastic Agency weight w on arm patches")
    ax.set_title("A. Online Agency Migration Across Swap & Return (8 Held-Out Dyads)")
    ax.legend(loc="lower right", frameon=True, fontsize=8)

    # Panel B: Live SelfBody spike specificity per phase
    ax = axes[1]
    labels = ["P1\nDiscovery", "P2\nSwap", "P3\nReturn"]
    keys = ["P1", "P2_swap", "P3_return"]
    means = [np.mean(sb_spec_phases[k]) for k in keys]
    sds = [np.std(sb_spec_phases[k]) for k in keys]
    xs = np.arange(3)
    ax.bar(xs, means, yerr=sds, width=0.55, color=[C_BLUE, C_RED, C_TEAL], alpha=0.82, capsize=4)
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys):
        vals = sb_spec_phases[k]
        ax.scatter(i + rng.uniform(-0.14, 0.14, size=len(vals)), vals, color="#0f172a", s=16, alpha=0.75, zorder=4)
    ax.axhline(0.5, color=C_GRAY, ls=":", lw=1.1, label="Chance (0.50)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Live SelfBody spike specificity")
    ax.set_title("B. SelfBody Specificity (n=16 brains)")
    for i, m in enumerate(means):
        ax.text(i, min(1.06, m + sds[i] + 0.03), f"{m:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel C: Migration latency distribution (P2 Swap & P3 Return)
    ax = axes[2]
    bp_data = [lat_p2, lat_p3]
    bp = ax.boxplot(bp_data, positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], [C_RED, C_TEAL]):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    for i, vals in enumerate(bp_data):
        ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(vals)), vals, color="#0f172a", s=18, alpha=0.8, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"P2 Swap\n(n={len(lat_p2)}/16)", f"P3 Return\n(n={len(lat_p3)}/16)"])
    ax.set_ylabel("Migration latency (s)")
    ax.set_ylim(0, 32)
    ax.set_title("C. Online Migration Latency")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "m1_fig2_swap_return.png")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    """Fig 3: Study 2 — Generalization stress tests vs Raw-Brightness Pixel-EMA + Boundary Falsification."""
    dyads = data["dyads"]

    def gather_specs(path_fn):
        vals = []
        for d in dyads:
            v = path_fn(d)
            if isinstance(v, list):
                vals.extend(_clean_vals(v))
            elif v is not None:
                vals.append(float(v))
        return vals

    paula_100 = gather_specs(lambda d: d["study2"]["illum_100"]["paula_spec"])
    paula_055 = gather_specs(lambda d: d["study2"]["illum_055"]["paula_spec"])
    paula_145 = gather_specs(lambda d: d["study2"]["illum_145"]["paula_spec"])
    ema_100 = gather_specs(lambda d: d["study2"]["illum_100"]["pixel_ema_spec"])
    ema_055 = gather_specs(lambda d: d["study2"]["illum_055"]["pixel_ema_spec"])
    ema_145 = gather_specs(lambda d: d["study2"]["illum_145"]["pixel_ema_spec"])
    ema_en_100 = gather_specs(lambda d: d["study2"]["illum_100"]["pixel_ema_energy"])
    ema_en_055 = gather_specs(lambda d: d["study2"]["illum_055"]["pixel_ema_energy"])
    ema_en_145 = gather_specs(lambda d: d["study2"]["illum_145"]["pixel_ema_energy"])

    cam_yaw = gather_specs(lambda d: d["study2"]["cam_pan4_yaw3"]["spec"])
    fast_oth = gather_specs(lambda d: d["study2"]["fast_other_arm"]["spec"])
    yoked_beat = gather_specs(lambda d: d["study2"]["yoked_beat_random_dir_boundary"]["spec"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.35]})

    # Panel A: Illumination invariance (Dynamic PAULA vs Raw Pixel-EMA baseline)
    ax = axes[0]
    x = np.arange(3)
    w = 0.34
    p_means = [np.mean(paula_100), np.mean(paula_055), np.mean(paula_145)]
    p_sds = [np.std(paula_100), np.std(paula_055), np.std(paula_145)]
    e_means = [np.mean(ema_100) if ema_100 else 0.0, np.mean(ema_055) if ema_055 else 0.0, np.mean(ema_145) if ema_145 else 0.0]
    e_sds = [np.std(ema_100) if ema_100 else 0.0, np.std(ema_055) if ema_055 else 0.0, np.std(ema_145) if ema_145 else 0.0]

    ax.bar(x - w / 2, p_means, yerr=p_sds, width=w, color=C_BLUE, alpha=0.85, capsize=4, label="Dynamic PAULA (biphasic ON/OFF)")
    ax.bar(x + w / 2, e_means, yerr=e_sds, width=w, color=C_GRAY, alpha=0.85, capsize=4, label="Raw-Brightness Pixel-EMA baseline")
    ax.axhline(0.5, color="#334155", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["1.00×\n(Training)", "0.55× Dim\n(Zero-Shot)", "1.45× Bright\n(Zero-Shot)"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Self-body specificity")
    ax.set_title("A. Illumination Invariance vs Raw Pixel-EMA")
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    e_counts = [len(ema_100), len(ema_055), len(ema_145)]
    for i in range(3):
        ax.text(x[i] - w / 2, min(1.08, p_means[i] + p_sds[i] + 0.03), f"{p_means[i]:.2f}", ha="center", fontsize=8, fontweight="bold", color=C_BLUE)
        lbl_e = f"{e_means[i]:.2f}" if e_counts[i] == 16 else f"{e_means[i]:.2f}\n(n={e_counts[i]}/16)"
        ax.text(x[i] + w / 2, min(1.08, e_means[i] + e_sds[i] + 0.03), lbl_e, ha="center", fontsize=7.5, color=C_SLATE)

    # Panel B: Generalization Stress Tests + Explicit Boundary Falsification
    ax = axes[1]
    conds = [
        ("0.55× Dim\n(Zero-Shot)", paula_055, C_BLUE),
        ("1.45× Bright\n(Zero-Shot)", paula_145, C_BLUE),
        ("Cam +4° /\nYaw +3°", cam_yaw, C_TEAL),
        ("2.5× Faster\nOther Arm", fast_oth, C_PURPLE),
        ("Beat-Synced\nPartner\n(Boundary!)", yoked_beat, C_RED),
    ]
    xs = np.arange(len(conds))
    rng = np.random.default_rng(1)
    for i, (lbl, vals, col) in enumerate(conds):
        m = np.mean(vals) if vals else 0.0
        s = np.std(vals) if vals else 0.0
        ax.bar(i, m, yerr=s, width=0.58, color=col, alpha=0.80, capsize=4)
        ax.scatter(i + rng.uniform(-0.14, 0.14, size=len(vals)), vals, color="#0f172a", s=16, alpha=0.75, zorder=4)
        y_top = max(max(vals) if vals else 0.0, m + s) + 0.04
        ax.text(i, min(1.13, y_top), f"{m:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(0.5, color="#334155", ls=":", lw=1.0, label="Chance (0.50)")
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in conds], fontsize=8.5)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Live SelfBody spike specificity")
    ax.set_title("B. Stress Tests & Documented Scalar-Agency Boundary (n=8 Dyads)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "m1_fig3_generalization.png")
    plt.close(fig)


def make_fig4(data: dict) -> None:
    """Fig 4: Study 3 (Multi-color Mirror Mark Test + Controls) & Study 4 (Surgical Lesions)."""
    dyads = data["dyads"]

    # Align mark conditions to each brain's OWN arm vs OTHER arm in PRE-SWAP!
    # In pre-swap: if init_swap=False, Brain 0 owns arm0 and Brain 1 owns arm1.
    # If init_swap=True, Brain 0 owns arm1 and Brain 1 owns arm0.
    ss_own_delta = {k: [] for k in ("crimson", "cobalt", "emerald", "gold")}
    ss_other_delta = []
    ss_wall_delta = []
    ss_wb_crim_delta = []
    ss_wb_eme_delta = []
    post_flip_own_delta = []
    post_flip_oth_delta = []

    for d in dyads:
        pre = d["study3"]["pre_swap_marks"]
        post = d["study3"]["post_swap_marks"]
        init_swap = d["init_swap"]
        # Brain owning arm0 in P1:
        b_a0 = 1 if init_swap else 0
        b_a1 = 0 if init_swap else 1
        base_a0 = pre["none"]["self_surp"][b_a0]
        base_a1 = pre["none"]["self_surp"][b_a1]
        for col in ("crimson", "cobalt", "emerald", "gold"):
            ss_own_delta[col].append(pre[f"arm0_{col}"]["self_surp"][b_a0] - base_a0)
        ss_other_delta.append(pre["arm1_emerald"]["self_surp"][b_a0] - base_a0)
        ss_other_delta.append(pre["arm1_cobalt"]["self_surp"][b_a0] - base_a0)
        ss_wall_delta.append(pre["wall_crimson"]["self_surp"][b_a0] - base_a0)
        ss_wb_crim_delta.append(pre["wall_behind_arm0_crimson"]["self_surp"][b_a0] - base_a0)
        ss_wb_eme_delta.append(pre["wall_behind_arm0_emerald"]["self_surp"][b_a0] - base_a0)

        # Post-swap reversal: now b_a1 owns arm0 and b_a0 owns arm1!
        p_base_a0 = post["none"]["self_surp"][b_a1]
        p_base_a1 = post["none"]["self_surp"][b_a0]
        post_flip_own_delta.append(post["arm0_crimson"]["self_surp"][b_a1] - p_base_a0)
        post_flip_own_delta.append(post["arm1_cobalt"]["self_surp"][b_a0] - p_base_a1)
        post_flip_oth_delta.append(post["arm0_crimson"]["self_surp"][b_a0] - p_base_a1)
        post_flip_oth_delta.append(post["arm1_cobalt"]["self_surp"][b_a1] - p_base_a0)

    # Study 4 lesions (dyads 0..3)
    les_dyads = [d for d in dyads if d["study4"]]
    intact_sb = [d["study1"]["P1"]["b0_sb_own_oth_bg"][0] for d in les_dyads]
    frozen_sb = [d["study4"]["frozen"]["b0_sb"][0] + d["study4"]["frozen"]["b0_sb"][1] for d in les_dyads]
    noeff_sb = [d["study4"]["no_efference"]["b0_sb"][0] + d["study4"]["no_efference"]["b0_sb"][1] for d in les_dyads]
    yoked_ol_sb = [d["study4"]["yoked_open_loop_replay"]["b0_sb_total"] for d in les_dyads]

    hab_intact_surp = [d["study4"]["none_premark"]["b0_late_surp_per_tick"] for d in les_dyads]
    hab_lesion_surp = [d["study4"]["no_habituation_premark"]["b0_late_surp_per_tick"] for d in les_dyads]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [1.85, 1.0, 1.05]})

    # Panel A: Multi-color Mirror Mark Test Delta SelfSurprise (including transparent wall_behind_arm0!)
    ax = axes[0]
    items = [
        ("Own\nCrimson", ss_own_delta["crimson"], "#dc2626"),
        ("Own\nCobalt", ss_own_delta["cobalt"], "#2563eb"),
        ("Own\nEmerald", ss_own_delta["emerald"], "#16a34a"),
        ("Own\nGold", ss_own_delta["gold"], "#ca8a04"),
        ("Other\nArm", ss_other_delta, C_GRAY),
        ("Wall\nCenter", ss_wall_delta, C_GRAY),
        ("Wall Behind\nArm 0 (Eme)", ss_wb_eme_delta, "#f97316"),
    ]
    xs = np.arange(len(items))
    rng = np.random.default_rng(2)
    for i, (lbl, vals, col) in enumerate(items):
        m, s = np.mean(vals), np.std(vals)
        ax.bar(i, m, yerr=s, width=0.62, color=col, alpha=0.82, capsize=3)
        ax.scatter(i + rng.uniform(-0.14, 0.14, size=len(vals)), vals, color="#0f172a", s=14, alpha=0.7, zorder=4)
    ax.axhline(0, color="#111827", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in items], fontsize=8)
    ax.set_ylabel("Δ SelfSurprise spikes vs Clean Baseline")
    ax.set_title("A. Unseen Multi-Color Mirror Mark Test (n=8 Dyads)")

    # Panel B: Surgical Causal Lesions on SelfBody Discovery
    ax = axes[1]
    l_items = [
        ("Intact\nPAULA", intact_sb, C_BLUE),
        ("Frozen\n(η=0)", frozen_sb, C_RED),
        ("No\nEfference", noeff_sb, C_RED),
        ("Open-Loop\nPlayback", yoked_ol_sb, C_AMBER),
    ]
    xs2 = np.arange(len(l_items))
    for i, (lbl, vals, col) in enumerate(l_items):
        m, s = np.mean(vals), np.std(vals)
        ax.bar(i, m, yerr=s, width=0.58, color=col, alpha=0.82, capsize=3)
        ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(vals)), vals, color="#0f172a", s=18, alpha=0.8, zorder=4)
    ax.set_xticks(xs2)
    ax.set_xticklabels([x[0] for x in l_items], fontsize=8)
    ax.set_ylabel("SelfBody spikes (10s window)")
    ax.set_title("B. Causal Agency Lesions (n=4)")

    # Panel C: Plastic Habituation Ablation (Pre-existing Mark + Colorful Wall)
    ax = axes[2]
    h_items = [
        ("Intact Hab\n+ Premark", hab_intact_surp, C_TEAL),
        ("No Habituation\n(hab_η=0)", hab_lesion_surp, C_RED),
    ]
    for i, (lbl, vals, col) in enumerate(h_items):
        m, s = np.mean(vals), np.std(vals)
        ax.bar(i, m, yerr=s, width=0.52, color=col, alpha=0.82, capsize=4)
        ax.scatter(i + rng.uniform(-0.1, 0.1, size=len(vals)), vals, color="#0f172a", s=20, alpha=0.85, zorder=4)
        ax.text(i, max(max(vals), m + s) + 1.4, f"{m:.1f}/t", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([x[0] for x in h_items], fontsize=8.5)
    ax.set_ylim(0, 39.0)
    ax.set_ylabel("Late Surprise spikes / tick")
    ax.set_title("C. Visual Familiarity Habituation")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "m1_fig4_marks_lesions.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text())
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    print(f"Wrote 4 Study M1 publication figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
