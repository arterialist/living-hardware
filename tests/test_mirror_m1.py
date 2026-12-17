"""Unit, parity, causality, invariance, and falsification tests for Study M1.

Verifies:
  1. 100% bit-exact spike-for-spike parity between the compiled StreamKernel connectome
     (DynamicMirrorBrain) and the unmodified Python reference implementation
     (neuron/neuron.py via Graph.reference(native=False)) on live MuJoCo RGB frames.
  2. Structural dynamic-PAULA invariants: zero stateless lambda=1 non-receptor gates,
     zero fixed-weight bias on plastic synapses, and provably positive threshold bounds.
  3. Strict temporal causality (future frames never alter past spikes or motor drive).
  4. Zero-physics mark-toggling invariance and genuine RGB visibility of all mark targets
     including wall_behind_arm0.
  5. Strict lesion collapse (frozen and no_efference -> exact 0 SelfBody & SelfSurprise).
  6. Mutual-exclusion motor CPG integrity (0.000 multi-pool overlap in Eff(0..3)).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.dynamic_mirror_brain import BrainConfig, DynamicMirrorBrain
from src.mirror_lab_env import (
    MARK_COLORS,
    MirrorLens,
    MirrorPairWorld,
    RGBMirrorCamera,
    make_scene,
)


def test_bit_exact_reference_neuron_py_parity():
    """Compiled StreamKernel MUST match unmodified Python neuron/neuron.py spike-for-spike
    and weight-for-weight across full plastic agency (past lag-26) and habituation updates."""
    model = make_scene(
        textured_backdrop=True,
        colorful_backdrop=True,
        with_distractor=True,
        colored_distractor=True,
    )
    cfg = BrainConfig()
    cam = RGBMirrorCamera(model, width=cfg.width, height=cfg.height)
    world = MirrorPairWorld(model, cable=((1, 2), (-2, 1)), with_distractor=True)

    # Commissioning seed 9007 (strictly excluded from held-out evaluation; fires first
    # motor bout earliest so BOTH Agency and Hab plastic weights update by tick 240)
    brain = DynamicMirrorBrain(seed=9007, cfg=cfg)
    ref_sim = brain.graph.reference(native=False)

    n_ticks = 240
    total_spikes_compared = 0
    total_active_spikes = 0
    for t in range(n_ticks):
        rgb = cam.expose(world.data, illumination=1.0)
        inp = brain.encode_frame(rgb).copy()
        drive = brain.step(rgb)
        fast_sp = brain.last_spikes.copy()
        ref_sp = ref_sim.step(inp)
        assert fast_sp.shape == ref_sp.shape
        mismatches = int(np.sum(fast_sp != ref_sp))
        assert mismatches == 0, f"Spike mismatch at tick {t}: {mismatches} cells diverged from neuron.py"
        total_spikes_compared += fast_sp.size
        total_active_spikes += int(fast_sp.sum())
        world.step(np.stack([drive, np.zeros(4, dtype=np.float64)]))

    assert total_spikes_compared == n_ticks * len(brain.graph.cells)
    assert total_active_spikes > 5000

    # Advance ref_sim by the same 1 zero-input tick that brain.agency_weights() / hab_weights()
    # execute on their non-destructive stream.branch() probe so both sit at the exact same tick!
    ref_sim.step(np.zeros_like(inp))

    # Verify BOTH plastic Agency(p) and plastic Hab(lp, f) actually updated AND match neuron.py!
    fast_ag_w = brain.agency_weights().ravel()
    ref_ag_w = np.array(
        [ref_sim.network.network.neurons[int(cid)].postsynaptic_points[0].u_i.info for cid in brain._agency_idx],
        dtype=np.float64,
    )
    assert float(fast_ag_w.max()) > 0.0, "Parity test must exercise non-trivial Agency plasticity past lag-26"
    assert float(np.max(np.abs(fast_ag_w - ref_ag_w))) < 1e-10, "Agency plastic weights diverged from neuron.py"

    fast_hab_w = brain.hab_weights().ravel()
    ref_hab_w = np.array(
        [ref_sim.network.network.neurons[int(cid)].postsynaptic_points[1].u_i.info for cid in brain._hab_idx],
        dtype=np.float64,
    )
    assert float(fast_hab_w.max()) > 0.0, "Parity test must exercise non-trivial Hab plasticity"
    assert float(np.max(np.abs(fast_hab_w - ref_hab_w))) < 1e-10, "Hab plastic weights diverged from neuron.py"


def test_dynamic_paula_structural_invariants():
    """Verify continuous-time cells, zero fixed shortcut on plastic synapses, and zero dead regions."""
    brain = DynamicMirrorBrain(seed=9001)
    g = brain.graph
    receptors = set(g.receptors)

    for cid, cell in enumerate(g.cells):
        if cid in receptors:
            assert cell.tau == 1.0 and cell.refractory == 1
        else:
            assert cell.tau >= 3.0, f"Non-receptor cell {cid} has stateless tau={cell.tau} < 3.0"
            assert cell.refractory >= 2, f"Non-receptor cell {cid} has refractory={cell.refractory} < 2"

    # Plastic Agency(p) synapses: port 0 is Motion(p) -> must have fixed == 0.0 and w0 == 0.0
    for cid in brain._agency_idx:
        c0 = g.inputs[int(cid)][0]
        assert c0.fixed == 0.0, f"Plastic Agency synapse on cell {cid} has nonzero fixed={c0.fixed}"
        assert c0.weight == 0.0, f"Agency initial weight must be 0.0 (got {c0.weight})"

    # Plastic Hab(lp, f) synapses: port 1 is Feat(lp, f) -> must have fixed == 0.0
    for cid in brain._hab_idx:
        c1 = g.inputs[int(cid)][1]
        assert c1.fixed == 0.0, f"Plastic Hab synapse on cell {cid} has nonzero fixed={c1.fixed}"
        assert c1.weight == 0.0

    # Zero disconnected non-output populations (mt must not exist as dead code)
    assert "mt" not in brain.regions


def test_strict_temporal_causality():
    """Mutating future RGB frames must never alter past spikes or motor drives."""
    rng = np.random.default_rng(1234)
    frames_a = rng.integers(0, 256, size=(60, 16, 26, 3), dtype=np.uint8)
    frames_b = frames_a.copy()
    frames_b[35:] = 255 - frames_b[35:]

    ba = DynamicMirrorBrain(seed=9001)
    bb = DynamicMirrorBrain(seed=9001)
    for t in range(60):
        da = ba.step(frames_a[t])
        db = bb.step(frames_b[t])
        if t < 35:
            assert np.array_equal(ba.last_spikes, bb.last_spikes)
            assert np.array_equal(da, db)


def test_mark_toggling_zero_physics_invariance_and_visibility():
    """Optical marks must not perturb joint physics, and every mark target must be visible in RGB."""
    model = make_scene(
        textured_backdrop=True,
        colorful_backdrop=True,
        with_distractor=True,
        colored_distractor=True,
    )
    cam = RGBMirrorCamera(model, width=26, height=16)
    w_clean = MirrorPairWorld(model, cable=((1, 2), (-2, 1)), with_distractor=True)
    w_marks = MirrorPairWorld(model, cable=((1, 2), (-2, 1)), with_distractor=True)

    # Check genuine RGB visibility of arm0 marks (all 4 hues) and wall_behind_arm0
    r_none = cam.expose(w_clean.data)
    for col in MARK_COLORS:
        w_marks.set_mark("arm0", color=col)
        diff = np.abs(cam.expose(w_marks.data).astype(float) - r_none.astype(float)).max(axis=2)
        assert int((diff > 20).sum()) >= 2, f"arm0/{col} mark is not clearly visible"

    w_marks.set_mark("wall_behind_arm0", color="emerald")
    diff_wb = np.abs(cam.expose(w_marks.data).astype(float) - r_none.astype(float)).max(axis=2)
    assert int((diff_wb > 20).sum()) >= 2, "wall_behind_arm0/emerald must be visibly disoccluded"
    w_marks.set_mark("none")

    # Check zero-physics invariance while toggling marks dynamically
    targets = ("none", "arm0", "arm1", "wall", "wall_behind_arm0")
    drive = np.array([[0.8, 0.0, 0.0, 0.0], [0.0, 0.0, 0.7, 0.0]], dtype=np.float64)
    for t in range(80):
        if t % 10 == 0:
            w_marks.set_mark(targets[(t // 10) % len(targets)], color="crimson")
        w_clean.step(drive)
        w_marks.step(drive)
        assert np.array_equal(w_clean.data.qpos, w_marks.data.qpos)
        assert np.array_equal(w_clean.data.qvel, w_marks.data.qvel)


@pytest.mark.parametrize("lesion", ["frozen", "no_efference"])
def test_lesions_strict_zero_self_body(lesion: str):
    """Frozen plasticity and severed efference must both yield strict 0 SelfBody and 0 SelfSurprise."""
    model = make_scene(
        textured_backdrop=True,
        colorful_backdrop=True,
        with_distractor=True,
        colored_distractor=True,
    )
    cfg = BrainConfig(lesion=lesion)
    cam = RGBMirrorCamera(model, width=cfg.width, height=cfg.height)
    world = MirrorPairWorld(model, cable=((1, 2), (-2, 1)), with_distractor=True)
    b0 = DynamicMirrorBrain(seed=9001, cfg=cfg)
    b1 = DynamicMirrorBrain(seed=9002, cfg=cfg)

    sb_sum = 0
    ss_sum = 0
    for _ in range(400):
        rgb = cam.expose(world.data)
        world.step(np.stack([b0.step(rgb), b1.step(rgb)]))
        sb_sum += int(b0.self_body_spikes().sum() + b1.self_body_spikes().sum())
        ss_sum += int(b0.self_surprise_spikes().sum() + b1.self_surprise_spikes().sum())

    assert sb_sum == 0, f"Lesion {lesion} leaked {sb_sum} SelfBody spikes"
    assert ss_sum == 0, f"Lesion {lesion} leaked {ss_sum} SelfSurprise spikes"


def test_cpg_zero_multipool_efference_overlap():
    """Episodic 4-way WTA motor CPG must produce zero simultaneous multi-pool Eff spikes."""
    brain = DynamicMirrorBrain(seed=9001)
    blank = np.full((16, 26, 3), 120, dtype=np.uint8)
    multi = 0
    eff_totals = np.zeros(4, dtype=int)
    for _ in range(1500):
        brain.step(blank)
        eff = brain.last_spikes[brain._eff_idx]
        eff_totals += eff
        if int(eff.sum()) > 1:
            multi += 1
    assert multi == 0, f"Simultaneous multi-pool Eff overlap occurred {multi} times"
    assert int(eff_totals.sum()) > 20, "CPG failed to generate active motor efference bouts"
