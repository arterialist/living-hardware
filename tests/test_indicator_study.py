"""Exercise the analysis path on excluded physical lives and deliberately broken tapes."""
from dataclasses import asdict, replace
import zipfile

import numpy as np
import pytest

from scripts.indicator_record import (
    ANCHORS, CASES, DRIVE, GAP, SEEDS, WIRES, canonical, compare, digest, life, load, plan, schedule, store,
)
from scripts.indicator_audit import audit_life
from scripts.indicator_branches import audit_unchanged, electrodes, panel
from scripts.indicator_metrics import (
    autonomous, counts, coupled, decisions, direction, observers, passive_checks, pick, score,
    target_maps, test_panel as assess,
)
from scripts.indicator_study import config, freeze, record, verify_graph
from scripts.indicator_score import archive, receipt
from src.indicator_body import muscle


@pytest.fixture(scope="module")
def short():
    cfg = plan(942, 1)
    tape, states = life(cfg, "intact", until=70, save_anchors=ANCHORS[:1])
    return cfg, tape, states[64]


@pytest.fixture(scope="module")
def grid(short):
    cfg, tape, state = short
    return panel(cfg, tape, 64, state)


def test_ordering_and_signed_anatomy():
    for role in range(6):
        count = 8 if role == 0 else 24
        for j in (0, count):
            assert len({schedule(role, k) for k in range(j, j+count)}) == count
    cfg = plan(931, 4)
    assert cfg.seed not in SEEDS
    for j in range(8):
        c = replace(cfg, cable=schedule(0, j))
        truth = target_maps(c, c.wire)
        np.testing.assert_array_equal(truth.sum(-2), np.ones((3, 4)))
        for i, axis in enumerate(direction(c)):
            command = muscle(DRIVE[i], c.cable)
            assert command[axis//2]*(-1 if axis % 2 == 0 else 1) > 0
            assert not command[1-axis//2]
            assert truth[0, i, axis]
            k = c.keys.index(axis)
            assert truth[1, axis, k] and truth[2, k, c.dials.index(c.wire[axis])]


def test_commitment_score_and_ties():
    assert score(2, -1) == 0
    assert score(-1, 1) == 0
    assert score(1, 1) == 3
    assert score(3, 1) == -1
    assert pick(np.array([False, True, False, True])) == 3
    assert pick(np.zeros(4, dtype=bool)) == 4
    for key in range(4):
        targets = np.asarray(WIRES)[:, key]
        for intention in range(4):
            assert counts(targets, intention) == [24, 6, 18, 0]
    assert counts(np.array([-1, -1, 1]), 1) == [3, 1, 0, 3]


def test_aim_and_realized_effect_changes_are_distinct():
    transitions = coupled(np.array([0, 1, -1, 1, -1, 0, 3]), np.array([1, 1, 1, -1, -1, 2, 0]),
                          np.zeros(7), np.array([1, 1, 1, 1, 1, 1, 0]))
    assert transitions == dict(choice=6, joint=2, realized=1, lost=1, gained=1, neither=1, stable=1)


def test_codec_and_broken_free(tmp_path, short):
    cfg, tape, state = short
    h = audit_life(cfg, "intact", tape)
    np.testing.assert_array_equal(h["m"][64], state[-1])
    v = tmp_path/"free.npz"
    assert store(v, tape, False) == digest(v) == store(v, tape, True)
    compare(load(v), tape, "decode")
    with pytest.raises(FileExistsError):
        store(v, tape, False)
    for field in ("free_raster", "free_weights", "free_mod", "free_ready", "free_witnesses"):
        x = tape[field].copy()
        x.flat[0] += 1
        with pytest.raises(ValueError):
            audit_life(cfg, "intact", {**tape, field: x})
    for field in range(12):
        x = tape["free_witnesses"].copy()
        x[31, 1, 5, field] += 1e-8
        with pytest.raises(ValueError, match="witness"):
            audit_life(cfg, "intact", {**tape, "free_witnesses": x})
    z = tape["arm_counts"].copy()
    z[0, 0, 6] = 210
    with pytest.raises(ValueError):
        audit_life(cfg, "intact", {**tape, "arm_counts": z})
    z = tape["arm_physics"].copy()
    z[-1, 0] ^= 2
    with pytest.raises(ValueError):
        audit_unchanged(cfg, {**tape, "arm_physics": z}, 64, state)
    a = state[0]
    x = electrodes(cfg, tape["arm_counts"][0])
    np.testing.assert_array_equal(x, a.encode(tape["arm_counts"][0]*np.array(
        [2*np.pi/4096]*6+[1e-5]*4+[2*np.pi/4096]*4+[.01])))
    # A duplicate ZIP member can defeat a name set alone.
    with zipfile.ZipFile(v, "a") as blob, pytest.warns(UserWarning):
        blob.writestr("free_raster.npy", blob.read("free_raster.npy"))
    with pytest.raises(ValueError):
        load(v)
    with pytest.raises(ValueError):
        store(v, tape, True)


def test_cannot_verify_by_copying_or_mislinking(tmp_path):
    cfg = plan(942, 3)
    first = tmp_path/"record.json"
    other = tmp_path/"verify.json"
    stats = dict(wall=4., cpu=3., peak=8, peak_units="KiB", platform="linux", jobs={"t": 1.})
    rec = dict(plan=asdict(cfg), files={"t": "v"}, freeze="a",
               operation="record", parent=None, resources=stats)
    args = cfg, rec["freeze"], rec["files"]
    first.write_text(canonical(rec))
    linked = receipt(first, "record", None, *args)
    other.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="unlinked"):
        receipt(other, "verify", linked, *args)
    verify = dict(rec, operation="verify", parent=linked)
    other.write_text(canonical(verify))
    assert receipt(other, "verify", linked, *args) != linked
    for change in (dict(parent="x"), dict(resources=dict(stats, jobs={})),
                   dict(resources=dict(stats, cpu=0)), dict(files={"t": "not v"})):
        other.write_text(canonical({**verify, **change}))
        with pytest.raises(ValueError):
            receipt(other, "verify", linked, *args)


def test_empty_sensors_and_tampered_assignments(tmp_path):
    root = tmp_path/"pilot"
    freeze(root, True)
    cfg = plan(931, 3)
    manifest = config(root, True)
    verify_graph(root, manifest, cfg, "intact")
    with pytest.raises(ValueError):
        config(root, False)
    with pytest.raises(ValueError):
        record(root, replace(cfg, keys=cfg.keys[::-1]), True, False)
    with pytest.raises(ValueError):
        archive(root, True)
    with pytest.raises(FileExistsError):
        freeze(root, True)
    changed = dict(manifest)
    changed["graphs"] = {**manifest["graphs"], "931-intact.json.z": "0"*64}
    with pytest.raises(ValueError):
        verify_graph(root, changed, cfg, "intact")
    life_zero, _ = life(cfg, "zero")
    assert autonomous(cfg, "zero", life_zero)[0]["late"]["hits"] == 0
    life_zero["arm_tap"][42, 1] = 1
    with pytest.raises(ValueError):
        autonomous(cfg, "zero", life_zero)


@pytest.mark.parametrize("case", CASES)
def test_every_architecture_equation(case):
    cfg = plan(891, 2)
    tape, _ = life(cfg, case, until=12)
    audit_life(cfg, case, tape)


def test_physical_panel_complete(short, grid):
    cfg, tape, _ = short
    h = audit_life(cfg, "intact", tape)
    result = assess(cfg, tape, h, 64, grid)
    assert result["cert_count"] == 480 and result["neutral"]
    assert result["marks"]["new_aim"][0] in (0, 24)
    assert result["marks"]["recent"][0] == 18
    assert result["marks"]["paired"] == result["marks"]["displayed"]
    assert len(result["recommitted"]) == 8
    command, goal = decisions(cfg, tape["free_raster"][64])
    choices, _ = decisions(cfg, grid["gap_raster"])
    for j, row in enumerate(result["disconnected"]):
        expected = np.bincount(choices[j, :, :-1].ravel(), minlength=5)
        expected[command] += 24
        assert row["commands"] == expected.tolist()
        assert row["released"] == [0, 0, 96*j]
        assert row["attempted"][0] == 720-expected[-1]
    other = observers(cfg, tape["free_raster"], 64, grid["gap_raster"], goal)
    assert (other["orient"][0] == 4).all()
    assert not np.ptp(other["direct"])
    # Emptying the gap history must also remove the last tapped key from
    # the orienting comparison. No schedule or wire can substitute for it.
    empty = observers(cfg, tape["free_raster"], 64, np.zeros_like(grid["gap_raster"]), goal)
    assert (empty["orient"] == 4).all()


def test_forbidden_passive_information(short, grid):
    cfg, tape, _ = short
    h = audit_life(cfg, "intact", tape)
    passive_checks(cfg, 64, grid)
    for field, pos in (("off_counts", (0, 1, 10, 1, 12)),
                       ("off_counts", (3, 0, GAP-5, 0, 11)),
                       ("off_counts", (2, 4, 10, 0, 14)),
                       ("off_torque", (1, 4, 10, 0)), ("off_tap", (1, 4, 10, 0)),
                       ("off_counts", (3, 4, GAP-1, 0, 8))):
        x = grid[field].copy()
        x[pos] += 1
        with pytest.raises(ValueError):
            passive_checks(cfg, 64, {**grid, field: x})
    for where, val in ((2, -1.), (4, 5.), (1, np.nan)):
        z = grid["off_stats"].copy()
        z[1, 2, 7, where] = val
        with pytest.raises(ValueError, match="gap bounds"):
            passive_checks(cfg, 64, {**grid, "off_stats": z})
    for field in ("duplicates", "initial", "live", "acute_raster", "control_mod"):
        broken = grid[field].copy()
        broken.flat[1] += 1
        with pytest.raises(ValueError):
            assess(cfg, tape, h, 64, {**grid, field: broken})
