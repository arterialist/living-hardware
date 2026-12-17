"""Physical and electrode interventions in isolated, time-aligned copies."""
import numpy as np

from src.indicator_body import SENSOR, STEPS, check
from src.indicator_agent import RECEPTORS, SCALE
from .indicator_record import (
    ANCHORS, DOSES, DRIVE, DUPLICATE, FULL, GAP, HELD_OUT, LAST, LIVE, WIRES,
    compare, drive, equal, fingerprint, join, observe, physical, ports, raw_step, stack,
)


def stimulus(slot, dose, order):
    """Open-loop, counterbalanced perturbations of physical sliders only."""
    tap = np.zeros(4)
    if 27-8*dose <= slot < 27 and slot % 2 == 1:
        tap[order[((slot-3) % 8)//2]] = 1.
    return tap


def electrodes(cfg, counts):
    """Reconstruct the previously recorded input currents for gap replay only."""
    a = np.zeros((*counts.shape[:-1], RECEPTORS), np.float32)
    a[..., :4:2] = -counts[..., [0, 3]]
    a[..., 1:4:2] = counts[..., [0, 3]]
    a[..., 4:8] = counts[..., np.asarray(cfg.keys)+6]
    a[..., 8:12] = counts[..., np.asarray(cfg.dials)+10]
    a[..., 12] = counts[..., 14]
    np.maximum(a, 0., out=a)
    a *= SCALE
    return a


def audit_unchanged(cfg, tape, anchor, state):
    """Check every step to the end of the original life before intervention."""
    a, b, motor = state
    a, b = a.branch(), b.branch()
    ids = ports(a.anatomy)
    h = []
    for t in range(anchor, len(tape["arm_stats"])):
        event = b.advance(motor, cable=cfg.cable, wire=cfg.wire)
        actual = physical(b, event)
        motor, next_record = raw_step(a, event.samples[:, SENSOR], ids)
        for prefix, row, j in (("arm", actual, t), ("free", next_record, t+1)):
            for key, value in row.items():
                equal(value, tape[prefix+"_"+key][j], "unchanged continuation "+key)
        h.append(fingerprint(actual["physics"], next_record["neural"]))
    return fingerprint(np.stack(h))


def replay(root, ids, current, case=None):
    """Deliver the exact electrode tape on a new copy including pending axons."""
    a = root.branch(*(() if case in (None, "unpaired") else (case,)))
    if case == "unpaired":
        check(not current[-1, :, 8:12].any(), "censoring in unpaired control")
        orig = current
        current = orig.copy()
        current[1:, :, 8:12] = orig[:-1, :, 8:12]
        current[0, :, 8:12] = 0.
        equal(current.sum((0, 1), dtype=np.float64), orig.sum((0, 1), dtype=np.float64),
              "unpaired total")
        equal(current[-2:], orig[-2:], "unpaired tail")
    rows = []
    for x in current:
        cmd, z = a.deliver(x, trace=ids)
        rows.append(observe(a.anatomy, cmd, z, x))
    return stack(rows)


def probe(cfg, body, wire, a, m, ids, extra):
    """Execute the first opportunity. No feedback can select or revise m."""
    live = body.branch()
    result = live.advance(m, cable=cfg.cable, wire=wire)
    first = physical(live, result)
    records, outcomes = [], [first]
    for _ in range(extra):
        command, note = raw_step(a, result.samples[:, SENSOR], ids)
        records.append(note)
        result = live.advance(command, cable=cfg.cable, wire=wire)
        outcomes.append(physical(live, result))

    # Offline measurements on fresh, otherwise identical copies of the
    # pre-opportunity physical state. They do not reach the live branch.
    actions = []
    for stimulus in DRIVE:
        twin = body.branch()
        trial = twin.advance(stimulus, cable=cfg.cable, wire=wire)
        actions.append(physical(twin, trial))
    compare(first, actions[drive(m)], "first opportunity replay")
    extras = {}
    if extra:
        extras = join(follow=stack(records), onward=stack(outcomes[1:]))
    return stack(actions), extras, first["physics"]


def demonstration(cfg, state, order, dose, wire):
    """No kinematic or sensor intervention other than the specified experiment."""
    root, old, cmd = state
    a, b = root.branch(), old.branch()
    ids = ports(a.anatomy)
    brains, world = [], []
    for slot in range(GAP):
        wiring = cfg.wire if slot < 3 else wire
        trial = b.advance(cmd, cable=cfg.cable, wire=wiring, connected=False,
                          tap=stimulus(slot, dose, order))
        world.append(physical(b, trial))
        if slot == GAP-1 and dose == 3:
            before = a.branch()
        cmd, note = raw_step(a, trial.samples[:, SENSOR], ids)
        brains.append(note)
    check(a.engine.tick == root.engine.tick+GAP*STEPS, "gap length")
    brain_tape, body_tape = stack(brains), stack(world)
    twins, extra, first = probe(cfg, b, wire, a, cmd, ids, LIVE-1 if dose == 3 else 0)
    common = join(gap=brain_tape, off=body_tape, twin=twins)
    common["live"] = first
    if dose != 3:
        return common, {}
    x = electrodes(cfg, body_tape["counts"])
    # Exclude observed hidden state from all replay calls.
    same = replay(root, ids, x)
    compare(same, brain_tape, "electrodes do not reconstruct actual exposure")
    altered = []
    for case in LAST:
        cut = before.branch(case)
        m, z = cut.deliver(x[-1], trace=ids)
        altered.append(observe(cut.anatomy, m, z, x[-1]))
    extra.update(join(acute=stack(altered)))
    condition = stack([replay(root, ids, x, case) for case in FULL])
    extra.update(join(control=condition))
    return common, extra


def repeat(cfg, root, panel, donor):
    """Keep an exact-digest witness for controls with identical trajectories."""
    ids = ports(root.anatomy)
    inputs = electrodes(cfg, panel["off_counts"])
    out = []
    for u, wire in enumerate(WIRES):
        conflict = WIRES.index(tuple((v+1) % 4 for v in wire))
        donors = {"conflict": conflict, "donor": WIRES.index(donor)}
        proofs = []
        for label in DUPLICATE:
            j = donors.get(label, u)
            actual = {k[4:]: v[j] for k, v in panel.items() if k.startswith("gap_")}
            if label == "exact":
                # The full equality, including the neural digest and every
                # raster bit, was required before the lesions in demonstration.
                capture = actual
            else:
                capture = replay(root, ids, inputs[j], label if label in HELD_OUT else None)
                compare(capture, actual, "inequivalent passive replay "+label)
            proofs.append(capture["neural"])
        out.append(np.stack(proofs))
    return np.stack(out)


def panel(cfg, tape, anchor, state):
    """Each experiment starts from the one untouched state, never a preceding fork."""
    index = ANCHORS.index(anchor)
    order = cfg.orders[index]
    prefix = audit_unchanged(cfg, tape, anchor, state)
    data, attached = [], []
    for dose in DOSES:
        batch = []
        for wire in WIRES:
            common, extra = demonstration(cfg, state, order, dose, wire)
            batch.append(common)
            if dose == 3:
                attached.append(extra)
        data.append(stack(batch))
    result = stack(data)
    result.update(stack(attached))
    result["initial"] = prefix
    result["duplicates"] = repeat(cfg, state[0], data[-1], cfg.donors[index])
    return result
