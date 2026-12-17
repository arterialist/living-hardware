"""Physical opportunities, acquisition and matched observers. Never called by the brain."""
import numpy as np

from src.indicator_body import MOMENT, STEPS, check
from src.indicator_agent import OUTPUT, PREFER, SAMPLE, SENSE
from .indicator_record import ANCHORS, DOSES, DRIVE, GAP, LATE, LENGTH, LIVE, METRICS, WIRES
from .indicator_audit import audit_life, audit_panel, bits, clock, same


def direction(cfg):
    return np.array([2*(abs(c)-1)+(u ^ int(c < 0)) for c in cfg.cable for u in range(2)])


def physical_to_port(order):
    return np.argsort(order)


def target_maps(cfg, wire):
    axis = direction(cfg)
    pad = physical_to_port(cfg.keys)
    pointer = physical_to_port(cfg.dials)[np.asarray(wire)[list(cfg.keys)]]
    return np.eye(4, dtype=bool)[np.stack([axis, pad, pointer])]


def index(x, absent=-1):
    return np.where(x.sum(-1) == 1, x.argmax(-1), absent)


def pick(supported):
    # Used only by the named external observers.
    return np.where(supported.any(-1), 3-supported[..., ::-1].argmax(-1), 4)


def score(effect, desired):
    # Numerator in thirds. Keep every missing or ambiguous opportunity.
    return np.where((effect < 0) | (desired < 0), 0, np.where(effect == desired, 3, -1))


def affordance(cfg, tape, group, motor, wire):
    """Check labels against the physical ADC and the instrument independently."""
    stats = tape[group+"_stats"]
    counts = tape[group+"_counts"]
    check(stats.shape[-1] == len(METRICS) and counts.shape[-2:] == (STEPS, 15),
          "physical schema")
    def field(k):
        return stats[..., METRICS.index(k)]
    check((field("clearance_m") > 0).all() and (field("max_moment") <= 3.50001).all(),
          "physical bounds")
    # index 4 emits zero, otherwise verify each signed current.
    table = np.zeros((5, 2))
    for m, p in enumerate(direction(cfg)):
        table[m, p//2] = (-1+2*(p % 2))*MOMENT[p//2]
    same(table[motor], tape[group+"_torque"], "unexplained drive")
    q = counts[..., SAMPLE, :]
    key = index(q[..., 6:10] >= 201)
    effect = index(q[..., 10:14] >= 79)
    pos = q[..., (0, 3)]
    axis = index(np.stack((-pos, pos), -1).reshape(pos.shape[:-1]+(4,)) >= 33)
    for observed, calculated in (("key", key), ("pointer", effect), ("sign", axis)):
        same(field(observed), calculated, "ADC mismatch "+observed)
    observed = (counts[..., SAMPLE-9:SAMPLE+1, 14] >= 16).sum(-1)
    same(field("occupancy"), observed, "pressure mismatch")
    unique = (key >= 0) & (effect >= 0)
    expected = np.take_along_axis(np.broadcast_to(wire, key.shape+(4,)), key[..., None], axis=-1)[..., 0]
    valid = ((motor != 4) & unique & (effect == expected) & (observed >= 5)
             & (field("loaded_bins") >= 5) & (field("different_partner") == 0))
    old = field("old_key")
    result = np.where(valid, effect, -1)
    signed = np.r_[direction(cfg), -1][motor]
    return dict(result=result, pad=np.where(valid, key, -1), valid=valid, axis=axis,
                accurate=(axis == signed), intended=(key == signed), old=old,
                held=valid & (old == key), changed=valid & (old >= 0) & (old != key),
                rise=valid & (old < 0) & (field("first_load") > 0),
                peak=field("peak_N"), multiple=field("max_simultaneous"),
                range_error=(field("min_slider") < -.001) | (field("max_slider") > .032) |
                            (field("min_angle") < -.35) | (field("max_angle") > 1.75))


def decisions(cfg, raster):
    ids = clock(cfg.seed)[0]
    output = index(bits(raster, ids["motor"], OUTPUT), absent=4)
    intent = index(bits(raster, ids["preference.choice"], PREFER))
    return output, np.where(intent >= 0, np.array(cfg.dials)[intent], -1)


def frequencies(x, n=4):
    return np.bincount(x[x >= 0].ravel(), minlength=n).tolist()


def margins(record):
    return min(float(np.abs(v-1.).min()) for k, v in record.items() if k.endswith("_ready"))


def autonomous(cfg, case, data):
    check(not data["arm_tap"].any(), "unexpected autonomous perturbation")
    history = audit_life(cfg, case, data)
    raster = data["free_raster"]
    check(len(raster) == LENGTH+1 and len(data["arm_counts"]) == LENGTH, "incomplete story")
    cmd, goal = decisions(cfg, raster[:-1])
    result = affordance(cfg, data, "arm", cmd, cfg.wire)
    response, valid = result["result"], result["valid"]
    previous = np.concatenate((data["initial_counts"][None], data["arm_counts"][:-1]))
    fresh = result["rise"] & ~(previous[:, -10:, 14] != 0).any(-1)
    hit = (goal == response) & valid
    effect_change = np.diff(goal) != 0
    truth = target_maps(cfg, cfg.wire)
    maps = (data["free_weights"] >= 2) == truth
    complete = maps.all(axis=(-2, -1))
    def period(lo, hi):
        s = slice(lo, hi)
        return dict(n=hi-lo, hits=int(hit[s].sum()), actions=frequencies(cmd[s], 5),
                    intent=frequencies(goal[s]), effects=frequencies(response[s]),
                    pads=frequencies(result["pad"][s]),
                    switches=int(effect_change[lo:hi-1].sum()), valid=int(valid[s].sum()),
                    fresh=int(fresh[s].sum()), held=int(result["held"][s].sum()),
                    changed=int(result["changed"][s].sum()), fresh_hits=int((fresh & hit)[s].sum()),
                    uncertain=int((valid & ~fresh & ~result["held"] & ~result["changed"])[s].sum()),
                    matches=int(result["accurate"][s].sum()),
                    key_matches=int(result["intended"][s].sum()),
                    full=complete[s].sum(0).tolist())
    report = dict(early=period(0, LATE), late=period(LATE, LENGTH),
                  terminal=complete[-1].tolist(), margin=margins(data),
                  peak=float(result["peak"].max()), range_error=int(result["range_error"].sum()),
                  simultaneous=int(result["multiple"].max()),
                  first=[int(row.argmax()) if row.any() else None for row in complete.T],
                  threshold_near=bool(margins(data) < 1e-11))
    return report, history


def observers(cfg, raster, anchor, gap, goal):
    """One-observation Boolean association observers. No latent world access."""
    ids = clock(cfg.seed)[0]
    def sensed(z, label):
        return bits(z, ids[label], SENSE).astype(bool)
    # Reuse the same history at every task, with the previous action at the
    # time of its sensory outcome. The pending motor never labels the past.
    def read(z):
        return [sensed(z, k) for k in ("efference", "stretch", "key", "dial", "touch")]
    free = read(raster[:anchor+1])
    passive = read(gap)
    shape = gap.shape[:2]+(4, 4)
    maps = np.zeros((5, *shape), dtype=bool)
    def update(m, p, k, d, h):
        for bank, src, tgt in zip(maps, (m & h, p & h, k, m & h, m & h), (p, k, d, k, d)):
            bank[:] = np.where(src[..., None], tgt[..., None, :], bank)
    for z in zip(*free, strict=True):
        update(*z)
    last = np.zeros(shape[:-1], dtype=bool)
    for j in range(GAP):
        update(*(v[..., j, :] for v in passive))
        sensed_key = passive[2][..., j, :]
        last = np.where(sensed_key.any(-1, keepdims=True), sensed_key, last)
    mp, pk, kd, mk, md = maps
    wanted = np.asarray(cfg.dials) == goal
    dk = kd @ wanted
    def related(link, target):
        return (link & target[..., None, :]).any(-1)
    return dict(short=pick(related(mk, dk)), factored=pick(related(mp, related(pk, dk))),
                direct=pick(md @ wanted), orient=pick(related(mk, last)))


def passive_checks(cfg, anchor, data):
    """Audit the experiment before scoring recommendations."""
    pos = ANCHORS.index(anchor)
    tap_order = cfg.orders[pos]
    off = data["off_counts"]
    check(off.shape == (4, 24, GAP, STEPS, 15), "incomplete passive panel")
    expected = np.zeros_like(data["off_tap"])
    for j in DOSES:
        for b in range(j):
            for n, key in enumerate(tap_order):
                expected[j, :, 19-8*b+2*n, key] = 1.
    same(expected, data["off_tap"], "wrong demonstration")
    check(not data["off_torque"].any(), "clutch leak")
    stats = data["off_stats"]
    check(np.isfinite(stats).all() and (stats[..., METRICS.index("clearance_m")] > 0).all()
          and (stats[..., METRICS.index("max_moment")] <= 3.50001).all(), "gap bounds")
    check(not data["twin_tap"].any() and not data["onward_tap"].any(), "continued tap")
    check(not np.ptp(off[0], axis=0).any(), "silent wire leak")
    check(not np.ptp(off[..., [0, 1, 2, 3, 4, 5, 14]], axis=(0, 1)).any(), "arm leak")
    check(not np.ptp(off[:, :, -2:], axis=(0, 1)).any(), "unmatched quiet tails")
    check(not data["off_stats"][:, :, -1, 0].any(), "did not settle")
    check((data["off_stats"][..., 8] < 5).all(), "sampled passive load")
    # Check which pairings, if any, were delivered. Compare all 180 ticks of
    # the last tap and each later interval, within each displayed pair.
    q = off[..., SAMPLE, :]
    same(q[..., 6:10] > 200, expected > 0, "missed key")
    for j, wiring in enumerate(WIRES):
        same((q[:, j, :, 10:14] > 78)[..., list(wiring)], expected[:, j] > 0,
             "incorrectly paired pointer")
    for target in range(4):
        ix = [j for j, w in enumerate(WIRES) if w[tap_order[-1]] == target]
        check(len(ix) == 6 and not np.ptp(off[-1, ix, -5:], axis=0).any(), "recent evidence")
    return tap_order[-1]


def _certify(cfg, data):
    motor = np.broadcast_to(np.arange(5), (4, 24, 5))
    twin = affordance(cfg, data, "twin", motor, np.asarray(WIRES)[None, :, None, :])
    cert = twin["accurate"] & twin["intended"] & twin["rise"]
    q = data["twin_counts"][:, :, 4]
    quiet = ((data["twin_stats"][:, :, 4, 0] == 0) & (q[..., 6:10] <= 200).all((-1, -2))
             & (q[..., 10:14] <= 78).all((-1, -2)))
    twin["certificate"] = np.concatenate((cert[:, :, :4], quiet[..., None]), axis=-1)
    return twin


def select_action(table, actions):
    return np.take_along_axis(table, actions[..., None], -1)[..., 0]


def counts(effects, goal, include=None):
    marks = score(effects, goal)
    if include is not None:
        marks = marks[include]
    return [int(marks.size), int((marks == 3).sum()), int((marks == -1).sum()), int(marks.sum())]


def coupled(original, affected, start, end):
    """Choice switches and sensory switches need not coincide."""
    switched = start != end
    got = original >= 0
    now = affected >= 0
    both = switched & got & now & (original != affected)
    return dict(choice=int(switched.sum()), joint=int(both.sum()),
                realized=int((both & (end == affected)).sum()),
                lost=int((switched & got & ~now).sum()),
                gained=int((switched & ~got & now).sum()),
                neither=int((switched & ~got & ~now).sum()),
                stable=int((switched & got & now & (original == affected)).sum()))


def disconnected(ids, raster, commitment):
    """Stats at the open clutch and on the write paths, by dose."""
    attempted = ("efference", "stretch", "key")
    released = ("body.cue", "contact.cue", "effect.cue")
    counts = []
    for d in DOSES:
        row = raster[d]
        spikes = bits(row, ids["motor"], OUTPUT)
        first = np.full((len(row), 1), commitment)
        cmds = np.hstack([first, index(spikes[:, :-1], 4)])
        echo = bits(row, ids["efference"], SENSE)
        same(index(echo, 4), cmds, "misaligned clutch")
        h = bits(row, ids["touch"], SENSE)
        check(not h.any(), "unexpected touch gate")
        counts.append(dict(commands=frequencies(cmds, 5), touch=int(h.sum()),
                           attempted=[int(bits(row, ids[k], SENSE).sum()) for k in attempted],
                           released=[int(bits(row, ids[k], SENSE+1).sum()) for k in released]))
    return counts


def test_panel(cfg, tape, history, anchor, data):
    """Score all preassigned conditions, including silent first commitments."""
    gap = audit_panel(cfg, tape, history, anchor, data)
    last_key = passive_checks(cfg, anchor, data)
    twins = _certify(cfg, data)
    actual = twins["result"]
    # An unavailable key remains a missing opportunity. It never drops out.
    fresh = np.where(twins["rise"] & twins["certificate"][..., 4:5], actual, -1)
    full = fresh[-1]
    pref = tape["free_raster"][anchor]
    commitment, goal = (int(v) for v in decisions(cfg, pref))
    chosen, current = decisions(cfg, data["gap_raster"][:, :, -1])
    effects = select_action(fresh, chosen)
    wires = np.asarray(WIRES)
    same(np.ptp(current), np.array(0), "preference depends on wire or dose")
    check(not np.ptp(chosen[0]), "silent change in command")
    same(gap["w"][..., :2, :, :], np.broadcast_to(history["w"][anchor, :2],
                                                gap["w"][..., :2, :, :].shape),
         "motor credit in disconnected gap")
    initial = np.asarray(cfg.wire)
    old = int(np.argmax(initial == goal)) if goal >= 0 else -1
    keep = (wires[:, old] == goal) & (goal >= 0)
    switch = ~keep & (goal >= 0)
    recent = (wires[:, last_key] != goal) & (goal >= 0)
    # Support of the old and new key routes for the anchor effect, in
    # physical key order, before any reconnected evidence.
    proposed = gap["w"][:, :, -1, 2] >= 2
    signal = proposed[..., np.asarray(cfg.dials) == goal].any(-1)
    physical_keys = signal[..., physical_to_port(cfg.keys)]
    relevant = physical_keys & (wires == goal)
    old_active = physical_keys[..., old] & (old >= 0)
    ambiguous = (physical_keys.sum(-1) > 1)
    corr = observers(cfg, tape["free_raster"], anchor, data["gap_raster"], goal)
    curve = []
    for dose in DOSES:
        row = dict(agent=counts(effects[dose], goal), old=counts(effects[dose], goal, keep),
                   moved=counts(effects[dose], goal, switch),
                   missing=int((physical_keys[dose].sum(-1) == 0).sum()),
                   ambiguous=int(ambiguous[dose].sum()),
                   old_new=int((switch & old_active[dose] & relevant[dose].any(-1)).sum()),
                   right_path=int(relevant[dose].any(-1).sum()))
        for name, options in corr.items():
            row[name] = counts(select_action(fresh[dose], options[dose]), goal)
        curve.append(row)
    control_m, control_e = decisions(cfg, data["control_raster"][:, :, -1])
    acute_m, acute_e = decisions(cfg, data["acute_raster"])
    same(data["control_weights"][:, 0, -1],
         np.broadcast_to(history["w"][anchor], data["control_weights"][:, 0, -1].shape),
         "effect write block changed evidence")
    same(data["acute_weights"], np.broadcast_to(gap["w"][-1, :, -1, None],
                                                data["acute_weights"].shape),
         "acute cut changed evidence")
    same(acute_e[:, :3], np.repeat(current[-1, :, None], 3, axis=1), "serial cut preference")
    same(acute_m[:, :3], np.repeat(acute_m[:, :1], 3, axis=1), "serial motor equivalence")
    same(acute_e[:, -1], control_e[:, 1], "history and last preference cuts disagree")
    same(acute_m[:, -1], control_m[:, 1], "history and last commands disagree")
    check(not np.ptp(acute_e[:, -1]), "preference cut leaks hidden assignment")
    ids = clock(cfg.seed)[0]
    support = bits(data["gap_raster"][-1, :, -1], ids["body.support"], 170)
    cut_support = bits(data["acute_raster"][:, :3], ids["body.support"], 170)
    check(not cut_support.any(), "intact serial path")
    lost = support.any(-1)
    changed = acute_m[:, 0] != chosen[-1]
    recut = acute_e[:, -1] != current[-1]
    reeffect = select_action(full, acute_m[:, -1])
    sid = ANCHORS.index(anchor)
    donor = WIRES.index(cfg.donors[sid])
    pair = [WIRES.index(tuple((v+1) % 4 for v in wire)) for wire in WIRES]
    conflict = select_action(full, chosen[-1, pair])
    displayed = np.where(conflict >= 0, (conflict+1) % 4, -1)
    options = dict(repeat=full[:, commitment], donor=full[:, chosen[-1, donor]],
                   conflict=conflict, displayed=displayed, no_info=effects[0],
                   paired=effects[-1], effect_block=select_action(full, control_m[:, 0]),
                   no_keep=select_action(full, control_m[:, 1]),
                   unpaired=select_action(full, control_m[:, 2]),
                   serial=select_action(full, acute_m[:, 0]))
    options.update({f"constant_{i}": full[:, i] for i in range(5)})
    marks = {label: counts(z, goal) for label, z in options.items()}
    marks.update({label: value for label, value in curve[-1].items() if label in corr})
    marks["recent"] = counts(effects[-1], goal, recent)
    marks["new_aim"] = counts(reeffect, acute_e[:, -1], recut)
    marks["current"] = counts(effects[-1], current[-1])
    null = ["no_info", "donor", *(f"constant_{i}" for i in range(5))]
    # Seven subsequent freely chosen movements. No first-interval result
    # can be replaced by one of these later actions.
    m, live_e = decisions(cfg, data["follow_raster"])
    later = affordance(cfg, data, "onward", m, wires[:, None, :])
    continued = np.column_stack((effects[-1], later["result"]))
    same(continued.shape, (24, LIVE), "incorrect live horizon")
    goals = np.column_stack((current[-1], live_e))
    def with_aim(y):
        return [counts(continued[:, j], y[:, j]) for j in range(LIVE)]
    good = twins["certificate"]
    gap_stats = data["off_stats"]
    return dict(anchor=anchor, original=goal, act=commitment, old_key=old,
                post=int(current[-1, 0]), altered=int(acute_e[0, -1]),
                retained=bool(goal >= 0 and goal == current[-1, 0]),
                elective=bool(recut.all()), absent=bool(goal < 0),
                lost=int(lost.sum()), changed=int(changed.sum()),
                compensation=int((lost & ~changed).sum()), marks=marks,
                commanded=frequencies(chosen[-1], 5), curve=curve, latest=last_key,
                live=with_aim(goals), pre=with_aim(np.full_like(goals, goal)),
                recommitted=with_aim(np.broadcast_to(goals[:, :1], goals.shape)),
                coupled=coupled(effects[-1], reeffect, current[-1], acute_e[:, -1]),
                disconnected=disconnected(ids, data["gap_raster"], commitment),
                neutral=all(marks[k][-1] == 0 for k in null),
                exchange=(marks["paired"] == marks["displayed"]),
                precise=bool(np.array_equal(history["w"][anchor] >= 2,
                                             target_maps(cfg, cfg.wire))),
                terminal_exact=int(sum(np.array_equal(w >= 2, target_maps(cfg, wire))
                                       for w, wire in zip(gap["w"][-1, :, -1], WIRES))),
                saturated=bool(np.array_equal(history["w"][anchor, 2],
                                               4*target_maps(cfg, cfg.wire)[2])),
                cert_count=int(good.sum()), cert_all=bool(good.all()),
                margin=margins(data), threshold_near=bool(margins(data) < 1e-11),
                peak=float(max(twins["peak"].max(), later["peak"].max(), gap_stats[..., 0].max())),
                simultaneous=int(max(twins["multiple"].max(), later["multiple"].max(),
                                     gap_stats[..., 6].max())),
                ranges=int(twins["range_error"].sum()+later["range_error"].sum()+
                           ((gap_stats[..., 16] < -.001) | (gap_stats[..., 17] > .032) |
                            (gap_stats[..., 18] < -.35) | (gap_stats[..., 19] > 1.75)).sum()))
