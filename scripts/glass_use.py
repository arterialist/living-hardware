"""After the intact life only. Acute neural copies, ordinary movements and optical effect."""
import numpy as np

from scripts.glass_effect import Point, panel
from scripts.glass_plan import HORIZON, PULSE, RATE, late
from src.indicator_body import check
from src.initiative_audit import bursts, equal, onset
from src.visual_audit import _spikes

CUTS = ("frame", "brain", "body", "sham_tick", "sham", "cut_tick", "cut",
        "proposals", "dropped", "ready", "future_proposals")
ABSENT = -1
WAIT = 4


def afferents(frames, low, high):
    which = np.arange(low, high)//RATE
    x = np.empty((len(which), frames[0].size+1), np.float32)
    x[:, :-1] = frames[which].reshape(len(x), -1)
    x[:, -1] = 0.
    if low == 0 and len(x):
        x[0, -1] = 1.
    return x


def arrive(brain, z, j, stop):
    while brain.tick < stop:
        a, b = brain.tick, min(stop, brain.tick+RATE*48)
        activity = brain.run(afferents(z.frames, a, b))
        equal(activity.packed, z.packed[j, a:b], "changed afferent replay")
    check(brain.tick == stop, "missed intervention time")


def decision(bouts, t):
    rows, leads = np.nonzero(onset(bouts)[2:])
    check(len(rows) <= 1, "several initiations within 23 ticks")
    if not len(rows):
        return ABSENT, ABSENT
    return int(t+rows[0]+2), int(leads[0])


def movement(a):
    return a if a in range(4) else WAIT


def acute(p, sig, z, j, wiring):
    b = p.graph.compile()
    raster = z.packed[j]
    ready = _spikes(raster, p.ready).astype(bool)
    occupied = np.column_stack([_spikes(raster, i) for i in (*p.bout, *p.accepted)]).any(1)
    free = ready & ~occupied
    source = p.return_ports
    test = tuple(source[(a*4+a)*23] for a in range(4))
    check(all(p.graph.inputs[c][s].src == p.support[a] and c == p.proposal[a] and
              p.graph.inputs[c][s].weight == 1.5 and p.graph.inputs[c][s].delay == 0
              for a, (c, s) in enumerate(test)), "wrong projection")
    rows, spikes, graded = [], [], []
    for k in late():
        t = int(sig.queries[k])+8
        eligible = free[t:t+23]
        if not eligible.any() or not sig.support[k].any():
            continue
        arrive(b, z, j, t)
        x = afferents(z.frames, t, t+25)
        clone = b.branch()
        sham = clone.run(x, trace=test)
        equal(sham.packed, raster[t:t+25], "sham cut")
        check(b.tick == t and clone.tick == t+25, "alias across copies")
        cut = b.cut_branch(source).run(x, trace=test)
        staggered = b.branch()
        equal(staggered.run(x[:1]).packed, sham.packed[:1], "first delivery")
        slow = staggered.cut_branch(source).run(x[1:], trace=test)
        # At Q+32 the NEXT packet can affect proposals, never this choice.
        equal(slow.packed[:-1], sham.packed[1:-1], "late cut changed earlier packet")
        equal(slow.trace[:-1], sham.trace[1:-1], "late cut changed earlier state")
        equal(slow.spikes(p.bout), sham.spikes(p.bout)[1:], "late cut changed action")
        equal(sham.trace[:23, :, 11], sig.drive[t:t+23, :4], "unmodified current")
        delta = np.broadcast_to(1.5*sig.support[k], (23, 4))
        equal(sham.trace[:23, :, 11]-cut.trace[:23, :, 11], delta, "selective current")
        equal(sham.trace[0, :, 9], sig.support[k], "active return ports")
        check(not cut.trace[:23, :, 9].any(), "remaining return")
        equal(cut.spikes(p.support), sham.spikes(p.support), "altered incoming evidence")
        early = sham.spikes(p.proposal)[:23].astype(int)
        silenced = cut.spikes(p.proposal)[:23].astype(int)
        check((early >= silenced).all(), "ablation increases a proposal")
        equal(silenced[:, 4], early[:, 4], "pause proposal changed")
        chosen = decision(sham.spikes(p.bout), t)
        changed = decision(cut.spikes(p.bout), t)
        equal(sham.spikes(p.bout), z.action[t:t+25, j], "ordinary motor copies")
        later = slow.spikes(p.proposal)[-1] != sham.spikes(p.proposal)[-1]
        rows.append((k, j, wiring[t, j], *chosen, *changed,
                     early.sum(), (early-silenced).sum(), eligible.sum(), later.sum()))
        spikes.append(cut.packed)
        graded.append(np.stack((sham.trace, cut.trace)))
    arrive(b, z, j, len(raster))
    return dict(cuts=np.array(rows, np.int64).reshape(-1, len(CUTS)),
                cut_spikes=np.array(spikes, np.uint8).reshape(-1, 25, raster.shape[1]),
                cut_graded=np.array(graded, float).reshape(-1, 2, 25, len(test), 12))


def actual(z, wiring):
    valid = set(late())
    for j in (0, 1):
        t, a, stop, _ = bursts(z.action[:, j])
        for start, lead, end in zip(t.tolist(), a.tolist(), stop.tolist(), strict=True):
            k = (start-10)//RATE
            if k in valid and lead < 4:
                yield Point(start, int(wiring[start, j]), k, end-start, lead)


def matched(cuts):
    for frame, _, body, _, a, _, b, *_ in cuts.tolist():
        if movement(a) != movement(b):
            yield Point(frame*RATE+11, body, frame, PULSE)


def movements(z, m, lens, cable, wiring, cuts=None):
    issued = sorted(actual(z, wiring))
    response = dict(real=panel(z, m, lens, cable, issued, (HORIZON,)))
    if cuts is not None:
        same = sorted(matched(cuts))
        response["standard"] = panel(z, m, lens, cable, same, (HORIZON,))
    return {k+"_"+name: value for k, record in response.items() for name, value in record.items()}


EFFECTS = ("frame", "brain", "body", "tick", "length", "movement", "cut", "missing",
           "affected", "realized", "against_cut", "against_reverse", "against_others",
           "matched_sites", "same_vote", "other_vote", "pause_vote", "no_missing",
           "same_fix", "other_fix", "pause_fix", "same_loss", "other_loss", "pause_loss",
           "lead0", "lead1", "lead2", "lead3", "idle")


def scores(z, signals, wiring, events, images, cuts=None):
    """Same externally defined criterion in every condition. No individual-site ownership mask."""
    expected = sorted(actual(z, wiring) if cuts is None else matched(cuts))
    check(len({(p.frame, p.body) for p in expected}) == len(expected), "duplicate opportunity")
    calendar = np.array([[p.tick, p.body, p.frame, p.dose, p.lead] for p in expected],
                        np.int64).reshape(-1, 5)
    check(events.dtype == np.int64 and images.shape == (len(expected), 5, 1, *z.frames.shape[1:])
          and images.dtype == np.uint8, "bad effect data")
    equal(events, calendar, "wrong optical intervention schedule")
    records = []
    pairs = {}
    if cuts is not None:
        for k, j, _, _, a, _, b, *_ in cuts:
            if movement(a) != movement(b):
                pairs[k, j] = movement(a), movement(b)
    recent = []
    for sig in signals:
        previous = np.maximum.accumulate(np.where(sig.omitted, np.arange(len(sig.omitted))[:, None],
                                                   -1), axis=0)
        credited = np.where(sig.credit.any(1), np.argmax(sig.credit, 1), ABSENT)
        recent.append(np.where(previous < 0, ABSENT, credited[previous]))
    offered = set()
    for (t, body, k, duration, lead), outcome in zip(events, images, strict=True):
        j = wiring[t, body]
        if cuts is not None:
            check(lead == ABSENT and (k, j) in pairs, "unmatched movement diagnostic")
            a, b = pairs[k, j]
            offered.add((k, j))
        else:
            check(lead in range(4), "invalid factual movement")
            a, b = lead, WAIT
        sig = signals[j]
        current = z.frames[k].reshape(-1) >= 128
        lost = sig.readout[k] & ~current & ~sig.forecast[k, WAIT]
        revealed = (outcome[:, -1].reshape(5, -1) >= 128).astype(int)
        hits = revealed[:, lost].sum(1)
        restored = hits[a]-hits[WAIT]
        contrast = hits[a]-hits[b]
        anti, mixed = 0, 0.
        matched_sites, repeat, other, pause = 0, 0, 0, 0
        if a != WAIT:
            anti = hits[a]-hits[a ^ 1]
            mixed = (4*hits[a]-hits[:4].sum())/3
            predicted = lost & sig.forecast[k, a]
            prior = recent[j][k, predicted]
            check((prior >= 0).all(), "missing trace without omission")
            matched_sites = len(prior)
            repeat = int(np.count_nonzero(prior == a))
            pause = int(np.count_nonzero(prior == WAIT))
            other = matched_sites-repeat-pause
        changed = np.count_nonzero(revealed[a] != revealed[WAIT])
        origins = recent[j][k, lost]
        check((origins >= 0).all(), "lost location with no preceding payment")
        effects = revealed[a, lost]-revealed[WAIT, lost]
        bins = (origins == a, (origins != a) & (origins != WAIT), origins == WAIT)
        broken = [np.count_nonzero((effects == sign) & membership)
                  for sign in (1, -1) for membership in bins]
        check(sum(broken[:3])-sum(broken[3:]) == restored, "unassigned correction")
        records.append((k, j, body, t, duration, a, b, lost.sum(), changed,
                        restored, contrast, anti, mixed, matched_sites, repeat, other, pause,
                        int(not lost.any()), *broken, *hits))
    check(offered == pairs.keys(), "incomplete acute evaluation")
    return np.array(records, float).reshape(-1, len(EFFECTS))
