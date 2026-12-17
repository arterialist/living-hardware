"""Observers for TRANSFER_STUDY.md. None of these measurements drives the graph."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np

from neuron import _paula_rust
from neuron.streams.graph import TRACE
from src.indicator_body import (
    ASSET, CONTACT_FIELDS, FIELDS, FIXTURES, SENSOR, STEPS, Instrument, check, mechanics,
)
from src.indicator_agent import (
    Arm, UNITS, SAMPLE, SENSE, TEACH, READ, PREFER, OUTPUT, VARIANTS, RECEPTORS,
)

ARM = Path(__file__).resolve().parents[1]
CORE = ARM.parent/"neuron-model"
SEEDS = (11, 23, 44, 77, 101)
ENGINEERING = (891, 931, 942, 967, 997)
CASES = (*VARIANTS, "zero")
LENGTH = 256
LATE = 64
ANCHORS = (64, 151, 238)
WIRES = tuple(permutations(range(4)))
CABLES = tuple(sorted((a*s, b*t) for a, b in permutations((1, 2))
                       for s, t in product((-1, 1), repeat=2)))
DRIVE = np.eye(5, 4, dtype=np.uint8)
DOSES = (0, 1, 2, 3)
GAP = 30
LIVE = 8
ZERO = np.zeros((STEPS, RECEPTORS), dtype=np.float32)
METRICS = ("peak_N", "impulse_Ns", "clearance_m", "peak_speed", "max_moment",
           "contacts", "max_simultaneous", "first_load", "occupancy", "old_key",
           "key", "pointer", "sign", "loaded_bins", "different_partner", "min_distance",
           "min_slider", "max_slider", "min_angle", "max_angle")
HELD_OUT = ("write_body", "write_contact", "write_movement")
FULL = ("write_effect", "persistence", "unpaired")
LAST = ("use_body", "use_contact", "use_effect", "persistence")
DUPLICATE = ("exact", "conflict", "donor", *HELD_OUT)


def equal(a, b, hint):
    if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
        raise ValueError(hint)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, value):
    with path.open("x") as f:
        f.write(canonical(value)+"\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(*arrays):
    h = sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr))
    return np.frombuffer(h.digest(), dtype=np.uint8)


def schedule(role, index):
    seq = CABLES if role == 0 else WIRES
    block, p = divmod(index, len(seq))
    rng = np.random.Generator(np.random.PCG64([35700, role, block]))
    return seq[rng.permutation(len(seq))[p]]


@dataclass(frozen=True)
class Plan:
    seed: int
    fixture: int
    cable: tuple
    keys: tuple
    dials: tuple
    wire: tuple
    orders: tuple
    donors: tuple

    def agent(self, case):
        check(case in CASES, "unknown neural condition")
        return Arm(self.seed, "intact" if case == "zero" else case, keys=self.keys, dials=self.dials)


def plan(seed, fixture):
    check(seed in SEEDS+ENGINEERING and fixture in range(5), "unassigned plan")
    j = 5*(SEEDS+ENGINEERING).index(seed)+fixture
    def at_anchors(role):
        return tuple(schedule(role, 3*j+u) for u in range(3))
    return Plan(seed, fixture, *(schedule(m, j) for m in range(4)), at_anchors(4), at_anchors(5))


def ports(r):
    # All addressable plastic contacts, four slow states, occupancy and
    # the two teaching inputs for a witness in each bank.
    return ([(post, 0) for p in r.banks for post in p.evidence]+
            [(post, 0) for post in r.available]+[(r.touch, 0)]+
            [(p.evidence[0], j) for p in r.banks for j in (1, 2)])


def anatomy(r):
    g = r.graph
    return dict(regions={k: list(v) for k, v in g.regions.items()},
                receptors=g.receptors, cells=[asdict(c) for c in g.cells],
                ports=ports(r), incoming=[[asdict(e) for e in edges] for edges in g.inputs],
                interventions={k: r.cuts(k) for k in (*HELD_OUT, "write_effect", *LAST)})


def sources():
    files = [ARM/"TRANSFER_STUDY.md", ARM/"INDICATOR_CIRCUIT.md",
             ARM/"src/somatic_body.py", ARM/"src/contingency_body.py",
             ARM/"src/indicator_body.py", ARM/"src/indicator_agent.py",
             ARM/"scripts/verify_indicator_agent.py", *sorted((ARM/"scripts").glob("indicator_*.py")),
             *sorted((ARM/"tests").glob("test_indicator*.py")),
             ASSET, *sorted((ASSET.parent/"assets").glob("*.stl")),
             CORE/"RESEARCH_PROTOCOL.md", *sorted((CORE/"neuron/streams").glob("*.py")),
             CORE/"neuron/__init__.py", CORE/"neuron/neuron.py", CORE/"neuron/network.py",
             CORE/"pyproject.toml", CORE/"uv.lock", CORE/"rust/Cargo.lock", CORE/"rust/Cargo.toml",
             CORE/"rust/build.rs", *sorted((CORE/"rust/src").rglob("*.rs")),
             CORE/"formal/Paula/Instrument.lean"]
    return dict(source={str(p.relative_to(ARM.parent)): digest(p) for p in files},
                python=sys.version, platform=platform.platform(), mujoco=mujoco.__version__,
                numpy=np.__version__, binary=digest(Path(_paula_rust.__file__)),
                arm=FIELDS, contacts=CONTACT_FIELDS, trace=TRACE, physical=METRICS,
                clocks=dict(sample=SAMPLE, drive=STEPS, gap=GAP, anchors=ANCHORS, live=LIVE),
                leads=CABLES, electrodes=WIRES, configurations=[asdict(v) for v in FIXTURES],
                neural=CASES, full=FULL, final=LAST, replay=DUPLICATE)


def stack(rows):
    check(len(rows) and all(item.keys() == rows[0].keys() for item in rows), "record schema")
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def name(prefix, data):
    return {prefix+"_"+k: v for k, v in data.items()}


def join(**groups):
    return {k: v for prefix, data in groups.items() for k, v in name(prefix, data).items()}


def compare(first, second, hint):
    check(first.keys() == second.keys(), "mismatched records")
    for field in first:
        equal(first[field], second[field], hint+" "+field)


def store(path, data, verify):
    # Keep one sensor's full history adjacent on disk. Putting the
    # interval index last is economical for sparse raster changes.
    arrays = {}
    for k, v in data.items():
        check(np.isfinite(v).all() and v.dtype.kind in "bifu", "array domain "+k)
        if k.endswith("_counts"):
            v = np.moveaxis(v, -1, 0)
        elif k.endswith("_raster"):
            v = v.T
        arrays[k] = np.ascontiguousarray(v)
    if not verify:
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    with np.load(path, allow_pickle=False) as raw:
        check(len(raw.files) == len(arrays) and set(raw.files) == arrays.keys(), "changed array names")
        for k, v in arrays.items():
            equal(raw[k], v, k)
    return digest(path)


def load(path, keys=None):
    with np.load(path, allow_pickle=False) as raw:
        check(len(raw.files) == len(set(raw.files)), "duplicate array name")
        data = {}
        for key in raw.files:
            if keys is not None and key not in keys:
                continue
            v = raw[key]
            if key.endswith("_counts"):
                v = np.moveaxis(v, 0, -1)
            elif key.endswith("_raster"):
                v = v.T
            data[key] = v
        return data


def observe(r, cmd, z, x, zero=False):
    # Snapshot independent graded state and sign the complete tick record.
    # Check delivery timing here so a malformed tape cannot enter scoring.
    t = z.trace
    check(t.shape == (STEPS, 59, len(TRACE)), "missing electrode history")
    check(np.isfinite(t).all() and np.isfinite(x).all(), "nonfinite neural record")
    w = t[TEACH, :48, 8]*4
    check(np.array_equal(w, np.rint(w)) and w.max() <= 4 and w.min() >= 0,
          "evidence outside quarter grid")
    check(np.array_equal(t[TEACH, :48, 8], t[-1, :48, 8]), "read changed evidence")
    if zero:
        check(not z.packed.any() and not x.any(), "zero control leak")
    else:
        check((t[TEACH, :48, 7] == .5).all() and
              (t[READ-1, :48, 6] == 1).all() and not t[READ-1, :48, 7].any(),
              "credit or query timing")
    return dict(raster=z.packed, weights=w.astype(np.uint8).reshape(3, 4, 4),
                ready=t[TEACH, 48:52, 4].copy(), mod=t[TEACH, 48:52, 6].copy(),
                witnesses=t[np.ix_([TEACH, READ-1], [0, 16, 32, 48, 53, 54])],
                neural=fingerprint(x, z.packed, t, cmd))


def raw_step(a, sensors, electrodes, zero=False):
    x = ZERO if zero else a.encode(sensors)
    cmd, z = a.deliver(x, trace=electrodes)
    return cmd, observe(a.anatomy, cmd, z, x, zero)


def drive(x):
    return int(np.argmax(x)) if x.any() else 4


def unique(bits):
    return int(np.argmax(bits)) if bits.sum() == 1 else -1


def read_counts(samples):
    data = np.rint(samples[:, SENSOR]/UNITS)
    check(np.max(np.abs(data)) < 32767, "recording ADC range")
    return data.astype(np.int16)


def physical(b, obs):
    """An offline contact witness. IDs here refer to physical objects only."""
    raw, contacts = obs.samples, obs.contacts
    check(all(np.isfinite(v).all() for v in vars(obs).values()), "nonfinite physical record")
    counts = read_counts(raw)
    position = counts[SAMPLE]
    angles = position[[0, 3]].astype(int)
    sign = unique(np.column_stack((-angles, angles)).ravel() > 32)
    key = unique(position[6:10] > 200)
    dial = unique(position[10:14] > 78)
    old, first, occupied, different, minimum = -1, -1, 0, 0, 0.
    if contacts.size:
        g1, g2 = contacts[:, 1].astype(int), contacts[:, 2].astype(int)
        check(((g1 == b.tip) ^ (g2 == b.tip)).all(), "nontip collision")
        geom = np.where(g1 == b.tip, g2, g1)
        check(np.isin(geom, b.keys).all(), "contact outside key")
        tick = contacts[:, 0].astype(int)
        force = contacts[:, 3]
        total = np.bincount(tick, weights=force, minlength=STEPS)
        check(abs(total-raw[:, 14]).max() < 1e-10, "unaccounted load")
        active = np.flatnonzero(force > 0)
        if active.size:
            first = int(tick[active[0]])
            if first == 0:
                old = b.keys.index(int(geom[active[0]]))
        window = (tick >= SAMPLE-9) & (tick <= SAMPLE)
        if key >= 0:
            match = geom == b.keys[key]
            different = int((window & ~match).sum())
            bins = np.bincount(tick[window & match], weights=force[window & match],
                               minlength=STEPS)
            occupied = int((np.rint(bins/UNITS[-1]) >= 16).sum())
        minimum = float(contacts[:, 7].min())
    else:
        check(not raw[:, 14].any(), "load without contact")
    stats = np.array([raw[:, 14].max(), raw[:, 14].sum()*.002, raw[:, 47].min(),
                      np.abs(raw[:, 15:21]).max(), np.abs(raw[:, 29:35]).max(),
                      len(contacts), raw[:, 46].max(), first,
                      (counts[SAMPLE-9:SAMPLE+1, 14] >= 16).sum(), old,
                      key, dial, sign, occupied, different, minimum,
                      raw[:, 6:10].min(), raw[:, 6:10].max(),
                      raw[:, 10:14].min(), raw[:, 10:14].max()])
    return dict(counts=counts, stats=stats, torque=obs.torque, tap=obs.tap,
                physics=fingerprint(*vars(obs).values()))


def at_birth(body):
    return body.birth.samples[-STEPS:, SENSOR]


def life(cfg, case, *, until=LENGTH, save_anchors=(), model=None):
    body = Instrument(mechanics(FIXTURES[cfg.fixture]) if model is None else model)
    a = cfg.agent(case)
    ids = ports(a.anatomy)
    starting = at_birth(body)
    raw = starting
    minds, bodies, forks = [], [], {}
    for t in range(until+1):
        cmd, record = raw_step(a, raw, ids, zero=case == "zero")
        minds.append(record)
        if t in save_anchors:
            forks[t] = a.branch(), body.branch(), cmd.copy()
        if t < until:
            event = body.advance(cmd, cable=cfg.cable, wire=cfg.wire)
            raw = event.samples[:, SENSOR]
            bodies.append(physical(body, event))
    check(a.engine.tick == STEPS*(until+1), "incomplete life")
    tape = join(free=stack(minds), arm=stack(bodies))
    tape["initial_counts"] = read_counts(starting)
    tape["settle"] = fingerprint(*vars(body.birth).values())
    return tape, forks
