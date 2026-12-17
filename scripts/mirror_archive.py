"""Capture, lossless reconstruction and lineage of the simulated A6 arm."""
import numpy as np

from scripts import mirror_bench as bench
from scripts import mirror_neural as neural
from scripts.armature_trace import identifier, snapshot
from scripts.mirror_effect import bit_equal, mechanics, panel, replay, reproduce
from scripts.mirror_plan import TICKS
from scripts.mirror_record import Life, check_physics, digest, live_run
from scripts.revisit_record import vector
from src.indicator_body import check
from src.initiative_audit import bursts
from src.mirror_body import Follower


def tape(z):
    v = z.copy()
    v.flags.writeable = False
    return v


def permutation(p):
    idx = np.arange(len(p.graph.cells))
    reg = p.graph.regions
    for key in ("encoder", "outcome", "claim", "prediction.first", "prediction.second",
                "prediction.later", "expected", "confirmed", "contradicted", "match"):
        if key in reg:
            v = np.array(reg[key])
            idx[v] = v.reshape(-1, 2, 4)[:, ::-1].ravel()
    for key in ("admit", "majority", "reliability.address", "reliability.teacher"):
        idx[reg[key]] = idx[reg[key]][::-1]
    for v, size in ((p.evidence, 32), (p.forecasts, 32),
                    (p.estimates, 8), (p.reliability, 8)):
        idx[v] = idx[v].reshape(-1, 2, size)[:, ::-1].ravel()
    check((idx[idx] == np.arange(len(idx))).all(), "bad bank involution")
    return idx


class Sources:
    def __init__(self):
        self.tapes = {}
        self.checks = {}

    def same(self, key, token):
        check(self.checks.setdefault(key, token) == token, f"mismatch {key}")

    def freeze(self, name, z):
        check(name not in self.tapes, "overwritten tape")
        self.tapes[name] = tape(z.live)

    def sources(self, job):
        if job.kind in ("root", "double"):
            return None, None
        if job.kind == "sender":
            return "root", None
        disconnected = job.kind in ("ghost", "unrelated")
        return "sender", job.wire if disconnected else None

    def inputs(self, job):
        return tuple(self.tapes[v] if v is not None else None for v in self.sources(job))

    def validate(self, job, p, z, replay):
        donor, disconnected = self.inputs(job)
        bit_equal(z.other, z.live if donor is None else donor, "incorrect donor")
        bit_equal(z.primary, z.live if disconnected is None else disconnected, "wrong pairing")
        k, w, v, side = job.kind, job.wire, job.variant, job.side
        physical = identifier(dict(motor=z.action, body=z.physical,
                                   contacts=z.contacts, final=z.final))
        self.same("initial", digest(z.initial))
        if k in ("sender", "root"):
            self.freeze(k, z)
        if k == "free" and v == "intact" and side == 0:
            self.freeze(w, z)
        if (k == "free" and v == "intact") or k == "ghost":
            self.same(("duplicated", w, side), (digest(z.currents), digest(z.packed),
                                               digest(replay.trace), physical))
        if k != "double":
            idx = permutation(p) if side else np.arange(len(p.graph.cells))
            # An independent check of all corresponding neuron IDs.
            if k not in ("sender", "root"):
                swapped = np.packbits(replay.spikes()[:, idx], axis=1, bitorder="little")
                self.same(("role", k, v, w), (physical, digest(swapped)))
        if k == "free":
            for a, b in (("frozen", "no_return"), ("swap_preference", "swap_forecast")):
                if v in (a, b):
                    self.same(("equivalent", a, w, side), physical)
        if k in ("free", "split", "ghost", "double") and v != "brief":
            self.same("aims", digest(replay.spikes(p.preference)))
        if k == "double":
            bit_equal(z.primary, z.other, "double wiring mismatch")
        elif k == "free" and v == "no_initiative":
            check(not z.action.any(), "spontaneous leak")
        return dict(sources=self.sources(job), primary=digest(z.primary),
                    donor=digest(z.other), powered=digest(z.live), record=physical)


def retain(z, m, p, signals, rt):
    start, key, ends, cut = bursts(z.action)
    q = 1+24*((start-10)//24)
    anchor = np.r_[0, len(z.action)-1, start, ends-1, q+167, q+215,
                   np.argmax(z.physical[:, 25])//2]
    at = np.unique(anchor[anchor < len(z.action)]).astype(int)
    substep = (2*at[:, None]+np.arange(2)).ravel()
    state = {k: getattr(z, k) for k in vars(z) if k not in ("birth", "physical")}
    state.update(starts=start, actions=key, ends=ends, truncated=cut, trace_at=at,
                 intent_at_start=rt.spikes(p.preference)[start],
                 proposal=rt.spikes(p.proposal), acceptance=rt.spikes(p.accepted),
                 readiness=rt.spikes([p.ready])[:, 0],
                 state=rt.trace[at], mechanical_at=substep, measured=z.physical[substep],
                 motor_moment=z.physical[:, (16, 20)], command=z.physical[:, 14:16],
                 full=vector(dict(raw=identifier(vars(z)), physical=digest(z.physical),
                                  trace=digest(rt.trace), birth=digest(z.birth))),
                 mechanics=vector({k: np.asarray(v).tolist() for k, v in mechanics(m, z).items()}))
    for k in ("ticks", "effects", "choices", "preference", "claims", "reliability",
              "previous", "forecast", "return_path", "eligible"):
        state[k] = np.asarray(getattr(signals, k), np.uint8 if k != "ticks" else np.int32)
    return state


def expand(m, job, p, data):
    """Reconstruct every raw physical and graded entry using its signed evidence."""
    world = job.world
    b = Follower(m, world.cable)
    fields, contacts = replay(b, data["action"][:, :4])
    bit_equal(contacts, data["contacts"], "recovered contacts")
    bit_equal(fields[data["mechanical_at"]], data["measured"], "sensor and response")
    bit_equal(fields[:, (16, 20)], data["motor_moment"], "moment")
    bit_equal(fields[:, 14:16], data["command"], "volley")
    z = Life(physical=fields, birth=b.birth,
             **{k: data[k] for k in Life.__annotations__ if k not in ("physical", "birth")})
    bit_equal(snapshot(b), z.final, "end state")
    check_physics(p, m, world, z,
                  disconnected=z.primary if job.kind in ("ghost", "unrelated") else None)
    sig, rt = neural.measured(p, z)
    bit_equal(rt.trace[data["trace_at"]], data["state"], "graded recovery")
    expected = retain(z, m, p, sig, rt)
    check(identifier(expected) == identifier({k: data[k] for k in expected}),
          "raw reconstruction mismatch")
    return z, sig, rt


def acquire(m, p, job, inputs, pending, times, elapsed, steps=TICKS):
    """Only the initial life call drives a brain. Every probe below is offline."""
    donor, disconnected = inputs.inputs(job)
    w = job.world
    b = Follower(m, w.cable)
    z = live_run(p, b, w.live, steps, donor, disconnected=disconnected, pending=pending)
    times["birth"] = elapsed()
    pending.update(vars(z))
    pairs = check_physics(p, m, w, z, disconnected=disconnected)
    reproduce(m, w.cable, z)
    times["replay"] = elapsed()
    sig, rt = neural.measured(p, z)
    origins = inputs.validate(job, p, z, rt)
    state = retain(z, m, p, sig, rt)
    state.update(neural.ledger(p, z.currents, rt))
    state.update(neural.decisions(state))
    times["verification"] = elapsed()
    state.update(panel(m, w.cable, z))
    times["alternatives"] = elapsed()
    if job.acute:
        state.update(neural.retrieval(p, z, sig, rt))
    times["retrieval"] = elapsed()
    if job.kind == "free" and job.variant == "intact":
        state.update(bench.measure(p, z, sig))
        neural.prefix(p, z, rt, steps//2)
    times["benchmarks"] = elapsed()
    dense = dict(settling=z.birth, physical=z.physical,
                 graded=rt.trace.reshape(len(z.action), -1)) if job.dense else None
    return state, dense, origins, pairs
