"""Compact A5a evidence. All observations are downstream of the intact animal."""
from io import BytesIO
import json
import lzma
from time import perf_counter_ns

import numpy as np

from scripts import revisit_bench as rival
from scripts import revisit_body as physical
from scripts import revisit_neural as nerves
from scripts.armature_trace import equal, identifier
from scripts.calibrate_armature import canonical, checked_archive
from scripts.calibrate_indicator import hash_file
from scripts.initiative_effect import pointers
from scripts.initiative_trace import hashes, record
from scripts.revisit_plan import COPIES, N, composite, connections, external
from src.controllable_body import Armature
from src.indicator_body import COIL, check
from src.revisit import Revisit


def vector(x):
    return np.frombuffer(canonical(x).encode(), np.uint8)


def message(x):
    return json.loads(x.tobytes())


def put(path, data, save):
    if save:
        bio = BytesIO()
        np.savez(bio, **{k: np.asfortranarray(v) if v.ndim == 2 else v for k, v in data.items()})
        with path.open("xb") as dest:
            dest.write(lzma.compress(bio.getvalue(), preset=1))
    expected = identifier(data)
    unpack(path, expected)
    return dict(sha=hash_file(path), digest=expected, size=path.stat().st_size)


def unpack(path, expected=None):
    raw = lzma.decompress(path.read_bytes())
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        check(len(archive.files) == len(set(archive.files)), "duplicate array")
        data = {k: archive[k] for k in archive.files}
    if expected is not None:
        check(identifier(data) == expected, "changed archive content")
    return data


def afferents(record):
    adc = record["adc"]
    bits = np.unpackbits(record["negative_zero"], count=adc.size, bitorder="little")
    x = adc.astype(np.float32)/8
    x[bits.reshape(adc.shape).astype(bool)] = -0.
    return x


def retain(raw, z, state, p, boundaries):
    """Dense double data are replayable from actual inputs, commands and latches."""
    keep = ("before", "start", "end", "final", "activation", "velocity", "warning",
            "linked", "packed", "motor", "starts", "actions", "ends", "truncated",
            "address_history", "evidence_digests", "trace_at", "trace", "trace_sha256")
    result = {k: raw[k] for k in keep}
    x = raw["x"]
    check((x >= 0).all() and np.max(x) < 8192, "ADC width")
    result["adc"] = (8*x).astype(np.uint16)
    result["negative_zero"] = np.packbits(np.signbit(x), axis=None, bitorder="little")
    check(afferents(result).tobytes() == x.tobytes(), "lossy ADC")
    samples = raw["samples"]
    rows = np.r_[0, len(x)-1, boundaries, raw["starts"], raw["ends"]-1,
                 (raw["starts"]-10)//24*24+168, int(np.argmax(samples[:, 14]))]
    rows = np.unique(rows[(rows >= 0) & (rows < len(x))].astype(int))
    contacts = raw["contacts"]
    subset = contacts[np.isin(contacts[:, 0], rows)]
    result.update(at=rows, sample=samples[rows], contact=subset,
                  samples_sha=hashes(samples), contacts_sha=hashes(contacts) if len(contacts)
                  else np.empty((0, 32), dtype=np.uint8), external_sha=hashes(raw["external"]),
                  force_samples=np.flatnonzero(samples[:, 14] > 0.).astype(np.int32),
                  readings=state.readings, reports=state.forecasts.astype(np.uint8),
                  gain=state.gain.astype(np.uint8), window_ticks=state.ticks,
                  active=state.following, impulse=z.spikes(p.accepted),
                  proposed=z.spikes(p.proposal), ready=z.spikes([p.ready])[:, 0],
                  bouts=z.spikes(p.bout))
    if isinstance(p, Revisit):
        result.update(paid=state.paid, changes=raw["payment_rows"],
                      estimates=state.estimates, recovered=state.recovered,
                      eligible=state.eligibility, instructor=state.instructor_clips)
    else:
        result.update(credit=state.credit, changes=raw["changes"], clamped=state.clamped)
    return result


def signature(raw, z, end):
    contact = raw["contacts"]
    return identifier(dict(touch=contact[contact[:, 0] < end], x=raw["x"][:end],
                           packed=raw["packed"][:end], physical=raw["samples"][:end],
                           motor=raw["motor"][:end], trace=z.trace[:end], start=raw["start"]))


class Matches:
    """Integrity comparisons across already observed histories. No action channel."""

    def __init__(self, c):
        self.wiring = c.wiring
        self.boundaries = c.boundaries
        self.tapes = {}
        self.positions = {}
        self.bits = {}
        self.signatures = {}
        self.phases = {}

    def match(self, label, value):
        check(self.signatures.setdefault(label, value) == value, "paired mismatch "+str(label))

    def check(self, job, seed, p, z, raw):
        check(self.phases.setdefault(seed, p.phases) == p.phases, "mismatched birth")
        self.match("birth", identifier({k: raw[k] for k in ("start", "before")}))
        if job.kind == "path":
            for j, b in enumerate(self.boundaries):
                self.match((job.model, job.route[:j+1]), signature(raw, z, b))
            if job.model in ("no_hold", "frozen", "no_return"):
                fields = ("x", "motor", "starts", "actions", "ends", "samples", "contacts", "end")
                self.match(("null", job.route), identifier(
                    dict(**{k: raw[k] for k in fields},
                         decisions=z.spikes(p.accepted), starts_spikes=z.spikes(p.onset),
                         bouts=z.spikes(p.bout))))
        copy = job.kind == "path" and job.model == "intact" and job.route in COPIES
        key = job.route if copy or job.kind in ("identical", "alternative") else "donor"
        if job.kind == "donor" or copy:
            self.tapes[key] = composite(raw)
            equal(self.tapes[key], raw["samples"][:, COIL][:, self.wiring.coils],
                  "source rotation")
            self.positions[key] = raw["samples"][:, 10:14].copy()
            self.bits[key] = pointers(raw["samples"], self.wiring)
        if copy or job.kind == "identical":
            self.match(("composite", key), signature(raw, z, N))
            self.match(("end", key), identifier({"final": raw["end"]}))
        if not raw["linked"].any():
            result = float(np.max(abs(self.positions[key]-raw["samples"][:, 10:14])))
            check(result <= 1e-11, "donor residual")
            equal(pointers(raw["samples"], self.wiring), self.bits[key], "donor bits")
            equal(self.tapes[key], raw["external"], "drive mismatch")
            return result
        return None


def acquisition(c, job, model, checks, output, save, raw, dirty, data, log):
    """One complete, previously assigned life before any reviewer sees its scores."""
    clock = perf_counter_ns
    start = clock()
    p = job.circuit(c)
    w, bounds = c.wiring, c.boundaries
    seed = job.phases(c)
    graph = vector(nerves.anatomy(p))
    graph_file = output/f"graph-{job.model}-{seed}.xz"
    graph_record = put(graph_file, {"graph": graph}, save and not graph_file.exists())
    linked, drives = connections(job, c), external(job, checks.tapes)
    origin = Armature(model, w.motor, w.coils)
    birth = output/"settlement.npz"
    settled = checked_archive(birth, vars(origin.settling), save and not birth.exists())
    body = origin.branch()
    log["setup_ns"] = clock()-start
    record(p, w, body, linked, drives, raw, log)
    now = clock()
    mechanics = physical.check_life(body, raw, w)
    state, z, numbers = nerves.inspect_neural(p, raw, bounds)
    check(len(state.readings) == 1250 and len(state.following) == 1249,
          "incomplete exposure")
    residual = checks.check(job, seed, p, z, raw)
    data.update(retain(raw, z, state, p, bounds))
    data["measurements"] = vector(dict(physical=mechanics, neural=numbers,
                                       events=physical.onsets(raw, w, body), residual=residual))
    log["inspect_ns"] = clock()-now
    now = clock()
    data.update(rival.measure(p, raw, state))
    log["forecast_ns"] = clock()-now
    now = clock()
    if job.physical:
        data.update(physical.panel(w, origin, raw, bounds, dirty))
    log["panel_ns"] = clock()-now
    now = clock()
    if job.acute:
        nerves.neural_forks(p, raw, z, bounds, dirty)
        data.update(dirty)
        dirty.clear()
    log["acute_ns"] = clock()-now
    now = clock()
    receipt = dict(name=job.tag, settlement=settled, graph=graph_record, phase=seed, raw=identifier(raw),
                   observation=put(output/(job.tag+".xz"), data, save))
    log["store_ns"] = clock()-now
    log["total_ns"] = clock()-start
    return receipt
