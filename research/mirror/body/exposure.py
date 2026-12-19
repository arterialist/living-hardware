"""01a–c. How much of the neural variability is transmitted to the body?"""

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from neuron import _paula_rust
from neuron.streams import graph
from neuron.streams.graph import TRACE, Stream

from .. import new_run
from .bench import (
    ASSET,
    COUNT,
    HOME,
    MECHANICS_SOURCE,
    SEEDS,
    SPAN,
    SUBSTEPS,
    plant,
    settle,
)
from .population import LINES, Population, develop

TICKS = 3000
POS_LEVELS = np.array([0.15, 0.35, 0.60, 0.95, 1.45, 2.0])
STEP_LEVELS = np.array([0.5, 1.5])
CONDITIONS = ("intact", "cut_sense", "cut_lateral", "zero_motor")


@dataclass(frozen=True)
class Cable:
    receptors: np.ndarray
    motors: np.ndarray

    @classmethod
    def attach(cls, size: int, seed: int, edition: int):
        rng = np.random.default_rng([seed, edition, 202612])
        inn = rng.permutation(LINES)
        out = rng.permutation(LINES).reshape(size, 2, -1)
        if size * 2 * (len(POS_LEVELS) + len(STEP_LEVELS)) != len(inn):
            raise ValueError("connector capacity mismatch")
        return cls(inn, out)

    def encode(self, encoders: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Fixed current conversion before the receptor thresholds, including tonic."""
        measured = np.concatenate(
            (
                encoders[:, None] * COUNT / POS_LEVELS,
                (encoders - previous)[:, None] / STEP_LEVELS,
            ),
            axis=1,
        )
        channels = np.maximum(np.stack((-measured, measured)), 0.0).ravel()
        return np.concatenate(([1.0], channels[self.receptors] * 0.5)).astype(
            np.float32
        )

    def increments(self, spikes: np.ndarray) -> np.ndarray:
        signed = spikes[self.motors].sum(2, dtype=np.int32)
        return signed[:, 1] - signed[:, 0]


BURST_CUTS = ("cut_self", "cut_adaptation", "cut_both")
BALANCE_CUTS = ("cut_balance",)


def connected(pop: Population, condition: str) -> Stream:
    if condition not in CONDITIONS + BURST_CUTS + BALANCE_CUTS:
        raise ValueError("unknown control")
    stream = pop.graph.compile()
    if condition == "cut_sense":
        return stream.cut_branch(pop.sensory_ports)
    if condition == "cut_lateral":
        return stream.cut_branch(pop.lateral_ports)
    if condition == "cut_both":
        return stream.cut_branch(pop.lateral_ports + pop.sensory_ports)
    if condition == "cut_self":
        if not pop.self_excitation:
            raise ValueError("no self-excitation to cut")
        return stream.cut_branch(pop.self_excitation)
    if condition == "cut_adaptation":
        return stream.cut_branch(pop.adaptation)
    if condition == "cut_balance":
        if not pop.balance:
            raise ValueError("no slow contacts to cut")
        return stream.cut_branch(pop.balance)
    return stream


def statistics(pop: Population, data: dict[str, np.ndarray]) -> dict:
    inc = data["delta"]
    batches = inc[: len(inc) // 16 * 16].reshape(-1, 16, inc.shape[-1]).sum(1)
    centered = batches - batches.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    activity = np.unpackbits(data["packed"], axis=1, bitorder="little")[:, pop.cells]
    motion = data["encoder"]
    a = inc - inc.mean(0)
    corr = []
    for lag in range(2, 251):
        numerator = (a[lag:] * a[:-lag]).sum(0)
        denominator = np.sqrt((a[lag:] ** 2).sum(0) * (a[:-lag] ** 2).sum(0))
        corr.append(numerator / np.where(denominator > 0, denominator, 1.0))
    # Use non-overlapping windows for the primary physical bidirectionality
    # test and all possible starts only for the exploratory comparison.
    delta = np.diff(motion[::16], axis=0)
    late = np.diff(motion[len(motion) // 2 :: 16], axis=0)
    rolling = motion[16:] - motion[:-16]
    physical = np.vstack([data["initial_q"], data["q"][:-1, -1]]) / COUNT
    exact = physical[16:] - physical[:-16]
    np.testing.assert_array_equal(np.rint(physical), motion)
    sensory = np.unpackbits(data["packed"], axis=1, bitorder="little")[:, pop.afferents]
    applied = np.diff(data["ctrl"], axis=0, prepend=data["initial"][None, :]) / COUNT
    bins = applied[: len(applied) // 16 * 16].reshape(-1, 16, applied.shape[-1]).sum(1)
    sigma = np.linalg.svd(bins - bins.mean(0), compute_uv=False)
    # Also report the lifetime mean centered counts. This is not a
    # correction for nonstationary drift.

    return {
        "positive": (inc > 0).sum(0).tolist(),
        "negative": (inc < 0).sum(0).tolist(),
        "applied_ratio": float(sigma[-1] / sigma[0]) if sigma[0] > 0 else 0.0,
        "applied_positive": (applied > 0).sum(0).tolist(),
        "applied_negative": (applied < 0).sum(0).tolist(),
        "excursion_positive": (delta >= 2).sum(0).tolist(),
        "excursion_negative": (delta <= -2).sum(0).tolist(),
        "late_positive": (late >= 2).sum(0).tolist(),
        "late_negative": (late <= -2).sum(0).tolist(),
        "rolling_both": ((rolling.max(0) >= 2) & (rolling.min(0) <= -2)).tolist(),
        "rolling_four": ((rolling.max(0) >= 4) & (rolling.min(0) <= -4)).tolist(),
        "physical_both": ((exact.max(0) >= 2) & (exact.min(0) <= -2)).tolist(),
        "varying_afferents": int(np.count_nonzero(np.ptp(sensory, axis=0))),
        "motor_sd": float(data["motor"].sum(0).std()),
        "net_change": (motion[-1] - motion[0]).tolist(),
        "travel": np.ptp(motion, axis=0).tolist(),
        "singular": singular.tolist(),
        "ratio": float(singular[-1] / singular[0]) if singular[0] > 0 else 0.0,
        "clip": float(data["clipped"].any(1).mean()),
        "saturated": float((abs(data["force"]) >= 3.5 - 1e-9).any((1, 2)).mean()),
        "contact": int((data["contact"] > 0).any(1).sum()),
        "limit": int(data["limit"].any((1, 2)).sum()),
        "per_cell_hz": (activity.mean(0) * 250).tolist(),
        "silent": int((activity.sum(0) == 0).sum()),
        "sensor_hits": sensory.sum(0).tolist(),
        "detrended_positive": (centered > 0).sum(0).tolist(),
        "detrended_negative": (centered < 0).sum(0).tolist(),
        "peak_abs_correlation": np.max(abs(np.array(corr)), axis=0).tolist(),
        "peak_lag_ticks": (np.argmax(abs(np.array(corr)), axis=0) + 2).tolist(),
        "net_nonzero_ticks": int((inc != 0).any(1).sum()),
        "canceled_ticks": int(((inc == 0).all(1) & (data["motor"] > 0).any(1)).sum()),
    }


def record(
    pop: Population,
    m: mj.MjModel,
    cable: Cable,
    start: np.ndarray,
    condition: str,
    ticks: int = TICKS,
) -> dict[str, np.ndarray]:
    d = settle(m, start)
    initial_q = d.qpos.copy()
    stream = connected(pop, condition)
    prev = np.rint(d.qpos / COUNT).astype(np.int32)
    lo, hi = m.actuator_ctrlrange.T
    cols = (
        "current",
        "packed",
        "trace",
        "motor",
        "encoder",
        "delta",
        "ctrl",
        "clipped",
        "q",
        "dq",
        "force",
        "contact",
        "limit",
    )
    arrays = {key: [] for key in cols}
    for t in range(ticks):
        observed = np.rint(d.qpos / COUNT).astype(np.int32)
        current = cable.encode(observed, prev)
        prev = observed
        if t == ticks // 2:
            checkpoint = stream.branch()
        out = stream.run(current[None], trace=pop.samples)
        motor = out.spikes(pop.efferents)[0]
        delta = cable.increments(motor)
        if condition == "zero_motor":
            delta.fill(0)
        request = d.ctrl + delta * COUNT
        d.ctrl[:] = np.clip(request, lo, hi)
        sub = []
        for _ in range(SUBSTEPS):
            mj.mj_step(m, d)
            outside = (d.qpos < m.jnt_range[:, 0]) | (d.qpos > m.jnt_range[:, 1])
            sub.append(
                (d.qpos.copy(), d.qvel.copy(), d.actuator_force.copy(), d.ncon, outside)
            )
        row = (
            current,
            out.packed[0],
            out.trace[0],
            motor,
            observed,
            delta,
            d.ctrl.copy(),
            request != d.ctrl,
            *map(np.stack, zip(*sub)),
        )
        for name, values in zip(cols, row, strict=True):
            arrays[name].append(values)
    data = {name: np.stack(items) for name, items in arrays.items()}
    data["initial"] = start.copy()
    data["initial_q"] = initial_q
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("nonfinite trace")
    for replay, begin in ((connected(pop, condition), 0), (checkpoint, ticks // 2)):
        events = replay.run(data["current"][begin:], trace=pop.samples)
        np.testing.assert_array_equal(events.packed, data["packed"][begin:])
        np.testing.assert_array_equal(events.trace, data["trace"][begin:])
    if condition == "zero_motor":
        np.testing.assert_array_equal(
            data["ctrl"], np.broadcast_to(start, data["ctrl"].shape)
        )
    if pop.balance:
        # An isolated observer. Recover the state from actual axonal sources,
        # one tick behind their emission. No data re-enter the running stream.
        source = np.unpackbits(data["packed"], axis=1, bitorder="little").astype(float)
        targets = [dst for dst, _ in pop.samples]
        inputs = float(np.float32(0.04)) * source[:, :1] - source[:, targets]
        expected = np.zeros_like(inputs)
        if condition != "cut_balance":
            for t in range(1, ticks):
                expected[t] = 0.9999 * expected[t - 1] + (1 - 0.9999) * inputs[t - 1]
        np.testing.assert_allclose(
            data["trace"][:, :, TRACE.index("M1")], expected, atol=1e-14, rtol=0
        )
    return data


def qualifies(row: dict) -> bool:
    return (
        min(row["positive"]) >= 10
        and min(row["negative"]) >= 10
        and min(row["travel"]) >= 16
        and row["ratio"] >= 0.10
        and row["clip"] < 0.01
        and row["saturated"] < 0.05
        and row["changed_motor_ticks"] > 0
    )


def bidirectional(row: dict) -> bool:
    return (
        min(row["applied_positive"]) >= 10
        and min(row["applied_negative"]) >= 10
        and row["applied_ratio"] >= 0.10
        and min(row["excursion_positive"]) >= 3
        and min(row["excursion_negative"]) >= 3
        and min(row["late_positive"]) >= 1
        and min(row["late_negative"]) >= 1
    )


def run(*, bursts: bool = False, balanced: bool = False) -> None:
    if balanced:
        bursts = True
    path = new_run("balance-" if balanced else "bursts-" if bursts else "exposure-")
    print(path, flush=True)
    here = Path(__file__).parent
    kernel = Path(graph.__file__)
    sources = [
        Path(__file__),
        here / "population.py",
        here / "bench.py",
        here / "EXPOSURE.md",
        here / "BURSTS.md",
        here / "BALANCE.md",
        ASSET,
        MECHANICS_SOURCE / "contingency_body.py",
        MECHANICS_SOURCE / "somatic_body.py",
        kernel,
        kernel.parents[1] / "neuron.py",
        kernel.parents[1] / "network.py",
        Path(_paula_rust.__file__),
    ]
    for f in sources[:6]:
        shutil.copy(f, path)
    meta = {
        "bursts": bursts,
        "balanced": balanced,
        "python": sys.version,
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "trace": TRACE,
        "ticks": TICKS,
        "bitorder": "little",
        "provenance": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sources
        },
    }
    (path / "manifest.json").write_text(json.dumps(meta, indent=2))
    rows = []
    for seed in SEEDS:
        disconnected = {}
        fingerprint = None
        for edition in (0, 1):
            pop = develop(seed, bursts=bursts, balanced=balanced)
            digest = pop.fingerprint()
            if fingerprint is None:
                fingerprint = digest
                (path / f"graph-{seed}.json").write_bytes(pop.spec())
            if digest != fingerprint:
                raise ValueError("wiring entered neural development")
            m = plant()
            cable = Cable.attach(m.nu, seed, edition)
            start = (
                HOME
                + np.random.default_rng(seed + 11000).uniform(-0.6, 0.6, m.nu) * SPAN
            )
            scores = {}
            checks = CONDITIONS + (BURST_CUTS if bursts else ())
            for condition in checks + (BALANCE_CUTS if balanced else ()):
                data = record(pop, m, cable, start, condition)
                np.savez_compressed(
                    path / f"{seed}-{edition}-{condition}.npz",
                    **data,
                    start=start,
                    receptors=cable.receptors,
                    motors=cable.motors,
                )
                scores[condition] = statistics(pop, data)
                if condition == "intact":
                    motion = data["motor"]
                if condition in ("cut_sense", "cut_both"):
                    inner = np.unpackbits(data["packed"], axis=1, bitorder="little")[
                        :, pop.cells
                    ]
                    if condition in disconnected:
                        np.testing.assert_array_equal(disconnected[condition], inner)
                    disconnected[condition] = inner
                if condition == "cut_lateral":
                    isolated = data["motor"]
                if condition == "cut_both":
                    scores["cut_lateral"]["changed_motor_ticks"] = int(
                        (data["motor"] != isolated).any(1).sum()
                    )
                scores[condition]["vs_intact_motor_ticks"] = int(
                    (data["motor"] != motion).any(1).sum()
                )
                del data
            intact = scores["intact"]
            intact["changed_motor_ticks"] = scores["cut_sense"]["vs_intact_motor_ticks"]
            rows.append(
                {
                    "seed": seed,
                    "edition": edition,
                    "sha256": digest,
                    "conditions": scores,
                    "original": qualifies(intact),
                    "ready": qualifies(intact)
                    and (not bursts or bidirectional(intact)),
                }
            )
            print(
                seed,
                edition,
                rows[-1]["ready"],
                intact["travel"],
                round(intact["ratio"], 3),
                intact["clip"],
                intact["saturated"],
                intact["limit"],
                flush=True,
            )
    (path / "scores.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--bursts",
        action="store_true",
        help="Run the separate 01b experiment and its additional cuts",
    )
    mode.add_argument(
        "--balanced", action="store_true", help="Run 01c with the slow rate reference"
    )
    run(**vars(parser.parse_args()))
