"""Excluded positive controls for the reliability pathway. No physical inference."""
import argparse
import numpy as np

from formal.verify_persistence import verify_graph
from src.mirror import PERIOD, mirror
from src.mirror_audit import audit, ports, require

# Seed, admitted motor pair, earlier receptor impulses, final crossed pulse,
# (time, direction) of the first divergent starts.
CASES = (
    (9403, "first", ((625, 1, 4), (1513, 0, 5), (1969, 3, 7)), 2425, ((2624, 3), (2635, 2))),
    (9513, "second", ((169, 3, 7), (577, 0, 5), (1033, 0, 5), (1393, 1, 4)), 2353,
     ((2651, 0), (2658, 1))),
)


def witness(case, exchange=False, reference=False):
    """Test an electrically evoked reversal on the *other* motor pair."""
    seed, key, impulses, last, expected = CASES[case]
    x = np.zeros((2880, 9), np.float32)
    x[0, 8] = 1.
    for t, a, b in impulses:
        x[t, [a, b]] = 12.5
    x[last, 7 if exchange else 3] = 12.5
    trains = []
    for j, mode in enumerate(("only", "swapped")):
        variant = key+"_"+mode
        p = mirror(seed, variant)
        z = p.graph.compile().run(x, trace=ports(p))
        scan = audit(p, x, z.packed, z.trace)
        train = z.spikes(p.bout)
        t, a = expected[j ^ exchange]
        q = (t-10)//PERIOD
        require(scan.previous[q].tolist() == ([3, 5] if exchange else [5, 3]) and scan.return_path[q, a] and
                t in scan.starts and train[t, a] and a//2 != case, "failed crossed challenge")
        trains.append(train)
        if reference:
            for native in (True, False):
                verify_graph(p.graph, x.reshape(-1, PERIOD, 9), native, (seed, variant, exchange))
    t = expected[0][0]
    np.testing.assert_array_equal(trains[0][:t], trains[1][:t])
    require(not np.array_equal(trains[0][t], trains[1][t]), "no reversal")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("case", type=int, choices=range(2))
    cmd.add_argument("--exchange", action="store_true")
    args = cmd.parse_args()
    witness(args.case, args.exchange, True)
