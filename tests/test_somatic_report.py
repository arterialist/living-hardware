"""Reject incomplete A1 control records even if an aggregate looks plausible."""
from copy import deepcopy
from io import BytesIO
import sys
import unittest

import mujoco
import numpy as np
from scripts.summarize_somatic import ANCHORS, FORKS, compare_case, hashes, verify_source


class ReportTests(unittest.TestCase):
    def test_validate_summary(self):
        raw = dict(branch_turn=np.array(FORKS), packed=np.array([0, 1], np.uint8))
        expected = dict(forks=dict(samples=len(FORKS)),
                        paired=[dict(turn=t, first_motor=7) for t in ANCHORS])
        trial = dict(wall=1., cpu=.5, rss=100, **expected)

        def validate(record, data):
            archive = BytesIO()
            np.savez(archive, **data)
            archive.seek(0)
            with np.load(archive, allow_pickle=False) as z:
                compare_case(record, z, raw, expected, "intact")
        validate(trial, raw)
        wrong = deepcopy(trial)
        wrong["paired"][1]["first_motor"] = 0
        for bad in (dict(trial, paired=[]), dict(trial, forks=dict(samples=0)),
                    wrong, dict(trial, cpu=True)):
            with self.assertRaises((ValueError, AssertionError)):
                validate(bad, raw)
        for arrays in ({"branch_turn": raw["branch_turn"]},
                       dict(raw, branch_turn=np.roll(raw["branch_turn"], 1)),
                       dict(raw, packed=1-raw["packed"])):
            with self.assertRaises((ValueError, AssertionError)):
                validate(trial, arrays)

    def test_provenance(self):
        manifest = dict(machine="fixture", sources=hashes(), python=sys.version,
                        mujoco=mujoco.__version__, numpy=np.__version__)
        verify_source(manifest)
        for bad in (dict(manifest, sources={}), dict(manifest, machine=None),
                    dict(manifest, sources=dict(manifest["sources"], extra=None))):
            with self.assertRaises(ValueError):
                verify_source(bad)


if __name__ == "__main__":
    unittest.main()
