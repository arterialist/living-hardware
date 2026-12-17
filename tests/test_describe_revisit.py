"""A5a supplements retain direction, missingness and both mechanical panels."""
import csv
import gzip
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts.describe_revisit import DOSES, EFFECTS, FIELDS, branches, export, nominal, tables
from scripts.initiative_effect import leads
from scripts.revisit_plan import Life, cluster


def test_export_is_deterministic_and_refuses_extra_fields(tmp_path):
    for out in (tmp_path/"a", tmp_path/"b"):
        with tables(out) as add:
            add("row", seed=999, vector=[None, 3], rate=np.float64(.125))
        target = out/"row.tsv.gz"
        catalog = json.loads((out/"tables.json").read_bytes())["row"]
        assert catalog["rows"] == 1 and catalog["sha256"] == sha256(target.read_bytes()).hexdigest()
        with gzip.open(target, "rt") as f:
            assert list(csv.DictReader(f, delimiter="\t")) == [
                {"seed": "999", "vector": "[null,3]", "rate": "0.125"}]
    assert (tmp_path/"a/row.tsv.gz").read_bytes() == (tmp_path/"b/row.tsv.gz").read_bytes()
    with pytest.raises(ValueError, match="column mismatch"):
        with tables(tmp_path/"corrupt") as add:
            add("r", x=0)
            add("r", y=0)


def test_nominal_route_uses_physical_cable_at_switch():
    c = cluster(23)
    job = Life("intact", "XYX", "identical")
    x = [int(k // 2 == 0) for k, _ in leads(c.wiring)]
    for t, code in ((c.boundaries[0]-1, 2), (c.boundaries[0], -2), (c.boundaries[1], 2)):
        assert nominal(dict(t=t, counts=x+[33]), job, c) == code


def test_keep_calendar_and_onset_at_same_tick_separate():
    x = dict(anchor=np.array([[57, 3, 25, 193], [57, -1, 25, 193]]),
             measures=np.zeros((2, 10, len(FIELDS))), effects=np.zeros((2, 10, len(EFFECTS))),
             angles=np.zeros((2, 10, 4)), outcomes=np.zeros((2, 10, 4)))
    rows = []
    x["measures"][0, 2, 0] = 16
    x["effects"][1, 7, 0] = 128

    def save(name, **fields):
        assert name == "mechanical"
        rows.append(fields)
    branches(save, 999, Life("intact", "XYX"), x)
    assert [r["dose"] for r in rows] == list(DOSES)*2
    assert rows[2]["candidate"] == 3 and rows[2]["steps"] == 16
    assert rows[17]["candidate"] == -1 and rows[17]["active_rows"] == 128
    x["effects"] = x["effects"][:, :-1]
    with pytest.raises(ValueError, match="trial order"):
        branches(save, 999, Life("intact", "XYX"), x)


def test_refuse_score_failure_or_mismatch(tmp_path):
    for name in ("score1", "score2"):
        (tmp_path/name).mkdir()
        (tmp_path/name/"score.json").write_text(name)
    with pytest.raises(ValueError, match="different scoring"):
        export(tmp_path, tmp_path/"out")
    (tmp_path/"score1/failure.txt").touch()
    with pytest.raises(ValueError, match="failed scoring"):
        export(tmp_path, tmp_path/"out")
