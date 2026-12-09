"""rs-audit E3 (REVIEW-A I2): erasure=True writes each Clifford coset's generator rows; their basis must be aedf8c5's.
The algebraic plain-DEM route (8306c1a) built the coset from law_into's coins (the same span, another basis): 12 of the
reviewer's 1800 T-sandwich circuits printed other generators (e.g. `| D0 L0 | L0 L2` for aedf8c5's `| D0 L2 | L0 L2`).
erasure=True now takes the ordinary route. tests/data/dem_erasure_basis_aedf8c5.json: 8 of those circuits with the
aedf8c5 build's erasure DEM text (the reviewer's recorded outputs)."""
import json
from pathlib import Path

import pytest

import xtim

CASES = json.loads((Path(__file__).parent / "data" / "dem_erasure_basis_aedf8c5.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_erasure_generators_are_aedf8c5s(case):
    assert xtim.Circuit(case["text"]).detector_error_model_text(erasure=True) == case["erasure_dem"]


def test_cases_have_erasure_lines():
    assert len(CASES) == 8
    assert all("erasure[clifford:" in c["erasure_dem"] for c in CASES)
