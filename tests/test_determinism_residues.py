"""rs-audit E4 (REVIEW-A I3): detector_determinism returns aedf8c5's values. 3b690b4 snapped |v| < 1e-12 to 0.0 (an
output change inside a perf commit, on 12-15 % of random circuits: e.g. code_switching_rate's observable parity
0x1p-51 became 0x0p+0), and its algebraic fast path wrote exact zeros for gauge columns. A gauge column's value is
the bare state's Born sum, rounding residue included; tests/data/determinism_residues_aedf8c5.json holds four circuits
whose aedf8c5 values carry such residues (the reviewer's recorded aedf8c5 outputs, float.hex)."""
import json
from pathlib import Path

import pytest

from xtim import _xtim

CASES = json.loads((Path(__file__).parent / "data" / "determinism_residues_aedf8c5.json").read_text())


def _hex(v):
    return None if v is None or v != v else float(v).hex()


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_determinism_values_are_aedf8c5s(case):
    r = _xtim.detector_determinism(case["text"])
    assert r["ok"]
    assert [_hex(v) for v in r["detector_parity"]] == case["detector_parity"]
    assert [_hex(v) for v in r["observable_parity"]] == case["observable_parity"]
    assert list(r["deterministic_detectors"]) == case["deterministic_detectors"]
    assert list(r["gauge_detectors"]) == case["gauge_detectors"]


def test_cases_carry_residues():
    vals = [v for c in CASES for v in c["detector_parity"] + c["observable_parity"] if v]
    assert any(v not in ("0x0.0p+0", "-0x0.0p+0") and abs(float.fromhex(v)) < 1e-12 for v in vals)
