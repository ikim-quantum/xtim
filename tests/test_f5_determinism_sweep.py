"""F5: detector_determinism reads every detector / observable parity through export_dem's prefetched sweep (sparse
seeds over each channel's relabeled odd record set, one backward U.sweep, the sparse Born read), held to the pre-F5
per-channel dense reads (an O(M) inclusion fill, a dense Pauli(n), framed_expectation) kept as the oracle route behind
the test seam g_determinism_dense_reads. Every result field is compared, doubles bitwise, exceptions by message.
"""
import glob
import os
import random

import pytest

from xtim import _xtim_testapi as TA

from test_f4_determinism_routes import random_circuit

pytestmark = pytest.mark.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = sorted(glob.glob(os.path.join(HERE, "data", "*.stim")) +
                glob.glob(os.path.join(HERE, "..", "examples", "**", "*.stim"), recursive=True) +
                glob.glob(os.path.join(HERE, "..", "benchmarks", "**", "*.stim"), recursive=True))
IDS = [os.path.relpath(p, os.path.join(HERE, "..")) for p in CORPUS]


@pytest.mark.parametrize("path", CORPUS, ids=IDS)
def test_reads_identical_corpus(path):
    text = open(path).read()
    assert TA._f5_determinism_diff(text) == ""


def test_reads_identical_random():
    rng = random.Random(0xF5C0)
    for _ in range(400):
        text = random_circuit(rng)
        assert TA._f5_determinism_diff(text) == "", text


def test_reads_identical_feedback_family():
    """test_feedback_oracle's family: CS / CCZ crossings, Y feedback, noise between (relabel-then-seed with feedback)."""
    from test_feedback_oracle import _random_feedback_circuit
    rng = random.Random(0xF5C1)
    for _ in range(300):
        text = _random_feedback_circuit(rng, rng.choice([2, 3, 5, 8]), rng.randrange(10, 70))
        assert TA._f5_determinism_diff(text) == "", text


EDGE = [
    # the empty parity (constant +1), a duplicated record (cancels), a gauge detector, a negated read
    "R 0 1\nH 0\nM 0 !1\nDETECTOR rec[-1] rec[-1]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(2) rec[-1]\n",
    # Y / X reads (X support: the Born Case B), an observable gap (NaN parity)
    "R 0 1 2\nH 0\nS 0\nCX 0 1\nMY 0\nMX 1\nM 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(3) rec[-1] rec[-2]\n",
    # magic: T then a Z read (Case A over a free generator), T then an X read (Case B)
    "R 0 1\nH 0 1\nT 0 1\nH 1\nM 0\nMX 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1] rec[-2]\n",
    # classical feedback folded into the record sets
    "R 0 1\nH 0\nM 0\nCX rec[-1] 1\nM 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
]


@pytest.mark.parametrize("text", EDGE)
def test_reads_identical_edges(text):
    assert TA._f5_determinism_diff(text) == ""
