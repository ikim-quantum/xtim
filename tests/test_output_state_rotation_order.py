"""rs-audit E6 (REVIEW-A M2): output_state's rotation list in 4.4.0's order. The zero-bare-state analysis (a57ed8d)
uses other support coordinates, which reordered the (commuting) rotations on 1 of 2000 random circuits (os343:
[Z2*Z4, Z4*Z5, Z2*Z5] for 4.4.0's [Z4*Z5, Z2*Z5, Z2*Z4]); an output state with two or more rotations is now 4.4.0's
analysis. The expected dict is the aedf8c5 build's output (REVIEW-A's recorded run)."""
from xtim import _xtim

OS343 = "R 0\nR 1\nR 2\nRX 3\nRX 4\nRX 5\nCS 4 2\nT_DAG 1\nT 2\nCS 4 5\nMY 0\nMX 1\nCZ rec[-1] 2\n"
AEDF8C5 = {"clifford_paulis": [("X4", 1), ("X5", 1)], "pauli_stabilizers": [("X3", 1), ("Z2", 1)],
           "rotations": [("Z4*Z5", -1), ("Z2*Z5", 1), ("Z2*Z4", 1)]}


def test_os343_rotation_order_is_aedf8c5s():
    got = _xtim.output_state(OS343, [2, 3, 4, 5])
    assert {k: [tuple(x) for x in v] for k, v in got.items()} == AEDF8C5


def test_os343_noisy_same_state():
    noisy = OS343.replace("T 2\n", "T 2\nDEPOLARIZE1(0.01) 1 2\n")
    got = _xtim.output_state(noisy, [2, 3, 4, 5])
    assert {k: [tuple(x) for x in v] for k, v in got.items()} == AEDF8C5
