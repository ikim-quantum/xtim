"""X7 M1: the hybrid FeedbackFold (sparse rows that switch to a bitset past ceil(M/64) entries, controls read in place,
one reusable accumulator) against the dd8cb2f dense fold kept as the oracle in the test API.

Every check is exact: fold of every single record, of random record sets (duplicates, out-of-range ids) and ctrl_sum of
random op selections, at the default switch and with the switch forced to all-dense, all-sparse, 1 and 3 entries.
Circuits: random Clifford+T feedback circuits, feedback chains (each corrected record controls the next correction,
so relabel rows grow to O(M)), teleportation wires, with record counts that are not multiples of 64.
"""
import random

import pytest

from xtim import _xtim_testapi as TA

pytestmark = pytest.mark.filterwarnings("ignore")

_ONE = ["H", "S", "S_DAG", "X", "Z", "T", "H", "S"]


def random_feedback_circuit(rng):
    n = rng.choice([2, 3, 4, 6])
    lines, meas = [], 0
    for _ in range(rng.randrange(20, 700)):
        r = rng.random()
        if r < 0.2:
            lines.append(f"{rng.choice(_ONE)} {rng.randrange(n)}")
        elif r < 0.35:
            a, b = rng.sample(range(n), 2)
            lines.append(f"{rng.choice(['CX', 'CZ'])} {a} {b}")
        elif r < 0.42:
            lines.append(f"{rng.choice(['DEPOLARIZE1(0.01)', 'X_ERROR(0.01)'])} {rng.randrange(n)}")
        elif r < 0.62:
            lines.append(f"{rng.choice(['M', 'MX', 'MR', 'M'])} {rng.randrange(n)}")
            meas += 1
        elif r < 0.67:
            lines.append(f"{rng.choice(['R', 'RX'])} {rng.randrange(n)}")
        elif meas:
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ'])} rec[-{rng.randrange(1, min(meas, 5) + 1)}] {rng.randrange(n)}")
    lines.append("M " + " ".join(str(q) for q in range(n)))
    meas += n
    k = min(3, meas)
    lines.append("OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[-{i}]" for i in range(1, k + 1)))
    return "\n".join(lines) + "\n"


def chain(M):
    L = ["R 0 1"]
    for j in range(M):
        q = j % 2
        L += [f"X_ERROR(0.001) {q}", f"MR {q}", f"CX rec[-1] {1 - q}", "DETECTOR rec[-1]"]
    return "\n".join(L) + "\n"


def teleport(M):
    L, cur = ["RX 0"], 0
    for h in range(M // 2):
        m, b = 1 + (2 * h) % 4, 2 + (2 * h) % 4
        if cur in (m, b):
            m, b = (m + 2) % 6, (b + 2) % 6
        L += [f"R {m} {b}", f"H {m}", f"CX {m} {b}", f"CX {cur} {m}", f"H {cur}", f"M {cur} {m}",
              f"CX rec[-1] {b}", f"CZ rec[-2] {b}"]
        cur = b
    L += [f"MX {cur}", "DETECTOR rec[-1]"]
    return "\n".join(L) + "\n"


def _check(text, queries=150, seed=1):
    r = TA._feedback_fold_oracle(text, queries, seed)
    assert r["mismatches"] == 0, r
    return r


@pytest.mark.parametrize("M", [1, 2, 63, 65, 67, 129, 200, 331])
def test_chain_matches_dense(M):
    r = _check(chain(M))
    assert r["ok"] and r["M"] == M


@pytest.mark.parametrize("M", [4, 66, 130, 202, 334])
def test_teleport_matches_dense(M):
    r = _check(teleport(M))
    assert r["ok"]


def test_chain_rows_go_dense_at_the_switch():
    # In a chain row j holds about j records: past ceil(M/64) entries the rows are bitsets at the default switch,
    # none are with the switch forced huge, every touched row is with the switch at 0.
    r = _check(chain(1000), queries=20)
    dflt, all_dense, one, three, all_sparse = r["dense_rows"]
    assert 0 < dflt < r["M"] and all_sparse == 0 and all_dense >= dflt and one >= three >= dflt
    assert r["snapshots"] == [0, 0, 0, 0, 0]          # a causal plan never changes a row after reading it


def test_random_feedback_circuits_match_dense():
    rng = random.Random(20261202)
    seen_ok = big = 0
    for i in range(150):
        r = _check(random_feedback_circuit(rng), queries=40, seed=i)
        seen_ok += bool(r["ok"]) and r["ops"] > 0
        big += r["M"] > 64 and r["M"] % 64 != 0
    assert seen_ok >= 50 and big >= 10
