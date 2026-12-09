"""F4: detector_determinism's setup at the size of what it reads, each piece held to the pre-F4 route kept as its oracle.

* (a) detector_determinism / expectation_frame_check build their class-check propagation table in the sparse forms
  (no walk index when no atom is walked); seam 'a' = the pre-F4 dense build.
* (b) build_feedback_plan reads its probe atoms sparsely, over their support; seam 'b' = the pre-F4 dense route.
* (c) the propagation table walk's gate-position index holds each wire in its smaller form (block-sparse (word, mask)
  pairs or a bitset, an exact size comparison); seam 'c' = the dense n x ceil(|gates| / 64) index.

Every comparison is exact: the results of detector_determinism, expectation_frame_check and export_dem (plain and
decomposed) field for field (doubles bitwise, refusals by message), the feedback plans field for field, the tables
atom for atom.
"""
import glob
import os
import random

import pytest

from xtim import _xtim_testapi as TA

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _explicit_exact():
    """export_dem is an explicit exact entry (J-b1 P13); the route diffs call it through the test API."""
    from xtim._exact_scope import explicit_exact
    with explicit_exact():
        yield
HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = sorted(glob.glob(os.path.join(HERE, "data", "*.stim")) +
                glob.glob(os.path.join(HERE, "..", "examples", "**", "*.stim"), recursive=True) +
                glob.glob(os.path.join(HERE, "..", "benchmarks", "**", "*.stim"), recursive=True))
IDS = [os.path.relpath(p, os.path.join(HERE, "..")) for p in CORPUS]

_ONE = ["H", "S", "S_DAG", "X", "Z", "T", "T_DAG", "H", "S"]


def random_circuit(rng):
    """A small Clifford+T circuit with noise, M / MX / MR, resets, CX / CY / CZ rec feedback, detectors and
    OBSERVABLE_INCLUDEs (adaptq's DECISION -> OBSERVABLE_INCLUDE form)."""
    n = rng.choice([2, 3, 4, 6, 8])
    lines, meas = [], 0
    for _ in range(rng.randrange(10, 80)):
        r = rng.random()
        if r < 0.25:
            lines.append(f"{rng.choice(_ONE)} {rng.randrange(n)}")
        elif r < 0.45:
            a, b = rng.sample(range(n), 2)
            lines.append(f"{rng.choice(['CX', 'CZ', 'CX', 'CZ', 'CS'])} {a} {b}")
        elif r < 0.47 and n >= 3:
            a, b, c = rng.sample(range(n), 3)
            lines.append(f"CCZ {a} {b} {c}")
        elif r < 0.55:
            lines.append(f"{rng.choice(['DEPOLARIZE1(0.01)', 'X_ERROR(0.01)', 'Z_ERROR(0.02)'])} {rng.randrange(n)}")
        elif r < 0.70:
            lines.append(f"{rng.choice(['M', 'MX', 'MR', 'M'])} {rng.randrange(n)}")
            meas += 1
        elif r < 0.75:
            lines.append(f"{rng.choice(['R', 'RX'])} {rng.randrange(n)}")
        elif r < 0.88 and meas:
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ'])} rec[-{rng.randrange(1, min(meas, 4) + 1)}] "
                         f"{rng.randrange(n)}")
        elif r < 0.95 and meas >= 2:
            k = min(rng.randrange(1, 3), meas)
            lines.append("DETECTOR " + " ".join(f"rec[-{i}]" for i in rng.sample(range(1, min(meas, 6) + 1), k)))
    lines.append("M " + " ".join(str(q) for q in range(n)))
    meas += n
    for o in range(rng.randrange(1, 4)):
        k = min(rng.randrange(1, 4), meas)
        lines.append(f"OBSERVABLE_INCLUDE({o}) " + " ".join(f"rec[-{i}]" for i in rng.sample(range(1, min(meas, 8) + 1), k)))
    return "\n".join(lines) + "\n"


def _read(path):
    return open(path).read()


@pytest.mark.parametrize("path", CORPUS, ids=IDS)
def test_routes_identical_corpus(path):
    text = _read(path)
    for old in ("a", "b", "c", "abc"):
        assert TA._f4_route_diff(text, old) == "", (old, TA._f4_route_diff(text, old))


@pytest.mark.parametrize("path", CORPUS, ids=IDS)
def test_walk_index_and_plan_corpus(path):
    # No skip: each route's exception is caught inside the test API and compared (a new-route-only throw is a
    # mismatch); the shared parse / normalize / coherentize prelude accepts every corpus circuit.
    text = _read(path)
    for normalized in (False, True):
        res = TA._walk_index_diff(text, normalized)
        assert res["mismatches"] == 0, (normalized, res)
        rep = TA._walk_index_report(text, normalized)
        assert rep["rule_violations"] == 0 and rep["bytes"] <= rep["dense_bytes"], rep
        assert rep["list_wires"] + rep["bitset_wires"] == rep["n"], rep
    res = TA._feedback_plan_route_diff(text)
    assert res["mismatches"] == 0, res


def test_routes_identical_random():
    rng = random.Random(0xF4C0)
    tot = {"circuits": 0, "plans": 0, "ops": 0, "rejected": 0, "refused": 0, "tables": 0}
    for _ in range(400):
        text = random_circuit(rng)
        assert TA._f4_route_diff(text, "abc") == "", (text, TA._f4_route_diff(text, "abc"))
        assert TA._f4_route_diff(text, "c") == "", text
        res = TA._walk_index_diff(text, True)       # no skip: per-route exceptions are compared inside the API
        plan = TA._feedback_plan_route_diff(text)
        tot["refused"] += res["refused"]
        assert res["mismatches"] == 0, (text, res)
        assert plan["mismatches"] == 0, (text, plan)
        tot["circuits"] += 1
        tot["tables"] += res["tables"]
        for k in ("plans", "ops", "rejected"):
            tot[k] += plan[k]
    # accepted plans with ops occur, and refused ones (the refusals are dense in the feedback-oracle family below)
    assert tot["circuits"] > 300 and tot["ops"] > 500 and tot["rejected"] >= 1, tot


def test_walk_index_feedback_oracle_family():
    """test_feedback_oracle's random family (CS / CCZ crossings, Y feedback, noise between) through (b) and (c)."""
    from test_feedback_oracle import _random_feedback_circuit
    rng = random.Random(0xF4C1)
    rejected = ops = 0
    for _ in range(300):
        text = _random_feedback_circuit(rng, rng.choice([2, 3, 5, 8]), rng.randrange(10, 70))
        plan = TA._feedback_plan_route_diff(text)  # no skip: per-route exceptions are compared inside the API
        res = TA._walk_index_diff(text, False)
        assert plan["mismatches"] == 0 and res["mismatches"] == 0, (text, plan, res)
        rejected += plan["rejected"]
        ops += plan["ops"]
    assert rejected > 5 and ops > 300, (rejected, ops)


def test_walk_index_both_forms_occur_and_scale():
    """A long circuit on many wires: most wires are touched by few gates (lists), a few by most gates (bitsets); the
    index is the per-wire minimum, far below the dense n x ceil(|gates| / 64) words."""
    n, lines = 3000, []
    rng = random.Random(7)
    for layer in range(400):
        lines.append(f"CX 0 {rng.randrange(1, n)}")               # wire 0: one gate per layer -> a bitset wire
        lines.append(f"CZ 1 {rng.randrange(2, n)}")
        lines.append(f"H {rng.randrange(2, n)}")
        if layer % 50 == 0:
            lines.append(f"T {rng.randrange(n)}")
            lines.append(f"X_ERROR(0.01) {rng.randrange(n)}")
    lines.append("M " + " ".join(str(q) for q in range(n)))
    text = "\n".join(lines) + "\n"
    rep = TA._walk_index_report(text, False)
    assert rep["rule_violations"] == 0, rep
    assert rep["list_wires"] > 0 and rep["bitset_wires"] > 0, rep
    assert rep["bytes"] * 20 < rep["dense_bytes"], rep
    assert TA._walk_index_diff(text, False)["mismatches"] == 0


def test_determinism_class_check_refusal_identical():
    """A circuit the class check refuses (an X error crossing T then H): the same rejection on both routes."""
    text = "R 0\nX_ERROR(0.1) 0\nT 0\nH 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    assert TA._f4_route_diff(text, "abc") == ""
