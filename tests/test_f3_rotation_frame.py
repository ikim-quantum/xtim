"""F3: build_pauli_rotation_form's InverseFrame on sparse rows — the same operators, no dense N x N.

The rotation form conjugates every magic generator into the |0> frame, P = C^-1 . Q . C, through an incrementally
synced frame of the 2n images C^-1 X_q C / C^-1 Z_q C. Before F3 those images were 2n dense n-bit Paulis (N^2/2
bytes: 7 GB at windowed surface d = 13, the whole remaining compile peak after F2). F3 stores every image by its
support (SparsePauli) unless the row's sparse bytes would exceed the dense row's bytes — an exact size comparison
per row, no constant — and syncs / multiplies the rows with the S2-T1 kernels, each bit-identical to its dense
routine. A Pauli i^phase X^x Z^z is a unique representation, so every image (bits AND phase) and hence every byte
of the form is identical by construction; this file proves it against the two ORACLES kept in the engine: the
pre-F3 dense frame (verbatim, route "dense") and the 3.1.8 per-gate backward walk (route "walk"), on the corpus,
F2's random Clifford+T family (its seed and a new one), every Clifford kind, and circuits whose rows cross the
storage rule both ways. `_xtim._rotation_frame_rows` reports the rows' representation (and what they allocate: the
rows are right-sized, capacity == payload) for the rule's own check, from a build that syncs nothing else.
"""
import glob
import pathlib
import random

import pytest

from _private import PRIVATE_CORPUS  # noqa: E402
from xtim import _xtim

import test_f2_completion as f2  # the 600-circuit random family (mid-circuit M, feedback, resets, T^k)
import test_rotation_form_oracle as rfo  # the raw random-circuit generator (every Clifford kind, CS / CCZ / CH)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = sorted(
    glob.glob(str(ROOT / "examples" / "*.stim"))
    + glob.glob(str(ROOT / "tests" / "data" / "*.stim")) + PRIVATE_CORPUS
    + glob.glob(str(ROOT / "benchmarks" / "*.stim"))
)


def _diff(text, normalize, walk=True):
    diff, checked, frame, nterms = _xtim._rotation_form_oracle_diff(text, normalize=normalize, walk=walk)
    assert diff == "", f"first difference: {diff}\n{text if len(text) < 4000 else ''}"
    assert frame == checked, f"{checked - frame} of {checked} generators fell back to the walk"
    return checked


def _rows(text, normalize):
    r = _xtim._rotation_frame_rows(text, normalize=normalize)
    # the storage rule: a row is dense iff its sparse bytes exceed the dense row's; the sum is then bounded by
    # the dense frame's bytes, and never a dense N x N when the rows are narrow
    assert r["rule_violations"] == 0, r
    assert r["rows_dense"] + r["rows_sparse"] in (0, 2 * r["n"]), r
    assert r["row_bytes"] <= r["dense_bytes"], r
    # the rows are right-sized: what their vectors allocate is exactly the payload (no capacity circulates)
    assert r["capacity_bytes"] == r["row_bytes"], r
    return r


@pytest.mark.parametrize("normalize", [True, False], ids=["normalized", "raw"])
@pytest.mark.parametrize("path", CORPUS, ids=lambda p: pathlib.Path(p).name)
def test_corpus_sparse_frame_equals_dense_frame_and_walk(path, normalize):
    text = pathlib.Path(path).read_text()
    try:
        checked = _diff(text, normalize=normalize)
    except ValueError:
        pytest.skip("normalize refuses this circuit")
    r = _rows(text, normalize)
    if checked:
        assert r["rows_dense"] + r["rows_sparse"] == 2 * r["n"]


@pytest.mark.parametrize("seed", [0xF2C0, 0xF3C0], ids=["f2-seed", "new-seed"])
def test_f2_random_family_same_rotation_form(seed):
    """F2's family (tests/test_f2_completion.py: 2-6 qubits, T / T_DAG / T^3 on X-, Y-, Z-axis wires, mid-circuit M
    with CX/CZ rec[-1] feedback, R/RX resets): the whole form on the sparse frame equals the dense frame's and the
    walk's, on the production input (normalized) and on the raw stream."""
    rng = random.Random(seed)
    seen = set()
    accepted = total = 0
    for _ in range(600):
        text = f2.random_circuit(rng)
        if text in seen:
            continue
        seen.add(text)
        total += _diff(text, normalize=False)
        _rows(text, normalize=False)
        try:
            total += _diff(text, normalize=True)
        except ValueError:
            continue
        _rows(text, normalize=True)
        accepted += 1
    assert accepted >= 200 and total > 1000, (accepted, total)


def test_raw_random_family_new_seed():
    """test_rotation_form_oracle's raw generator (every Clifford kind incl. SQRT_X / ISWAP / CXSWAP, CS / CCZ / CH,
    Cliffords after the magic) on a seed that file does not use."""
    rng = random.Random(0xF3)
    total = 0
    for seed in range(600):
        n = rng.randint(2, 40) if seed % 3 else rng.randint(3, 8)
        text = rfo._random_circuit(rng, n, rng.randint(1, 6 * n + 10))
        total += _diff(text, normalize=False)
        _rows(text, normalize=False)
    assert total > 8000, total


def _scrambled(rng, n, gates, magic_every):
    """A Clifford prefix that spreads the images (random CX / CZ / H / S on n wires) with T gates interleaved, so
    the frame is synced in pieces and rows are read while others keep growing."""
    lines = []
    for i in range(gates):
        r = rng.random()
        if r < 0.5:
            a, b = rng.sample(range(n), 2)
            lines.append(f"{rng.choice(['CX', 'CZ'])} {a} {b}")
        else:
            lines.append(f"{rng.choice(['H', 'S', 'S_DAG', 'X', 'Y', 'Z'])} {rng.randrange(n)}")
        if magic_every and i % magic_every == magic_every - 1:
            lines.append(f"T {rng.randrange(n)}")
    for q in range(n):
        lines.append(f"T {q}")
    lines.append("M " + " ".join(map(str, range(n))))
    return "\n".join(lines) + "\n"


def test_rows_cross_the_storage_rule_both_ways():
    """Rows that exceed the dense row's bytes are held dense (products of mixed dense / sparse operands), rows that do
    not stay sparse; on each circuit every image still equals both oracles. Over the set both kinds occur, and a
    local circuit (no scrambling) keeps every row sparse."""
    rng = random.Random(0xF3A)
    dense_seen = sparse_seen = 0
    for n, gates, every in [(8, 6, 0), (8, 30, 4), (12, 60, 7), (12, 200, 0), (70, 400, 25), (130, 900, 40),
                            (200, 2500, 0)]:
        text = _scrambled(rng, n, gates, every)
        _diff(text, normalize=False)
        r = _rows(text, normalize=False)
        assert r["rows_dense"] + r["rows_sparse"] == 2 * n, r
        dense_seen += r["rows_dense"]
        sparse_seen += r["rows_sparse"]
    assert dense_seen > 0 and sparse_seen > 0, (dense_seen, sparse_seen)
    # a local circuit: a depth-2 CX brickwork (every image has weight <= 4) with a T on every wire; n = 300 has
    # 5 words, so the rule's threshold is weight 20: every row stays sparse. (A CX LADDER is not local:
    # C^-1 Z_k C = Z_0 ... Z_k, weight k + 1 — its rows legitimately cross the rule.)
    n = 300
    lines = ([f"CX {q} {q + 1}" for q in range(0, n - 1, 2)] + [f"CX {q} {q + 1}" for q in range(1, n - 1, 2)]
             + [f"T {q}" for q in range(n)] + ["M " + " ".join(map(str, range(n)))])
    text = "\n".join(lines) + "\n"
    _diff(text, normalize=False)
    r = _rows(text, normalize=False)
    assert r["rows_dense"] == 0 and r["rows_sparse"] == 2 * n, r
    assert r["row_bytes"] < r["dense_bytes"] / 4, r


@pytest.mark.parametrize("pre", ["", "H", "S", "H S", "S H", "S_DAG H", "H S_DAG", "SQRT_X"])
@pytest.mark.parametrize("cliff", ["X", "Y", "Z", "H", "S", "S_DAG", "CX", "CZ"])
def test_every_clifford_kind(cliff, pre):
    """Each gate's row update (every generator image of every Clifford kind the frame syncs), with every basis
    prefix, before every magic kind on both orientations."""
    lines = []
    for g in pre.split():
        lines.append(f"{g} 0 1")
    for a, b in [(0, 1), (1, 0)]:
        lines.append(f"{cliff} {a}" if cliff not in ("CX", "CZ") else f"{cliff} {a} {b}")
        for m in ["T 0", "T_DAG 1", "CS 0 1", "CH 0 1", "CH 1 0", "CCZ 0 1 2"]:
            lines.append(m)
        lines.append(f"{cliff} {b}" if cliff not in ("CX", "CZ") else f"{cliff} {b} {a}")
    text = "\n".join(lines) + "\nM 0 1 2\n"
    assert _diff(text, normalize=False) > 0
    _rows(text, normalize=False)


def test_walk_route_is_the_pre_f3_oracle_and_distinct_from_the_frames():
    """The seam exposes three routes; `walk=False` still compares the two frames (the big programs, where the
    per-gate walk is out of reach)."""
    text = "H 0\nCX 0 1\nS 1\nT 1\nCZ 1 2\nT 0\nT 2\nM 0 1 2\n"
    assert _diff(text, normalize=False, walk=True) == 3
    assert _diff(text, normalize=False, walk=False) == 3
    assert _xtim._rotation_form_build_seconds(text, normalize=False, route="dense") >= 0.0
    assert _xtim._rotation_form_build_seconds(text, normalize=False, route="sparse") >= 0.0
    assert _xtim._rotation_form_build_seconds(text, normalize=False, route="walk") >= 0.0
    with pytest.raises(ValueError):
        _xtim._rotation_form_build_seconds(text, normalize=False, route="dense-or-sparse")
