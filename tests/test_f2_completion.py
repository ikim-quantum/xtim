"""F2: the ker(X) Lagrangian completion of the magic layer (build_parity_form, diagonalize_commuting_layer prefer_z)
against the pre-F2 general completion, reachable through the test seam TA.parity_form_general_completion(True), on
random small Clifford+T circuits with Y/Z-content terms, mid-circuit measurements, resets and feedback: the same
sampled bytes (dets, obs, decisions at two seeds) and the same refusals (type and message) on every circuit. The
completion changes the bare state's representation (the frame labelling: free indices, sigma keys, frame rows —
cpp/tests/test_lagrangian_completion.cpp has the invariants), never a sampled byte.
"""
import hashlib
import random
import warnings

import numpy as np
import pytest

import xtim
from xtim import _xtim_testapi as TA

from _public import public_sampler

CLIFFORD_1 = ["H", "S", "S_DAG", "X", "Y", "Z"]
CLIFFORD_2 = ["CX", "CZ"]


def random_circuit(rng):
    n = rng.randint(2, 6)
    lines = [f"R {' '.join(map(str, range(n)))}"]
    # start the magic wires on X / Y axes (H, or H then S), some stay on Z (a Z-content term, a constant phase)
    for q in range(n):
        r = rng.random()
        if r < 0.55:
            lines.append(f"H {q}")
        elif r < 0.8:
            lines.append(f"H {q}")
            lines.append(f"S {q}")
    n_t = rng.randint(1, 5)
    measured = 0
    for _ in range(rng.randint(2, 7)):
        kind = rng.random()
        if kind < 0.35:
            lines.append(f"{rng.choice(CLIFFORD_1)} {rng.randrange(n)}")
        elif kind < 0.6 and n >= 2:
            a, b = rng.sample(range(n), 2)
            lines.append(f"{rng.choice(CLIFFORD_2)} {a} {b}")
        elif kind < 0.85 and n_t > 0:
            q = rng.randrange(n)
            reps = rng.choice([1, 1, 1, 2, 3])          # T^3 / T^2 (= S, a Clifford) / T: unequal odd coefficients
            for _ in range(reps):
                lines.append(f"{'T' if rng.random() < 0.6 else 'T_DAG'} {q}")
            n_t -= 1
        elif kind < 0.93:
            q = rng.randrange(n)
            lines.append(f"M {q}")
            measured += 1
            if rng.random() < 0.5 and n >= 2:
                t = rng.choice([x for x in range(n) if x != q])
                lines.append(f"{rng.choice(['CX', 'CZ'])} rec[-1] {t}")   # feedback, possibly crossing the magic
            if rng.random() < 0.5:
                lines.append(f"R {q}")
                if rng.random() < 0.5:
                    lines.append(f"H {q}")
        else:
            q = rng.randrange(n)
            lines.append(f"RX {q}" if rng.random() < 0.5 else f"R {q}")
    basis = rng.choice(["M", "MX"])
    lines.append(f"{basis} {' '.join(map(str, range(n)))}")
    lines.append("DETECTOR rec[-1]")
    if n >= 2:
        lines.append("DETECTOR rec[-2]")
    lines.append(f"OBSERVABLE_INCLUDE(0) rec[-{rng.randint(1, n)}]")
    return "\n".join(lines) + "\n"


def run_route(text, general):
    """(digest of the sampled bytes, None) or (None, 'ExceptionType: message') on one completion route."""
    TA.parity_form_general_completion(bool(general))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = public_sampler(text)
            h = hashlib.sha256()
            for seed in (3, 11):
                out = s.sample(500, seed)
                for a in out:
                    arr = np.ascontiguousarray(np.asarray(a))
                    h.update(str(arr.dtype).encode() + str(arr.shape).encode() + arr.tobytes())
            return h.hexdigest(), None
    except Exception as e:  # noqa: BLE001 — the refusal itself is compared
        return None, f"{type(e).__name__}: {e}"
    finally:
        TA.parity_form_general_completion(False)


def test_random_circuits_same_bytes_both_completions():
    rng = random.Random(0xF2C0)
    accepted = refused = 0
    seen = set()
    for i in range(600):
        text = random_circuit(rng)
        if text in seen:
            continue
        seen.add(text)
        new, new_err = run_route(text, general=False)
        old, old_err = run_route(text, general=True)
        assert new_err == old_err, f"circuit {i}: refusal differs: new={new_err!r} old={old_err!r}\n{text}"
        if new_err is not None:
            refused += 1
            continue
        assert new == old, f"circuit {i}: sampled bytes differ between the completions\n{text}"
        accepted += 1
    # the routes agree on the refusals (both refuse, with the same message); the new route never refuses alone
    assert accepted >= 200, (accepted, refused)


def test_seam_is_off_by_default_and_changes_nothing_sampled():
    text = "R 0 1\nH 0 1\nT 0\nT_DAG 1\nCX 0 1\nMX 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n"
    a, _ = run_route(text, general=False)
    b, _ = run_route(text, general=True)
    assert a == b and a is not None
