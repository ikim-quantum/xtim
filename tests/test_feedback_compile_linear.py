"""Compile time stays near-linear in the feedback count when feedback-source resolution dominates.

Every `CX/CY/CZ rec[-k] q` is rewritten as coherent gates before compiling; resolving each op's source
measurement used to rescan the whole instruction stream (twice per op), so compile time grew
quadratically with the op count (32k ops: seconds, 64k: ~12 s on a d=13 memory). The rewrite now
resolves every op in one forward pass (resolve_all_feedback_sources).

Relative criterion, immune to machine speed: 4x the feedback ops must cost < 8x the compile time.
Best of 3 per size. Measured ratio (8k -> 32k ops): 4.4-4.6 on an exclusive host, 2.5-5.2 under 16-way
pytest load; 4.2.1 (quadratic) gives ~25. Threshold 8.

Scope: this covers feedback-SOURCE RESOLUTION; this circuit reuses one record. The fresh-record family (each
feedback reads its own record: the planes build and the rotation records) is
tests/test_fresh_record_compile_scaling.py.
"""
import time

import xtim


def _circuit(n_fb):
    # One measured control read by n_fb feedback ops (an even count: net identity on qubit 1), so the
    # instruction stream is dominated by the feedback itself and the quadratic term is fully exposed.
    lines = ["R 0 1", "X_ERROR(0.01) 0 1", "M 0"]
    lines += ["CX rec[-1] 1"] * n_fb
    lines += ["M 1", "DETECTOR rec[-1]"]
    return "\n".join(lines) + "\n"


def _compile_s(text):
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        xtim.compile_twirl_sampler(text, selfcheck=0)
        best = min(best, time.perf_counter() - t)
    return best


def test_feedback_compile_near_linear():
    small, big = 8_000, 32_000
    xtim.compile_twirl_sampler(_circuit(64), selfcheck=0)  # warm the import / first-call paths
    t_small = _compile_s(_circuit(small))
    t_big = _compile_s(_circuit(big))
    ratio = t_big / t_small
    assert ratio < 8.0, (
        f"compile time of {big} feedback ops is {ratio:.1f}x that of {small} "
        f"({t_big:.3f} s vs {t_small:.3f} s): super-linear in the feedback count")
