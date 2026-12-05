"""Compile time of the fresh-record feedback family stays near-linear in the feedback count.

Each feedback reads its own fresh record (`M(0.01) 0` then `CX rec[-1] 1`, repeated): the target's certified
stabilizer is a parity over every earlier record's copy, one long row met by many short pivots in
CertifiedGroupPlanes::build_sparse (quadratic list merges before the heavy-row packing), and every fault
alternative was propagated forward through the whole gate list per chunk for the rotation records (before the
backward sensitivity pass). Measured best-of-3 compile times (s), exclusive host, F = 8k / 32k / 64k ops:
f636089 0.37 / 4.45 / 15.8 (64k/8k ratio 42); with the fixes 0.091 / 0.53 / 1.30 (ratio 14.3).

Relative criterion, immune to machine speed: 8x the feedback ops must cost < 24x the compile time (between the
two measured ratios). Best of 3 per size.
"""
import time

import xtim


def _circuit(n_fb):
    lines = ["R 0 1 2"]
    for _ in range(n_fb):
        lines += ["M(0.01) 0", "CX rec[-1] 1"]
    lines += ["M 2", "DETECTOR rec[-1]", "M 1", "OBSERVABLE_INCLUDE(0) rec[-1]"]
    return "\n".join(lines) + "\n"


def _compile_s(text):
    best = float("inf")
    for _ in range(3):
        t = time.perf_counter()
        xtim.compile_twirl_sampler(text, selfcheck=0)
        best = min(best, time.perf_counter() - t)
    return best


def test_fresh_record_feedback_compile_near_linear():
    small, big = 8_000, 64_000
    xtim.compile_twirl_sampler(_circuit(64), selfcheck=0)  # warm the import / first-call paths
    t_small = _compile_s(_circuit(small))
    t_big = _compile_s(_circuit(big))
    ratio = t_big / t_small
    assert ratio < 24.0, (
        f"compile time of {big} fresh-record feedback ops is {ratio:.1f}x that of {small} "
        f"({t_big:.3f} s vs {t_small:.3f} s): super-linear in the feedback count")
