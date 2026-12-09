"""Fresh-record feedback chains with T: the deferred superposition's anticommuting reads (χ > 1).

Each unit measures qubit 0 in a random basis (a fresh random record), feeds it forward as ``CX rec[-1]`` or
``CZ rec[-1]`` onto qubit 1 or 2, and every few units a ``T`` lands on qubit 1 or 2. The compile-time noiseless
reference runs on the deferred circuit: every T on a wire that took an X correction from a random record doubles
the branch count χ, and every record read is an anticommuting read of that superposition
(framed_measure_anticommuting_general). With χ survivors and F free rows, each survivor's dual image is the ordered
product of the F+1 generator images (the free X rows and the read's stabilizer row) — the reads cost
O(F·N·W + χ·F·W) instead of O(χ·N·W). Bitwise equality with the per-survivor scan is the C++ oracle test
(cpp/tests/test_framed_kernels.cpp, test_linear_dual_image_against_reference); this file checks the detector /
observable statistics and the compile time on the circuit family that needed it.

REFERENCES (no xtim code): qubits 1 and 2 stay in Z eigenstates (the feedbacks are X flips and Z phases), so each T
is a phase on orthogonal record branches and the record law equals that of the same circuit with every T dropped —
a Clifford circuit, sampled by stim. Each qubit's final Z read XOR the (reported) records that X-flipped it is a
detector: a read error flips the record and the feedback alike, so only the DEPOLARIZE1 on that wire fires it, at
the closed-form rate (1 - (1 - 4p/3)^k) / 2 for k such channels.
"""
import random
import time

import numpy as np
import pytest

import xtim


def _chain(n_units, n_t, seed, p=0.01, t_gates=True):
    r = random.Random(seed)
    tpos = {int((i + 0.5) * n_units / n_t) for i in range(n_t)}
    lines = ["R 0 1 2"]
    flips = {1: [], 2: []}            # record indices (0-based) that X-flipped each wire
    n_dep = {1: 0, 2: 0}              # DEPOLARIZE1 channels on each wire
    m = 0
    for u in range(n_units):
        lines.append(f"{r.choice(['M', 'MX', 'MR'])}({p}) 0")
        g, q = r.choice(["CX", "CZ"]), r.choice([1, 2])
        lines.append(f"{g} rec[-1] {q}")
        if g == "CX":
            flips[q].append(m)
        m += 1
        if p and r.random() < 0.1:
            q = r.randrange(3)
            lines.append(f"DEPOLARIZE1({p}) {q}")
            if q:
                n_dep[q] += 1
        if t_gates and u in tpos:
            lines.append(f"T {1 + (u % 2)}")
    lines.append("M 1 2")
    m += 2
    for k, q in enumerate((1, 2)):
        own = m - 2 + k
        lines.append("DETECTOR " + " ".join(f"rec[{i - m}]" for i in flips[q] + [own]))
    lines += ["OBSERVABLE_INCLUDE(0) rec[-2]", "OBSERVABLE_INCLUDE(1) rec[-1]"]
    return "\n".join(lines) + "\n", n_dep


def _xtim_bits(text, shots, seed):
    out = xtim.compile_twirl_sampler(text, selfcheck=0).sample(shots, seed=seed)
    dets, obs = (out.dets, out.obs) if hasattr(out, "dets") else out[:2]
    unpack = lambda a: np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder="little")[:, :2]
    return unpack(dets), unpack(obs)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_t_chain_detector_rates_closed_form(seed):
    p, shots = 0.01, 200_000
    text, n_dep = _chain(120, 6, seed, p=p)
    dets, _ = _xtim_bits(text, shots, seed=7)
    for k, q in enumerate((1, 2)):
        want = (1 - (1 - 4 * p / 3) ** n_dep[q]) / 2
        got = dets[:, k].mean()
        assert abs(got - want) < 6 * np.sqrt(want * (1 - want) / shots) + 1e-4, (q, got, want)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_t_chain_matches_stim_on_the_t_free_circuit(seed):
    stim = pytest.importorskip("stim")   # optional (the [decode] / [dev] extra): the stim reference
    text, _ = _chain(120, 6, seed)
    ref = stim.Circuit(_chain(120, 6, seed, t_gates=False)[0])
    shots = 200_000
    dets, obs = _xtim_bits(text, shots, seed=11)
    sd, so = ref.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    x = np.concatenate([dets, obs], axis=1).astype(float)
    y = np.concatenate([sd, so], axis=1).astype(float)
    assert x.shape == y.shape
    # per-column rates and pairwise products, within 6 sigma of the difference of two binomials
    cols = [x[:, i] for i in range(x.shape[1])] + [x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i)]
    refc = [y[:, i] for i in range(y.shape[1])] + [y[:, i] * y[:, j] for i in range(y.shape[1]) for j in range(i)]
    for a, b in zip(cols, refc):
        pa, pb = a.mean(), b.mean()
        sig = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / shots) + 1e-9
        assert abs(pa - pb) < 6 * sig + 1e-4, (pa, pb)


def test_t_chain_compile_time_sane():
    # Relative criterion, immune to host speed and load: the 600-unit chain with 12 T (χ up to 2^12) against the same
    # chain with 4 T (χ ≤ 16, where the per-survivor scan and the generator images cost about the same), both compiled
    # in this process, interleaved, best of 2. Measured best-of-3 on a pinned core: 4f1f590 (per-survivor dual-image
    # scan) 11.3 s / 0.22 s = ratio 51; generator images 0.64 s / 0.19 s = ratio 3.3. Bound 12: 3.6x headroom over the
    # generator images, 4.3x under the per-survivor scan.
    big, _ = _chain(600, 12, 1)
    ref, _ = _chain(600, 4, 1)
    xtim.compile_twirl_sampler(_chain(16, 2, 1)[0], selfcheck=0)   # warm the import / first-call paths
    t_ref, t_big = float("inf"), float("inf")
    for _ in range(2):
        t0 = time.perf_counter(); xtim.compile_twirl_sampler(ref, selfcheck=0); t_ref = min(t_ref, time.perf_counter() - t0)
        t0 = time.perf_counter(); xtim.compile_twirl_sampler(big, selfcheck=0); t_big = min(t_big, time.perf_counter() - t0)
    ratio = t_big / t_ref
    assert ratio < 12.0, (
        f"T-chain compile with 12 T is {ratio:.1f}x that with 4 T ({t_big:.2f} s vs {t_ref:.3f} s): "
        "per-survivor dual-image scan regression?")
