"""The noiseless-coin keying contract (``xtim.NOISELESS_PREFIX_CONTRACT == 1``; docs/twirl_record_sampler.md
"Noiseless prefix consistency", X1-X5).

In a circuit with no noise lines every shot reads only its own keyed COIN / BORN words (cpp/include/qeccore/keyed_rng.hpp:
draw(seed, shot, tag, ctr), shot = the CUMULATIVE shot index), and the word a record column reads is fixed by the
columns before it in GLOBAL RECORD ORDER - detectors, then observables, then decisions, each by index
(cpp/src/record_table.cpp canonicalize_impl_: pivot k = the k-th column with independent coin content reads COIN bit k;
direction j = the j-th column with new direction content reads BORN word j). So a prefix's record bits do not depend on
the suffix, the shot count, the threads, the other shots, a T in the prefix or classical feedback in the prefix.

What is pinned here, against a pure-Python reference of the keyed generator (independent of the engine):
  * X1  the brief's suffix / shot-count / threads tests, and the explicit keying (decision 0 == COIN bit 0 of the shot,
        the Born decision == [BORN word 0 >= p0], the suffix's coin == COIN bit 1);
  * X1's boundaries: a detector or observable with NEW random content anywhere in the circuit is scanned before every
        decision and takes the first slot (the decisions' coins move); a deterministic one takes none, and so does a
        random one that is a copy of earlier columns (same ``classes`` as a pivot: classes are not the check for the slot
        structure); the order is kind-major (detectors, observables, decisions), each by index; a suffix rotation on a
        measured, not-reset qubit turns a coin column into a Born column (same law, other stream: the bytes move), a
        reset keeps it, and there ``record_report()["classes"]`` (available after compile) is the check;
  * X2  per-shot input frames relabel only the columns they anticommute with; the other columns' bits are unchanged;
  * X3  the IF-partitioned sampler regroups shots by pattern (group-local index, seed + p * gamma): NOT prefix-consistent
        across patterns, documented as such; a single pattern equals the resolved sampler;
  * X5  the stamp.
A mutation that scans the record table in STORAGE order (-DXTIM_MUTATE_MC_STORAGE_ORDER, record_table.cpp) turns the
rank-rule tests red (the random detector is stored after the decisions, so it would take the LAST slot).
"""
import numpy as np
import pytest

import xtim

# ── the keyed generator, pinned independently of the engine (tests/test_keyed_streams.py pins the same formula) ────
M64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
COIN, BORN = 2, 3


def _mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _draw(seed, shot, tag, ctr):
    key = _mix(seed ^ _mix(tag))
    return _mix((key + ((shot << 20) + ctr + 1) * GAMMA) & M64)


def _coin(seed, n, k):
    """Fair coin k of shots 0..n-1: bit (k mod 64) of COIN word floor(k / 64)."""
    return np.array([(_draw(seed, i, COIN, k >> 6) >> (k & 63)) & 1 for i in range(n)], np.uint8)


def _born_u(seed, n, j):
    """The uniform of Born direction j: BORN word j as a [0, 1) double with 53 bits."""
    return np.array([(_draw(seed, i, BORN, j) >> 11) * 2.0 ** -53 for i in range(n)])


# H T H |0> measured in Z: P(0) = (1 + cos(pi/4)) / 2 (the exact value the engine rounds; a 1e-9 guard band keeps the
# reference comparison exact wherever the uniform is not within rounding of p0)
P0_HTH = (1.0 + np.cos(np.pi / 4)) / 2
GUARD = 1e-9

PRE = "R 0 1 2\nH 0\nH 1\nT 1\nH 1\nM 0 1\nCX rec[-1] 2\nDECISION(0) rec[-2]\nDECISION(1) rec[-1]\n"


def _bits(a, k=None):
    b = np.unpackbits(np.asarray(a, np.uint8), axis=1, bitorder="little")
    return b if k is None else b[:, :k]


def _dec(text, n, seed, threads=1):
    s = xtim.compile_twirl_sampler(text, decisions=True)
    out = s.sample(n, seed, None, threads=threads)
    return np.unpackbits(np.asarray(out[-1]), axis=1, bitorder="little")


def _sample(text, n, seed, threads=1):
    """(sampler, detector bits, observable bits, decision bits) of a noiseless circuit. With DECISIONs declared the
    wrapper returns a TwirlBatch (dets, obs, live_mask, amps, decisions): the decisions are its last field."""
    s = xtim.compile_twirl_sampler(text, decisions=True)
    out = s.sample(n, seed, None, threads=threads)
    return s, _bits(out[0], s.num_detectors), _bits(out[1], s.num_observables), _bits(out[-1], s.num_decisions)


# ── X1: the brief's tests (verbatim) ─────────────────────────────────────────────────────────────────────────────────
def test_x1_suffix_does_not_move_prefix_outcomes():
    a = _dec(PRE + "H 2\nM 2\nDECISION(2) rec[-1]\n", 12288, 11)
    b = _dec(PRE + "S 2\nH 2\nS 2\nM 2\nM 0\nDECISION(2) rec[-2]\n", 12288, 11)
    assert np.array_equal(a[:, :2], b[:, :2])


def test_x1_shot_count_and_threads():
    t = PRE + "M 2\nDECISION(2) rec[-1]\n"
    a, b, c = _dec(t, 10000, 5), _dec(t, 5000, 5), _dec(t, 10000, 5, threads=4)
    assert np.array_equal(a[:5000], b) and np.array_equal(a, c)


# ── X1: the keying itself, against the reference generator ──────────────────────────────────────────────────────────
def test_x1_prefix_records_read_the_shots_own_keyed_words():
    """Decision 0 (M 0 after H: a fair coin, the first random column in record order) is COIN bit 0 of shot i; decision 1
    (M 1 after H T H: Born) is [BORN word 0 of shot i >= p0]; the suffix's fair coin (decision 2) is COIN bit 1. The
    same words on every suffix and at every shot count (the reference knows nothing about the circuit)."""
    n, seed = 6000, 11
    c0, c1, u0 = _coin(seed, n, 0), _coin(seed, n, 1), _born_u(seed, n, 0)
    born = (u0 >= P0_HTH).astype(np.uint8)
    guard = np.abs(u0 - P0_HTH) > GUARD
    assert guard.sum() >= n - 2
    for suffix in ("H 2\nM 2\nDECISION(2) rec[-1]\n",
                   "S 2\nH 2\nS 2\nM 2\nM 0\nDECISION(2) rec[-2]\n",
                   "H 2\nMY 2\nDECISION(2) rec[-1]\nM 0\n"):
        s, _, _, d = _sample(PRE + suffix, n, seed)
        assert s.record_report()["classes"]["decisions"] == {0: "coin", 1: "born", 2: "coin"}, suffix
        assert np.array_equal(d[:, 0], c0), suffix
        assert np.array_equal(d[guard, 1], born[guard]), suffix
        # the suffix's pivot reads COIN bit 1 up to the column's own compile-time sign constant (the record's sign
        # fold; `S 2; H 2; S 2` complements it): the coin, not its sign, is what the keying fixes
        assert np.array_equal(d[:, 2], c1) or np.array_equal(d[:, 2], c1 ^ 1), suffix
    # a prefix of 2500 shots reads the same words (the cumulative index, not the call's size)
    _, _, _, d = _sample(PRE + "M 2\nDECISION(2) rec[-1]\n", 2500, seed)
    assert np.array_equal(d[:, 0], c0[:2500]) and np.array_equal(d[guard[:2500], 1], born[:2500][guard[:2500]])


def test_x1_feedback_in_the_prefix_is_coherentized_not_drawn():
    """The CX rec[-1] 2 of the prefix (feedback from the Born decision) draws nothing: a suffix that reads qubit 2
    deterministically is decision 1's bit (B = e_0, no new slot), and a suffix that remeasures M 0 is decision 0's."""
    n, seed = 4096, 7
    _, _, _, d = _sample(PRE + "M 2\nDECISION(2) rec[-1]\nM 0\nDECISION(3) rec[-1]\n", n, seed)
    assert np.array_equal(d[:, 2], d[:, 1]) and np.array_equal(d[:, 3], d[:, 0])
    assert np.array_equal(d[:, 0], _coin(seed, n, 0))


# ── X1: the boundaries (record order is declaration order by kind, and classes can change) ──────────────────────────
def test_x1_boundary_random_detector_or_observable_is_scanned_before_every_decision():
    """A RANDOM detector / observable column anywhere in the circuit (here: the suffix) is the first column in record
    order (kind 0 / 1 before kind 2): it reads COIN bit 0 and every decision's slot moves up by one. The documented
    boundary of X1: declare the per-step outcomes a prefix-consistent program needs as DECISIONs (in prefix order) and
    keep its detectors / observables deterministic or identical across the circuits."""
    n, seed = 4096, 11
    c0, c1 = _coin(seed, n, 0), _coin(seed, n, 1)
    s, dets, _, d = _sample(PRE + "H 2\nM 2\nDETECTOR rec[-1]\n", n, seed)
    assert s.record_report()["classes"]["detectors"] == {0: "coin"}
    assert np.array_equal(dets[:, 0], c0) and np.array_equal(d[:, 0], c1)
    s, _, obs, d = _sample(PRE + "H 2\nM 2\nOBSERVABLE_INCLUDE(0) rec[-1]\n", n, seed)
    assert s.record_report()["classes"]["observables"] == {0: "coin"}
    assert np.array_equal(obs[:, 0], c0) and np.array_equal(d[:, 0], c1)


def test_x1_boundary_rank_rule_on_a_clifford_circuit():
    """The same rule on a CLIFFORD circuit (the identity plan's record table, not the rotation plan). The storage order
    there is decisions first, detector last: a table scanned in storage order (the engine's M-C mutation,
    -DXTIM_MUTATE_MC_STORAGE_ORDER) keys the detector by its table position (slot 2) and leaves the decisions at 0 / 1
    without tripping any oracle; this test is what turns that mutant red on the production path."""
    n, seed = 4096, 11
    c0, c1, c2 = _coin(seed, n, 0), _coin(seed, n, 1), _coin(seed, n, 2)
    cl = "R 0 1 2\nH 0\nM 0\nDECISION(0) rec[-1]\nH 1\nM 1\nDECISION(1) rec[-1]\n"
    s, dets, _, d = _sample(cl + "H 2\nM 2\nDETECTOR rec[-1]\n", n, seed)
    assert s.record_report()["classes"] == {"detectors": {0: "coin"}, "observables": {}, "decisions": {0: "coin", 1: "coin"}}
    assert np.array_equal(dets[:, 0], c0) and np.array_equal(d[:, 0], c1) and np.array_equal(d[:, 1], c2)
    _, _, _, d = _sample(cl + "M 2\n", n, seed)
    assert np.array_equal(d[:, 0], c0) and np.array_equal(d[:, 1], c1)


def test_x1_boundary_record_order_is_kind_major_then_index():
    """Detectors by index, then observables, then decisions: with a DETERMINISTIC detector 0, a RANDOM detector 1 and
    a random decision 0, detector 1 is the first slot (COIN bit 0) and decision 0 the second (COIN bit 1). An ordering
    that sorted the columns index-major ((index, kind): decision 0 before detector 1) would give the opposite; a
    scratch mutant of the three production scan sites (the `order` values at record_space_b.cpp:92 and
    record_general.cpp:57, the comparator at twirl_rotation.cpp:61) turned this test red on the Clifford circuit with
    the rest of this file and the keyed-stream tests green."""
    n, seed = 4096, 11
    c0, c1 = _coin(seed, n, 0), _coin(seed, n, 1)
    t = "R 0 1 2\nH 0\nM 0\nDECISION(0) rec[-1]\nR 1\nM 1\nDETECTOR rec[-1]\nH 2\nM 2\nDETECTOR rec[-1]\n"
    s, dets, _, d = _sample(t, n, seed)
    assert s.record_report()["classes"]["detectors"] == {0: "deterministic", 1: "coin"}
    assert not dets[:, 0].any() and np.array_equal(dets[:, 1], c0) and np.array_equal(d[:, 0], c1)
    # the same with a random OBSERVABLE 1 (observables after detectors, before decisions) and the rotation plan (a T)
    t = ("R 0 1 2\nH 0\nH 1\nT 1\nH 1\nM 0 1\nDECISION(0) rec[-2]\nDECISION(1) rec[-1]\nR 2\nM 2\nDETECTOR rec[-1]\n"
         "OBSERVABLE_INCLUDE(0) rec[-1]\nH 2\nM 2\nOBSERVABLE_INCLUDE(1) rec[-1]\n")
    s, dets, obs, d = _sample(t, n, seed)
    cls = s.record_report()["classes"]
    assert cls["detectors"] == {0: "deterministic"} and cls["observables"] == {0: "deterministic", 1: "coin"}
    assert np.array_equal(obs[:, 1], c0) and np.array_equal(d[:, 0], c1) and not obs[:, 0].any()


def test_x1_boundary_classes_do_not_see_the_pivot_structure():
    """The reviewer's pair: the same prefix; suffix A `H 1; M 1; DETECTOR` makes the detector a NEW pivot (slot 0, so
    decision 0 moves to COIN bit 1); suffix B `CX 0 1; M 1; DETECTOR` makes it a COPY of decision 0 (class `coin`, no
    slot: decision 0 keeps COIN bit 0). ``record_report()["classes"]`` is identical for A and B, so classes are not the
    check for X1's condition (a); the rule is: detectors / observables deterministic in every program, or identical
    text up to each random one."""
    n, seed = 4096, 11
    c0, c1 = _coin(seed, n, 0), _coin(seed, n, 1)
    pre = "R 0 1\nH 0\nM 0\nDECISION(0) rec[-1]\n"
    sa, da_det, _, da = _sample(pre + "H 1\nM 1\nDETECTOR rec[-1]\n", n, seed)
    sb, db_det, _, db = _sample(pre + "CX 0 1\nM 1\nDETECTOR rec[-1]\n", n, seed)
    assert sa.record_report()["classes"] == sb.record_report()["classes"] == \
        {"detectors": {0: "coin"}, "observables": {}, "decisions": {0: "coin"}}
    assert np.array_equal(da_det[:, 0], c0) and np.array_equal(da[:, 0], c1)
    assert np.array_equal(db_det[:, 0], c0) and np.array_equal(db[:, 0], c0)
    assert not np.array_equal(da[:, 0], db[:, 0])


def test_x1_boundary_deterministic_detector_and_observable_take_no_slot():
    n, seed = 4096, 11
    base = _dec(PRE + "M 2\nDECISION(2) rec[-1]\n", n, seed)
    s, dets, obs, d = _sample(PRE + "R 2\nM 2\nDETECTOR rec[-1]\nM 2\nOBSERVABLE_INCLUDE(0) rec[-1]\n", n, seed)
    cls = s.record_report()["classes"]
    assert cls["detectors"] == {0: "deterministic"} and cls["observables"] == {0: "deterministic"}
    assert np.array_equal(d[:, :2], base[:, :2]) and not dets.any() and not obs.any()


def test_x1_boundary_suffix_rotation_on_a_measured_unreset_qubit_changes_the_class():
    """The class of a prefix column is a property of the WHOLE circuit: a T in the suffix on a qubit the prefix measured
    and did not reset (or on a qubit entangled with it) kills every stabilizer the coin column anticommutes with, so
    the column becomes a Born direction (same law: P = 1/2; another stream: the bytes move). A reset between the
    measurement and the reuse keeps the class and the bytes. ``record_report()["classes"]`` is the check, available
    before any shot is sampled."""
    n, seed = 8192, 11
    base = _dec(PRE + "M 2\nDECISION(2) rec[-1]\n", n, seed)
    s_t, _, _, d_t = _sample(PRE + "T 0\nH 0\nM 0\nDECISION(2) rec[-1]\n", n, seed)
    assert s_t.record_report()["classes"]["decisions"][0] == "born"
    assert not np.array_equal(d_t[:, 0], base[:, 0])
    assert abs(d_t[:, 0].mean() - 0.5) < 6 * 0.5 / np.sqrt(n)          # the law is the prefix's
    s_r, _, _, d_r = _sample(PRE + "R 0\nH 0\nT 0\nH 0\nM 0\nDECISION(2) rec[-1]\n", n, seed)
    assert s_r.record_report()["classes"]["decisions"][0] == "coin"
    assert np.array_equal(d_r[:, :2], base[:, :2])
    # entanglement spread to another qubit, then rotated: the same change (T-free prefix)
    p2 = "R 0 1 2\nH 0\nM 0\nDECISION(0) rec[-1]\n"
    s_a = xtim.compile_twirl_sampler(p2 + "M 2\nDECISION(1) rec[-1]\n", decisions=True)
    s_b = xtim.compile_twirl_sampler(p2 + "CX 0 2\nT 2\nH 2\nM 2\nDECISION(1) rec[-1]\n", decisions=True)
    assert s_a.record_report()["classes"]["decisions"][0] == "coin"      # before any sample()
    assert s_b.record_report()["classes"]["decisions"][0] == "born"


def test_x1_boundary_earlier_class_flip_shifts_later_slots():
    """The re-reviewer's pair: an earlier decision's class flip (boundary 2) moves every LATER decision's slot although
    their own classes are unchanged. Prefix `H 0; M 0; DECISION(0); H 1; M 1; DECISION(1)`: suffix J `M 2; DETECTOR`
    keeps decision 0 = COIN bit 0, decision 1 = COIN bit 1; suffix K `T 0; H 0; M 0; DECISION(2)` turns decision 0 into
    a Born direction (BORN word 0, P = 1/2) and decision 1 reads COIN bit 0. On the brief's PRE (decision 0 coin,
    decision 1 Born) the same suffix moves decision 1 from BORN word 0 to BORN word 1, class `born` unchanged. With a
    reset before the rotation nothing moves. So X1 (a) needs the classes of every earlier decision to agree, and those
    classes ARE the check for that part."""
    n, seed = 4096, 11
    c0, c1 = _coin(seed, n, 0), _coin(seed, n, 1)
    u0 = _born_u(seed, n, 0)
    pre = "R 0 1 2\nH 0\nM 0\nDECISION(0) rec[-1]\nH 1\nM 1\nDECISION(1) rec[-1]\n"
    sj, _, _, dj = _sample(pre + "M 2\nDETECTOR rec[-1]\n", n, seed)
    sk, _, _, dk = _sample(pre + "T 0\nH 0\nM 0\nDECISION(2) rec[-1]\n", n, seed)
    assert sj.record_report()["classes"]["decisions"] == {0: "coin", 1: "coin"}
    assert sk.record_report()["classes"]["decisions"] == {0: "born", 1: "coin", 2: "coin"}
    assert np.array_equal(dj[:, 0], c0) and np.array_equal(dj[:, 1], c1)
    g = np.abs(u0 - 0.5) > GUARD
    assert np.array_equal(dk[g, 0], (u0[g] >= 0.5).astype(np.uint8))      # decision 0: now BORN word 0
    assert np.array_equal(dk[:, 1], c0) and np.array_equal(dk[:, 2], c1)  # decision 1 moved down one coin slot
    # the Born slots shift the same way: PRE's Born decision 1 moves from BORN word 0 to BORN word 1
    u1 = _born_u(seed, n, 1)
    born0, born1 = (u0 >= P0_HTH).astype(np.uint8), (u1 >= P0_HTH).astype(np.uint8)
    g0, g1 = np.abs(u0 - P0_HTH) > GUARD, np.abs(u1 - P0_HTH) > GUARD
    s_a, _, _, da = _sample(PRE + "M 2\nDECISION(2) rec[-1]\n", n, seed)
    s_b, _, _, db = _sample(PRE + "T 0\nH 0\nM 0\nDECISION(2) rec[-1]\n", n, seed)
    assert s_a.record_report()["classes"]["decisions"][1] == s_b.record_report()["classes"]["decisions"][1] == "born"
    assert np.array_equal(da[g0, 1], born0[g0]) and np.array_equal(db[g1, 1], born1[g1])
    assert not np.array_equal(da[:, 1], db[:, 1])
    # a reset before the rotation: every class, slot and bit stays
    s_r, _, _, dr = _sample(pre + "R 0\nH 0\nT 0\nH 0\nM 0\nDECISION(2) rec[-1]\n", n, seed)
    assert s_r.record_report()["classes"]["decisions"] == {0: "coin", 1: "coin", 2: "born"}
    assert np.array_equal(dr[:, :2], dj[:, :2])


# ── X2: per-shot input frames ────────────────────────────────────────────────────────────────────────────────────────
def test_x2_input_frames_keep_prefix_outcomes():
    t = "INPUT_QUBITS port 0 1\nH 0\nM 0 1\nDECISION(0) rec[-2]\nDECISION(1) rec[-1]\n"
    s = xtim.compile_twirl_sampler(t, decisions=True)
    fr = np.zeros((4096, 4), np.uint8)
    fr[::2, 1] = 1
    a = np.unpackbits(np.asarray(s.sample(4096, 3, fr)[-1]), axis=1, bitorder="little")
    b = np.unpackbits(np.asarray(s.sample(4096, 3, np.zeros_like(fr))[-1]), axis=1, bitorder="little")
    assert np.array_equal(a[:, 0], b[:, 0]) and np.array_equal(a[:, 1], b[:, 1] ^ fr[:, 1])


def test_x2_frames_with_a_rotation_in_the_prefix():
    """input_pauli rows are (X part, then Z part) over the port's qubits. A frame that commutes with the rotation axis
    (Z on qubit 0 -> X after H: flips M 0; X on qubit 1 -> Z through the T -> X after H: flips M 1) relabels exactly
    the columns it anticommutes with, on the same keyed words (the framed shots take the term route at the same
    cumulative index); a zero frame equals no frame; a frame that DRESSES the rotation (Z on qubit 1 -> X at the T)
    changes only that column's law and leaves the coin column's bits."""
    n, seed = 4096, 3
    t = "INPUT_QUBITS port 0 1\nH 0\nH 1\nT 1\nH 1\nM 0 1\nDECISION(0) rec[-2]\nDECISION(1) rec[-1]\n"
    s = xtim.compile_twirl_sampler(t, decisions=True)
    assert s.record_report()["classes"]["decisions"] == {0: "coin", 1: "born"}
    b = _bits(s.sample(n, seed)[-1], 2)
    assert np.array_equal(_bits(s.sample(n, seed, np.zeros((n, 4), np.uint8))[-1], 2), b)
    fr = np.zeros((n, 4), np.uint8)
    fr[::2, 2] = 1      # Z on qubit 0
    fr[::3, 1] = 1      # X on qubit 1
    a = _bits(s.sample(n, seed, fr)[-1], 2)
    assert np.array_equal(a[:, 0], b[:, 0] ^ fr[:, 2]) and np.array_equal(a[:, 1], b[:, 1] ^ fr[:, 1])
    assert np.array_equal(b[:, 0], _coin(seed, n, 0))
    dress = np.zeros((n, 4), np.uint8)
    dress[::2, 3] = 1   # Z on qubit 1: X at the T, anticommutes with its axis
    c = _bits(s.sample(n, seed, dress)[-1], 2)
    assert np.array_equal(c[:, 0], b[:, 0])


# ── X3: the IF-partitioned sampler is documented as NOT prefix-consistent ───────────────────────────────────────────
def test_x3_partitioned_sampler_regroups_shots_by_pattern():
    """Mixed per-shot driving bits: group p (first-seen order) is sampled with len(group) shots at seed + p * gamma, so
    shot i's bits are the pattern's resolved sampler's row at i's GROUP-LOCAL index, not at i. A single pattern is the
    resolved sampler's bytes. (xtim/twirl.py PartitionedTwirlSampler.sample.)"""
    n, seed = 4096, 11
    t = ("INPUT_BITS drv 1\nR 0 1\nH 0\nM 0\nDECISION(0) rec[-1]\nIF drv[0] {\nS 1\n}\nH 1\nM 1\nDECISION(1) rec[-1]\n")
    ps = xtim.compile_twirl_sampler(t, decisions=True)
    assert type(ps).__name__ == "PartitionedTwirlSampler"
    drv = np.zeros((n, 1), np.uint8)
    drv[1::2, 0] = 1
    mixed = _bits(ps.sample(n, seed, decision_bits=drv).decisions, 2)
    r0 = _bits(ps.sampler_for_pattern(np.array([0], np.uint8)).sample(n, seed)[-1], 2)
    r1 = _bits(ps.sampler_for_pattern(np.array([1], np.uint8)).sample(n // 2, (seed + GAMMA) & M64)[-1], 2)
    assert np.array_equal(mixed[::2], r0[: n // 2])          # group-local rows of the pattern-0 sampler at `seed`
    assert np.array_equal(mixed[1::2], r1)                   # pattern 1 at seed + gamma
    assert not np.array_equal(mixed[::2, 0], r0[::2, 0])     # NOT the rows at the global shot index
    single = _bits(ps.sample(n, seed, decision_bits=np.zeros((n, 1), np.uint8)).decisions, 2)
    assert np.array_equal(single, r0)
    assert np.array_equal(r0[:, 0], _coin(seed, n, 0))       # the resolved sampler is the contract's object


# ── X5: the stamp ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_x5_stamp_records_the_contract():
    assert getattr(xtim, "NOISELESS_PREFIX_CONTRACT", None) == 1 or "noiseless_prefix_keyed" in str(xtim.ENGINE_VERSION)


def test_x5_stamp_is_the_engines():
    import xtim._xtim as _x
    assert _x.NOISELESS_PREFIX_CONTRACT == 1 and xtim.NOISELESS_PREFIX_CONTRACT == 1
    assert "NOISELESS_PREFIX_CONTRACT" in xtim.__all__
