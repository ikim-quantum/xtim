"""xtim.attempts: sample until accept (spec3 xtim-accept DESIGN r3).

(a) oracle: one plain sample(drawn, seed) replayed through an independent round rule equals the call, field by field,
    for min_round in {1, 64, "auto"}; (b) threads 1 / 4 / 8 give the same result; (c) segment splitting at a test-size
    segment equals the oracle over the per-segment streams; (d) classify against an unpacked reference; (e) the law:
    z-tests of mean attempts against 1 / P_acc and of the stage split; (f) every refusal by name, the re-entry guard,
    the read-only program, and the converse (every bundled example compiles with a stage map over its deterministic
    detectors).
"""
import copy
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

import xtim
from xtim import _xtim
from xtim import attempts as XA
from xtim.attempts import ACCEPT, XtimAttemptRefusal

pytestmark = pytest.mark.filterwarnings("ignore")

# Two checked stages on two independent flips (P_acc = 0.8 * 0.8 = 0.64; abort stage 0 w.p. 0.2, stage 1 w.p. 0.16).
TWO = "R 0 1\nX_ERROR(0.2) 0 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
# Non-monotone stage map with an unchecked detector (P_acc = 0.4 * 0.4 = 0.16: many rounds).
THREE = "R 0 1 2\nX_ERROR(0.6) 0 2\nX_ERROR(0.5) 1\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
THREE_STAGES = [1, -1, 0]


def _compile(text, stages, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return XA.compile(text, stages, **k)


# ── an independent oracle ──────────────────────────────────────────────────────────────────────────────────────────

def _stages_ref(prog, b8):
    """Per shot the first firing stage (ACCEPT when none), from unpacked bits, one shot at a time."""
    st = prog.stage_of_detector
    bits = np.unpackbits(np.asarray(b8, np.uint8), axis=1, bitorder="little")[:, :st.size]
    out = []
    for row in bits:
        fired = [int(st[d]) for d in range(st.size) if row[d] and st[d] >= 0]
        out.append(min(fired) if fired else ACCEPT)
    return out


def _stream_ref(prog, seed, n, seg_bits=40):
    """The first n stream shots: one plain explicitly-seeded sample() per segment."""
    seg = 1 << seg_bits
    parts, s = [], 0
    while n > 0:
        k = min(n, seg)
        parts.append(np.asarray(prog.sampler.sample(k, XA.segment_seed(seed, s))[0]))
        n -= k
        s += 1
    return _stages_ref(prog, np.concatenate(parts))


def _replay(prog, rows, stream, min_round):
    """The round rule over a given stage stream (pure Python)."""
    n_st = prog.n_stages
    att = [0] * rows
    ab = [[0] * n_st for _ in range(rows)]
    pend = list(range(rows))
    D = A = calls = 0
    while pend:
        if min_round == "auto":
            m = min(4096, math.ceil(Fraction(24 * (D + 2), A + 1)))
        else:
            m = min_round
        q = max(1, -(-m // len(pend)))
        nxt = []
        for i, r in enumerate(pend):
            block = stream[D + i * q: D + (i + 1) * q]
            for x in block:
                att[r] += 1
                if x == ACCEPT:
                    A += 1
                    break
                ab[r][x] += 1
            else:
                nxt.append(r)
        D += len(pend) * q
        calls += 1
        pend = nxt
    return np.array(att, np.int64), np.array(ab, np.int64).reshape(rows, n_st), D


@pytest.mark.parametrize("min_round", [1, 64, "auto"])
@pytest.mark.parametrize("case", ["two", "three"])
def test_a_oracle_replay(case, min_round):
    text, stages = (TWO, [0, 1]) if case == "two" else (THREE, THREE_STAGES)
    prog = _compile(text, stages)
    rows, seed = 300, 11
    res = XA.sample_until_accept(prog, rows, seed, min_round=min_round)
    assert res.attempts.dtype == np.int64 and res.aborts.dtype == np.int64
    assert res.aborts.shape == (rows, prog.n_stages)
    att, ab, D = _replay(prog, rows, _stream_ref(prog, seed, res.drawn), min_round)
    assert res.drawn == D
    assert np.array_equal(res.attempts, att)
    assert np.array_equal(res.aborts, ab)
    assert np.array_equal(res.attempts, res.aborts.sum(axis=1) + 1)
    if min_round == 1:
        assert res.drawn == int(res.attempts.sum())


def test_a_oracle_replay_magic_example():
    """A real magic attempt: cultivation_d3_rate, every deterministic detector in one stage."""
    text = xtim.load_example("cultivation_d3_rate").text
    det = set(_xtim.detector_determinism(text)["deterministic_detectors"])
    n = xtim.compile_twirl_sampler(text, selfcheck=0).num_detectors
    prog = _compile(text, [0 if d in det else -1 for d in range(n)])
    for mr in (1, "auto"):
        res = XA.sample_until_accept(prog, 200, 3, min_round=mr)
        att, ab, D = _replay(prog, 200, _stream_ref(prog, 3, res.drawn), mr)
        assert res.drawn == D and np.array_equal(res.attempts, att) and np.array_equal(res.aborts, ab)


def test_b_threads_do_not_change_bytes():
    prog = _compile(THREE, THREE_STAGES)
    for rows, mr in ((40, 20000), (20000, 1)):     # one round >= 16 384 shots; two threaded rounds, then single
        ref = XA.sample_until_accept(prog, rows, 5, min_round=mr, threads=1)
        assert ref.drawn >= 20000
        for t in (4, 8, "auto"):
            r = XA.sample_until_accept(prog, rows, 5, min_round=mr, threads=t)
            assert r.drawn == ref.drawn and r.calls == ref.calls
            assert np.array_equal(r.attempts, ref.attempts) and np.array_equal(r.aborts, ref.aborts)
    a = XA.sample_until_accept(prog, 500, 9, min_round="auto", threads=1)
    b = XA.sample_until_accept(prog, 500, 9, min_round="auto", threads=4)
    assert a.drawn == b.drawn and np.array_equal(a.attempts, b.attempts) and np.array_equal(a.aborts, b.aborts)


@pytest.mark.parametrize("min_round", [1, 64, "auto"])
def test_c_segment_splitting(min_round, monkeypatch):
    prog = _compile(THREE, THREE_STAGES)
    rows, seed = 400, 2 ** 63 + 17
    monkeypatch.setattr(XA, "_SEGMENT_BITS", 10)                    # private module setting (tests only)
    res = XA.sample_until_accept(prog, rows, seed, min_round=min_round)
    monkeypatch.undo()
    assert res.drawn > 2 * 1024                                       # several segments
    att, ab, D = _replay(prog, rows, _stream_ref(prog, seed, res.drawn, seg_bits=10), min_round)
    assert res.drawn == D and np.array_equal(res.attempts, att) and np.array_equal(res.aborts, ab)
    # the segment seeds are not the plain stream: the default segmentation gives a different draw here
    plain = XA.sample_until_accept(prog, rows, seed, min_round=min_round)
    assert not np.array_equal(plain.attempts, res.attempts)


def test_c_segment_seed_is_fixed():
    assert XA.segment_seed(123, 0) == 123
    assert XA.segment_seed(0, 1) == XA._splitmix64(XA._splitmix64(1))
    assert XA._splitmix64(0) == 0xE220A8397B1DCDAF                     # the splitmix64 reference value
    assert all(0 <= XA.segment_seed(2 ** 64 - 1, s) < 2 ** 64 for s in range(1, 50))


def test_d_classify_against_unpacked_reference():
    rng = np.random.default_rng(4)
    for n_det, stages in ((13, None), (16, None), (8, None), (21, "mono"), (5, "all_unchecked")):
        if stages == "mono":
            st = np.sort(rng.integers(0, 6, n_det))
        elif stages == "all_unchecked":
            st = np.full(n_det, -1)
        else:
            st = rng.integers(-1, 7, n_det)
        text = "R " + " ".join(map(str, range(n_det))) + "\nM " + " ".join(map(str, range(n_det))) + "\n" + \
            "".join(f"DETECTOR rec[-{n_det - d}]\n" for d in range(n_det))
        prog = _compile(text, st)
        nb = (n_det + 7) // 8
        bits = (rng.random((500, n_det)) < 0.15).astype(np.uint8)
        bits[:50] = 0
        b8 = np.packbits(bits, axis=1, bitorder="little")
        assert b8.shape[1] == nb
        got = prog.classify(b8)
        assert got.dtype == np.uint8
        assert got.tolist() == _stages_ref(prog, b8)
        assert (got[:50] == ACCEPT).all()
    with pytest.raises(ValueError, match="classify"):
        prog.classify(np.zeros((3, 0), np.uint8))


def test_e_law_attempts_and_stages():
    prog = _compile(TWO, [0, 1])
    rows = 40000
    res = XA.sample_until_accept(prog, rows, 2026, min_round="auto")
    p = 0.64
    a = res.attempts.astype(float)
    z = (a.mean() - 1 / p) / math.sqrt((1 - p) / p ** 2 / rows)
    assert abs(z) < 5, z
    z1 = ((a == 1).mean() - p) / math.sqrt(p * (1 - p) / rows)
    assert abs(z1) < 5, z1
    for s, ps in ((0, 0.2), (1, 0.8 * 0.2)):
        x = res.aborts[:, s].astype(float)
        z = (x.mean() - ps / p) / (x.std() / math.sqrt(rows))
        assert abs(z) < 5, (s, z)
    assert res.drawn >= int(res.attempts.sum())


def test_e_rows_are_independent_and_identically_distributed():
    prog = _compile(THREE, THREE_STAGES)
    res = XA.sample_until_accept(prog, 20000, 77, min_round="auto")
    a = res.attempts.astype(float)
    p = 0.16
    for part in (a[:10000], a[10000:]):                       # first and last rows: the same law
        z = (part.mean() - 1 / p) / math.sqrt((1 - p) / p ** 2 / part.size)
        assert abs(z) < 5, z
    r = np.corrcoef(a[:-1], a[1:])[0, 1]                        # adjacent rows uncorrelated
    assert abs(r) < 5 / math.sqrt(a.size), r


def test_determinism_and_empty_rows():
    prog = _compile(THREE, THREE_STAGES)
    a = XA.sample_until_accept(prog, 300, 1, min_round="auto")
    b = XA.sample_until_accept(prog, 300, 1, min_round="auto")
    c = XA.sample_until_accept(prog, 300, 2, min_round="auto")
    assert a.drawn == b.drawn and np.array_equal(a.attempts, b.attempts) and np.array_equal(a.aborts, b.aborts)
    assert not np.array_equal(a.attempts, c.attempts)
    # a fresh compile of the same text gives the same bytes (the program is a pure function of its inputs)
    d = XA.sample_until_accept(_compile(THREE, THREE_STAGES), 300, 1, min_round="auto")
    assert np.array_equal(a.attempts, d.attempts) and np.array_equal(a.aborts, d.aborts)
    # an unrelated draw on prog.sampler between calls changes nothing (every call opens its stream with the seed)
    prog.sampler.sample(1000, 99)
    e = XA.sample_until_accept(prog, 300, 1, min_round="auto")
    assert np.array_equal(a.attempts, e.attempts)
    z = XA.sample_until_accept(prog, 0, 1)
    assert z.attempts.shape == (0,) and z.aborts.shape == (0, prog.n_stages) and z.drawn == 0 and z.calls == 0


def test_auto_rule_drawn_bound():
    """Extra draws per call are bounded by m H_m (m <= 4096): the j-th row from last wastes < ceil(m / j) shots."""
    prog = _compile(THREE, THREE_STAGES)
    res = XA.sample_until_accept(prog, 115, 8, min_round="auto")
    m = 4096
    assert res.drawn - int(res.attempts.sum()) <= m * sum(1 / j for j in range(1, m + 1))


def test_decision_circuit_program():
    text = "R 0\nX_ERROR(0.3) 0\nM 0\nDETECTOR rec[-1]\nDECISION(0) rec[-1]\n"
    prog = _compile(text, [0])
    assert type(prog.sampler).__name__ == "TwirlSampler"           # unwrapped engine object
    res = XA.sample_until_accept(prog, 100, 1)
    att, ab, D = _replay(prog, 100, _stream_ref(prog, 1, res.drawn), 1)
    assert np.array_equal(res.attempts, att)


# ── (f) refusals ───────────────────────────────────────────────────────────────────────────────────────────────────

def _not_provable(text, stages, p_factor=1.0, match=None):
    with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_ACCEPT_NOT_PROVABLE" + (f".*{match}" if match else "")) as e:
        _compile(text, stages, p_factor=p_factor)
    assert e.value.code == "ATTEMPT_ACCEPT_NOT_PROVABLE"
    assert isinstance(e.value, ValueError) and isinstance(e.value, xtim.XtimError)
    return e.value


def _always_fires(text, p_factor=1.0):
    """The circuit compiles in xtim and its detector fires on every shot (P_acc = 0)."""
    s = xtim.compile_twirl_sampler(text, p_factor=p_factor, selfcheck=0)
    d = np.unpackbits(np.asarray(s.sample(2000, 1)[0]), axis=1, bitorder="little")[:, 0]
    return bool(d.all())


RATE1 = {
    "x_error": ("R 0\nX_ERROR(1) 0\nM 0\nDETECTOR rec[-1]\n", 1.0, "X_ERROR"),
    "x_error_tag": ("R 0\nX_ERROR[t](1) 0\nM 0\nDETECTOR rec[-1]\n", 1.0, "X_ERROR"),
    "m_tag": ("R 0\nM[t](1) 0\nDETECTOR rec[-1]\n", 1.0, "M fires"),
    "mxx": ("RX 0 1\nMXX(1) 0 1\nDETECTOR rec[-1]\n", 1.0, "MXX"),
    "mzz_tag": ("R 0 1\nMZZ[t](1) 0 1\nDETECTOR rec[-1]\n", 1.0, "MZZ"),
    "pfactor2": ("R 0\nX_ERROR(0.5) 0\nM 0\nDETECTOR rec[-1]\n", 2.0, "X_ERROR"),
    "chain_term1": ("R 0 1\nE(0.3) X0\nELSE_CORRELATED_ERROR(1) X1\nM 0 1\nDETECTOR rec[-2] rec[-1]\n", 1.0, "chain"),
    "split_blank": ("R 0 1\nE(0.5) X0\n\nELSE_CORRELATED_ERROR(0.6) X1\nM 0 1\nDETECTOR rec[-2] rec[-1]\n", 1.25,
                    "chain"),
    "split_comment": ("R 0 1\nE(0.5) X0\n# c\nELSE_CORRELATED_ERROR(0.6) X1\nM 0 1\nDETECTOR rec[-2] rec[-1]\n", 1.25,
                      "chain"),
    "pauli_channel_1": ("R 0\nPAULI_CHANNEL_1(0.5, 0.5, 0) 0\nM 0\nDETECTOR rec[-1]\n", 1.0, "PAULI_CHANNEL_1"),
    "depolarize1_lower": ("R 0\ndepolarize1(0.75) 0\nM 0\nDETECTOR rec[-1]\n", 4 / 3, "DEPOLARIZE1"),
}


@pytest.mark.parametrize("name", sorted(RATE1))
def test_f_rate_one_channels_refused(name):
    text, f, what = RATE1[name]
    if name != "depolarize1_lower":
        assert _always_fires(text, f), name                         # the hang the proof prevents is real
    e = _not_provable(text, [0], p_factor=f, match=what)
    assert "line " in str(e)


def test_f_split_chain_true_mass_is_one():
    """N1: a blank / comment line does not end a chain: at p_factor 1.25 the chain's mass is 1.25 * 0.8 = 1."""
    for mid in ("", "# c", "   ", "  # indented comment"):
        text = f"R 0 1\nE(0.5) X0\n{mid}\nELSE_CORRELATED_ERROR(0.6) X1\nM 0 1\nDETECTOR rec[-2] rec[-1]\n"
        assert _always_fires(text, 1.25)
        _not_provable(text, [0], p_factor=1.25, match="chain")
        _compile(text, [0], p_factor=1.0)                           # mass 0.8: proven
    # a TICK (any other line) between E and ELSE is a parse error in xtim; a chain closed by another line is two chains
    two = "R 0 1\nE(0.5) X0\nTICK\nE(0.6) X1\nM 0 1\nDETECTOR rec[-2] rec[-1]\n"
    _compile(two, [0], p_factor=1.25)                               # masses 0.625 and 0.75


def test_f_chain_identity_term_is_not_an_alternative():
    """An identity chain term (no targets) fires nothing (engine), so it never refuses on its own."""
    text = "R 0 1\nE(1)\nELSE_CORRELATED_ERROR(0.5) X1\nM 0 1\nDETECTOR rec[-1]\n"
    prog = _compile(text, [0])
    assert XA.sample_until_accept(prog, 10, 1).attempts.tolist() == [1] * 10


def test_f_unknown_and_heralded_heads():
    with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_ACCEPT_NOT_PROVABLE: unrecognised parameterised instruction "
                                                 "FOO_ERROR, line 2"):
        XA._prove_noise("R 0\nFOO_ERROR(0.1) 0\nM 0\n", 1.0)
    with pytest.raises(XtimAttemptRefusal, match="heralded noise HERALDED_ERASE"):
        XA._prove_noise("R 0\nHERALDED_ERASE(0.1) 0\nM 0\n", 1.0)
    with pytest.raises(XtimAttemptRefusal, match="not parsed by xtim's noise grammar, line 2"):
        XA._prove_noise("R 0\nX_ERROR() 0\nM 0\n", 1.0)
    with pytest.raises(XtimAttemptRefusal, match="noise grammar mismatch"):
        XA._prove_noise("R 0\nDEPOLARIZE1 0\nM 0\n", 1.0)            # a noise head without arguments
    with pytest.raises(XtimAttemptRefusal, match="not a decimal number"):
        XA._prove_noise("R 0\nX_ERROR(0x1p-3) 0\nM 0\n", 1.0)
    # the non-noise parameterised heads and the identity-error placeholders pass
    XA._prove_noise("QUBIT_COORDS(0, 1) 0\nSHIFT_COORDS(1)\nR 0\nI_ERROR(0.5) 0\nII_ERROR(0.1) 0 1\nM 0\n"
                    "DETECTOR(0, 1) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\nDECISION(0) rec[-1]\n", 1.0)
    # zero targets: a no-op in the parser, so never a rate-1 channel
    XA._prove_noise("R 0\nX_ERROR(1)\nM(1)\nM 0\n", 1.0)


def test_f_gauge_checked_detector():
    text = "R 0 1\nH 0\nX_ERROR(0.1) 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
    _not_provable(text, [0, 0], match=r"checked detector\(s\) \[0\] are not deterministic")
    prog = _compile(text, [-1, 0])                                   # unchecked gauge detector: fine
    assert XA.sample_until_accept(prog, 50, 1).attempts.min() >= 1


def test_f_determinism_unavailable(monkeypatch):
    def bad(text):
        return {"ok": False, "rejected": False, "error": "synthetic", "num_detectors": 1, "deterministic_detectors": []}
    monkeypatch.setattr(XA, "_determinism", bad)
    _not_provable(TWO.replace("DETECTOR rec[-1]\n", ""), [0], match="determinism verdict is unavailable .synthetic.")


def test_f_stage_map_and_if_refusals():
    for st, what in (([0], "1 entries"), ([0, -2], ">= -1"), ([0, 255], "at most 255"), ([0.0, 1.0], "integers"),
                     ([True, False], "integers"), ([[0, 1]], "1-D")):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_STAGE_MAP.*" + what) as e:
            _compile(TWO, st)
        assert e.value.code == "ATTEMPT_STAGE_MAP"
    prog = _compile(TWO, [254, -1])
    assert prog.n_stages == 255
    iftext = "INPUT_BITS dec 1\nR 0\nX_ERROR(0.1) 0\nIF dec[0] {\n  X 0\n}\nM 0\nDETECTOR rec[-1]\n"
    with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_IF_PARTITIONED"):
        _compile(iftext, [0])


def test_f_call_argument_refusals():
    prog = _compile(TWO, [0, 1])
    for bad in (None,):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_SEED: seed=None"):
            XA.sample_until_accept(prog, 3, bad)
    for bad in (-1, 2 ** 64, 1.5, True):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_SEED"):
            XA.sample_until_accept(prog, 3, bad)
    for kw in ({"min_round": 0}, {"min_round": "fast"}, {"min_round": 2.0}, {"min_round": True}, {"threads": 0},
               {"threads": 2.0}, {"threads": True}, {"threads": np.bool_(True)}, {"threads": "4"},
               {"threads": np.float64(4)}, {"threads": np.int64(0)}):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_ARGUMENT"):
            XA.sample_until_accept(prog, 3, 1, **kw)
    assert "_segment_bits" not in __import__("inspect").signature(XA.sample_until_accept).parameters   # m2


def test_f_threads_numpy_integer_validated_before_any_draw(monkeypatch):
    """m1: a numpy integer `threads` is accepted and reaches the engine as a Python int (the engine's threads_arg
    takes only int), including on threaded rounds; a refused value never reaches the engine."""
    prog = _compile(THREE, THREE_STAGES)
    want = XA.sample_until_accept(prog, 40, 5, min_round=20000, threads=4)
    seen = []
    real = XA._draw

    def spy(engine, shots, seed, threads):
        seen.append(type(threads))
        return real(engine, shots, seed, threads)

    monkeypatch.setattr(XA, "_draw", spy)
    for t in (np.int64(4), np.int32(4), np.uint8(4)):
        r = XA.sample_until_accept(prog, 40, 5, min_round=20000, threads=t)
        assert np.array_equal(r.attempts, want.attempts) and np.array_equal(r.aborts, want.aborts)
    assert seen and set(seen) == {int}
    seen.clear()
    with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_ARGUMENT"):
        XA.sample_until_accept(prog, 40, 5, min_round=20000, threads=np.float32(4))
    assert seen == []


def test_n_stages_explicit_width():
    """m3: compile(n_stages=) fixes the aborts width (recorded on the program); default max stage + 1."""
    prog = _compile(TWO, [0, 1], n_stages=5)
    assert prog.n_stages == 5
    res = XA.sample_until_accept(prog, 300, 4, min_round="auto")
    assert res.aborts.shape == (300, 5) and not res.aborts[:, 2:].any()
    base = XA.sample_until_accept(_compile(TWO, [0, 1]), 300, 4, min_round="auto")
    assert np.array_equal(res.aborts[:, :2], base.aborts) and np.array_equal(res.attempts, base.attempts)
    assert XA.sample_until_accept(prog, 0, 1).aborts.shape == (0, 5)
    assert _compile(TWO, [-1, -1], n_stages=3).n_stages == 3
    for bad in (1, 256, True, 2.0, "3"):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_STAGE_MAP"):
            _compile(TWO, [0, 1], n_stages=bad)
    assert _compile(TWO, [0, 1], n_stages=np.int64(2)).n_stages == 2
    for rows in (-1, 2.5, True):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_ARGUMENT"):
            XA.sample_until_accept(prog, rows, 1)
    for notprog in (prog.sampler, TWO, object.__new__(XA.AttemptProgram)):
        with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_NOT_A_PROGRAM"):
            XA.sample_until_accept(notprog, 3, 1)


def test_f_reentry_nested_and_shared_engine(monkeypatch):
    prog = _compile(TWO, [0, 1])
    want = XA.sample_until_accept(prog, 64, 3, min_round="auto")
    twin = XA._make_program(prog.sampler, np.array([0, 1]), TWO, 1.0, True)   # a second program on the same engine
    other = _compile(TWO, [0, 1])                                            # its own engine
    real = XA._draw
    seen = {}

    def nested(engine, shots, seed, threads):
        if not seen:
            seen["x"] = True
            for p in (prog, twin):
                with pytest.raises(XtimAttemptRefusal, match="ATTEMPT_REENTRY") as e:
                    XA.sample_until_accept(p, 2, 1)
                assert e.value.code == "ATTEMPT_REENTRY"
            seen["other"] = XA.sample_until_accept(other, 2, 1)             # another engine is not blocked
        return real(engine, shots, seed, threads)

    monkeypatch.setattr(XA, "_draw", nested)
    got = XA.sample_until_accept(prog, 64, 3, min_round="auto")
    assert seen["other"].attempts.size == 2
    assert np.array_equal(got.attempts, want.attempts)

    def boom(engine, shots, seed, threads):
        raise RuntimeError("synthetic engine failure")

    monkeypatch.setattr(XA, "_draw", boom)
    with pytest.raises(RuntimeError, match="synthetic"):
        XA.sample_until_accept(prog, 64, 3)
    monkeypatch.setattr(XA, "_draw", real)
    again = XA.sample_until_accept(prog, 64, 3, min_round="auto")         # the guard was released: retry succeeds
    assert np.array_equal(again.attempts, want.attempts) and np.array_equal(again.aborts, want.aborts)
    assert not XA._ACTIVE


def test_f_program_is_read_only():
    prog = _compile(THREE, THREE_STAGES)
    with pytest.raises(TypeError, match="no public constructor"):
        XA.AttemptProgram()
    for name in ("sampler", "_sampler", "n_stages", "_stage", "p_factor", "new"):
        with pytest.raises(AttributeError):
            setattr(prog, name, 1)
    with pytest.raises(ValueError):
        prog.stage_of_detector[0] = 5
    v = prog.stage_of_detector
    with pytest.raises(ValueError):                                 # m5: writes cannot be re-enabled by the caller
        v.flags.writeable = True
    assert prog.stage_of_detector.tolist() == THREE_STAGES
    assert copy.copy(prog) is prog and copy.deepcopy(prog) is prog
    assert prog.n_stages == 2 and prog.p_factor == 1.0 and prog.decisions is True
    import hashlib
    assert prog.text_sha256 == hashlib.sha256(THREE.encode()).hexdigest()


def test_f_converse_bundled_examples_compile():
    """Every bundled example, with its deterministic detectors checked (stage 0) and its gauge detectors unchecked,
    is proven and samples."""
    for name in xtim.list_examples():
        text = xtim.load_example(name).text
        s = xtim.compile_twirl_sampler(text, selfcheck=0)
        n = getattr(s, "_inner", s).num_detectors
        det = set(_xtim.detector_determinism(text)["deterministic_detectors"])
        prog = _compile(text, [0 if d in det else -1 for d in range(n)])
        res = XA.sample_until_accept(prog, 4, 1, min_round="auto")
        assert res.attempts.min() >= 1, name


def test_public_surface():
    assert xtim.attempts is XA
    assert "attempts" in xtim.__all__
    assert set(XA.__all__) == {"ACCEPT", "AttemptProgram", "UntilAccept", "XtimAttemptRefusal",
                               "sample_until_accept", "segment_seed"}
    assert callable(XA.compile)                                     # public by attribute, not star-exported


def test_star_import_does_not_shadow_builtin_compile():
    ns = {}
    exec("from xtim.attempts import *", ns)
    assert "compile" not in ns
    assert {"ACCEPT", "AttemptProgram", "UntilAccept", "XtimAttemptRefusal", "sample_until_accept",
            "segment_seed"} <= set(ns)


def test_until_accept_is_a_frozen_by_name_record():
    """UntilAccept fields are read by name (the documented contract): a frozen dataclass, not a tuple."""
    import dataclasses
    prog = _compile(THREE, THREE_STAGES)
    res = XA.sample_until_accept(prog, 16, 3, min_round="auto")
    assert isinstance(res, XA.UntilAccept) and not isinstance(res, tuple)
    assert [f.name for f in dataclasses.fields(res)] == ["attempts", "aborts", "drawn", "calls"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.drawn = 0
    with pytest.raises(TypeError):
        a, b, c, d = res                                            # noqa: F841 — not unpackable
    assert type(res.drawn) is int and type(res.calls) is int
    z = XA.sample_until_accept(prog, 0, 1)
    assert isinstance(z, XA.UntilAccept) and z.drawn == 0 and z.calls == 0


def test_auto_round_constants_are_frozen():
    """The "auto" round rule and the stream layout are part of the byte contract (module docstring): a change ships
    under a new min_round value, never by retuning these."""
    assert (XA._AUTO_K, XA._AUTO_CAP, XA._SEGMENT_BITS) == (24, 4096, 40)
    assert XA.segment_seed(7, 0) == 7
    assert XA.segment_seed(7, 1) == 8581286081765471666
    assert XA.segment_seed(2 ** 63 + 17, 5) == 80325884638878954
    assert "Byte contract" in XA.__doc__
