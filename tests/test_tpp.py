"""TPP / TPP_DAG: the Tsim/Clifft dialect's Pauli-product pi/8 rotation (user feedback 2026-12-04, item 4).

`TPP P` phases the -1 eigenspace of the Pauli product P by e^{i pi/4} (`TPP_DAG`: e^{-i pi/4}); `TPP Z0` = T. It is
parsed the way SPP is: a basis change onto a pivot (the first factor's qubit), a CX ladder, T (TPP_DAG: T_DAG) on the
pivot, and the ladder undone. Checked against xtim and stim only (no statevector):
  * the explicit CX-ladder + T circuit: the same xdem text (so the same law), the same detector-sampler bytes;
  * TPP P TPP P = SPP P: xtim's samples of the TPP pair against stim's of the SPP circuit, in distribution.
"""
import numpy as np
import pytest
import xtim

stim = pytest.importorskip("stim")

PREP = "RX 0\nRY 1\nR 2\nRX 3\n"
READ = "MX 0\nMY 1\nM 2\nMX 3\nDETECTOR rec[-4]\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
NOISE = "DEPOLARIZE1(0.02) 0 1 2 3\n"
# The ladder of TPP X0*Y1*Z2 (pivot 0): pre (X: H; Y: S_DAG, H), fan, T, unfan, post (X: H; Y: H, S).
LADDER = "H 0\nS_DAG 1\nH 1\nCX 1 0\nCX 2 0\n{rot} 0\nCX 2 0\nCX 1 0\nH 0\nH 1\nS 1\n"


def _circ(rot_block):
    return PREP + NOISE + rot_block + "X_ERROR(0.01) 0 1 2 3\n" + READ


@pytest.mark.parametrize("tpp, rot", [("TPP X0*Y1*Z2", "T"), ("TPP_DAG X0*Y1*Z2", "T_DAG"),
                                      ("TPP !X0*Y1*Z2", "T_DAG"), ("TPP_DAG X0*!Y1*Z2", "T"),
                                      ("TPP X0 * Y1 * Z2", "T")])
def test_tpp_is_the_explicit_ladder(tpp, rot):
    a = _circ(tpp + "\n")
    b = _circ(LADDER.format(rot=rot))
    ta = xtim.Circuit(a).detector_error_model_text(format="xdem")
    tb = xtim.Circuit(b).detector_error_model_text(format="xdem")
    assert ta.startswith("xdem 1")                         # a rotating fault: an extended file
    assert ta == tb                                        # the same file, so the same law and the same lines
    sa, sb = xtim.XdemSampler(ta), xtim.XdemSampler(tb)
    xa, st_a = sa.sample(4000, seed=9)
    xb, st_b = sb.sample(4000, seed=9)
    assert np.array_equal(xa, xb) and np.array_equal(st_a.obs, st_b.obs)
    da, oa = xtim.Circuit(a).compile_detector_sampler(seed=11).sample(4000, separate_observables=True)
    db, ob = xtim.Circuit(b).compile_detector_sampler(seed=11).sample(4000, separate_observables=True)
    assert np.array_equal(da, db) and np.array_equal(oa, ob)   # the same engine stream, byte for byte


def test_tpp_z_is_t():
    a = "RX 0\nZ_ERROR(0.05) 0\nTPP Z0\nX_ERROR(0.02) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n"
    b = "RX 0\nZ_ERROR(0.05) 0\nT 0\nX_ERROR(0.02) 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n"
    assert (xtim.Circuit(a).detector_error_model_text(format="xdem")
            == xtim.Circuit(b).detector_error_model_text(format="xdem"))


def _z(a, b, n):
    """z-scores of the per-column means of two bool arrays (n shots each), and of the pairwise products"""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    cols_a = [a[:, i] for i in range(a.shape[1])] + [a[:, i] * a[:, j] for i in range(a.shape[1])
                                                       for j in range(i + 1, a.shape[1])]
    cols_b = [b[:, i] for i in range(b.shape[1])] + [b[:, i] * b[:, j] for i in range(b.shape[1])
                                                       for j in range(i + 1, b.shape[1])]
    z = []
    for x, y in zip(cols_a, cols_b):
        p = (x.sum() + y.sum()) / (2 * n)
        se = np.sqrt(max(p * (1 - p), 1e-12) * 2 / n)
        z.append((x.mean() - y.mean()) / se)
    return np.abs(np.array(z))


@pytest.mark.parametrize("pair, spp", [("TPP X0*Y1*Z2\nTPP X0*Y1*Z2\n", "SPP X0*Y1*Z2\n"),
                                       ("TPP_DAG X0*Z3\nTPP_DAG X0*Z3\n", "SPP_DAG X0*Z3\n"),
                                       ("TPP !Y1*X3\nTPP !Y1*X3\n", "SPP !Y1*X3\n")])
def test_tpp_squared_is_spp_against_stim(pair, spp):
    """xtim samples the TPP pair (a non-Clifford circuit); stim samples the SPP circuit. Noise before and after the
    rotation, and the inverse SPP at the end so every detector is deterministic. 12 statistics per case, |z| <= 5."""
    name, _, rest = spp.partition(" ")
    inv = {"SPP": "SPP_DAG", "SPP_DAG": "SPP"}[name] + " " + rest
    body = PREP + NOISE + "{rot}" + "X_ERROR(0.03) 0 1 2 3\nZ_ERROR(0.02) 0 1 2 3\n" + inv + READ
    n = 200_000
    dx, ox = xtim.Circuit(body.format(rot=pair)).compile_detector_sampler(seed=5).sample(
        n, separate_observables=True)
    ds, os_ = stim.Circuit(body.format(rot=spp)).compile_detector_sampler(seed=6).sample(
        n, separate_observables=True)
    zx = _z(np.hstack([dx, ox]), np.hstack([ds, os_]), n)
    assert zx.max() <= 5, zx


def test_tpp_refusals_match_spp():
    for bad in ("TPP(0.1) X0\n", "TPP X0*X0\n", "TPP Q0\n", "TPP Z0*\n"):
        with pytest.raises(xtim.XtimParseError):
            xtim.Circuit(bad + "M 0\n").detector_error_model_text()
    assert xtim.Circuit("TPP\nM 0\n").detector_error_model_text() == xtim.Circuit("M 0\n").detector_error_model_text()
