"""XdemSampler.law (user feedback 2026-12-04, item 1): the exact law of one fired line set, with post-selection.

The oracle is brute force: the model register of SPEC §1 run as a stim circuit (tests/_xdem_model.py, independent of
the C++ reader and law), its X-readout law turned into the affine outcome space, and every outcome of that space
enumerated; acceptance, the observables' marginals and Pr(all observables 0) are counted over the outcomes. Exact
(dyadic) equality. Includes the case that bit a user's own reimplementation: a post-selection mask whose detectors
are not pivot columns of the coins' canonical basis (a non-canonical projection).
"""
import random
from pathlib import Path

import numpy as np
import pytest
import xtim

from _xdem_model import XdemModel, affine
from _xdem_synth import random_text

DATA = Path(__file__).parent / "data" / "xdem"


def _span(coins):
    """every element of the span of the int-encoded coins"""
    out = [0]
    for c in coins:
        out += [x ^ c for x in out]
    return out


def brute(text, ids, mask_bits):
    """(acceptance, [Pr(L_k = 1 | acc)], Pr(all L = 0 | acc), offset, coin rref dict) by enumeration"""
    M = XdemModel.from_text(text)
    off, C = affine(M.law(M.circuit(ids)), M.n)
    outs = [off ^ c for c in _span(list(C.values()))]
    acc = [x for x in outs if not (x & mask_bits)]
    a = len(acc) / len(outs)
    if not acc:
        return a, [float("nan")] * M.O, float("nan"), off, C
    marg = [sum((x >> (M.D + k)) & 1 for x in acc) / len(acc) for k in range(M.O)]
    allz = sum(1 for x in acc if not (x >> M.D)) / len(acc)
    return a, marg, allz, off, C


def _int(bits):
    return sum(1 << j for j, b in enumerate(bits) if b)


def check(text, ids, mask):
    s = xtim.XdemSampler(text)
    D = s.num_detectors
    mb = sum(1 << d for d in range(D) if mask[d])
    law = s.law(ids, postselect=np.asarray(mask, dtype=bool) if D else None)
    a, marg, allz, off, C = brute(text, ids, mb)
    assert law.acceptance == a, (ids, mask, law.acceptance, a)
    np.testing.assert_array_equal(law.observable_marginals, np.asarray(marg, dtype=np.float64))
    if np.isnan(allz):
        assert np.isnan(law.p_observables_all_zero)
    else:
        assert law.p_observables_all_zero == allz
    # the coin space and the offset, canonical (RREF, descending pivot; offset reduced)
    assert sorted(_int(r) for r in law.coins) == sorted(C.values())
    assert _int(law.offset) == off
    assert law.dim == len(C)


@pytest.mark.parametrize("seed", range(120))
def test_random_files_against_brute_force(seed):
    rng = random.Random(seed)
    text = random_text(rng, D=rng.randint(1, 6), O=rng.randint(0, 3), r=rng.randint(0, 4), m=rng.randint(0, 3),
                       A=rng.randint(1, 6), L=rng.randint(1, 8))
    s = xtim.XdemSampler(text)
    for _ in range(6):
        ids = [rng.randrange(s.num_lines) for _ in range(rng.randint(0, s.num_lines + 1))]   # repeats cancel
        mask = [rng.random() < 0.5 for _ in range(s.num_detectors)]
        check(text, ids, mask)
        check(text, ids, [False] * s.num_detectors)


def test_worked_file():
    text = (DATA / "ex422_obs.xdem").read_text()
    for ids in ([], [0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2], [2, 0, 2]):
        for mask in ([0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]):
            check(text, ids, [bool(x) for x in mask])


# Non-canonical projection. One axis Q0 = Z[D0 L0 | g0] rotated once: the outcome is uniform on {00, 11} over
# (D0, L0). The coin D0 + L0 has its canonical pivot at L0 (the highest column), so D0 is no pivot column: reading the
# mask's detectors off the pivot columns would call D0 deterministic (acceptance 0 or 1, L0 still random). The true
# law: Pr(D0 = 0) = 1/2, and given D0 = 0, L0 = 0 surely.
NONCANON = """xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 1
axis Q0 img D0 L0 gauge g0
error(0.1) rot +Q0
"""
# Two observables and a detector all tied to one coin, a second coin on L1 alone: the projection onto the observables
# given D0 = 0 keeps L1's coin and fixes L0.
NONCANON2 = """xdem 1 detectors 2 observables 2 gauge 2 hidden 0 tc 2
axis Q0 img D0 L0 L1 gauge g0
axis Q1 img L1 gauge g1
error(0.1) D1 rot +Q0
error(0.1) rot -Q1
"""


def test_non_canonical_projection():
    s = xtim.XdemSampler(NONCANON)
    law = s.law([0], postselect=[0])
    assert law.acceptance == 0.5
    assert law.observable_marginals.tolist() == [0.0] and law.p_observables_all_zero == 1.0
    free = s.law([0])
    assert free.acceptance == 1.0 and free.observable_marginals.tolist() == [0.5]
    assert free.p_observables_all_zero == 0.5
    assert [_int(r) for r in free.coins] == [0b11]                 # pivot L0 (bit 1), not D0
    check(NONCANON, [0], [True])
    s2 = xtim.XdemSampler(NONCANON2)
    l2 = s2.law([0, 1], postselect=np.array([True, False]))
    assert l2.acceptance == 0.5 and l2.observable_marginals.tolist() == [0.0, 0.5]
    assert l2.p_observables_all_zero == 0.5
    assert s2.law([0, 1], postselect=[1]).acceptance == 0.0       # D1 is flipped surely
    assert np.isnan(s2.law([0, 1], postselect=[1]).p_observables_all_zero)
    for ids in ([], [0], [1], [0, 1]):
        for mask in ([0, 0], [1, 0], [0, 1], [1, 1]):
            check(NONCANON2, ids, [bool(x) for x in mask])


def test_conventional_dem_and_argument_checks():
    s = xtim.XdemSampler("error(0.1) D0 L0\nerror(0.2) D1\n")
    law = s.law([0, 1])
    assert law.dim == 0 and law.offset.tolist() == [True, True, True] and law.acceptance == 1.0
    assert s.law([0, 1], postselect=[0]).acceptance == 0.0
    assert s.law([1], postselect=[0]).observable_marginals.tolist() == [0.0]
    with pytest.raises(ValueError, match="outside"):
        s.law([2])
    with pytest.raises(TypeError):
        s.law([0.5])
    with pytest.raises(ValueError, match="duplicate"):
        s.law([0], postselect=[0, 0])


def test_law_matches_forced_sampling_on_an_example():
    """on a bundled circuit, the law of a fired pair against the sampler's shots forced to fire exactly that pair
    (the test API's sample_fixed: production composition, law and coins): acceptance and the accepted shots'
    observable marginals, |z| <= 5"""
    ta = pytest.importorskip("xtim._xtim_testapi")
    text = (DATA / "cultivation_d3_faithful.xdem").read_text()
    s = xtim.XdemSampler(text)
    D, O = s.num_detectors, s.num_observables
    rot = [i for i in range(s.num_lines) if s.law([i]).dim > 0]
    assert len(rot) >= 4                                           # non-vacuous: lines with coins
    rng = random.Random(3)
    n = 20_000
    for _ in range(4):
        ids = rng.sample(rot, 2)
        mask = np.zeros(D, dtype=bool)
        mask[rng.sample(range(D), max(1, D // 3))] = True
        law = s.law(ids, postselect=mask)
        dets, obs, _, _ = ta.xdem_sample_fixed(text, ids, n, 17)
        d = np.unpackbits(dets, axis=1, bitorder="little", count=D).astype(bool)
        o = np.unpackbits(obs, axis=1, bitorder="little", count=O).astype(bool)
        acc = ~(d & mask).any(axis=1)
        a = law.acceptance
        assert abs(acc.mean() - a) <= 5 * np.sqrt(max(a * (1 - a), 1e-9) / n) + 1e-12, (ids, acc.mean(), a)
        if a > 0 and acc.sum() > 100:
            for k in range(O):
                p = law.observable_marginals[k]
                m = o[acc, k].mean()
                assert abs(m - p) <= 5 * np.sqrt(max(p * (1 - p), 1e-9) / acc.sum()) + 1e-12, (ids, k, m, p)
