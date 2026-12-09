"""rs-audit item 15 (REVIEW-C minors).

C-M1: the multi-word path's gamma byte tables (gtab_) have an exact fallback (gbasis_) that only files above the
16 MiB table cap take; the test seam xdem_set_gtab_off builds small files that way, and every sampled byte must equal
the table path's.
C-M9: score_lines(threads > 1) was tested on one one-word circuit only; here multi-word (CW >= 2) files, the general
path (force_general) and every correction ("none", "r2b" when available, "optimal") give threads = 1's bytes at
threads = 3 / 4 (uneven shot splits: 1203 shots)."""
import random

import numpy as np
import pytest

from xtim import _xtim
from xtim import _xtim_testapi as ta

from _xdem_synth import random_text


def _text(r, n, A, L, late=True):
    return random_text(random.Random(9000 + 7 * r + n), D=n - 5, O=5, r=r, m=2, A=A, L=L, tc=L // 2, late_ok=late)


@pytest.mark.parametrize("case", [(65, 65, 80, 160), (129, 129, 140, 260), (200, 190, 215, 380)],
                         ids=["cw2", "cw3", "cw4"])
def test_gtab_fallback_equals_table_path(case):
    text = _text(*case)
    calls = [(4000, 11), (3000, 12)]
    ref = ta.xdem_sample(text, calls, 1, False)
    try:
        ta.xdem_set_gtab_off(True)
        got = [ta.xdem_sample(text, calls, th, False) for th in (1, 4)]
    finally:
        ta.xdem_set_gtab_off(False)
    for g in got:
        assert len(g[0]) == len(ref[0])
        for x, y in zip(g[0], ref[0]):
            for u, v in zip(x, y):
                assert np.array_equal(u, v)
        assert g[1] == ref[1]


def _hyp(off, ids, L, seed):
    rng = np.random.default_rng(seed)
    out, o = [], [0]
    for s in range(len(off) - 1):
        f = ids[off[s]:off[s + 1]]
        out += list(f[rng.random(len(f)) < 0.5]) + list(rng.integers(0, L, 2))
        o.append(len(out))
    return np.array(o, np.int64), np.array(out, np.int32)


@pytest.mark.parametrize("force_general", [False, True], ids=["fast", "general"])
@pytest.mark.parametrize("case", [(63, 63, 80, 160), (129, 129, 140, 260), (129, 66, 140, 260)],
                         ids=["cw1", "cw3", "cw3_n66"])
def test_score_lines_threads_parity(case, force_general):
    text = _text(*case)
    s = _xtim._XdemSampler(text, 65536)
    d, o, cs, off, ids = s.sample(1203, 31, 1, 0, True)
    ho, hi = _hyp(off, ids, s.num_lines, case[0])
    corrs = ["none", "optimal"] + (["r2b"] if s.r2b_available[0] else [])
    for corr in corrs:
        for h_o, h_i in ((ho, hi), (off, ids)):
            ref = ta.xdem_lines_fixed(text, off, ids, d, h_o, h_i, corr, 0, force_general, 1)
            for th in (3, 4):
                got = ta.xdem_lines_fixed(text, off, ids, d, h_o, h_i, corr, 0, force_general, th)
                assert np.array_equal(got[0], ref[0]), (corr, th)
                if corr != "optimal":   # (the optimal leg fills neither action nor c: xdem_lines_fixed's doc)
                    assert np.array_equal(got[1], ref[1]) and np.array_equal(got[2], ref[2]), (corr, th)
                # the lines_* counters are per shot; kfast_laws counts law builds, per thread's memo (REVIEW-C M4)
                skip = ("kfast_laws",)
                assert {k: v for k, v in got[3].items() if k not in skip} == \
                    {k: v for k, v in ref[3].items() if k not in skip}, (corr, th)
