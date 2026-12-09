"""F1: the coset-family spot check is cheap and changes no byte.

The spot check in CanonicalStabSum::from_coset_family (the probe rays gauged against D_sigma * anchor) used the exact
joint-system inner product: O(k^3/64) time and an r_ker x r_ker bilinear with r_ker = k ~ the normalised circuit's
qubit count, ~90 % of the compile of the noiseless surface-code T^4 programs (161 s at d = 9, > 1200 s at d = 13). It
now evaluates the same overlap as the shared-form one (AffineState::inner_product_shared_form: one G_theta solve of the
anchor's PreparedAffine, exact, O(k^2/64)); the exact inner product stays the oracle (cpp/tests/test_coset_spotcheck.cpp
pins the two field for field and shows both checks refuse the same corrupted families). No output depends on the
check, so every sampled byte is unchanged; this file pins the d = 3 surface-code T^4 program (tests/programs/):
the construction oracles agree, and the decision bytes equal the pre-F1 build's.
"""
import hashlib
import pathlib
import time

import numpy as np

import xtim
from xtim import _xtim

ROOT = pathlib.Path(__file__).resolve().parents[1]
D3 = ROOT / "tests" / "programs" / "surface_d3_t4_noiseless.stim"

# Decision bytes (seed 1 / 7, 4096 shots, selfcheck=0, decisions=True) of the d = 3 program on the pre-F1 engine
# (dev/next 211786d, engine-18): the check only refuses, so the bytes are a function of the construction alone.
GOLDEN = {
    1: "ac745d8214de7401697338d3a2dce8e55920145975be175a2ae0ebd8d916f3fc",
    7: "12f8d0c1e65dbd82bd9c80f5109a42dfe594f696fe36daa061a13ea845f2c283",
}


def test_surface_d3_t4_construction_oracles_agree():
    text = D3.read_text()
    diff, chi, r = _xtim._ray_syndrome_oracle_diff(text)
    assert diff == "" and (chi, r) == (16, 4), (diff, chi, r)
    diff, chi = _xtim._bare_state_oracle_diff(text)
    assert diff == "" and chi == 16, (diff, chi)


def test_surface_d3_t4_decision_bytes_pinned():
    s = xtim.compile_twirl_sampler(D3.read_text(), p_factor=1.0, selfcheck=0, decisions=True)
    assert s.num_decisions == 9
    for seed, want in GOLDEN.items():
        dec = s.sample(4096, seed=seed).decisions
        assert dec.shape == (4096, 2)
        assert hashlib.sha256(np.ascontiguousarray(dec).tobytes()).hexdigest() == want


def test_surface_d3_t4_compiles_fast():
    # 0.08 s on the pre-F1 engine already (the spot check's cost is cubic in the circuit size: the d = 5 program went
    # from 1.57 s to the construction's own cost); a generous cap keeps the cheap check on the production path.
    t0 = time.perf_counter()
    xtim.compile_twirl_sampler(D3.read_text(), p_factor=1.0, selfcheck=0, decisions=True)
    assert time.perf_counter() - t0 < 5.0
