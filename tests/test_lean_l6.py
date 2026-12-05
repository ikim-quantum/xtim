"""lean L6 (2026-11-05): compile time. The bare-state frame build, the propagation table and the sampler constructor
are rebuilt on sparse / transposed / event-driven data structures without changing a byte of what they build:
`_ctor_digest` (sha256 over the frame rows U.Zrow / U.Xrow with phases, eps, free, the branch entries, the certified
generators, every propagation-table atom in its dense form with its reject data, the alternatives and their atoms, the
records) is pinned here on public corpus circuits to the values captured on the L5 tip (f112429, lean/L6/
ctor_digests_tip.txt) — a moved frame row, table atom or record moves the pin. The mechanisms' own oracles are the C++
test cpp/tests/test_tableau_lean.cpp (left_batch == the row-wise left_* sequence, reset_dual == 2n dual_images,
from_generators == the dense synthesis, the lazy anchor == the eager one), tests/test_compile_speed.py (the table's walk
== propagate_atom atom for atom) and tests/test_lean_l1.py (the sparse table — the Clifford-suffix sweep, the
position-bitset walk and its support-local CZ layer — == the dense walk's table, atom for atom).
"""
import os

import pytest

from xtim import _xtim_testapi as TA

pytestmark = pytest.mark.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

# path (relative to the repository root) -> sha256 of _ctor_digest at p_factor 1, selfcheck 0, on the L5 tip f112429;
# RE-PINNED 2026-11-06 (lean D1-S2, owner-signed `_ctor_digest` move: the old products + the rotation model / records +
# alt_xrow / xrow_x_ / xrow_z_, alt_off as size_t — every circuit moves, Clifford ones included: a digest, not a byte)
# RE-PINNED 2026-11-06 (lean D1-S3 step 2, owner-signed deletions: the digest no longer hashes the deleted products —
# the diagonal substrate, its masks, the L2 records, the extras' per-alt rows and the pair universe; every circuit moves)
# RE-PINNED 2026-11-19 (fp-contract: -ffp-contract=off; the old pins were a -march=native build's FMA-fused values,
# which a portable build never matched; previous: git history)
# RE-PINNED 2026-12-01 (F2, owner-approved frame-labelling re-pin: the ker(X) Lagrangian completion relabels the bare
# state's frame; _ctor_digest_parts shows the moved segments are the frame-derived products only — bare_frame_rows,
# bare_free, bare_entries (sigma keys; on 5 circuits the gauge-rotated coefficients), certified_generators, channels /
# chtok, rotation_model — while the propagation table, sides, prodmask, wire rows, extras and rotation records are
# unchanged; every sampled byte is identical; cultivation_d3_rate (Clifford) unchanged; previous: git history)
CTOR_DIGEST_PINS = {
    "examples/cultivation_d3_rate.stim": "078e231214da570ac0916ec8036db71156a287781b24e48bf02a3ec40a31355c",
    "tests/data/adaptq_born5_dec_enum_producer.stim": "eb9ffe0909c93dbeed3b0caf4e79b6421be721b1f5341ea4f48025b5c6d7a60c",
    "tests/data/adaptq_qrm_magic_producer.stim": "c97543479c7d6d1bdd0ac8174c4534e4fcefd60785bad4fa7978981fee410504",
    "tests/data/ch_cultivation.stim": "819897dd3ddd56da9a2007eb32ca17cc104cf76e695994e7a67c2c5f74079391",
    "tests/data/code_switching_rate.stim": "80872360353f7d8ee212863c15037e51714da98d1dc0311a44c714ef2484e485",
    "tests/data/cube_ccz.stim": "4eb07e47afbbdf2b89d558de93b8f6479e266b12b6c20b53746574ade4a0ea1d",
    "tests/data/cultivation_d3_faithful.stim": "44eef66042a30f364f3e65a9c552f2d43afdae36dd76b70e5832bf23defe7251",
    "tests/data/cultivation_d5.stim": "c80bf0c5a88df5b7cda4723f016bb1fb9e5fb916b92926a9c23d8e921101fdbf",
    "tests/data/distillation_15_1_3.stim": "931c52e69a644037fd35f83b7e239e92474cf536d1a3e8b0f6907b477a839db8",
    "tests/data/ja_seed23.stim": "78925bb9ee6883b594831ad42696869514e65cea4249b315e15681bcbc2acd27",
    "tests/data/magna_color5_fid.stim": "352d011ba612e72cde017261945588447bc994c6e11881335aed20616fc26ab1",
    "tests/data/magna_rp2_fid.stim": "b9279b4af21da0a5d7e8c56d4cebf4014b94e92f425f9c55835c60f3dde2772c",
    "tests/data/miniature_oracle.stim": "a2cc0b1330b719f7a129c87065efc44217d3e3de27ff433ba3b3f7da97d9b746",
    "tests/data/sign_live_bytes_c40022.stim": "456dc1e2a6b2bb0a1f103af7b5b003e0675e8312a001ce0278df3e8bd8bf429d",
}


@pytest.mark.parametrize("path", sorted(CTOR_DIGEST_PINS), ids=lambda p: os.path.basename(p))
def test_ctor_digest_pinned_to_l5(path):
    s = TA.compile_family_sampler(open(os.path.join(ROOT, path)).read(), p_factor=1.0, selfcheck=0)
    assert s._ctor_digest() == CTOR_DIGEST_PINS[path]
